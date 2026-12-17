# B70 kernel API and reproduction guide

Start with the [build and verification instructions](README.md#build-on-linux) for a full-history clone. The examples here assume the B70 environment is active. The original branch tournaments used additional worktrees. This release includes merged implementations, milestone tags and archived comparisons. Worktree-only commands are marked below.

## Native Qwen3 decode (M5)

Use the [M5 build and audit instructions](benchmarks/m5_speed_audit.md) on a prepared B70. The native option keeps mixed OCP MXFP4 and MXFP8 tensors resident. The default CLI and host-offloaded engine retain their earlier behavior.

```bash
cd ~/b70-mxfp4
source ./env.sh
scripts/build_m5.sh
flock /tmp/b70-mxfp4-gpu.lock python -m mxfp4_infer --native --max-new-tokens 128 \
    --prompt "Write a Python function to remove duplicate strings in order."
flock /tmp/b70-mxfp4-gpu.lock python -m mxfp4_infer --native --spec-decode --draft-length 8 \
    --prompt "Change only the factor from 2 to 3. Return the complete function. def cost(n): return n * 2"
```

`SpeedModel` runs on one in-order XPU stream. Allocate the KV cache before use. Pass contiguous or strided `torch.long` IDs on XPU 0 in the range 0 through 151935. Input IDs are trusted and the native call avoids a host read to validate the range. Keep weights and cache tensors alive and unmodified. Reallocating the cache replaces the native address table.

```python
from pathlib import Path
import torch
from mxfp4_infer.speed import SpeedModel

path = Path("models/Qwen3-30B-A3B-Instruct-2507-MXFP4-Mixed-CT-AutoRound")
with torch.inference_mode():
    model = SpeedModel(path)
    model.allocate(batch=1, capacity=256)
    ids = torch.tensor([[151644, 872, 198, 9707, 151645, 198, 151644, 77091, 198]], device=model.device)
    pending = model.forward(ids).argmax(-1, keepdim=True)
    generated = [pending]
    for _ in range(127):
        pending = model.predict(pending)
        generated.append(pending)
    print(torch.cat(generated, dim=1).cpu().tolist())
```

* `forward` returns last-position FP32 logits with shape `[B,151936]`. Set `all_logits=True` for `[B,S,151936]`. The scores are BF16 values widened to FP32. Long prompts are processed in blocks of up to 512 total rows.
* `predict` returns `[B,S]` device argmax IDs. One call consumes a single token per sequence at B=1..16 or 1..9 tokens at B=1. A draft verifier must commit only matching predictions plus one target bonus or correction and rewind uncommitted KV positions. The CLI's EOS-aware speculative path reuses the locked M4 lookup and requests logits. The fixed-work M5 verifier uses the device argmax directly.
* `reset()` rewinds to zero. `rewind(position)` only shortens the live prefix. Unused cache entries never count as valid keys. All sequences in a batch share a position. B1, B8 and B16 are the scored sizes.
* The loader accepts the pinned model's finite E4M3FN codes and E8M0 scale range. The current W8A16 implementation supports scale bytes 10 through 246. The model uses 109 through 119. See [performance and limits](benchmarks/m5_speed_report.md).

## Real model inference (M3)

[Measurements](benchmarks/m3_report.md) and [verification notes](benchmarks/m3_audit.md) cover the 48-layer Intel AutoRound Qwen3-30B-A3B-Instruct-2507 mixed checkpoint. Run on the B70 from `~/b70-mxfp4` with the M2-B native extensions and the vendor reference already built. Weights stay in the ignored `models/` directory.

```bash
cd ~/b70-mxfp4
source ./env.sh
scripts/m3_setup.sh
scripts/build_dynamic.sh
scripts/build_infer.sh
python -m mxfp4_infer --prompt "Write a Python function that finds the largest odd integer in a list."
python -m mxfp4_infer --offload --cache-slots 16 --prompt "What is 37 minus 12 plus 3 times 8?"
python -m mxfp4_infer --examples --max-new-tokens 128 --output build/examples.json
```

The setup script pins only the added dependencies and checks the exact checkpoint revision against the frozen file hashes. A custom `--model` takes a local checkpoint directory. Use `--tools functions.json` with a prompt to supply an array of function schemas. The CLI prints the generated call without executing it. Generation is greedy. A fixed token budget avoids host reads during resident decode. Output is trimmed at the first EOS after the device completes. Saved JSON includes the raw token trace.

```python
from pathlib import Path
import torch
from mxfp4_infer import Model

root = Path.home() / "b70-mxfp4/models/Qwen3-30B-A3B-Instruct-2507-MXFP4-Mixed-CT-AutoRound"
model = Model(root)  # or Model(root, offload=True, cache_slots=16)
model.allocate(batch=1, capacity=256)
ids = torch.tensor([[151644, 872, 198, 9707, 151645, 198, 151644, 77091, 198]], device="xpu")
for step in range(16):
    logits = model.forward(ids)
    ids = logits.argmax(dim=-1, keepdim=True)
torch.xpu.synchronize()
model.reset()
```

Use one stream on XPU 0 from construction through inference. Input IDs are lockstep, equal-length rows of int64 tokens with no padding mask. A forward call accepts an initial prompt, one decode token or a contiguous suffix, and returns independent FP32 last-token logits. Allocate once before the first call. Reset rewinds the position for an unrelated batch and retains the expert cache. A new allocation changes capacity. Disable autocast. The runner implements BF16 activations and weight-only inference. MXFP8 attention weights expand to BF16 once. The reusable compressed-tensors loader also recognizes packed MXFP4 dense projections, although this checkpoint has none. New architectures and activation-quantized execution require separate validation.

To reproduce from main, use the provisioned environment and native libraries. The following modes also run the independent streaming BF16 reference and require the vendor extension for verifier imports. The harness verifies checkpoint and source hashes, serializes GPU runs and records results in a new timestamped directory.

```bash
scripts/run_m3.sh main parity timing parity-offload timing-offload examples
scripts/run_m3.sh main audit audit-offload context context-offload diagnostics diagnostics-offload
flock /tmp/b70-mxfp4-gpu.lock python -m pytest -q tests
```

## GPU-resident MoE (M2-A)

See the [four-strategy scoreboard](benchmarks/m2_scoreboard.md), [integration audit](benchmarks/m2_audit.md) and [routed timings](benchmarks/m2_dispatch.md). The inference API takes MXFP4 weights and preselected top-k expert IDs and coefficients. It runs entirely GPU-resident experts. Planning reads the IDs back to the host when they arrive on the GPU. For live IDs or host-resident experts, see M2-B below.

Build the dense modules as described below first, then run `scripts/build_moe.sh`. The following example runs a small synthetic layer.

```python
import torch
from mxfp4_moe.routed import pack_experts, Route

E, H, I, B = 64, 2048, 512, 8

def matrix(n, k):
    q = torch.randint(256, (E, n, k // 2), dtype=torch.uint8, device="xpu")
    s = torch.randint(116, 121, (E, n, k // 32), dtype=torch.uint8, device="xpu")
    return q, s

# The first matrix concatenates gate and up along the output dimension.
bank = pack_experts(matrix(2 * I, H), matrix(H, I))
x = torch.randn((B, H), dtype=torch.bfloat16, device="xpu")
values, ids = torch.randn(B, E, device="xpu").topk(8)
route = Route(ids, E, x.device)
y = route(x, bank, values.softmax(-1))  # [B,H] FP32
torch.xpu.synchronize()
```

Use H and I divisible by 32. The route stores a snapshot of the expert IDs. Reuse it across changed activations and coefficients only while the IDs stay the same. Construct another route for a different assignment. Prepare and call on the same PyTorch XPU stream. As with other asynchronous calls, keep inputs and packed weights live through completion and set up producer stream dependencies before consuming them.

The default `Route` uses fused Gate + Up + SwiGLU, followed by grouped down projection. When any expert receives more than 16 rows, BF16 switches to the bucketed schedule with up to 64 rows per tile. Pass `backend="fused"` or `backend="bucketed"` to force one strategy. Expert-major callers can use `mxfp4_moe.prepare(counts, device, backend="fused")`, `plan.gate(x, bank.gate_up)` and `plan.linear(z, bank.down)`. The low-level linear API always returns FP32.

The merged schedules run from main. The optional four-way comparison also needs the original `~/b70-mxfp4-wt/moe-*` checkouts.

```bash
cd ~/b70-mxfp4
source ./env.sh
sha256sum -c verifier/M2_VERIFIER.sha256
benchmarks/build_vendor.sh
# Original worktrees only: scripts/run_m2.sh
scripts/run_m2.sh --main-audit moe-fused-swiglu
scripts/run_m2.sh --main-audit moe-bucketed
scripts/run_m2_route.sh
flock /tmp/b70-mxfp4-gpu.lock python -m pytest -q tests
```

## Changing expert IDs and host offload (M2-B)

The [M2-B scoreboard](benchmarks/m2b_scoreboard.md) compares the resident routes and transfer schedules. The [audit](benchmarks/m2b_audit.md) covers cache behavior, transfer accounting and limitations.

After building M2-A, run `scripts/build_dynamic.sh` and `scripts/build_offload.sh` on the B70. Both use the existing PyTorch XPU context. The offload extension requires a Level Zero copy-only engine and PyTorch support for importing an external SYCL queue.

**All weights fit on the GPU.** Use `resident` with the M2-A bank and live router outputs from the example above. A new set of eight IDs per token can occupy the same tensor on every call. No CPU plan or ID readback is needed.

```python
from mxfp4_dynamic import resident

y = resident(x, ids, values.softmax(-1), bank)
```

Give it contiguous tensors on one XPU. Activations are 64-byte-aligned BF16 or FP16, IDs are int64 and coefficients are FP32. The supported batch and expert counts are both 1 through 1024. Hidden and intermediate widths are multiples of 32. An invalid expert ID yields a NaN row for the affected token. The result is an independent FP32 tensor. Respect current-stream ordering and keep inputs alive through GPU use.

**Weights live on the host.** The following example replaces the GPU bank with a streaming source of raw CPU tensors. In a loader, yield one expert at a time in router order. Concatenate gate and up along the output dimension. Each pair contains low-nibble-first E2M1 bytes and one E8M0 byte per 32 inputs. The packer writes directly to pinned CPU memory.

```python
from mxfp4_offload import Engine, pack_host_bank

def cpu_matrix(n, k):
    return (torch.randint(256, (n, k // 2), dtype=torch.uint8, device="cpu"),
            torch.randint(116, 121, (n, k // 32), dtype=torch.uint8, device="cpu"))

experts = ((cpu_matrix(2 * I, H), cpu_matrix(H, I)) for _ in range(E))
host = pack_host_bank(experts, E, H, I)
engine = Engine(host, H, I, cache_slots=16, chunk=4)
y = engine(x, ids, values.softmax(-1))
torch.xpu.synchronize()
print(engine.misses)  # distinct experts fetched on the last call
```

Keep the engine across calls. One caller may switch streams on the same device after ordering producer work. The engine reads IDs on the CPU for cache scheduling. Out-of-range indices raise `ValueError`. Call `engine.invalidate()` before replacing any pinned bytes and drain other readers of the same bank. Concurrent calls on one engine are unsupported. There is no next-token prediction or cross-layer preloading.

For each layer, pinned bytes are `E * 3 * H * I * 17 // 32`. GPU weights occupy `(cache_slots + 2 * chunk) * 3 * H * I * 17 // 32` bytes plus allocator rounding. Activations, route descriptors, outputs and framework allocations are extra. Set `cache_slots=0` for pure streaming. The defaults favor a changing hot set. Long prefills that visit most experts are transfer-bound.

Run the merged paths from main. The full tournament requires the original contender worktrees. The runner serializes all GPU work. The optional capacity check needs a large amount of free host memory.

```bash
source ./env.sh
sha256sum -c verifier/M2B_VERIFIER.sha256
# Original worktrees only: scripts/run_m2b.sh
scripts/run_m2b.sh --main-audit route-device offload-meta
scripts/run_m2b.sh --main route-device offload-meta
flock /tmp/b70-mxfp4-gpu.lock python -m pytest -q tests
flock /tmp/b70-mxfp4-gpu.lock python scripts/m2b_capacity.py
```

## Dense builds and usage

Use the provisioned [oneAPI 2026.2 environment](ENVIRONMENT.md). All builds target bmg_g31. From the server checkout, run

```bash
cd ~/b70-mxfp4
source ./env.sh
sha256sum -c verifier/VERIFIER.sha256
for op in decode prefill int8; do scripts/build_kernel.sh "$op"; done
flock /tmp/b70-mxfp4-gpu.lock python -m pytest -q tests/test_mxfp4_xpu.py tests/test_int8_edges.py
```

The extension is imported from the repository root. Repack each immutable weight matrix once at load time. Use a fresh pack after changing the source weights.

```python
import torch
import mxfp4_xpu as mx

n, k = 4096, 4096
qw = torch.randint(256, (n, k // 2), device="xpu", dtype=torch.uint8)
sc = torch.full((n, k // 32), 127, device="xpu", dtype=torch.uint8)
packed = mx.repack_mxfp4(qw, sc)
a = torch.randn((8, k), device="xpu", dtype=torch.bfloat16)
y = mx.gemm_w4a16(a, packed)
out = torch.empty((8, n), device=a.device, dtype=a.dtype)
mx.gemm_w4a16(a, packed, out=out)  # Reuse a disjoint contiguous [M,N] buffer.
a8 = torch.randint(-128, 128, (256, k), device="xpu", dtype=torch.int8)
z = mx.gemm_w4a8(a8, packed)
torch.xpu.synchronize()
```

- A is a contiguous, 64-byte-aligned XPU tensor of shape [M, K]. Use positive dimensions, N divisible by 16 and K divisible by 32. The tested workloads use M up to 2048 and K up to 28672.
- Each byte of qw encodes two OCP E2M1 values with even K in the low nibble. Each byte of sc gives one E8M0 scale for 32 consecutive weights in the same output column. The original bytes, including both signs of zero, can be recovered from the packed representation. The pack stores exactly 17 bytes per block.
- `mx.gemm(a, packed)` selects W4A8 for signed INT8. W4A16 uses the SYCL decode winner through M=16 and tiled prefill above it. FP16 and BF16 return the input dtype. Native INT8 returns FP32 with unit activation scale. The caller supplies integer activations directly. No implicit quantization or model-specific activation scaling is performed.
- Calls use PyTorch's current in-order XPU queue. The caller can enqueue dependent operations immediately on that stream. Synchronize before measuring wall time or reading results from a different stream without an event dependency.
- Losslessness applies to the weight representation. FP32 accumulation order and final downcasts still affect rounding. As with a dense GEMM, values outside the output type's range can overflow.

## Reproduce the comparisons

```bash
source ~/b70-mxfp4/env.sh
cd ~/b70-mxfp4
sha256sum -c verifier/VERIFIER.sha256
benchmarks/build_vendor.sh
flock /tmp/b70-mxfp4-gpu.lock python verifier/mxfp4_verifier.py --self-test --vendor-baselines --csv build/new_baselines.csv
# Optional commands for the original tournament worktrees
# scripts/run_tournament.sh
# scripts/run_tournament.sh --audit decode-esimd
# scripts/run_tournament.sh --audit prefill-w4a16
# scripts/run_tournament.sh --audit prefill-w4a8
# The combined run refreshes benchmarks/m1_combined.md.
scripts/run_tournament.sh --combined
# Includes all output elements. Returns nonzero on the recorded INT8 discrepancy.
scripts/run_tournament.sh --audit combined
```

The runner on main checks the locked manifest and verifier history, builds from clean candidate sources, waits for GPU idle residency, and holds a single lock across the sequential runs. It scores all 12 baseline shapes in their applicable precision and batch regimes. Each candidate exposes the same entry points. Calling an unsupported precision in an isolated worktree raises an error. Run the merged checkout to use all precisions.

| Worktree under ~/b70-mxfp4-wt | Git branch | Candidate |
| --- | --- | --- |
| decode-esimd | m1/decode-esimd | subgroup-16 SYCL with inline Xe DPAS |
| decode-triton | m1/decode-triton | Triton-XPU |
| prefill-w4a8 | m1/prefill-w4a8-int8 | signed byte DPAS |
| prefill-w4a16 | m1/prefill-w4a16-dpas | FP16 and BF16 DPAS |

The Python entry points, compiler bridge and benchmark harness are shared. Each branch has its own kernel source and build artifacts. The runner archives each attempt under [benchmarks/results](benchmarks/results), including failed gates. It measures speedup against the fixed [direct oneMKL medians](benchmarks/results/baselines.csv) to keep comparisons across rounds consistent. The separate CSV in the command above lets you check baseline drift without changing past scores.

## Measurement details

The locked verifier supplies the FP32 oracle, deterministic cases and the timer. All scored calls include output allocation and synchronization. Offline repacking is excluded. Each median uses 30 samples after eight warmups with a 64 MiB flush before every sample. Direct vendor calls reuse their output and primitive handles. Stock PyTorch allocates an output. See the [dispatch trace](benchmarks/results/dispatch.log) for the distinction between PyTorch's bundled oneDNN and the explicit oneDNN and oneMKL calls.

W4A8 receives floating inputs only in the locked gate adapter. It decomposes each input exactly into signed base-128 planes, evaluates each plane with the actual INT8 kernel, and reconstructs the output in FP32. Separate native INT8 tests compare against the oracle before a single native call is timed. The two activation formats are different workloads.

The supplementary tests check reused buffers, signed zero, the BF16 range limit and the endpoints of [OCP E8M0, Table 7](https://www.opencompute.org/documents/ocp-microscaling-formats-mx-v1-0-spec-final-pdf#page=14). The locked oracle's bit shift covers exponents 1–254. The independent endpoint checks require 2^-127 at code 0 and NaN at 255. Audit runs repeat the original dimensions with fresh seeds on a non-default stream.

Effective bandwidth counts one logical read of the activations, weights and scales and one write of the result. Hardware traffic can differ because many subgroups reuse the same inputs. GRF allocation comes from the IGC build dumps. Level Zero reports the loaded kernel's spill allocation separately from timing. A zero spill allocation does not measure cache traffic.
