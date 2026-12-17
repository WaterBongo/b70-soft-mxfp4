# Soft MXFP4 on Intel Arc Pro B70

This is an inference-only PyTorch XPU extension for a single Xe2 B70. It computes A times the transpose of the compressed weight matrix. The [contender table](benchmarks/m1_scoreboard.md) and [integrated dispatcher results](benchmarks/m1_combined.md) report synchronized, cache-flushed timings. A pass means the gates ran successfully. Performance targets are tracked separately.

**M1 dense tuning closed at `m1-done` with open follow-ups.** See the [selection and numerical audit](benchmarks/m1_audit.md). W4A16 passed the full-output checks. Native INT8 is experimental and missed the FP32 elementwise tolerance on some large matrices. INT8 performance figures are provisional.

## GPU-resident MoE (M2-A)

See the [four-strategy scoreboard](benchmarks/m2_scoreboard.md), [integration audit](benchmarks/m2_audit.md) and [routed timings](benchmarks/m2_dispatch.md). The inference API takes MXFP4 weights and preselected top-k expert IDs and coefficients. It runs entirely GPU-resident experts. Planning reads the IDs back to the host when they arrive on the GPU. There is no expert offloading.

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

To reproduce on the B70, use the four remote `~/b70-mxfp4-wt/moe-*` checkouts. Both baseline and candidate runs use the same lock. Each included script checks the verifier before scoring.

```bash
cd ~/b70-mxfp4
source ./env.sh
sha256sum -c verifier/M2_VERIFIER.sha256
benchmarks/build_vendor.sh
scripts/run_m2.sh
scripts/run_m2.sh --main-audit moe-fused-swiglu
scripts/run_m2.sh --main-audit moe-bucketed
scripts/run_m2_route.sh
flock /tmp/b70-mxfp4-gpu.lock python -m pytest -q tests
```

## Dense builds and usage

Use the provisioned [oneAPI 2026.2 environment](ENVIRONMENT.md). All builds target bmg_g31. From the server checkout, run

```bash
cd ~/b70-mxfp4
source ./env.sh
sha256sum -c verifier/VERIFIER.sha256
for path in decode prefill int8; do scripts/build_kernel.sh "$path"; done
python -m pytest -q tests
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
scripts/run_tournament.sh
scripts/run_tournament.sh --audit decode-esimd
scripts/run_tournament.sh --audit prefill-w4a16
scripts/run_tournament.sh --audit prefill-w4a8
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
