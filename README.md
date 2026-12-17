# Soft MXFP4 on Intel Arc Pro B70

**One Intel Arc Pro B70 · Xe2 BMG-G31 · 32 GB GDDR6 · oneAPI 2026.2 · PyTorch 2.16.0+xpu**

Run a 30B mixture-of-experts model on a single B70. The SYCL kernels unpack OCP MXFP4 weights in registers and feed Intel XMX through DPAS. Each block stores 32 E2M1 weights and one E8M0 scale in 17 bytes. The inference path keeps activations in BF16.

| Milestone | Measured result | Workload |
| :--- | ---: | :--- |
| [M1 · Dense decode](benchmarks/m1_combined.md) | **557.38 GB/s** | FP16, M×N×K = 8×8192×28672 |
| [M1 · Dense prefill](benchmarks/m1_audit.md) | **127.85 TFLOPS** | FP16, 2048×4096×4096 |
| [M2-A · Grouped MoE](benchmarks/m2_dispatch.md) | **556.73 GB/s** | BF16, 8 tokens, top 8, 51 active experts, prepared routes |
| [M2-B · PCIe Gen 5 ×16](benchmarks/m2b_scoreboard.md) | **56.35 GB/s** | 256 MiB pinned host-to-device transfer |
| [M3 · Resident Qwen3](benchmarks/m3_report.md) | **108.34 / 506.10 tok/s** | Batch 1 / 8 aggregate, 128-token prompt, 17.31 / 17.61 GiB peak |
| [M3 · Capped Qwen3](benchmarks/m3_report.md) | **44.43 tok/s** | Batch 1, 16 expert slots per layer, 5.69 GiB peak |
| [M4 · Code edits](benchmarks/m4_report.md) | **230.84 tok/s · 2.14×** | Eight-token drafts vs 107.84 tok/s greedy, two fixed prompts |
| [M4 · Accuracy](benchmarks/m4_audit.md) | **10.4023 vs 10.4030 PPL** | Resident vs same-checkpoint BF16, 8,192 WikiText-2 predictions |
| [M5 · Native greedy](benchmarks/m5_speed_report.md) | **155.5 / 858.0 tok/s** | B1 / B16 aggregate, 128-token prompt and 128 post-first tokens |
| [M5 · Code editing](benchmarks/m5_speed_report.md) | **385.8 tok/s** | k=8, 512-token prompt, 454 post-first tokens through EOS |
| [M5 · Parity](benchmarks/m5_speed_audit.md) | **10.3994 vs 10.4030 PPL** | Identical B1/B8/B16 logit hashes, 8,192 WikiText-2 predictions |
| [M5 + ISA · Native greedy](benchmarks/m5_isa_report.md) | **160.7 / 601.9 / 894.5 tok/s** | B1 / B8 / B16 aggregate, 128-token prompt and 128 post-first tokens |
| [M5 + ISA · Code editing](benchmarks/m5_isa_report.md) | **406.2 tok/s** | k=8, 512-token prompt, 454 post-first tokens through EOS |
| [M5 + ISA · Dense prefill](benchmarks/m5_isa_report.md) | **106.05 / 133.71 TFLOPS** | BF16 / FP16, 512×8192×8192, 128 GRFs |

Dense and MoE bandwidth count logical bytes. MoE counts each active expert's packed weights and scales once per call. The PCIe measurement uses actual payload bytes and synchronized wall time. Token rates above exclude prefill. [Hardware and software](ENVIRONMENT.md) · [Kernel API](USAGE.md) · [Release and PDF reports](https://github.com/WaterBongo/b70-soft-mxfp4/releases/tag/v1.0-m4-verified)

![Dense GEMM and grouped top-eight MoE rooflines against 608 GB/s GDDR6 and the measured oneMKL compute ceiling](benchmarks/plots/roofline.svg)

![Qwen3 decode throughput by expert placement, batch size, prompt length and drafting strategy](benchmarks/plots/throughput.svg)

## Native MXFP8 attention and resident decode (M5)

On a prepared B70, build the native path and opt in with `--native`. It retains BF16 activations and the BF16 vocabulary head, reads attention as E4M3FN with group-32 E8M0 scales and submits all 48 layers from one C++ call per decode step. [ISA results](benchmarks/m5_isa_report.md) · [M5 control](benchmarks/m5_speed_report.md) · [Audit and replay](benchmarks/isa_trials/) · [Python API](USAGE.md#native-qwen3-decode-m5)

```bash
source ./env.sh
scripts/build_m5.sh
flock /tmp/b70-mxfp4-gpu.lock python -m mxfp4_infer --native --prompt "Explain grouped-query attention in two sentences."
```

## Real model inference (M3)

On a provisioned B70, stream the same code-edit request with resident weights, CPU expert offload and speculative decoding. The demo prints time to first token, wall-clock throughput, peak allocation, draft acceptance and token agreement. Each mode runs in a fresh process.

```bash
~/b70-mxfp4/scripts/demo_b70.sh
```

For individual requests, choose one mode. Prompt lookup supports batch-one resident Qwen3 with draft lengths 4 and 8. The fixed-length benchmark found a 2.14× win on code edits at k=8 and a 4.6% slowdown on general prompts. The [EOS-aware measurements](benchmarks/m4_report.md#request-time-with-eos-stopping) also include tokenization, KV allocation, prefill and final detokenization.

```bash
cd ~/b70-mxfp4
source ./env.sh
python -m mxfp4_infer --prompt "Explain how a prefix sum works in two sentences."
python -m mxfp4_infer --offload --cache-slots 16 --prompt "What is 37 minus 12 plus 3 times 8?"
python -m mxfp4_infer --spec-decode --draft-length 8 \
  --prompt "Change only the factor from 3 to 4 in this function. Return code only. def total(price, fee): return price * 3 + fee"
```

## Seven systems findings

| Finding on this Xe2 stack | Implementation and evidence |
| :--- | :--- |
| **1. FP16 unpack can use subnormals.** E2M1 magnitude bits map to binary16 at a scale of 2⁻¹⁴. Restoring the scale after accumulation avoids a lookup table and preserves the 0.5 code. | [DPAS unpack](csrc/dpas.hpp) · [Prefill](csrc/prefill.cpp) · [Gate log](benchmarks/results/score-20261217T092331Z/combined/gates.log) |
| **2. Queue selection matters for DMA.** Ordinary secondary streams showed no overlap in the probe. A dedicated asynchronous Level Zero copy queue overlapped transfers with 89.3% of measured compute time. This fraction describes event spans. | [Copy queue](csrc/copy_queue.cpp) · [Overlap audit](benchmarks/m2b_audit.md) · [PCIe samples](benchmarks/m2b_results/score-20261217T102118Z/pcie/results.json) |
| **3. Trace the whole router.** PyTorch XPU top-k spilled 640 B per layer in batch-eight prefill. Splitting independent rows into groups of at most 128 retained every expert and removed the spill. | [Router](mxfp4_infer/model.py) · [Level Zero tracer](verifier/m2b_trace.cpp) · [Before](benchmarks/m3_results/main-20261217T110217Z/diagnostics.json) · [After](benchmarks/m3_results/main-20261217T110627Z/diagnostics.json) |
| **4. Tune GRFs by tile.** The 128-GRF SYCL decode path combines subgroup-16 DPAS and 2D reads. At 16×8192×28672 FP16 it reached 540.18 GB/s versus 144.29 for Triton-XPU. The [Xe2 ISA sprint](benchmarks/m5_isa_report.md) replaced 256-GRF prefill tiles with 128-GRF tiles sharing cached activation panels. | [Decode](csrc/decode.cpp) · [ISA](benchmarks/results/score-20261217T092720Z/decode-esimd/isa.txt) · [Matched shapes](benchmarks/m1_scoreboard.md) |
| **5. Host work limits decode.** Live device routing removed the resident ID round trip. Combining QKV, folding grouped-query attention and fusing normalization, rotary and KV writes raised batch-one throughput from 47.47 to 108.34 tok/s. | [Device routes](csrc/dynamic.cpp) · [Fused operations](mxfp4_infer/fused.cpp) · [Ablations](benchmarks/m3_report.md#optimization-results) |
| **6. Exact integer dots still face FP32 cancellation.** Replaying the actual stripe order reproduced all 165 INT8 discrepancies. The kernel was closer to FP64 on 162, yet six values missed the combined FP64 tolerance. W4A8 remains experimental. | [INT8](csrc/int8.cpp) · [Replay](scripts/replay_int8.py) · [All coordinates](benchmarks/results/int8_replay.csv) |
| **7. Greedy equivalence depends on reduction order.** Matching single-token split-K partitions and each query's live attention prefix restored identical layer outputs for chunks of 2–9 tokens. All 3,456 tested post-first speculative IDs matched greedy, including repeats. | [Split-K](csrc/dynamic.cpp) · [Verification loop](mxfp4_infer/speculate.py) · [Layer checks](benchmarks/m4_results/tests.log) · [Fresh audit](benchmarks/m4_results/audit.json) |

## Build on Linux

Use a B70 host with the [tested Intel stack](ENVIRONMENT.md), a working Xe driver, oneAPI 2026.2 including oneMKL and oneDNN, Level Zero development headers, Bash, Git, `uv`, `curl`, `flock` and `libseccomp.so.2`. The scripts expect `~/b70-mxfp4` and XPU 0. Clone the full history with an account that has access to this private repository. The following commands create a fresh environment. On an existing installation, keep its environment and start at the native builds.

```bash
set -eo pipefail
git clone --branch opt/beat-xeserve https://github.com/WaterBongo/b70-soft-mxfp4.git "$HOME/b70-mxfp4"
cd ~/b70-mxfp4
export PATH="$HOME/.local/bin:$PATH"
uv venv --python 3.12.16 .venv
source ./env.sh
mkdir -p build
grep -E '^(torch|triton-xpu)' benchmarks/m3_results/before.txt > build/xpu.txt
grep -vE '^(torch|triton-xpu)' benchmarks/m3_results/before.txt > build/base.txt
uv pip install --no-deps --default-index https://pypi.org/simple -r build/base.txt
uv pip install --no-deps --default-index https://download.pytorch.org/whl/xpu -r build/xpu.txt
```

Build the vendor baseline, dense kernels, MoE, transfer and inference extensions. The setup script adds pinned model dependencies, downloads the [Intel AutoRound Qwen3 checkpoint](https://huggingface.co/intel-ai/Qwen3-30B-A3B-Instruct-2507-MXFP4-Mixed-CT-AutoRound/tree/c4b3dbe18eeff69eebc02b243b190ab44cbcb3fd) and verifies its 28 files. The checkpoint occupies about 16.4 GiB.

```bash
set -eo pipefail
cd ~/b70-mxfp4
source ./env.sh
benchmarks/build_vendor.sh
for op in decode prefill int8; do scripts/build_kernel.sh "$op"; done
scripts/build_moe.sh
scripts/build_offload.sh
scripts/build_m5.sh
scripts/m3_setup.sh
```

## Verify and reproduce

The six verifier manifests use paths relative to the repository root. The extra `M3_MODEL.sha256` uses filenames relative to the checkpoint, so a single `sha256sum -c verifier/*.sha256` from the root would look in the wrong directory. Run these checks after setup.

```bash
set -eo pipefail
cd ~/b70-mxfp4
source ./env.sh
sha256sum -c verifier/*VERIFIER.sha256
sha256sum -c scripts/*.sha256
model=models/Qwen3-30B-A3B-Instruct-2507-MXFP4-Mixed-CT-AutoRound
manifest="$PWD/verifier/M3_MODEL.sha256"
(cd "$model" && sha256sum -c "$manifest")
python scripts/check_m4_results.py benchmarks/m4_results
python scripts/check_m5_results.py benchmarks/m5_results
python scripts/check_isa_results.py
flock /tmp/b70-mxfp4-gpu.lock python -m pytest -q tests
```

For a fresh M4 evaluation, use the original M4 `main` checkout at `b6492f4` and a non-root account with sufficient pinned memory. The reference holds 40.5 GiB of BF16 experts on the host. The test machine had 122 GiB of RAM. The runner checks GT0 idle residency, takes the shared GPU lock, rebuilds native code and checks hashes before and after each mode. Keep other GPU workloads idle.

```bash
cd ~/b70-mxfp4
source ./env.sh
export M4_OUTPUT="$(mktemp -d "$PWD/build/m4-replay.XXXXXXXX")"
M4_MATH_SEED=518245501 scripts/run_m4.sh
python scripts/check_m4_results.py "$M4_OUTPUT"
```

### Changing expert IDs and host offload (M2-B)

Use [resident routing](mxfp4_dynamic/__init__.py) for changing top-eight IDs when weights fit. The [offload engine](mxfp4_offload/__init__.py) keeps 16 hot slots and two four-expert staging windows per layer by default. It reads IDs back for host scheduling even on a warm cache. See the [API examples and replay commands](USAGE.md#changing-expert-ids-and-host-offload-m2-b).

## Results and limits

| Snapshot | Reports and raw evidence |
| :--- | :--- |
| `m1-done` | [Dense audit](benchmarks/m1_audit.md) · [Tournament](benchmarks/m1_scoreboard.md) · [Integrated dispatcher](benchmarks/m1_combined.md) |
| `m2a-verified` | [MoE audit](benchmarks/m2_audit.md) · [Tournament](benchmarks/m2_scoreboard.md) · [Dispatch](benchmarks/m2_dispatch.md) |
| `m2b-verified` | [Offload audit](benchmarks/m2b_audit.md) · [Transfer and layer timings](benchmarks/m2b_scoreboard.md) |
| `m3-verified` | [Qwen3 performance](benchmarks/m3_report.md) · [Parity and memory audit](benchmarks/m3_audit.md) |
| `m4-verified` | [Accuracy and speculation](benchmarks/m4_report.md) · [Verification audit](benchmarks/m4_audit.md) · [Per-token results](benchmarks/m4_results/) |
| `m5-speed-verified` | [Long decode](benchmarks/m5_speed_report.md) · [M5 audit](benchmarks/m5_speed_audit.md) · [Run evidence](benchmarks/m5_results/) |
| `m5-isa-verified` | [Xe2 ISA report](benchmarks/m5_isa_report.md) · [Machine code and replay](benchmarks/isa_trials/) · [Run evidence](benchmarks/isa_results/) |
| Post-M4 inspection | [Qwen4 feasibility](benchmarks/m4_qwen4.md) · [33-shard header inventory](benchmarks/m4_qwen4_inventory.json) |

The accuracy reference dequantizes the same checkpoint. It does not measure loss against the original unquantized model. All three modes scored 7/8 on coding and 8/8 on tools. The strict 96-token math test scored 0/8 in every mode. A separately locked 512-token final-answer test scored 16/16. These are small local tests. Qwen4 requires a separate text decoder. Two-GPU scaling awaits a second B70.

## License

[MIT](LICENSE) covers this project's code and documentation. External models, datasets and dependencies retain their own licenses. Model weights and corpus files are excluded from Git.
