# Soft MXFP4 on Intel Arc Pro B70

**One Intel Arc Pro B70 · Xe2 BMG-G31 · 32 GB GDDR6 (608 GB/s) · oneAPI 2026.2 · PyTorch 2.16.0+xpu**

Standalone C++/SYCL inference engine for OCP MXFP4 (`E2M1` + `E8M0` per-32 block scales) and MXFP8 (`E4M3FN` + `E8M0`) on a single Intel Arc Pro B70. The SYCL kernels unpack quantized weights in registers and feed Intel XMX through DPAS with **128 GRF and 0 B register spills** across every compiled kernel (**128/128** Qwen3 entries and **43/43** DeepSeek-V4.1-Flash entries). It runs both a resident 30B MoE (`Qwen3-30B-A3B`) up to **894.5 tok/s** and the full **510.3 GB (`476 GiB`) `DeepSeek-V4.1-Flash`** checkpoint at **9.13 cold / 11.07 warm tok/s** on one 32 GB card.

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
| [M5 + ISA · Vocab head](benchmarks/m5_isa_report.md) | **589.80 GB/s (97.0%)** | BF16 lm_head with `.st.uc` streaming vs 608 GB/s GDDR6 peak |
| [M5 + ISA · Code editing](benchmarks/m5_isa_report.md) | **406.2 / 421.4 tok/s** | k=8 through EOS on 512-token (454 tok) / 128-token (77 tok) prompts |
| [M5 + ISA · Dense prefill](benchmarks/m5_isa_report.md) | **106.05 / 133.71 TFLOPS** | BF16 / FP16, 512×8192×8192, 128 GRFs (97.7% of oneMKL) |
| [M6 · DeepSeek-V4.1-Flash (510 GB)](benchmarks/m6_dsv41_report.md) | **9.13 / 11.07 tok/s** | GPU-only cold / warm tg128 at P=128 (+55.9% cold vs patched xe-serve) |
| [M6 · DeepSeek P=512 / P=2048](benchmarks/m6_dsv41_report.md) | **7.19 / 6.23 cold · 10.71 / 9.67 warm** | GPU-only tg128, 29.27 GiB peak VRAM, 0 B swap, 2,800 MHz |
| [M6 · DeepSeek IEEE parity](benchmarks/m6_dsv41_audit.md) | **−0.00000972% PPL · 0/512 diffs** | 4 disjoint WikiText-2 windows (160 layers), 0/2,139,095,039 FP32 `rsqrt` errors |

Dense and MoE bandwidth count logical bytes. MoE counts each active expert's packed weights and scales once per call. The PCIe measurement uses actual payload bytes and synchronized wall time. Token rates above exclude prefill. [Hardware and software](ENVIRONMENT.md) · [Kernel API](USAGE.md) · [Release and PDF reports](https://github.com/WaterBongo/b70-soft-mxfp4/releases/tag/v1.0-m4-verified)

![Dense GEMM and grouped top-eight MoE rooflines against 608 GB/s GDDR6 and the measured oneMKL compute ceiling](benchmarks/plots/roofline.svg)

![Qwen3 decode throughput by expert placement, batch size, prompt length and drafting strategy](benchmarks/plots/throughput.svg)

## DeepSeek-V4.1-Flash (510 GB) on one B70 (M6)

M6 runs the full 48-shard official [`deepseek-ai/DeepSeek-V4.1-Flash`](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash) checkpoint (40 layers, `H=5120`, `I=2304`, 384 routed MXFP4 experts + 1 shared expert, top-6 routing, `[32×32]` UE8M0 FP8 projections, 4-stream Hyper-Connections Sinkhorn mixing, MQA sparse attention with KV compression, and two 94.56 GiB NVMe Engram tables) on a single 32 GB B70 using a 3-tier VRAM → 104 GiB anonymous Host RAM → `io_uring` `O_DIRECT` NVMe expert streamer and Level Zero PCIe Gen 5 DMA. [Speed report](benchmarks/m6_dsv41_report.md) · [V4 verification audit](benchmarks/m6_dsv41_audit.md) · [Allocation budget](benchmarks/m6_dsv41_plan.md)

| Prompt | Cold TTFT s | Cold tg128 (GPU-only) | Warm tg128 (GPU-only) | Cold vs patched xe-serve (PR #200) |
| ---: | ---: | ---: | ---: | ---: |
| 128 | **17.35** (vs 47.40) | **9.13 tok/s** | **11.07 tok/s** | **+55.9%** (2.73× faster TTFT) |
| 512 | **29.38** (vs 57.95) | **7.19 tok/s** | **10.71 tok/s** | **+47.3%** (1.97× faster TTFT) |
| 2,048 | **53.64** (vs 86.51) | **6.23 tok/s** | **9.67 tok/s** | **+33.9%** (1.61× faster TTFT) |

- **Exhaustive hardware arithmetic proof:** `dsv::inv_sqrt` in [csrc/dsv41_reduce.hpp](csrc/dsv41_reduce.hpp) implements single-rounded IEEE-754 `1/sqrt(x)` in pure FP32 FMA (no FP64 dependency, no lookup table). On the B70, [tests/dsv41_rsqrt.cpp](tests/dsv41_rsqrt.cpp) verified **0 errors across all 2,139,095,039 positive finite FP32 bit patterns** against exact integer midpoint bounds.
- **Locked V4 verification (`m6-dsv41-verified`):** 23/23 mini fixture seeds across all three forced tiers (bit-identical fingerprints), 6/6 dependency-complete real layers (`0.0` error), 5/5 GPU argmax parity, **0/512 top-1 differences** and **−0.00000972% pooled WikiText-2 PPL drift** (`6.72820735` vs `6.72820800` IEEE CPU; `6.8616` archived stock xe-serve), and **43/43 kernels at 128 GRF / 0 B spills** with `0/0` `mul acc0 / macl` across all 25 hot K-loops.

```bash
source ./env.sh
bash scripts/build_m6.sh
bash scripts/run_m6_v4.sh suite --cpu build/m6/v3 --out build/m6/v4-check
```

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

## Ten systems findings

| Finding on this Xe2 stack | Implementation and evidence |
| :--- | :--- |
| **1. FP16 unpack can use subnormals.** E2M1 magnitude bits map to binary16 at a scale of 2⁻¹⁴. Restoring the scale after accumulation avoids a lookup table and preserves the 0.5 code. | [DPAS unpack](csrc/dpas.hpp) · [Prefill](csrc/prefill.cpp) · [Gate log](benchmarks/results/score-20261217T092331Z/combined/gates.log) |
| **2. Queue selection matters for DMA.** Ordinary secondary streams showed no overlap in the probe. A dedicated asynchronous Level Zero copy queue overlapped transfers with 89.3% of measured compute time. This fraction describes event spans. | [Copy queue](csrc/copy_queue.cpp) · [Overlap audit](benchmarks/m2b_audit.md) · [PCIe samples](benchmarks/m2b_results/score-20261217T102118Z/pcie/results.json) |
| **3. Trace the whole router.** PyTorch XPU top-k spilled 640 B per layer in batch-eight prefill. Splitting independent rows into groups of at most 128 retained every expert and removed the spill. | [Router](mxfp4_infer/model.py) · [Level Zero tracer](verifier/m2b_trace.cpp) · [Before](benchmarks/m3_results/main-20261217T110217Z/diagnostics.json) · [After](benchmarks/m3_results/main-20261217T110627Z/diagnostics.json) |
| **4. Tune GRFs by tile.** The 128-GRF SYCL decode path combines subgroup-16 DPAS and 2D reads. At 16×8192×28672 FP16 it reached 540.18 GB/s versus 144.29 for Triton-XPU. The [Xe2 ISA sprint](benchmarks/m5_isa_report.md) replaced 256-GRF prefill tiles with 128-GRF tiles sharing cached activation panels. | [Decode](csrc/decode.cpp) · [ISA](benchmarks/results/score-20261217T092720Z/decode-esimd/isa.txt) · [Matched shapes](benchmarks/m1_scoreboard.md) |
| **5. Host work limits decode.** Live device routing removed the resident ID round trip. Combining QKV, folding grouped-query attention and fusing normalization, rotary and KV writes raised batch-one throughput from 47.47 to 108.34 tok/s. | [Device routes](csrc/dynamic.cpp) · [Fused operations](mxfp4_infer/fused.cpp) · [Ablations](benchmarks/m3_report.md#optimization-results) |
| **6. Exact integer dots still face FP32 cancellation.** Replaying the actual stripe order reproduced all 165 INT8 discrepancies. The kernel was closer to FP64 on 162, yet six values missed the combined FP64 tolerance. W4A8 remains experimental. | [INT8](csrc/int8.cpp) · [Replay](scripts/replay_int8.py) · [All coordinates](benchmarks/results/int8_replay.csv) |
| **7. Greedy equivalence depends on reduction order.** Matching single-token split-K partitions and each query's live attention prefix restored identical layer outputs for chunks of 2–9 tokens. All 3,456 tested post-first speculative IDs matched greedy, including repeats. | [Split-K](csrc/dynamic.cpp) · [Verification loop](mxfp4_infer/speculate.py) · [Layer checks](benchmarks/m4_results/tests.log) · [Fresh audit](benchmarks/m4_results/audit.json) |
| **8. Inspect IGC assembly for hidden `mul acc0 / macl` and cache hints.** Replacing BF16 MXFP4 bias multiplies with a SIMD32 `asr` removed every integer accumulator multiply across all 58 Qwen3 and 25 DeepSeek K-loops. Branchless binary16 MXFP8 expansion eliminated 64 `goto`s per loop, and `.st.uc` streaming lifted the BF16 vocabulary head to **589.80 GB/s (97.0% of 608 GB/s)**. | [Xe2 ISA report](benchmarks/m5_isa_report.md) · [Head](csrc/native_head.cpp) · [MXFP8](csrc/mxfp8.cpp) |
| **9. Stripe 16-channel expert tiles once on NVMe ingest.** Striping packed MXFP4 experts for contiguous Xe2 reads lifted DeepSeek routed MoE useful bandwidth **4.5×** (`108.7 → 493.8 GB/s`) and cut GPU compute per decode step from `80.96` to `36.36 ms` while keeping 29.27 GiB VRAM and 0 B swap. | [Store](csrc/dsv41_store.cpp) · [MoE](csrc/dsv41_moe.cpp) · [M6 audit](benchmarks/m6_dsv41_audit.md) |
| **10. Single-rounded FP32 FMA `inv_sqrt` eliminates 1-ULP MoE router cascades.** Double-rounded `1.f / sqrt(x)` disagreed with single-rounded IEEE `1/sqrt(x)` on 685/2,560 real DeepSeek inputs, flipping a Layer-1 expert out of 384. A compensated pure-FP32 FMA sequence passed all **2,139,095,039** positive finite FP32 values with 0 errors and restored `0/512` top-1 agreement across all 160 layers. | [Reduce](csrc/dsv41_reduce.hpp) · [Exhaustive proof](tests/dsv41_rsqrt.cpp) · [M6 V4 audit](benchmarks/m6_dsv41_audit.md) |

## Upstream contributions

Kernel findings from this project were also upstreamed independently:
- [`causalflow-ai/petit-kernel#9`](https://github.com/causalflow-ai/petit-kernel/pull/9) (**merged**) — opt-in `WITH_XPU` Intel Xe2 SYCL backend (`140.08 TFLOP/s` FP16, `118.09 TFLOP/s` BF16, 25/25 kernels 128 GRF / 0 B spills).
- [`SergiioB/xe-serve#200`](https://github.com/SergiioB/xe-serve/pull/200) (**open**) — pure OpenCL `half2` pair-unpack + deferred rescaling for DeepSeek-V4.1-Flash (`0/0` `mul/macl`, `1.41–1.79×` kernel speedup at 128 GRF, `+6.7–8.4%` cold end-to-end gain, bit-exact across 50M logits).

## Build on Linux

Use a B70 host with the [tested Intel stack](ENVIRONMENT.md), a working Xe driver, oneAPI 2026.2 including oneMKL and oneDNN, Level Zero development headers, Bash, Git, `uv`, `curl`, `flock` and `libseccomp.so.2`. The scripts expect `~/b70-mxfp4` and XPU 0. The following commands create a fresh environment. On an existing installation, keep its environment and start at the native builds.

```bash
set -eo pipefail
git clone https://github.com/WaterBongo/b70-soft-mxfp4.git "$HOME/b70-mxfp4"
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
scripts/build_m6.sh
scripts/m3_setup.sh
```

## Verify and reproduce

The verifier manifests use paths relative to the repository root. The extra `M3_MODEL.sha256` uses filenames relative to the checkpoint, so a single `sha256sum -c verifier/*.sha256` from the root would look in the wrong directory. Run these checks after setup.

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
| `m6-dsv41-verified` | [DeepSeek-V4.1-Flash report](benchmarks/m6_dsv41_report.md) · [V4 verification audit](benchmarks/m6_dsv41_audit.md) · [Allocation plan](benchmarks/m6_dsv41_plan.md) |
| Post-M4 inspection | [Qwen4 feasibility](benchmarks/m4_qwen4.md) · [33-shard header inventory](benchmarks/m4_qwen4_inventory.json) |

The M4 accuracy reference dequantizes the same checkpoint; M6 compares against an independent FP32/BF16 IEEE CPU reference. On Qwen3, all three modes scored 7/8 on coding and 8/8 on tools; the strict 96-token math test scored 0/8 while a separately locked 512-token final-answer test scored 16/16. Qwen4 requires a separate text decoder. Two-GPU scaling awaits a second B70.

## License

[MIT](LICENSE) covers this project's code and documentation. External models, datasets and dependencies retain their own licenses. Model weights and corpus files are excluded from Git.
