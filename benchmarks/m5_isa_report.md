# M5 + Xe2 ISA tuning on one Arc Pro B70

[Machine code](isa_trials/xe2-asm.tar.gz) · [Protocol and reproduction](isa_trials/README.md) · [Raw measurements](isa_results/) · [M5 control](m5_speed_report.md)

The resident [Qwen3-30B-A3B-Instruct-2507 checkpoint](https://huggingface.co/intel-ai/Qwen3-30B-A3B-Instruct-2507-MXFP4-Mixed-CT-AutoRound/tree/c4b3dbe18eeff69eebc02b243b190ab44cbcb3fd) kept native MXFP4 experts, MXFP8 attention and a BF16 vocabulary head. **All 36 matched throughput measurements improved over M5** with identical output hashes. B8 peaked at 601.9 tok/s, clearing 600 on the shortest run and falling short of 650.

**Code editing through EOS** rose from [385.8](m5_results/live.json) to [406.2 tok/s](isa_results/live.json) (+5.3%) at k=8 on the 512-token prompt. The decoder generated all 454 post-first tokens, including EOS, without knowing the stopping point. Greedy reached 151.7 and k=4 reached 338.6 tok/s. The 128-token prompt ended after 77 tokens and reached 421.4 tok/s at k=8. M4 has no matching EOS run.

## Long decode on identical inputs

Each cell gives **tg128 / tg512** aggregate tokens/s or relative gain. [M4](m5_results/baseline/) and [M5](m5_results/) use their archived runs. The [locked timer](../verifier/m5_speed_verifier.py) takes the median of three synchronized trials after warmup, excluding prefill and the first token. Fixed budgets continue past EOS. The [full matrix](isa_results/comparison.csv) includes greedy edits and k=4.

| Workload | Prompt | M4 | M5 (433dc17) | M5 + ISA | Gain vs M5 |
| --- | ---: | ---: | ---: | ---: | ---: |
| B1 | 128 | 108.0 / 105.7 | 155.5 / 154.4 | **160.7 / 159.6** | +3.4% / +3.3% |
| B1 | 512 | 104.0 / 102.5 | 153.7 / 152.8 | **158.3 / 157.4** | +3.0% / +3.0% |
| B1 | 2,048 | 92.8 / 91.6 | 145.9 / 145.0 | **151.2 / 150.3** | +3.6% / +3.6% |
| B8 | 128 | 469.5 / 443.5 | 567.2 / 528.9 | **601.9 / 560.9** | +6.1% / +6.0% |
| B8 | 512 | 452.5 / 423.3 | 546.0 / 506.4 | **581.0 / 536.2** | +6.4% / +5.9% |
| B8 | 2,048 | 412.6 / 383.5 | 470.3 / 442.4 | **496.3 / 465.8** | +5.5% / +5.3% |
| B16 | 128 | 693.6 / 645.6 | 858.0 / 780.2 | **894.5 / 816.9** | +4.3% / +4.7% |
| B16 | 512 | 669.2 / 620.3 | 837.1 / 747.2 | **878.9 / 784.3** | +5.0% / +5.0% |
| B16 | 2,048 | 571.6 / 535.1 | 668.8 / 608.6 | **703.6 / 640.4** | +5.2% / +5.2% |
| Code k=8 | 128 | 310.5 / 316.8 | 411.5 / 439.1 | **435.2 / 465.1** | +5.8% / +5.9% |
| Code k=8 | 512 | 252.2 / 221.8 | 366.5 / 328.7 | **387.0 / 346.0** | +5.6% / +5.2% |
| Code k=8 | 2,048 | 154.6 / 173.7 | 276.5 / 315.6 | **288.9 / 329.6** | +4.5% / +4.4% |

The [untimed route replay](isa_results/traffic.json) reproduced M5’s logical byte counts in every case. Each B1 step read 2,544,369,664 matrix bytes, including 622,329,856 for the vocabulary head (24.46%). KV counts are lower bounds.

## M1 prefill and M2 experts

M4 and M5 share dense kernel sources. M4 inherits the [published M1 results](m1_combined.md). [M5](isa_trials/control/m1.json) and [ISA](isa_results/m1.json) were remeasured. [Six additional pairs](isa_trials/control/pairs/) alternated run order. All rates are TFLOPS.

| Activation and M×N×K | M4 inherited | M5 | M5 + ISA | Paired median M5 → ISA |
| --- | ---: | ---: | ---: | ---: |
| BF16 512×8192×8192 | 99.47 | 100.47 | **106.05** | 100.18 → 106.80 |
| BF16 2048×4096×4096 | 98.52 | 98.50 | **103.69** | 97.92 → 102.98 |
| FP16 512×8192×8192 | 125.36 | 125.20 | **133.71** | 122.31 → 132.97 |
| FP16 2048×4096×4096 | 127.85 | 126.83 | **131.52** | 127.27 → 129.22 |

The 256-GRF 64×32 tile needed 128 registers for accumulators alone. Its 64×16 replacement shares activations across eight BF16 or sixteen FP16 subgroups. Doubling the FP16 subgroup count and reducing lookahead from two blocks to one cut two sync instructions and reversed an [initial slowdown](isa_trials/control/first/). IGC reported zero bank conflicts for the new 64×16 kernels, down from 21 BF16 and seven FP16 on the old wide kernels.

Some standalone dense shapes regressed. BF16 fell from 69.73 to 66.67 TFLOPS at M=64 and 73.81 to 70.52 at M=256. At 1×8192×28672 the paired BF16 medians fell from 551.04 to 536.03 GB/s despite a shorter K loop.

M2 passed 28 full and six edge cases per schedule, then repeated with fresh seeds. Large decode and verification reached 462.39–546.96 GB/s [fused](isa_results/m2-fused-score.json) and 439.84–531.94 GB/s [bucketed](isa_results/m2-bucketed-score.json). Only one small case cleared 456 GB/s.

## What IGC emitted

Counts include the backward jump and sync instructions. The [before](isa_trials/m5.csv) and [after](isa_trials/isa.csv) inventories cover every entry in eight compiled components. The [MXFP4 excerpt](isa_trials/fp4/README.md) shows the actual registers.

| Per-subgroup loop | Static instructions M5 → ISA | Integer mul acc0 / macl M5 → ISA |
| --- | ---: | ---: |
| BF16 dense decode, 1 row | 204 → 189 | 16 / 16 → 0 / 0 |
| BF16 dense decode, 8 rows | 214 → 197 | 17 / 17 → 0 / 0 |
| Qwen BF16 gate + up, 1 / 8 rows | 386 / 419 → 353 / 390 | 32 / 32 → 0 / 0 |
| Qwen BF16 down, 1 / 8 rows | 201 / 217 → 184 / 202 | 16 / 16 → 0 / 0 |
| BF16 prefill, 64×16 | 291 → 271 | 17 / 17 → 0 / 0 |
| MXFP8 projection, 1 row | 764 → 213 | 1 / 1 → 0 / 0 |
| MXFP8 projection, 16 rows | 752 → 209 | 2 / 2 → 1 / 1 |
| GQA partial, 2 → 4 heads | 106 → 217 | 0 / 0 → 0 / 0 |

**MXFP4.** A SIMD32 arithmetic shift broadcasts each nonzero flag within its own signed halfword. AND with duplicated bias avoids cross-halfword borrow. **All 58 BF16 MXFP4 loops now have zero `mul` and zero `macl`.** The old 64×32 BF16 loop had 837 static instructions. Its 520-instruction common path already avoided multiply pairs. The 586-instruction high-scale fallback included 32 pairs. At equal coverage the new tiles use 542 BF16 or 360 FP16 instructions versus the old 520 or 333.

**MXFP8.** Replaying the exact predicate on all 192 attention tensors found [48,244 / 1,966,080 QKV misses and 34,634 / 1,572,864 O misses](isa_trials/mxfp8/README.md), or 2.454% and 2.202%. Zeros alone explained 5,612 misses. After a zero-only experiment regressed B1, we used a scaled binary16 register intermediate for every finite E4M3FN code at validated E8M0 scales 10–246. Removing the vote and scalar fallback eliminated all slow-path hits and all 64 `goto` instructions per loop. It uses 32 FP32 scale multiplies. Multi-row kernels retain one scalar address multiply pair. The B1 normal-only path grew from 170 to 213 instructions.

## Isolated measurements

[QKV + O](isa_trials/mxfp8/) is the sum of median µs per layer over sixteen checkpoint layers. Expanded BF16 uses PyTorch linear. The [vocabulary head](isa_trials/head/) streams 622,329,856 bytes per call. GB/s counts logical weight bytes divided by synchronized cold latency, with two fresh seeds and 62 samples per shape.

| Rows | QKV + O M5 → ISA, µs | Expanded BF16, µs | Head M5 → ISA, GB/s | Share of 608 GB/s |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 41.88 → 39.81 | 71.05 | 571.60 → 589.80 | 97.0% |
| 4 | 41.87 → 40.16 | 70.83 | — | — |
| 8 | 41.98 → 39.85 | 70.75 | 560.03 → 578.96 | 95.2% |
| 16 | 41.76 → 38.75 | 70.89 | 551.50 → 571.63 | 94.0% |
| 512 | 362.44 → 260.51 | **180.66** | — | — |

MXFP8 improved at 512 rows but expanded BF16 remained faster. The head uses streaming L1 and uncached L2 loads (`.st.uc`). Doubling K unrolling at B1 and B8 reduced [executed loop instruction counts](isa_trials/head/assembly.csv) from 1,214 to 990 and 798 to 750. B16 stayed at 926. The matched one- and eight-row Qwen BF16 expert kernels use the same hint and specialize the original eight-way gate and two-way down reductions.

[Four-head GQA](isa_trials/gqa/final.jsonl) halves demand KV vector loads per eight query heads, excluding prefetches. Uniform shared-memory loads, single-query prefetch and the same FP32 softmax and 16-way reduction preserve output bits. Median µs per layer over 48 distinct buffers follow. The partial kernel's static bank-conflict count rose from 1 to 9. These compiler counters do not establish hardware stall cycles or actual DRAM traffic.

| Prefix | B1 M5 → ISA | B8 M5 → ISA | B16 M5 → ISA |
| ---: | ---: | ---: | ---: |
| 512 | 8.91 → 8.49 | 30.34 → 22.65 | 57.27 → 40.24 |
| 2048 | 12.70 → 11.53 | 80.72 → 71.15 | 163.70 → 141.45 |

## Verification

The [full run](isa_results/runner.log) used the shared GPU lock and the [`fba3d77` kernel build](isa_results/commit.txt). The tag adds evidence, offline checks and documentation to that build. All 128 IGC entries report 128 GRFs. Level Zero recorded **0 B spills** for [29 M1 launches](isa_results/m1.trace), 4,700 M2 launches across both schedules and [30,188 M5 launches](isa_results/trace.json). Tracing used separate probes outside the timed loops.

- [116 hardware tests passed](isa_results/tests.log). The [fresh-seed audit](isa_results/audit.json) covered 33 prefix cases and nine prompts at both draft lengths.
- WikiText-2 covered 8,192 predictions against [M4 dequantized BF16](m4_results/reference.json), PPL 10.402961. [Serial](isa_results/serial.json) and [B8/B16](isa_results/batches.json) measured 10.399387 (−0.03436%), mean cosine 0.999274. [Prefill](isa_results/prefill.json) measured 10.397137 (−0.05599%), cosine 0.999400. Each logit SHA-256 matched its M5 counterpart.
- The [M1 replay](../scripts/isa_dense_parity.py) matched [M5](isa_results/component/dense-m5.json) across [all 43,483,136 dense outputs](isa_results/component/dense-isa.json) by SHA-256. W4A16 also passed the full FP32 oracle. INT8 now uses the existing 128-GRF tile for all large shapes. Its [supplementary FP32 cancellation caveat](m1_audit.md) still applies.
- The [M5 checker](isa_results/check.log) and [cross-version replay](isa_results/isa-check.log) found zero mismatches. The timed k=4/8 trials matched full-logit greedy for 11,520 generated tokens plus 72 untimed suffix IDs. All 36 prompt, first-token and continuation checks matched M5.
