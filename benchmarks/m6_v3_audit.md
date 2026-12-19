# DeepSeek-V4.1-Flash on B70 · M6 V3 audit

> Historical V3 snapshot at `ed5d44b`. See the [current V4 audit](m6_dsv41_audit.md) for the subsequent results.

**Release blocked by two V3 checks.** The [initial run](m6_v3_results/gates/summary.json) failed the P128 CPU comparison. The [independent repeat](m6_v3_replay/gates/summary.json) reproduced that failure and failed fresh mini seed `1896557589`. Both runs used exactly the same `889a5c5` engine and V3 lock. All five new seeds were kept. The branch remains untagged.

## What the repeat isolated

The required `37f8f4e` logits fix the P128 loss and cosine on these inputs. Both full CPU comparisons returned identical metrics, expert-replacement counts and four-window hashes. At P128 the GPU differs from the IEEE CPU by −1.75749% PPL with 0.99194246 mean cosine. The 512-target result is −0.54394%. Lower loss on this text does not meet either two-sided tolerance.

### Direct device check

A [standalone SYCL probe](m6_v3_replay/device/result.json) used the production flags, `sycl::sqrt` and `dsv::inv_sqrt` from `dsv41_reduce.hpp`. Callbacks supplied the CPU replay's FP32 inputs and returned the B70's outputs to that replay through the layer-1 gate. Matrix reductions and the rest of the forward pass stayed on the CPU. These inputs therefore describe the controlled replay, not a dump of native GPU activations. A separate [IGC inventory](m6_v3_replay/device/isa.csv) and Level Zero trace covered both probe kernels, 19 launches, 128 GRF and zero spills. These launches are excluded from the 43-kernel production count.

| Input and operation | Values | B70 vs default CPU | B70 vs single rounding | B70 vs precise FP32 sequence |
| --- | ---: | ---: | ---: | ---: |
| Seed 0 square root | 1,024 | 207 | 0 | 0 |
| Seed 0 reciprocal root | 1,024 | 0 | 244 | 0 |
| P128 square root, 3 calls | 98,816 | 17,434 | 0 | 0 |
| P128 reciprocal root, 14 calls | 2,560 | 0 | 685 | 0 |

The counts are unequal FP32 results. Every mismatch was one ULP. The production reciprocal expression first rounds the FP32 square root, then divides one by that value in FP32. The V3 reference instead rounds just once after division in FP64. Hardware matched the two-operation sequence everywhere tested. The CPU replay using B70 roots matched the native GPU's two expert sets at all 128 rows and differed in three layer-0 BF16 elements.

[One-site controls](m6_v3_replay/real_controls.json) kept square roots precise and changed only one class of reciprocal roots from two roundings to one. Each control recomputed both full blocks from the same embeddings.

| Single-rounded site | Layer-0 BF16 differences vs IEEE | Layer-0 pre-mix differences vs IEEE | Layer-1 route changes vs GPU | Layer-1 route changes vs IEEE |
| --- | ---: | ---: | --- | --- |
| HC | 0 | 0 | Token 67 | None |
| RMSNorm | 3,813 | 73 | None | Token 67 |
| Engram | 3,813 | 73 | None | Token 67 |

Only the HC switch reproduced the IEEE layer-0 tensors and the first expert change. It left 5,500 BF16 differences at layer 1 relative to the fully single-rounded reference. This establishes a cause of the early split without attributing every subsequent error to it. The GPU's precise division and square root do not implement a single-rounded reciprocal root.

### Fresh seed 1896557589

The [failed fixture](m6_v3_replay/gates/mini7.json) failed again on a [direct retest](m6_v3_replay/retest.json). Every tier produced the same fingerprint, `092339af3eb8d05aba98837fb878b5c597ea5f2b104eba5174119e113adf19da`. Standalone replays of [37f8f4e](m6_v3_replay/seed-base.json) and [the optimized engine](m6_v3_replay/seed-final.json) matched that fingerprint and every locked metric, including the append.

| Check | Cosine | Relative L2 | Result |
| --- | ---: | ---: | --- |
| Layer 4 | 0.99971178 | 0.02456222 | Fail |
| Prefill logits | 0.99971777 | 0.02353918 | Fail |
| Appended logits | 0.99895917 | 0.04561358 | Fail |

With only HC using single-rounded reciprocal roots, the CPU-to-GPU residual difference counts were 0, 6, 32, 3,168 and 3,891 BF16 elements. The first six were at token 9 in layer 1. Using single rounding only in RMSNorm or only in Engram kept every residual element equal to the GPU. Expert sets were unchanged on this seed. CPU index selections and compressed KV values also stayed identical between the two root policies. The failure needs no expert or attention tie. The alternative controls explain the difference and have no role in the release decision.


## How the oracle was chosen

All three captures used the same BOS, 127 corpus tokens, 128 next-token targets, checkpoint, tokenizer and 40 blocks. [Input hashes and layer changes](m6_v3_results/three.json) cover every comparison. The frozen CPU capture was checked by V2 against its reference hashes. The GPU and CPU captures use layer and token indices starting at zero. The new CPU subclass changes only six tensor-root sites in four methods. An AST comparison checks that the rest of each method is unchanged. The GPU capture predates these speed edits.

| A vs B | PPL A | PPL B | Δ vs B | Cosine | Relative L2 | Top-1 Δ / 128 | First layer / token(s) | Expert replacements |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| m6_gpu vs cpu_ieee | 1.71252021 | 1.74315605 | -1.75749% | 0.991942460 | 0.123362762 | 0 | 1 / 67 | 1499 |
| cpu_default vs cpu_ieee | 1.71866820 | 1.74315605 | -1.40480% | 0.992683382 | 0.118081329 | 0 | 1 / 66, 67 | 1457 |
| m6_gpu vs cpu_default | 1.71252021 | 1.71866820 | -0.35772% | 0.990674632 | 0.129428848 | 0 | 1 / 66 | 1448 |

Cosine averages per-token vocabulary cosines. Relative L2 uses B as the reference. The last column counts selected expert IDs lost from B across all layers and tokens, ignoring permutations. All three predict 119/128 targets correctly. Equal top-1 predictions leave the other 129,279 logits unconstrained.

### Separate the two root operations

On PyTorch 2.16.0+xpu with eight CPU threads, `torch.rand(1024, generator=torch.Generator().manual_seed(0))` differed from the FP64-then-FP32 calculation on 207 square roots and 244 reciprocal roots. The maximum difference was one FP32 step. The two-operation calculation also differed from the single-rounded reciprocal on 244 inputs. The exact count depends on the sampled values.

The GPU uses `1.f / sycl::sqrt(x)` with precise division and square root. A rounded square root followed by rounded division can differ from rounding the reciprocal root once. The IEEE CPU policy uses `x.double().sqrt().float()` and `(1.0 / x.double().sqrt()).float()`. No GPU library emulation, midpoint fallback or reference-specific correction was introduced.

Each [CPU ablation](m6_v3_results/root_split.json) starts at the embeddings and stops at the layer-1 router. The two endpoints reproduce the saved layer-0 residual and pre-mix hashes and both ordered route tensors. Columns give layer-0 differing BF16 elements and layer-1 changed token indices relative to each capture. The last two columns are the sixth-to-seventh selection margins in representable FP32 steps.

| CPU replay | BF16 vs default | Tokens | BF16 vs IEEE | Tokens | BF16 vs GPU | Tokens | Gap 66 | Gap 67 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| default | 0 | none | 3813 | 66, 67 | 3 | 66 | 74 | 609 |
| sqrt_only | 0 | 66 | 3813 | 67 | 3 | none | 22 | 1097 |
| rsqrt_only | 3813 | 66, 67 | 0 | none | 3816 | 67 | 114 | 300 |
| two_roundings | 0 | 66 | 3813 | 67 | 3 | none | 22 | 1097 |
| ieee | 3813 | 66, 67 | 0 | none | 3816 | 67 | 546 | 419 |

Changing only the reciprocal root reproduces the 3,813 differences and both route changes relative to the default CPU. Rounding the root before FP32 division reproduces the GPU's first two route sets with three BF16 differences still present at layer 0. This isolates the early sensitivity. It does not assign every later difference to a single instruction.

At layer 1, CPU default to IEEE swaps expert 362 for 83 at token 66 and 322 for 51 at token 67. GPU to IEEE swaps 322 for 51 only at 67. In the [fixed-input gate controls](m6_v3_results/router.json), changing only the gate square root or evaluating its dot products in FP64 and rounding to FP32 leaves the selected sets unchanged. The default and IEEE CPU router inputs already differ in 3,692 and 3,621 of 5,120 channels at those rows. Neither CPU replay has a sixth/seventh tie at either row. The GPU capture records selected IDs only, so it cannot establish the GPU score margin. A GEMM-order-only explanation lacks support.

### End-to-end decision

| Target offset | CPU default | CPU IEEE | M6 GPU | xe stock | M6 vs IEEE | M6 vs stock | Correct IEEE / M6 / stock |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 1.7186682 | 1.7431561 | 1.7125202 | 1.7543496 | -1.7575% | -2.3843% | 119 / 119 / 116 |
| 72231 | — | 9.7276108 | 9.8130966 | 9.8716053 | +0.8788% | -0.5927% | 73 / 69 / 72 |
| 144462 | — | 10.2413508 | 10.4634227 | 10.5992298 | +2.1684% | -1.2813% | 76 / 78 / 77 |
| 216693 | — | 11.8004328 | 11.4026850 | 12.0760831 | -3.3706% | -5.5763% | 59 / 65 / 61 |
| **All 512** | — | 6.7282080 | 6.6916107 | 6.8616108 | -0.5439% | -2.4776% | 327 / 331 / 326 |

The four disjoint windows each have their own BOS. Combined PPL is the exponential of pooled mean negative log likelihood over 512 targets. Together the four CPU replays took 354 s wall time in parallel, with individual durations of 345.7 / 338.0 / 343.3 / 351.4 s. These short samples do not estimate full-corpus quality.

The [new GPU replay](m6_v3_results/gates/cpu_ppl.json) reproduced all four previous FP32 hashes. Its 1.75749% absolute PPL difference at P128 exceeds both the required 0.1% and the 1.40480% CPU-to-CPU observation. Its cosine is also lower than the CPU pair's. One observation provides no general tolerance for a routed model. The 512-target difference of 0.54394% would fail the same threshold. Lower loss than stock on four windows cannot establish numerical equivalence. V3 therefore retains the original two-sided 0.1% P128 bound and 0.999 mean cosine. Neither the seeds nor the gate were changed after scoring the optimized build.

## Locked checks

V3 lock `c92225525e4f4946ffc81c27852e68426ebb11b1951afb07e87a9380c9f0caa1` was committed at `adcd5a9` after exploratory builds and the three-way baseline comparison, before selecting and validating the final production candidate. The V3 lock includes the new oracle, runner and prior manifests. All [nine earlier manifest hashes](m6_v3_results/locks), [their listed files](m6_v3_results/manifest-check.log) and [eight tag refs](m6_v3_results/tags) were verified. The original V1 and V2 verifiers and CPU reference remain frozen. A repository Ruff check flags unused or unsorted imports and dict constructor style in the locked V3 CPU capture and reference files. The unlocked Python changes passed Ruff.

The first run used three fixed and five fresh seeds. Each mini seed must meet cosine ≥ 0.999 and relative L2 ≤ 0.01, including the append, with identical fingerprints for VRAM, host and direct I/O.

| Seed | Source | Lowest cosine | Largest relative L2 | Identical tiers |
| --- | ---: | ---: | ---: | ---: |
| 1234839972 | fixed | 0.99999999999999 | 1.0191e-07 | 3/3 |
| 1470735240 | fixed | 0.99999999999999 | 1.05614e-07 | 3/3 |
| 1867136665 | fixed | 0.99999999999999 | 1.02242e-07 | 3/3 |
| 866511123 | fresh | 0.99999999999999 | 1.1484e-07 | 3/3 |
| 1969546411 | fresh | 1.00000000000000 | 1.00733e-07 | 3/3 |
| 1539045222 | fresh | 0.99999999999981 | 7.60505e-07 | 3/3 |
| 1319735999 | fresh | 1.00000000000000 | 1.00325e-07 | 3/3 |
| 215385175 | fresh | 1.00000000000000 | 9.95707e-08 | 3/3 |

The [repeat suite](m6_v3_replay/gates/summary.json) drew five more distinct seeds. The repeated real-layer and four-window quality receipts matched the first run exactly. The repeated [five argmax comparisons](m6_v3_replay/gates/greedy.json) passed. Its [trace](m6_v3_replay/gates/coverage.json) again recorded 24,431 launches across 43/43 production kernels at 128 GRF and 0 B spills. The [matched decode](m6_v3_replay/decode.json) had no changed rows.

| Seed | Source | Min cosine | Max relative L2 | Identical tiers | Repeat |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1234839972 | fixed | 1.00000000000 | 1.019096e-07 | 3/3 | Pass |
| 1470735240 | fixed | 1.00000000000 | 1.056137e-07 | 3/3 | Pass |
| 1867136665 | fixed | 1.00000000000 | 1.022416e-07 | 3/3 | Pass |
| 1016876184 | fresh | 1.00000000000 | 1.023619e-07 | 3/3 | Pass |
| 350754689 | fresh | 0.99999999795 | 5.870624e-05 | 3/3 | Pass |
| 1962592675 | fresh | 1.00000000000 | 1.050367e-07 | 3/3 | Pass |
| 1896557589 | fresh | 0.99895917008 | 0.04561358 | 3/3 | **Fail** |
| 1256982313 | fresh | 1.00000000000 | 1.009566e-07 | 3/3 | Pass |

The [real-layer tests](m6_v3_results/gates/layers.json) replay each block on its own GPU input and pre-mix at eight tokens. They check both outputs at cosine ≥ 0.9999 and relative L2 ≤ 0.001 plus exact route sets. Layer 14 provides compressed KV, layer 20 supplies eight rows and layer 36 supplies the selection reused at 39. These tests isolate block errors from accumulated trajectory changes.

| Layer | KV rows | Cosine | Relative L2 | Pre-mix cosine | Pre-mix L2 | Route Δ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 0 | 0.99999999999 | 9.712193e-07 | 1.00000000000 | 6.403057e-08 | 0 |
| 1 | 0 | 0.99999989346 | 0.0001005481 | 1.00000000000 | 9.33025e-08 | 0 |
| 14 | 4 | 1.00000000000 | 2.553298e-08 | 1.00000000000 | 1.72702e-08 | 0 |
| 20 | 8 | 1.00000000000 | 0 | 1.00000000000 | 1.923545e-08 | 0 |
| 36 | 8 | 1.00000000000 | 0 | 1.00000000000 | 5.927239e-08 | 0 |
| 39 | 8 | 1.00000000000 | 0 | 1.00000000000 | 1.445183e-09 | 0 |

- [Argmax](m6_v3_results/gates/greedy.json) matched all five host predictions, IDs 420, 112, 10, 145, 264.
- [Level Zero trace union](m6_v3_results/gates/coverage.json) covered 43/43 entries in 24,431 launches, every entry at 128 GRF with 0 B spills. The [ISA inventory](m6_v3_results/final-build/isa.csv) counted 0 `mul acc0` and 0 `macl` in all 23 identified K loops. Across whole entries the counts were 247 and 215. The historical K-loop rule excludes surrounding address and control code. A literal whole-binary zero requirement also fails.
- [27 tests](m6_v3_results/tests-all.log) and the [real storage and fixture checks](m6_v3_results/store-final.log) passed. They cover striped bytes, early readiness, tier eviction, Engram gathering and the opt-in CPU reader.
- [Original](m6_v3_results/base-decode.json) and [optimized](m6_v3_results/final-build/decode.json) GPU-only engines matched all 128 prefill rows, SHA-256 `919ea746859f758af664a60a064614dca53938e83dfc195c4261724bd13b3cf5`. A second digest `b5ac7ea36b79a3f92236ce78d227d225343b5bad2bc5d329ac8b0b1c922689d0` covers the last prefill row plus 128 full-vocabulary decode rows on the same archived continuation. There were zero changed rows. This is a comparison with M6 at `37f8f4e`, independent of stock predictions.

## Five hardware measurements

### 1. Compute, copying and waits

Two independent 32-step PTI 1.2 replays per build used isolated profiling replicas, a P128 prefill and the same archived continuation. The four [base A](m6_v3_results/xray-before/summary.json), [base B](m6_v3_results/xray-repeat/summary.json), [final A](m6_v3_results/xray-after/summary.json) and [final B](m6_v3_results/xray-retake/summary.json) traces selected the same IDs. Each counted 4,836 VRAM, 2,488 host and 356 disk expert hits. Host submission logs, PTI ordinal 1 and the store all report 53,469,020,160 H2D bytes per replay. Times below are milliseconds per step. Overlapping rows are not additive.

| Metric | 37f8f4e A | 37f8f4e B | 889a5c5 A | 889a5c5 B |
| --- | ---: | ---: | ---: | ---: |
| Wall | 162.652 | 126.832 | 126.451 | 128.761 |
| CCS kernels | 41.078 | 40.985 | 36.344 | 36.391 |
| HC inside CCS | 10.644 | 10.620 | 5.573 | 5.591 |
| Expert BCS | 37.364 | 36.622 | 30.542 | 31.351 |
| BCS ∩ CCS | 0.246 | 0.121 | 3.367 | 3.526 |
| Overlapped share of BCS | 0.66% | 0.33% | 11.02% | 11.25% |
| Other GPU copies | 0.287 | 0.282 | 0.399 | 0.393 |
| Direct I/O | 73.625 | 35.414 | 43.985 | 47.691 |
| CPU staging | 33.341 | 38.821 | 40.685 | 39.024 |
| Host hits inside staging | 29.950 | 34.942 | 34.645 | 33.690 |
| Disk fills inside staging | 3.390 | 3.878 | 6.040 | 5.334 |
| Main-thread waits | 146.255 | 113.686 | 109.811 | 112.227 |

The first seven rows below allocate each interval once in table order. The remaining rows are nested, inclusive waits and submission times. The main wait includes GPU execution. The baseline's first direct-read span makes a simple wall-time ratio misleading. The original V2 run measured 0.101 ms overlap and 38.0 ms staging. The two new baseline runs use the original sources recompiled for the same profiler. Use free generation in the [speed report](m6_v3_report.md) for throughput.

| Metric | 37f8f4e A | 37f8f4e B | 889a5c5 A | 889a5c5 B |
| --- | ---: | ---: | ---: | ---: |
| ccs | 41.078 | 40.985 | 36.344 | 36.391 |
| expert_bcs | 37.118 | 36.500 | 27.174 | 27.826 |
| other_copy | 0.287 | 0.282 | 0.398 | 0.392 |
| direct_io | 63.953 | 26.241 | 35.774 | 39.295 |
| packing | 8.705 | 12.043 | 14.746 | 13.044 |
| main_wait | 9.217 | 8.767 | 10.116 | 9.983 |
| rest | 2.294 | 2.014 | 1.899 | 1.830 |
| bcs_wait (inclusive) | 24.392 | 23.062 | 15.417 | 15.673 |
| router_readback (inclusive) | 29.366 | 29.329 | 24.022 | 24.165 |
| wait_warm (inclusive) | 47.780 | 51.138 | 41.419 | 41.479 |
| wait_cold (inclusive) | 66.694 | 30.806 | 41.956 | 44.172 |
| argmax_readback (inclusive) | 2.416 | 2.412 | 2.414 | 2.411 |
| io_submit (inclusive) | 65.684 | 18.564 | 28.471 | 30.457 |

In V2 the DMA thread transformed every cache hit and waited for the whole transfer wave before publishing it. The main queue already launched shared and VRAM experts first. In V3 the first warm slot starts moving after one quarter is staged. The copy thread enqueues the next slot before publishing the preceding completed slot. Each wave has its own descriptor storage through the next router fence. Separate pinned windows allow CPU staging during DMA. The expert sum retains its original order. Cold misses still wait for direct I/O and the next layer's expert choices depend on this layer's output.

Each cache fill writes one striped weight layout and contiguous scales at the original slot displacement. The cold CPU path reads the same stripes. No duplicate weight bank is retained. Warm staging copies contiguous bytes, with streaming stores for aligned large ranges on AVX2 and a portable memcpy fallback. The team grew from eight to twelve CPU workers including the DMA thread. This also affects staging time and CPU use. At ingest it handles scales while the other eleven stripe disjoint tiles. The bank remains 103.999 GiB with two 215.16 MiB pinned windows. The new path removes repeated permutations but still reads and writes 1.462 GB of warm weights per step and synchronizes the copy workers. The [split timing](m6_v3_results/xray-after/staging.json) maps each layer's trailing full slots to its direct reads, 17 weight requests and two scale requests per expert. It reassembles quarter slots, reconciles both tier counts and accounts for every nanosecond of staging. Host hits averaged 32.45 → 34.17 ms per step and cold fills 3.63 → 5.69 ms. These are worker spans that can overlap DMA. The main thread's warm wait fell from 49.46 to 41.45 ms. The redesign reduces the visible wait while increasing the copy workers' time.

The last eight HC outputs formerly used four active lanes and strided loads. The new SIMD16 loop fetches adjacent products, then uses XOR shuffles to feed four ordered chains. An experimental shuffle-only horizontal sum compiled to adjacent pairs, changing 11 of 128 greedy choices in matched decode even though prefill matched. The [isolated HC test](m6_v3_results/hc-controls.json) caught a one-ULP output change. The accepted code stores four partials in local memory and explicitly computes `(0+2)+(1+3)`. The prefill and other HC rows retain their arithmetic.

### 2. Logical matrix bandwidth

| Operator | Base A GB/s | Base B GB/s | Final A GB/s | Final B GB/s | Final mean / 608 | Op ms base → final |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| wq_a | 441.7 | 443.6 | 442.9 | 442.5 | 72.8% | 0.629 → 0.629 |
| wq_b | 569.9 | 569.6 | 569.3 | 569.1 | 93.6% | 2.972 → 2.974 |
| wkv | 203.8 | 204.4 | 204.7 | 203.6 | 33.6% | 0.514 → 0.514 |
| wo_a | 535.6 | 535.7 | 536.0 | 535.8 | 88.1% | 2.553 → 2.553 |
| wo_b | 551.5 | 551.8 | 551.6 | 551.5 | 90.7% | 3.072 → 3.073 |
| shared_moe | 435.8 | 436.9 | 434.9 | 436.5 | 71.7% | 3.335 → 3.340 |
| routed_moe | 493.0 | 493.9 | 475.6 | 475.1 | 78.2% | 9.201 → 9.575 |
| lm_head | 582.9 | 583.4 | 582.9 | 583.4 | 95.9% | 2.270 → 2.270 |

Rates divide logical weight and scale bytes by PTI matrix duration. Scope time also includes other kernels in the operator. No physical DRAM counter was used. Smaller projections and the shared expert remain below peak. Per-expert launches trade some routed bandwidth for earlier overlap. The projection kernels, shared expert and their reduction orders stayed unchanged.

### 3. Direct I/O

| Metric | 37f8f4e A | 37f8f4e B | 889a5c5 A | 889a5c5 B |
| --- | ---: | ---: | ---: | ---: |
| prefill expert | 32.345 / 39.187 | 31.388 / 34.519 | 33.136 / 36.354 | 33.801 / 36.636 |
| prefill engram | 1.260 / 1.434 | 1.263 / 1.443 | 1.262 / 1.449 | 1.271 / 1.438 |
| decode expert | 4.142 / 22.660 | 2.877 / 5.888 | 3.100 / 8.909 | 3.050 / 6.508 |
| decode engram | 0.429 / 0.511 | 0.428 / 0.531 | 0.432 / 0.514 | 0.422 / 0.521 |
| Peak GB/s and avg. queue depth | 6.74 / 886.35 | 6.87 / 824.89 | 6.59 / 852.75 | 6.53 / 876.01 |

Entries are median / p95 batch latency in milliseconds, except the final row which gives separate device-wide maxima from one-second `iostat -xz` samples spanning setup, prefill and decode. At decode, the histogram of submitted io_uring entries per expert batch was 273 × 19 requests, 37 × 38 requests, 3 × 57 requests. Engram used 64 × 48 requests. These are submission counts at separate dependency points. Device queue depth is measured separately by iostat. Each run showed no net increase in resident checkpoint pages from setup to decode end. That endpoint comparison does not rule out transient page residency.

### 4. Host and faults

| Metric | 37f8f4e A | 37f8f4e B | 889a5c5 A | 889a5c5 B |
| --- | ---: | ---: | ---: | ---: |
| CPU user ms/step | 260.784 | 298.170 | 424.410 | 412.955 |
| CPU system ms/step | 91.837 | 43.938 | 58.790 | 62.248 |
| Main waits incl. Engram ms/step | 147.115 | 114.585 | 110.710 | 113.115 |
| Other main-thread ms/step | 15.537 | 12.247 | 15.741 | 15.647 |
| Matrix submission ms/step | 5.339 | 5.736 | 7.790 | 7.779 |
| Minor faults | 263219 | 35313 | 130310 | 112156 |
| Major faults | 1 | 0 | 6 | 0 |
| Voluntary context switches | 49502 | 51838 | 141117 | 141998 |

CPU time sums all workers. Per-process hardware events were unavailable under `perf_event_paranoid=4`. The outer perf runs measured elapsed, user and system time. Decode uses getrusage and host timestamps. The traces contain faults during first touch, including major faults in some runs. Their precise attribution is unavailable.

| Uninstrumented replay | Disk experts | Minor faults | Major faults | Bank RSS Δ GiB | Huge pages Δ GiB | Process swap B |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| cold | 356 | 188450 | 0 | 6.235 | 5.527 | 0 |
| retained | 0 | 0 | 0 | 0.000 | 0.000 | 0 |

The [retained-cache control](m6_v3_results/host.json) repeated the same history in the production engine. It measured zero decode faults. This finding applies to that retained pass only.

### 5. Clock and residency

| Metric | 37f8f4e A | 37f8f4e B | 889a5c5 A | 889a5c5 B |
| --- | ---: | ---: | ---: | ---: |
| Clock samples | 199 | 155 | 154 | 158 |
| MHz min / median / max | 1800 / 2800 / 2800 | 2500 / 2800 / 2800 | 2450 / 2800 / 2800 | 2100 / 2800 / 2800 |
| Mean MHz | 2789.9 | 2798.1 | 2797.7 | 2788.0 |
| Peak throttle flag | 0 | 0 | 0 | 0 |
| Peak process VRAM GiB | 29.2722 | 29.2722 | 29.2724 | 29.2724 |
| GTT range MiB | 454.414 / 454.414 | 454.414 / 454.414 | 454.414 / 454.414 | 454.414 / 454.414 |
| Peak process swap B | 0 | 0 | 0 | 0 |

Xe sysfs and DRM fdinfo are sampled at roughly 25 ms during profiling. VRAM stayed below the 29.5 GiB budget. Sampled GTT and VRAM show no sustained migration cycle. Short events can escape sampling.

## Independent profile repeat

The [before](m6_v3_replay/xray-before/summary.json) and [after](m6_v3_replay/xray-after/summary.json) PTI replicas used the same source hashes and chosen tokens as the initial profiles. Times are per step unless marked p95. Faults cover all 32 steps. Active durations overlap. The disk-read difference is large enough that the wall-time change cannot be attributed to the code alone.

| Fresh 32-step profile | 37f8f4e | 889a5c5 |
| --- | ---: | ---: |
| Wall ms | 134.238 | 114.076 |
| CCS ms | 41.124 | 36.361 |
| HC inside CCS ms | 10.662 | 5.580 |
| Expert BCS ms | 35.516 | 31.539 |
| BCS ∩ CCS ms | 0.050 | 3.688 |
| Host staging ms | 38.165 | 38.319 |
| Of which warm ms | 33.824 | 33.165 |
| Of which cold ms | 4.341 | 5.154 |
| Main-thread warm wait ms | 49.747 | 38.362 |
| Direct I/O ms | 43.521 | 34.060 |
| Expert batch p95 ms | 9.555 | 5.712 |
| wq_a GB/s | 441.7 | 442.7 |
| wkv GB/s | 204.1 | 204.7 |
| shared_moe GB/s | 435.2 | 436.7 |
| routed_moe GB/s | 491.8 | 475.2 |
| lm_head GB/s | 583.3 | 583.4 |
| Process user + system ms | 342.727 | 455.983 |
| Minor faults | 136744 | 9692 |
| Major faults | 0 | 0 |
| Actual clock, mean MHz | 2781.1 | 2785.7 |
| Minimum MHz | 1150 | 1700 |
| Throttle flag, maximum | 0 | 0 |
| VRAM peak GiB | 29.2722 | 29.2724 |
| GTT maximum MiB | 454.414 | 454.414 |
| Maximum swap bytes | 0 | 0 |

## Reproduce on b70

Run in Bash on `b70` in the local worktree with the existing checkpoint, tokenizer, test.txt and PR #200 archive in `~/b70-integration/dsv41-real`. The comparison uses the V2 engine from a separate source tree. The build commands show how to regenerate it. The original measurement used the preserved V2 binary with the hash in `initial.digest`. GPU jobs acquire `/tmp/b70-mxfp4-gpu.lock` internally. Keep the manual lock around the CPU-only checkpoint readers. Use new output paths for each suite.

```bash
cd ~/b70-mxfp4-wt/m6-dsv41
source env.sh
set -eo pipefail
export OMP_NUM_THREADS=8 OMP_WAIT_POLICY=PASSIVE PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=$PWD
unset ZE_ENABLE_TRACING_LAYER
mkdir -p build/m6
out=$(mktemp -d "$PWD/build/m6/recheck-v3.XXXXXXXX")
model="$HOME/b70-mxfp4/models/DeepSeek-V4.1-Flash"
proof=benchmarks/m6_v3_results
sha256sum -c --quiet "$proof/evidence.digest"
sha256sum -c --quiet "$proof/locks"
git show-ref --tags | cmp - "$proof/tags"
git diff --exit-code 37f8f4e -- 'verifier/*.sha256' ':!verifier/M6_V3_VERIFIER.sha256'
git diff --exit-code adcd5a9 -- verifier scripts/run_m6_v3.sh
sha256sum -c --quiet verifier/M6_V3_VERIFIER.sha256
(
  exec 9>/tmp/b70-mxfp4-gpu.lock
  flock 9
  root=$PWD
  for f in verifier/*.sha256; do
    if [[ $f == verifier/M3_MODEL.sha256 ]]; then
      (cd "$HOME/b70-mxfp4/models/Qwen3-30B-A3B-Instruct-2507-MXFP4-Mixed-CT-AutoRound" && sha256sum -c --quiet "$root/$f")
    else
      sha256sum -c --quiet "$f"
    fi
  done
)
bash scripts/build_m6.sh
python scripts/isa_m6.py --check > "$out/isa.csv"
python -m pytest -q tests/test_dsv41*.py tests/test_m6*.py scripts/m6_xray_test.py
bash scripts/check_m6_store.sh "$model"

mkdir "$out/base"
git archive 37f8f4e | tar xf - -C "$out/base"
(cd "$out/base" && export PYTHONPATH=$PWD && bash scripts/build_m6.sh)
python scripts/m6_compare_decode.py --source "$out/base" --capture "$out/gpu0" \
  --out "$out/base-decode.json"
python scripts/m6_compare_decode.py --compare "$out/base-decode.json" --out "$out/final-decode.json"
python scripts/check_m6_oracle.py --prepare --reference "$out/default"
(
  exec 9>/tmp/b70-mxfp4-gpu.lock
  flock 9
  pids=()
  for i in 0 1 2 3; do
    python -u scripts/m6_ieee_capture.py --window "$i" --out "$out/ieee$i" > "$out/ieee$i.log" &
    pids+=("$!")
  done
  for pid in "${pids[@]}"; do wait "$pid"; done
)
python scripts/m6_windows.py stock --out "$out/windows"
python scripts/m6_windows.py m6 --out "$out/windows"
python scripts/m6_windows.py score --cpu "$out/default" --out "$out/windows"
(
  exec 9>/tmp/b70-mxfp4-gpu.lock
  flock 9
  python scripts/m6_threeway.py --default "$out/default" --gpu "$out/gpu0" \
    --cpu "$out" --windows "$out/windows" --out "$out/three.json"
  for probe in router_margin root_split; do
    python "scripts/m6_$probe.py" --default "$out/default/oracle.pt" \
      --ieee "$out/ieee0/oracle.pt" --gpu "$out/gpu0/oracle.pt" --out "$out/$probe.json"
  done
)
status=0
bash scripts/run_m6_v3.sh suite --cpu "$out" --out "$out/gates" || status=$?
cat "$out/gates/summary.json"
python scripts/m6_xray_build.py --source "$out/base" --build "$out/prof-base"
python scripts/m6_xray_build.py --build "$out/prof-final"
for side in base final; do
  for repeat in 1 2; do
    perf stat -x, -o "$out/$side-$repeat.csv" -e duration_time,user_time,system_time -- \
      python scripts/m6_xray.py --build "$out/prof-$side" \
        --out "$out/$side-$repeat" --steps 32 --greedy
    python scripts/m6_staging_report.py "$out/$side-$repeat" > "$out/$side-$repeat/staging.json"
  done
done
python scripts/m6_host_probe.py --out "$out/host.json"
python scripts/bench_m6_v2.py --out "$out/trials" --mode gpu hybrid --repeats 2 --warm 1 --warm-once
sha256sum -c --quiet build/m6/binaries.digest
sha256sum -c --quiet verifier/M6_V3_VERIFIER.sha256
sha256sum -c --quiet "$proof/locks"
git show-ref --tags | cmp - "$proof/tags"
echo "V3 suite status $status"
if (( status )); then echo "Suite failed. Retaining the failed receipts."; fi
```

The full suite exits 1 on this build. The block retains that status in `$status` while collecting the remaining measurements. For an exact single-seed replay use `bash scripts/run_m6_v3.sh mini --seed 215385175 --out "$out/replay.json"`. The full suite always draws five new seeds. The four CPU jobs can also run sequentially. The two stock and M6 window files used for the diagnostic came from the digest-checked V2 archive. The commands above regenerate them from the archived stock harness and the optimized engine. All four M6 hashes were checked independently by V3.

## Reproduce the independent checks

Use the same Bash session and paths created above. The repeat used the original stored captures and the unchanged production binary. On a new machine the preceding commands regenerate them. The isolated root probe is the only additional AOT build. Run its tracer only for that process.

```bash
repeat_dir=$(mktemp -d "$PWD/build/m6/v3-repeat.XXXXXXXX")
sha256sum --quiet -c benchmarks/m6_v3_replay/evidence.digest
sha256sum --quiet -c verifier/M6_V3_VERIFIER.sha256
ZE_ENABLE_TRACING_LAYER=1 python scripts/m6_device_roots.py \
  --gpu "$out/gpu0/oracle.pt" --out "$repeat_dir/device"
python scripts/isa_m6.py "$repeat_dir/device/igc" > "$repeat_dir/device/isa.csv"
python scripts/m6_root_sites.py --ieee "$out/ieee0/oracle.pt" \
  --gpu "$out/gpu0/oracle.pt" --out "$repeat_dir/real_controls.json"
mini_status=0
bash scripts/run_m6_v3.sh mini --seed 1896557589 \
  --out "$repeat_dir/retest.json" || mini_status=$?
cat "$repeat_dir/retest.json"
for side in base final; do
  src=$PWD
  if [[ $side == base ]]; then src="$out/base"; fi
  python scripts/m6_seed_controls.py --source "$src" --seed 1896557589 \
    --receipt "$repeat_dir/retest.json" --out "$repeat_dir/seed-$side.json"
done
echo "Isolated seed status $mini_status"
```

The standalone seed diagnostic compares every recorded layer, pre-mix, route and logit digest against the locked mini fingerprint and checks all seven accuracy metrics. The retest is expected to return 1. The 18 additional generation trials used the same `bench_m6_v2.py` command above with a new output directory. The reference, diagnostics and runs all used eight CPU math threads. The original 8/8 fixture run and the new 7/8 result are both retained.

The review ZIP includes the patch series, original raw trace files, AOT assembly, PTI timelines, iostat, sysfs, timing logs and the checksums needed for offline inspection. Model weights, tensors and shared libraries stay on b70.
