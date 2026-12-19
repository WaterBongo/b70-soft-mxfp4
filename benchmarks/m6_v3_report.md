# DeepSeek-V4.1-Flash on one Arc Pro B70

> Historical V3 snapshot at `ed5d44b`. See the [current V4 report](m6_dsv41_report.md) for the subsequent results.

**M6 remains unverified.** The repeat on `feat/deepseek-v41-flash` reproduced the 40-layer quality failure and found a second blocker in fresh seed `1896557589`. Both `37f8f4e` and the optimized `889a5c5` binary reproduce this seed's exact fingerprint across their matched replays. The [locked repeat](m6_v3_replay/gates/summary.json) passed 7/8 mini seeds, 6/6 dependency-complete real layers, 5/5 argmax checks and 43/43 kernel coverage at 128 GRF and 0 B spills. The original P128 SHA-256 and all 129 matched-history vocabulary rows remain unchanged. No tag was created.

**The first route change depends on HC normalization.** The B70 computes a rounded square root followed by rounded division. A standalone device probe matched that sequence on every tested input. It differed from the single-rounded CPU reciprocal root on 685 of 2,560 real inputs. Changing only HC reciprocal-root rounding in the CPU control reproduced the first real expert change and the failed mini metrics. The mini failure occurred with zero expert changes. See the [root analysis and exact replay commands](m6_v3_audit.md).

## Independent generation repeat

[Another 18 trials](m6_v3_replay/trials/summary.json) repeated the original protocol with the same engine digest and archived PR #200 comparator. Each cold number is the median of two trials. Warm is one repeat with the expert cache retained. Rates are tokens/s. Every matched mode and trial reproduced the original token IDs, including the hybrid differences between cold and warm. Peak sampled VRAM was 29.272 GiB with zero process swap.

| Prompt | Mode | Cold TTFT s | tg64 | tg128 | vs PR tg128 | Warm TTFT s | tg64 | tg128 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 128 | GPU only | 16.322 | 8.920 | 9.160 | +56.5% | 5.939 | 11.545 | 11.038 |
| 128 | Hybrid | 16.372 | 9.082 | 9.560 | +63.3% | 6.142 | 11.900 | 10.994 |
| 512 | GPU only | 26.365 | 6.046 | 7.257 | +48.6% | 13.704 | 10.382 | 10.678 |
| 512 | Hybrid | 26.371 | 6.114 | 7.209 | +47.6% | 13.640 | 9.955 | 10.104 |
| 2048 | GPU only | 44.562 | 5.010 | 6.168 | +32.6% | 31.486 | 9.257 | 9.399 |
| 2048 | Hybrid | 44.604 | 5.156 | 6.296 | +35.4% | 31.336 | 9.265 | 9.726 |

### Both rounds together

Four cold measurements and two warm measurements per length and mode. The table uses the median of individual cold samples and the mean of both warm samples. The V2 comparison is the archived `37f8f4e` baseline. Lower TTFT is better. Disk service times varied between runs, so small differences should be treated cautiously.

| Prompt | Mode | Cold tg128 | vs V2 | Warm tg128 | vs V2 | Cold TTFT s | vs V2 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 128 | GPU only | 8.943 | +3.8% | 11.007 | +10.7% | 16.31 | +5.2% |
| 128 | Hybrid | 9.153 | -2.9% | 11.008 | +6.7% | 16.29 | +4.9% |
| 512 | GPU only | 7.248 | +3.8% | 10.686 | +10.0% | 26.76 | +4.7% |
| 512 | Hybrid | 7.189 | -3.3% | 10.061 | +6.6% | 26.83 | +5.2% |
| 2048 | GPU only | 6.172 | +1.4% | 9.418 | +9.5% | 44.66 | +1.5% |
| 2048 | Hybrid | 6.307 | -4.7% | 9.716 | +6.7% | 44.70 | +1.9% |

## First generation round

GPU-only cold tg128 changed by -0.5%, +3.7%, +1.4% versus `37f8f4e` at P128, P512 and P2048. Warm changes were +10.4%, +10.1%, +9.7%. Cold TTFT changed by +5.2%, +6.2%, +2.5%, where lower is better. Hybrid cold tg128 fell by 5.6%, 3.4% and 4.7% versus V2. Against the archived xe-serve PR #200 patch, cold GPU-only rates changed by +46.4%, +48.3%, +32.7%.

| Prompt | Engine | Cold TTFT s | tg64 | tg128 | vs PR | vs V2 | Warm TTFT s | Warm tg64 | Warm tg128 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 128 | xe stock af54ae1 | 48.11 | 5.219 | 5.401 | — | — | — | — | — |
| 128 | xe PR 6f13da2 | 47.40 | 5.643 | 5.854 | — | — | — | — | — |
| 128 | GPU only | 16.31 | 7.896 | 8.573 | +46.4% | -0.5% | 5.92 | 11.521 | 10.975 |
| 128 | Hybrid | 16.19 | 7.977 | 8.900 | +52.0% | -5.6% | 6.14 | 11.876 | 11.021 |
| 512 | xe stock af54ae1 | 61.24 | 3.888 | 4.564 | — | — | — | — | — |
| 512 | xe PR 6f13da2 | 57.95 | 4.119 | 4.884 | — | — | — | — | — |
| 512 | GPU only | 27.14 | 6.018 | 7.241 | +48.3% | +3.7% | 13.63 | 10.438 | 10.693 |
| 512 | Hybrid | 27.19 | 6.061 | 7.184 | +47.1% | -3.4% | 13.70 | 9.932 | 10.017 |
| 2048 | xe stock af54ae1 | 98.68 | 3.710 | 4.361 | — | — | — | — | — |
| 2048 | xe PR 6f13da2 | 86.51 | 3.921 | 4.651 | — | — | — | — | — |
| 2048 | GPU only | 45.09 | 5.007 | 6.172 | +32.7% | +1.4% | 31.50 | 9.332 | 9.437 |
| 2048 | Hybrid | 44.75 | 5.191 | 6.308 | +35.6% | -4.7% | 31.33 | 9.277 | 9.706 |

TTFT begins with the prompt and excludes initialization. Rates are tokens/s for the first 64 or 128 synchronized steps after the first prediction. Percentage columns compare cold tg128. Each M6 row uses the median of two fresh processes and one retained-cache repeat in the first process. The [PR #200 measurements](m6_v3_results/trials/summary.json) are archived cold results. The [V2 baseline](m6_v3_results/v2-trials.json) uses the corresponding mode. Different free-running histories, SSD variability and two cold samples limit speedup claims. There is no archived warm xe-serve measurement here.

[Per-run records](m6_v3_results/runs.json) include GT idle checks, zero resident checkpoint pages before each cold start, tier traffic and memory. Runs held `/tmp/b70-mxfp4-gpu.lock`. GPU and hybrid alternated in ABBA order for P128 and P2048, BAAB for P512. No PTI or Level Zero tracing was enabled during scoring.

| Prompt | Mode | TTFT s 1 / 2 | tg64 1 / 2 | tg128 1 / 2 | V2 TTFT s | V2 cold tg128 | V2 warm tg128 | VRAM GiB | RSS GiB | GTT GiB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 128 | GPU only | 16.323 / 16.307 | 7.531 / 8.261 | 8.361 / 8.785 | 15.51 | 8.619 | 9.942 | 29.272 | 106.03 | 0.454 |
| 128 | Hybrid | 16.139 / 16.236 | 7.898 / 8.057 | 8.854 / 8.945 | 15.53 | 9.426 | 10.321 | 29.272 | 106.04 | 0.455 |
| 512 | GPU only | 27.172 / 27.112 | 6.008 / 6.028 | 7.236 / 7.246 | 25.56 | 6.984 | 9.716 | 29.272 | 106.03 | 0.446 |
| 512 | Hybrid | 27.142 / 27.233 | 6.016 / 6.105 | 7.139 / 7.229 | 25.50 | 7.434 | 9.435 | 29.272 | 106.04 | 0.448 |
| 2048 | GPU only | 45.476 / 44.706 | 5.010 / 5.003 | 6.170 / 6.174 | 43.99 | 6.088 | 8.604 | 29.272 | 106.03 | 0.455 |
| 2048 | Hybrid | 44.693 / 44.800 | 5.186 / 5.196 | 6.294 / 6.322 | 43.89 | 6.619 | 9.109 | 29.272 | 106.03 | 0.450 |

Peak sampled process VRAM was 29.272 GiB, under 29.5 GiB. All processes reported zero swap. Peak RSS and GTT may overlap. Each run allocated a 103.999 GiB host expert bank. The engine sizes host and device pools at runtime.

### Token comparisons

All 18 runs reproduced the corresponding V2 token IDs. GPU-only predictions were invariant across cold and warm trials. Hybrid changed 57, 92 and 102 IDs between the cold and warm trials, as in V2. Counts are different greedy IDs out of 129. The last two columns list cold 1 / cold 2 / warm. Hybrid computes cold misses on the CPU, so changing residency can change the continuation. It is opt-in. Free-running comparisons count downstream changes after the first differing choice.

| Prompt | Mode | Cold vs xe 1 / 2 | Cold 2 vs 1 | Warm vs cold 1 | vs GPU | vs same V2 run |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 128 | GPU only | 90 / 90 | 0 | 0 | — | 0 / 0 / 0 |
| 128 | Hybrid | 89 / 89 | 0 | 57 | 49 / 49 / 47 | 0 / 0 / 0 |
| 512 | GPU only | 116 / 116 | 0 | 0 | — | 0 / 0 / 0 |
| 512 | Hybrid | 119 / 119 | 0 | 92 | 92 / 92 / 0 | 0 / 0 / 0 |
| 2048 | GPU only | 0 / 0 | 0 | 0 | — | 0 / 0 / 0 |
| 2048 | Hybrid | 102 / 102 | 0 | 102 | 102 / 102 / 0 | 0 / 0 / 0 |

## Numerical result

| Target offset | CPU default | CPU IEEE | M6 GPU | xe stock | M6 vs IEEE | M6 vs stock | Correct IEEE / M6 / stock |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 1.7186682 | 1.7431561 | 1.7125202 | 1.7543496 | -1.7575% | -2.3843% | 119 / 119 / 116 |
| 72231 | — | 9.7276108 | 9.8130966 | 9.8716053 | +0.8788% | -0.5927% | 73 / 69 / 72 |
| 144462 | — | 10.2413508 | 10.4634227 | 10.5992298 | +2.1684% | -1.2813% | 76 / 78 / 77 |
| 216693 | — | 11.8004328 | 11.4026850 | 12.0760831 | -3.3706% | -5.5763% | 59 / 65 / 61 |
| **All 512** | — | 6.7282080 | 6.6916107 | 6.8616108 | -0.5439% | -2.4776% | 327 / 331 / 326 |

The four windows score 128 targets each. Only the first has a default CPU comparison. All four have independent IEEE CPU results. The locked P128 comparison gave 0.99194246 mean cosine and −1.75749% PPL drift. The gates require 0.999 and at most 0.1% in either direction. The 512-target result also misses 0.1%. Swapping only the CPU reciprocal-root rounding reproduces both layer-1 expert changes between CPU implementations. The measured boundaries have nonzero gaps. This evidence does not support a GEMM tie exception or a wider tolerance.

The first full run passed all eight seeds. Its repeat passed seven. Both passed all six dependency-complete blocks and five argmax checks. All 43 entries ran at 128 GRF with zero register spills. The 23 K loops have zero `mul acc0` and `macl` instructions. The complete entries have 247 and 215, respectively.

## Where the time went

The independent 32-step repeat measured 10.662 → 5.580 ms for HC and 0.050 → 3.688 ms for DMA/compute overlap. CPU staging measured 38.165 → 38.319 ms. The original four profiles follow.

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

Times are ms/step over matched 32-step replays, except the overlap fraction. HC fell from 10.632 to 5.582 ms with ordered SIMD16 loads and a four-value local-memory sum. Starting BCS on the first quarter of a warm slot and publishing completed experts increased overlap from 0.183 to 3.446 ms. Warm staging still costs more than the old path on average. Pre-striping removes repeated transposes but adds work at ingestion. The main thread spends less time waiting for warm slots. Disk latency varies substantially between replays.

See the [audit](m6_v3_audit.md) for the three-way logit and route comparison, five CPU ablations, exact timing attribution, operation bandwidth, disk queues, faults, clocks, residency, lock files and reproduction commands.
