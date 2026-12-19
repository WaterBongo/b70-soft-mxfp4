# DeepSeek-V4.1-Flash on one Arc Pro B70 · M6 V4

**All [V4 gates](m6_v4_results/gates/summary.json) passed.** With a 128-token prompt, GPU-only generation reached **9.13 tok/s cold and 11.07 tok/s warm** over 128 decode steps. Cold time to first token was 17.35 s. The engine is `16be161` on `feat/deepseek-v41-flash`. The [audit](m6_dsv41_audit.md) includes arithmetic controls, the hardware profile and reproduction commands.

## Numerical parity

| WikiText-2 offset | IEEE CPU PPL | V4 GPU PPL | GPU drift | Top-1 differences | Archived xe-serve stock |
| --- | ---: | ---: | ---: | ---: | ---: |
| 0 | 1.74315605 | 1.74315604 | −0.00000112% | 0/128 | 1.75434961 |
| 72,231 | 9.72761085 | 9.72760814 | −0.00002784% | 0/128 | 9.87160531 |
| 144,462 | 10.24135081 | 10.24135093 | +0.00000117% | 0/128 | 10.59922985 |
| 216,693 | 11.80043281 | 11.80043150 | −0.00001110% | 0/128 | 12.07608309 |
| **Pooled** | **6.72820800** | **6.72820735** | **−0.00000972%** | **0/512** | **6.8616108** |

The [four windows](m6_v4_results/gates/cpu_ppl.json) each start from BOS and score 128 next-token targets. Pooling uses the exponential of the mean negative log likelihood. The P128 gate requires two-sided drift ≤ 0.1% and mean cosine ≥ 0.999. The minimum cosine across the four windows exceeded 0.9999999999999. These short windows test parity on the selected inputs. They cannot establish a general quality advantage over xe-serve.

- The B70 [exhaustive check](m6_v4_results/exhaustive/result.json) found zero errors across 2,139,095,039 positive finite FP32 inputs. The [original 2,560 reciprocal roots](m6_v4_results/gates/roots/result.json) went from 685 one-ULP mismatches to zero.
- All nine suite seeds passed on three storage tiers, including `1896557589` and five new draws. Fourteen earlier seeds passed separately. All six real dependency-complete blocks and five device argmax tests passed. The independent replay found no changed residual, pre-mix or routing bits in 160 layer comparisons. Final FP32 logit hashes changed as expected.
- [Level Zero coverage](m6_v4_results/gates/coverage.json) found 43/43 entries, 128 GRF and 0 B spills on 26,063 launches. The 25 hot K-loops contain zero integer `mul acc0` and `macl` instructions. Whole-entry totals are 238 and 214.

## Free generation

**GPU-only default** uses VRAM, host RAM and NVMe for storage. All expert arithmetic runs on the B70.

| Prompt | Cold TTFT s | Cold tg64 | Cold tg128 trials | Cold tg128 median | Warm TTFT s | Warm tg64 | Warm tg128 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 128 | 17.35 | 8.543 | 9.183 / 9.067 | 9.125 | 6.22 | 11.344 | 11.074 |
| 512 | 29.38 | 6.068 | 7.163 / 7.222 | 7.193 | 14.42 | 10.555 | 10.710 |
| 2048 | 53.64 | 4.985 | 6.226 / 6.229 | 6.228 | 36.66 | 9.410 | 9.669 |

**Opt-in hybrid** sends cold decode misses to the CPU. The cache contents can therefore affect token choices.

| Prompt | Cold TTFT s | Cold tg64 | Cold tg128 trials | Cold tg128 median | Warm TTFT s | Warm tg64 | Warm tg128 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 128 | 17.16 | 8.632 | 9.255 / 9.316 | 9.286 | 6.34 | 11.803 | 11.537 |
| 512 | 32.56 | 5.693 | 6.919 / 6.874 | 6.896 | 15.22 | 9.363 | 9.726 |
| 2048 | 53.55 | 5.091 | 6.246 / 6.275 | 6.261 | 36.31 | 9.821 | 10.163 |

[All 18 trials](m6_v4_results/trials/summary.json) used the same checkpoint and production extension. Two fresh processes per mode and prompt started with zero checkpoint pages resident. A retained-cache repeat ran in the first process. The order was GPU, hybrid, hybrid, GPU for P128 and P2048, reversed for P512. TTFT excludes process initialization and model setup. Rates cover the first 64 or 128 synchronized predictions after the first token. Each trial used the shared GPU lock with PTI and Level Zero tracing disabled. Peak [sampled memory](m6_v4_results/runs.json) was 29.272 GiB VRAM, 106.04 GiB RSS and 0.455 GiB GTT. There was no swap.

## Speed comparison

All rates below are tg128 in tokens/s. The old GPU hash was deliberately retired. The [two V3 runs](m6_v3_report.md) and the archived xe-serve PR #200 builds (`af54ae1` and `6f13da2`) can follow different token histories. The xe-serve measurements are cold only. Two trials and one warm turn give limited evidence about run-to-run variation.

| Prompt | xe stock | xe patch | V3 cold A / B | V4 cold | vs xe patch | V3 warm A / B | V4 warm |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 128 | 5.401 | 5.854 | 8.573 / 9.160 | 9.125 | +55.9% | 10.975 / 11.038 | 11.074 |
| 512 | 4.564 | 4.884 | 7.241 / 7.257 | 7.193 | +47.3% | 10.693 / 10.678 | 10.710 |
| 2048 | 4.361 | 4.651 | 6.172 / 6.168 | 6.228 | +33.9% | 9.437 / 9.399 | 9.669 |

### Prefill cost

Ordered FP32 accumulation in both quantized prefill paths preserves the reference reduction order. Decode retains split-K DPAS. The table compares GPU-only cold medians against the V3 repeat. The last column gives the median time from prompt submission through the first token and 128 more predictions, computed per trial.

| Prompt | V3 TTFT s | V4 TTFT s | Added time s | Decode rate change | V4 time for 129 predictions s |
| --- | ---: | ---: | ---: | ---: | ---: |
| 128 | 16.32 | 17.35 | +1.02 | -0.4% | 31.37 |
| 512 | 26.37 | 29.38 | +3.01 | -0.9% | 47.17 |
| 2048 | 44.56 | 53.64 | +9.08 | +1.0% | 74.20 |

The matched-history profile measured 5.591 ms per HC mix step and 36.392 ms of GPU compute, compared with 5.580 and 36.361 ms on V3. Host staging rose from 38.319 to 43.492 ms in that sample.

### Token checks

GPU-only cold and warm outputs were identical at all three lengths. Differences below count IDs out of 129 free-running predictions, including downstream changes after the first split. See the [separate fixed-history comparison](m6_v4_results/matched.json) for the effect of changing arithmetic while holding continuation inputs constant.

| Prompt | GPU vs xe stock, cold | Hybrid vs GPU, cold 1 / cold 2 / warm | Hybrid warm vs cold 1 |
| --- | ---: | ---: | ---: |
| 128 | 72 | 75 / 75 / 75 | 0 |
| 512 | 123 | 123 / 123 / 79 | 122 |
| 2048 | 4 | 4 / 4 / 0 | 4 |
