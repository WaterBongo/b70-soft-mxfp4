# DeepSeek-V4.1-Flash on one Arc Pro B70 · M6 v2

**Release blocked by CPU parity.** The GPU-only engine improved cold tg128 by +47.2%, +43.0% and +30.9% over archived xe-serve PR #200 at prompts of 128, 512 and 2,048 tokens. It passed all eight fixtures, all six dependency-complete layers and full spill coverage. P128 perplexity drifted −0.3577% from the CPU reference and mean logit cosine fell to 0.990675. Both miss the [locked V2 criteria](m6_dsv41_audit.md). No release tag was created.

## WikiText-2 quality

| Token offset or subset | CPU PPL | M6 PPL | Stock PPL | M6 correct | Stock correct | M6 vs stock top-1 differences |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 1.718668 | 1.712520 | 1.754350 | 119 | 116 | 5 |
| 72,231 | — | 9.813097 | 9.871605 | 69 | 72 | 11 |
| 144,462 | — | 10.463423 | 10.599230 | 78 | 77 | 8 |
| 216,693 | — | 11.402685 | 12.076083 | 65 | 61 | 13 |
| New 384 | — | 10.539718 | 10.810922 | 212 | 210 | 32 |
| All 512 | — | 6.691611 | 6.861611 | 331 | 326 | 37 |

Four disjoint windows each start with BOS and score 128 teacher-forced targets. Offsets were fixed by corpus length. The pooled scores exponentiate the mean token loss. The [score](m6_v2_results/windows/scores.json) covers only these 512 targets. A dash means the CPU was evaluated only on the locked first window. M6 had lower PPL than stock on all four windows, -2.478% overall and -2.509% on the three new windows.

On the first window the CPU and M6 agreed on every top choice. The CPU is the correctness oracle. Stock `af54ae1` had +2.0761% drift, 0.989019 cosine and five different choices relative to CPU. The measurements do not isolate a single cause for stock's drift.

## End-to-end generation

TTFT is in seconds, excluding engine initialization. tg64 and tg128 measure tokens/s across the first 64 and 128 synchronized decode calls after TTFT. Change compares cold tg128 with patched `6f13da2`. Free generation uses each engine's own history. The first prediction plus 128 decode decisions gives 129 output IDs.

| Prompt | Engine | Cold TTFT | tg64 | tg128 | vs PR | Warm TTFT | tg64 warm | tg128 warm |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 128 | xe-serve stock | 48.11 | 5.219 | 5.401 | — | — | — | — |
| 128 | xe-serve PR #200 | 47.40 | 5.643 | 5.854 | — | — | — | — |
| 128 | M6 GPU | 15.51 | 8.425 | 8.619 | +47.2% | 6.00 | 10.363 | 9.942 |
| 128 | M6 hybrid | 15.53 | 9.118 | 9.426 | +61.0% | 6.16 | 10.844 | 10.321 |
| 512 | xe-serve stock | 61.24 | 3.888 | 4.564 | — | — | — | — |
| 512 | xe-serve PR #200 | 57.95 | 4.119 | 4.884 | — | — | — | — |
| 512 | M6 GPU | 25.56 | 5.912 | 6.984 | +43.0% | 13.70 | 9.391 | 9.716 |
| 512 | M6 hybrid | 25.50 | 6.434 | 7.434 | +52.2% | 13.62 | 9.230 | 9.435 |
| 2048 | xe-serve stock | 98.68 | 3.710 | 4.361 | — | — | — | — |
| 2048 | xe-serve PR #200 | 86.51 | 3.921 | 4.651 | — | — | — | — |
| 2048 | M6 GPU | 43.99 | 5.045 | 6.088 | +30.9% | 31.53 | 8.445 | 8.604 |
| 2048 | M6 hybrid | 43.89 | 5.585 | 6.619 | +42.3% | 31.32 | 8.813 | 9.109 |

The [timing ledger](m6_v2_results/trials/summary.json) uses medians of two cold trials per engine and length. Each M6 trial ran in a fresh process under the shared B70 lock after idle and zero-resident-page checks. With A for GPU and B for hybrid the order was ABBA at P128 and P2048 and BAAB at P512. The separate host fault probe ran under the lock between the P128 and P512 groups. One warm trial per mode and length repeats the request on the first engine instance with sequence state reset and both caches retained. The xe-serve results come from the hashed AB/BA archive on this host. They were recorded earlier, with two cold trials per build and prompt. The builds were not interleaved with M6. Two runs show variation but provide little statistical power.

### Same token history

| Prompt | 5019a49 tg128 | V2 TTFT | V2 tg64 | V2 tg128 | vs 5019a49 | vs PR | Different from stock / 129 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 128 | 6.798 | 15.51 | 8.304 | 8.665 | +27.5% | +48.0% | 11 |
| 512 | 5.510 | 25.63 | 5.861 | 6.934 | +25.8% | +42.0% | 4 |
| 2048 | 5.008 | 43.68 | 5.017 | 6.065 | +21.1% | +30.4% | 0 |

One independent cold [matched replay](m6_v2_results/matched/summary.json) per prompt feeds the same 128 archived stock continuations to the engine. Every step still computes a vocabulary prediction. This controls text history, though the expert routes and cache capacity can differ. The earlier M6 measurement read back full logits. V2 transfers the four-byte token winner. Exact stock token equality on one history cannot establish logit parity.

### Run variation and process peaks

| Prompt | Engine | TTFT 1 | TTFT 2 | tg128 1 | tg128 2 | VRAM GiB | RSS GiB | GTT GiB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 128 | M6 GPU | 15.52 | 15.49 | 8.489 | 8.750 | 29.272 | 106.04 | 0.450 |
| 128 | M6 hybrid | 15.55 | 15.51 | 9.350 | 9.502 | 29.272 | 106.04 | 0.454 |
| 512 | M6 GPU | 25.59 | 25.53 | 6.983 | 6.985 | 29.272 | 106.04 | 0.454 |
| 512 | M6 hybrid | 25.56 | 25.45 | 7.371 | 7.497 | 29.272 | 106.04 | 0.446 |
| 2048 | M6 GPU | 44.26 | 43.72 | 6.085 | 6.092 | 29.272 | 106.04 | 0.444 |
| 2048 | M6 hybrid | 43.97 | 43.80 | 6.618 | 6.620 | 29.272 | 106.04 | 0.459 |

Peak sampled M6 VRAM was 29.272 GiB against a 29.5 GiB cap. No trial process swapped. RSS and DRM GTT may overlap. The engine derives the VRAM budget from Level Zero memory size, the runtime allocation plan and guard space. Host capacity accounts for available RAM and cgroup v2 ancestor limits, leaving at least 8 GiB headroom at sizing time. Limits are 29.5 GiB device and 104 GiB host bank. This host allocated 1,158 device and 5,937 host slots. xe-serve used 1,213 device and 4,568 pinned host slots. The CPU gathers embedding rows, stages expert tiles and coordinates I/O in both M6 modes. All expert math runs on the B70 in the default mode.

### Decode traffic and repeatability

Shares are VRAM / host RAM / NVMe percentages among 30,720 expert decisions per trial. Read and DMA volumes cover cold decode expert traffic. Mismatch counts cover 129 predictions.

| Prompt | Engine | Cold % | Warm % | Read GiB | DMA GiB | Cold vs stock | Warm vs cold |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 128 | M6 GPU | 66.2 / 28.5 / 5.2 | 67.6 / 29.2 / 3.2 | 28.22 | 181.63 | 90 | 0 |
| 128 | M6 hybrid | 67.4 / 27.9 / 4.7 | 69.1 / 27.4 / 3.5 | 25.52 | 150.06 | 89 | 57 |
| 512 | M6 GPU | 64.5 / 26.4 / 9.1 | 66.1 / 30.9 / 3.0 | 48.77 | 190.94 | 116 | 0 |
| 512 | M6 hybrid | 63.3 / 27.4 / 9.3 | 66.0 / 30.0 / 3.9 | 49.80 | 147.39 | 119 | 92 |
| 2048 | M6 GPU | 64.5 / 23.2 / 12.2 | 65.3 / 30.3 / 4.4 | 65.79 | 190.71 | 0 | 0 |
| 2048 | M6 hybrid | 63.3 / 24.7 / 12.0 | 65.6 / 30.2 / 4.2 | 64.69 | 132.74 | 102 | 102 |

Both cold repetitions produced identical predictions within each mode. GPU-only warm predictions matched cold at every length. Hybrid uses an eight-thread CPU expert kernel on single-token NVMe misses. Different reduction order can change decisions as the cache fills. **Hybrid stays opt-in** and its rates cannot be claimed as CPU-verified.

| Hybrid prompt | Cold vs GPU | Warm vs GPU | Cold repeat differences | Warm vs own cold |
| --- | ---: | ---: | ---: | ---: |
| 128 | 49 | 47 | 0 | 57 |
| 512 | 92 | 0 | 0 | 92 |
| 2048 | 102 | 0 | 0 | 102 |

## What changed

- Removed the host math-library lookup and adaptive midpoint replays. The P128 vocabulary logits were bit-identical before and after the speed changes, with the same CPU disagreement.
- Expert staging now stripes the packed weights for contiguous Xe2 reads. Two pinned windows overlap packing and DMA. Reused FP8 activations, ordered parallel RMS and HC reductions, and device argmax remove work from the decode loop.
- On the matched 32-step PTI sample, routed expert throughput rose from 108.7 to 493.8 useful GB/s. Compute time fell from 80.96 to 41.00 ms/step and profiled wall time from 158.54 to 130.02 ms/step. Transfer and direct I/O remain the largest exposed costs. See the [five measurements, scope limits and reproduction commands](m6_dsv41_audit.md).
