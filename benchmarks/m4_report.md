# Qwen3-30B-A3B on one Intel Arc Pro B70

**Prompt lookup more than doubled code-editing throughput.** Eight-token drafts delivered 230.84 tokens/s against 107.84 greedy. The same setting slowed general answers by 4.6%. For these workloads, use k=8 for edits with substantial copying, try k=4 for extractive summaries and keep ordinary greedy for open-ended prompts.

All measured speculative sequences and fresh-seed checks matched resident greedy exactly. The BF16 comparison addresses a different question. It measures the effect of the soft MXFP4 implementation using a dense dequantization of the **same mixed checkpoint**. Agreement there is close but not exact. These results do not quantify the accuracy cost of compressing the original unquantized model.

## Accuracy

The [BF16 reference](m4_results/reference.json), [resident runner](m4_results/resident.json) and [16-slot offload runner](m4_results/offload.json) predicted the same 8,192 next-token positions from a fixed prefix of [WikiText-2 raw test](https://huggingface.co/datasets/Salesforce/wikitext). Each window has 512 input tokens. Higher cosine, rank agreement and overlap are better. Lower perplexity and KL are better.

| Execution | Perplexity | Change vs BF16 | Logit cosine | KL in nats | Top one | Same top-five set | Mean top-five overlap |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Dequantized BF16 | 10.40296 | — | 1 | 0 | 100% | 100% | 100% |
| Resident | 10.40228 | −0.0065% | 0.999315 | 0.002500 | 97.46% | 84.00% | 96.76% |
| Offload | 10.39366 | −0.0894% | 0.999297 | 0.002588 | 97.47% | 84.39% | 96.84% |

PPL moved by less than 0.1%. Resident had lower loss on 7 of 16 windows and offload on 9 of 16. There is no clear quality advantage in those small average differences. Peak allocated XPU memory in this evaluation was 17.70 GiB resident and 6.07 GiB offloaded, including all-position logits.

| Greedy task | BF16 | Resident | Offload |
| --- | ---: | ---: | ---: |
| Python functions passing every sandboxed test | 7/8 | 7/8 | 7/8 |
| Strict integer only, 96-token limit | 0/8 | 0/8 | 0/8 |
| Valid tool schemas | 8/8 | 8/8 | 8/8 |
| Correct tool choices, order and exact typed arguments | 8/8 | 8/8 | 8/8 |
| Separate 512-token final-answer math, original problems | 8/8 | 8/8 | 8/8 |
| Same final-answer test, fresh arithmetic scenarios | 8/8 | 8/8 | 8/8 |

Every mode made the same coding mistake, returning the longest run instead of counting runs. The strict math instructions required an integer alone. All modes explained their answers and seven of eight hit the token limit. We preserved these scores and separately locked a longer version allowing work with a single final answer line. The [reference](m4_results/math-reference.json), [resident](m4_results/math-resident.json) and [capped](m4_results/math-offload.json) runs finished every problem before the new limit. No prompt or failed case was discarded.

These small, local scored sets show **no observed task-score loss from emulation**. They cannot establish equivalence for broader workloads. The original 24 raw completion sequences matched BF16 on 20 resident and 18 capped cases, even though all pass/fail decisions agreed.

## Speculative decoding

Each sample starts with a real chat prompt and its first greedy token. The synchronized wall clock covers the next 48 tokens including lookup, grouped verification, rejection, host decisions, rewind and output construction. Six fixed prompts ran once to warm up and three times in rotating order. Rates divide the total emitted IDs by the sum of the per-prompt median durations. Each category has two prompts. [Full transcripts, timings and IDs](m4_results/spec.json) include the slow cases.

| Prompt family | Draft k | Greedy tok/s | Spec tok/s | Speedup | Draft hits / proposed | Hit rate | Rows verified / forward¹ | Tokens emitted / forward |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Code edits | 4 | 107.84 | 211.76 | 1.964× | 60/79 | 75.9% | 3.19 | 2.67 |
| Code edits | 8 | 107.84 | 230.84 | **2.141×** | 65/100 | 65.0% | 4.23 | 3.10 |
| RAG and summary | 4 | 108.10 | 134.41 | 1.243× | 35/87 | 40.2% | 2.43 | 1.57 |
| RAG and summary | 8 | 108.10 | 131.73 | 1.219× | 37/128 | 28.9% | 3.17 | 1.63 |
| General | 4 | 108.30 | 106.35 | 0.982× | 10/60 | 16.7% | 1.70 | 1.12 |
| General | 8 | 108.30 | 103.36 | 0.954× | 10/90 | 11.1% | 2.05 | 1.12 |
| All six | 4 | 108.08 | 139.11 | 1.287× | 105/226 | 46.5% | 2.23 | 1.57 |
| All six | 8 | 108.08 | 138.90 | 1.285× | 112/318 | 35.2% | 2.81 | 1.64 |

¹ Processed rows include the pending token, every proposal including rejected suffixes, and single-token fallbacks. Emitted tokens include corrections and bonuses. Hit counts aggregate one deterministic transcript per prompt. The locked window continues through EOS. The library RAG answer reached EOS at generated token 30 of 49. The other five stayed within the response for all 49 tokens.

![M3 resident and capped throughput beside M4 fixed-length greedy and speculative throughput](plots/throughput.svg)

### Request time with EOS stopping

A [separate locked run](m4_results/live.json) measured the same six prompts through EOS or 49 new IDs, whichever came first. It includes chat formatting, tokenization, KV allocation, prefill, host-visible stopping and final detokenization with the model loaded. In each cell, time is the sum of the per-prompt median durations and rate counts only visible tokens. Every prompt produced the same token IDs across modes and matched the corresponding prefix in the fixed-length trial.

| Workload | Visible tokens | Greedy seconds / tok/s | k=4 seconds / tok/s | k=8 seconds / tok/s |
| --- | ---: | ---: | ---: | ---: |
| Code edits | 98 | 0.964 / 101.69 | 0.518 / 189.36 | 0.480 / 204.09 |
| RAG and summary | 78 | 0.787 / 99.16 | 0.679 / 114.87 | 0.703 / 110.89 |
| General | 98 | 0.947 / 103.48 | 0.951 / 103.00 | 0.977 / 100.31 |
| All | 274 | 2.697 / 101.58 | 2.148 / 127.56 | 2.161 / 126.82 |

Stopping at EOS reduced the RAG gain. Across the six requests, k=4 shortened wall time by 20.4% and k=8 by 19.9%. The two edit prompts account for most of the saving.

## From the roofline to real requests

![Dense GEMM and grouped MoE performance against the B70 bandwidth and compute guide](plots/roofline.svg)

The guide is the smaller of **608 GB/s × arithmetic intensity** and **169.34 TFLOPS**, the best [measured oneMKL BF16 throughput](results/baselines.csv) in the M1 grid. The resulting crossover is about 279 FLOP per logical byte. It is an empirical guide. Dense and routed points use different logical byte counts, and neither is a hardware traffic counter.

| Stage | Measured result | What the number includes |
| --- | --- | --- |
| [M1 dense](m1_combined.md) | 557.38 GB/s FP16, 547.46 GB/s BF16 | M=8, N=8192, K=28672. Input, output, packed weights and scales. FP16 reached 91.7% of 608 GB/s. |
| M1 prefill | 127.85 TFLOPS FP16, 99.47 TFLOPS BF16 | Best respective shapes were 2048×4096×4096 and 512×8192×8192. The INT8 path remains experimental. |
| [M2-A MoE](m2_results/route-20261217T100042Z/results.json) | 556.73 GB/s BF16 | Synthetic prepared top-eight decode, B=8, H=4096, I=1536, 51 distinct experts. Unique expert weights at 91.6% of peak. Excludes schedule construction. |
| [M2-B host transfers](m2b_scoreboard.md) | 56.35 GB/s sustained, 54.55 GB/s large top-eight | Pinned host-to-device payload on PCIe Gen 5 ×16, 256 MiB and 80.22 MB respectively. |
| [M3 resident](m3_report.md) | 108.34 tok/s at B=1, 506.10 aggregate at B=8 | 128-token inputs. Median generation peaks of 17.31 and 17.61 GiB. |
| M3 capped | 44.43 tok/s at B=1, 119.32 aggregate at B=8 | Same 128-token workload with 16 cached experts per layer. Peaks of 5.69 and 5.99 GiB. |

Dense intensity counts 2MNK operations over 17NK/32 + 2M(K+N) bytes. MoE counts 6 × batch × 8 × H × I projection operations over 3 × unique experts × H × I × 17/32 bytes. This explains why a good dense kernel cannot predict token speed by itself. Real decoding also reads attention projections, routers and the language head, updates KV, schedules experts and incurs host overhead.

For Qwen3 a single greedy forward uses 3.422 GB of logical matrix weights. In an [untimed replay](m4_results/bandwidth.json) we counted actual distinct expert IDs in all 48 layers of every timed decode call and matched the recorded tokens and transcripts. Greedy used **369.85 logical GB/s** (60.8% of nominal bandwidth). Drafts of 4 and 8 used **357.63 and 355.97 GB/s** (58.8% and 58.5%). The timing run peaked at 17.32 GiB of XPU tensors. KV, embeddings, norms, activations and repeated physical reads are outside this bandwidth estimate.

On code edits with k=8, grouped verification used 31 target forwards for 96 emitted IDs. Counting a shared expert once per layer and call reduced expert weight bytes by 44.7% relative to processing the same 131 input rows independently. On general prompts, the same setting still needed 86 forwards and processed 176 rows for 96 emitted IDs. The extra work outweighed sharing. **Two-GPU scaling awaits a second B70.** All results here use one card.

## Streaming demo

```bash
~/b70-mxfp4/scripts/demo_b70.sh
```

The [recorded demo](m4_results/demo.json) ran a code-edit prompt in three fresh processes. Each emitted the same 52 visible tokens and EOS. These are single cold requests after loading weights and allocating KV. They include synchronization, detokenization and output to the log. First-use costs make this a different measurement from the warmed repeats above.

| Mode | First token ms | Visible tok/s including prefill | Visible tok/s after first | Peak allocated GiB |
| --- | ---: | ---: | ---: | ---: |
| Resident greedy | 356.5 | 50.86 | 76.58 | 17.24 |
| Offload greedy | 795.2 | 25.64 | 41.36 | 5.62 |
| Resident k=4 | 384.1 | 62.40 | 113.54 | 17.24 |

For the exact protocol, seeds, failures, peak spill checks and reproduction commands, see the [M4 audit](m4_audit.md).
