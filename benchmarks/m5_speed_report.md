# M5 · Long decode on one Intel Arc Pro B70

[Verification and reproduction](m5_speed_audit.md) · [Raw runs](m5_results/) · [Native API](../USAGE.md#native-qwen3-decode-m5)

**155.5 tok/s at B1, 567.2 at B8 and 858.0 at B16** for a 128-token prompt and 128 post-first tokens. Against M4 on the same test these gains are 44%, 21% and 24%. At 512 post-first tokens the rates were 154.4, 528.9 and 780.2. A 512-token code edit with k=8 reached **385.8 tok/s through EOS**, with the same output as greedy.

The serial, B16 and code-edit results exceeded the requested numerical reference points. B8 did not reach 650 tok/s. The [audit](m5_speed_audit.md) records the rejected batched kernel, the final 0 B spill trace, all 113 tests and a 0.03436% PPL difference for single-token decoding at each tested batch size.

## What the comparison measures

The controlled comparison runs M4 and M5 on the **same [Intel Qwen3-30B-A3B-Instruct-2507 mixed checkpoint](https://huggingface.co/intel-ai/Qwen3-30B-A3B-Instruct-2507-MXFP4-Mixed-CT-AutoRound/tree/c4b3dbe18eeff69eebc02b243b190ab44cbcb3fd)**, tokenizer, card, prompts, batches, greedy policy and timer. Both keep all experts resident. M4 holds attention matrices in BF16. M5 reads their original E4M3FN values and group-32 E8M0 scales. Both keep MXFP4 experts and a BF16 vocabulary head.

The [xe-serve v0.15.0 B70 table](https://xecores.com/xe-serve) lists 125.14 serial, 562.87 HTTP C=16 and 298.19 DFlash-2 k=7 short-code tok/s for Qwen4-35B-A3B EXL3 4.17 under [model-card sampling](https://xecores.com/results). These are numerical reference points. Our B16 is a synchronized in-process batch, our decoder is greedy, and our speculation uses prompt lookup. The models, formats, requests and service boundary differ. There was no local xe-serve run on this checkpoint.

## Matched long runs

A cell shows **M4 → M5** aggregate tokens/s and the M5/M4 throughput ratio. The first token belongs to prefill. Each trial then emits exactly the stated number of additional tokens per sequence. The [locked timer](../verifier/m5_speed_verifier.py) uses a 64 MiB flush before prefill, an independent 514-step full-logit continuation, a 32-step warmup for each length and mode, and three measured repetitions. The first ID and prefilled KV prefix are shared via rewind. Each interval ends after device synchronization. Rates use the median elapsed time. Loading, allocation, prefill, the oracle and the two-token continuation check are outside timing. Fixed-budget runs continue after EOS.

### Greedy · independent report prompts

[M4 baseline](m5_results/baseline/) · [B1](m5_results/b1.json) · [B8](m5_results/b8.json) · [B16](m5_results/b16.json)

| Prompt | Generated per row | B1 | B8 | B16 |
| ---: | ---: | ---: | ---: | ---: |
| 128 | 128 | 108.0 → **155.5** (1.44×) | 469.5 → **567.2** (1.21×) | 693.6 → **858.0** (1.24×) |
| 128 | 512 | 105.7 → **154.4** (1.46×) | 443.5 → **528.9** (1.19×) | 645.6 → **780.2** (1.21×) |
| 512 | 128 | 104.0 → **153.7** (1.48×) | 452.5 → **546.0** (1.21×) | 669.2 → **837.1** (1.25×) |
| 512 | 512 | 102.5 → **152.8** (1.49×) | 423.3 → **506.4** (1.20×) | 620.3 → **747.2** (1.20×) |
| 2048 | 128 | 92.8 → **145.9** (1.57×) | 412.6 → **470.3** (1.14×) | 571.6 → **668.8** (1.17×) |
| 2048 | 512 | 91.6 → **145.0** (1.58×) | 383.5 → **442.4** (1.15×) | 535.1 → **608.6** (1.14×) |

M5 improved all 18 greedy cases. At P=2,048, tg512, serial improved 58% over M4. Larger batches still have to move more expert and KV data. B16 cleared 650 tok/s in five of six cells. At the longest prompt and generation length it reached 608.6. B8 peaked at 567.2.

### Code editing · one sequence

The prompt asks for a single multiplier change in a file of similar Python functions. This deliberately tests copying. The three lengths use different numbers of complete functions. Lookup builds an index from the prompt and committed IDs, verifies at most k suggestions plus the pending token in one target call, and emits the matching prefix and a correction or bonus. Timing includes index construction, host transfers, rollback and synchronization. Each trial and two subsequent tokens must agree exactly with independent greedy decoding of that target. [M4 trials](m5_results/baseline/code.json) · [M5 trials](m5_results/code.json)

| Prompt | Generated | Greedy | k=4 | k=8 |
| ---: | ---: | ---: | ---: | ---: |
| 128 | 128 | 107.9 → **155.4** (1.44×) | 265.9 → **352.6** (1.33×) | 310.5 → **411.5** (1.33×) |
| 128 | 512 | 105.9 → **154.4** (1.46×) | 260.2 → **356.7** (1.37×) | 316.8 → **439.1** (1.39×) |
| 512 | 128 | 103.9 → **153.4** (1.48×) | 222.1 → **314.3** (1.42×) | 252.2 → **366.5** (1.45×) |
| 512 | 512 | 102.8 → **152.4** (1.48×) | 199.8 → **287.8** (1.44×) | 221.8 → **328.7** (1.48×) |
| 2048 | 128 | 92.7 → **146.1** (1.58×) | 156.6 → **260.4** (1.66×) | 154.6 → **276.5** (1.79×) |
| 2048 | 512 | 91.7 → **145.3** (1.58×) | 167.6 → **282.2** (1.68×) | 173.7 → **315.6** (1.82×) |

At k=8 the 512-token prompt reached **366.5 tok/s at tg128**, before EOS. On the 2,048-token prompt the same method fell to 276.5 at tg128 and rose to 315.6 at tg512. The 439.1 peak on the shortest prompt includes extensive generation after the edit ended.

The [EOS replay](m5_results/ending.json) locates the first stop at post-first steps **77** and **454** for the 128- and 512-token prompts. The 2,048-token prompt had no stop in 514 steps. Consequently both 128-prompt cells and the 512-prompt tg512 cell include post-EOS generation. The separate [CLI measurement](m5_results/live.json) stops naturally and includes that final EOS. It uses the same 513-token cap including the first token, with no expected length supplied. These wall times include host-visible next-token decisions and exclude prefill and detokenization.

| Prompt | Post-first IDs through EOS | Greedy | k=4 | k=8 |
| ---: | ---: | ---: | ---: | ---: |
| 128 | 77 | 149.1 | 338.1 | **398.0** |
| 512 | 454 | 146.5 | 322.3 | **385.8** |

The actual number of target calls matters as much as the draft length. Each call below includes work on rejected proposals. Speedup uses M5 greedy on the same edit. A code-copy result does not predict performance on unrelated generation.

| Prompt | Generated | k | Calls | Accepted / proposed | Acceptance | IDs per call | Speedup |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 128 | 128 | 4 | 34 | 94 / 112 | 83.9% | 3.76 | 2.27× |
| 128 | 128 | 8 | 25 | 103 / 152 | 67.8% | 5.12 | 2.65× |
| 128 | 512 | 4 | 127 | 385 / 477 | 80.7% | 4.03 | 2.31× |
| 128 | 512 | 8 | 85 | 427 / 617 | 69.2% | 6.02 | 2.84× |
| 512 | 128 | 4 | 35 | 93 / 137 | 67.9% | 3.66 | 2.05× |
| 512 | 128 | 8 | 25 | 103 / 185 | 55.7% | 5.12 | 2.39× |
| 512 | 512 | 4 | 167 | 345 / 509 | 67.8% | 3.07 | 1.89× |
| 512 | 512 | 8 | 128 | 384 / 685 | 56.1% | 4.00 | 2.16× |
| 2048 | 128 | 4 | 39 | 89 / 152 | 58.6% | 3.28 | 1.78× |
| 2048 | 128 | 8 | 29 | 99 / 225 | 44.0% | 4.41 | 1.89× |
| 2048 | 512 | 4 | 143 | 369 / 565 | 65.3% | 3.58 | 1.94× |
| 2048 | 512 | 8 | 101 | 411 / 790 | 52.0% | 5.07 | 2.17× |

## Where time changed

* The [MXFP8 kernel](../csrc/mxfp8.cpp) loads the scale and packed bytes, restores BF16 sign, exponent and fraction in registers, and handles E4M3FN zeros and subnormals explicitly. Xe2 BF16 DPAS consumes the resulting pairs. Fused QKV is 5,120 × 2,048. O is 2,048 × 4,096. [Isolated measurements](m5_results/component/projection.log) across 16 real layers put combined single-row QKV and O at 41.88 µs per layer, down from 71.17 µs with expanded BF16. At 512 rows the same comparison went the other way, 357.93 µs versus 175.29 µs. Long-prompt prefill remains a tradeoff.
* The [native step](../csrc/native.cpp) submits all 48 layers from C++ on one in-order queue. It reuses scratch, writes KV during QK normalization and rotary embedding, evaluates [GQA](../csrc/gqa.cpp) with an identical prefix reduction for each query, selects eight experts, calls resident MXFP4 MoE and fuses the residual with the next normalization. An unquantized [BF16 head](../csrc/native_head.cpp) and device argmax complete a greedy step. One Python-to-C++ call still launches **581 kernels at B1** and **677 on grouped or batched steps**.
* The [submission probe](m5_results/submit.json) at B1 and prompt 128 measured **1.09 ms** host submission and **6.42 ms** synchronized wall time per step for 16 steps. At 128 steps these were **1.17 ms** and **6.44 ms**. The historical [M3 timer](m3_report.md) reported about 7.55 ms of submission over 16 steps. Host and GPU work overlap, so subtracting those submission times from wall time would double count the gain.
* [Captured real routes](m5_results/experiments/real.log) favored eight-row tiles with the serial split-K order. Replaying 48 routed layers at B16 took 11.13 ms versus 13.63 ms for the former 16-row setting in the isolated trial. The final batch path also shares one router weight load across four rows. A faster batched attention variant missed the two-sided PPL gate and was removed. See the [audit](m5_speed_audit.md).

## Weight and cache accounting

Each expert contains three 2,048 × 768 matrices at 17 bytes per 32 weights. At B1 exactly 48 × 8 experts participate. Each attention layer contains 2,048 × 9,216 values at 33 bytes per 32 weights in M5. The following counts are **logical matrix bytes** for one B1 step. They do not measure physical DRAM transfers.

| Component | M4 bytes | M5 bytes |
| --- | ---: | ---: |
| Eight active MXFP4 experts per layer | 962,592,768 | 962,592,768 |
| Attention QKV and O | 1,811,939,328 | 934,281,216 |
| BF16 routers | 25,165,824 | 25,165,824 |
| BF16 vocabulary head | 622,329,856 | 622,329,856 |
| **Total** | **3,422,027,776** | **2,544,369,664** |

This saves **877,658,112 bytes per serial step (25.65%)** and **0.817 GiB of resident weights**. The entire former BF16 attention bank was 1.6875 GiB. Its replacement consumes 0.8701 GiB, including scales. At the rated 608 GB/s the matrix-only ceilings are 177.7 and 239.0 tok/s. They omit cache reads and writes, intermediate buffers, kernel costs and host work.

The resident inventory also includes all 128 experts per layer (15,401,484,288 bytes), the full input embedding (622,329,856 bytes) and 421,888 bytes of normalization parameters. Each input ID accesses one 4,096-byte embedding row. A BF16 K+V position costs 48 × 2 × 4 × 128 × 2 = 98,304 bytes per sequence. The verifier reserves P + 522 positions per row. The [peak statistics](m5_results/b16.json) include allocation and prefill.

Peak XPU memory in GiB, taken over the full run of each mode, including workspace and cache growth. Reserved memory includes the framework allocator's cache. Only B16 among these timing modes uses expandable segments.

| Mode | M4 allocated | M5 allocated | M4 reserved | M5 reserved |
| --- | ---: | ---: | ---: | ---: |
| B1 and code, each | 17.821 | 17.005 | 18.291 | 17.316 |
| B8 | 19.684 | 18.878 | 24.609 | 23.260 |
| B16 | 21.819 | 21.013 | 21.865 | 21.033 |

The [untimed traffic replay](m5_results/traffic.json) reconstructs all 36 measured cases, checks prompt, first-ID and output-plus-suffix digests and captures all 48 layers' live expert IDs per target call. Unique matrix bytes count an expert once per layer per call. Issued matrix bytes count it again for each additional eight-row tile. Both include QKV, O, routers and the vocabulary head per call. The KV column counts each visible key and value once per call, including tentative tokens. Values are decimal GB per emitted ID, averaged across rows. The table samples greedy tg512 and both k=8 lengths. The JSON also includes every other case, tile counts through payload totals, KV writes, normalization weights and embedding row traffic.

| Prompt | Generated | B | k | Mean experts per layer per call | Unique matrices | Issued matrices | Minimum KV reads |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 128 | 512 | 1 | 0 | 8.00 | 2.5444 | 2.5444 | 0.0378 |
| 512 | 512 | 1 | 0 | 8.00 | 2.5444 | 2.5444 | 0.0755 |
| 2048 | 512 | 1 | 0 | 8.00 | 2.5444 | 2.5444 | 0.2265 |
| 128 | 512 | 8 | 0 | 41.82 | 0.8267 | 0.8267 | 0.0378 |
| 512 | 512 | 8 | 0 | 42.18 | 0.8322 | 0.8322 | 0.0755 |
| 2048 | 512 | 8 | 0 | 41.79 | 0.8262 | 0.8262 | 0.2265 |
| 128 | 512 | 16 | 0 | 59.99 | 0.5500 | 0.5525 | 0.0378 |
| 512 | 512 | 16 | 0 | 58.83 | 0.5413 | 0.5447 | 0.0755 |
| 2048 | 512 | 16 | 0 | 59.86 | 0.5490 | 0.5521 | 0.2265 |
| 128 | 128 | 1 | 8 | 28.29 | 0.9737 | 0.9765 | 0.0037 |
| 128 | 512 | 1 | 8 | 32.18 | 0.9055 | 0.9074 | 0.0060 |
| 512 | 128 | 1 | 8 | 32.40 | 1.0703 | 1.0721 | 0.0112 |
| 512 | 512 | 1 | 8 | 25.61 | 1.1659 | 1.1678 | 0.0205 |
| 2048 | 128 | 1 | 8 | 33.76 | 1.2787 | 1.2806 | 0.0472 |
| 2048 | 512 | 1 | 8 | 33.40 | 1.1049 | 1.1067 | 0.0445 |

The paired-head implementation requests a prefix for each pair of query heads, four per KV head. Speculative queries have progressively longer live prefixes. On-chip caching can absorb repeated reads. The two-stage GQA workspace holds 266,240 bytes per target row and is reused across layers. Activation traffic, intermediate reads and writes, allocation overhead and cache effects are outside the matrix totals.
