# M6 numerical parity on one Arc Pro B70

**Verification remains blocked.** Kernel commits `9b8c523` and `8554d23` plus replay tools through `e4f3fd4` descend from `17c48c9` on `feat/deepseek-v41-flash`. The revised build passes the 40-layer P128 CPU replay. The locked layer probe and all three xe-serve trajectories failed. The original checkpoint, pinned WikiText inputs and archived xe-serve logits were reused. All earlier tag references and lock manifests were checked before and after the run. No release tag was created.

## Locked results

- **Mini** — All eight runs passed. The original seeds were 1234839972, 1470735240 and 1867136665. The five fresh seeds were 154532966, 1660797938, 1121784445, 1424517429, 1513153410. All five prefill residuals matched the CPU at each seed. The worst relative L2 was 1.0866057e-07, on the appended token. All three forced storage tiers produced bit-identical fingerprints. [Per-seed results](m6_parity_results/summary.json)
- **Real layers** — Layers 0, 1 and 14 matched the CPU exactly at M8. The locked test failed layer 39 with cosine 0.99175323, pre-mix relative L2 0.013755 and unchanged expert sets. [Locked replay](m6_parity_results/layers.json)
- **Control** — Layer 39 received four stale compressed rows from layer 14. Replaying layers 20 and 36 first supplied the required eight rows and selection. With those dependencies, all six layers matched exactly with zero route differences. This control explains the layer 39 failure and leaves the locked result unchanged. [Same-input replay](m6_parity_results/sources.json)
- **Hardware** — 731,193 traced Level Zero launches, all 39 kernels at 128 GRF, 0 B register spills. None of 24 audited dot-product loops contained integer `mul acc0` or `macl`. All 12 CPU tests passed. The launch count covers the final binary, excluding exploratory probes and the stock engine. [Coverage](m6_parity_results/coverage.json) · [IGC counts](m6_parity_results/isa.csv)

## Independent CPU replay

The freshly recomputed 40-layer CPU oracle matched every stored layer, pre-mix tensor, route and logit bit for bit. The two independent GPU captures produced identical FP32 logits, as did the instrumented run. [CPU replication](m6_parity_results/replication.json) · [All 40 layers](m6_parity_results/oracle.json)

| P128 against CPU | Prior M6 | Revised M6 |
|---|---:|---:|
| Layer 0 relative L2 | 0.00118684 | 0 |
| Full logit relative L2 | 0.12931 | 3.0687953e-07 |
| Mean cosine | 0.9907399 | 0.999999999999952 |
| Top-1 differences / 128 | 1 | 0 |

The numerical limits are 1% relative L2 and cosine at least 0.999. All 40 BF16 residuals and HC pre-mix tensors agreed, with no changed top-six expert sets. FP32 vocabulary dot products retained a small rounding difference. The result covers the P128 prefill. The CPU oracle did not score the subsequent decode tokens.

For the final P128 row, stock and CPU differ by 7.571% relative to stock. All three engines predict token 18844. That one top-1 agreement conceals substantial differences among the rest of the logits.

## WikiText-2 perplexity

A single 128-target diagnostic uses BOS and the first 127 tokens to score tokens 1 through 128. Each row predicts the actual next corpus token, including the final target from the longer pinned prompt. NLL uses FP64 log-sum-exp over all 129,280 vocabulary entries. This short prefix cannot establish corpus-wide quality. [Targets and per-row losses](m6_parity_results/ppl.json)

| Engine | PPL | Top-1 correct / 128 | PPL change vs CPU |
|---|---:|---:|---:|
| Locked CPU | 1.718668197 | 119 | +0.000000% |
| Stock xe-serve af54ae1 | 1.754349609 | 116 | +2.076108% |
| M6 GPU | 1.718667691 | 119 | -0.000029% |

M6 PPL was -2.034% relative to stock, outside the two-sided 0.1% diagnostic tolerance despite its lower loss. Its top-1 predictions matched CPU on all 128 rows. This PPL comparison is supplemental to the locked M6 verifier. Stock used 1,200 GPU expert slots for this all-logits capture to stay inside its budget. Relinking the four archived object files reproduced the pinned stock executable byte for byte. The audit rescored all three raw FP32 captures. The final stock row was bit-identical to the archived stock trajectory. Stock's OpenCL attention rounds unnormalized probabilities to BF16 in 64-key blocks. The CPU reference computes FP32 softmax and multiplies the normalized values in FP32. This is one difference between the references. It does not establish the sole cause of the drift.

**The references disagree on 5 top-1 predictions.** For these same 128 rows, at least one relative logit error must be ≥ 7.119% for any single candidate. The triangle inequality gives this bound as the norm of the CPU–stock difference divided by the sum of their norms. Their ±0.1% PPL acceptance intervals are disjoint too. This bound applies only to the common prefix rows. The locked continuation trajectory below is a separate test.

## Cold matched histories

Each build received the same prefix and the next 128 archived stock tokens. The first prediction plus 128 decode predictions yield 129 comparisons per length. Full logits were traced for correctness. Separate untraced, locked runs used the same binary, cold files with zero resident pages, and host argmax. TTFT starts after initialization. Rates cover the subsequent tokens. One cold trial per length is compared to the archived two-run patched xe-serve averages. This controls token history but leaves routing, cache sizes and model arithmetic free to differ.

| P | Prior → revised top-1 differences / 129 | Revised relative L2 | Mean cosine | TTFT s | tg64 tok/s | tg128 tok/s | tg128 vs PR #200 | tg128 vs prior M6 |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| [128](m6_parity_results/traj128.json) | 11 → 10 | 15.820% | 0.9862968 | 18.71 | 6.670 | 6.798 | +16.1% | -6.6% |
| [512](m6_parity_results/traj512.json) | 6 → 8 | 16.954% | 0.9846173 | 33.44 | 4.691 | 5.510 | +12.8% | -5.9% |
| [2048](m6_parity_results/traj2048.json) | 0 → 0 | 12.469% | 0.9923973 | 68.52 | 4.253 | 5.008 | +7.7% | -5.3% |

All three locked trajectories failed the logit gate. The patched xe-serve baselines were 5.854, 4.884 and 4.651 tok/s for P128, P512 and P2048. Prior M6 measured 7.278, 5.856 and 5.288 tok/s respectively. The matched runs use GPU execution for every expert. The optional CPU-cold path remains disabled. No system speed tuning was included.

## What caused the first divergences

1. **Indexer.** The locked PyTorch code rounds the dots and head weights to BF16. The product and the output of the sum are also BF16. It calls `.float()` after that sum. The updated kernel preserves those boundaries, accumulates the head contributions in FP32 in CPU order, and maps signed zeros to the same ranking key. At seed 1234839972 (`m01`), every valid selected position in layers 1 through 4 already agreed before the change. The real Layer 0 has no compressed index at any prompt length.
2. **Router.** The first material `m01` divergence was expert 54 at zero-based token 6 in layer 2. A coefficient changed from 0.24978817999362946 on CPU to 0.24978816509246826 on GPU. That one FP32 step changed a quantized activation and 55 BF16 expert outputs. Replacing native log2 alone left this coefficient and the failing result unchanged. The repair combines thresholded softplus, a compensated positive-domain log1p, ordered prefill projection, CPU reduction order for the six weights, precise device division and square root, and the same SiLU rounding boundaries.
3. **Layer 0.** The original M8 GPU residual exactly matches the first eight rows of its M128 run. The original CPU reference changes its GEMM and softmax reductions with matrix shape. The same eight GPU rows had relative L2 6.4791e-5 against the isolated CPU replay, but only 5.4912e-6 against the first eight CPU rows of M128. Those eight rows account for 65.57% of CPU residual energy. The M128 increase came from additional rows and error amplification through attention, rounding and requantization. The GPU used the same kernel on both sides of row 9.

### Controlled bisection

These are cumulative instrumented forward passes. Counts are differing Layer 0 BF16 residual elements among 2,621,440 at P128. Both metrics use the same CPU prefix.

| Change | Differences | Relative L2 |
|---|---:|---:|
| Original M6 | 189,695 | 1.187e-3 |
| SYCL log1p only | 189,695 | 1.187e-3 |
| Normalize before multiplying values, precise attention and index order | 124,885 | 1.124e-3 |
| Ordered attention, vector exp and precise divide/sqrt | 39,711 | 3.468e-4 |
| Correct HC tail and router projection | 37,727 | 3.455e-4 |
| FP8 DPAS panel boundaries | 6 | 2.725e-6 |
| FP4 panel boundaries | 3 | 2.375e-6 |
| Recompute FP8 dots near BF16 midpoints | 0 | 0 |

The [bisection ledger](m6_parity_results/bisect.json) includes intermediate builds, output hashes, and counts of index selection differences against the locked oracle. Only valid positions in each causal row were compared.

### Later layers

- The host vector square root can differ from a correctly rounded FP32 square root by one ULP. With the same projected Engram keys and values, using the correctly rounded GPU result changed 38 BF16 outputs in layer 1, including six at token 31. Five KV elements changed at that token, affecting subsequent queries. Replaying CPU rounding removed all 38 differences in this probe.
- The engine constructs a 4 MiB table from the local CPU vector math library once per process. It evaluates all FP32 mantissas in [1, 4) and packs signed corrections using two bits each. The table uses no checkpoint, input tokens, oracle tensors or saved output. It applies to the router and Engram square roots. RoPE angles are also precomputed on the host. The token loop stays in native code.
- With the Engram discrepancy removed, the next observed split was in routed down projections. One product sum at layer 1, token 1, expert 382, channel 2777 was 9.9687490463 vs 9.9687509537. They fall on opposite sides of the BF16 midpoint, yielding 9.9375 vs 10.0. Replaying FP4 dots near a midpoint fixed this case.
- At layer 5, token 0, channel 3874 of the grouped `wo_a` projection, K = 4096. Splitting the final 256 products into two groups of 128 yielded the exact BF16 midpoint 0.0447998046875. The CPU used 192 then 64, giving 0.0447998009622097, one FP32 ULP below. The rounded results were 0.044921875 and 0.044677734375. One requantized input changed 480 elements of `wo_b`. Keeping complete 192-element panels through the long projection corrected that split. Short K = 256 still uses 128 + 128.
- The FP8 refinement window grows from 8 to 512 FP32 ULPs at smaller magnitudes to account for cancellation. Routed FP4 prefill rechecks within 64 ULPs. Both are heuristics. Single-token split-K reductions are unchanged. The 128-row replay cannot guarantee exactness on arbitrary inputs or longer continuations.

### How the fixes propagated

The diagnostic builds below used the same input IDs and CPU replay. They capture intermediate tensors, so only the final uninstrumented build was used for timings. Full layer counts, build hashes and the isolated layer 5 measurement are in the [bisection ledger](m6_parity_results/bisect.json).

| Prefill arithmetic | First differing residual | First changed route | P128 logit relative L2 |
|---|---:|---:|---:|
| Original panel tail, 8 ULPs | 5 | 7 | 11.355% |
| Corrected panel tail, 8 ULPs | 14 | 16 | 6.073% |
| Corrected panel tail, 64 ULPs | 27 | 29 | 5.473% |
| Adaptive FP8, 8 ULPs for routed FP4 | 14, one BF16 element | None | 3.069e-7 |
| Adaptive FP8, 64 ULPs for routed FP4 | None | None | 3.069e-7 |

## Interpretation

Keep the existing locks and withhold the release tag. The two reference engines differ enough that a single implementation cannot satisfy both PPL intervals on this sample. The layer-39 dependency issue is independent of that disagreement. A future verifier revision could run the full dependency chain and measure CPU parity on continuation rows before using stock xe-serve solely as a speed comparator. No such change was made here.

## Reproduction

From the isolated worktree with the existing official checkpoint and archived stock build, run `bash scripts/run_m6_parity.sh`. The script prints a new output directory, rebuilds the engine, runs the original locks and retains negative results. The final cross-check exits nonzero on failed gates. All GPU runners acquire `/tmp/b70-mxfp4-gpu.lock`. The raw traces and compiler output are in the companion review archive. No model weights or full vocabulary dumps are included.
