# M4-A verification record

## Chain of custody

The B70 checkout began at `m3-verified` (`53b8eb1`). Commit `3692b63` locked [the evaluator](../verifier/m4_eval_verifier.py), independent reference, sandbox, task set, speculative transcript validation, corpus preparation and tracing dependencies in [M4_VERIFIER.sha256](../verifier/M4_VERIFIER.sha256). The evaluator digest is `1efea5b3030af11c26d5561b09dcb88374efdd2b604a7fd53f965683a4d09947`. The [28 checkpoint file hashes](../verifier/M3_MODEL.sha256) cover the pinned [Intel model](https://huggingface.co/intel-ai/Qwen3-30B-A3B-Instruct-2507-MXFP4-Mixed-CT-AutoRound/tree/c4b3dbe18eeff69eebc02b243b190ab44cbcb3fd). See [checkpoint checks](m4_results/checkpoint.log) and [preflight](m4_results/preflight.log).

- The only M4 implementation branch, `m4/spec`, started from the lock. Its first grouped target was `49e4e80`. We evaluated resident and offload quality at `7b43101` against the independent reference from `3692b63`. The only subsequent worktree edits added tests, a stream guard and removed excess CLI/demo KV allocation. [Worktree](m4_results/worktree.native) and [rebuilt main](m4_results/native.sha256) native hashes match byte for byte. The verifier tree has no subsequent changes.
- A fresh-seed audit at `49c38ee` passed [37 tests](m4_results/contender-tests.log) and [speculative transcript checks](m4_results/contender-audit.json). After the stream and allocation fixes in `310e8d5`, main merged at `ede2201`. [Main tests](m4_results/tests.log) repeat the suite and check the wrong-stream early-exit case. The [run script](../scripts/run_m4.sh) holds the common GPU lock, checks idle residency before each mode and checks the manifest chain and native hashes before and after each run. No other worktree benchmarks run concurrently.
- The original strict math test had no correct outputs in the reference run. We kept every original score and independently locked [a supplemental scorer](../scripts/M4_MATH.sha256) at `4e0cab7` before drawing seed 518245501 or running that test. The [untimed traffic replay](../scripts/M4_BANDWIDTH.sha256) was separately locked at `7cd2cdf` before measured trials. Neither changed the primary gate.

## What the accuracy measurements cover

The [corpus script](../scripts/m4_corpus.sh) downloads [WikiText-2 raw test](https://huggingface.co/datasets/Salesforce/wikitext/tree/b08601e04326c79dfdd32d625aee71d232d685c3/wikitext-2-raw-v1), orders rows by file position and joins all 4,358 rows with two LF characters. The checkpoint tokenizer emits 299,078 IDs with no special tokens. We take IDs 0 through 8192 and score 16 disjoint 512-input windows against the next 512 labels, resetting context at each window. The SHA-256 of the 8,193 little-endian signed 64-bit IDs is `5430704c3855da296f063a677dfd43f6e2c13c68f6b32fe0441a6b2342bd2b55`. The result is a fixed prefix benchmark, unsuitable for comparison with full-split sliding-window leaderboards.

[The BF16 reference](../verifier/m4_reference.py) reads the original tensors and uses M3's independent PyTorch dequantization, Hugging Face attention and explicit expert loops. It streams full layers for corpus scoring. Greedy reference generation runs left-padded prompts together with causal and padding masks, corrected rotary positions and a dynamic cache. It retains 12 layers of dense experts on XPU and 36 in pinned host memory. This is an accuracy baseline. It does not time a hypothetical fully resident 56.87 GiB BF16 model. Both candidate paths run batch one, free of reference routes, hidden states and next-token hints.

All 151,936 logits per position are finite and exactly representable in BF16. The 2,489,319,424-byte reference matrix is local scratch. Its SHA-256 is `9ea7d5b5530d8d92dd8b3dcbbeae88a97a1c4149430561af37b103d51cb32f8c`. Candidate scoring checks the digest before comparing in FP64. PPL is exp(mean token NLL), cosine is on raw logits and KL is reference-to-candidate in nats. Top one uses argmax. Top five reports exact set equality and mean intersection size divided by five, using the same CPU top-k procedure for ties. The raw JSON retains a vector per metric. The largest single-position KL was 0.13556 resident and 0.41512 offloaded. Maximum absolute logit gaps were 10.9375 and 10.6875. Mean metrics can hide individual disagreements.

[Tasks and tests](../verifier/m4_tasks.py) are fixed local exercises, not official HumanEval, MBPP or GSM8K scores. All three modes receive identical chat-template IDs with real function schemas and no test cases or oracle fields. Each coding answer runs in an isolated unprivileged Python child. A fail-closed syscall filter, AST and built-in allowlists, resource limits and a wall timeout constrain execution. Only the parent has expected results. The [scorer self-test](m4_results/scorer-self-test.log) includes adversarial submissions and an attempted file open. JSON tools are parsed, never executed. Duplicate keys, unknown properties and wrong argument types fail. Exact correctness also requires the expected order, call count, names and values.

## Greedy equivalence and spill accounting

Prompt lookup indexes only the prompt and previously committed IDs. It drafts from the latest match of up to eight tokens, limits one-token matches to one suggestion and falls back to greedy when no successor is known. At most k candidates follow the pending token in a single forward. All positions receive target logits. The decoder emits the matching prefix and one target correction or bonus. It rewinds to the prior position plus the committed input count. Uncommitted KV writes cannot be attended and are overwritten on reuse. The final emitted ID stays pending. EOS-aware streaming and the fixed-work timing mode share this logic.

A development comparison found that using the normal multi-row split-K order could change final greedy IDs. A single masked SDPA over the draft also differed from the single-token attention geometry. The fix preserves each query's exact greedy prefix and grouped-query attention shape, while batching the projections, router, all MoE rows and head. The optional `match_decode` argument selects the same K partitions as eight assignments (eight groups for gate/up and two for down). It leaves expert counts, tile capacity, work size, scales and every output column intact. There is no per-accepted-token replay. Tests compare every hidden element and head logit at lengths 2 through 9 against serial single-token calls. Speculation is restricted to fused resident Qwen3. Offloaded greedy uses its own verified path.

The verifier records position, length and output geometry for every target call. Untimed trials additionally save the actual inputs and independent output argmaxes to check each draft, prefix, correction and fallback. Timed runs include CPU lookup construction, host transfers and synchronization, plus this lightweight call logging. Every repetition must match greedy for the first token, all 48 generated IDs and two subsequent KV continuation IDs. The latter are checked outside the timed interval. The verifier requires real grouped forwards and rejections at both k values. Output identity is established for the tested prompts, seeds and stack.

[Resident](m4_results/probe.json) and [capped](m4_results/probe-offload.json) Level Zero probes covered real 512-row all-logit prefill, ordinary decode and cached chunks of 2 through 9 rows. Across 13,598 and 21,168 launches respectively, maximum reported spill was **0 B**. The capped probes traced 19,710,590,976 bytes sourced from pinned expert banks. The [dynamic](m4_results/dynamic-igc.log) and [fused](m4_results/infer-igc.log) builds reported 128 GRF. Tracing was disabled during performance runs. These probes sample the target inference paths and make no claim about every shape or the BF16 reference.

## Final parity and timing controls

| Run | Seed | Result |
| --- | ---: | --- |
| [Resident local and full parity](m4_results/parity.json) | 911728049 | Worst isolated MoE relative L2 0.00002768, full cosine 0.999813, 8/8 top one and 7/8 exact top five |
| [Offload local and full parity](m4_results/parity-offload.json) | 207608382 | Worst isolated MoE relative L2 0.00002743, full cosine 0.999658, 8/8 top one and 7/8 exact top five |
| [Primary speculative run](m4_results/spec.json) | 42317 | 54 speculative sequences including warmups, zero mismatches |
| [Fresh speculative audit](m4_results/audit.json) | 767707966 | 18 speculative sequences, zero mismatches |
| [Fresh chunk test](m4_results/tests.log) | 1846113936 | Identical layer outputs and logits for eight chunk lengths and prefix lengths from 31 to 287 |

The local MoE threshold is 0.001 on identical activations. Accumulated hidden states differ from the independent reference after 48 layers. Final hidden relative L2 was 0.0704 resident and 0.0688 offloaded. Full-model parity is measured separately on logits. Speculative identity is relative to the resident greedy implementation only.

Measured runs clear 64 MiB and synchronize before prefill. Timing starts after the first greedy token and another synchronization. Each prompt has a warmup and three measured repetitions per mode in rotating order. Timer completion waits for the XPU. All 3,456 post-first IDs across the 72 main speculative sequences agreed with greedy, as did 144 continuation IDs. This count includes repeats, six fixed prompts and two sets of three seeded prompts. Per-k detailed coverage for the primary run included 162 and 152 grouped calls respectively with 106 rejections each. Fresh cases had 165 and 155 grouped calls with 109 and 110 rejections.

One measured prompt hit EOS before the 48-step budget. The fixed-work protocol and its results remain unchanged. We separately pinned [an EOS-aware timer](../scripts/M4_LIVE.sha256) in `9b04059` before running it. All six original prompts were repeated with identical stopping rules for all modes. The [supplementary results](m4_results/live.json) include time to generate and detokenize the entire capped response. No archived target outputs are opened until after those measurements finish. The [one-command demo](../scripts/demo_b70.sh) starts each mode in its own process. Display and EOS costs are included. It excludes loading and KV allocation.

## Reproduction on the prepared B70

The [M3 setup](../README.md) supplies the pinned environment, native M1 and M2 extensions, vendor library and checkpoint. The runner rebuilds dynamic MoE, fused inference and the Level Zero tracer. The corpus downloader uses isolated DuckDB and checks both hashes. Keep raw logits and model files local.

```bash
cd ~/b70-mxfp4
source ./env.sh
sha256sum -c verifier/M4_VERIFIER.sha256
for file in scripts/M4_*.sha256; do sha256sum -c "$file"; done
export M4_OUTPUT="$(mktemp -d)"
M4_MATH_SEED=518245501 scripts/run_m4.sh
python scripts/check_m4_results.py "$M4_OUTPUT"
python scripts/m4_plots.py "$M4_OUTPUT/spec.json"
scripts/demo_b70.sh
```

Without a math seed override the runner draws a fresh seed once for all three math modes. Parity, spill, chunk and speculative audit seeds are always fresh. To check the archived run without loading any weights, use `python3 scripts/check_m4_results.py benchmarks/m4_results`. The [reference preflight](m4_results/reference.preflight), [candidate preflight](m4_results/worktree.preflight) and [math reference preflight](m4_results/math-reference.preflight) cover the initial direct runs. The remaining modes ran through the merged runner, followed by the [separately locked EOS pass](m4_results/live.preflight). A fresh invocation runs all modes in sequence.
