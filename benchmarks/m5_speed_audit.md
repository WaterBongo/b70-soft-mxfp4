# M5 audit · One Intel Arc Pro B70

[Speed and byte accounting](m5_speed_report.md) · [Machine-readable evidence](m5_results/) · [CPU checker](../scripts/check_m5_results.py)

## Chain of custody

The sprint branched from `b6492f4` on `opt/beat-xeserve`. Commit `63c9d5d` added the [speed verifier](../verifier/m5_speed_verifier.py) and [M5 manifest](../verifier/M5_VERIFIER.sha256) before any implementation changes. The evaluator SHA-256 is `aa3689fc202ddfb0dc592ff4706238b90d2b66f911e6c091af489fb0ea8c2b42`. The M5 manifest pins the M4 chain, supplementary M4 manifests, prompt lookup, idle check and archived BF16 reference record. The verifier tree is unchanged since that lock.

| Evidence | Commit | What was fixed |
| --- | --- | --- |
| [M4 control](m5_results/baseline/) | `488b4ff` | Original implementation and [M4 native digests](m5_results/baseline/native.sha256), run through M5's long timer |
| [Traffic lock](../scripts/M5_TRAFFIC.sha256) | `6c50113` | Untimed replay, live route capture, matrix and KV accounting |
| [Batch quality lock](../scripts/M5_BATCH.sha256) | `195ac7c` | Teacher forcing through the B8 and B16 decode paths |
| [M5 candidate](m5_results/commit.txt) | `7dc844f` | Final model code, kernels, builds, runner and tests |
| [Final binaries](m5_results/native.sha256) | `7dc844f` | SHA-256 of all inference extensions and the Level Zero tracer |

The GPU ran one job at a time under `/tmp/b70-mxfp4-gpu.lock`. The [runner](../scripts/run_m5.sh) verifies the checkout, all manifests and native digests around each gate and requires at least 90% GT0 idle residency over a 250 ms interval before starting. See the [baseline preflight](m5_results/baseline/preflight.log), [candidate preflight](m5_results/preflight.log) and [28 checkpoint file checks](m5_results/checkpoint.log). The pinned [Intel AutoRound checkpoint](https://huggingface.co/intel-ai/Qwen3-30B-A3B-Instruct-2507-MXFP4-Mixed-CT-AutoRound/tree/c4b3dbe18eeff69eebc02b243b190ab44cbcb3fd) remained local. All model work used XPU 0, BF16 activations, live top-eight expert routing and resident weights.

The first M4 B16 control stopped producing progress at the 2,048-token prefix with about 31.7 GiB of driver-reported VRAM resident. We terminated it, preserved the [incomplete rows](m5_results/experiments/incomplete-m4-b16/) and excluded the entire run. The complete B16 control and candidate share [the same allocator setting](m5_results/baseline/b16.env), `PYTORCH_ALLOC_CONF=expandable_segments:True`. The M5 audit and traffic replay also use this setting. The verifier, inputs, sequence lengths and repetition counts remained fixed.

## Quality against independent BF16

The [M4 reference](../verifier/m4_reference.py) independently dequantizes this same checkpoint. Its 2,489,319,424-byte matrix of 8,192 × 151,936 BF16 logits has SHA-256 `9ea7d5b5530d8d92dd8b3dcbbeae88a97a1c4149430561af37b103d51cb32f8c`. Each comparison checks this digest. The [M4 corpus scorer](../verifier/m4_eval_verifier.py) uses the pinned WikiText-2 raw test prefix, 16 disjoint 512-input windows and the following token as each label. It resets context per window, checks all logits for finiteness and BF16 representation and calculates metrics in FP64. Cosine is the mean over positions. The PPL gate uses the absolute relative difference. This measures implementation drift from dequantized mixed weights. It cannot estimate the compression loss relative to an original unquantized checkpoint.

| Scored path | PPL | Relative difference | Mean cosine | Top-1 agreement | Seed |
| --- | ---: | ---: | ---: | ---: | ---: |
| [M4 BF16](m4_results/reference.json) | 10.402961 | — | — | — | — |
| [Prefill](m5_results/prefill.json) | 10.397137 | -0.05599% | 0.99939951 | 97.46% | 267906134 |
| [B1](m5_results/serial.json) | 10.399387 | -0.03436% | 0.99927420 | 97.67% | 137465491 |
| [B8](m5_results/batches.json) | 10.399387 | -0.03436% | 0.99927420 | 97.67% | 123427110 |
| [B16](m5_results/batches.json) | 10.399387 | -0.03436% | 0.99927420 | 97.67% | 123427110 |

A [rejected candidate](m5_results/experiments/rejected-5da31d2/batches.json) at `5da31d2` used a separate four-head DPAS attention reduction for B8 and B16. It passed the serial and prefill comparisons but both batched PPLs were 10.39033, a reduction of 0.1214% from the reference. The tolerance is two-sided. We discarded that kernel and restored the same two-head, 16-way FP32 reduction tree for all batch sizes. The only source change between these candidates was [GQA](../csrc/gqa.cpp). We rebuilt the native extension, reused the unchanged MXFP8, fused prefill and dynamic MoE binaries and repeated the tests. No threshold changed.

The B1, B8 and B16 runs have the same 2.49 GB logit digest, `72d2243925af9f71fdf93d82ac076dcaefdb6fcc5d5b7a1070c07146e19a177d`. The batch supplement draws and records its own fresh seed in `batches.json`. The corpus inputs are fixed for all runs.

The primary gate runs both a 512-row prefill and all 8,192 sequential teacher-forced positions through the one-row decoder. The [batch supplement](../scripts/m5_batch_quality.py) runs eight or sixteen independent windows in parallel, copies the BF16 outputs to pinned host memory, checks the actual input rows and restores M4 window order. Every path must independently meet ≤0.1% relative PPL difference and ≥0.999 mean cosine. Raw per-position vectors are included. Individual argmax disagreements with BF16 are allowed by these thresholds.

## Speculative identity

Greedy equivalence is exact against the same resident target. The [fresh audit](m5_results/audit.json) used seed 680441715 with three novel and six fixed code, retrieval and general prompts. At each k it checks actual proposed inputs, grouped argmaxes, rejection boundaries, fallback calls, the committed KV position and two continuation IDs. The 18 speculative sequences had no mismatches. The k=4 run contained 167 verification calls with 112 rejected blocks. The k=8 run had 157 with 112 rejected blocks.

The same audit exercised 33 more cases at live prefix lengths 127, 512 and 2,048. For B1 it compared every logit from chunks of length 1 through 9 against separate single-token calls and checked the device argmax. It also checked one-row predictions per sequence at B8 and B16. Across the three repetitions and six code cases, the timed k=4 and k=8 runs matched all 11,520 emitted IDs and 72 additional continuation IDs. The timed matrix independently checks every emitted ID and two further greedy IDs after a rewind against a 514-step full-logit oracle. The prompt lookup index receives only the original prompt and committed history. No archived output is passed into decoding.

## Spills and numerical checks

The [final trace](m5_results/trace.json), seed 671129700, covers 25 probes and **30,188 launches with a maximum spill of 0 B**. This includes all-logit prompts of 128 and 512, initial and cached prefill chunks, long-prefix full-logit decode, B1 device predictions of lengths 1–9 and B8/B16 device predictions. The [Level Zero tracer](../verifier/m2b_trace.cpp) obtains kernel properties at launch. Trace mode is disabled for measured runs. This is coverage of the recorded paths and shapes. It does not cover every possible model configuration or the independent BF16 oracle.

IGC reports 128 GRFs for all compiled entries in [MXFP8](m5_results/mxfp8-igc.log), [native decode](m5_results/native-igc.log), [dynamic MoE](m5_results/dynamic-igc.log) and [fused prefill](m5_results/infer-igc.log). Focused tests cover every finite E4M3FN pattern, both signs, subnormals, exact one-hot reconstruction, guarded scale limits, causal prefix tails containing NaNs, router ties, head packing, plan lifetime and KV row permutation. The [full hardware test run](m5_results/tests.log) reported **113 passed in 13.98s**.

## Reproduction on the prepared B70

Use a full-history clone, the [pinned environment](../ENVIRONMENT.md), existing M1–M4 dependencies, checkpoint and WikiText corpus. The raw M4 reference logits are local scratch. If necessary, reproduce them in the original M4 checkout following the [M4 procedure](m4_audit.md). Keep the M4 control in a separate checkout at `488b4ff` with matching M4 native binaries. Both trees need the same `models/` files.

```bash
# From the M4 control tree at 488b4ff
source ./env.sh
export M4_LOGITS="$HOME/b70-mxfp4/build/m4/reference.bin"
export M5_OUTPUT="$(mktemp -d)"
control="$M5_OUTPUT"
scripts/run_m5.sh --baseline b1 b8 code
PYTORCH_ALLOC_CONF=expandable_segments:True scripts/run_m5.sh --baseline b16

# From the M5 tree, in the same shell
export M5_OUTPUT="$(mktemp -d)"
scripts/build_m5.sh
scripts/run_m5.sh trace audit prefill serial batches tests b1 code b8 b16 traffic
cp -R "$control" "$M5_OUTPUT/baseline"
python scripts/check_m5_results.py "$M5_OUTPUT"
```

For the archived data alone, run `python3 scripts/check_m5_results.py benchmarks/m5_results` from the repository root. The [supplemental probe scripts](m5_results/experiments/) were copied to `build/m5/` for execution from the candidate root. The submission and EOS probes ran under the same hardware lock, separately from the long matrix. Their results are descriptive. The primary verifier controls pass/fail.
