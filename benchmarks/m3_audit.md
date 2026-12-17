# M3 verification and numerical audit

The [results](m3_report.md) describe weight-only BF16-activation inference from actual Intel mixed MX weights on a single Intel Arc Pro B70. The scope ends at inference, parity, three generation examples and performance characterization. This is not a task-accuracy evaluation.

## Environment and checkpoint

- The starting commit was `m2b-verified` at `f46f27b`. The [package snapshots](m3_results/before.txt) and [post-install list](m3_results/after.txt) show an additive installation of [15 pinned packages](../scripts/m3_requirements.txt). PyTorch remained 2.16.0+xpu, Triton XPU 3.9.1 and the oneAPI runtime 2026.2.0. No driver or compiler replacement was necessary.
- The [source checkpoint](https://huggingface.co/intel-ai/Qwen3-30B-A3B-Instruct-2507-MXFP4-Mixed-CT-AutoRound/tree/c4b3dbe18eeff69eebc02b243b190ab44cbcb3fd) is pinned to revision `c4b3dbe18eeff69eebc02b243b190ab44cbcb3fd`. Each shard matched its published SHA-256. The [model manifest](../verifier/M3_MODEL.sha256) covers all 28 downloaded files including tokenizer and config. Checkpoint files remain in the ignored server-side model directory. No remote Python code is executed.
- The [tensor inventory](m3_results/layout.json) was computed from all 16 safetensors headers and verified against the index. The index's total-size field was zero, so tensor payloads were counted from offsets. There are 37,491 named tensors. The model has 48 layers, 128 experts per layer, top eight, hidden width 2048, expert width 768, 32 query heads and four KV heads of width 128.

| Tensor | Stored type and shape | Scale |
| --- | --- | --- |
| Expert gate and up, each | U8 [768,1024], two E2M1 codes per byte | U8 [768,64] |
| Expert down | U8 [2048,384] | U8 [2048,24] |
| Attention Q, K, V, O | E4M3FN [4096,2048], [512,2048], [512,2048], [2048,4096] | U8 [N,K/32] |
| Router, embedding, independent head | BF16 [128,2048], [151936,2048], [151936,2048] | None |
| Input, post-attention, final and Q/K norms | BF16 [2048] or [128] | None |

The low nibble is even K and the high nibble is odd K. Bit 3 carries the sign. The E2M1 magnitudes are 0, 0.5, 1, 1.5, 2, 3, 4 and 6. Each group of 32 uses a shared E8M0 multiplier of `2**(e-127)`. Observed exponent bytes were 111–126 for experts and 109–119 for attention. The loader rejects reserved 255. The first bytes of layer 0 expert 0 gate are `91 c2 8c a2` hex with scale 121. The first four weights are [0.5, −0.5, 1, −2] divided by 64.

The [AutoRound packer](https://github.com/intel/auto-round/blob/7269a3cd89afbb516d5a25a254ab1faea9bb1aec/auto_round/export/export_to_autoround/qlinear_fp.py#L228-L258) agrees with that order. The exact exporter commit for the checkpoint was not identified. A [separate CPU comparison](m3_results/packing_check.json) sampled 4,096 values in each of two tensors from the [original BF16 model](https://huggingface.co/Qwen/Qwen3-30B-A3B-Instruct-2507/tree/0d7cf23991f47feeb3a57ecb4c9cee8ea4a17bfe). Expert gate cosine was 0.99386, falling to 0.01981 for reversed nibbles. Q projection cosine was 0.99964. The [sampling script](../scripts/m3_packing_check.py) records byte ranges and checksums. All parity numbers below compare against the dequantized Intel weights.

The compressed-tensors metadata also configures dynamic low-bit activation quantization. This implementation deliberately follows the requested A16 contract. It uses BF16 for attention, input, intermediate SwiGLU output and residuals, FP32 for fused expert arithmetic and aggregation. The metadata identifies 18,432 MXFP4 expert projections and 192 MXFP8 attention projections. The M1 dense MXFP4 path is tested on a fixture. No dense MXFP4 projection is present in this checkpoint. The generic loader supports compatible symmetric, group-32 CT layouts. The model class checks Qwen3 MoE architecture and geometry. Other architectures, including Qwen4, remain unverified.

## Lock, isolation and review

Commit `8b7c91a` fixed the [parity verifier](../verifier/m3_model_verifier.py), [timing verifier](../verifier/m3_timing.py), model file hashes and prior manifest before runner code was created. The [verifier manifest](../verifier/M3_VERIFIER.sha256) pins parity SHA-256 `1809e5a99ff172f827f69e641ae119012a12a9e3392e71bad515cd21c38e2969`. No subsequent commit changed the verifier directory. The [runner](../scripts/run_m3.sh) checks source and verifier history, clean implementation paths, all four manifest generations, model hashes, unchanged native libraries and commit identity. It holds the shared GPU lock and requires at least 90% GT0 idle residency before each process. The five B70 worktrees are `m3-base`, `m3-qkv`, `m3-fused`, `m3-checked` and `m3-router` under `~/b70-mxfp4-wt`. All used GPT agents.

- The [first run](m3_results/m3-base-20261217T105723Z/) stopped during import because the old vendor extension was absent in the worktree. The launcher now stages and hashes that dependency. The failed run supplied no score.
- The code review covered full projection widths, all 48 layer iterations, fresh router probabilities, the eight selected experts and normalized coefficients, cache position, group order, live-prefix masking, native tensor bounds and retained outputs. The checked branch added guards on QKV and output shapes, dtype and autocast. No output caching, benchmark-specific dispatch or skipped suffixes are needed. The same forward executes for parity, CLI and timing.
- With weights resident, the short path reads XPU IDs directly. Longer prompts split only the assignment rows into blocks of at most 1,024 for the existing grouped kernel. A 2,048-token prompt runs two complete chunks. With offload, the same selected IDs reach the M2-B LRU. Its synchronous ID read remains on the critical path. The weight bank is streamed from pinned host memory during execution.
- The [first merged diagnostic](m3_results/main-20261217T110217Z/diagnostics.json) found 640 spill bytes for PyTorch's subgroup top-k on each of the 48 layers of batch-eight prefill. The isolated MoE gate had not caught this shape. A [separate revision](m3_results/m3-router-20261217T110511Z/) partitions the independent token rows into groups of at most 128 before selecting across all 128 experts per row. All results are concatenated in original order. Both fresh-seed runs passed before merge. The later, wider launch checks are additional to the locked gates.
- The [initial regression run](m3_results/tests-initial.log) caught a test attempting to poison inference tensors outside inference mode. The test now fills the static cache with NaNs inside inference mode, rewinds, checks a new prefix against its previous result and verifies storage pointers did not change.

## Reference and scope

The independent reference reads raw checkpoint tensors and dequantizes them in bounded chunks, processing one BF16 layer on the XPU at a time. No candidate-packed bank is used for reference multiplication. Attention, rotary embedding and normalization use installed [Transformers 4.57.6 Qwen3 MoE](https://github.com/huggingface/transformers/blob/v4.57.6/src/transformers/models/qwen3_moe/modeling_qwen3_moe.py). The expert reference uses explicit PyTorch projections, routing and accumulation.

The isolated comparison supplies each MoE with the same real post-attention normalized hidden states. Its FP32 reference casts the SwiGLU intermediate to BF16 and compares all output values by relative L2. Every layer must be at most 0.001. The layer-zero next-token diagnostic adds each result to the same reference attention residual and applies the real final norm and head. It isolates MoE effects. The full pass separately runs the candidate from token IDs without teacher-forcing hidden states, routes or coefficients. The full BF16 reference rounds projections, activations and expert accumulation to BF16. Rounding can change subsequent expert selection.

The eight short chat prompts cover code, reasoning, arithmetic, translation, facts and tool call formatting. Six are fixed and two are seed-dependent. They are a small parity sample. The verifier requires finite results and mean cosine above 0.98 for direct versus reference, cached versus reference and cached versus direct. Top-1, unordered exact top-five set match, average fraction of the five shared IDs, maximum and mean absolute logit differences, and KL(reference ‖ candidate) in nats are reported separately. Top-k agreement is measured, with no requirement of perfect equality.

## Final evidence

The final implementation is `7af6b63`. The [integrated run](m3_results/main-20261217T110627Z/) records the checked commit, per-process status, library hashes, model verification log, per-layer errors, token traces and latency samples. The fixed-seed logit table is in the [report](m3_report.md#accuracy-on-the-real-checkpoint).

| Probe | Resident | Capped offload |
| --- | ---: | ---: |
| Layer 0 isolated MoE relative L2 | 3.1851 × 10⁻⁶ | 3.0860 × 10⁻⁶ |
| Worst of 48 isolated MoE relative L2 | 2.7620 × 10⁻⁵ | 2.7704 × 10⁻⁵ |
| Minimum layer mean hidden-state cosine | 0.999413 | 0.995509 |
| Largest accumulated hidden-state relative L2 | 0.07028 | 0.06883 |
| Fresh audit seed | 628037232 | 900478504 |
| Fresh audit worst isolated relative L2 | 2.7663 × 10⁻⁵ | 2.7790 × 10⁻⁵ |
| Fresh audit logit cosine | 0.999819 | 0.999618 |
| Fresh audit KL in nats | 0.002263 | 0.004277 |
| Fresh top-one / exact top-five sets | 8/8 and 8/8 | 7/8 and 7/8 |

The [fresh resident](m3_results/m3-router-20261217T110511Z/audit.json) and [fresh offload](m3_results/m3-router-20261217T110511Z/audit-offload.json) checks ran before merging the router change. The offload prompt “Compute 318 times 25. Show your work.” put “We” first and “To” second. BF16 reversed those choices. Both shared all five candidate IDs. The two seeds differ, so this observation does not establish a placement effect. The largest accumulated hidden-state errors above describe complete trajectories. The 0.001 threshold applies to same-input isolated MoE arithmetic.

### Device and transfer audit

The [IGC report](m3_results/main-20261217T110627Z/igc.log) records 128 GRFs and SIMD16 for both RMS kernels and the fused QK/rotary/KV kernel. The additional [resident](m3_results/main-20261217T110627Z/diagnostics.json) and [capped](m3_results/main-20261217T110627Z/diagnostics-offload.json) probes traced full prefill and one incremental decode step at batch one with 128, 512 and 2,048 tokens and batch eight with 128 tokens. Across 11,800 resident and 26,164 capped kernel launches Level Zero reported zero spill bytes. Resident decode issued zero traced memory-copy commands on all four shapes.

The diagnostic correlates actual source addresses with each pinned layer bank, validates copied byte ranges and checks exactly one complete 2,506,752-byte row per reported expert miss. One 128-token batch-one probe transferred 10,167,386,112 bytes at prefill and 325,877,760 bytes at the next step. The corresponding batch-eight probe transferred 9,971,859,456 and 1,827,422,208 bytes. These are separate diagnostic calls. Timed traffic means use recorded misses. The cache has 16 persistent slots and two windows of four per layer. It is a cap on GPU expert storage, without pretending to exhaust the card. The measured M2-B [pinned link calibration](m2b_scoreboard.md) remains separate from actual M3 end-to-end times.

### Longer prompts and KV reuse

For a separate input trial the [resident context check](m3_results/main-20261217T110627Z/context.json) and [offload context check](m3_results/main-20261217T110627Z/context-offload.json) compared all rows against a second full 48-layer BF16 pass. The split calls consume the first S−5 tokens, a four-token suffix, then the final token using a new allocation with seven unused slots. The causal reference supplies logits at all corresponding positions. The table reports final-token comparisons.

| Placement, batch × length | Full cosine | Full KL | Exact top-five sets | Cached cosine | Cached KL | Cached exact sets |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Resident 8 × 128 | 0.999820 | 0.005072 | 5/8 | 0.999784 | 0.004477 | 3/8 |
| Resident 1 × 2048 | 0.999727 | 0.007370 | 1/1 | 0.999824 | 0.005006 | 1/1 |
| Capped 8 × 128 | 0.999790 | 0.007180 | 6/8 | 0.999800 | 0.005484 | 7/8 |
| Capped 1 × 2048 | 0.999797 | 0.005417 | 1/1 | 0.999836 | 0.006026 | 1/1 |

All rows matched the reference top token in these direct, prefix and suffix tests. Top-five membership varied, particularly on the cached resident batch. The timing verifier additionally swaps eight histories at a reused address and checks that a shared next token follows each corresponding history. The [regression run](m3_results/main-20261217T110627Z/tests.log) passed 80 tests, including cache rewind with a NaN-filled allocation, dense MXFP4 dispatch and malformed format handling.

The [cross-check](m3_results/main-20261217T110627Z/validation.log) verifies complete outputs, the shared measured prompt hashes, throughput arithmetic, all diagnostic shapes, transfer accounting, spill status, and both sets of CLI stop records. Recheck the archived evidence from the checkout root with `python -m scripts.check_m3_results benchmarks/m3_results/main-20261217T110627Z`. Model weights are unnecessary for this archival check. Only the selected examples were reviewed for coherence. The generated tool arguments were inspected without executing a call. No Milestone 4 evaluation or secondary model download was performed.
