# M2-A GPU-resident MoE audit

**Correctness and spill checks passed. The bandwidth goal is partially met.** On the merged public API, all ten large decode and verification cases reached 456 GB/s. None of the ten small cases did. The [contender table](m2_scoreboard.md) compares four separately compiled schedules. The [dispatcher table](m2_dispatch.md) measures the merged API, including an additional interval that rebuilds the route from device IDs.

## What was locked

The M1 tag `m1-done` points to `55c9728`. The original verifier hash is unchanged. Commit `a1669a2` added the [M2 verifier](../verifier/m2_moe_verifier.py), [dense backend adapter](../verifier/m2_baselines.py) and [SHA-256 manifest](../verifier/M2_VERIFIER.sha256) before kernel development. The verifier SHA-256 is `1c447e55aad040dc6ee3cdc71a2f128111fb28e0f4b31075c0197d524a66ce92`. All four branches started at `262245c` with the same M1 unpack, 2D reads, DPAS operations and queue binding.

The [runner](../scripts/run_m2.sh) checks both manifests, verifier history, uncommitted source changes and the recorded revision. A single file lock covers all builds and measures. The GT0 idle check requires at least 90% residency before each run. The independent branches are under `~/b70-mxfp4-wt/moe-*` on the B70. No two schedules were benchmarked at once.

## What was tested

- Both synthetic geometries use eight distinct experts per token. The smaller uses E=64, H=2048 and I=512. The larger uses E=256, H=4096 and I=1536. They represent the requested shape ranges. They are not checkpoint or model quality measurements.
- Decode uses batches 1 and 8. At batch 8 the fixed routes activate 37 of 64 and 51 of 256 experts. Draft lengths 4, 8 and 16 share six of eight experts per token. Prefill uses 256 and 1024 tokens with strongly unequal counts. In the small 1024-token run the busiest expert has 838 rows.
- On a non-default stream the gates cover all outputs of each grouped projection, SiLU and multiplication, intermediate activations, down projection, and FP32 weighted token aggregation. Explicit cases cover counts 0, 1, 3, 7, 17 and 33, all tokens at a single expert, and negative-zero weights. Changing inputs in place exercises stale addresses. The [public tests](../tests/test_moe.py) also replace packed weight bytes and check zero-token batches and stream mismatches.
- FP32 reference dequantization reads original low-nibble-first bytes. XPU FP32 matrix products precede the same intermediate casts used in inference. The locked elementwise tolerances are 0.02 relative and absolute, with relative L2 ≤ 0.001 and finite outputs required. Benchmark scale codes are 116–120. This suite targets representative inference ranges.
- All 28 candidate cases and six extra edge cases per schedule must pass with zero spill bytes. The code records Level Zero launch properties outside each timed interval. Each gate/up or down projection launches once across all active experts. A complete layer uses six launches with fusion or nine with bucketing, including token movement and aggregation. The PyTorch operations for routing and activation are included in those totals.

## Selection and review

[Round one](m2_results/score-20261217T095228Z/scoreboard.md) compared a prefix-sum tile map, persistent work queue, fused gate and up with SwiGLU, and size buckets. [Round two](m2_results/score-20261217T095445Z/scoreboard.md) increased fused K parallelism, removed SLM from the direct path, and extended the largest bucket to 64 rows. A [focused measurement](m2_results/score-20261217T095654Z/scoreboard.md) supported using a second wave for medium-width fused inputs. An intermediate sweep completed its GPU checks but the shell stopped during report generation after the runner was edited. Its raw data is preserved. The published [final round](m2_results/score-20261217T100111Z/scoreboard.md) runs the two vendors and all four contenders again from start to finish.

The final API uses the following policy. It does not claim a per-shape optimum.

| Policy | Source | Fresh pre-merge seed | Fresh merged seed | Peak relative L2 after merge¹ |
| --- | --- | --- | --- | --- |
| Default and all FP16 | [Fused gate/up and grouped down](../csrc/moe.cpp) from `0bc60eb` | [1700673924](m2_results/audit-20261217T095725Z/moe-fused-swiglu/gates.log) | [1653282527](m2_results/audit-20261217T095925Z/moe-fused-swiglu/gates.log) | 1.925e−4 |
| BF16 with any expert above 16 rows | [Bucketed](../csrc/moe_bucketed.cpp) from `cd16032` | [691276604](m2_results/audit-20261217T095636Z/moe-bucketed/gates.log) | [962688708](m2_results/audit-20261217T095946Z/moe-bucketed/gates.log) | 5.121e−5 |

¹ Maximum over the 28 full-size cases in each merged audit, rounded upward. The additional [public dispatcher audit](m2_results/route-20261217T100042Z/audit.log) used seed 30569380. All [59 integration tests](m2_results/route-20261217T100042Z/pytest.log) passed after rebuilding the dense and MoE extensions together.

The fused path loads a single activation panel per K block for both weight panels. It retains gate and up sums in registers or workgroup memory until the activation is written. No global [rows, 2I] temporary is produced on that path. The bucketed path uses separate activations and amortizes unpack over up to 64 rows for hot experts. The plan omits empty experts. Row bounds and each expert's offset are preserved across reordering. No address-based output cache, scale clamp, missing partial tile, or missing timing wait was found. Both merged specializations use 128 GRFs. [IGC assembly metadata](m2_results/route-20261217T100042Z/isa.txt) and [runtime probes](m2_results/route-20261217T100042Z/gates.log) are retained.

## Interpretation and remaining limits

The [public API](../mxfp4_moe/routed.py) with prepared routes averaged **4.339× direct oneMKL BF16** and **5.024× PyTorch BF16** by geometric mean across 28 cases. These comparisons include Python dispatch and concatenation in the dense per-expert loops. They measure a complete implementation advantage. They do not isolate the effect of arithmetic format. The small batch-one public timings were slower than those for the isolated fused contender. Both measurements are retained.

The large configuration achieved **462.95–556.73 GB/s** in prepared decode and verification. The small configuration reached at most **449.48 GB/s**. Effective bandwidth divides the active experts' unique weight bytes (3 × H × I × 17/32 per expert) by synchronized full layer time. It does not count a weight again when a tile rereads it and is not a physical DRAM counter. Prepared speculative verification was **2.42–5.55×** faster than executing one draft token at a time. That ratio includes launch amortization as well as weight reuse.

The unchanged M1 timer uses 8 warmups followed by 30 timed samples. Each sample includes a 64 MiB flush before timing and device synchronization on both sides of the timed call. Preparing a route from new GPU IDs requires a host copy and sorting. For large BF16 batch-one decode, including that work raised the median from 173.271 to 253.782 µs. The router itself and model loading are outside both measurements. Reducing this preparation overhead and improving the small geometry remain open. CPU–GPU weight streaming and expert caching belong to Phase 3 and were not started.
