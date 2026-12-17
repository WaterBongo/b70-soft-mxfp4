# Milestone 1 audit on Intel Arc Pro B70

**Milestone 1 remains open.** The integrated W4A16 kernels passed the locked suite and the full-output checks. Small-matrix bandwidth and part of the BF16 prefill target remain open. The native INT8 path passed the locked suite but failed the additional full-output comparison against FP32. Its timings are provisional. No milestone 2 results are claimed.

## Selection across 12 rounds

Four independent GPT-built contenders used the same [locked verifier](../verifier/mxfp4_verifier.py). The comparison evaluates kernel strategies. The GPU was shared sequentially. [Round 12](m1_scoreboard.md) compares branch tips. The [merged dispatcher](m1_combined.md) uses the best retained implementations from earlier rounds. The source of each merged kernel matches its selected revision.

| Path | Selected revision | Candidate run | Fresh-seed check | Selection |
| --- | --- | --- | --- | --- |
| W4A16 decode at M ≤ 16 | `8b21232` | [Round 10](results/score-20261217T091802Z/scoreboard.md) | [Audit](results/audit-20261217T091712Z/decode-esimd/gates.log) | 128 GRFs, no atomics. Faster than Triton on every measured decode case. |
| W4A16 prefill at M > 16 | `535de09` | [Round 11](results/score-20261217T092207Z/scoreboard.md) | [Audit](results/audit-20261217T092315Z/prefill-w4a16/gates.log) | Four activation reads for a 64×32 tile. FP16 exceeded 125 TFLOPS on both large prefill shapes. |
| W4A8 signed INT8 | `c10ee6c` | [Round 10](results/score-20261217T091802Z/scoreboard.md) | [Audit](results/audit-20261217T091530Z/prefill-w4a8/gates.log) | Exact 2×E2M1 unpack to signed bytes and FP32 block scaling. Experimental pending the full-output check below. |

The later short-row prefetch variant took 27.572 µs on 1×4096×4096 BF16, up from 23.014 µs. The taller INT8 tile reached 70.501 TOPS at M=2048, down from 97.405 TOPS. The later BF16 weight pipeline reached 96.589 TFLOPS there, versus 98.544 TFLOPS for the selected version. None met an additional shape target.

## Controls and cross-checks

- Verifier commit `3c6aef3cc84a8b0bd4f90a94b1e42d2ad5b00835` fixes the [manifest](../verifier/VERIFIER.sha256). The runner checks the SHA-256, compares against that commit, checks file history, and rejects changes in the verifier directory.
- The [runner](../scripts/run_tournament.sh) takes one GPU lock across contenders. The [round 12 preflight](results/score-20261217T092720Z/decode-esimd/preflight.log) records the checksum and idle reading. The stock PyTorch [dispatch trace](results/dispatch.log) identifies bundled oneDNN. Speedups use [direct oneMKL BF16](results/baselines.csv).
- No timing loop is supplied by a contender. Current-stream submission is asynchronous. The locked timer synchronizes after every 64 MiB flush and again after the call, so the interval includes completed GPU work and output allocation. Offline packing is excluded. No per-call queue wait is needed inside the extension.
- Each call reads the supplied packed buffers and allocates a new output. Repacking the same addresses after changing the weights must produce a zero result for negative-zero codes while the old pack remains usable. Shape edges, non-default streams and mixed high exponents receive separate tests. No silent scale clamp or skipped output tile was found.
- An early BF16 variant could overflow before multiplying by a small block scale. The fix compensates the power of two between the dot and block multiplier. Revisions preceding this correction were excluded from final selection. The [additional checks](../scripts/score.py) preserve this case.
- The [integrated gates](results/score-20261217T092331Z/combined/gates.log) passed. [IGC output](results/score-20261217T092331Z/combined/isa.txt) shows 128 or 256 GRFs. All 29 [Level Zero probes](results/score-20261217T092331Z/combined/spill.log) reported zero spill allocation. All [32 integration tests](results/full-49c2927/pytest.log) passed, including every packed byte and all 96 positions of a three-block one-hot test.

## Supplemental full-output failure

The locked gate exercises floating activations. Native INT8 also gets smaller full-matrix checks and sampled output checks at the benchmark sizes. After merging the candidates, [the extended audit](../scripts/check_full_outputs.py) checked **every output** of the integrated dispatcher on a separate stream using the locked FP32 oracle. It retains rtol and atol of 0.02 and relative L2 ≤ 0.001.

| Inputs | W4A16 cases passing | Native INT8 cases passing | INT8 mismatches | Kernel closer to CPU FP64 than the oracle |
| --- | --- | --- | --- | --- |
| [Integrated timing inputs](results/full-49c2927/bench.log) | 24/24 | 1/5 | 71 of 14,286,848 | 70 of 71 |
| [Fresh seed 3236523127](results/full-49c2927/fresh.log) | 24/24 | 0/5 | 43 of 14,286,848 | 43 of 43 |
| [Fresh seed 2048876273](results/audit-20261217T093133Z/combined/fresh.log) | 24/24 | 1/5 | 51 of 14,286,848 | 49 of 51 |

All relative L2 results were below the limit. The INT8 elementwise failures occurred near cancellation. For example, at row 28, column 3888 of the fresh 32×4096×14336 case, absolute products sum to about 3,032,709. The CPU FP64 sum is −1.30126953125, the blockwise INT8 kernel returns −1.29296875 and the FP32 oracle returns −1.208984375. A sequential FP32 sum matched the oracle at 162 of the 165 mismatches. The differing accumulation order is a plausible explanation. Against FP64 at the same tolerance, 6 of the 165 kernel values and 132 oracle values also failed. FP64 is diagnostic only. The original failures stand.

The [combined audit](results/audit-20261217T093133Z/combined/) reruns the gates and both full comparisons. It returns nonzero if either comparison fails. This prevents a passing small-case gate from hiding the native INT8 issue.

## Performance in the integrated build

The [29 measured cases](m1_combined.md) met 22 performance goals, including 18 of 24 W4A16 goals. Each decode goal requires at least 456 GB/s and 3× direct oneMKL BF16. Both floating precisions missed the bandwidth threshold at N=K=4096 for M=1 and M=8. Both passed on all five larger decode shapes. All listed handover decode latency caps were met.

M=32 and M=64 exceeded 1.5× across all paths. At M ≥ 256 the per-shape threshold is 70% of the measured direct BF16 rate. BF16 missed at M=256 and M=2048. Experimental INT8 missed at M=2048. FP16 met all three relative goals and reached 125.363 and 127.846 TFLOPS at M=512 and M=2048. Only those two cases also cleared the separate 111 T/s threshold. Floating-point rates count FLOPs and INT8 rates count integer operations.

Keep the FP32 acceptance criterion in place. Further work on INT8 must distinguish reduction-order effects from kernel error, and any faster version needs a fresh audit before selection.
