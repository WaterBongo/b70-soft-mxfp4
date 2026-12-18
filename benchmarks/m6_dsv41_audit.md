# M6 numerical and hardware audit

**Release blocked.** The production candidate is commit `d5ba3dd` on
`feat/deepseek-v41-flash`. It descends from `78b979b` through the verifier
lock `7a0914d`. No release tag was created. The [speed report](m6_dsv41_report.md)
describes one B70 and the same WikiText-2 inputs as the prior xe-serve audit.

## Gate ledger

The numerical threshold is mean cosine ≥ 0.999 and global relative L2 ≤ 0.01.
The locked trajectory additionally requires zero differing greedy predictions
when every engine sees the same history. Every final-build fixture seed is
included below, including failures.

| Fixture seed | Minimum cosine | Maximum relative L2 | Append relative L2 | Tier bits | Numerical gate |
|---:|---:|---:|---:|---|---|
| 1234839972 | 0.999893326 | 0.016558238 | 8.8901574e-08 | identical | FAIL |
| 1470735240 | 1.000000000 | 1.5619959e-06 | 1.0561367e-07 | identical | pass |
| 1867136665 | 0.999648127 | 0.026211589 | 1.0224165e-07 | identical | FAIL |

The fixture forces the whole expert bank through each tier. It compares
all five layer outputs, next pre-mix values, routes and FP32 logits by
SHA-256 between tiers for a 13-token prefill and an appended token. Its
independent CPU oracle consumes no engine output. The complete residual
trajectory remains sensitive to rounding. Single-block probes with matched
inputs can be much closer than a run that carries errors forward through
compression, activation quantization and top-six decisions.

## Real checkpoint

The 48 shard sizes, nanosecond mtimes and inodes matched the prior SHA-256
inventory for the existing official snapshot. This sprint reused that
inventory. It did not download or hash another half terabyte. Prompt and
archived logit hashes are checked by the locked verifier.

### Matched inputs at individual layers

The locked test takes the first eight tokens of P128. Each CPU block starts
from the GPU residual and the incoming four pre-mix weights. The last column
counts differing positions in sorted top-six lists, as in the locked script.

| Replay | Layer | Residual cosine | Relative L2 | Pre-mix cosine | Pre-mix relative L2 | Route differences |
|---|---:|---:|---:|---:|---:|---:|
| Locked | 0 | 0.999999937 | 6.4791e-05 | 1.000000000 | 8.12661e-07 | 0 |
| Locked | 1 | 0.999999824 | 0.0003567 | 1.000000000 | 6.43648e-06 | 0 |
| Locked | 14 | 0.999997926 | 9.3084e-05 | 1.000000000 | 9.54119e-06 | 0 |
| Locked | 39 | 0.992936375 | 0.001275 | 0.999937849 | 0.0124849 | 4 |
| With sources | 0 | 0.999999937 | 6.4791e-05 | 1.000000000 | 8.12661e-07 | 0 |
| With sources | 1 | 0.999999824 | 0.0003567 | 1.000000000 | 6.43648e-06 | 0 |
| With sources | 14 | 0.999997926 | 9.3084e-05 | 1.000000000 | 9.54119e-06 | 0 |
| With sources | 20 | 0.999999230 | 5.33352e-05 | 1.000000000 | 3.14228e-05 | 0 |
| With sources | 36 | 0.999997736 | 3.5307e-05 | 0.999999999 | 5.24787e-05 | 0 |
| With sources | 39 | 0.999999993 | 5.67247e-05 | 1.000000000 | 9.38519e-06 | 0 |

The locked layer-39 replay uses stale state. Its order is 0, 1, 14, 39.
Layer 14 publishes four ratio-two rows. Layer 39 needs eight ratio-one
rows from layer 20 and the selection published by layer 36. The separate
`scripts/check_m6_layers.py` replays the original order and then
0, 1, 14, 20, 36, 39 on the **same** GPU outputs. The difference is
reproducible in [the control and dependency replay](m6_results/sources12.json).
The dependency replay cannot change the locked verdict.

### Full logit trajectories

A synchronized prefill produces row 0. Each subsequent step consumes the
corresponding archived greedy ID, so these counts measure decisions on
matched text. The raw reference has 129 × 129,280 FP32 entries per prompt.

| P | First-row cosine | First-row relative L2 | Mean cosine | Relative L2 | Greedy differences / 129 | FP32 bit differences |
|---:|---:|---:|---:|---:|---:|---:|
| 128 | 0.99691532 | 0.078751 | 0.98686859 | 0.151985 | 11 | 16,677,118 |
| 512 | 0.98900717 | 0.147914 | 0.98465105 | 0.170581 | 6 | 16,677,119 |
| 2048 | 0.99843621 | 0.056751 | 0.99313293 | 0.121204 | 0 | 16,677,115 |

A separate 40-layer FP32/BF16 CPU run took 288.45 seconds and peaked at
4.62 GiB RSS. At the last P128 position, CPU vs xe-serve alone had cosine
0.99713204 and relative L2 0.075707.
That discrepancy exceeds the numerical limits before any SYCL output
enters the comparison. It does not explain away M6's own drift.
GPU vs CPU across the 128 prompt positions reached mean cosine
0.99073985, relative L2 0.129313
and one different top-ranked token. At the final position, GPU vs CPU
relative L2 was 0.068532. All three engines chose token 18844. See the [per-layer record](m6_results/oracle12.json).

### CPU cold path

The hardware comparison below resets caches before each engine and feeds
the same archived continuation. These results are diagnostics and do not
substitute for the independent CPU test.

At P128, GPU-only reached 7.278 tok/s and hybrid
7.840 tok/s. The two paths differed on 9 of 129
predictions with cosine 0.99366905 and relative L2 0.106851.
The AVX-512 implementation has a different dot-product reduction order.
The hybrid path fails the parity target and remains disabled by default.

An isolated diagnostic compared 574 one-token calls across 36 active
experts in layers 0, 2, 8, 14, 20 and 39. The production CPU kernel
differed from XPU in 421 of 2,938,880 BF16 elements across 18 vectors.
A split-K CPU experiment reduced that to one vector. A single differing
quantized activation affected 403 down-projection outputs. Both variants
had worst isolated relative L2 of 0.000621. Eight-thread warm medians were
99.785 and 324.247 µs respectively. The slower variant was rejected.
The [probe summary](m6_results/host_probe.json) counts its traces separately.

## Hardware gates

- **720,735 Level Zero launches**, 39 of 39 compiled
  entries reached, 128 GRF, **0 B spills**. The union includes three mini
  runs, the locked real layers and trajectories, the source replay and
  the full P128 comparison. Timed runs use the same binary without
  tracing. The isolated head and raw storage probes run separately.
- Native IGC dumping used `IGC_ShaderDumpEnable=1` with a new directory
  per link and `-device bmg_g31`. The [inventory](m6_results/isa.csv) has
  22 static dot-product loops and 72 total backward spans.
  No dot-product loop contained integer `mul acc0` or `macl`. This does
  not imply the absence of integer address arithmetic elsewhere.
  The FP4 and FP8 expansions have no subgroup-wide scalar fallback.
- IGC 2.41 lists names twice in `kernels` and `kernels_misc_info`.
  The locked verifier counts two-space list entries. `scripts/m6_zeinfo.py`
  indents the argument metadata two spaces deeper in a separate copy and
  requires identical parsed YAML and all entry names. The raw dump is
  preserved. `scripts/isa_m6.py --check` independently reads that raw dump,
  compares it to the copy, and checks every assembly file, instruction
  count, GRF setting, SIMD width and DPAS declaration.
- Direct reads into SYCL host USM returned EFAULT. Large host-pointer
  imports caused a Xe VM error and a delayed driver cleanup during
  development. The shared lock remained held until recovery. The final
  design uses ordinary anonymous storage plus two pinned DMA windows.
  See the [physical allocation budget](m6_dsv41_plan.md). Process swap is
  checked independently of pre-existing system swap.
- All 10 CPU tests passed. They cover E4M3 rounding, clamps, thread-count reproducibility,
  synthetic and real expert projections, extent checks and invalid layouts.
  The storage test checks original bytes, eviction, forced tiers and
  direct-file Engram gathers. In the [real-byte probe](m6_results/store12.log),
  two 384-expert cold waves took 1.047 s and 1.028 s. Six warm hits
  took 5.09 ms. That probe used 384 device and 768 host slots.
- Per-run trace coverage flags refer to the full inventory even for isolated
  tests. For example the [head probe](m6_results/head.json) exercises only
  packing and the head. Use [combined coverage](m6_results/coverage12.json)
  for the all-entry verdict.

## Reproduction

Use a clean worktree and the existing model directory. Each supplied
runner acquires `/tmp/b70-mxfp4-gpu.lock` itself. Give each checked run a
fresh output name. Numerical failures exit nonzero after writing results.
Run each command independently so a failed check is retained.

```bash
source env.sh
export OMP_NUM_THREADS=8 OMP_WAIT_POLICY=PASSIVE
bash scripts/build_m6.sh
python scripts/isa_m6.py --check >build/m6/isa.csv
out=$(mktemp -d "$PWD/build/m6/replay.XXXXXXXX")
bash scripts/run_m6.sh mini --seed 1234839972 --out "$out/m01.json"
bash scripts/run_m6.sh mini --seed 1470735240 --out "$out/m02.json"
bash scripts/run_m6.sh mini --seed 1867136665 --out "$out/m03.json"
bash scripts/run_m6.sh layers --out "$out/layers.json"
python scripts/check_m6_layers.py --out "$out/sources.json"
python scripts/check_m6_oracle.py --prepare --reference "$out/cpu"
python scripts/check_m6_oracle.py --reference "$out/cpu" --out "$out/oracle.json"
for p in 128 512 2048
do
  bash scripts/run_m6.sh trajectory --p "$p" --out "$out/traj$p.json"
done
bash scripts/run_m6.sh coverage --traces "$out"/*.json.trace --out "$out/coverage.json"
python scripts/bench_m6.py --out "$out/a" --p 128 --mode gpu hybrid --warm 1
python scripts/bench_m6.py --out "$out/b" --p 512 2048 --mode hybrid gpu --warm 1
python scripts/bench_m6.py --out "$out/chat" --p --samples
python scripts/check_m6_matched.py --out "$out/fixed128.json" --p 128 --pair
python scripts/check_m6_matched.py --out "$out/fixed512.json" --p 512
python scripts/check_m6_matched.py --out "$out/fixed2048.json" --p 2048
python scripts/check_m6_results.py --out "$out/summary.json" \
  --trials "$out/a" "$out/b" --mini "$out"/m0?.json \
  --layers "$out/layers.json" --coverage "$out/coverage.json" \
  --trajectory "$out"/traj*.json --matched "$out"/fixed*.json
```

The separate raw-byte test is run with `bash scripts/check_m6_store.sh
~/b70-mxfp4/models/DeepSeek-V4.1-Flash`. The isolated head runner
`bash scripts/bench_m6_head.sh` expects the CPU replay at the default
`build/m6/cpu128` path.

The combined checker preserves failure status. The original verifier and
all earlier manifests remain unchanged. A future verifier revision should
make the layer dependencies explicit and keep separate gates for local
CPU fidelity, full-history drift and cross-engine token agreement.
