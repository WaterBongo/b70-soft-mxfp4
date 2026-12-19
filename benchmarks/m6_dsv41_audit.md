# DeepSeek-V4.1-Flash · M6 V4 audit on one Arc Pro B70

The [locked suite](m6_v4_results/gates/summary.json) passed on engine `16be161`. [V4](../verifier/m6_v4_verifier.py) was frozen in `82c3d4f` before production scoring. Its [SHA-256 manifest](../verifier/M6_V4_VERIFIER.sha256) hashes to `08f013352ffffe6fbc03765cf37b0711f26c278b7a8f00608ca646ddb7f912ec`. The [speed report](m6_dsv41_report.md) covers free generation. The [V3 audit](m6_v3_audit.md) records the original failures.

## What V4 accepts

V4 calls the locked V3 workloads and the V2 two-sided scoring function. It uses V3's strict P128 result without requiring the GPU output to match the old `37f8f4e` digest. The old bit comparisons are still reported. CPU logits, CPU routes, prompt, targets, checkpoint metadata, corpus and the original thresholds are pinned as before. All four independent CPU captures from V3 were reused after hash checks. Each GPU run was new. The CPU reference computes tensor roots in double precision and rounds once to FP32. Only the reference uses FP64 for these operations.

| Check | Requirement | Result |
| --- | --- | --- |
| [Mini](m6_v4_results/gates/seeds.json) | Cosine ≥ 0.999, relative L2 ≤ 0.01, bit-identical outputs in VRAM, host RAM and direct I/O | 9/9, seven comparisons per tier and seed |
| [Real blocks](m6_v4_results/gates/layers.json) | Cosine ≥ 0.9999, relative L2 ≤ 0.001 and no changed expert IDs | 6/6, residual and pre-mix errors zero |
| [Device argmax](m6_v4_results/gates/greedy.json) | Same token as host argmax at prefill and four continuations | 5/5 |
| [IEEE P128](m6_v4_results/gates/cpu_ppl.json) | Absolute relative PPL drift ≤ 0.1% and mean cosine ≥ 0.999 | −0.00000112%, 0.999999999999952 |
| [Four windows](m6_v4_results/replay_windows.json) | Report all 512 targets, supplemental as in V3 | −0.00000972% pooled, each window inside both limits |
| [Hardware](m6_v4_results/gates/coverage.json) | Every production entry, 128 GRF, 0 B spills, no integer accumulator multiplies in K-loops | 43/43 on 26,063 launches, 25/25 loops clean |

The fixed seeds were `1234839972`, `1470735240`, `1867136665` and `1896557589`. V4 records five unique random draws before starting the first workload. The final run drew `182965802`, `2000195583`, `722096978`, `518184056` and `1074643605`. Across these nine seeds the largest relative L2 was 1.0592e−7. On [1896557589](m6_v4_results/gates/mini4.json) every intermediate BF16 layer was exact. Relative L2 fell from 0.02353918 to 9.7933e−8 for prefill logits and from 0.04561358 to 1.0424e−7 for appended logits.

The same binary passed 14 additional, distinct draws from earlier attempts, for 23/23 total. The closest to the threshold was the appended-logit check on [1202357930](m6_v4_results/replay/1202357930.json), with relative L2 0.008300 and cosine 0.999966 on each tier. Its prefill layer outputs were exact. The [expanded trace](m6_v4_results/expanded-trace.json) covered 43/43 kernels over 48,911 launches at 128 GRF with zero spill bytes. All [34 tests](m6_v4_results/alltests.log) and [manifest checks](m6_v4_results/manifest-check.log) passed. The ten prior manifests and [eight original tags](m6_v4_results/tags) are unchanged.

The real-block check isolates layers 0, 1, 14, 20, 36 and 39 on an eight-token prompt. Each CPU block receives the actual GPU input. The compressed KV state progresses from four rows to eight, including the selection reused by layer 39. Separately, the full-path test starts at embeddings. A [second GPU replay](m6_v4_results/replay_windows.json) reproduced all four logit hashes and matched every BF16 residual, FP32 pre-mix and ordered routing slot over 160 layers. Expert batches included 3/4/5, 7/8/9 and 11/12/13 rows. The vocabulary projection retains its own FP32 reduction order. Final logits are numerically close, with zero top-1 differences on these 512 targets.

## Why the fix needed more than reciprocal roots

1. **Reciprocal root.** In `37c0c88` the shared HC, RMSNorm and Engram [helper](../csrc/dsv41_reduce.hpp) starts with precise FP32 square root and division. Put `p = x*y` and `e = fma(-x,y,p)`. The exact product is `p-e`. Two more FMAs form the small residual `d = 1-x*y*y`. The last two include the quadratic term of `(1-d)^(-1/2)` before rounding. The linear correction alone misses `0x4009f038`. Positive subnormals scale by an exact power of four. The normal path uses no table, doubles, or per-weight retry. [Probe ISA](m6_v4_results/roots-isa.csv) contains five vector floating-point multiply-adds.
2. **Prefill order.** Correct roots alone fixed the seed but left three BF16 differences at layer 0, token 47, channel 4773. At layer 2 the first expert replacements occurred at tokens 68 and 80. The [isolated projections](m6_v4_results/controls/screens.json) show how a different reduction order propagates through BF16 storage and routing. Both [MXFP8](../csrc/dsv41_linear.cpp) and [routed MXFP4](../csrc/dsv41_moe.cpp) now accumulate each prefill result once, in ordered FP32 panels. Four-row tiles share weights. Expert batches below twelve use four interleaved partial sums for their trailing rows, as in the CPU matrix reduction. This is determined by batch shape before arithmetic. Single-token decode retains split-K DPAS. Ordered prefill costs additional TTFT.
3. **Router softplus.** Ordered projection alone passed P128 but left one top-1 change in window 1. The first residual mismatch was at layer 32, token 75. [Reconstruction](m6_v4_results/controls/recon.log) found exact router logits. Expert 335 received weight 0.0927658975 on the GPU versus 0.0927659124 on the CPU. Replacing the coefficient in the diagnostic reproduced all 214 differing residual elements. The first expert-set change came two layers later. The [router logarithm](../csrc/dsv41_math.hpp) now uses the degree-seven atanh polynomial and compensated FP32 reduction of the reference's SLEEF 3.8 vector `log1p`. This is a vector approximation. On that input the old logarithm was closer to the real-valued result. A [host check](m6_v4_results/controls/log1p.log) of 4,194,304 values found zero differences from vector `log1p` and a maximum error of one ULP against FP64 rounded to FP32. Square root and reciprocal root retain separate, strict IEEE checks.

| Controlled build | P128 PPL drift | P128 mean cosine | First expert replacement | Pooled drift |
| --- | ---: | ---: | --- | ---: |
| [V3 repeat](m6_v3_replay/gates/cpu_ppl.json) | −1.75749% | 0.991942 | Layer 1 | −0.54394% |
| [Correct roots only](m6_v4_results/controls/roots-only-ppl.json) | +1.35803% | 0.991418 | Layer 2 | +3.14667% |
| Roots and ordered FP8 | −0.80506% | 0.993288 | Layer 2 | — |
| [Both projections ordered](m6_v4_results/controls/ordered-only-ppl.json) | −0.00000112% | 1.000000 | None | +0.18578% |
| Final, including vector logarithm | −0.00000112% | 1.000000 | None | −0.00000972% |

The first [root-only suite](m6_v4_results/controls/roots-only.json) failed the CPU comparison. The provisional timing series for that binary was stopped. Only the final binary contributes to the V4 speed report. No accuracy result from a discarded build is counted toward release.

## Independent reciprocal-root evidence

The [locked probe](m6_v4_results/gates/roots/result.json) used the production header and precise compiler flags. Its two kernels ran in a separate trace with 39 launches, 128 GRF and 0 B spills. Both real-input streams consist of 14 calls through the layer-1 gate. In the historical control, the CPU driver feeds back the old sequence of operations to preserve the inputs and checks every original input hash. In the corrected control, it feeds back the actual B70 result. These are real-checkpoint model replays with GPU root operations. They do not substitute any tensors during inference.

| Input set | FP32 values | Errors |
| --- | ---: | ---: |
| Both exponent parities, all significands in [1, 4) | 16,777,216 | 0 against IEEE and exact integer bounds |
| Positive subnormals | 8,388,607 | 0 |
| Random normals and power boundaries | 1,049,341 | 0 |
| Signed zeros, infinities, NaN and negative inputs | 7 | 0 |
| Original reciprocal inputs | 2,560 | 0, previously 685 |
| Corrected reciprocal inputs | 2,560 | 0 |
| Square roots in each replay | 98,816 | 0 |
| [Separate exhaustive test](m6_v4_results/exhaustive/result.json) | 2,139,095,039 | 0 |

The [exhaustive checker](../tests/dsv41_rsqrt.cpp) tests every positive finite FP32 bit pattern on B70. Host integer arithmetic verifies that `x·midpoint²` is strictly below one at the lower rounding boundary of the returned number and strictly above one at the upper boundary. At a binade boundary it uses the smaller predecessor spacing. Exact ties are impossible because each midpoint has an odd significand factor greater than one. This independent check does not use a floating-point root as its oracle. It ran 255 reciprocal launches and one companion square-root launch.

## Trace and matched-history controls

The Level Zero inventory matches raw and normalized IGC metadata. The [ISA inventory](m6_v4_results/isa.csv) counts 0 `mul acc0` and 0 `macl` in all 25 innermost K-loops. Across entire entries the counts are 238 and 214. All counts refer to the integer accumulator instructions. Floating-point FMA instructions implement the correction. Individual workloads exercise subsets of the binary. The union of the twelve production traces determines coverage.

The new P128 GPU hash is `f725525cc8eef9d716edb38d7b37e30616a75e501996a1daa299dff985a1e23e`. With the archived stock continuation as input, [129/129 logit rows and 15/129 argmax IDs](m6_v4_results/matched.json) changed from V3. This measures a change of model arithmetic. The 5/5 argmax check instead compares the new device and host decisions for the same model and history.

## System profile

Each column uses 32 teacher-forced steps following a cold 128-token prompt on B70. PTI and the timing launcher run separately. Intervals overlap, so the rows do not sum to wall time. Changed routes can change the traffic even with matched input tokens.

| ms per step | [37f8f4e](m6_v3_replay/xray-before/summary.json) | [V3](m6_v3_replay/xray-after/summary.json) | [V4](m6_v4_results/xray-after/summary.json) |
| --- | ---: | ---: | ---: |
| Wall with instrumentation | 134.238 | 114.076 | 120.692 |
| GPU compute | 41.124 | 36.361 | 36.392 |
| HC mix within compute | 10.662 | 5.580 | 5.591 |
| Expert DMA | 35.516 | 31.539 | 31.160 |
| DMA overlapping compute | 0.050 | 3.688 | 3.291 |
| CPU staging | 38.165 | 38.319 | 43.492 |
| Direct I/O | 43.521 | 34.060 | 36.305 |

- **Timeline.** PTI reported zero timestamp errors. Expert transfers on BCS matched the engine's 53,657,026,560 bytes and averaged 53.81 GB/s. CPU [staging](m6_v4_results/xray-after/staging.json) cost 37.425 ms for host hits and 6.067 ms for new disk fills per step. The longer staging interval explains most of the difference in this profile.
- **Bandwidth.** The table uses model weight and scale bytes divided by matrix kernel time. Percentages use 608 GB/s. Operation time includes GPU kernels in the named scope. These estimates do not measure DRAM transactions.
- **Storage.** There were 4,826 device hits, 2,509 host hits and 345 disk reads for experts. Expert batches had 19/38/57 requests in 259/37/4 batches. Median and p95 completion times were 3.055 and 6.713 ms. All 64 Engram batches submitted 48 requests. Resident checkpoint pages stayed at 2,409,861 from model setup through decode. The [cache tests](m6_v4_results/store.log) passed on both the fixture and the full checkpoint.
- **Host.** Process counters recorded 43,147 minor faults, no major faults and zero swap. Main-thread submission took 8.618 ms per step by the profiler's scope accounting. Kernel permissions blocked hardware perf events. [Process timings](m6_v4_results/perf-after.csv) and `getrusage` supply the available CPU evidence. No permissions were changed.
- **Clocks and memory.** Across 148 decode samples the median clock was 2,800 MHz, the mean was 2,784 MHz and no throttling was sampled. Peak VRAM was 29.272 GiB. GTT stayed at 476,487,680 bytes during decode. Sampling cannot rule out brief migrations.

| Operation | Matrix GB/s | % of peak | Operation ms per step |
| --- | ---: | ---: | ---: |
| wq_a | 443.04 | 72.9 | 0.629 |
| wq_b | 569.38 | 93.6 | 2.974 |
| wkv | 203.63 | 33.5 | 0.515 |
| wo_a | 536.41 | 88.2 | 2.550 |
| wo_b | 551.31 | 90.7 | 3.073 |
| shared MoE | 435.12 | 71.6 | 3.344 |
| routed MoE | 475.27 | 78.2 | 9.577 |
| lm_head | 583.54 | 96.0 | 2.269 |

## Reproduction

Use the feature worktree on `b70`, the existing 48-shard checkpoint and archived PR #200 data in `~/b70-integration/dsv41-real`. The run used oneAPI 2026.2 and PyTorch 2.16.0+xpu. All GPU launchers acquire `/tmp/b70-mxfp4-gpu.lock` internally. Use a fresh output directory and run each timing trial on an idle GPU. Regenerate the four CPU captures only if the pinned files are unavailable.

```bash
set -eo pipefail
cd ~/b70-mxfp4-wt/m6-dsv41
source env.sh
export PYTHONPATH="$PWD" PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=8 OMP_WAIT_POLICY=PASSIVE
model="$HOME/b70-mxfp4/models/DeepSeek-V4.1-Flash"
sha256sum --quiet -c verifier/M6_V4_VERIFIER.sha256
sha256sum --quiet -c benchmarks/m6_v4_results/locks
sha256sum --quiet -c benchmarks/m6_v4_results/evidence.digest
git show-ref --tags | grep -v ' refs/tags/m6-dsv41-verified$' | cmp - benchmarks/m6_v4_results/tags
for f in verifier/*.sha256; do
  if [[ $f == verifier/M3_MODEL.sha256 ]]; then
    root=$PWD
    (cd ~/b70-mxfp4/models/Qwen3-30B-A3B-Instruct-2507-MXFP4-Mixed-CT-AutoRound
     flock /tmp/b70-mxfp4-gpu.lock sha256sum --quiet -c "$root/$f")
  else
    sha256sum --quiet -c "$f"
  fi
done
bash scripts/build_m6.sh
out=$(mktemp -d "$PWD/build/m6/v4-repeat.XXXXXXXX")
cpu="$PWD/build/m6/v3"
if ! test -s "$cpu/ieee0/oracle.pt" || ! test -s "$cpu/ieee1/oracle.pt" ||
   ! test -s "$cpu/ieee2/oracle.pt" || ! test -s "$cpu/ieee3/oracle.pt"; then
  cpu="$out/cpu"
  (
    exec 9>/tmp/b70-mxfp4-gpu.lock
    flock 9
    pids=()
    for i in 0 1 2 3; do
      python -u scripts/m6_ieee_capture.py --window "$i" --out "$cpu/ieee$i" &
      pids+=("$!")
    done
    for pid in "${pids[@]}"; do wait "$pid"; done
  )
fi

python scripts/isa_m6.py --check > "$out/isa.csv"
python -m pytest -q tests/test_dsv41*.py tests/test_m6*.py scripts/m6_xray_test.py
bash scripts/check_m6_store.sh "$model"
bash scripts/run_m6_v4.sh suite --cpu "$cpu" --out "$out/gates"
bash scripts/run_m6_v4.sh coverage --traces "$out"/gates/*.json.trace --out "$out/coverage.json"
ZE_ENABLE_TRACING_LAYER=1 python scripts/check_m6_rsqrt.py --out "$out/exhaustive"
ZE_ENABLE_TRACING_LAYER=1 python scripts/m6_v4_replay.py --cpu "$cpu" \
  --receipt "$out/gates/cpu_ppl.json" --out "$out/replay_windows.json"
for seed in 1202357930 374930628 838546036 1057799494 66089945 \
            215385175 350754689 866511123 1016876184 1256982313 \
            1319735999 1539045222 1962592675 1969546411; do
  bash scripts/run_m6_v4.sh mini --seed "$seed" --out "$out/replay/$seed.json"
done
unset ZE_ENABLE_TRACING_LAYER
python scripts/m6_compare_decode.py --capture "$out/gpu0" --out "$out/decode.json"
python scripts/m6_xray_build.py --build "$out/prof-after"
perf stat -x, -o "$out/perf-after.csv" -e duration_time,user_time,system_time -- \
  python -u scripts/m6_xray.py --build "$out/prof-after" --out "$out/xray-after" --steps 32 --greedy
python scripts/m6_staging_report.py "$out/xray-after" > "$out/xray-after/staging.json"
python -u scripts/bench_m6_v2.py --out "$out/trials" --mode gpu hybrid \
  --repeats 2 --warm 1 --warm-once
sha256sum --quiet -c verifier/M6_V4_VERIFIER.sha256 build/m6/binaries.digest
```
