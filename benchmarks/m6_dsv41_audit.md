# M6 v2 correctness and hardware audit

**Do not tag.** The [locked suite](m6_v2_results/gates/summary.json) exited 1 on the `cpu_ppl` gate. M6 and the CPU picked the same token at all 128 positions. The full distributions still differed enough to fail both thresholds. [Performance and quality report](m6_dsv41_report.md)

The tested local commit is `04d02b5` on `feat/deepseek-v41-flash`. The starting commit was `5019a49`. The new verifier and runner were locked in `ebc5ce5` before performance tuning. Its manifest SHA-256 is `5f7a1814e4dcf7b24f92a1a7212ee1e2f7afdd0ea0b7193dc5952f7fee148f38`. The eight pre-existing lock files and all eight tag references were compared to the initial snapshots. The historical [M6 parity analysis](m6_parity_report.md) documents the earlier implementation. The prior report and audit are available with `git show 5019a49:benchmarks/m6_dsv41_report.md` and `git show 5019a49:benchmarks/m6_dsv41_audit.md`.

## Gate ledger

| Gate | Required | Observed | Result |
|---|---|---|---|
| Mini | 8 seeds, cosine ≥0.999, relative L2 ≤0.01, identical tier fingerprints | 8/8, including 5 fresh | Pass |
| Matched-input real blocks | Residual and pre-mix cosine ≥0.9999, relative L2 ≤0.001 | 6/6, 0 changed routes | Pass |
| CPU PPL on P128 | Absolute relative drift ≤0.1% | -0.357718% | **Fail** |
| CPU logits | Mean cosine ≥0.999 | 0.990674632 | **Fail** |
| Device greedy selection | Same predictions as host on fixture | 5/5 | Pass |
| Level Zero and IGC | Every compiled entry reached, 128 GRF, 0 B spills | 18,794 launches, 43/43, 128 GRF, 0 B | Pass |

`mini` compares five residuals, prefill logits and append logits to the independent reference. For each seed it also requires identical fingerprints across forced VRAM, RAM and NVMe. The locked runner drew five new seeds before starting the first job. All seeds are included.

| Seed | Min cosine | Max relative L2 | 3 tiers |
| --- | ---: | ---: | ---: |
| 1234839972 | 1.00000000000 | 1.0191e-07 | identical |
| 1470735240 | 1.00000000000 | 1.05614e-07 | identical |
| 1867136665 | 0.99999999992 | 1.66379e-05 | identical |
| 295822252 (fresh) | 1.00000000000 | 1.00655e-07 | identical |
| 169305587 (fresh) | 1.00000000000 | 1.03639e-07 | identical |
| 1481367115 (fresh) | 1.00000000000 | 1.02777e-07 | identical |
| 1405323957 (fresh) | 1.00000000000 | 1.00725e-07 | identical |
| 1926117474 (fresh) | 1.00000000000 | 1.03281e-07 | identical |

The [real checks](m6_v2_results/gates/layers.json) isolated each block at M=8 with its incoming GPU residual and pre-mix. Layer 14 publishes four compressed rows, layer 20 replaces them with eight and layer 36 produces the selection consumed by 39. The original verifier remains intact. This test checks local fidelity. The P128 pass below carries errors across all 40 layers.

| Layer | KV rows | Cosine | Relative L2 | Pre-mix cosine | Pre-mix relative L2 | Route differences |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 0 | 1.00000000000 | 0 | 1.00000000000 | 0 | 0 |
| 1 | 0 | 0.99999999772 | 8.816662e-05 | 1.00000000000 | 8.852864e-08 | 0 |
| 14 | 4 | 1.00000000000 | 0 | 1.00000000000 | 0 | 0 |
| 20 | 8 | 1.00000000000 | 0 | 1.00000000000 | 0 | 0 |
| 36 | 8 | 1.00000000000 | 0 | 1.00000000000 | 0 | 0 |
| 39 | 8 | 1.00000000000 | 0 | 1.00000000000 | 0 | 0 |

## Why the release is blocked

The [40-layer CPU capture](m6_v2_results/cpu.json) took 268.96 s with eight threads. The runner verified its IDs and hashes of all residuals, pre-mix tensors, routes and FP32 logits against independent replays. It also checked the model inventory metadata, tokenizer, corpus, input and next-token hashes. The existing 48-shard checkpoint was reused. There was no new full checkpoint hash scan.

1. Immediately after removing the host square-root lookup and all adaptive FP8 and FP4 midpoint recomputation, the original eight fixtures passed, worst relative L2 1.664e-5. The six dependency-complete probes passed. [Initial coverage](m6_v2_results/clean/coverage.json) reached 39/39 at 128 GRF and 0 B spills across 19,395 launches. The [initial P128 logits](m6_v2_results/clean/oracle.json), two successive V2 builds and the first window of the larger check all had identical FP32 SHA-256 `919ea746859f758af664a60a064614dca53938e83dfc195c4261724bd13b3cf5`. The regression predates the speed changes.
2. The cleaned code keeps FP32 attention normalization before the value sum, full precision index scores, compensated log1p, thresholded softplus, HC and projection panel boundaries. `sycl::sqrt` uses `-foffload-fp32-prec-sqrt` and `-cl-fp32-correctly-rounded-divide-sqrt`. No host correction lookup or selective dot-product replay remains.
3. The first full-prefix split is three BF16 residual elements at layer 0, relative L2 2.375e-6. Layer 1 has 664,388 differences, one changed expert at token index 66. A separate uniform ordered-FMA diagnostic removed the layer 0 split. The same expert still changed at layer 1 and logit cosine was 0.990693 with two changed top choices. That diagnostic was rejected. [Diagnostic replay](m6_v2_results/fma/oracle.json)
4. An [isolated Engram calculation](m6_v2_results/eg-control.json) held the CPU layer 0 input, projected keys, values and similarities fixed. Computing the root in double and rounding to FP32 differed from the CPU tensor square root by one ULP at 78/512 values. This changed 38 BF16 outputs in 20 rows. The original path reproduced the reference output exactly. This explains one source of drift. Other differences include dot-product reduction order. No single cause is established for the entire PPL change.
5. End-to-end logit relative L2 reached 12.943%. On P128 both engines chose the true next token 119/128 times. The [full vocabulary score](m6_v2_results/gates/cpu_ppl.json) uses FP64 log-sum-exp on 128 × 129,280 finite FP32 values. Lower PPL still fails a two-sided gate. The independent stock comparison cannot override the CPU result.

## Hardware and storage validation

The [coverage union](m6_v2_results/gates/coverage.json) covers the eight mini traces, real layers, CPU comparison and the greedy check. Individual runs can have unseen entries. Every trace is bound to the same binary digest and its own saved SHA-256. The raw and normalized IGC inventories agree. [Native ISA scan](m6_v2_results/final-build/isa.csv) found 100 backward spans, including 23 dot-product loops with zero integer `mul acc0` and `macl`. That statement applies to those loops. Timings use the uninstrumented build with the same digest.

17 engine and verifier tests and 3 timeline tests passed. The [storage check](m6_v2_results/store.log) passed all four fixture configurations and a real checkpoint run, including byte checks against the new 16-channel layout, tier eviction and Engram gathers. The real probe read two waves of 384 experts in 1.032 s and 1.044 s and served six warm hits in 5.799 ms. Its small 384/768-slot cache is separate from generation measurements.

## Five hardware measurements

The [before](m6_v2_results/xray-before/summary.json) and [after](m6_v2_results/xray-after/summary.json) captures use dedicated, instrumented replicas of the post-cleanup code (`a4a1277`) and `04d02b5` respectively. The baseline replica also retained three lines of obsolete comments in `dsv41_engine.cpp`. The executable source matched. Intel PTI 1.2 timed 32 decode steps after the same cold P128 prompt. Every step consumed the archived stock ID. Both profiles selected all 33 stock IDs on this prefix. Changes include cache capacity as well as kernel and scheduling changes. These timings include instrumentation. Use the separate untraced trials for throughput.

### 1. Compute, DMA and wait time

PTI reported 57,586 then 53,759 kernels on ordinal 0. The 2,904 and 2,844 expert copies on ordinal 1 each transferred 18,800,640 B. The byte totals match host submissions and engine counters exactly. Device / host expert slots increased from 1,088 / 5,700 to 1,158 / 5,937. These cache changes reduced decode NVMe expert misses from 371 to 356. Active transfer bandwidth went from 55.34 to 47.04 GB/s.

| ms per step | Busy before | Busy after | Exclusive before | Exclusive after |
| --- | ---: | ---: | ---: | ---: |
| Compute (CCS) | 80.960 | 40.995 | 80.960 | 40.995 |
| Expert DMA (BCS) | 30.829 | 35.518 | 26.502 | 35.417 |
| Other GPU copies | 0.293 | 0.283 | 0.293 | 0.283 |
| Direct I/O including submission | 38.431 | 39.440 | 24.569 | 30.302 |
| CPU staging | 35.050 | 38.025 | 16.101 | 11.839 |
| Main thread synchronization | 142.068 | 116.695 | 8.551 | 9.051 |
| Remaining wall time | — | — | 1.570 | 2.129 |
| Total wall time | — | — | 158.545 | 130.017 |

Busy times are unions and overlap across rows. Exclusive times assign each interval to the first active row in table order. This convention allocates overlaps without establishing causality. A ring read includes syscall and completion time. The copy worker alternates two pinned windows. DMA overlapped CPU packing for 0 → 16.081 ms per step, but overlapped CCS for only 4.327 → 0.101 ms. Almost the entire DMA cost remains visible after tuning. Router readback and separate warm/cold waits still constrain overlap.

### 2. Useful matrix bandwidth

| Operator | GB/s before | GB/s after | % peak before | % peak after | ms before | ms after |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| wq_a | 443.6 | 443.3 | 73.0% | 72.9% | 0.629 | 0.628 |
| wq_b | 569.8 | 569.9 | 93.7% | 93.7% | 2.971 | 2.971 |
| wkv | 204.2 | 205.2 | 33.6% | 33.7% | 0.541 | 0.512 |
| wo_a | 536.1 | 536.1 | 88.2% | 88.2% | 2.553 | 2.552 |
| wo_b | 551.6 | 551.8 | 90.7% | 90.8% | 3.071 | 3.070 |
| shared_moe | 436.9 | 434.6 | 71.9% | 71.5% | 3.358 | 3.348 |
| routed_moe | 108.7 | 493.8 | 17.9% | 81.2% | 41.576 | 9.195 |
| lm_head | 583.4 | 583.6 | 96.0% | 96.0% | 2.269 | 2.268 |

GB/s divides logical packed weights plus scales by PTI matrix-kernel duration. Percentages use 608 GB/s. Scope milliseconds include the other GPU kernels enqueued inside the operator. These are useful byte rates, without physical DRAM counters. Every matrix scope matched its expected kernel appends. The major change was striping expert data by 16 output channels while staging, preserving the checkpoint format and original scale order. Ordered RMS and HC decode kernels cut 6.273 → 1.162 and 13.013 → 10.608 ms per step respectively.

`wq_a`, `wkv` and shared MoE remain below 80%. Reusing quantized inputs removes redundant launches. In the [matched-history controls](m6_v2_results/controls.json), the cleaned engine using full host readback (1) reached 6.384 tok/s. The ordered candidate (7) reached 8.453 tok/s with all 129 choices unchanged. A candidate with deeper splitting and different HC panels gave 9.007 tok/s on the P128 control but changed eight of 129 predictions from the cleaned path. A second reordered candidate changed twelve. Both were rejected. These combined tests do not isolate the effect of splitting alone.

### 3. Direct I/O

| Batch | Count before | Count after | p50 ms before | p50 ms after | p95 ms before | p95 ms after |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| prefill expert | 475 | 475 | 32.320 | 31.549 | 35.938 | 34.520 |
| prefill engram | 48 | 48 | 1.259 | 1.267 | 1.448 | 1.462 |
| decode expert | 319 | 313 | 3.035 | 2.832 | 6.923 | 10.346 |
| decode engram | 64 | 64 | 0.430 | 0.444 | 0.536 | 0.524 |

One expert spans 19 direct-read SQEs. The decode batch histograms (batches × SQEs) were 275×19, 39×38, 4×57, 1×114 before and 273×19, 37×38, 3×57 after. Each profile also had 64 Engram batches of 48 SQEs. Prefill reached 228 expert SQEs and 256 Engram SQEs per submission. The submit histograms equal the sum of both read histograms, with 383 and 377 decode submissions. Requests are batched by ready wave. Engram and expert reads depend on different stages and go in separate batches. Most decode waves have a single cold expert.

Kernel queue depth differs from submitted SQEs. System-wide `iostat -y -xz 1`, including setup and prefill, saw maximum one-second read rate and maximum `aqu-sz` of 5.666 GB/s and 709.16 before, then 6.922 GB/s and 828.03 after. These maxima can occur at different times. Peak queue occupancy on the SSD itself is unknown.

`mincore` saw zero model pages before each cold launch. The dense setup populated 2,409,861 pages in both captures. Counts were unchanged after prefill and fell to 2,394,727 and 2,405,160 after decode. The final process read exactly 6,708,903,936 bytes, equal to the aligned expert and Engram volumes. No sampled checkpoint page-cache growth occurred during inference.

### 4. Host CPU and faults

| Host scope, ms per step unless noted | Before | After |
| --- | ---: | ---: |
| Read back routing choices | 52.793 | 29.152 |
| Wait for warm staging | 53.986 | 49.901 |
| Wait for cold staging | 32.336 | 35.229 |
| Synchronous Engram I/O | 0.902 | 0.927 |
| Build residency plan | 0.118 | 0.137 |
| Ring submission across workers | 15.586 | 20.619 |
| Final result / argmax readback | 2.953 | 2.414 |
| Main waits incl. Engram | 142.970 | 117.622 |
| Other main-thread time | 15.575 | 12.394 |
| Of that, matrix scope enqueue | 8.467 | 5.721 |
| Process user CPU | 303.316 | 288.366 |
| Process system CPU | 57.072 | 48.437 |
| Minor faults in 32 steps | 15407 | 43363 |
| Major faults in 32 steps | 6 | 0 |

Waits include queued GPU work. Ring submission overlaps the main thread. Process CPU time sums threads. The matrix enqueue row omits routing, metadata, non-matrix kernels, layer setup and host prediction. Linux `perf_event_paranoid=4` denied the per-process task-clock, fault, instruction and cycle counters. `perf stat` duration/user/system events succeeded for the whole final profiling command (30.420/39.438/15.182 s including setup and reduction). The decode-only CPU and fault rows use `getrusage`. We did not change system permissions.

A separate [production process](m6_v2_results/host.json) ran the same 32 forced inputs twice with no PTI or Level Zero tracer. The first pass matched the profiled choices. Cold and retained wall time in this control averaged 110.05 and 80.97 ms per step. Profiling and run-to-run variation limit direct comparison. `smaps` snapshots bracketed each decode in the large anonymous expert mapping.

| Replay | Cold experts | Minor faults | Major faults | Bank RSS change GiB | Huge-page change GiB | Process swap B |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| cold | 356 | 3200 | 0 | 6.236 | 6.236 | 0 |
| retained | 0 | 0 | 0 | 0.000 | 0.000 | 0 |

The first pass grew the bank by 3,193 two-MiB huge pages, close to the 3,200 minor faults. The retained pass touched no new bank pages and recorded zero faults. Fault counts cover the entire process and do not identify each faulting address. These measurements cannot certify zero unexpected faults or derive a per-lock CPU cycle count.

### 5. Clocks and residency

| Metric | Before | After |
| --- | ---: | ---: |
| Clock samples | 195 | 160 |
| Actual MHz, min / median / max | 2000 / 2800 / 2800 | 2300 / 2800 / 2800 |
| Mean MHz | 2792.8 | 2795.0 |
| Maximum throttle flag | 0 | 0 |
| Peak process VRAM GiB | 29.2794 | 29.2722 |
| GTT range MiB | 454.414 / 454.414 | 454.414 / 454.414 |
| Peak process swap B | 0 | 0 |

The Xe driver exposed frequencies through `tile0/gt0/freq0`. Process DRM fdinfo and sysfs were sampled about every 25 ms. No sustained VRAM-to-GTT migration or throttling was visible at that resolution. Short events may be missed. Scored trials used a separate 1.5 s process monitor plus a final sample and RSS high-water mark. GTT is a separate residency measurement and can overlap RSS.

## Reproduction on b70

Use the existing local DeepSeek-V4.1-Flash checkpoint, WikiText-2 test file, oneAPI environment, PyTorch virtual environment and the archived PR #200 object files, pinned logits and protocol in `~/b70-integration/dsv41-real`. The scripts use the B70 host's card0 audit checks. Runners take `/tmp/b70-mxfp4-gpu.lock` and check idleness internally. Do not wrap them in a second lock. Use a fresh directory. The verifier returns 1 after persisting a numerical failure. The suite status is preserved separately so the remaining measurements can still run.

```bash
ssh b70
cd ~/b70-mxfp4-wt/m6-dsv41
source env.sh
export OMP_NUM_THREADS=8 OMP_WAIT_POLICY=PASSIVE PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=$PWD
unset ZE_ENABLE_TRACING_LAYER
mkdir -p build/m6
out=$(mktemp -d "$PWD/build/m6/recheck.XXXXXXXX")
model="$HOME/b70-mxfp4/models/DeepSeek-V4.1-Flash"
sha256sum -c --quiet verifier/M6_V2_VERIFIER.sha256
sha256sum -c --quiet verifier/M6_VERIFIER.sha256
sha256sum -c --quiet benchmarks/m6_v2_results/original.locks
git show-ref --tags | cmp - benchmarks/m6_v2_results/original.tags
bash scripts/build_m6.sh
python scripts/isa_m6.py --check >"$out/isa.csv"
python -m pytest -q tests/test_dsv41*.py tests/test_m6_v2.py scripts/m6_xray_test.py
python scripts/check_m6_oracle.py --prepare --reference "$out/cpu"
status=0
bash scripts/run_m6_v2.sh suite --cpu "$out/cpu" --out "$out/gates" || status=$?
test -s "$out/gates/summary.json" && cat "$out/gates/summary.json"
bash scripts/run_m6_v2.sh coverage --traces "$out/gates/"*.json.trace --out "$out/union.json"
bash scripts/check_m6_store.sh "$model"
python scripts/m6_windows.py stock --out "$out/windows"
python scripts/m6_windows.py m6 --out "$out/windows"
python scripts/m6_windows.py score --cpu "$out/cpu" --out "$out/windows"

mkdir "$out/clean"
git archive a4a1277 csrc mxfp4_infer | tar xf - -C "$out/clean"
python scripts/m6_xray_build.py --source "$out/clean" --build "$out/build-before"
python scripts/m6_xray.py --build "$out/build-before" --out "$out/before" --steps 32
python scripts/m6_xray_build.py --build "$out/build-after"
perf stat -x, -o "$out/perf-after.csv" -e duration_time,user_time,system_time -- \
  python scripts/m6_xray.py --build "$out/build-after" --out "$out/after" --steps 32 --greedy
python scripts/m6_host_probe.py --out "$out/host.json"
python scripts/bench_m6_v2.py --out "$out/trials" --mode gpu hybrid --repeats 2 --warm 1 --warm-once
python scripts/bench_m6_v2.py --out "$out/matched" --mode gpu --matched --repeats 1 --warm 0
sha256sum -c --quiet build/m6/binaries.digest
sha256sum -c --quiet verifier/M6_V2_VERIFIER.sha256
git diff --exit-code 5019a49 -- 'verifier/*.sha256' ':!verifier/M6_V2_VERIFIER.sha256'
echo "Locked suite exit $status"
```

To replay an individual fixture, use `bash scripts/run_m6_v2.sh mini --seed 295822252 --out "$out/seed.json"`. A suite always draws five new seeds. The recorded suite used the saved reference after validating tensor hashes. The prepare command shows how to regenerate it. Profile reproduction requires Intel PTI 1.2, `iostat` and `perf`. Do not include tracing in scored runs. Verify the compact evidence from the repository root with `sha256sum -c --quiet benchmarks/m6_v2_results/evidence.digest`. The companion local review archive also retains raw Level Zero traces, PTI timelines, DRM samples, compiler dumps and the patch series.
