# MXFP8 expansion on BMG-G31

## How often the old path ran

[Count replay](../../../scripts/isa_mxfp8.py) reconstructs each 16-lane subgroup's two 16-byte predicates from all 192 real attention tensors on the CPU. The packing permutation stays within each 16-byte half. Each magnitude is at most 127, so adding 0x78 cannot carry between bytes. [Layer counts](count.json) count each distinct expansion once. Replaying weights for additional rows repeats the same decisions.

| Projection | Zeros (negative subset) | Subnormals | Zero-only misses | Subnormal-only misses | Both | M5 misses / groups |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| QKV | 3,310 (1,616) | 45,590 | 3,224 | 44,939 | 81 | 48,244 / 1,966,080 (2.454%) |
| O | 2,431 (1,203) | 32,587 | 2,388 | 32,206 | 40 | 34,634 / 1,572,864 (2.202%) |

Treating zeros as fast would remove 5,612 of 82,878 misses. The retained implementation instead handles every finite input identically. The sign, exponent and fraction shifted into binary16 encode the exact weight times 2⁻⁸. Conversion to FP32 then multiplication by a power of two from `(scale + 8) << 23` produces exact BF16 bits. This removes the integer bias multiply, the subgroup vote and every scalar fallback. The input format and BF16 DPAS stay unchanged.

## Machine code

Counts cover the static IGC SIMD16 assembly from the K-loop header through its backward jump, including sync instructions. The all-normal path counts instructions reached when both original predicates succeed on a continuing iteration. It skips the cold code via two forward jumps. These counts distinguish the smaller compiled loop from the longer straight-line path. They do not measure executed cycles.

| Rows | M5 entire kernel | New entire kernel | M5 static K | M5 all-normal K | New K |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 896 | 344 | 764 | 170 | 213 |
| 4 | 907 | 357 | 756 | 162 | 207 |
| 8 | 919 | 369 | 756 | 162 | 207 |
| 16 | 939 | 395 | 752 | 158 | 209 |
| Prefill (16 → 32) | 1,079 | 797 | 750 | 156 | 213 |

All five K loops drop 64 `goto` instructions and one SIMD16 integer `mul acc0` / `macl` pair. The new loops have 32 FP32 scale multiplies. Both builds retain one scalar address multiply pair for row counts above one. Prefill reuses each expanded block for two 16-row activation panels. [Ten Level Zero launches](trace.log) cover all five variants with 0 B spilled. [Four tests](tests.log) include every finite E4M3FN code and extreme scales.

## Isolated projection time

[Original M5](m5.json) and [candidate](isa.json) used separate processes under the shared GPU lock with identical seeded BF16 inputs. Each entry in µs is the median of seven synchronized sweeps over layers 0–15 after one warmup, divided by 16. The BF16 comparison uses PyTorch linear with the expanded weights, timed in the candidate process. Totals sum the separate medians before rounding. All 14 pairs of hashes over all 16 layers match exactly, including the extra 9- and 128-row probes.

| Rows | QKV M5 → new | O M5 → new | Combined M5 → new | Expanded BF16 combined |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 21.63 → 20.75 | 20.25 → 19.07 | 41.88 → 39.81 | 71.05 |
| 4 | 21.73 → 20.90 | 20.14 → 19.25 | 41.87 → 40.16 | 70.83 |
| 8 | 21.70 → 20.77 | 20.28 → 19.08 | 41.98 → 39.85 | 70.75 |
| 16 | 21.36 → 20.82 | 20.40 → 17.93 | 41.76 → 38.75 | 70.89 |
| 512 | 195.57 → 151.61 | 166.87 → 108.90 | 362.44 → 260.51 | 180.66 |

A separate experiment with the duplicated shift/OR bias, zero masks and a subnormal fallback slowed single-row projections. Streaming cache hints gave mixed results. A discarded block-prefetch experiment triggered a device-lost error. A fresh XPU process passed a reduction check before the separate final runs. None of those experiments is in the candidate.

For reproduction, use the [M5 projection binary digest](m5.sha256) or build the [candidate](isa.sha256) with `scripts/build_mxfp8.sh`. Run the same probe script in each checkout with the GPU lock held, the verified model and manifests, and `OMP_NUM_THREADS=4`. Execute `python -m scripts.isa_mxfp8 count` once and `python -m scripts.isa_mxfp8 measure --seed 1203025146` in a fresh process for each binary. The trace uses [the M5 component probe](../../m5_results/component/trace.sh).
