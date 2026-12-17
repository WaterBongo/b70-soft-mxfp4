# Intel Arc Pro B70 MXFP4 · score-20261217T092720Z

Only Gate 1 passes receive scores. W4A16 checks BF16 and FP16. W4A8 checks exact activation planes and native INT8.

**INT8 timings are provisional.** Gate 1 covers its own cases. The separate full-output audit of merged build `49c2927` found native INT8 mismatches against FP32. The shape counts below measure performance only. See `benchmarks/m1_audit.md` for the evidence.

| Contender | Commit | Gate 1 | GRFs | Shape goals met | ≥111 T/s at M ≥ 256 |
| --- | --- | --- | --- | --- | --- |
| decode-esimd | `60a2ecd8cc40` | PASS | 128 | 10/14 | — |
| decode-triton | `9eeeeb16c190` | PASS | 256 (requested) | 0/14 | — |
| prefill-w4a16 | `ba6878c4dce4` | PASS | 128,256 | 8/10 | 2/6 |
| prefill-w4a8 | `d355381e97da` | PASS | 128,256 | 4/5 | 0/3 |

Each cell gives median latency, speedup vs direct oneMKL BF16, effective bandwidth, throughput and peak Level Zero spill allocation per launch. T/s means TFLOPS for floating inputs and TOPS for INT8, counting 2MNK operations. Medians use 30 synchronized samples with a 64 MiB flush before each.

## Decode

The goal requires both ≥456 GB/s (75% of peak) and ≥3× speedup.

| M×N×K | Goal | decode-esimd BF16 | decode-triton BF16 | decode-esimd FP16 | decode-triton FP16 |
| --- | --- | --- | --- | --- | --- |
| 1×4096×4096 | 456 GB/s + 3× | **27.572 µs** · 2.510×<br>323.853 GB/s · 1.217 T/s<br>Spill 0 B · Miss | **54.452 µs** · 1.271×<br>163.984 GB/s · 0.616 T/s<br>Spill 0 B · Miss | **22.745 µs** · 3.043×<br>392.582 GB/s · 1.475 T/s<br>Spill 0 B · Miss | **52.228 µs** · 1.325×<br>170.967 GB/s · 0.642 T/s<br>Spill 0 B · Miss |
| 1×4096×14336 | 456 GB/s + 3× | **63.676 µs** · 3.287×<br>490.483 GB/s · 1.844 T/s<br>Spill 0 B · Met | **140.091 µs** · 1.494×<br>222.941 GB/s · 0.838 T/s<br>Spill 0 B · Miss | **61.722 µs** · 3.392×<br>506.011 GB/s · 1.903 T/s<br>Spill 0 B · Met | **134.903 µs** · 1.552×<br>231.514 GB/s · 0.871 T/s<br>Spill 0 B · Miss |
| 1×8192×28672 | 456 GB/s + 3× | **227.993 µs** · 3.481×<br>547.623 GB/s · 2.060 T/s<br>Spill 0 B · Met | **508.294 µs** · 1.562×<br>245.634 GB/s · 0.924 T/s<br>Spill 0 B · Miss | **227.452 µs** · 3.490×<br>548.926 GB/s · 2.065 T/s<br>Spill 0 B · Met | **487.393 µs** · 1.629×<br>256.168 GB/s · 0.964 T/s<br>Spill 0 B · Miss |
| 8×4096×4096 | 456 GB/s + 3× | **23.936 µs** · 2.900×<br>377.840 GB/s · 11.215 T/s<br>Spill 0 B · Miss | **55.142 µs** · 1.259×<br>164.012 GB/s · 4.868 T/s<br>Spill 0 B · Miss | **24.607 µs** · 2.821×<br>367.536 GB/s · 10.909 T/s<br>Spill 0 B · Miss | **54.152 µs** · 1.282×<br>167.011 GB/s · 4.957 T/s<br>Spill 0 B · Miss |
| 8×8192×28672 | 456 GB/s + 3× | **231.127 µs** · 3.443×<br>542.431 GB/s · 16.260 T/s<br>Spill 0 B · Met | **497.439 µs** · 1.600×<br>252.032 GB/s · 7.555 T/s<br>Spill 0 B · Miss | **223.716 µs** · 3.557×<br>560.400 GB/s · 16.799 T/s<br>Spill 0 B · Met | **497.378 µs** · 1.600×<br>252.063 GB/s · 7.556 T/s<br>Spill 0 B · Miss |
| 16×4096×14336 | 456 GB/s + 3× | **67.301 µs** · 3.123×<br>472.281 GB/s · 27.920 T/s<br>Spill 0 B · Met | **166.209 µs** · 1.264×<br>191.235 GB/s · 11.305 T/s<br>Spill 0 B · Miss | **67.241 µs** · 3.125×<br>472.702 GB/s · 27.945 T/s<br>Spill 0 B · Met | **199.200 µs** · 1.055×<br>159.563 GB/s · 9.433 T/s<br>Spill 0 B · Miss |
| 16×8192×28672 | 456 GB/s + 3× | **230.217 µs** · 3.465×<br>547.137 GB/s · 32.648 T/s<br>Spill 0 B · Met | **611.619 µs** · 1.304×<br>205.946 GB/s · 12.289 T/s<br>Spill 0 B · Miss | **233.181 µs** · 3.421×<br>540.182 GB/s · 32.233 T/s<br>Spill 0 B · Met | **872.963 µs** · 0.914×<br>144.290 GB/s · 8.610 T/s<br>Spill 0 B · Miss |

## Prefill and small batches

The goal is ≥1.5× speedup through M=64 and ≥70% of direct oneMKL BF16 throughput for M≥256. The 111 T/s threshold is reported separately.

| M×N×K | Goal | prefill-w4a16 BF16 | prefill-w4a16 FP16 | prefill-w4a8 INT8 |
| --- | --- | --- | --- | --- |
| 32×4096×14336 | 1.5× | **86.400 µs** · 2.440×<br>374.708 GB/s · 43.496 T/s<br>Spill 0 B · Met | **79.850 µs** · 2.640×<br>405.445 GB/s · 47.064 T/s<br>Spill 0 B · Met | **82.213 µs** · 2.564×<br>391.400 GB/s · 45.712 T/s<br>Spill 0 B · Met |
| 64×8192×8192 | 1.5× | **122.995 µs** · 1.989×<br>306.913 GB/s · 69.840 T/s<br>Spill 0 B · Met | **103.085 µs** · 2.373×<br>366.190 GB/s · 83.329 T/s<br>Spill 0 B · Met | **126.720 µs** · 1.931×<br>302.028 GB/s · 67.787 T/s<br>Spill 0 B · Met |
| 256×4096×14336 | 76.219 T/s | **405.129 µs** · 0.682×<br>100.295 GB/s · 74.210 T/s<br>Spill 0 B · Miss · <111 | **363.126 µs** · 0.760×<br>111.896 GB/s · 82.794 T/s<br>Spill 0 B · Met · <111 | **379.420 µs** · 0.728×<br>102.945 GB/s · 79.239 T/s<br>Spill 0 B · Met · <111 |
| 512×8192×8192 | 95.833 T/s | **683.978 µs** · 0.734×<br>76.653 GB/s · 100.470 T/s<br>Spill 0 B · Met · <111 | **548.866 µs** · 0.915×<br>95.522 GB/s · 125.203 T/s<br>Spill 0 B · Met · ≥111 | **644.128 µs** · 0.779×<br>87.907 GB/s · 106.686 T/s<br>Spill 0 B · Met · <111 |
| 2048×4096×4096 | 118.537 T/s | **711.460 µs** · 0.570×<br>59.690 GB/s · 96.589 T/s<br>Spill 0 B · Miss · <111 | **540.353 µs** · 0.751×<br>78.592 GB/s · 127.175 T/s<br>Spill 0 B · Met · ≥111 | **974.726 µs** · 0.416×<br>52.175 GB/s · 70.501 T/s<br>Spill 0 B · Miss · <111 |

## Dense references

Stock PyTorch dispatches to bundled oneDNN 3.14.1. Direct oneDNN 3.13.2 and oneMKL use preallocated outputs. Dense INT8 produces INT32.

| M×N×K | oneMKL BF16 | PyTorch BF16 | oneDNN BF16 | oneDNN INT8 |
| --- | --- | --- | --- | --- |
| 1×4096×4096 | **69.204 µs** · 1.000×<br>485.099 GB/s · 0.485 T/s<br>Spill 0 B | **74.342 µs** · 0.931×<br>451.573 GB/s · 0.451 T/s<br>Spill 0 B | **70.096 µs** · 0.987×<br>478.926 GB/s · 0.479 T/s<br>Spill 0 B | **38.768 µs** · 1.785×<br>433.288 GB/s · 0.866 T/s<br>Spill 0 B |
| 1×4096×14336 | **209.334 µs** · 1.000×<br>561.196 GB/s · 0.561 T/s<br>Spill 0 B | **213.861 µs** · 0.979×<br>549.317 GB/s · 0.549 T/s<br>Spill 0 B | **209.294 µs** · 1.000×<br>561.303 GB/s · 0.561 T/s<br>Spill 0 B | **109.154 µs** · 1.918×<br>538.239 GB/s · 1.076 T/s<br>Spill 0 B |
| 1×8192×28672 | **793.743 µs** · 1.000×<br>591.924 GB/s · 0.592 T/s<br>Spill 0 B | **794.604 µs** · 0.999×<br>591.283 GB/s · 0.591 T/s<br>Spill 0 B | **789.766 µs** · 1.005×<br>594.905 GB/s · 0.595 T/s<br>Spill 0 B | **400.862 µs** · 1.980×<br>586.093 GB/s · 1.172 T/s<br>Spill 0 B |
| 8×4096×4096 | **69.424 µs** · 1.000×<br>485.214 GB/s · 3.867 T/s<br>Spill 0 B | **74.141 µs** · 0.936×<br>454.344 GB/s · 3.621 T/s<br>Spill 0 B | **69.995 µs** · 0.992×<br>481.256 GB/s · 3.835 T/s<br>Spill 0 B | **38.618 µs** · 1.798×<br>438.683 GB/s · 6.951 T/s<br>Spill 0 B |
| 8×8192×28672 | **795.706 µs** · 1.000×<br>591.113 GB/s · 4.723 T/s<br>Spill 0 B | **796.046 µs** · 1.000×<br>590.860 GB/s · 4.721 T/s<br>Spill 0 B | **791.559 µs** · 1.005×<br>594.209 GB/s · 4.748 T/s<br>Spill 0 B | **401.353 µs** · 1.983×<br>586.448 GB/s · 9.364 T/s<br>Spill 0 B |
| 16×4096×14336 | **210.156 µs** · 1.000×<br>561.632 GB/s · 8.941 T/s<br>Spill 0 B | **213.932 µs** · 0.982×<br>551.719 GB/s · 8.783 T/s<br>Spill 0 B | **207.983 µs** · 1.010×<br>567.500 GB/s · 9.035 T/s<br>Spill 0 B | **115.844 µs** · 1.814×<br>511.134 GB/s · 16.221 T/s<br>Spill 0 B |
| 16×8192×28672 | **797.739 µs** · 1.000×<br>590.346 GB/s · 9.422 T/s<br>Spill 0 B | **806.281 µs** · 0.989×<br>584.091 GB/s · 9.322 T/s<br>Spill 0 B | **797.047 µs** · 1.001×<br>590.858 GB/s · 9.430 T/s<br>Spill 0 B | **404.338 µs** · 1.973×<br>583.334 GB/s · 18.589 T/s<br>Spill 0 B |
| 32×4096×14336 | **210.807 µs** · 1.000×<br>562.696 GB/s · 17.827 T/s<br>Spill 0 B | **214.532 µs** · 0.983×<br>552.925 GB/s · 17.518 T/s<br>Spill 0 B | **208.604 µs** · 1.011×<br>568.638 GB/s · 18.015 T/s<br>Spill 0 B | **116.786 µs** · 1.805×<br>511.220 GB/s · 32.179 T/s<br>Spill 0 B |
| 64×8192×8192 | **244.668 µs** · 1.000×<br>557.142 GB/s · 35.109 T/s<br>Spill 0 B | **253.211 µs** · 0.966×<br>538.345 GB/s · 33.924 T/s<br>Spill 0 B | **243.125 µs** · 1.006×<br>560.678 GB/s · 35.331 T/s<br>Spill 0 B | **126.490 µs** · 1.934×<br>551.271 GB/s · 67.910 T/s<br>Spill 0 B |
| 256×4096×14336 | **276.115 µs** · 1.000×<br>459.510 GB/s · 108.885 T/s<br>Spill 0 B | **279.300 µs** · 0.989×<br>454.270 GB/s · 107.643 T/s<br>Spill 0 B | **273.691 µs** · 1.009×<br>463.580 GB/s · 109.849 T/s<br>Spill 0 B | **141.112 µs** · 1.957×<br>471.856 GB/s · 213.056 T/s<br>Spill 0 B |
| 512×8192×8192 | **501.954 µs** · 1.000×<br>300.814 GB/s · 136.904 T/s<br>Spill 0 B | **431.508 µs** · 1.163×<br>349.924 GB/s · 159.254 T/s<br>Spill 0 B | **424.688 µs** · 1.182×<br>355.543 GB/s · 161.812 T/s<br>Spill 0 B | **220.592 µs** · 2.275×<br>399.291 GB/s · 311.523 T/s<br>Spill 0 B |
| 2048×4096×4096 | **405.810 µs** · 1.000×<br>165.370 GB/s · 169.339 T/s<br>Spill 0 B | **437.207 µs** · 0.928×<br>153.494 GB/s · 157.178 T/s<br>Spill 0 B | **420.742 µs** · 0.965×<br>159.501 GB/s · 163.329 T/s<br>Spill 0 B | **236.165 µs** · 1.718×<br>248.641 GB/s · 290.981 T/s<br>Spill 0 B |
