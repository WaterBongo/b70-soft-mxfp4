# Intel Arc Pro B70 MXFP4 · score-20261217T092207Z

Only Gate 1 passes receive scores. W4A16 checks BF16 and FP16. W4A8 checks exact activation planes and native INT8.

| Contender | Commit | Gate 1 | GRFs | Shape goals met | ≥111 T/s at M ≥ 256 |
| --- | --- | --- | --- | --- | --- |
| decode-esimd | `33acbc61851d` | PASS | 128 | 10/14 | — |
| decode-triton | `9eeeeb16c190` | PASS | 256 (requested) | 0/14 | — |
| prefill-w4a16 | `535de09a87f0` | PASS | 128,256 | 8/10 | 2/6 |
| prefill-w4a8 | `7fd6b5e7a88d` | PASS | 128,256 | 4/5 | 0/3 |

Each cell gives median latency, speedup vs direct oneMKL BF16, effective bandwidth, throughput and peak Level Zero spill allocation per launch. T/s means TFLOPS for floating inputs and TOPS for INT8, counting 2MNK operations. Medians use 30 synchronized samples with a 64 MiB flush before each.

## Decode

The goal requires both ≥456 GB/s (75% of peak) and ≥3× speedup.

| M×N×K | Goal | decode-esimd BF16 | decode-triton BF16 | decode-esimd FP16 | decode-triton FP16 |
| --- | --- | --- | --- | --- | --- |
| 1×4096×4096 | 456 GB/s + 3× | **26.600 µs** · 2.602×<br>335.687 GB/s · 1.261 T/s<br>Spill 0 B · Miss | **54.552 µs** · 1.269×<br>163.684 GB/s · 0.615 T/s<br>Spill 0 B · Miss | **21.913 µs** · 3.158×<br>407.488 GB/s · 1.531 T/s<br>Spill 0 B · Miss | **52.228 µs** · 1.325×<br>170.967 GB/s · 0.642 T/s<br>Spill 0 B · Miss |
| 1×4096×14336 | 456 GB/s + 3× | **63.946 µs** · 3.274×<br>488.412 GB/s · 1.837 T/s<br>Spill 0 B · Met | **140.701 µs** · 1.488×<br>221.974 GB/s · 0.835 T/s<br>Spill 0 B · Miss | **61.633 µs** · 3.396×<br>506.742 GB/s · 1.905 T/s<br>Spill 0 B · Met | **135.003 µs** · 1.551×<br>231.343 GB/s · 0.870 T/s<br>Spill 0 B · Miss |
| 1×8192×28672 | 456 GB/s + 3× | **223.346 µs** · 3.554×<br>559.017 GB/s · 2.103 T/s<br>Spill 0 B · Met | **508.114 µs** · 1.562×<br>245.721 GB/s · 0.925 T/s<br>Spill 0 B · Miss | **227.813 µs** · 3.484×<br>548.056 GB/s · 2.062 T/s<br>Spill 0 B · Met | **486.071 µs** · 1.633×<br>256.864 GB/s · 0.966 T/s<br>Spill 0 B · Miss |
| 8×4096×4096 | 456 GB/s + 3× | **23.616 µs** · 2.940×<br>382.959 GB/s · 11.367 T/s<br>Spill 0 B · Miss | **54.953 µs** · 1.263×<br>164.576 GB/s · 4.885 T/s<br>Spill 0 B · Miss | **22.284 µs** · 3.115×<br>405.850 GB/s · 12.046 T/s<br>Spill 0 B · Miss | **54.442 µs** · 1.275×<br>166.121 GB/s · 4.931 T/s<br>Spill 0 B · Miss |
| 8×8192×28672 | 456 GB/s + 3× | **230.998 µs** · 3.445×<br>542.734 GB/s · 16.269 T/s<br>Spill 0 B · Met | **497.378 µs** · 1.600×<br>252.063 GB/s · 7.556 T/s<br>Spill 0 B · Miss | **223.706 µs** · 3.557×<br>560.425 GB/s · 16.799 T/s<br>Spill 0 B · Met | **496.616 µs** · 1.602×<br>252.449 GB/s · 7.567 T/s<br>Spill 0 B · Miss |
| 16×4096×14336 | 456 GB/s + 3× | **68.373 µs** · 3.074×<br>464.876 GB/s · 27.482 T/s<br>Spill 0 B · Met | **166.520 µs** · 1.262×<br>190.878 GB/s · 11.284 T/s<br>Spill 0 B · Miss | **66.150 µs** · 3.177×<br>480.498 GB/s · 28.406 T/s<br>Spill 0 B · Met | **197.166 µs** · 1.066×<br>161.209 GB/s · 9.530 T/s<br>Spill 0 B · Miss |
| 16×8192×28672 | 456 GB/s + 3× | **229.675 µs** · 3.473×<br>548.428 GB/s · 32.725 T/s<br>Spill 0 B · Met | **611.830 µs** · 1.304×<br>205.874 GB/s · 12.285 T/s<br>Spill 0 B · Miss | **231.378 µs** · 3.448×<br>544.391 GB/s · 32.484 T/s<br>Spill 0 B · Met | **873.003 µs** · 0.914×<br>144.284 GB/s · 8.610 T/s<br>Spill 0 B · Miss |

## Prefill and small batches

The goal is ≥1.5× speedup through M=64 and ≥70% of direct oneMKL BF16 throughput for M≥256. The 111 T/s threshold is reported separately.

| M×N×K | Goal | prefill-w4a16 BF16 | prefill-w4a16 FP16 | prefill-w4a8 INT8 |
| --- | --- | --- | --- | --- |
| 32×4096×14336 | 1.5× | **90.036 µs** · 2.341×<br>359.576 GB/s · 41.740 T/s<br>Spill 0 B · Met | **79.309 µs** · 2.658×<br>408.211 GB/s · 47.385 T/s<br>Spill 0 B · Met | **82.624 µs** · 2.551×<br>389.453 GB/s · 45.484 T/s<br>Spill 0 B · Met |
| 64×8192×8192 | 1.5× | **126.580 µs** · 1.933×<br>298.220 GB/s · 67.862 T/s<br>Spill 0 B · Met | **102.504 µs** · 2.387×<br>368.266 GB/s · 83.801 T/s<br>Spill 0 B · Met | **124.167 µs** · 1.970×<br>308.238 GB/s · 69.180 T/s<br>Spill 0 B · Met |
| 256×4096×14336 | 76.219 T/s | **416.377 µs** · 0.663×<br>97.585 GB/s · 72.206 T/s<br>Spill 0 B · Miss · <111 | **361.804 µs** · 0.763×<br>112.305 GB/s · 83.097 T/s<br>Spill 0 B · Met · <111 | **363.407 µs** · 0.760×<br>107.481 GB/s · 82.730 T/s<br>Spill 0 B · Met · <111 |
| 512×8192×8192 | 95.833 T/s | **687.854 µs** · 0.730×<br>76.221 GB/s · 99.904 T/s<br>Spill 0 B · Met · <111 | **547.724 µs** · 0.916×<br>95.721 GB/s · 125.464 T/s<br>Spill 0 B · Met · ≥111 | **688.566 µs** · 0.729×<br>82.233 GB/s · 99.801 T/s<br>Spill 0 B · Met · <111 |
| 2048×4096×4096 | 118.537 T/s | **697.349 µs** · 0.582×<br>60.898 GB/s · 98.544 T/s<br>Spill 0 B · Miss · <111 | **541.294 µs** · 0.750×<br>78.455 GB/s · 126.954 T/s<br>Spill 0 B · Met · ≥111 | **754.705 µs** · 0.538×<br>67.385 GB/s · 91.055 T/s<br>Spill 0 B · Miss · <111 |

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
