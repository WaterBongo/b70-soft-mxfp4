# Intel Arc Pro B70 MXFP4 · score-20261217T091138Z

Only Gate 1 passes receive scores. W4A16 checks BF16 and FP16. W4A8 checks exact activation planes and native INT8.

| Contender | Commit | Gate 1 | GRFs | Shape goals met | ≥111 T/s at M ≥ 256 |
| --- | --- | --- | --- | --- | --- |
| decode-esimd | `62b99b577eb7` | PASS | 128 | 10/14 | — |
| decode-triton | `792c5a8f0383` | PASS | 256 (requested) | 0/14 | — |
| prefill-w4a16 | `86dfd76c61f4` | PASS | 128,256 | 6/10 | 0/6 |
| prefill-w4a8 | `4c2d61a13e9b` | PASS | 128,256 | 3/5 | 0/3 |

Each cell gives median latency, speedup vs direct oneMKL BF16, effective bandwidth, throughput and peak Level Zero spill allocation per launch. T/s means TFLOPS for floating inputs and TOPS for INT8, counting 2MNK operations. Medians use 30 synchronized samples with a 64 MiB flush before each.

## Decode

The goal requires both ≥456 GB/s (75% of peak) and ≥3× speedup.

| M×N×K | Goal | decode-esimd BF16 | decode-triton BF16 | decode-esimd FP16 | decode-triton FP16 |
| --- | --- | --- | --- | --- | --- |
| 1×4096×4096 | 456 GB/s + 3× | **26.450 µs** · 2.616×<br>337.591 GB/s · 1.269 T/s<br>Spill 0 B · Miss | **77.206 µs** · 0.896×<br>115.655 GB/s · 0.435 T/s<br>Spill 0 B · Miss | **22.544 µs** · 3.070×<br>396.082 GB/s · 1.488 T/s<br>Spill 0 B · Miss | **53.901 µs** · 1.284×<br>165.661 GB/s · 0.623 T/s<br>Spill 0 B · Miss |
| 1×4096×14336 | 456 GB/s + 3× | **63.125 µs** · 3.316×<br>494.764 GB/s · 1.860 T/s<br>Spill 0 B · Met | **140.932 µs** · 1.485×<br>221.610 GB/s · 0.833 T/s<br>Spill 0 B · Miss | **61.773 µs** · 3.389×<br>505.593 GB/s · 1.901 T/s<br>Spill 0 B · Met | **136.305 µs** · 1.536×<br>229.133 GB/s · 0.862 T/s<br>Spill 0 B · Miss |
| 1×8192×28672 | 456 GB/s + 3× | **235.595 µs** · 3.369×<br>529.953 GB/s · 1.994 T/s<br>Spill 0 B · Met | **502.546 µs** · 1.579×<br>248.443 GB/s · 0.935 T/s<br>Spill 0 B · Miss | **228.464 µs** · 3.474×<br>546.494 GB/s · 2.056 T/s<br>Spill 0 B · Met | **484.840 µs** · 1.637×<br>257.516 GB/s · 0.969 T/s<br>Spill 0 B · Miss |
| 8×4096×4096 | 456 GB/s + 3× | **23.245 µs** · 2.987×<br>389.072 GB/s · 11.548 T/s<br>Spill 0 B · Miss | **58.048 µs** · 1.196×<br>155.802 GB/s · 4.624 T/s<br>Spill 0 B · Miss | **22.905 µs** · 3.031×<br>394.847 GB/s · 11.720 T/s<br>Spill 0 B · Miss | **56.595 µs** · 1.227×<br>159.802 GB/s · 4.743 T/s<br>Spill 0 B · Miss |
| 8×8192×28672 | 456 GB/s + 3× | **229.054 µs** · 3.474×<br>547.340 GB/s · 16.407 T/s<br>Spill 0 B · Met | **520.994 µs** · 1.527×<br>240.637 GB/s · 7.213 T/s<br>Spill 0 B · Miss | **224.007 µs** · 3.552×<br>559.672 GB/s · 16.777 T/s<br>Spill 0 B · Met | **508.365 µs** · 1.565×<br>246.615 GB/s · 7.393 T/s<br>Spill 0 B · Miss |
| 16×4096×14336 | 456 GB/s + 3× | **67.471 µs** · 3.115×<br>471.091 GB/s · 27.850 T/s<br>Spill 0 B · Met | **165.869 µs** · 1.267×<br>191.627 GB/s · 11.329 T/s<br>Spill 0 B · Miss | **67.151 µs** · 3.130×<br>473.336 GB/s · 27.982 T/s<br>Spill 0 B · Met | **203.606 µs** · 1.032×<br>156.110 GB/s · 9.229 T/s<br>Spill 0 B · Miss |
| 16×8192×28672 | 456 GB/s + 3× | **231.057 µs** · 3.453×<br>545.148 GB/s · 32.530 T/s<br>Spill 0 B · Met | **605.040 µs** · 1.318×<br>208.185 GB/s · 12.423 T/s<br>Spill 0 B · Miss | **233.021 µs** · 3.423×<br>540.553 GB/s · 32.255 T/s<br>Spill 0 B · Met | **881.666 µs** · 0.905×<br>142.866 GB/s · 8.525 T/s<br>Spill 0 B · Miss |

## Prefill and small batches

The goal is ≥1.5× speedup through M=64 and ≥70% of direct oneMKL BF16 throughput for M≥256. The 111 T/s threshold is reported separately.

| M×N×K | Goal | prefill-w4a16 BF16 | prefill-w4a16 FP16 | prefill-w4a8 INT8 |
| --- | --- | --- | --- | --- |
| 32×4096×14336 | 1.5× | **89.514 µs** · 2.355×<br>361.673 GB/s · 41.983 T/s<br>Spill 0 B · Met | **83.295 µs** · 2.531×<br>388.676 GB/s · 45.118 T/s<br>Spill 0 B · Met | **78.768 µs** · 2.676×<br>408.518 GB/s · 47.711 T/s<br>Spill 0 B · Met |
| 64×8192×8192 | 1.5× | **119.971 µs** · 2.039×<br>314.649 GB/s · 71.600 T/s<br>Spill 0 B · Met | **103.265 µs** · 2.369×<br>365.552 GB/s · 83.183 T/s<br>Spill 0 B · Met | **123.616 µs** · 1.979×<br>309.612 GB/s · 69.489 T/s<br>Spill 0 B · Met |
| 256×4096×14336 | 76.219 T/s | **408.224 µs** · 0.676×<br>99.534 GB/s · 73.648 T/s<br>Spill 0 B · Miss · <111 | **363.427 µs** · 0.760×<br>111.803 GB/s · 82.726 T/s<br>Spill 0 B · Met · <111 | **375.755 µs** · 0.735×<br>103.949 GB/s · 80.012 T/s<br>Spill 0 B · Met · <111 |
| 512×8192×8192 | 95.833 T/s | **734.034 µs** · 0.684×<br>71.426 GB/s · 93.619 T/s<br>Spill 0 B · Miss · <111 | **683.227 µs** · 0.735×<br>76.737 GB/s · 100.581 T/s<br>Spill 0 B · Met · <111 | **756.438 µs** · 0.664×<br>74.855 GB/s · 90.846 T/s<br>Spill 0 B · Miss · <111 |
| 2048×4096×4096 | 118.537 T/s | **744.310 µs** · 0.545×<br>57.056 GB/s · 92.326 T/s<br>Spill 0 B · Miss · <111 | **691.280 µs** · 0.587×<br>61.433 GB/s · 99.409 T/s<br>Spill 0 B · Miss · <111 | **821.957 µs** · 0.494×<br>61.872 GB/s · 83.605 T/s<br>Spill 0 B · Miss · <111 |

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
