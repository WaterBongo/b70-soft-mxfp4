# Intel Arc Pro B70 MXFP4 · score-20261217T091802Z

Only Gate 1 passes receive scores. W4A16 checks BF16 and FP16. W4A8 checks exact activation planes and native INT8.

| Contender | Commit | Gate 1 | GRFs | Shape goals met | ≥111 T/s at M ≥ 256 |
| --- | --- | --- | --- | --- | --- |
| decode-esimd | `8b2123265666` | PASS | 128 | 10/14 | — |
| decode-triton | `9eeeeb16c190` | PASS | 256 (requested) | 0/14 | — |
| prefill-w4a16 | `650431ac97e4` | PASS | 128,256 | 6/10 | 0/6 |
| prefill-w4a8 | `c10ee6ca3a09` | PASS | 128,256 | 4/5 | 0/3 |

Each cell gives median latency, speedup vs direct oneMKL BF16, effective bandwidth, throughput and peak Level Zero spill allocation per launch. T/s means TFLOPS for floating inputs and TOPS for INT8, counting 2MNK operations. Medians use 30 synchronized samples with a 64 MiB flush before each.

## Decode

The goal requires both ≥456 GB/s (75% of peak) and ≥3× speedup.

| M×N×K | Goal | decode-esimd BF16 | decode-triton BF16 | decode-esimd FP16 | decode-triton FP16 |
| --- | --- | --- | --- | --- | --- |
| 1×4096×4096 | 456 GB/s + 3× | **23.014 µs** · 3.007×<br>387.993 GB/s · 1.458 T/s<br>Spill 0 B · Miss | **140.501 µs** · 0.493×<br>63.553 GB/s · 0.239 T/s<br>Spill 0 B · Miss | **22.504 µs** · 3.075×<br>396.786 GB/s · 1.491 T/s<br>Spill 0 B · Miss | **54.071 µs** · 1.280×<br>165.140 GB/s · 0.621 T/s<br>Spill 0 B · Miss |
| 1×4096×14336 | 456 GB/s + 3× | **63.716 µs** · 3.285×<br>490.175 GB/s · 1.843 T/s<br>Spill 0 B · Met | **343.057 µs** · 0.610×<br>91.040 GB/s · 0.342 T/s<br>Spill 0 B · Miss | **61.813 µs** · 3.387×<br>505.266 GB/s · 1.900 T/s<br>Spill 0 B · Met | **137.226 µs** · 1.525×<br>227.595 GB/s · 0.856 T/s<br>Spill 0 B · Miss |
| 1×8192×28672 | 456 GB/s + 3× | **229.596 µs** · 3.457×<br>543.800 GB/s · 2.046 T/s<br>Spill 0 B · Met | **507.494 µs** · 1.564×<br>246.021 GB/s · 0.926 T/s<br>Spill 0 B · Miss | **227.483 µs** · 3.489×<br>548.851 GB/s · 2.065 T/s<br>Spill 0 B · Met | **492.261 µs** · 1.612×<br>253.634 GB/s · 0.954 T/s<br>Spill 0 B · Miss |
| 8×4096×4096 | 456 GB/s + 3× | **23.656 µs** · 2.935×<br>382.312 GB/s · 11.347 T/s<br>Spill 0 B · Miss | **56.716 µs** · 1.224×<br>159.461 GB/s · 4.733 T/s<br>Spill 0 B · Miss | **22.795 µs** · 3.046×<br>396.752 GB/s · 11.776 T/s<br>Spill 0 B · Miss | **56.134 µs** · 1.237×<br>161.114 GB/s · 4.782 T/s<br>Spill 0 B · Miss |
| 8×8192×28672 | 456 GB/s + 3× | **230.016 µs** · 3.459×<br>545.051 GB/s · 16.338 T/s<br>Spill 0 B · Met | **499.772 µs** · 1.592×<br>250.855 GB/s · 7.520 T/s<br>Spill 0 B · Miss | **224.057 µs** · 3.551×<br>559.547 GB/s · 16.773 T/s<br>Spill 0 B · Met | **499.191 µs** · 1.594×<br>251.147 GB/s · 7.528 T/s<br>Spill 0 B · Miss |
| 16×4096×14336 | 456 GB/s + 3× | **67.412 µs** · 3.117×<br>471.503 GB/s · 27.874 T/s<br>Spill 0 B · Met | **168.834 µs** · 1.245×<br>188.262 GB/s · 11.130 T/s<br>Spill 0 B · Miss | **67.051 µs** · 3.134×<br>474.042 GB/s · 28.024 T/s<br>Spill 0 B · Met | **200.943 µs** · 1.046×<br>158.179 GB/s · 9.351 T/s<br>Spill 0 B · Miss |
| 16×8192×28672 | 456 GB/s + 3× | **230.286 µs** · 3.464×<br>546.973 GB/s · 32.639 T/s<br>Spill 0 B · Met | **614.244 µs** · 1.299×<br>205.065 GB/s · 12.236 T/s<br>Spill 0 B · Miss | **232.860 µs** · 3.426×<br>540.927 GB/s · 32.278 T/s<br>Spill 0 B · Met | **874.556 µs** · 0.912×<br>144.028 GB/s · 8.594 T/s<br>Spill 0 B · Miss |

## Prefill and small batches

The goal is ≥1.5× speedup through M=64 and ≥70% of direct oneMKL BF16 throughput for M≥256. The 111 T/s threshold is reported separately.

| M×N×K | Goal | prefill-w4a16 BF16 | prefill-w4a16 FP16 | prefill-w4a8 INT8 |
| --- | --- | --- | --- | --- |
| 32×4096×14336 | 1.5× | **90.016 µs** · 2.342×<br>359.656 GB/s · 41.749 T/s<br>Spill 0 B · Met | **79.089 µs** · 2.665×<br>409.346 GB/s · 47.517 T/s<br>Spill 0 B · Met | **78.979 µs** · 2.669×<br>407.427 GB/s · 47.583 T/s<br>Spill 0 B · Met |
| 64×8192×8192 | 1.5× | **123.115 µs** · 1.987×<br>306.614 GB/s · 69.772 T/s<br>Spill 0 B · Met | **102.274 µs** · 2.392×<br>369.094 GB/s · 83.989 T/s<br>Spill 0 B · Met | **122.986 µs** · 1.989×<br>311.198 GB/s · 69.845 T/s<br>Spill 0 B · Met |
| 256×4096×14336 | 76.219 T/s | **410.287 µs** · 0.673×<br>99.034 GB/s · 73.277 T/s<br>Spill 0 B · Miss · <111 | **363.206 µs** · 0.760×<br>111.871 GB/s · 82.776 T/s<br>Spill 0 B · Met · <111 | **375.134 µs** · 0.736×<br>104.121 GB/s · 80.144 T/s<br>Spill 0 B · Met · <111 |
| 512×8192×8192 | 95.833 T/s | **779.994 µs** · 0.644×<br>67.217 GB/s · 88.103 T/s<br>Spill 0 B · Miss · <111 | **637.950 µs** · 0.787×<br>82.183 GB/s · 107.719 T/s<br>Spill 0 B · Met · <111 | **653.664 µs** · 0.768×<br>86.624 GB/s · 105.130 T/s<br>Spill 0 B · Met · <111 |
| 2048×4096×4096 | 118.537 T/s | **812.113 µs** · 0.500×<br>52.292 GB/s · 84.618 T/s<br>Spill 0 B · Miss · <111 | **665.642 µs** · 0.610×<br>63.799 GB/s · 103.238 T/s<br>Spill 0 B · Miss · <111 | **705.502 µs** · 0.575×<br>72.085 GB/s · 97.405 T/s<br>Spill 0 B · Miss · <111 |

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
