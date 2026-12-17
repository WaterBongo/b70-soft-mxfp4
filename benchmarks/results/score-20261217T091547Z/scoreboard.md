# Intel Arc Pro B70 MXFP4 · score-20261217T091547Z

Only Gate 1 passes receive scores. W4A16 checks BF16 and FP16. W4A8 checks exact activation planes and native INT8.

| Contender | Commit | Gate 1 | GRFs | Shape goals met | ≥111 T/s at M ≥ 256 |
| --- | --- | --- | --- | --- | --- |
| decode-esimd | `62b99b577eb7` | PASS | 128 | 10/14 | — |
| decode-triton | `792c5a8f0383` | PASS | 256 (requested) | 0/14 | — |
| prefill-w4a16 | `8c5f698aad12` | PASS | 128,256 | 6/10 | 0/6 |
| prefill-w4a8 | `c10ee6ca3a09` | PASS | 128,256 | 4/5 | 0/3 |

Each cell gives median latency, speedup vs direct oneMKL BF16, effective bandwidth, throughput and peak Level Zero spill allocation per launch. T/s means TFLOPS for floating inputs and TOPS for INT8, counting 2MNK operations. Medians use 30 synchronized samples with a 64 MiB flush before each.

## Decode

The goal requires both ≥456 GB/s (75% of peak) and ≥3× speedup.

| M×N×K | Goal | decode-esimd BF16 | decode-triton BF16 | decode-esimd FP16 | decode-triton FP16 |
| --- | --- | --- | --- | --- | --- |
| 1×4096×4096 | 456 GB/s + 3× | **23.445 µs** · 2.952×<br>380.861 GB/s · 1.431 T/s<br>Spill 0 B · Miss | **59.800 µs** · 1.157×<br>149.319 GB/s · 0.561 T/s<br>Spill 0 B · Miss | **21.873 µs** · 3.164×<br>408.233 GB/s · 1.534 T/s<br>Spill 0 B · Miss | **53.300 µs** · 1.298×<br>167.529 GB/s · 0.630 T/s<br>Spill 0 B · Miss |
| 1×4096×14336 | 456 GB/s + 3× | **62.875 µs** · 3.329×<br>496.732 GB/s · 1.868 T/s<br>Spill 0 B · Met | **139.189 µs** · 1.504×<br>224.386 GB/s · 0.844 T/s<br>Spill 0 B · Miss | **61.313 µs** · 3.414×<br>509.386 GB/s · 1.915 T/s<br>Spill 0 B · Met | **135.934 µs** · 1.540×<br>229.759 GB/s · 0.864 T/s<br>Spill 0 B · Miss |
| 1×8192×28672 | 456 GB/s + 3× | **235.525 µs** · 3.370×<br>530.110 GB/s · 1.995 T/s<br>Spill 0 B · Met | **504.349 µs** · 1.574×<br>247.555 GB/s · 0.931 T/s<br>Spill 0 B · Miss | **228.594 µs** · 3.472×<br>546.184 GB/s · 2.055 T/s<br>Spill 0 B · Met | **484.549 µs** · 1.638×<br>257.671 GB/s · 0.969 T/s<br>Spill 0 B · Miss |
| 8×4096×4096 | 456 GB/s + 3× | **22.534 µs** · 3.081×<br>401.348 GB/s · 11.912 T/s<br>Spill 0 B · Miss | **58.228 µs** · 1.192×<br>155.320 GB/s · 4.610 T/s<br>Spill 0 B · Miss | **22.233 µs** · 3.123×<br>406.781 GB/s · 12.074 T/s<br>Spill 0 B · Miss | **56.424 µs** · 1.230×<br>160.286 GB/s · 4.757 T/s<br>Spill 0 B · Miss |
| 8×8192×28672 | 456 GB/s + 3× | **232.210 µs** · 3.427×<br>539.901 GB/s · 16.184 T/s<br>Spill 0 B · Met | **520.674 µs** · 1.528×<br>240.785 GB/s · 7.218 T/s<br>Spill 0 B · Miss | **223.556 µs** · 3.559×<br>560.801 GB/s · 16.811 T/s<br>Spill 0 B · Met | **505.570 µs** · 1.574×<br>247.978 GB/s · 7.433 T/s<br>Spill 0 B · Miss |
| 16×4096×14336 | 456 GB/s + 3× | **66.650 µs** · 3.153×<br>476.894 GB/s · 28.193 T/s<br>Spill 0 B · Met | **165.470 µs** · 1.270×<br>192.089 GB/s · 11.356 T/s<br>Spill 0 B · Miss | **67.471 µs** · 3.115×<br>471.091 GB/s · 27.850 T/s<br>Spill 0 B · Met | **220.883 µs** · 0.951×<br>143.900 GB/s · 8.507 T/s<br>Spill 0 B · Miss |
| 16×8192×28672 | 456 GB/s + 3× | **230.146 µs** · 3.466×<br>547.306 GB/s · 32.658 T/s<br>Spill 0 B · Met | **604.009 µs** · 1.321×<br>208.540 GB/s · 12.444 T/s<br>Spill 0 B · Miss | **232.871 µs** · 3.426×<br>540.901 GB/s · 32.276 T/s<br>Spill 0 B · Met | **881.396 µs** · 0.905×<br>142.910 GB/s · 8.528 T/s<br>Spill 0 B · Miss |

## Prefill and small batches

The goal is ≥1.5× speedup through M=64 and ≥70% of direct oneMKL BF16 throughput for M≥256. The 111 T/s threshold is reported separately.

| M×N×K | Goal | prefill-w4a16 BF16 | prefill-w4a16 FP16 | prefill-w4a8 INT8 |
| --- | --- | --- | --- | --- |
| 32×4096×14336 | 1.5× | **84.146 µs** · 2.505×<br>384.745 GB/s · 44.662 T/s<br>Spill 0 B · Met | **79.269 µs** · 2.659×<br>408.417 GB/s · 47.409 T/s<br>Spill 0 B · Met | **84.107 µs** · 2.506×<br>382.586 GB/s · 44.682 T/s<br>Spill 0 B · Met |
| 64×8192×8192 | 1.5× | **114.212 µs** · 2.142×<br>330.515 GB/s · 75.210 T/s<br>Spill 0 B · Met | **104.126 µs** · 2.350×<br>362.529 GB/s · 82.496 T/s<br>Spill 0 B · Met | **123.456 µs** · 1.982×<br>310.013 GB/s · 69.579 T/s<br>Spill 0 B · Met |
| 256×4096×14336 | 76.219 T/s | **524.840 µs** · 0.526×<br>77.418 GB/s · 57.284 T/s<br>Spill 0 B · Miss · <111 | **481.094 µs** · 0.574×<br>84.458 GB/s · 62.493 T/s<br>Spill 0 B · Miss · <111 | **376.367 µs** · 0.734×<br>103.780 GB/s · 79.882 T/s<br>Spill 0 B · Met · <111 |
| 512×8192×8192 | 95.833 T/s | **683.779 µs** · 0.734×<br>76.675 GB/s · 100.500 T/s<br>Spill 0 B · Met · <111 | **636.397 µs** · 0.789×<br>82.384 GB/s · 107.982 T/s<br>Spill 0 B · Met · <111 | **653.032 µs** · 0.769×<br>86.708 GB/s · 105.231 T/s<br>Spill 0 B · Met · <111 |
| 2048×4096×4096 | 118.537 T/s | **726.143 µs** · 0.559×<br>58.483 GB/s · 94.636 T/s<br>Spill 0 B · Miss · <111 | **660.694 µs** · 0.614×<br>64.277 GB/s · 104.011 T/s<br>Spill 0 B · Miss · <111 | **721.956 µs** · 0.562×<br>70.442 GB/s · 95.185 T/s<br>Spill 0 B · Miss · <111 |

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
