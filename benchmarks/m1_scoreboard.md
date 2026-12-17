# Intel Arc Pro B70 MXFP4 · score-20261217T091324Z

Only Gate 1 passes receive scores. W4A16 checks BF16 and FP16. W4A8 checks exact activation planes and native INT8.

| Contender | Commit | Gate 1 | GRFs | Shape goals met | ≥111 T/s at M ≥ 256 |
| --- | --- | --- | --- | --- | --- |
| decode-esimd | `62b99b577eb7` | PASS | 128 | 10/14 | — |
| decode-triton | `792c5a8f0383` | PASS | 256 (requested) | 0/14 | — |
| prefill-w4a16 | `25b5f0c064df` | PASS | 128,256 | 7/10 | 0/6 |
| prefill-w4a8 | `48cdf27a9e55` | PASS | 128,256 | 4/5 | 0/3 |

Each cell gives median latency, speedup vs direct oneMKL BF16, effective bandwidth, throughput and peak Level Zero spill allocation per launch. T/s means TFLOPS for floating inputs and TOPS for INT8, counting 2MNK operations. Medians use 30 synchronized samples with a 64 MiB flush before each.

## Decode

The goal requires both ≥456 GB/s (75% of peak) and ≥3× speedup.

| M×N×K | Goal | decode-esimd BF16 | decode-triton BF16 | decode-esimd FP16 | decode-triton FP16 |
| --- | --- | --- | --- | --- | --- |
| 1×4096×4096 | 456 GB/s + 3× | **26.179 µs** · 2.643×<br>341.086 GB/s · 1.282 T/s<br>Spill 0 B · Miss | **59.540 µs** · 1.162×<br>149.971 GB/s · 0.564 T/s<br>Spill 0 B · Miss | **22.184 µs** · 3.120×<br>402.510 GB/s · 1.513 T/s<br>Spill 0 B · Miss | **53.871 µs** · 1.285×<br>165.753 GB/s · 0.623 T/s<br>Spill 0 B · Miss |
| 1×4096×14336 | 456 GB/s + 3× | **63.315 µs** · 3.306×<br>493.280 GB/s · 1.855 T/s<br>Spill 0 B · Met | **140.411 µs** · 1.491×<br>222.433 GB/s · 0.836 T/s<br>Spill 0 B · Miss | **61.593 µs** · 3.399×<br>507.071 GB/s · 1.907 T/s<br>Spill 0 B · Met | **136.115 µs** · 1.538×<br>229.453 GB/s · 0.863 T/s<br>Spill 0 B · Miss |
| 1×8192×28672 | 456 GB/s + 3× | **235.284 µs** · 3.374×<br>530.653 GB/s · 1.997 T/s<br>Spill 0 B · Met | **502.797 µs** · 1.579×<br>248.319 GB/s · 0.934 T/s<br>Spill 0 B · Miss | **226.911 µs** · 3.498×<br>550.235 GB/s · 2.070 T/s<br>Spill 0 B · Met | **486.121 µs** · 1.633×<br>256.838 GB/s · 0.966 T/s<br>Spill 0 B · Miss |
| 8×4096×4096 | 456 GB/s + 3× | **22.914 µs** · 3.030×<br>394.692 GB/s · 11.715 T/s<br>Spill 0 B · Miss | **57.987 µs** · 1.197×<br>155.965 GB/s · 4.629 T/s<br>Spill 0 B · Miss | **22.805 µs** · 3.044×<br>396.578 GB/s · 11.771 T/s<br>Spill 0 B · Miss | **56.615 µs** · 1.226×<br>159.745 GB/s · 4.741 T/s<br>Spill 0 B · Miss |
| 8×8192×28672 | 456 GB/s + 3× | **226.010 µs** · 3.521×<br>554.712 GB/s · 16.628 T/s<br>Spill 0 B · Met | **518.290 µs** · 1.535×<br>241.892 GB/s · 7.251 T/s<br>Spill 0 B · Miss | **224.348 µs** · 3.547×<br>558.821 GB/s · 16.751 T/s<br>Spill 0 B · Met | **505.701 µs** · 1.573×<br>247.914 GB/s · 7.431 T/s<br>Spill 0 B · Miss |
| 16×4096×14336 | 456 GB/s + 3× | **67.492 µs** · 3.114×<br>470.944 GB/s · 27.841 T/s<br>Spill 0 B · Met | **165.599 µs** · 1.269×<br>191.939 GB/s · 11.347 T/s<br>Spill 0 B · Miss | **66.480 µs** · 3.161×<br>478.113 GB/s · 28.265 T/s<br>Spill 0 B · Met | **199.861 µs** · 1.052×<br>159.035 GB/s · 9.402 T/s<br>Spill 0 B · Miss |
| 16×8192×28672 | 456 GB/s + 3× | **230.426 µs** · 3.462×<br>546.641 GB/s · 32.619 T/s<br>Spill 0 B · Met | **603.649 µs** · 1.322×<br>208.665 GB/s · 12.451 T/s<br>Spill 0 B · Miss | **231.789 µs** · 3.442×<br>543.426 GB/s · 32.427 T/s<br>Spill 0 B · Met | **882.408 µs** · 0.904×<br>142.746 GB/s · 8.518 T/s<br>Spill 0 B · Miss |

## Prefill and small batches

The goal is ≥1.5× speedup through M=64 and ≥70% of direct oneMKL BF16 throughput for M≥256. The 111 T/s threshold is reported separately.

| M×N×K | Goal | prefill-w4a16 BF16 | prefill-w4a16 FP16 | prefill-w4a8 INT8 |
| --- | --- | --- | --- | --- |
| 32×4096×14336 | 1.5× | **88.203 µs** · 2.390×<br>367.049 GB/s · 42.607 T/s<br>Spill 0 B · Met | **82.905 µs** · 2.543×<br>390.505 GB/s · 45.330 T/s<br>Spill 0 B · Met | **79.019 µs** · 2.668×<br>407.221 GB/s · 47.559 T/s<br>Spill 0 B · Met |
| 64×8192×8192 | 1.5× | **118.148 µs** · 2.071×<br>319.504 GB/s · 72.705 T/s<br>Spill 0 B · Met | **105.959 µs** · 2.309×<br>356.258 GB/s · 81.068 T/s<br>Spill 0 B · Met | **123.536 µs** · 1.981×<br>309.813 GB/s · 69.534 T/s<br>Spill 0 B · Met |
| 256×4096×14336 | 76.219 T/s | **400.583 µs** · 0.689×<br>101.433 GB/s · 75.053 T/s<br>Spill 0 B · Miss · <111 | **367.553 µs** · 0.751×<br>110.548 GB/s · 81.797 T/s<br>Spill 0 B · Met · <111 | **375.445 µs** · 0.735×<br>104.035 GB/s · 80.078 T/s<br>Spill 0 B · Met · <111 |
| 512×8192×8192 | 95.833 T/s | **706.914 µs** · 0.710×<br>74.166 GB/s · 97.211 T/s<br>Spill 0 B · Met · <111 | **674.605 µs** · 0.744×<br>77.718 GB/s · 101.866 T/s<br>Spill 0 B · Met · <111 | **704.971 µs** · 0.712×<br>80.320 GB/s · 97.478 T/s<br>Spill 0 B · Met · <111 |
| 2048×4096×4096 | 118.537 T/s | **730.659 µs** · 0.555×<br>58.122 GB/s · 94.051 T/s<br>Spill 0 B · Miss · <111 | **684.420 µs** · 0.593×<br>62.049 GB/s · 100.405 T/s<br>Spill 0 B · Miss · <111 | **796.098 µs** · 0.510×<br>63.882 GB/s · 86.320 T/s<br>Spill 0 B · Miss · <111 |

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
