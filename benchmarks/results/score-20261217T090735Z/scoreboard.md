# Intel Arc Pro B70 MXFP4 · score-20261217T090735Z

Only Gate 1 passes receive scores. W4A16 checks BF16 and FP16. W4A8 checks exact activation planes and native INT8.

| Contender | Commit | Gate 1 | GRFs | Shape goals met | ≥111 T/s at M ≥ 256 |
| --- | --- | --- | --- | --- | --- |
| decode-esimd | `4a3dbf1b341e` | PASS | 128 | 10/14 | — |
| decode-triton | `792c5a8f0383` | PASS | 256 (requested) | 0/14 | — |
| prefill-w4a16 | `b4694fe49a8d` | PASS | 128,256 | 4/10 | 0/6 |
| prefill-w4a8 | `efb39abfa419` | PASS | 128 | 3/5 | 0/3 |

Each cell gives median latency, speedup vs direct oneMKL BF16, effective bandwidth, throughput and peak Level Zero spill allocation per launch. T/s means TFLOPS for floating inputs and TOPS for INT8, counting 2MNK operations. Medians use 30 synchronized samples with a 64 MiB flush before each.

## Decode

The goal requires both ≥456 GB/s (75% of peak) and ≥3× speedup.

| M×N×K | Goal | decode-esimd BF16 | decode-triton BF16 | decode-esimd FP16 | decode-triton FP16 |
| --- | --- | --- | --- | --- | --- |
| 1×4096×4096 | 456 GB/s + 3× | **25.519 µs** · 2.712×<br>349.907 GB/s · 1.315 T/s<br>Spill 0 B · Miss | **56.084 µs** · 1.234×<br>159.213 GB/s · 0.598 T/s<br>Spill 0 B · Miss | **21.783 µs** · 3.177×<br>409.920 GB/s · 1.540 T/s<br>Spill 0 B · Miss | **53.691 µs** · 1.289×<br>166.309 GB/s · 0.625 T/s<br>Spill 0 B · Miss |
| 1×4096×14336 | 456 GB/s + 3× | **66.620 µs** · 3.142×<br>468.808 GB/s · 1.763 T/s<br>Spill 0 B · Met | **141.182 µs** · 1.483×<br>221.218 GB/s · 0.832 T/s<br>Spill 0 B · Miss | **61.663 µs** · 3.395×<br>506.495 GB/s · 1.905 T/s<br>Spill 0 B · Met | **136.175 µs** · 1.537×<br>229.352 GB/s · 0.862 T/s<br>Spill 0 B · Miss |
| 1×8192×28672 | 456 GB/s + 3× | **235.925 µs** · 3.364×<br>529.212 GB/s · 1.991 T/s<br>Spill 0 B · Met | **503.818 µs** · 1.575×<br>247.816 GB/s · 0.932 T/s<br>Spill 0 B · Miss | **227.742 µs** · 3.485×<br>548.227 GB/s · 2.063 T/s<br>Spill 0 B · Met | **483.768 µs** · 1.641×<br>258.087 GB/s · 0.971 T/s<br>Spill 0 B · Miss |
| 8×4096×4096 | 456 GB/s + 3× | **22.293 µs** · 3.114×<br>405.686 GB/s · 12.041 T/s<br>Spill 0 B · Miss | **57.516 µs** · 1.207×<br>157.243 GB/s · 4.667 T/s<br>Spill 0 B · Miss | **21.943 µs** · 3.164×<br>412.157 GB/s · 12.233 T/s<br>Spill 0 B · Miss | **56.325 µs** · 1.233×<br>160.568 GB/s · 4.766 T/s<br>Spill 0 B · Miss |
| 8×8192×28672 | 456 GB/s + 3× | **234.262 µs** · 3.397×<br>535.172 GB/s · 16.042 T/s<br>Spill 0 B · Met | **518.590 µs** · 1.534×<br>241.752 GB/s · 7.247 T/s<br>Spill 0 B · Miss | **224.227 µs** · 3.549×<br>559.123 GB/s · 16.760 T/s<br>Spill 0 B · Met | **506.693 µs** · 1.570×<br>247.429 GB/s · 7.417 T/s<br>Spill 0 B · Miss |
| 16×4096×14336 | 456 GB/s + 3× | **67.201 µs** · 3.127×<br>472.983 GB/s · 27.962 T/s<br>Spill 0 B · Met | **165.689 µs** · 1.268×<br>191.835 GB/s · 11.341 T/s<br>Spill 0 B · Miss | **66.760 µs** · 3.148×<br>476.108 GB/s · 28.146 T/s<br>Spill 0 B · Met | **202.996 µs** · 1.035×<br>156.579 GB/s · 9.257 T/s<br>Spill 0 B · Miss |
| 16×8192×28672 | 456 GB/s + 3× | **230.076 µs** · 3.467×<br>547.472 GB/s · 32.668 T/s<br>Spill 0 B · Met | **604.600 µs** · 1.319×<br>208.336 GB/s · 12.432 T/s<br>Spill 0 B · Miss | **231.668 µs** · 3.443×<br>543.710 GB/s · 32.444 T/s<br>Spill 0 B · Met | **880.785 µs** · 0.906×<br>143.009 GB/s · 8.534 T/s<br>Spill 0 B · Miss |

## Prefill and small batches

The goal is ≥1.5× speedup through M=64 and ≥70% of direct oneMKL BF16 throughput for M≥256. The 111 T/s threshold is reported separately.

| M×N×K | Goal | prefill-w4a16 BF16 | prefill-w4a16 FP16 | prefill-w4a8 INT8 |
| --- | --- | --- | --- | --- |
| 32×4096×14336 | 1.5× | **86.370 µs** · 2.441×<br>374.838 GB/s · 43.512 T/s<br>Spill 0 B · Met | **86.971 µs** · 2.424×<br>372.248 GB/s · 43.211 T/s<br>Spill 0 B · Met | **86.250 µs** · 2.444×<br>373.080 GB/s · 43.572 T/s<br>Spill 0 B · Met |
| 64×8192×8192 | 1.5× | **113.160 µs** · 2.162×<br>333.587 GB/s · 75.910 T/s<br>Spill 0 B · Met | **116.355 µs** · 2.103×<br>324.427 GB/s · 73.825 T/s<br>Spill 0 B · Met | **131.208 µs** · 1.865×<br>291.697 GB/s · 65.468 T/s<br>Spill 0 B · Met |
| 256×4096×14336 | 76.219 T/s | **406.451 µs** · 0.679×<br>99.969 GB/s · 73.969 T/s<br>Spill 0 B · Miss · <111 | **407.143 µs** · 0.678×<br>99.799 GB/s · 73.843 T/s<br>Spill 0 B · Miss · <111 | **497.529 µs** · 0.555×<br>78.507 GB/s · 60.428 T/s<br>Spill 0 B · Miss · <111 |
| 512×8192×8192 | 95.833 T/s | **946.354 µs** · 0.530×<br>55.401 GB/s · 72.615 T/s<br>Spill 0 B · Miss · <111 | **970.399 µs** · 0.517×<br>54.028 GB/s · 70.816 T/s<br>Spill 0 B · Miss · <111 | **673.724 µs** · 0.745×<br>84.045 GB/s · 101.999 T/s<br>Spill 0 B · Met · <111 |
| 2048×4096×4096 | 118.537 T/s | **877.350 µs** · 0.463×<br>48.404 GB/s · 78.326 T/s<br>Spill 0 B · Miss · <111 | **908.176 µs** · 0.447×<br>46.761 GB/s · 75.668 T/s<br>Spill 0 B · Miss · <111 | **666.873 µs** · 0.609×<br>76.260 GB/s · 103.047 T/s<br>Spill 0 B · Miss · <111 |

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
