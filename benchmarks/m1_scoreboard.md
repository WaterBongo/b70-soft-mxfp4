# Intel Arc Pro B70 MXFP4 · score-20261217T090315Z

Only Gate 1 passes receive scores. W4A16 checks BF16 and FP16. W4A8 checks exact activation planes and native INT8.

| Contender | Commit | Gate 1 | GRFs | Shape goals met | ≥111 T/s at M ≥ 256 |
| --- | --- | --- | --- | --- | --- |
| decode-esimd | `f61717da4132` | PASS | 256 | 3/14 | — |
| decode-triton | `792c5a8f0383` | PASS | 256 (requested) | 0/14 | — |
| prefill-w4a16 | `7f36b5504996` | PASS | 256 | 0/10 | 0/6 |
| prefill-w4a8 | `5eff13416526` | PASS | 256 | 0/5 | 0/3 |

Each cell gives median latency, speedup vs direct oneMKL BF16, effective bandwidth, throughput and peak Level Zero spill allocation per launch. T/s means TFLOPS for floating inputs and TOPS for INT8, counting 2MNK operations. Medians use 30 synchronized samples with a 64 MiB flush before each.

## Decode

The goal requires both ≥456 GB/s (75% of peak) and ≥3× speedup.

| M×N×K | Goal | decode-esimd BF16 | decode-triton BF16 | decode-esimd FP16 | decode-triton FP16 |
| --- | --- | --- | --- | --- | --- |
| 1×4096×4096 | 456 GB/s + 3× | **26.870 µs** · 2.576×<br>332.314 GB/s · 1.249 T/s<br>Spill 0 B · Miss | **56.095 µs** · 1.234×<br>159.181 GB/s · 0.598 T/s<br>Spill 0 B · Miss | **25.087 µs** · 2.759×<br>355.933 GB/s · 1.338 T/s<br>Spill 0 B · Miss | **53.751 µs** · 1.287×<br>166.123 GB/s · 0.624 T/s<br>Spill 0 B · Miss |
| 1×4096×14336 | 456 GB/s + 3× | **75.894 µs** · 2.758×<br>411.521 GB/s · 1.547 T/s<br>Spill 0 B · Miss | **139.900 µs** · 1.496×<br>223.245 GB/s · 0.839 T/s<br>Spill 0 B · Miss | **71.387 µs** · 2.932×<br>437.503 GB/s · 1.645 T/s<br>Spill 0 B · Miss | **136.104 µs** · 1.538×<br>229.472 GB/s · 0.863 T/s<br>Spill 0 B · Miss |
| 1×8192×28672 | 456 GB/s + 3× | **267.642 µs** · 2.966×<br>466.497 GB/s · 1.755 T/s<br>Spill 0 B · Miss | **502.375 µs** · 1.580×<br>248.528 GB/s · 0.935 T/s<br>Spill 0 B · Miss | **241.623 µs** · 3.285×<br>516.732 GB/s · 1.944 T/s<br>Spill 0 B · Met | **482.175 µs** · 1.646×<br>258.940 GB/s · 0.974 T/s<br>Spill 0 B · Miss |
| 8×4096×4096 | 456 GB/s + 3× | **27.722 µs** · 2.504×<br>326.238 GB/s · 9.683 T/s<br>Spill 0 B · Miss | **57.647 µs** · 1.204×<br>156.885 GB/s · 4.657 T/s<br>Spill 0 B · Miss | **25.929 µs** · 2.677×<br>348.797 GB/s · 10.353 T/s<br>Spill 0 B · Miss | **56.395 µs** · 1.231×<br>160.368 GB/s · 4.760 T/s<br>Spill 0 B · Miss |
| 8×8192×28672 | 456 GB/s + 3× | **272.469 µs** · 2.920×<br>460.127 GB/s · 13.793 T/s<br>Spill 0 B · Miss | **521.304 µs** · 1.526×<br>240.494 GB/s · 7.209 T/s<br>Spill 0 B · Miss | **249.375 µs** · 3.191×<br>502.738 GB/s · 15.070 T/s<br>Spill 0 B · Met | **506.251 µs** · 1.572×<br>247.645 GB/s · 7.423 T/s<br>Spill 0 B · Miss |
| 16×4096×14336 | 456 GB/s + 3× | **80.070 µs** · 2.625×<br>396.965 GB/s · 23.468 T/s<br>Spill 0 B · Miss | **165.609 µs** · 1.269×<br>191.928 GB/s · 11.346 T/s<br>Spill 0 B · Miss | **75.995 µs** · 2.765×<br>418.251 GB/s · 24.726 T/s<br>Spill 0 B · Miss | **199.149 µs** · 1.055×<br>159.604 GB/s · 9.435 T/s<br>Spill 0 B · Miss |
| 16×8192×28672 | 456 GB/s + 3× | **278.959 µs** · 2.860×<br>451.537 GB/s · 26.944 T/s<br>Spill 0 B · Miss | **603.617 µs** · 1.322×<br>208.676 GB/s · 12.452 T/s<br>Spill 0 B · Miss | **256.956 µs** · 3.105×<br>490.201 GB/s · 29.251 T/s<br>Spill 0 B · Met | **881.325 µs** · 0.905×<br>142.921 GB/s · 8.528 T/s<br>Spill 0 B · Miss |

## Prefill and small batches

The goal is ≥1.5× speedup through M=64 and ≥70% of direct oneMKL BF16 throughput for M≥256. The 111 T/s threshold is reported separately.

| M×N×K | Goal | prefill-w4a16 BF16 | prefill-w4a16 FP16 | prefill-w4a8 INT8 |
| --- | --- | --- | --- | --- |
| 32×4096×14336 | 1.5× | **549.967 µs** · 0.383×<br>58.867 GB/s · 6.833 T/s<br>Spill 0 B · Miss | **549.617 µs** · 0.384×<br>58.904 GB/s · 6.838 T/s<br>Spill 0 B · Miss | **317.998 µs** · 0.663×<br>101.190 GB/s · 11.818 T/s<br>Spill 0 B · Miss |
| 64×8192×8192 | 1.5× | **551.239 µs** · 0.444×<br>68.480 GB/s · 15.583 T/s<br>Spill 0 B · Miss | **551.309 µs** · 0.444×<br>68.471 GB/s · 15.581 T/s<br>Spill 0 B · Miss | **361.964 µs** · 0.676×<br>105.737 GB/s · 23.731 T/s<br>Spill 0 B · Miss |
| 256×4096×14336 | 76.219 T/s | **773.714 µs** · 0.357×<br>52.516 GB/s · 38.858 T/s<br>Spill 0 B · Miss · <111 | **771.621 µs** · 0.358×<br>52.658 GB/s · 38.963 T/s<br>Spill 0 B · Miss · <111 | **620.833 µs** · 0.445×<br>62.915 GB/s · 48.427 T/s<br>Spill 0 B · Miss · <111 |
| 512×8192×8192 | 95.833 T/s | **1837.364 µs** · 0.273×<br>28.535 GB/s · 37.401 T/s<br>Spill 0 B · Miss · <111 | **1837.475 µs** · 0.273×<br>28.533 GB/s · 37.399 T/s<br>Spill 0 B · Miss · <111 | **1358.822 µs** · 0.369×<br>41.671 GB/s · 50.573 T/s<br>Spill 0 B · Miss · <111 |
| 2048×4096×4096 | 118.537 T/s | **1408.759 µs** · 0.288×<br>30.145 GB/s · 48.780 T/s<br>Spill 0 B · Miss · <111 | **1402.450 µs** · 0.289×<br>30.281 GB/s · 49.000 T/s<br>Spill 0 B · Miss · <111 | **1211.311 µs** · 0.335×<br>41.984 GB/s · 56.731 T/s<br>Spill 0 B · Miss · <111 |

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
