# Intel Arc Pro B70 MXFP4 · score-20261217T090142Z

Only Gate 1 passes receive scores. W4A16 checks BF16 and FP16. W4A8 checks exact activation planes and native INT8.

| Contender | Commit | Gate 1 | GRFs | Shape goals met | ≥111 T/s at M ≥ 256 |
| --- | --- | --- | --- | --- | --- |
| decode-esimd | `8dbfc7314ac7` | PASS | 256 | 0/14 | — |
| decode-triton | `792c5a8f0383` | PASS | 256 (requested) | 0/14 | — |
| prefill-w4a16 | `7f36b5504996` | PASS | 256 | 0/10 | 0/6 |
| prefill-w4a8 | `4e5423af1643` | FAIL | 256 | No score | No score |

Each cell gives median latency, speedup vs direct oneMKL BF16, effective bandwidth, throughput and peak Level Zero spill allocation per launch. T/s means TFLOPS for floating inputs and TOPS for INT8, counting 2MNK operations. Medians use 30 synchronized samples with a 64 MiB flush before each.

## Decode

The goal requires both ≥456 GB/s (75% of peak) and ≥3× speedup.

| M×N×K | Goal | decode-esimd BF16 | decode-triton BF16 | decode-esimd FP16 | decode-triton FP16 |
| --- | --- | --- | --- | --- | --- |
| 1×4096×4096 | 456 GB/s + 3× | **33.060 µs** · 2.093×<br>270.093 GB/s · 1.015 T/s<br>Spill 0 B · Miss | **59.810 µs** · 1.157×<br>149.294 GB/s · 0.561 T/s<br>Spill 0 B · Miss | **29.454 µs** · 2.350×<br>303.160 GB/s · 1.139 T/s<br>Spill 0 B · Miss | **53.981 µs** · 1.282×<br>165.415 GB/s · 0.622 T/s<br>Spill 0 B · Miss |
| 1×4096×14336 | 456 GB/s + 3× | **83.676 µs** · 2.502×<br>373.249 GB/s · 1.404 T/s<br>Spill 0 B · Miss | **140.572 µs** · 1.489×<br>222.178 GB/s · 0.835 T/s<br>Spill 0 B · Miss | **82.674 µs** · 2.532×<br>377.773 GB/s · 1.421 T/s<br>Spill 0 B · Miss | **135.804 µs** · 1.541×<br>229.978 GB/s · 0.865 T/s<br>Spill 0 B · Miss |
| 1×8192×28672 | 456 GB/s + 3× | **296.866 µs** · 2.674×<br>420.575 GB/s · 1.582 T/s<br>Spill 0 B · Miss | **502.365 µs** · 1.580×<br>248.533 GB/s · 0.935 T/s<br>Spill 0 B · Miss | **297.257 µs** · 2.670×<br>420.021 GB/s · 1.580 T/s<br>Spill 0 B · Miss | **486.150 µs** · 1.633×<br>256.823 GB/s · 0.966 T/s<br>Spill 0 B · Miss |
| 8×4096×4096 | 456 GB/s + 3× | **30.466 µs** · 2.279×<br>296.854 GB/s · 8.811 T/s<br>Spill 0 B · Miss | **57.897 µs** · 1.199×<br>156.208 GB/s · 4.636 T/s<br>Spill 0 B · Miss | **30.455 µs** · 2.280×<br>296.962 GB/s · 8.814 T/s<br>Spill 0 B · Miss | **56.635 µs** · 1.226×<br>159.689 GB/s · 4.740 T/s<br>Spill 0 B · Miss |
| 8×8192×28672 | 456 GB/s + 3× | **302.184 µs** · 2.633×<br>414.881 GB/s · 12.436 T/s<br>Spill 0 B · Miss | **520.402 µs** · 1.529×<br>240.911 GB/s · 7.222 T/s<br>Spill 0 B · Miss | **302.534 µs** · 2.630×<br>414.401 GB/s · 12.422 T/s<br>Spill 0 B · Miss | **508.644 µs** · 1.564×<br>246.480 GB/s · 7.388 T/s<br>Spill 0 B · Miss |
| 16×4096×14336 | 456 GB/s + 3× | **86.420 µs** · 2.432×<br>367.796 GB/s · 21.743 T/s<br>Spill 0 B · Miss | **166.239 µs** · 1.264×<br>191.200 GB/s · 11.303 T/s<br>Spill 0 B · Miss | **86.610 µs** · 2.426×<br>366.989 GB/s · 21.696 T/s<br>Spill 0 B · Miss | **202.695 µs** · 1.037×<br>156.812 GB/s · 9.270 T/s<br>Spill 0 B · Miss |
| 16×8192×28672 | 456 GB/s + 3× | **309.255 µs** · 2.580×<br>407.302 GB/s · 24.304 T/s<br>Spill 0 B · Miss | **604.389 µs** · 1.320×<br>208.409 GB/s · 12.436 T/s<br>Spill 0 B · Miss | **309.475 µs** · 2.578×<br>407.012 GB/s · 24.287 T/s<br>Spill 0 B · Miss | **882.437 µs** · 0.904×<br>142.741 GB/s · 8.518 T/s<br>Spill 0 B · Miss |

## Prefill and small batches

The goal is ≥1.5× speedup through M=64 and ≥70% of direct oneMKL BF16 throughput for M≥256. The 111 T/s threshold is reported separately.

| M×N×K | Goal | prefill-w4a16 BF16 | prefill-w4a16 FP16 |
| --- | --- | --- | --- |
| 32×4096×14336 | 1.5× | **553.061 µs** · 0.381×<br>58.537 GB/s · 6.795 T/s<br>Spill 0 B · Miss | **549.967 µs** · 0.383×<br>58.867 GB/s · 6.833 T/s<br>Spill 0 B · Miss |
| 64×8192×8192 | 1.5× | **550.788 µs** · 0.444×<br>68.536 GB/s · 15.596 T/s<br>Spill 0 B · Miss | **551.399 µs** · 0.444×<br>68.460 GB/s · 15.578 T/s<br>Spill 0 B · Miss |
| 256×4096×14336 | 76.219 T/s | **774.424 µs** · 0.357×<br>52.468 GB/s · 38.822 T/s<br>Spill 0 B · Miss · <111 | **772.000 µs** · 0.358×<br>52.633 GB/s · 38.944 T/s<br>Spill 0 B · Miss · <111 |
| 512×8192×8192 | 95.833 T/s | **1837.462 µs** · 0.273×<br>28.533 GB/s · 37.399 T/s<br>Spill 0 B · Miss · <111 | **1839.515 µs** · 0.273×<br>28.501 GB/s · 37.357 T/s<br>Spill 0 B · Miss · <111 |
| 2048×4096×4096 | 118.537 T/s | **1398.642 µs** · 0.290×<br>30.363 GB/s · 49.133 T/s<br>Spill 0 B · Miss · <111 | **1400.545 µs** · 0.290×<br>30.322 GB/s · 49.066 T/s<br>Spill 0 B · Miss · <111 |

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
