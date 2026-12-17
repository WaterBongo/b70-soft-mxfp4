# Intel Arc Pro B70 MXFP4 · score-20261217T092331Z

Only Gate 1 passes receive scores. W4A16 checks BF16 and FP16. W4A8 checks exact activation planes and native INT8.

**INT8 timings are provisional.** Gate 1 covers its own cases. The separate full-output audit of merged build `49c2927` found native INT8 mismatches against FP32. The shape counts below measure performance only. See `benchmarks/m1_audit.md` for the evidence.

| Contender | Commit | Gate 1 | GRFs | Shape goals met | ≥111 T/s at M ≥ 256 |
| --- | --- | --- | --- | --- | --- |
| combined | `49c292745f85` | PASS | 128,256 | 22/29 | 2/9 |

Each cell gives median latency, speedup vs direct oneMKL BF16, effective bandwidth, throughput and peak Level Zero spill allocation per launch. T/s means TFLOPS for floating inputs and TOPS for INT8, counting 2MNK operations. Medians use 30 synchronized samples with a 64 MiB flush before each.

## Decode

The goal requires both ≥456 GB/s (75% of peak) and ≥3× speedup.

| M×N×K | Goal | combined BF16 | combined FP16 |
| --- | --- | --- | --- |
| 1×4096×4096 | 456 GB/s + 3× | **24.967 µs** · 2.772×<br>357.643 GB/s · 1.344 T/s<br>Spill 0 B · Miss | **22.443 µs** · 3.084×<br>397.865 GB/s · 1.495 T/s<br>Spill 0 B · Miss |
| 1×4096×14336 | 456 GB/s + 3× | **63.776 µs** · 3.282×<br>489.714 GB/s · 1.841 T/s<br>Spill 0 B · Met | **61.593 µs** · 3.399×<br>507.071 GB/s · 1.907 T/s<br>Spill 0 B · Met |
| 1×8192×28672 | 456 GB/s + 3× | **230.026 µs** · 3.451×<br>542.783 GB/s · 2.042 T/s<br>Spill 0 B · Met | **227.322 µs** · 3.492×<br>549.240 GB/s · 2.067 T/s<br>Spill 0 B · Met |
| 8×4096×4096 | 456 GB/s + 3× | **23.535 µs** · 2.950×<br>384.277 GB/s · 11.406 T/s<br>Spill 0 B · Miss | **22.734 µs** · 3.054×<br>397.817 GB/s · 11.808 T/s<br>Spill 0 B · Miss |
| 8×8192×28672 | 456 GB/s + 3× | **229.005 µs** · 3.475×<br>547.457 GB/s · 16.411 T/s<br>Spill 0 B · Met | **224.928 µs** · 3.538×<br>557.380 GB/s · 16.708 T/s<br>Spill 0 B · Met |
| 16×4096×14336 | 456 GB/s + 3× | **67.722 µs** · 3.103×<br>469.345 GB/s · 27.746 T/s<br>Spill 0 B · Met | **66.230 µs** · 3.173×<br>479.918 GB/s · 28.372 T/s<br>Spill 0 B · Met |
| 16×8192×28672 | 456 GB/s + 3× | **231.117 µs** · 3.452×<br>545.006 GB/s · 32.521 T/s<br>Spill 0 B · Met | **231.639 µs** · 3.444×<br>543.778 GB/s · 32.448 T/s<br>Spill 0 B · Met |

## Prefill and small batches

The goal is ≥1.5× speedup through M=64 and ≥70% of direct oneMKL BF16 throughput for M≥256. The 111 T/s threshold is reported separately.

| M×N×K | Goal | combined BF16 | combined FP16 | combined INT8 |
| --- | --- | --- | --- | --- |
| 32×4096×14336 | 1.5× | **93.591 µs** · 2.252×<br>345.918 GB/s · 40.154 T/s<br>Spill 0 B · Met | **87.391 µs** · 2.412×<br>370.459 GB/s · 43.003 T/s<br>Spill 0 B · Met | **81.242 µs** · 2.595×<br>396.078 GB/s · 46.258 T/s<br>Spill 0 B · Met |
| 64×8192×8192 | 1.5× | **124.177 µs** · 1.970×<br>303.991 GB/s · 69.175 T/s<br>Spill 0 B · Met | **104.176 µs** · 2.349×<br>362.355 GB/s · 82.456 T/s<br>Spill 0 B · Met | **124.257 µs** · 1.969×<br>308.015 GB/s · 69.130 T/s<br>Spill 0 B · Met |
| 256×4096×14336 | 76.219 T/s | **409.886 µs** · 0.674×<br>99.131 GB/s · 73.349 T/s<br>Spill 0 B · Miss · <111 | **363.406 µs** · 0.760×<br>111.810 GB/s · 82.731 T/s<br>Spill 0 B · Met · <111 | **375.294 µs** · 0.736×<br>104.077 GB/s · 80.110 T/s<br>Spill 0 B · Met · <111 |
| 512×8192×8192 | 95.833 T/s | **690.879 µs** · 0.727×<br>75.887 GB/s · 99.467 T/s<br>Spill 0 B · Met · <111 | **548.165 µs** · 0.916×<br>95.644 GB/s · 125.363 T/s<br>Spill 0 B · Met · ≥111 | **651.760 µs** · 0.770×<br>86.877 GB/s · 105.437 T/s<br>Spill 0 B · Met · <111 |
| 2048×4096×4096 | 118.537 T/s | **697.499 µs** · 0.582×<br>60.885 GB/s · 98.523 T/s<br>Spill 0 B · Miss · <111 | **537.518 µs** · 0.755×<br>79.006 GB/s · 127.846 T/s<br>Spill 0 B · Met · ≥111 | **756.137 µs** · 0.537×<br>67.258 GB/s · 90.882 T/s<br>Spill 0 B · Miss · <111 |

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
