# Intel Arc Pro B70 MXFP4 · score-20261217T085919Z

Only Gate 1 passes receive scores. W4A16 checks BF16 and FP16. W4A8 checks exact activation planes and native INT8.

| Contender | Commit | Gate 1 | GRFs | Shape goals met | ≥111 T/s at M ≥ 256 |
| --- | --- | --- | --- | --- | --- |
| decode-esimd | `817d975a71f8` | PASS | 256 | 0/14 | — |
| decode-triton | `792c5a8f0383` | PASS | 256 (requested) | 0/14 | — |
| prefill-w4a16 | `65422abe3653` | PASS | 256 | 0/10 | 0/6 |
| prefill-w4a8 | `a38b9892fb9e` | PASS | 256 | 0/5 | 0/3 |

Each cell gives median latency, speedup vs direct oneMKL BF16, effective bandwidth, throughput and peak Level Zero spill allocation per launch. T/s means TFLOPS for floating inputs and TOPS for INT8, counting 2MNK operations. Medians use 30 synchronized samples with a 64 MiB flush before each.

## Decode

The goal requires both ≥456 GB/s (75% of peak) and ≥3× speedup.

| M×N×K | Goal | decode-esimd BF16 | decode-triton BF16 | decode-esimd FP16 | decode-triton FP16 |
| --- | --- | --- | --- | --- | --- |
| 1×4096×4096 | 456 GB/s + 3× | **33.320 µs** · 2.077×<br>267.986 GB/s · 1.007 T/s<br>Spill 0 B · Miss | **56.255 µs** · 1.230×<br>158.729 GB/s · 0.596 T/s<br>Spill 0 B · Miss | **29.565 µs** · 2.341×<br>302.022 GB/s · 1.135 T/s<br>Spill 0 B · Miss | **53.430 µs** · 1.295×<br>167.121 GB/s · 0.628 T/s<br>Spill 0 B · Miss |
| 1×4096×14336 | 456 GB/s + 3× | **82.694 µs** · 2.531×<br>377.682 GB/s · 1.420 T/s<br>Spill 0 B · Miss | **142.023 µs** · 1.474×<br>219.908 GB/s · 0.827 T/s<br>Spill 0 B · Miss | **82.734 µs** · 2.530×<br>377.499 GB/s · 1.419 T/s<br>Spill 0 B · Miss | **136.335 µs** · 1.535×<br>229.083 GB/s · 0.861 T/s<br>Spill 0 B · Miss |
| 1×8192×28672 | 456 GB/s + 3× | **297.346 µs** · 2.669×<br>419.896 GB/s · 1.580 T/s<br>Spill 0 B · Miss | **503.477 µs** · 1.577×<br>247.984 GB/s · 0.933 T/s<br>Spill 0 B · Miss | **297.697 µs** · 2.666×<br>419.401 GB/s · 1.578 T/s<br>Spill 0 B · Miss | **485.370 µs** · 1.635×<br>257.235 GB/s · 0.968 T/s<br>Spill 0 B · Miss |
| 8×4096×4096 | 456 GB/s + 3× | **35.994 µs** · 1.929×<br>251.263 GB/s · 7.458 T/s<br>Spill 0 B · Miss | **58.418 µs** · 1.188×<br>154.815 GB/s · 4.595 T/s<br>Spill 0 B · Miss | **36.174 µs** · 1.919×<br>250.013 GB/s · 7.421 T/s<br>Spill 0 B · Miss | **56.596 µs** · 1.227×<br>159.799 GB/s · 4.743 T/s<br>Spill 0 B · Miss |
| 8×8192×28672 | 456 GB/s + 3× | **383.946 µs** · 2.072×<br>326.531 GB/s · 9.788 T/s<br>Spill 0 B · Miss | **519.771 µs** · 1.531×<br>241.203 GB/s · 7.230 T/s<br>Spill 0 B · Miss | **390.717 µs** · 2.037×<br>320.873 GB/s · 9.618 T/s<br>Spill 0 B · Miss | **508.595 µs** · 1.565×<br>246.503 GB/s · 7.389 T/s<br>Spill 0 B · Miss |
| 16×4096×14336 | 456 GB/s + 3× | **135.413 µs** · 1.552×<br>234.726 GB/s · 13.876 T/s<br>Spill 0 B · Miss | **166.260 µs** · 1.264×<br>191.176 GB/s · 11.302 T/s<br>Spill 0 B · Miss | **135.363 µs** · 1.553×<br>234.813 GB/s · 13.882 T/s<br>Spill 0 B · Miss | **202.614 µs** · 1.037×<br>156.874 GB/s · 9.274 T/s<br>Spill 0 B · Miss |
| 16×8192×28672 | 456 GB/s + 3× | **535.574 µs** · 1.490×<br>235.187 GB/s · 14.034 T/s<br>Spill 0 B · Miss | **602.827 µs** · 1.323×<br>208.949 GB/s · 12.468 T/s<br>Spill 0 B · Miss | **536.397 µs** · 1.487×<br>234.826 GB/s · 14.012 T/s<br>Spill 0 B · Miss | **882.386 µs** · 0.904×<br>142.750 GB/s · 8.518 T/s<br>Spill 0 B · Miss |

## Prefill and small batches

The goal is ≥1.5× speedup through M=64 and ≥70% of direct oneMKL BF16 throughput for M≥256. The 111 T/s threshold is reported separately.

| M×N×K | Goal | prefill-w4a16 BF16 | prefill-w4a16 FP16 | prefill-w4a8 INT8 |
| --- | --- | --- | --- | --- |
| 32×4096×14336 | 1.5× | **333.151 µs** · 0.633×<br>97.178 GB/s · 11.280 T/s<br>Spill 0 B · Miss | **329.836 µs** · 0.639×<br>98.154 GB/s · 11.394 T/s<br>Spill 0 B · Miss | **332.470 µs** · 0.634×<br>96.785 GB/s · 11.304 T/s<br>Spill 0 B · Miss |
| 64×8192×8192 | 1.5× | **387.172 µs** · 0.632×<br>97.499 GB/s · 22.186 T/s<br>Spill 0 B · Miss | **389.846 µs** · 0.628×<br>96.830 GB/s · 22.034 T/s<br>Spill 0 B · Miss | **202.485 µs** · 1.208×<br>189.017 GB/s · 42.423 T/s<br>Spill 0 B · Miss |
| 256×4096×14336 | 76.219 T/s | **692.711 µs** · 0.399×<br>58.657 GB/s · 43.402 T/s<br>Spill 0 B · Miss · <111 | **702.566 µs** · 0.393×<br>57.834 GB/s · 42.793 T/s<br>Spill 0 B · Miss · <111 | **659.591 µs** · 0.419×<br>59.218 GB/s · 45.581 T/s<br>Spill 0 B · Miss · <111 |
| 512×8192×8192 | 95.833 T/s | **1554.757 µs** · 0.323×<br>33.722 GB/s · 44.199 T/s<br>Spill 0 B · Miss · <111 | **1548.447 µs** · 0.324×<br>33.859 GB/s · 44.380 T/s<br>Spill 0 B · Miss · <111 | **1496.910 µs** · 0.335×<br>37.827 GB/s · 45.908 T/s<br>Spill 0 B · Miss · <111 |
| 2048×4096×4096 | 118.537 T/s | **1297.461 µs** · 0.313×<br>32.731 GB/s · 52.965 T/s<br>Spill 0 B · Miss · <111 | **1305.242 µs** · 0.311×<br>32.536 GB/s · 52.649 T/s<br>Spill 0 B · Miss · <111 | **1320.855 µs** · 0.307×<br>38.502 GB/s · 52.027 T/s<br>Spill 0 B · Miss · <111 |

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
