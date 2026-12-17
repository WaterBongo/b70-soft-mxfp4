# Intel Arc Pro B70 MXFP4 · score-20261217T090546Z

Only Gate 1 passes receive scores. W4A16 checks BF16 and FP16. W4A8 checks exact activation planes and native INT8.

| Contender | Commit | Gate 1 | GRFs | Shape goals met | ≥111 T/s at M ≥ 256 |
| --- | --- | --- | --- | --- | --- |
| decode-esimd | `54f163a34290` | PASS | 128 | 10/14 | — |
| decode-triton | `792c5a8f0383` | PASS | 256 (requested) | 0/14 | — |
| prefill-w4a16 | `650054e58865` | PASS | 256 | 2/10 | 0/6 |
| prefill-w4a8 | `979d3094d001` | PASS | 256 | 1/5 | 0/3 |

Each cell gives median latency, speedup vs direct oneMKL BF16, effective bandwidth, throughput and peak Level Zero spill allocation per launch. T/s means TFLOPS for floating inputs and TOPS for INT8, counting 2MNK operations. Medians use 30 synchronized samples with a 64 MiB flush before each.

## Decode

The goal requires both ≥456 GB/s (75% of peak) and ≥3× speedup.

| M×N×K | Goal | decode-esimd BF16 | decode-triton BF16 | decode-esimd FP16 | decode-triton FP16 |
| --- | --- | --- | --- | --- | --- |
| 1×4096×4096 | 456 GB/s + 3× | **22.573 µs** · 3.066×<br>395.573 GB/s · 1.486 T/s<br>Spill 0 B · Miss | **59.520 µs** · 1.163×<br>150.022 GB/s · 0.564 T/s<br>Spill 0 B · Miss | **21.873 µs** · 3.164×<br>408.233 GB/s · 1.534 T/s<br>Spill 0 B · Miss | **52.339 µs** · 1.322×<br>170.605 GB/s · 0.641 T/s<br>Spill 0 B · Miss |
| 1×4096×14336 | 456 GB/s + 3× | **63.365 µs** · 3.304×<br>492.890 GB/s · 1.853 T/s<br>Spill 0 B · Met | **140.251 µs** · 1.493×<br>222.686 GB/s · 0.837 T/s<br>Spill 0 B · Miss | **61.693 µs** · 3.393×<br>506.249 GB/s · 1.904 T/s<br>Spill 0 B · Met | **135.083 µs** · 1.550×<br>231.206 GB/s · 0.869 T/s<br>Spill 0 B · Miss |
| 1×8192×28672 | 456 GB/s + 3× | **234.894 µs** · 3.379×<br>531.535 GB/s · 2.000 T/s<br>Spill 0 B · Met | **500.433 µs** · 1.586×<br>249.492 GB/s · 0.939 T/s<br>Spill 0 B · Miss | **227.672 µs** · 3.486×<br>548.395 GB/s · 2.063 T/s<br>Spill 0 B · Met | **481.564 µs** · 1.648×<br>259.268 GB/s · 0.975 T/s<br>Spill 0 B · Miss |
| 8×4096×4096 | 456 GB/s + 3× | **23.134 µs** · 3.001×<br>390.938 GB/s · 11.604 T/s<br>Spill 0 B · Miss | **56.065 µs** · 1.238×<br>161.312 GB/s · 4.788 T/s<br>Spill 0 B · Miss | **22.424 µs** · 3.096×<br>403.316 GB/s · 11.971 T/s<br>Spill 0 B · Miss | **54.822 µs** · 1.266×<br>164.970 GB/s · 4.896 T/s<br>Spill 0 B · Miss |
| 8×8192×28672 | 456 GB/s + 3× | **230.577 µs** · 3.451×<br>543.725 GB/s · 16.299 T/s<br>Spill 0 B · Met | **517.819 µs** · 1.537×<br>242.112 GB/s · 7.258 T/s<br>Spill 0 B · Miss | **224.047 µs** · 3.552×<br>559.572 GB/s · 16.774 T/s<br>Spill 0 B · Met | **506.442 µs** · 1.571×<br>247.551 GB/s · 7.421 T/s<br>Spill 0 B · Miss |
| 16×4096×14336 | 456 GB/s + 3× | **66.820 µs** · 3.145×<br>475.680 GB/s · 28.121 T/s<br>Spill 0 B · Met | **164.026 µs** · 1.281×<br>193.780 GB/s · 11.456 T/s<br>Spill 0 B · Miss | **66.500 µs** · 3.160×<br>477.969 GB/s · 28.256 T/s<br>Spill 0 B · Met | **201.483 µs** · 1.043×<br>157.755 GB/s · 9.326 T/s<br>Spill 0 B · Miss |
| 16×8192×28672 | 456 GB/s + 3× | **229.896 µs** · 3.470×<br>547.901 GB/s · 32.694 T/s<br>Spill 0 B · Met | **603.237 µs** · 1.322×<br>208.807 GB/s · 12.460 T/s<br>Spill 0 B · Miss | **232.850 µs** · 3.426×<br>540.950 GB/s · 32.279 T/s<br>Spill 0 B · Met | **879.603 µs** · 0.907×<br>143.201 GB/s · 8.545 T/s<br>Spill 0 B · Miss |

## Prefill and small batches

The goal is ≥1.5× speedup through M=64 and ≥70% of direct oneMKL BF16 throughput for M≥256. The 111 T/s threshold is reported separately.

| M×N×K | Goal | prefill-w4a16 BF16 | prefill-w4a16 FP16 | prefill-w4a8 INT8 |
| --- | --- | --- | --- | --- |
| 32×4096×14336 | 1.5× | **93.391 µs** · 2.257×<br>346.659 GB/s · 40.240 T/s<br>Spill 0 B · Met | **90.967 µs** · 2.317×<br>355.896 GB/s · 41.313 T/s<br>Spill 0 B · Met | **169.645 µs** · 1.243×<br>189.679 GB/s · 22.153 T/s<br>Spill 0 B · Miss |
| 64×8192×8192 | 1.5× | **214.212 µs** · 1.142×<br>176.221 GB/s · 40.100 T/s<br>Spill 0 B · Miss | **213.712 µs** · 1.145×<br>176.634 GB/s · 40.194 T/s<br>Spill 0 B · Miss | **237.176 µs** · 1.032×<br>161.370 GB/s · 36.218 T/s<br>Spill 0 B · Miss |
| 256×4096×14336 | 76.219 T/s | **676.628 µs** · 0.408×<br>60.051 GB/s · 44.433 T/s<br>Spill 0 B · Miss · <111 | **672.522 µs** · 0.411×<br>60.418 GB/s · 44.705 T/s<br>Spill 0 B · Miss · <111 | **385.309 µs** · 0.717×<br>101.372 GB/s · 78.028 T/s<br>Spill 0 B · Met · <111 |
| 512×8192×8192 | 95.833 T/s | **1584.614 µs** · 0.317×<br>33.086 GB/s · 43.367 T/s<br>Spill 0 B · Miss · <111 | **1528.058 µs** · 0.328×<br>34.311 GB/s · 44.972 T/s<br>Spill 0 B · Miss · <111 | **829.598 µs** · 0.605×<br>68.254 GB/s · 82.835 T/s<br>Spill 0 B · Miss · <111 |
| 2048×4096×4096 | 118.537 T/s | **1295.199 µs** · 0.313×<br>32.788 GB/s · 53.057 T/s<br>Spill 0 B · Miss · <111 | **1291.142 µs** · 0.314×<br>32.891 GB/s · 53.224 T/s<br>Spill 0 B · Miss · <111 | **826.293 µs** · 0.491×<br>61.547 GB/s · 83.166 T/s<br>Spill 0 B · Miss · <111 |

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
