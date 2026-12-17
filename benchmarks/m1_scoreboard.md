# Intel Arc Pro B70 MXFP4 · score-20261217T090930Z

Only Gate 1 passes receive scores. W4A16 checks BF16 and FP16. W4A8 checks exact activation planes and native INT8.

| Contender | Commit | Gate 1 | GRFs | Shape goals met | ≥111 T/s at M ≥ 256 |
| --- | --- | --- | --- | --- | --- |
| decode-esimd | `62b99b577eb7` | PASS | 128 | 10/14 | — |
| decode-triton | `792c5a8f0383` | PASS | 256 (requested) | 0/14 | — |
| prefill-w4a16 | `ec2976ea28a9` | PASS | 128 | 4/10 | 0/6 |
| prefill-w4a8 | `8ebcfd64b1a1` | PASS | 128 | 3/5 | 0/3 |

Each cell gives median latency, speedup vs direct oneMKL BF16, effective bandwidth, throughput and peak Level Zero spill allocation per launch. T/s means TFLOPS for floating inputs and TOPS for INT8, counting 2MNK operations. Medians use 30 synchronized samples with a 64 MiB flush before each.

## Decode

The goal requires both ≥456 GB/s (75% of peak) and ≥3× speedup.

| M×N×K | Goal | decode-esimd BF16 | decode-triton BF16 | decode-esimd FP16 | decode-triton FP16 |
| --- | --- | --- | --- | --- | --- |
| 1×4096×4096 | 456 GB/s + 3× | **26.520 µs** · 2.610×<br>336.700 GB/s · 1.265 T/s<br>Spill 0 B · Miss | **60.722 µs** · 1.140×<br>147.052 GB/s · 0.553 T/s<br>Spill 0 B · Miss | **22.534 µs** · 3.071×<br>396.258 GB/s · 1.489 T/s<br>Spill 0 B · Miss | **54.362 µs** · 1.273×<br>164.256 GB/s · 0.617 T/s<br>Spill 0 B · Miss |
| 1×4096×14336 | 456 GB/s + 3× | **66.560 µs** · 3.145×<br>469.231 GB/s · 1.764 T/s<br>Spill 0 B · Met | **141.623 µs** · 1.478×<br>220.529 GB/s · 0.829 T/s<br>Spill 0 B · Miss | **62.064 µs** · 3.373×<br>503.222 GB/s · 1.892 T/s<br>Spill 0 B · Met | **136.135 µs** · 1.538×<br>229.419 GB/s · 0.863 T/s<br>Spill 0 B · Miss |
| 1×8192×28672 | 456 GB/s + 3× | **235.925 µs** · 3.364×<br>529.212 GB/s · 1.991 T/s<br>Spill 0 B · Met | **503.928 µs** · 1.575×<br>247.762 GB/s · 0.932 T/s<br>Spill 0 B · Miss | **227.652 µs** · 3.487×<br>548.444 GB/s · 2.064 T/s<br>Spill 0 B · Met | **483.627 µs** · 1.641×<br>258.162 GB/s · 0.971 T/s<br>Spill 0 B · Miss |
| 8×4096×4096 | 456 GB/s + 3× | **23.024 µs** · 3.015×<br>392.806 GB/s · 11.659 T/s<br>Spill 0 B · Miss | **58.558 µs** · 1.186×<br>154.445 GB/s · 4.584 T/s<br>Spill 0 B · Miss | **22.685 µs** · 3.060×<br>398.676 GB/s · 11.833 T/s<br>Spill 0 B · Miss | **57.015 µs** · 1.218×<br>158.624 GB/s · 4.708 T/s<br>Spill 0 B · Miss |
| 8×8192×28672 | 456 GB/s + 3× | **229.275 µs** · 3.471×<br>546.812 GB/s · 16.391 T/s<br>Spill 0 B · Met | **519.121 µs** · 1.533×<br>241.505 GB/s · 7.239 T/s<br>Spill 0 B · Miss | **224.358 µs** · 3.547×<br>558.796 GB/s · 16.750 T/s<br>Spill 0 B · Met | **508.094 µs** · 1.566×<br>246.746 GB/s · 7.396 T/s<br>Spill 0 B · Miss |
| 16×4096×14336 | 456 GB/s + 3× | **67.412 µs** · 3.117×<br>471.503 GB/s · 27.874 T/s<br>Spill 0 B · Met | **166.370 µs** · 1.263×<br>191.050 GB/s · 11.294 T/s<br>Spill 0 B · Miss | **67.241 µs** · 3.125×<br>472.702 GB/s · 27.945 T/s<br>Spill 0 B · Met | **203.316 µs** · 1.034×<br>156.333 GB/s · 9.242 T/s<br>Spill 0 B · Miss |
| 16×8192×28672 | 456 GB/s + 3× | **230.627 µs** · 3.459×<br>546.164 GB/s · 32.590 T/s<br>Spill 0 B · Met | **605.972 µs** · 1.316×<br>207.865 GB/s · 12.404 T/s<br>Spill 0 B · Miss | **232.409 µs** · 3.432×<br>541.976 GB/s · 32.340 T/s<br>Spill 0 B · Met | **881.847 µs** · 0.905×<br>142.837 GB/s · 8.523 T/s<br>Spill 0 B · Miss |

## Prefill and small batches

The goal is ≥1.5× speedup through M=64 and ≥70% of direct oneMKL BF16 throughput for M≥256. The 111 T/s threshold is reported separately.

| M×N×K | Goal | prefill-w4a16 BF16 | prefill-w4a16 FP16 | prefill-w4a8 INT8 |
| --- | --- | --- | --- | --- |
| 32×4096×14336 | 1.5× | **90.476 µs** · 2.330×<br>357.827 GB/s · 41.537 T/s<br>Spill 0 B · Met | **87.542 µs** · 2.408×<br>369.820 GB/s · 42.929 T/s<br>Spill 0 B · Met | **94.302 µs** · 2.235×<br>341.225 GB/s · 39.852 T/s<br>Spill 0 B · Met |
| 64×8192×8192 | 1.5× | **113.291 µs** · 2.160×<br>333.202 GB/s · 75.822 T/s<br>Spill 0 B · Met | **118.959 µs** · 2.057×<br>317.326 GB/s · 72.209 T/s<br>Spill 0 B · Met | **145.599 µs** · 1.680×<br>262.866 GB/s · 58.997 T/s<br>Spill 0 B · Met |
| 256×4096×14336 | 76.219 T/s | **513.553 µs** · 0.538×<br>79.120 GB/s · 58.543 T/s<br>Spill 0 B · Miss · <111 | **513.823 µs** · 0.537×<br>79.078 GB/s · 58.512 T/s<br>Spill 0 B · Miss · <111 | **479.542 µs** · 0.576×<br>81.452 GB/s · 62.695 T/s<br>Spill 0 B · Miss · <111 |
| 512×8192×8192 | 95.833 T/s | **728.686 µs** · 0.689×<br>71.950 GB/s · 94.306 T/s<br>Spill 0 B · Miss · <111 | **730.729 µs** · 0.687×<br>71.749 GB/s · 94.042 T/s<br>Spill 0 B · Miss · <111 | **653.944 µs** · 0.768×<br>86.587 GB/s · 105.085 T/s<br>Spill 0 B · Met · <111 |
| 2048×4096×4096 | 118.537 T/s | **720.824 µs** · 0.563×<br>58.915 GB/s · 95.335 T/s<br>Spill 0 B · Miss · <111 | **725.101 µs** · 0.560×<br>58.567 GB/s · 94.772 T/s<br>Spill 0 B · Miss · <111 | **682.997 µs** · 0.594×<br>74.460 GB/s · 100.615 T/s<br>Spill 0 B · Miss · <111 |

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
