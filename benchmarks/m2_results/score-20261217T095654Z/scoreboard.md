# B70 GPU-resident MoE · score-20261217T095654Z

Expert shapes are synthetic. Small uses 64 experts, H=2048 and I=512. Large uses 256 experts, H=4096 and I=1536. Both route top-8. Decode and prefill sizes are token counts and spec sizes are draft lengths.

Full layer medians include token gather, gate/up, SwiGLU, down and weighted token combine. They exclude plan construction, model loading and routing decisions. Each of 30 samples follows a synchronized 64 MiB flush. Each projection must be one launch. All scored calls require zero Level Zero spill bytes.

| Strategy | Revision | Gate | GRF | Spill | Layer launches | ≥456 GB/s¹ | ≥517 GB/s¹ | vs oneMKL² | vs PyTorch² | Peak rel L2 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| moe-fused-swiglu | 0bc60eb9b3 | PASS | 128 | 0 B | 6 | 11/20 | 5/20 | 4.516× | 5.245× | 5.28e-05 |

¹ Only decode and speculation. Unique bytes = active experts × 3 × H × I × 17/32, counted once per layer regardless of tiling. This is effective bandwidth.

² Geometric mean of per-case speedups over the respective dense BF16 expert loops, equally weighting both activation types. Those baselines also include Python launch overhead.

## Full routed layer

Each candidate cell shows µs, unique GB/s and speedup over direct oneMKL BF16. Bold timing identifies the fastest candidate per row.

| Case | Active | oneMKL µs | PyTorch µs | moe-fused-swiglu |
| --- | --- | --- | --- | --- |
| small decode 1 BF16 | 8 | 291.649 | 392.150 | **51.798** · 258.11 · 5.631× |
| small decode 1 FP16 | 8 | 291.649 | 392.150 | **51.237** · 260.93 · 5.692× |
| small decode 8 BF16 | 37 | 1191.551 | 1683.151 | **143.356** · 431.33 · 8.312× |
| small decode 8 FP16 | 37 | 1191.551 | 1683.151 | **135.504** · 456.32 · 8.793× |
| small spec 4 BF16 | 12 | 422.475 | 582.666 | **63.755** · 314.55 · 6.627× |
| small spec 4 FP16 | 12 | 422.475 | 582.666 | **59.770** · 335.52 · 7.068× |
| small spec 8 BF16 | 21 | 699.191 | 973.554 | **92.169** · 380.76 · 7.586× |
| small spec 8 FP16 | 21 | 699.191 | 973.554 | **88.493** · 396.58 · 7.901× |
| small spec 16 BF16 | 29 | 944.881 | 1324.932 | **117.016** · 414.16 · 8.075× |
| small spec 16 FP16 | 29 | 944.881 | 1324.932 | **114.342** · 423.85 · 8.264× |
| small prefill 256 BF16 | 64 | 2214.560 | 2849.564 | **536.677** · 199.29 · 4.126× |
| small prefill 256 FP16 | 64 | 2214.560 | 2849.564 | **450.878** · 237.21 · 4.912× |
| small prefill 1024 BF16 | 64 | 3009.365 | 3594.674 | **1983.172** · 53.93 · 1.517× |
| small prefill 1024 FP16 | 64 | 3009.365 | 3594.674 | **1582.840** · 67.57 · 1.901× |
| large decode 1 BF16 | 8 | 644.229 | 647.803 | **170.676** · 469.99 · 3.775× |
| large decode 1 FP16 | 8 | 644.229 | 647.803 | **171.708** · 467.17 · 3.752× |
| large decode 8 BF16 | 51 | 3915.177 | 3901.756 | **921.185** · 555.13 · 4.250× |
| large decode 8 FP16 | 51 | 3915.177 | 3901.756 | **938.792** · 544.72 · 4.170× |
| large spec 4 BF16 | 14 | 1103.109 | 1100.244 | **273.822** · 512.66 · 4.029× |
| large spec 4 FP16 | 14 | 1103.109 | 1100.244 | **275.644** · 509.27 · 4.002× |
| large spec 8 BF16 | 22 | 1716.021 | 1718.073 | **432.330** · 510.24 · 3.969× |
| large spec 8 FP16 | 22 | 1716.021 | 1718.073 | **424.649** · 519.47 · 4.041× |
| large spec 16 BF16 | 33 | 2556.864 | 2580.390 | **632.492** · 523.15 · 4.043× |
| large spec 16 FP16 | 33 | 2556.864 | 2580.390 | **605.781** · 546.22 · 4.221× |
| large prefill 256 BF16 | 244 | 19278.946 | 19486.478 | **5571.226** · 439.15 · 3.460× |
| large prefill 256 FP16 | 244 | 19278.946 | 19486.478 | **5375.041** · 455.18 · 3.587× |
| large prefill 1024 BF16 | 256 | 22864.557 | 23112.119 | **10490.663** · 244.69 · 2.180× |
| large prefill 1024 FP16 | 256 | 22864.557 | 23112.119 | **8148.372** · 315.02 · 2.806× |

## Speculative verification

Each candidate cell gives the measured token-at-a-time latency in µs and its ratio to the grouped full layer. Six experts are shared across a draft. The reuse factor divides routed expert calls by distinct active experts. Speedup also includes fewer launches.

| Case | Reuse | moe-fused-swiglu |
| --- | --- | --- |
| small spec 4 BF16 | 2.667× | 160.331 · 2.515× |
| small spec 4 FP16 | 2.667× | 153.611 · 2.570× |
| small spec 8 BF16 | 3.048× | 303.836 · 3.297× |
| small spec 8 FP16 | 3.048× | 294.914 · 3.333× |
| small spec 16 BF16 | 4.414× | 594.214 · 5.078× |
| small spec 16 FP16 | 4.414× | 600.563 · 5.252× |
| large spec 4 BF16 | 2.286× | 676.267 · 2.470× |
| large spec 4 FP16 | 2.286× | 673.873 · 2.445× |
| large spec 8 BF16 | 2.909× | 1329.860 · 3.076× |
| large spec 8 FP16 | 2.909× | 1339.343 · 3.154× |
| large spec 16 BF16 | 3.879× | 2623.064 · 4.147× |
| large spec 16 FP16 | 3.879× | 2657.746 · 4.387× |

## Single-launch gate and up projection

Cells give µs and unique gate/up GB/s. The fused path includes SwiGLU. Other paths emit both FP32 projections. Down is separate on all paths.

| Case | moe-fused-swiglu |
| --- | --- |
| small decode 1 BF16 | 27.602 · 322.91 |
| small decode 1 FP16 | 27.351 · 325.87 |
| small decode 8 BF16 | 90.225 · 456.88 |
| small decode 8 FP16 | 84.567 · 487.45 |
| small spec 4 BF16 | 37.746 · 354.19 |
| small spec 4 FP16 | 35.633 · 375.20 |
| small spec 8 BF16 | 55.173 · 424.05 |
| small spec 8 FP16 | 53.330 · 438.71 |
| small spec 16 BF16 | 72.439 · 446.02 |
| small spec 16 FP16 | 70.065 · 461.13 |
| small prefill 256 BF16 | 268.624 · 265.44 |
| small prefill 256 FP16 | 197.767 · 360.54 |
| small prefill 1024 BF16 | 810.429 · 87.98 |
| small prefill 1024 FP16 | 528.364 · 134.95 |
| large decode 1 BF16 | 106.670 · 501.33 |
| large decode 1 FP16 | 102.564 · 521.40 |
| large decode 8 BF16 | 613.652 · 555.56 |
| large decode 8 FP16 | 623.788 · 546.53 |
| large spec 4 BF16 | 177.237 · 528.02 |
| large spec 4 FP16 | 169.395 · 552.47 |
| large spec 8 BF16 | 281.423 · 522.57 |
| large spec 8 FP16 | 267.813 · 549.12 |
| large spec 16 BF16 | 402.665 · 547.84 |
| large spec 16 FP16 | 386.591 · 570.61 |
| large prefill 256 BF16 | 3567.534 · 457.20 |
| large prefill 256 FP16 | 3456.977 · 471.82 |
| large prefill 1024 BF16 | 6019.340 · 284.30 |
| large prefill 1024 FP16 | 4308.257 · 397.21 |
