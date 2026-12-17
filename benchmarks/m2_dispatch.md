# Merged M2-A public Route measurements

Source build `44f4535e6852`. [Route evidence](m2_results/route-20261217T100042Z/) and [dense comparison](m2_results/score-20261217T100111Z/).

Both latencies run from top-k IDs and coefficients already supplied by the caller. The prepared column reuses a fixed routing plan. The rebuild column also copies the indices from GPU to host, sorts them, builds the tile map and uploads metadata. Router logits, selection, model loading and repacking are excluded. All dense comparisons use prepared plans. The speculative column compares separate one-token routed calls with the same weights against one grouped verification batch.

Small uses E=64, H=2048, I=512. Large uses E=256, H=4096, I=1536. Both use top-8. GB/s counts the unique active experts’ packed weight bytes once per full layer.

| Shape | Path | Active | Prepared µs | Rebuild µs | GB/s | vs oneMKL | vs PyTorch | Naive µs | vs naive | Launches | Spill B |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| small decode 1 BF16 | fused | 8 | 106.160 | 194.493 | 125.94 | 2.709× | 3.791× | — | — | 6 | 0 |
| small decode 1 FP16 | fused | 8 | 78.868 | 162.314 | 169.52 | 3.646× | 5.103× | — | — | 6 | 0 |
| small decode 8 BF16 | fused | 37 | 145.398 | 236.555 | 425.27 | 8.173× | 11.797× | — | — | 6 | 0 |
| small decode 8 FP16 | fused | 37 | 137.566 | 225.800 | 449.48 | 8.638× | 12.469× | — | — | 6 | 0 |
| small spec 4 BF16 | fused | 12 | 66.129 | 147.282 | 303.26 | 6.372× | 8.872× | 166.731 | 2.521× | 6 | 0 |
| small spec 4 FP16 | fused | 12 | 62.604 | 143.356 | 320.33 | 6.731× | 9.371× | 167.411 | 2.674× | 6 | 0 |
| small spec 8 BF16 | fused | 21 | 94.382 | 181.062 | 371.83 | 7.376× | 10.488× | 329.526 | 3.491× | 6 | 0 |
| small spec 8 FP16 | fused | 21 | 90.426 | 175.895 | 388.10 | 7.699× | 10.947× | 327.983 | 3.627× | 6 | 0 |
| small spec 16 BF16 | fused | 29 | 119.660 | 208.183 | 405.01 | 7.801× | 11.152× | 642.005 | 5.365× | 6 | 0 |
| small spec 16 FP16 | fused | 29 | 115.504 | 203.285 | 419.59 | 8.082× | 11.553× | 640.704 | 5.547× | 6 | 0 |
| small prefill 256 BF16 | bucketed | 64 | 498.439 | 711.730 | 214.58 | 4.417× | 5.181× | — | — | 9 | 0 |
| small prefill 256 FP16 | fused | 64 | 448.835 | 645.100 | 238.29 | 4.905× | 5.753× | — | — | 6 | 0 |
| small prefill 1024 BF16 | bucketed | 64 | 1776.762 | 2486.368 | 60.20 | 1.674× | 1.848× | — | — | 9 | 0 |
| small prefill 1024 FP16 | fused | 64 | 1584.423 | 2285.847 | 67.50 | 1.877× | 2.072× | — | — | 6 | 0 |
| large decode 1 BF16 | fused | 8 | 173.271 | 253.782 | 462.95 | 3.703× | 3.726× | — | — | 6 | 0 |
| large decode 1 FP16 | fused | 8 | 169.756 | 250.056 | 472.54 | 3.780× | 3.804× | — | — | 6 | 0 |
| large decode 8 BF16 | fused | 51 | 918.531 | 1026.343 | 556.73 | 4.253× | 4.249× | — | — | 6 | 0 |
| large decode 8 FP16 | fused | 51 | 939.732 | 1035.106 | 544.17 | 4.157× | 4.153× | — | — | 6 | 0 |
| large spec 4 BF16 | fused | 14 | 273.691 | 360.312 | 512.91 | 4.013× | 4.033× | 672.100 | 2.456× | 6 | 0 |
| large spec 4 FP16 | fused | 14 | 272.881 | 358.849 | 514.43 | 4.025× | 4.045× | 659.852 | 2.418× | 6 | 0 |
| large spec 8 BF16 | fused | 22 | 432.861 | 520.162 | 509.62 | 3.953× | 3.971× | 1346.775 | 3.111× | 6 | 0 |
| large spec 8 FP16 | fused | 22 | 425.009 | 514.203 | 519.03 | 4.026× | 4.045× | 1340.125 | 3.153× | 6 | 0 |
| large spec 16 BF16 | fused | 33 | 634.283 | 726.112 | 521.68 | 4.020× | 4.066× | 2632.588 | 4.150× | 6 | 0 |
| large spec 16 FP16 | fused | 33 | 609.256 | 702.977 | 543.11 | 4.185× | 4.233× | 2682.914 | 4.404× | 6 | 0 |
| large prefill 256 BF16 | bucketed | 244 | 5219.677 | 5627.651 | 468.72 | 3.686× | 3.734× | — | — | 9 | 0 |
| large prefill 256 FP16 | fused | 244 | 5380.780 | 5795.894 | 454.69 | 3.575× | 3.622× | — | — | 6 | 0 |
| large prefill 1024 BF16 | bucketed | 256 | 9407.914 | 10314.237 | 272.85 | 2.425× | 2.456× | — | — | 9 | 0 |
| large prefill 1024 FP16 | fused | 256 | 8112.356 | 8990.487 | 316.42 | 2.812× | 2.848× | — | — | 6 | 0 |

Geometric mean of the 28 per-case speedups is 4.339× vs direct oneMKL and 5.024× vs PyTorch BF16.

- Small met 456 GB/s on 0/10 decode and verification cases.
- Large met 456 GB/s on 10/10 decode and verification cases.

Peak relative L2 across scored and fresh public-API cases was 3.03e-05.
