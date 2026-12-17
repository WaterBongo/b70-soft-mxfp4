# Intel Arc Pro B70 — Soft MXFP4 Development Environment

## Verified hardware on a single B70
- **GPU:** 1× Intel Arc Pro B70 (`BMG-G31` / Xe2-HPG, PCI ID `8086:e223`, IP `20.2.0`)
  - **VRAM:** 32,656 MB GDDR6, 256-bit bus, **608 GB/s** peak, **32 GB Resizable BAR enabled**
  - **Compute:** 32 Xe-cores, 256 XVEs / 256 XMX engines, **128 KB SLM**, **24 MB LLC**, Subgroup sizes `[16, 32]`
  - **PCIe Link:** Gen 5 x16 (`32 GT/s`) at `0000:10:01.1 -> 0000:11:00.0`
- **CPU / RAM / Disk:** AMD Ryzen Threadripper PRO 9965WX (24C/48T), 122 GiB RAM, 1.7 TB free NVMe

## Verified Conflict-Free Software Stack (All on `oneAPI 2026.2` / `libsycl.so.9`)
- **OS & Kernel:** Ubuntu 26.04.1 LTS (`resolute`), Linux `7.0.0-30-generic` (`xe` kernel driver)
- **Intel Stack:** `intel-omix-dev` (`0.5.0-3~26.04`) from `https://repositories.intel.com/gpu/ubuntu resolute/intel-omix/0.5`
  - Compute Runtime / Level Zero V2: `26.35.39758.21` (`1.17.39758+21`)
  - Compiler: `icpx 2026.2.0` (`libsycl.so.9.0.0`), `oneMKL 2026.2`, `oneCCL 2022.2`, `intel-pti 1.2`
- **Python Env (`~/b70-mxfp4/.venv`):** Python `3.12.16` (managed by `uv 0.13.17`)
  - `torch==2.16.0+xpu`, `triton-xpu==3.9.1`, `pytest`, `numpy`, `pybind11`
- **Optional reference checkouts (`~/b70-mxfp4/deps/`):**
  - `causalflow-ai/petit-kernel` (reference FP4/MXFP4 packing + `tal/` layout library)
  - `intel/sycl-tla` (Intel CUTLASS Xe2 / DPAS templates)

## Activation
```bash
source ~/b70-mxfp4/env.sh
```
Sets `ONEAPI_DEVICE_SELECTOR=level_zero:gpu` and `TRITON_INTEL_DEVICE_ARCH=20.2.0`.

## AOT Compile Flags for B70 (`bmg_g31`)
```bash
cd ~/b70-mxfp4
source ./env.sh
mkdir -p build
icpx -O3 -fsycl -fsycl-targets=spir64_gen \
  -Xs "-device bmg_g31 -options -ze-opt-large-register-file" \
  scripts/gate0_dpas_smoke.cpp -o build/gate0_dpas_smoke
flock /tmp/b70-mxfp4-gpu.lock build/gate0_dpas_smoke
```

## Gate 0 Verification Results (All PASS)
- `has(aspect::ext_intel_matrix)`: **YES**
- AOT `bmg_g31` SYCL `DPAS`:
  - `FP16 8x16x16 -> FP32`: `max_err=0` (4096/4096 PASS)
  - `BF16 8x16x16 -> FP32`: `max_err=0` (4096/4096 PASS)
  - `INT8 8x16x32 -> INT32`: `max_err=0` (4096/4096 PASS)
- `triton-xpu 3.9.1` (`20.2.0`) smoke test: **PASS**

## Historical stock PyTorch XPU baselines (64 MB flush)

The original stock run used `torch.matmul`. [Dispatch traces](benchmarks/results/dispatch.log) on this stack identify bundled oneDNN 3.14.1 on all 12 shapes. Tournament speedups use the [direct oneMKL BF16 medians](benchmarks/results/baselines.csv), measured separately alongside oneDNN 3.13.2 and stock PyTorch.


| Shape `(M, N, K)` | BF16 Lat (us) | BF16 TFLOPS | BF16 Eff BW | M1 MXFP4 Target |
|---|---:|---:|---:|---|
| `(1, 4096, 4096)` | 73.8 | 0.45 | 454.7 GB/s | <= 25 us (~3–3.7×, ~18 us @ 80% BW) |
| `(1, 4096, 14336)` | 213.2 | 0.55 | 551.1 GB/s | <= 71 us (~3–3.7×, ~64 us @ 80% BW) |
| `(1, 8192, 28672)` | 795.1 | 0.59 | 590.9 GB/s | <= 265 us (~3–3.7×, ~257 us @ 80% BW) |
| `(16, 8192, 28672)` | 807.3 | 9.31 | 583.4 GB/s | <= 269 us (~3–3.7×, ~259 us @ 80% BW) |
| `(256, 4096, 14336)` | 280.2 | 107.30 | 452.8 GB/s | >= 75.1 TFLOPS (>=70% BF16) |
| `(512, 8192, 8192)` | 433.9 | 158.39 | 348.0 GB/s | >= 110.9 TFLOPS (>=70% BF16) |
| `(2048, 4096, 4096)` | 432.5 | 158.90 | 155.2 GB/s | >= 111.2 TFLOPS (>=70% BF16) |

## Locked Verifier
- `verifier/mxfp4_verifier.py` — **do not modify tolerances, syncs, or L2 flush during kernel tuning.**
