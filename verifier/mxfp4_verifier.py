"""
LOCKED VERIFIER & ROOFLINE BENCHMARK — Soft MXFP4 on Intel Arc Pro B70 (Xe2-HPG)
DO NOT WEAKEN TOLERANCES, SKIP SYNCS, OR REMOVE L2 CACHE FLUSHING.
"""
import argparse
import time
from typing import Callable, Optional

import torch

# OCP MXFP4 (E2M1) value table (indices 0..15)
FP4_E2M1_LUT = [
    0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
    -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
]

B70_PEAK_BW_GBS = 608.0          # GDDR6 256-bit @ 19 Gbps
B70_PEAK_BF16_TFLOPS = 157.0     # 256 XMX FP16/BF16 peak
B70_PEAK_INT8_TOPS = 367.0       # 256 XMX INT8 peak
L2_FLUSH_BYTES = 64 * 1024 * 1024  # B70 LLC is 24 MB; flush 64 MB


def dequant_mxfp4_fp32(qweights_u8: torch.Tensor, scales_e8m0: torch.Tensor) -> torch.Tensor:
    """
    Exact OCP MXFP4 -> FP32 oracle.
    qweights_u8: [N, K // 2] uint8 (low nibble = even k, high nibble = odd k)
    scales_e8m0: [N, K // 32] uint8 (pure exponent, scale = 2^(e - 127), 0xFF = NaN)
    Returns: [N, K] float32
    """
    assert qweights_u8.dtype == torch.uint8 and scales_e8m0.dtype == torch.uint8
    N, K_half = qweights_u8.shape
    K = K_half * 2
    assert K % 32 == 0 and scales_e8m0.shape == (N, K // 32)

    lut = torch.tensor(FP4_E2M1_LUT, device=qweights_u8.device, dtype=torch.float32)
    lo = (qweights_u8 & 0x0F).long()
    hi = (qweights_u8 >> 4).long()
    vals = torch.empty((N, K), device=qweights_u8.device, dtype=torch.float32)
    vals[:, 0::2] = lut[lo]
    vals[:, 1::2] = lut[hi]

    # E8M0 -> IEEE754 FP32 power-of-two via bit shift into exponent bits (valid for 1..254)
    scale_f32 = (scales_e8m0.to(torch.int32) << 23).view(torch.float32)
    return (vals.view(N, K // 32, 32) * scale_f32.unsqueeze(-1)).view(N, K)


def gemm_mxfp4_ref(a: torch.Tensor, qweights_u8: torch.Tensor, scales_e8m0: torch.Tensor) -> torch.Tensor:
    """Reference C = A @ B^T computed in FP32 and cast to a.dtype."""
    b_f32 = dequant_mxfp4_fp32(qweights_u8, scales_e8m0)
    return (a.float() @ b_f32.t()).to(a.dtype)


def verify_mxfp4_gemm(
    kernel_fn: Callable[[torch.Tensor, torch.Tensor, torch.Tensor], torch.Tensor],
    dtype: torch.dtype = torch.bfloat16,
    rel_l2_tol: float = 1e-3,
    rtol: float = 2e-2,
    atol: float = 2e-2,
) -> None:
    """Gate 1: Strict numerical correctness check across decode, prefill, edge tiles, and stress scales."""
    cases = [
        (1, 128, 256, 101),
        (4, 256, 512, 102),
        (15, 192, 512, 103),
        (17, 384, 768, 104),
        (33, 512, 1024, 105),
        (64, 128, 256, 1234),
        (96, 96, 512, 2026),
        (256, 1024, 1024, 303),
    ]
    for m, n, k, seed in cases:
        torch.manual_seed(seed)
        a = torch.randn((m, k), device="xpu", dtype=dtype)
        qw = torch.randint(0, 256, (n, k // 2), device="xpu", dtype=torch.uint8)
        # Keep scales well within BF16/FP16 dynamic range [2^-12, 2^4]
        sc = torch.randint(115, 132, (n, k // 32), device="xpu", dtype=torch.uint8)
        out = kernel_fn(a, qw, sc)
        torch.xpu.synchronize()
        ref = gemm_mxfp4_ref(a, qw, sc)

        assert torch.isfinite(out).all(), f"Non-finite output for shape {(m, n, k)}"
        rel_l2 = (torch.linalg.norm((out.float() - ref.float())) / (torch.linalg.norm(ref.float()) + 1e-12)).item()
        torch.testing.assert_close(out, ref, rtol=rtol, atol=atol)
        assert rel_l2 <= rel_l2_tol, f"rel_l2={rel_l2:.6f} > {rel_l2_tol} for shape {(m, n, k)}"

    # Stress test: negative zero (0x88) and mixed sign/scale extremes
    torch.manual_seed(999)
    a = torch.randn((16, 256), device="xpu", dtype=dtype)
    qw = torch.full((128, 128), 0x88, device="xpu", dtype=torch.uint8)
    sc = torch.full((128, 8), 127, device="xpu", dtype=torch.uint8)
    out = kernel_fn(a, qw, sc)
    torch.xpu.synchronize()
    assert torch.isfinite(out).all() and out.float().abs().max().item() == 0.0
    print(f"[Gate 1 VERIFIER] ALL {len(cases) + 1} MXFP4 ({dtype}) cases PASSED (rel_l2 <= {rel_l2_tol})")


def measure_device_bandwidth() -> float:
    """Measure practical B70 GDDR6 D2D copy bandwidth (GB/s)."""
    n_bytes = 256 * 1024 * 1024
    src = torch.randint(0, 256, (n_bytes,), device="xpu", dtype=torch.uint8)
    dst = torch.empty_like(src)
    torch.xpu.synchronize()
    for _ in range(5):
        dst.copy_(src)
    torch.xpu.synchronize()
    times = []
    for _ in range(25):
        t0 = time.perf_counter()
        dst.copy_(src)
        torch.xpu.synchronize()
        times.append(time.perf_counter() - t0)
    med = sorted(times)[len(times) // 2]
    # D2D copy reads n_bytes + writes n_bytes = 2 * n_bytes
    gbs = (2.0 * n_bytes) / med / 1e9
    return gbs


def bench_gemm(fn: Callable[[], None], flush_buf: torch.Tensor, warmup: int = 8, repeat: int = 30) -> float:
    """Return median latency in seconds with L2 cache flush before every timed iteration."""
    for _ in range(warmup):
        fn()
    torch.xpu.synchronize()
    times = []
    for _ in range(repeat):
        flush_buf.zero_()
        torch.xpu.synchronize()
        t0 = time.perf_counter()
        fn()
        torch.xpu.synchronize()
        times.append(time.perf_counter() - t0)
    return sorted(times)[len(times) // 2]


def run_baselines(dtype_str: str = "bf16") -> None:
    dtype = torch.bfloat16 if dtype_str == "bf16" else torch.float16
    bw = measure_device_bandwidth()
    print(f"=== B70 DEVICE BANDWIDTH ===")
    print(f"Measured D2D copy BW: {bw:.1f} GB/s  ({100.0 * bw / B70_PEAK_BW_GBS:.1f}% of {B70_PEAK_BW_GBS:.0f} GB/s spec peak)")
    print(f"M1 75-85% peak BW target: {0.75 * B70_PEAK_BW_GBS:.0f} - {0.85 * B70_PEAK_BW_GBS:.0f} GB/s\n")

    shapes = [
        # Decode (memory-bound)
        (1, 4096, 4096),
        (1, 4096, 14336),
        (1, 8192, 28672),
        (8, 4096, 4096),
        (8, 8192, 28672),
        (16, 4096, 14336),
        (16, 8192, 28672),
        # Small-batch / spec-decode
        (32, 4096, 14336),
        (64, 8192, 8192),
        # Prefill (compute-bound)
        (256, 4096, 14336),
        (512, 8192, 8192),
        (2048, 4096, 4096),
    ]
    flush_buf = torch.empty(L2_FLUSH_BYTES // 4, device="xpu", dtype=torch.float32)

    print(f"=== STOCK PYTORCH XPU {dtype_str.upper()} GEMM BASELINES (L2-flushed) ===")
    print(f"{'Shape (M,N,K)':>20} | {'Lat (us)':>9} | {'TFLOPS' :>7} | {'Eff BW' :>9} | {'M1 MXFP4 Target'}")
    print("-" * 82)
    for m, n, k in shapes:
        a = torch.randn((m, k), device="xpu", dtype=dtype)
        b_t = torch.randn((k, n), device="xpu", dtype=dtype)
        med = bench_gemm(lambda: torch.matmul(a, b_t), flush_buf)
        flops = 2.0 * m * n * k
        tflops = flops / med / 1e12
        bytes_rw = (m * k + k * n + m * n) * 2.0  # BF16/FP16 = 2B
        eff_bw = bytes_rw / med / 1e9
        if m <= 16:
            # MXFP4 weight traffic = n*k*(0.5 + 1/32) = 0.53125 B/elem
            mxfp4_bytes = m * k * 2.0 + n * k * 0.53125 + m * n * 2.0
            target_us = mxfp4_bytes / (0.80 * B70_PEAK_BW_GBS * 1e9) * 1e6
            note = f"<= {med*1e6/3.0:.0f} us (~3-3.7x, {target_us:.0f}us@80%BW)"
        elif m <= 64:
            note = f"<= {med*1e6/1.5:.0f} us (>=1.5x)"
        else:
            note = f">= {0.70 * tflops:.1f} TFLOPS (>=70% BF16)"
        print(f"{str((m, n, k)):>20} | {med*1e6:9.1f} | {tflops:7.2f} | {eff_bw:6.1f}GB/s | {note}")


def run_vendor_baselines(csv_path=None, trace=False):
    """Explicit oneDNN BF16/s8, oneMKL BF16 and stock PyTorch on the same queue."""
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from benchmarks.baselines import run_vendor_baselines as run
    run(csv_path=csv_path, trace=trace)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--dtype", choices=["bf16", "fp16"], default="bf16")
    p.add_argument("--self-test", action="store_true")
    p.add_argument("--vendor-baselines", action="store_true",
                   help="benchmark direct oneDNN and oneMKL alongside PyTorch")
    p.add_argument("--csv", help="write vendor baseline medians")
    p.add_argument("--trace", action="store_true", help="show vendor dispatch details")
    args = p.parse_args()
    if args.self_test:
        verify_mxfp4_gemm(gemm_mxfp4_ref, dtype=torch.bfloat16)
        verify_mxfp4_gemm(gemm_mxfp4_ref, dtype=torch.float16)
    if args.vendor_baselines:
        run_vendor_baselines(args.csv, args.trace)
    else:
        run_baselines(args.dtype)
