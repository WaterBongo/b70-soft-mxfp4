"""Time dense BF16 and s8 vendor GEMMs with the locked Gate 2 timer.

Direct library calls reuse a preallocated output. Stock torch.matmul retains
the verifier's allocation behavior. Neither direct path includes handle setup.
"""
import csv
import math
import os
from pathlib import Path

import torch

from verifier.mxfp4_verifier import (
    FP4_E2M1_LUT, L2_FLUSH_BYTES, bench_gemm, verify_mxfp4_gemm,
)

try:
    from build import _vendor
except ImportError as exc:
    raise ImportError("Run benchmarks/build_vendor.sh in the activated B70 environment") from exc


SHAPES = (
    (1, 4096, 4096), (1, 4096, 14336), (1, 8192, 28672),
    (8, 4096, 4096), (8, 8192, 28672),
    (16, 4096, 14336), (16, 8192, 28672),
    (32, 4096, 14336), (64, 8192, 8192),
    (256, 4096, 14336), (512, 8192, 8192), (2048, 4096, 4096),
)
BACKENDS = ("onemkl_bf16", "torch_bf16", "onednn_bf16", "onednn_int8")


def _prepare(backend, a, b):
    """Hold both USM inputs and the output for the lifetime of the launch."""
    s8 = backend == "onednn_int8"
    dtype = torch.int8 if s8 else torch.bfloat16
    m, k = a.shape
    kb, n = b.shape
    if (backend not in BACKENDS or kb != k or a.device != b.device
            or a.device.type != "xpu" or a.dtype != dtype or b.dtype != dtype
            or not a.is_contiguous() or not b.is_contiguous()):
        raise ValueError("expected compatible contiguous XPU matmul operands")
    if backend == "torch_bf16":
        return lambda: torch.matmul(a, b)
    c = torch.empty((m, n), device=a.device, dtype=torch.int32 if s8 else dtype)
    launch = _vendor.bind_gemm(
        torch.xpu.current_stream(a.device).sycl_queue,
        a.data_ptr(), b.data_ptr(), c.data_ptr(), m, n, k,
        backend == "onemkl_bf16", s8,
    )

    def run(operands=(a, b, c)):
        launch()
        return operands[2]

    return run


def _planes(x):
    """Split a floating operand into exact signed base-128 digits for Gate 1."""
    residual = x.float()
    while (peak := residual.abs().max().item()) != 0:
        unit = 2.0 ** (math.frexp(peak)[1] - 7)
        digit = torch.trunc(residual / unit).to(torch.int8)
        residual = residual - digit.float() * unit
        yield digit, unit


def _gate(backend, a, qw, sc):
    # All paths see the original Gate 1 inputs. Dense libraries have no MXFP4
    # operand, so materialize it exactly for validation outside of timing.
    codes = torch.stack((qw & 15, qw >> 4), -1).reshape(qw.size(0), -1)
    lut = torch.tensor(FP4_E2M1_LUT, dtype=torch.float32, device=qw.device)
    scales = torch.exp2(sc.float() - 127).repeat_interleave(32, dim=1)
    b = (lut[codes.long()] * scales).t().contiguous().to(a.dtype)
    if backend != "onednn_int8":
        return _prepare(backend, a, b)()

    # A single INT8 GEMM cannot encode random floating activations or a
    # full-range scaled B matrix. Sum the exact digit products for this test.
    out = torch.zeros((a.size(0), b.size(1)), device=a.device, dtype=torch.float32)
    right = list(_planes(b))
    if not right:  # The negative-zero case must still run the s8 primitive.
        right = [(torch.zeros_like(b, dtype=torch.int8), 1.0)]
    for ai, sa in _planes(a):
        for bi, sb in right:
            out.add_(_prepare(backend, ai, bi)().float(), alpha=sa * sb)
    return out.to(a.dtype)


def _check_sample(a, b, c):
    # Independent, full-K CPU dot products for the actual timed operands.
    rows = sorted({0, a.size(0) // 2, a.size(0) - 1})
    cols = [0, 1, b.size(1) // 2, b.size(1) - 1]
    ref = a[rows].cpu().double() @ b[:, cols].cpu().double()
    got = c[rows][:, cols].cpu()
    tol = 0 if c.dtype == torch.int32 else 2e-2
    torch.testing.assert_close(got, ref.to(got.dtype), rtol=tol, atol=tol)


@torch.no_grad()
def run_vendor_baselines(csv_path: str | None = None, trace: bool = False):
    """Run all shapes. Trace mode verifies dispatch without collecting timings."""
    if not trace and any(os.getenv(key, "0") != "0" for key in
                         ("ONEDNN_VERBOSE", "DNNL_VERBOSE", "MKL_VERBOSE")):
        raise ValueError("Disable vendor verbose output for timed runs")
    print(f"device={torch.xpu.get_device_name()} torch={torch.__version__}"
          f" direct oneDNN={'.'.join(map(str, _vendor.dnnl_version))}", flush=True)
    if not trace:
        for backend in BACKENDS:
            print(f"Gate 1 dense adapter: {backend}", flush=True)
            verify_mxfp4_gemm(lambda a, w, s: _gate(backend, a, w, s))
    torch.manual_seed(2026)
    flush = torch.empty(L2_FLUSH_BYTES, dtype=torch.uint8, device="xpu")
    rows = []
    for m, n, k in SHAPES:
        a = torch.randn((m, k), dtype=torch.bfloat16, device="xpu")
        b = torch.randn((k, n), dtype=torch.bfloat16, device="xpu")
        for backend in BACKENDS:
            s8 = backend == "onednn_int8"
            if s8:
                a = torch.randint(-128, 128, (m, k), device="xpu", dtype=torch.int8)
                b = torch.randint(-128, 128, (k, n), device="xpu", dtype=torch.int8)
            if trace:
                print(f"dispatch {backend} {m=} {n=} {k=}", flush=True)
            fn = _prepare(backend, a, b)
            c = fn()
            torch.xpu.synchronize()
            if trace:
                continue
            _check_sample(a, b, c)
            seconds = bench_gemm(fn, flush)
            if backend == "onemkl_bf16":
                reference = seconds
            ops = 2 * m * n * k / seconds / 1e12
            traffic = (m * k + k * n) * a.element_size() + m * n * c.element_size()
            gbps = traffic / seconds / 1e9
            relative = reference / seconds
            print(f"{m:4} {n:4} {k:5} {backend:11} {seconds*1e6:10.3f} us "
                  f"{ops:8.3f} {'TOPS  ' if s8 else 'TFLOPS'} {gbps:8.3f} GB/s "
                  f"{relative:6.3f}x vs oneMKL BF16", flush=True)
            rows.append((m, n, k, backend, seconds * 1e6, ops, gbps, relative))

    if csv_path and not trace:
        path = Path(csv_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", newline="") as f:
            writer = csv.writer(f, lineterminator="\n")
            writer.writerow(("m", "n", "k", "backend", "us", "tflops", "gbps", "speedup"))
            writer.writerows(rows)
    return rows
