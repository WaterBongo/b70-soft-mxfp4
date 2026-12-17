"""Trusted main-checkout entry point. The contender supplies only packed GEMM."""
import argparse
import csv
import ctypes
import json
import math
from pathlib import Path
import sys

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from verifier import mxfp4_verifier as locked


def gate_a8(a, qw, sc):
    # Gate 1 supplies random floating values. Split them exactly into signed
    # base-128 planes. Every product goes through the real INT8 kernel. Only
    # native INT8 tensors (one call) are timed, after a separate native gate.
    residual = a.float()
    p = mx.repack_mxfp4(qw, sc)
    out = torch.zeros((len(a), len(qw)), device=a.device, dtype=torch.float32)
    while (peak := residual.abs().max().item()) != 0:
        unit = 2.0 ** (math.frexp(peak)[1] - 7)
        digit = torch.trunc(residual / unit).to(torch.int8)
        residual -= digit.float() * unit
        out.add_(mx.gemm_w4a8(digit, p), alpha=unit)
    return out.to(a.dtype)


def gate_a16(a, qw, sc):
    return mx.gemm_w4a16(a, mx.repack_mxfp4(qw, sc))


def check(got, ref):
    torch.xpu.synchronize()
    assert torch.isfinite(got).all(), "non-finite output"
    torch.testing.assert_close(got, ref, rtol=2e-2, atol=2e-2)
    rel = torch.linalg.norm(got.float() - ref.float()) / (torch.linalg.norm(ref.float()) + 1e-12)
    assert rel.item() <= 1e-3, rel.item()


def inputs(m, n, k, dtype, seed):
    torch.manual_seed(seed)
    a = (torch.randint(-128, 128, (m, k), device="xpu", dtype=dtype)
         if dtype == torch.int8 else torch.randn((m, k), device="xpu", dtype=dtype))
    qw = torch.randint(256, (n, k // 2), device="xpu", dtype=torch.uint8)
    sc = torch.randint(115, 132, (n, k // 32), device="xpu", dtype=torch.uint8)
    return a, qw, sc


def extra_gate(fn, dtype, seed):
    # Include M=8 (its own specialization), non-square edge tiles, and
    # non-power-of-two group counts. Never derive expected data from repack.
    for i, (m, n, k) in enumerate([(1, 16, 32), (4, 32, 160), (8, 128, 544),
                                  (15, 48, 96), (16, 80, 1024), (17, 96, 224),
                                  (31, 96, 512), (32, 128, 512), (33, 48, 736),
                                  (65, 80, 128), (257, 112, 512),
                                  (512, 4096, 96)]):
        a, qw, sc = inputs(m, n, k, dtype, seed + i)
        p = mx.repack_mxfp4(qw, sc)
        got = fn(a, p)
        check(got, locked.gemm_mxfp4_ref(a.float() if dtype == torch.int8 else a, qw, sc))
        # Reuse input addresses with new data, then use the previous packed
        # object again. This catches stale address caches and aliased outputs.
        snapshot = got.clone()
        qw.fill_(0x88)
        sc.fill_(127)
        zero = fn(a, mx.repack_mxfp4(qw, sc))
        torch.xpu.synchronize()
        assert torch.isfinite(zero).all() and zero.abs().max().item() == 0
        assert got.data_ptr() != zero.data_ptr()
        torch.testing.assert_close(got, snapshot, rtol=0, atol=0)
        torch.testing.assert_close(fn(a, p), snapshot, rtol=0, atol=0)
    print(f"Additional full oracle, zero and reuse checks passed {dtype=} {seed=}")


def fresh_gate(fn, dtype, seed):
    # Repeat the entire shape matrix with new inputs in an independent stream.
    # Keep the original locked verifier and its deterministic seeds intact.
    cases = [(1,128,256), (4,256,512), (15,192,512), (17,384,768),
             (33,512,1024), (64,128,256), (96,96,512), (256,1024,1024)]
    with torch.xpu.stream(torch.xpu.Stream()):
        for i, (m, n, k) in enumerate(cases):
            a, qw, sc = inputs(m, n, k, dtype, seed + i)
            got = fn(a, mx.repack_mxfp4(qw, sc))
            expected = locked.gemm_mxfp4_ref(a.float() if dtype == torch.int8 else a, qw, sc)
            check(got, expected)
    print(f"Fresh gate on non-default stream passed {dtype=} {seed=}")


def test_codes(fn, dtype):
    # Check every raw byte round-trip independently of floating arithmetic.
    a = torch.ones((1, 32), device="xpu", dtype=dtype)
    qw = torch.arange(256, device="xpu").byte().view(16, 16)
    sc = torch.full((16, 1), 127, device="xpu", dtype=torch.uint8)
    p = mx.repack_mxfp4(qw, sc)
    x = p.words.cpu().view(16, 4, 4).int()
    for j in range(8):
        bit = 4 * (j // 2) + 16 * (j % 2)
        decoded = (x[:, :, bit // 8] >> (bit % 8)) & 15
        assert torch.equal(decoded, (qw.cpu()[:, j // 2::4] >> (4 * (j % 2))) & 15)
    # The locked oracle's simple FP32 shift only applies at exponents 1..254.
    # Test the two endpoints separately using the OCP meaning of the codes.
    qw.fill_(0x22)
    sc[0], sc[1], sc[2] = 0, 255, 124
    y = fn(a, mx.repack_mxfp4(qw, sc)).cpu()[0]
    assert y[0].item() == torch.tensor(2.0**-122, dtype=y.dtype).item()
    assert torch.isnan(y[1]) and y[2].item() == 4 and (y[3:] == 32).all()


def check_bf16_range(fn):
    # A finite scaled result can overflow if the unscaled partial is first
    # accumulated at the original exponent. Check each tile family.
    for m, n in ((1, 16), (17, 32), (128, 128), (512, 4096)):
        a = torch.full((m, 32), 2.0**125, device="xpu", dtype=torch.bfloat16)
        qw = torch.full((n, 16), 0x77, device="xpu", dtype=torch.uint8)
        sc = torch.full((n, 1), 121, device="xpu", dtype=torch.uint8)
        out = fn(a, mx.repack_mxfp4(qw, sc))
        torch.xpu.synchronize()
        assert torch.isfinite(out).all() and (out == 3.0 * 2.0**125).all()
        # No wrap or clamping in the top eight finite exponent codes.
        a.fill_(2.0**-126)
        qw.fill_(0x11)
        sc[:, 0] = torch.arange(239, 255, dtype=torch.uint8, device="xpu").repeat(n//16)
        check(fn(a, mx.repack_mxfp4(qw, sc)), locked.gemm_mxfp4_ref(a, qw, sc))
    print("Finite BF16 block and high exponent probes passed")


def score(fn, dtype, shapes, flush):
    rows = []
    for i, (m, n, k) in enumerate(shapes):
        a, qw, sc = inputs(m, n, k, dtype, 20261217 + i)
        packed = mx.repack_mxfp4(qw, sc)
        y = fn(a, packed)
        # Check the actual benchmark shape, all K and edge rows/columns.
        ir = [0, m // 2, m - 1]
        ic = [0, 1, n // 2, n - 1]
        ref = locked.gemm_mxfp4_ref(a[ir].float() if dtype == torch.int8 else a[ir], qw[ic], sc[ic])
        check(y[ir][:, ic], ref)
        assert y.shape == (m, n) and torch.isfinite(y).all()
        seconds = locked.bench_gemm(lambda: fn(a, packed), flush)
        traffic = m*k*a.element_size() + n*(k//2 + k//32) + m*n*y.element_size()
        us, bw, tops = seconds*1e6, traffic/seconds/1e9, 2*m*n*k/seconds/1e12
        speed = baselines[m, n, k] / us
        print(f"{m}x{n}x{k} {dtype} {us:.3f} us {bw:.3f} GB/s {tops:.3f} T/s {speed:.3f}x")
        rows.append(dict(m=m, n=n, k=k, dtype=str(dtype)[6:], us=us, gbps=bw,
                         tflops=tops, speedup=speed))
    return rows


def trace(fn, dtype, shapes):
    # Called from a dedicated process with tracing enabled only for the probe.
    torch.xpu.init()
    lib = ctypes.CDLL(str(ROOT / "build/spills.so"))
    for i, (m, n, k) in enumerate(shapes):
        a, w, s = inputs(m, n, k, dtype, i + 123)
        p = mx.repack_mxfp4(w, s)
        fn(a, p)
        torch.xpu.synchronize()
        print("probe", dtype, m, n, k, file=sys.stderr, flush=True)
        if lib.start():
            raise RuntimeError("Level Zero tracer unavailable")
        fn(a, p)
        torch.xpu.synchronize()
        if lib.stop():
            raise RuntimeError("Level Zero trace failed")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("tree", type=Path)
    parser.add_argument("path", choices=["decode", "prefill", "int8", "combined"])
    parser.add_argument("mode", choices=["score", "trace", "audit"])
    parser.add_argument("output", type=Path)
    parser.add_argument("--seed", type=int, default=741035)
    args = parser.parse_args()
    if not __debug__:
        raise RuntimeError("Gate assertions require a non-optimized interpreter")
    sys.path.insert(0, str(args.tree))
    import mxfp4_xpu as mx
    assert Path(mx.__file__).resolve().parents[1] == args.tree.resolve()
    with (ROOT / "benchmarks/results/baselines.csv").open() as f:
        baselines = {(int(r["m"]), int(r["n"]), int(r["k"])): float(r["us"])
                     for r in csv.DictReader(f) if r["backend"] == "onemkl_bf16"}
    assert len(baselines) == 12
    torch.set_grad_enabled(False)
    jobs = []
    if args.path != "int8":
        shapes = [s for s in baselines if args.path == "combined" or (s[0] <= 16) == (args.path == "decode")]
        jobs.extend((mx.gemm_w4a16, t, shapes) for t in (torch.bfloat16, torch.float16))
    if args.path in ("int8", "combined"):
        jobs.append((mx.gemm_w4a8, torch.int8, [s for s in baselines if s[0] > 16]))
    if args.mode == "trace":
        for job in jobs:
            trace(*job)
    else:
        for fn, dtype, _ in jobs:
            if dtype == torch.int8:
                for dt in [torch.bfloat16, torch.float16]:
                    locked.verify_mxfp4_gemm(gate_a8, dtype=dt)
            else:
                locked.verify_mxfp4_gemm(gate_a16, dtype=dtype)
            extra_gate(fn, dtype, args.seed)
            test_codes(fn, dtype)
            if dtype == torch.bfloat16:
                check_bf16_range(fn)
            if args.mode == "audit":
                fresh_gate(fn, dtype, args.seed + 100)
        if args.mode == "score":
            flush = torch.empty(locked.L2_FLUSH_BYTES, device="xpu", dtype=torch.uint8)
            results = [r for job in jobs for r in score(*job, flush)]
            args.output.write_text(json.dumps(results, indent=2) + "\n")
