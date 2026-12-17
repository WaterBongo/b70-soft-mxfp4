"""Untimed full-output check for the integrated kernels on every scored shape."""
import argparse
import csv
import secrets

import torch
from score import ROOT, check, inputs, locked
import mxfp4_xpu as mx


@torch.no_grad()
def run(seed, benchmark_inputs):
    if not __debug__:
        raise RuntimeError("Run without Python optimization")
    with (ROOT / "benchmarks/results/baselines.csv").open() as file:
        shapes = [(int(r["m"]), int(r["n"]), int(r["k"]))
                  for r in csv.DictReader(file) if r["backend"] == "onemkl_bf16"]
    assert len(set(shapes)) == len(shapes) == 12
    failures = []
    count = 0
    print("Integrated benchmark inputs" if benchmark_inputs else f"seed {seed}")
    with torch.xpu.stream(torch.xpu.Stream()):
        for dtype in (torch.bfloat16, torch.float16, torch.int8):
            cases = [s for s in shapes if dtype != torch.int8 or s[0] > 16]
            for i, (m, n, k) in enumerate(cases):
                case_seed = 20261217 + i if benchmark_inputs else seed + count
                a, qw, sc = inputs(m, n, k, dtype, case_seed)
                y = mx.gemm(a, mx.repack_mxfp4(qw, sc))
                torch.xpu.synchronize()
                expected = locked.gemm_mxfp4_ref(a.float() if dtype == torch.int8 else a, qw, sc)
                rel = (y.float() - expected.float()).norm() / (expected.float().norm() + 1e-12)
                print(dtype, m, n, k, "relative L2", rel.item())
                try:
                    check(y, expected)
                except AssertionError as error:
                    print(error)
                    failures.append((dtype, m, n, k))
                    # Diagnose cancellation on the host. The FP32 gate result
                    # stands regardless of which side is nearer to FP64.
                    mismatch = ~torch.isclose(y, expected, rtol=2e-2, atol=2e-2)
                    # The current seeds give tens of mismatches. Cap diagnostics
                    # for a broken kernel without dropping any assertion.
                    for r, c in mismatch.nonzero()[:256].cpu().tolist():
                        w = locked.dequant_mxfp4_fp32(qw[c:c+1], sc[c:c+1])
                        terms = a[r].cpu().double() * w[0].cpu().double()
                        print("at", r, c, "kernel", y[r, c].item(), "oracle", expected[r, c].item(),
                              "fp64", terms.sum().item(), "sum_abs", terms.abs().sum().item(),
                              "sequential_fp32", terms.float().numpy().cumsum()[-1].item())
                count += 1
    assert count == 29
    if failures:
        raise AssertionError(f"Full-output mismatches in {len(failures)} of {count} cases {failures}")
    print("PASS", count, "full outputs")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    source = cli.add_mutually_exclusive_group()
    source.add_argument("--seed", type=int, default=secrets.randbits(32))
    source.add_argument("--benchmark-inputs", action="store_true",
                        help="Recreate the exact inputs used by the integrated timing run")
    args = cli.parse_args()
    run(args.seed, args.benchmark_inputs)
