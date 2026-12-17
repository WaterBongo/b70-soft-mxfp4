"""Emit all M1 output hashes for one checkout and a shared fresh seed.

Run M5 and the candidate in independent processes. The first argument is
the checkout to load, the second is the seed. Also compare all W4A16
values with the locked FP32 oracle. INT8 is compared only across builds
here, as explained in benchmarks/m1_audit.md.
"""
import csv
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import sys

import torch

from score import ROOT, check, inputs, locked


@torch.no_grad()
def main(tree, seed):
    sys.path.insert(0, str(tree))
    import mxfp4_xpu as mx
    assert Path(mx.__file__).resolve().parents[1] == tree
    with (ROOT / "benchmarks/results/baselines.csv").open() as f:
        shapes = [(int(r["m"]), int(r["n"]), int(r["k"])) for r in csv.DictReader(f)
                  if r["backend"] == "onemkl_bf16"]
    rows = []
    with torch.xpu.stream(torch.xpu.Stream()):
        for dtype in (torch.bfloat16, torch.float16, torch.int8):
            for m, n, k in shapes:
                if dtype == torch.int8 and m <= 16:
                    continue
                a, q, sc = inputs(m, n, k, dtype, seed + len(rows))
                y = mx.gemm(a, mx.repack_mxfp4(q, sc))
                assert torch.isfinite(y).all() and y.shape == (m, n)
                if dtype != torch.int8:
                    check(y, locked.gemm_mxfp4_ref(a, q, sc))
                rows.append(dict(m=m, n=n, k=k, dtype=str(dtype),
                                 sha256=sha256(y.cpu().view(torch.uint8).numpy()).hexdigest()))
    assert len(rows) == 29
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=tree, text=True).strip()
    print(json.dumps(dict(seed=seed, commit=commit, rows=rows), indent=1))


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("assertions required")
    main(Path(sys.argv[1]).resolve(), int(sys.argv[2]))
