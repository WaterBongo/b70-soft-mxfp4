"""Independent integer and FP32 replay of every M1 full-output INT8 mismatch."""
import csv
import sys
from pathlib import Path

import numpy as np
import torch
from score import inputs, ROOT
import mxfp4_xpu as mx


def replay(a, q, e, stripes):
    # Raw low-nibble-first source. Never use the packed layout or GPU LUT here.
    b = np.stack([q & 15, q >> 4], axis=-1).reshape(-1, 32)
    mag = np.array([0, 1, 2, 3, 4, 6, 8, 12], np.int64)[b & 7]
    prod = a.astype(np.int64).reshape(-1, 32) * np.where(b < 8, mag, -mag)
    exp = e.astype(np.int32) - 128
    terms = np.ldexp(prod.astype(np.float64), exp[:, None])
    blocks = np.ldexp(prod.sum(axis=1).astype(np.float64), exp)
    np.testing.assert_array_equal(blocks, terms.sum(axis=1))
    np.testing.assert_array_equal(blocks.astype(np.float32), blocks)
    partial = np.array([blocks[i::stripes].astype(np.float32).cumsum()[-1]
                        for i in range(stripes)])
    return float(partial.cumsum()[-1]), terms, blocks


def collect(path):
    text = path.read_text().splitlines()
    seed = int(text[0].split()[-1]) if text[0].startswith("seed") else None
    case = 0
    for line in text:
        if line.startswith("torch.int8 "):
            m, n, k = map(int, line.split()[1:4])
            trial = seed + 24 + case if seed is not None else 20261217 + case
            case += 1
            a, q, s = inputs(m, n, k, torch.int8, trial)
            y = mx.gemm_w4a8(a, mx.repack_mxfp4(q, s))
            torch.xpu.synchronize()
            stripes = 16 if m <= 32 else 4 if m <= 64 else 1
        if line.startswith("at "):
            r, c = map(int, line.split()[1:3])
            kernel, oracle, fp64, sum_abs, _ = map(float, line.split()[4::2])
            got, terms, blocks = replay(a[r].cpu().numpy(), q[c].cpu().numpy(),
                                        s[c].cpu().numpy(), stripes)
            assert got == kernel == y[r, c].item()
            assert fp64 == terms.sum() and sum_abs == abs(terms).sum()
            assert abs(oracle - kernel) > 0.02 + 0.02 * abs(oracle)
            err = abs(kernel - fp64)
            yield (trial, m, n, k, r, c, stripes, kernel, oracle, fp64, got,
                   sum_abs, abs(blocks).sum(), abs(blocks).sum() / abs(fp64),
                   err, int(err >= abs(oracle - fp64)), int(err > 0.02 + 0.02 * abs(fp64)))


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    base = ROOT / "benchmarks/results"
    paths = ["full-49c2927/bench.log", "full-49c2927/fresh.log",
             "audit-20261217T093133Z/combined/fresh.log"]
    rows = [row for path in paths for row in collect(base / path)]
    assert len(rows) == 165
    out = csv.writer(sys.stdout, lineterminator="\n")
    out.writerow("seed m n k row col stripes kernel oracle exact replay sum_abs sum_abs_blocks "
                 "block_condition abs_error oracle_closer outside_fp64".split())
    out.writerows(rows)
