"""CPU regression for the production FP32 expressions. V4 separately runs Xe2."""

import ctypes
import shutil
import subprocess
from pathlib import Path

import pytest
import torch

from verifier.m6_ieee import rsqrt32

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def arithmetic(tmp_path_factory):
    if not shutil.which("icpx"):
        pytest.skip("oneAPI compiler required")
    code = r"""
#include "dsv41_reduce.hpp"
#include "dsv41_math.hpp"
extern "C" void probe(int n, const float *in, float *root, float *logarithm) {
    for (int i = 0; i < n; ++i) {
        root[i] = dsv::inv_sqrt(in[i]);
        logarithm[i] = dsv::log1p_pos(in[i]);
    }
}
"""
    out = tmp_path_factory.mktemp("math") / "probe.so"
    source = out.with_suffix(".cpp")
    source.write_text(code)
    subprocess.run(
        [
            "icpx",
            "-std=c++20",
            "-fsycl",
            "-fsycl-host-only",
            "-O3",
            "-march=native",
            "-fPIC",
            "-fno-fast-math",
            "-ffp-contract=off",
            "-Icsrc",
            "-shared",
            source,
            "-o",
            out,
        ],
        cwd=ROOT,
        check=True,
    )
    probe = ctypes.CDLL(str(out)).probe
    probe.restype = None
    probe.argtypes = [ctypes.c_int] + [ctypes.c_void_p] * 3
    return probe


def test_single_rounding_and_router_log1p(arithmetic):
    gen = torch.Generator().manual_seed(314159)
    t = (torch.rand(1 << 20, generator=gen) * 100 - 80).exp()
    # A first-order Newton correction alone misses the first case.
    t[:3] = torch.tensor([0x4009F038, 0x3F800000, 0x00800000], dtype=torch.int32).view(
        torch.float32
    )
    r, y = torch.empty_like(t), torch.empty_like(t)
    arithmetic(t.numel(), t.data_ptr(), r.data_ptr(), y.data_ptr())
    assert torch.equal(r, rsqrt32(t))
    reference = t.double().log1p().float()
    ulp = (reference.view(torch.int32) - y.view(torch.int32)).abs()
    assert int(ulp.max()) <= 1
