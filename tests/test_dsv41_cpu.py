"""CPU-only audit of the optional single-token AVX-512 expert against M6."""

import ctypes as ct
import secrets
import subprocess
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
MODEL = Path.home() / "b70-mxfp4/models/DeepSeek-V4.1-Flash"


@pytest.fixture(scope="module")
def cpu(tmp_path_factory):
    flags = Path("/proc/cpuinfo")
    if not flags.exists() or "avx512_bf16" not in flags.read_text().split():
        pytest.skip("requires AVX-512 BF16")
    subprocess.run(
        ["sha256sum", "--quiet", "-c", "verifier/M6_VERIFIER.sha256"],
        cwd=ROOT,
        check=True,
    )
    # Keep the block quantizer private in the production build.
    path = tmp_path_factory.mktemp("cpu") / "expert.so"
    wrapper = """
#include "dsv41_cpu.cc"
extern "C" void test_qdq(const uint16_t *x, uint16_t *y, int n) {
    for (int k = 0; k < n; k += 32) quantize(x + k, y + k);
}
"""
    subprocess.run(
        [
            "g++",
            "-std=c++20",
            "-O3",
            "-march=native",
            "-fPIC",
            "-ffp-contract=off",
            "-fopenmp",
            "-shared",
            "-Icsrc",
            "-x",
            "c++",
            "-",
            "-o",
            str(path),
        ],
        input=wrapper,
        cwd=ROOT,
        check=True,
        text=True,
    )
    lib = ct.CDLL(str(path))
    lib.test_qdq.argtypes = [ct.c_void_p, ct.c_void_p, ct.c_int]
    lib.test_qdq.restype = None
    lib.dsv41_cpu_expert.argtypes = [ct.c_void_p] * 3 + [
        ct.c_float,
        ct.c_void_p,
        ct.c_int,
        ct.c_int,
        ct.c_int,
    ]
    lib.dsv41_cpu_expert.restype = None
    lib.dsv41_cpu_striped_expert.argtypes = lib.dsv41_cpu_expert.argtypes
    lib.dsv41_cpu_striped_expert.restype = None
    with pytest.MonkeyPatch.context() as patch:
        patch.syspath_prepend(str(ROOT))
        yield lib


def test_qdq_rounding(cpu):
    from verifier.m6_reference import _a8

    # Lock the group peak at and immediately above the 448 scale boundary.
    # Enumerate BF16 mantissas, signed zeros and E4M3 subnormal tie cases.
    values = torch.arange(0x4400).to(torch.int16).view(torch.bfloat16)
    values = torch.cat((values, -values)).view(-1, 32)
    blocks = []
    for anchor in (448, 450):
        for offset in (0, 1):
            block = values.clamp(-anchor, anchor).roll(offset, 1)
            block[:, 0] = anchor
            blocks.append(block)
    x = torch.cat(blocks + [values * 2.0**-24, values * 16])
    y = torch.empty_like(x)
    cpu.test_qdq(x.data_ptr(), y.data_ptr(), x.numel())
    expected = _a8(x).to(torch.bfloat16)
    assert torch.equal(y.view(torch.int16), expected.view(torch.int16))


def check_expert(cpu, ref, layer, idx, x, coeff):
    prefix = f"layers.{layer}.ffn.experts.{idx}."

    def bundle(kind):
        return torch.cat(
            [
                ref.w[f"{prefix}w{j}.{kind}"].view(torch.uint8).flatten()
                for j in (1, 2, 3)
            ]
        )

    weights, scales = bundle("weight"), bundle("scale")
    h, i = ref.cfg["hidden_size"], ref.cfg["moe_intermediate_size"]
    expected = ref._expert(prefix, x, coeff)
    # Store retains a SIMD16 stripe per K block in the host bank too.
    # Test both asymmetric projections without relying on the C++ packer.
    striped = torch.cat(
        [
            plane.view(-1, 16, k // 32, 16).transpose(1, 2).reshape(-1)
            for plane, k in zip(weights.chunk(3), (h, i, h), strict=True)
        ]
    )
    previous = None
    for threads in (1, 4, 12):
        buf = torch.full((h + 2,), 17, dtype=torch.bfloat16)
        y = buf[1:-1].view(1, h)  # unaligned, with guard values
        cpu.dsv41_cpu_expert(
            weights.data_ptr(),
            scales.data_ptr(),
            x.data_ptr(),
            coeff.item(),
            y.data_ptr(),
            h,
            i,
            threads,
        )
        assert buf[0] == buf[-1] == 17
        if previous is not None:
            assert torch.equal(y.view(torch.int16), previous.view(torch.int16))
        previous = y
        cached = torch.full_like(buf, 17)
        cpu.dsv41_cpu_striped_expert(
            striped.data_ptr(),
            scales.data_ptr(),
            x.data_ptr(),
            coeff.item(),
            cached[1:-1].data_ptr(),
            h,
            i,
            threads,
        )
        assert torch.equal(cached.view(torch.int16), buf.view(torch.int16))
    assert torch.isfinite(y).all()
    if not torch.count_nonzero(expected):
        assert not torch.count_nonzero(y)
        return
    rel_l2 = (y.float() - expected.float()).norm() / expected.float().norm()
    cos = torch.nn.functional.cosine_similarity(y.float(), expected.float())
    assert rel_l2 <= 0.01 and cos >= 0.999, (layer, idx, rel_l2.item(), cos.item())


def test_mini_experts(cpu):
    from verifier.m6_fixture import fixture
    from verifier.m6_reference import Reference

    seed = secrets.randbits(31)
    print("CPU expert fixture seed", seed)
    g = torch.Generator().manual_seed(seed)
    cfg, weights, _ = fixture(seed)
    ref = Reference(cfg, weights)
    for layer in range(ref.cfg["num_hidden_layers"]):
        for idx, scale, coeff in (
            (0, 0, 0.25),
            (1, 1, 0),
            (13, 1, 0.25),
            (139, 64, 0.37),
            (383, 0.01, 0.14),
        ):
            x = torch.randn((1, ref.cfg["hidden_size"]), generator=g)
            check_expert(
                cpu, ref, layer, idx, (x * scale).bfloat16(), torch.tensor([coeff])
            )


@pytest.mark.skipif(
    not (MODEL / "model.safetensors.index.json").exists(),
    reason="real V4.1-Flash checkpoint unavailable",
)
def test_checkpoint_experts(cpu):
    from verifier.m6_reference import Reference

    seed = secrets.randbits(31)
    print("CPU expert real seed", seed)
    g = torch.Generator().manual_seed(seed)
    ref = Reference.load(MODEL)
    for layer in (0, 1, 14, 39):
        for idx in (14, 241):
            x = torch.randn((1, ref.cfg["hidden_size"]), generator=g)
            coeff = torch.rand(1, generator=g) * 0.25 + 0.12
            check_expert(cpu, ref, layer, idx, (x * 0.02).bfloat16(), coeff)
