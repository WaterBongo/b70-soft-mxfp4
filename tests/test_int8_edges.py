"""Native INT8 DPAS checks with independent E8M0 endpoint expectations."""
import math

import pytest
import torch

import mxfp4_xpu as mx


def _check(a, q, sc, expected):
    packed = mx.repack_mxfp4(q.to("xpu"), sc.to("xpu"))
    y = mx.gemm_w4a8(a.contiguous().to("xpu"), packed)
    torch.xpu.synchronize()
    assert y.dtype == torch.float32 and y.device.type == "xpu"
    # Zero tolerance distinguishes subnormals from flushed zeros. The FP64
    # reference rounds once to FP32, including the sign of any overflow.
    torch.testing.assert_close(y.cpu(), expected.float(), rtol=0, atol=0, equal_nan=True)


def _scales(codes):
    # The locked verifier's bit shift is defined only for codes 1 through 254.
    return torch.tensor([math.ldexp(1.0, e - 127) if e != 255 else math.nan
                         for e in codes], dtype=torch.float64)


@pytest.mark.parametrize("m", [1, 32, 33, 65, 1024])
def test_int8_all_e8m0_codes(m):
    # N=2048, M=1024 reaches exactly 2048 tiles (the 128-GRF large path).
    # Smaller cases exercise the 16-stripe, 4-stripe and 256-GRF kernels.
    # With one nonzero activation and weight 0.5, e=0,1,2 must give
    # 2^-128, 2^-127 and 2^-126. Even at e=254 each weight fits in FP32.
    codes = list(range(256))
    packed_bytes = [0x11, 0x99, 0x22, 0xAA, 0x33, 0xBB, 0x00, 0x88]
    values = torch.tensor([0.5, -0.5, 1, -1, 1.5, -1.5, 0.0, -0.0], dtype=torch.float64)
    q = torch.tensor(packed_bytes, dtype=torch.uint8).repeat_interleave(256)
    q = q[:, None].expand(-1, 16).contiguous()
    sc = torch.tensor(codes, dtype=torch.uint8).repeat(len(values)).view(-1, 1)

    samples = torch.tensor([1, -1, -128, 127, 0, 2, -2], dtype=torch.int8)
    a = torch.zeros((m, 32), dtype=torch.int8)
    a[:, 0] = samples[torch.arange(m) % len(samples)]
    w = (values[:, None] * _scales(codes)).flatten()
    expected = a[:, :1].double() * w
    _check(a, q, sc, expected)


@pytest.mark.parametrize("m", [32, 64, 129])
def test_int8_signed_extrema_last_block(m):
    # Cross a 16-stripe boundary. Keep only the final block nonzero, so the
    # maximum doubled dot (32 * 128 * 12) and its scale are exact in isolation.
    # With magnitude 6 and full-range INT8, e=240 is finite and e=241 overflows.
    codes = [0, 1, 2, 115, 126, 127, 128, 131, 239, 240, 241, 246, 247, 251, 252, 255]
    groups = 17
    q = torch.full((32, groups * 16), 0x88, dtype=torch.uint8)
    q[:16, -16:] = 0x77
    q[16:, -16:] = 0xFF
    sc = torch.full((32, groups), 127, dtype=torch.uint8)
    sc[:, -1] = torch.tensor(codes, dtype=torch.uint8).repeat(2)
    a = torch.full((m, groups * 32), -128, dtype=torch.int8)
    a[1::2] = 127

    scales = _scales(codes)
    expected = a[:, :1].double() * (32 * 6) * torch.cat((scales, -scales))
    _check(a, q, sc, expected)
