"""Xe2 MXFP8 byte mapping, exact unpack and grouped/serial equivalence."""
import secrets

import pytest
import torch

from mxfp4_infer.mxfp8 import Packed8, gemm_w8a16, repack_mxfp8


def reference(raw, scales):
    n, k = raw.shape
    factor = torch.exp2(scales.float() - 127)
    return (raw.float().view(n, k // 32, 32) * factor[..., None]).reshape(n, k)


def test_every_finite_e4m3fn():
    codes = torch.arange(256, dtype=torch.uint8)
    codes[(codes & 127) == 127] = 0  # rejected NaN encodings
    raw = codes.repeat(32, 1).view(torch.float8_e4m3fn)
    scales = torch.tensor([10, 109, 119, 127, 128, 246, 111, 112],
                          dtype=torch.uint8).repeat(32, 1)
    # Rotate the extreme exponents across the full code table.
    for j in range(8):
        s = scales.roll(j, 1)
        packed = repack_mxfp8(raw, s)
        assert torch.equal(packed.scales.cpu().transpose(1, 2).reshape_as(s), s)
        restored = packed.words.cpu().view(2, 8, 16, 8, 2, 2).permute(0, 2, 1, 3, 5, 4)
        assert torch.equal(restored.reshape_as(raw), raw.view(torch.uint8))
        eye = torch.eye(256, dtype=torch.bfloat16).to("xpu")
        got = gemm_w8a16(eye, packed)
        torch.testing.assert_close(got.cpu().float(), reference(raw, s).T, rtol=0, atol=0)


@pytest.mark.parametrize("n,k", [(5120, 2048), (2048, 4096)])
def test_projection(n, k):
    seed = secrets.randbits(31)
    print("MXFP8 projection seed", seed)
    g = torch.Generator().manual_seed(seed)
    x = torch.randn((128, k), dtype=torch.bfloat16, generator=g)
    # Include both normal-only and mixed subnormal/different-sign subgroups.
    raw = torch.randint(8, 127, (n, k), generator=g, dtype=torch.uint8)
    raw[:32] = raw[:32] % 8
    raw |= torch.randint(2, (n, k), generator=g, dtype=torch.uint8) << 7
    raw = raw.view(torch.float8_e4m3fn)
    s = torch.randint(109, 120, (n, k // 32), generator=g, dtype=torch.uint8)
    packed = repack_mxfp8(raw, s)
    ref = (x.float() @ reference(raw, s).T).bfloat16().float()
    device_x = x.to("xpu")
    serial = torch.cat([gemm_w8a16(row[None], packed) for row in device_x[:16]])
    for m in [*range(1, 17), 17, 128]:
        out = gemm_w8a16(device_x[:m][None], packed)
        assert out.shape == (1, m, n) and out.dtype == torch.bfloat16
        if m <= 16:
            assert torch.equal(out[0], serial[:m])
        delta = (out[0].cpu().float() - ref[:m]).norm() / ref[:m].norm()
        assert delta.item() < .001


def test_reject_invalid_input():
    raw = torch.zeros((16, 32), dtype=torch.uint8)
    s = torch.full((16, 1), 127, dtype=torch.uint8)
    with pytest.raises(ValueError):
        repack_mxfp8(raw, s)
    w = raw.view(torch.float8_e4m3fn)
    for code in (0, 9, 247, 255):
        with pytest.raises(ValueError):
            repack_mxfp8(w, torch.full_like(s, code))
    for code in (127, 255):
        raw[1, 1] = code
        with pytest.raises(ValueError):
            repack_mxfp8(w, s)
    raw.zero_()
    p = repack_mxfp8(w, s)
    x = torch.ones((1, 32), dtype=torch.bfloat16, device="xpu")
    with pytest.raises(ValueError):
        gemm_w8a16(x.float(), p)
    with pytest.raises(ValueError):
        gemm_w8a16(x, Packed8(p.words, p.scales[:, :, :-1]))
    with pytest.raises(ValueError):
        gemm_w8a16(x[:, 1:], p)
