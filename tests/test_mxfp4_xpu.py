"""Integration tests for the merged dispatcher. Run on the B70 after building."""
import pytest
import torch
import mxfp4_xpu as mx
from verifier.mxfp4_verifier import gemm_mxfp4_ref


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.int8])
@pytest.mark.parametrize("m,n,k", [(1, 16, 32), (8, 48, 96), (16, 80, 512),
                                    (17, 112, 544), (50, 32, 224), (97, 96, 256),
                                    (129, 48, 320), (512, 4096, 96), (513, 4096, 96)])
def test_current_stream_and_dispatch(m, n, k, dtype):
    torch.manual_seed(2718 + m)
    with torch.xpu.stream(torch.xpu.Stream()):
        q = torch.randint(0, 256, (n, k // 2), device="xpu", dtype=torch.uint8)
        s = torch.randint(115, 132, (n, k // 32), device="xpu", dtype=torch.uint8)
        if dtype == torch.int8:
            a = torch.randint(-128, 128, (m, k), device="xpu", dtype=dtype)
        else:
            a = torch.randn((m, k), device="xpu", dtype=dtype)
        packed = mx.repack_mxfp4(q, s)
        assert sum(t.nbytes for t in packed) == n * (k // 2 + k // 32)
        expected = gemm_mxfp4_ref(a.float() if dtype == torch.int8 else a, q, s)
        q.fill_(0x88)
        s.fill_(127)
        y = mx.gemm(a, packed)
        z = mx.gemm(a, mx.repack_mxfp4(q, s))
        torch.xpu.synchronize()
        assert y.data_ptr() != z.data_ptr() and torch.count_nonzero(z).item() == 0
        assert torch.isfinite(y).all()
        torch.testing.assert_close(y, expected, rtol=2e-2, atol=2e-2)
        assert torch.linalg.norm(y.float() - expected.float()) <= 1e-3 * torch.linalg.norm(expected.float())


def test_scale_bytes_and_both_zeros():
    q = torch.full((256, 16), 0x80, device="xpu", dtype=torch.uint8)
    s = torch.arange(256, device="xpu").byte().view(256, 1)
    words, scales = mx.repack_mxfp4_xpu(q, s)
    assert torch.equal(scales.flatten(), s.flatten())
    assert (words.view(-1, 4)[:, :2] == 0).all()
    assert (words.view(-1, 4)[:, 2:] == 0x88).all()


def test_input_contract():
    q = torch.zeros((16, 16), device="xpu", dtype=torch.uint8)
    s = torch.full((16, 1), 127, device="xpu", dtype=torch.uint8)
    for bad_w, bad_s in ((q[:-1], s[:-1]), (q[:, :-1], s), (q, s.repeat(1, 2)), (q.cpu(), s)):
        with pytest.raises(ValueError):
            mx.repack_mxfp4(bad_w, bad_s)
    with pytest.raises(TypeError):
        mx.repack_mxfp4(q.float(), s)
    p = mx.repack_mxfp4(q, s)
    with pytest.raises(RuntimeError):
        mx.gemm_w4a16(torch.zeros(1, 64, dtype=torch.bfloat16, device="xpu"), p)
    with pytest.raises(RuntimeError):
        mx.gemm_w4a8(torch.zeros(1, 32, dtype=torch.bfloat16, device="xpu"), p)


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.int8])
def test_each_position_and_code(dtype):
    # One-hot rows isolate each K position, including the two nibbles of a
    # byte, across three panels. No rounding is needed for these values.
    k = 96
    q = torch.arange(256, device="xpu").byte().view(256, 1).expand(-1, k // 2)
    s = torch.tensor([126, 127, 128], device="xpu", dtype=torch.uint8).expand(256, -1)
    values = torch.tensor([0, 0.5, 1, 1.5, 2, 3, 4, 6], device="xpu")
    codes = torch.arange(256, device="xpu")
    expected = torch.empty((k, 256), device="xpu")
    for offset in (0, 1):
        nibble = (codes >> (offset * 4)) & 15
        expected[offset::2] = values[nibble & 7] * (1 - 2 * (nibble >> 3))
    expected[:32] *= 0.5
    expected[64:] *= 2
    a = torch.eye(k, device="xpu").to(dtype)
    p = mx.repack_mxfp4(q, s)
    for rows in (1, 8, 16, k):
        got = mx.gemm(a[:rows], p)
        torch.xpu.synchronize()
        torch.testing.assert_close(got.float(), expected[:rows], rtol=0, atol=0)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("m", [1, 16, 17, 64, 513])
def test_out(m, dtype):
    n = 4096 if m == 513 else 96
    with torch.xpu.stream(torch.xpu.Stream()):
        q = torch.randint(256, (n, 48), dtype=torch.uint8, device="xpu")
        s = torch.full((n, 3), 124, dtype=torch.uint8, device="xpu")
        p = mx.repack_mxfp4(q, s)
        a = torch.randn((m, 96), dtype=dtype, device="xpu")
        out = torch.full((m, n), float("nan"), device="xpu", dtype=dtype)
        ptr = out.data_ptr()
        version = out._version
        for _ in range(2):
            ref = mx.gemm_w4a16(a, p)
            assert mx.gemm_w4a16(a, p, out=out) is out
            torch.xpu.synchronize()
            torch.testing.assert_close(out, ref, rtol=0, atol=0)
            a.neg_()
        assert out._version == version + 2 and out.data_ptr() == ptr
        noncontig = torch.empty((m, 2 * n), device="xpu", dtype=dtype)[:, ::2]
        for bad in (out.float(), out.cpu(), out[:, :-1], noncontig, a):
            with pytest.raises(RuntimeError):
                mx.gemm_w4a16(a, p, out=bad)
        if m == 1:
            for raw in p:
                with pytest.raises(RuntimeError, match="overlap"):
                    mx.gemm_w4a16(a, p, out=raw.view(dtype).flatten()[:n].view(1, n))
