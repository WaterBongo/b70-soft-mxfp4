"""Use real B70 streams, changing IDs and narrow staging windows."""
import pytest
import torch

from mxfp4_dynamic import resident
from mxfp4_moe.routed import pack_experts
import mxfp4_offload as offload


def banks(e, h=192, i=96):
    torch.manual_seed(993)

    def matrix(n, k):
        return (torch.randint(256, (e, n, k//2), dtype=torch.uint8),
                torch.randint(116, 121, (e, n, k//32), dtype=torch.uint8))

    gu, down = matrix(2*i, h), matrix(h, i)
    host = offload.pack_host_bank(zip(zip(*gu), zip(*down)), e, h, i)
    gpu = pack_experts(*(tuple(t.to("xpu") for t in pair) for pair in (gu, down)))
    return host, gpu


@pytest.mark.parametrize("slots,chunk", [(0, 1), (1, 2), (5, 3), (16, 4)])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_stream_changes_and_evictions(slots, chunk, dtype):
    host, gpu = banks(31)
    engine = offload.Engine(host, gpu.hidden, gpu.inter, cache_slots=slots, chunk=chunk)
    streams = [torch.xpu.Stream(), torch.xpu.Stream()]
    torch.xpu.synchronize()
    answers = []
    for j in range(6):
        with torch.xpu.stream(streams[j % 2]):
            x = torch.randn((7, gpu.hidden), device="xpu", dtype=dtype)
            c = torch.randn((7, 8), device="xpu").softmax(-1)
            ids = (torch.arange(56, device="xpu").view(7, 8) + j) % (31 if j < 4 else 5)
            expected = resident(x, ids, c, gpu)
            y = engine(x, ids, c)
            if j == 5:
                assert engine.misses == max(0, 5 - slots)
            answers.append((expected, y))
    torch.xpu.synchronize()
    for expected, y in answers:
        torch.testing.assert_close(y, expected, rtol=.02, atol=.02)
        assert (y-expected).norm() <= expected.norm() * .001


def test_failed_upload_cannot_leave_old_mapping(monkeypatch):
    host, gpu = banks(2)
    engine = offload.Engine(host, gpu.hidden, gpu.inter, cache_slots=1, chunk=1)
    x = torch.randn(1, gpu.hidden, dtype=torch.float16, device="xpu")
    c = torch.full((1, 8), .125, device="xpu")
    ids = torch.zeros((1, 8), dtype=torch.long, device="xpu")
    expected = engine(x, ids, c)
    assert engine.misses == 1

    transfer = engine._transfer

    def fail(*args):
        transfer(*args)
        raise MemoryError("injected after DMA submission")

    with monkeypatch.context() as patch:
        patch.setattr(engine, "_transfer", fail)
        with pytest.raises(MemoryError):
            engine(x, ids + 1, c)
    y = engine(x, ids, c)
    assert engine.misses == 1
    torch.testing.assert_close(y, expected, rtol=0, atol=0)
    engine.invalidate()
    host.zero_()
    assert not engine(x, ids, c).count_nonzero().item()


@pytest.mark.parametrize("batch", [1, 2, 17, 1024])
def test_invalid_ids_and_live_updates(batch):
    host, gpu = banks(17, 64, 32)
    ids = torch.arange(batch*8, device="xpu").reshape(batch, 8) % 17
    x = torch.randn(batch, 64, device="xpu", dtype=torch.bfloat16)
    c = torch.randn(batch, 8, device="xpu").softmax(-1)
    engine = offload.Engine(host, 64, 32)
    for bad in (-1, 17, 2**40):
        ids[-1, 4] = bad
        y = resident(x, ids, c, gpu)
        assert y[-1].isnan().all() and y[:-1].isfinite().all()
        with pytest.raises(ValueError):
            engine(x, ids, c)
    ids[-1, 4] = 0
    assert resident(x, ids, c, gpu).isfinite().all()
    gpu.down.words.fill_(0x88)
    assert not resident(x, ids, c, gpu).count_nonzero().item()
    with pytest.raises(ValueError):
        resident(x, ids.int(), c, gpu)
    with pytest.raises(ValueError):
        resident(x, ids, torch._neg_view(c), gpu)


@pytest.mark.parametrize("batch", [2, 8, 16])
def test_qwen_matched_routes(batch):
    # A popular expert spans tiles, while some experts see only one row.
    # The fixed 8/2 split must match independent serial projections exactly.
    _, gpu = banks(17, 2048, 768)
    x = torch.randn(batch, gpu.hidden, device="xpu", dtype=torch.bfloat16)
    ids = torch.arange(batch * 8, device="xpu").view(batch, 8) % 17
    ids[:, :2] = 0
    coeff = torch.randn(batch, 8, device="xpu").softmax(-1)
    expected = torch.cat([resident(x[j:j+1], ids[j:j+1], coeff[j:j+1], gpu)
                          for j in range(batch)])
    actual = resident(x, ids, coeff, gpu, match_decode=True)
    assert torch.isfinite(actual).all()
    assert torch.equal(actual.view(torch.int32), expected.view(torch.int32))
