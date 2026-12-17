"""Compare the streaming CPU bank with the reference XPU byte layout."""
import pytest
import torch

import mxfp4_xpu as mx
from mxfp4_moe.routed import pack_experts
from mxfp4_offload.packing import pack_host_bank


def _matrix(e, n, k, rng):
    return tuple(torch.randint(256, (e, n, k // div), generator=rng,
                               device="cpu", dtype=torch.uint8) for div in (2, 32))


@pytest.mark.parametrize("e,h,i", [(1, 32, 32), (5, 320, 160), (2, 2048, 512), (1, 4096, 1536)])
def test_host_bank_matches_xpu(e, h, i):
    rng = torch.Generator().manual_seed(h + i)
    raw = (*_matrix(e, 2 * i, h, rng), *_matrix(e, h, i, rng))
    # Preserve every E8M0 byte including 0 and 255, and both E2M1 zeros.
    for t in raw:
        if t.numel() >= 256:
            t.view(-1)[:256].copy_(torch.arange(256, dtype=torch.uint8))

    def stream():
        # A reader can present strided views and recycle the same buffers.
        buf = [torch.empty_like(t[0].T, memory_format=torch.contiguous_format).T for t in raw]
        for j in range(e):
            for tmp, t in zip(buf, raw):
                tmp.copy_(t[j])
            yield (buf[0], buf[1]), (buf[2], buf[3])
            for tmp in buf:
                tmp.zero_()

    host = pack_host_bank(stream(), e, h, i)
    assert host.dtype == torch.uint8 and host.device.type == "cpu"
    assert host.shape == (e, 3 * h * i * 17 // 32)
    assert host.is_pinned() and host.is_contiguous()
    with torch.xpu.stream(torch.xpu.Stream()):
        q1, s1, q2, s2 = (t.to("xpu") for t in raw)
        resident = pack_experts((q1, s1), (q2, s2))
        first = (*mx.repack_mxfp4(q1[0], s1[0]), *mx.repack_mxfp4(q2[0], s2[0]))
        torch.xpu.synchronize()
        offset = 0
        for part, single in zip((*resident.gate_up, *resident.down), first):
            expected = part.view(e, -1).cpu()
            end = offset + expected.size(1)
            assert torch.equal(host[:, offset:end], expected)
            assert torch.equal(host[0, offset:end], single.flatten().cpu())
            offset = end
        assert offset == host.size(1)


def test_host_bank_rejects_incomplete_or_wrong_input():
    rng = torch.Generator().manual_seed(71)
    q, s = (t[0] for t in _matrix(1, 64, 32, rng))
    down = tuple(t[0] for t in _matrix(1, 32, 32, rng))
    item = ((q, s), down)
    for wrong in (iter([]), iter([item, item]), [((q[:-1], s), down)],
                  [((q, s[:0]), down)], [((q, s), (down[0][:, :-1], down[1]))]):
        with pytest.raises(ValueError):
            pack_host_bank(wrong, 1, 32, 32)
    with pytest.raises(TypeError):
        pack_host_bank([((q, s.float()), down)], 1, 32, 32)
    with pytest.raises(ValueError):
        pack_host_bank([((q.to("xpu"), s), down)], 1, 32, 32)
    with pytest.raises(ValueError):
        pack_host_bank([item], 1, 32, 17)
