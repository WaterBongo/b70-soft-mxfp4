"""Independent end-to-end tests for the selected M2-A implementation."""
import pytest
import torch
from torch.nn import functional as F

from mxfp4_moe import prepare
from mxfp4_moe.routed import Route, pack_experts
from verifier.mxfp4_verifier import dequant_mxfp4_fp32


def matrix(e, n, k):
    return (torch.randint(256, (e, n, k//2), device="xpu", dtype=torch.uint8),
            torch.randint(116, 122, (e, n, k//32), device="xpu", dtype=torch.uint8))


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("batch", [1, 7, 17, 65])
def test_routed(dtype, batch):
    torch.manual_seed(731 + batch)
    with torch.xpu.stream(torch.xpu.Stream()):
        e, h, i = 7, 192, 96
        gu, down = matrix(e, 2*i, h), matrix(e, h, i)
        bank = pack_experts(gu, down)
        assert sum(t.nbytes for p in bank[3:] for t in p) == e*3*h*i*17//32
        # Noncontiguous IDs, one expert used by every token, several empty.
        ids = torch.randint(0, 4, (3, batch)).T
        ids[:, 0] = 6
        route = Route(ids, e, "xpu")
        x = torch.randn((batch, h), dtype=dtype, device="xpu")
        c = torch.randn((batch, 3), device="xpu").softmax(1)
        ref = torch.zeros_like(x, dtype=torch.float32)
        for j in range(e):
            token, slot = (ids == j).nonzero(as_tuple=True)
            if not len(token):
                continue
            first, second = (dequant_mxfp4_fp32(q[j], s[j]) for q, s in (gu, down))
            g, u = (x[token].float() @ first.T).chunk(2, dim=1)
            z = (F.silu(g) * u).to(dtype)
            ref.index_add_(0, token.to(x.device), (z.float() @ second.T) * c[token, slot, None])
        y = route(x, bank, c)
        torch.xpu.synchronize()
        torch.testing.assert_close(y, ref, rtol=0.02, atol=0.02)
        assert (y-ref).norm() <= 1e-3 * ref.norm()
        # The packed buffer is mutable. A pointer-only cache would return stale data.
        bank.gate_up.words.fill_(0x88)
        assert torch.count_nonzero(route(x, bank, c)).item() == 0
        assert torch.count_nonzero(y).item() > 0


def test_empty_and_invalid_routes():
    bank = pack_experts(matrix(4, 64, 64), matrix(4, 64, 32))
    x = torch.empty((0, 64), device="xpu", dtype=torch.float16)
    route = Route(torch.empty((0, 2), dtype=torch.long), 4, x.device)
    assert route(x, bank, x[:, :2]).shape == (0, 64)
    with pytest.raises(ValueError):
        Route(torch.tensor([[4]]), 4, x.device)
    with pytest.raises(ValueError):
        prepare([1, -1, 0, 2], x.device)
    with pytest.raises(ValueError):
        route.plan.linear(x.float(), bank.gate_up)
    with torch.xpu.stream(torch.xpu.Stream()), pytest.raises(RuntimeError):
        route.plan.linear(x, bank.gate_up)
