"""Targeted native projection and routing checks on the prepared B70."""
import secrets

import pytest
import torch
import torch.nn.functional as F

from mxfp4_infer import _native
from mxfp4_infer.native import head, pack_head, H, V


def reseed():
    seed = secrets.randbits(31)
    print("native seed", seed)
    torch.manual_seed(seed)


@torch.inference_mode()
def test_bf16_head():
    reseed()
    w = torch.randn(V, H, dtype=torch.bfloat16, device="xpu")
    packed = pack_head(w)
    assert torch.equal(w, packed.transpose(1, 2).reshape(V, H))
    x = torch.randn(17, H, dtype=w.dtype, device=w.device)
    reference = F.linear(x.float(), w.float())
    expected = head(x, packed)
    assert F.cosine_similarity(expected.float(), reference).min() > 0.99999
    for n in (1, 2, 4, 8, 9, 16):
        assert torch.equal(head(x[:n], packed), expected[:n])
    with pytest.raises(ValueError):
        head(x[:, :-1], packed)
    with pytest.raises(ValueError):
        head(x, w)


@torch.inference_mode()
def test_router_selection():
    reseed()
    w = torch.randn(128, H, dtype=torch.bfloat16, device="xpu") / H**0.5
    x = torch.randn(16, H, dtype=w.dtype, device=w.device)
    x[0].zero_()  # Include a tie spanning all expert IDs.
    scores = x.new_empty((16, 128))
    ids = x.new_empty((16, 8), dtype=torch.long)
    prob = x.new_empty((16, 8), dtype=torch.float32)
    _native._route(torch.xpu.current_stream().sycl_queue,
                   *(t.data_ptr() for t in (x, w, scores, ids, prob)), 16)
    torch.testing.assert_close(scores.float(), F.linear(x.float(), w.float()), atol=1e-4, rtol=.004)
    expected = scores.cpu().float().argsort(dim=-1, descending=True, stable=True)[:, :8]
    assert torch.equal(ids.cpu(), expected)
    top = scores.cpu().float().gather(1, expected)
    torch.testing.assert_close(prob.cpu(), top.softmax(-1).bfloat16().float(), atol=1e-6, rtol=.008)
