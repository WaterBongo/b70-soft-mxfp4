"""Check that the captured native plan follows stream, allocation and KV state."""
import secrets

import pytest
import torch

from mxfp4_infer.__main__ import DEFAULT_MODEL
from mxfp4_infer.speed import SpeedModel


@pytest.mark.skipif(not (DEFAULT_MODEL / "config.json").is_file(), reason="requires B70 checkpoint")
@torch.inference_mode()
def test_speed_rebind_and_batch_identity():
    seed = secrets.randbits(31)
    torch.manual_seed(seed)
    print("native KV seed", seed)
    m = SpeedModel(DEFAULT_MODEL)
    m.allocate(1, 65)
    x = torch.randint(1, 150000, (1, 9), device=m.device)
    with torch.xpu.stream(torch.xpu.Stream()), pytest.raises(RuntimeError):
        m.predict(x)
    with torch.autocast("xpu", dtype=torch.bfloat16), pytest.raises(ValueError):
        m.predict(x)
    for bad in (x.int(), x.cpu(), x[:, :0], x.expand(2, -1), x.repeat(1, 2)):
        with pytest.raises(ValueError):
            m.predict(bad)
    assert m.position == 0
    first = m.predict(x)
    saved = first.clone()
    m.rewind(0)
    assert torch.equal(m.forward(x, all_logits=True).argmax(-1), first)
    plan = m.native
    m.allocate(1, 65)
    with pytest.raises(RuntimeError, match="expired"):
        plan.forward(x)
    m.allocate(8, 65)
    histories = torch.randint(1, 150000, (8, 64), device=m.device)
    tail = x[:, :1].expand(8, -1).contiguous()
    outputs = []
    for ids in (histories, histories.flip(0)):
        m.reset()
        m.forward(ids)
        scores = m.forward(tail)
        m.rewind(64)
        assert torch.equal(m.predict(tail), scores.argmax(-1, keepdim=True))
        outputs.append(scores.cpu())
        with pytest.raises(ValueError):
            m.predict(tail)
        assert m.position == 65 and torch.equal(first, saved)
    # Independent cache rows must follow the prompt permutation. Use a distance
    # check because grouped prefill can choose a different reduction order.
    assert torch.isfinite(outputs[0]).all() and torch.isfinite(outputs[1]).all()
    distances = torch.cdist(outputs[0], outputs[1].flip(0))
    assert torch.equal(distances.argmin(1), torch.arange(8))
