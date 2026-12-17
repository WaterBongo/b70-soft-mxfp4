"""Check prefix commitment separately from the end-to-end token verifier."""
from types import SimpleNamespace
import secrets

import pytest
import torch

from mxfp4_infer.__main__ import DEFAULT_MODEL
from mxfp4_infer.model import Model
from mxfp4_infer.speculate import decode, Lookup


class Toy:
    """A deterministic causal decoder whose output depends on its KV history."""
    device = torch.device("cpu")
    layers = [SimpleNamespace(fused=True, engine=None)]

    def __init__(self, prompt, limit):
        self.cache = prompt.copy()
        self.position = len(prompt)
        self.capacity = self.position + limit
        self.calls = []
        self.discarded = []

    def _check_stream(self):
        pass

    def rewind(self, pos):
        assert 0 <= pos < self.position
        self.discarded.append(self.position-pos)
        self.position = pos

    def forward(self, x, *, all_logits=False):
        assert self.position + x.shape[1] <= self.capacity
        self.calls.append(x.shape[1])
        y = []
        for token in x[0].tolist():
            self.cache[self.position:self.position+1] = [token]
            self.position += 1
            y.append((token+1) % 5 if self.position % 11 else sum(self.cache[:self.position]) % 5)
        scores = torch.nn.functional.one_hot(torch.tensor([y]), 5).float()
        return scores if all_logits else scores[:, -1]


@pytest.mark.parametrize("k", [4, 8])
@pytest.mark.parametrize("limit,stops", [(0, ()), (1, ()), (64, ()), (7, (3,)), (9, (0,))])
def test_rejection_and_eos(k, limit, stops):
    prompt = list(range(5))*4
    target = Toy(prompt, limit)
    ref = Toy(prompt, limit)
    first = torch.tensor([[0]])
    pending = first
    expected, streamed = [], []
    for _ in range(limit):
        if pending.item() in stops:
            break
        pending = ref.forward(pending).argmax(-1, keepdim=True)
        expected.append(pending.item())
    ids, log = decode(target, prompt, first, limit, k, stops=stops, on_tokens=streamed.extend)
    assert ids.tolist() == [expected] and streamed == expected
    assert target.position == ref.position
    assert target.cache[:target.position] == ref.cache
    assert len(target.calls) == len(log)
    if limit == 64:
        assert target.discarded and max(target.calls) > 1
        assert sum(row["accepted"] for row in log) > 0


def test_lookup():
    lookup = Lookup([1, 2, 3, 4, 5, 1, 2])
    assert lookup.draft(2) == [3, 4]
    lookup.extend([6, 7])
    assert lookup.draft(4) == []


@pytest.mark.skipif(not (DEFAULT_MODEL / "config.json").is_file(), reason="requires B70 checkpoint")
@torch.inference_mode()
def test_live_grouped_prefix():
    seed = secrets.randbits(31)
    print("layer prefix seed", seed)
    torch.manual_seed(seed)
    model = Model(DEFAULT_MODEL)
    model.allocate(1, 512)
    token = torch.zeros((1, 1), device=model.device, dtype=torch.long)
    with torch.xpu.stream(torch.xpu.Stream()), pytest.raises(RuntimeError):
        decode(model, [], token, 0, 4)
    for n, start in zip(range(2, 10), (31, 64, 127, 128, 129, 250, 255, 287), strict=True):
        model.reset()
        x = torch.randint(1, 150000, (1, start+n), device=model.device)
        model.forward(x[:, :start])
        grouped = []
        y = model.forward(x[:, start:], grouped, all_logits=True)
        model.rewind(start)
        for i in range(n):
            traces = []
            z = model.forward(x[:, start+i:start+i+1], traces)
            assert len(traces) == len(grouped) == 48
            torch.testing.assert_close(torch.cat(traces), torch.cat(grouped)[:, i:i+1], rtol=0, atol=0)
            torch.testing.assert_close(z, y[:, i], rtol=0, atol=0)
        with pytest.raises(ValueError):
            model.rewind(model.position + 1)
        with pytest.raises(ValueError):
            model.rewind(-1)
        print("identical at all layers and head", n, start)
