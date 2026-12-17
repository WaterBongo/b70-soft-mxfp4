"""Causal GQA against a float reference and bitwise single-query replay."""
import secrets

import pytest
import torch

from mxfp4_infer import _native


def attend(q, k, v, pos, scratch):
    b, _, s, _ = q.shape
    out = q.new_empty((b, s, 32, 128))
    _native._gqa(torch.xpu.current_stream().sycl_queue, q.data_ptr(), k.data_ptr(),
                 v.data_ptr(), out.data_ptr(), scratch.data_ptr(), b, s, pos, k.size(2))
    return out


@pytest.mark.parametrize("b,s,pos", [
    (1, 1, 0), (1, 2, 1), (1, 3, 6), (1, 4, 31), (1, 5, 126),
    (1, 6, 255), (1, 7, 510), (1, 8, 2048), (1, 9, 2553),
    (8, 1, 0), (8, 1, 127), (8, 1, 128), (16, 1, 512), (16, 1, 2561),
])
def test_gqa_prefix(b, s, pos):
    seed = secrets.randbits(31)
    print("GQA prefix seed", seed, b, s, pos)
    g = torch.Generator().manual_seed(seed)
    q = torch.randn((b, 32, s, 128), generator=g, dtype=torch.bfloat16)
    k, v = torch.randn((2, b, 4, pos+s+13, 128), generator=g, dtype=torch.bfloat16)
    k[:, :, pos+s:] = v[:, :, pos+s:] = float("nan")
    x, keys, values = (a.to("xpu") for a in (q, k, v))
    scratch = torch.empty((b*s, 32, 16, 130), device="xpu", dtype=torch.float32)
    got = attend(x, keys, values, pos, scratch)
    for t in range(s):
        live = pos + t + 1
        query = q[:, :, t].reshape(b, 4, 8, 128).float()
        scores = query @ k[:, :, :live].float().transpose(-1, -2)
        expected = (scores / 128**0.5).softmax(-1) @ v[:, :, :live].float()
        torch.testing.assert_close(got[:, t].cpu().float(), expected.view(b, 32, 128),
                                   rtol=0.004, atol=0.00001)
        if s > 1:
            single = attend(x[:, :, t:t+1].contiguous(), keys, values, pos+t, scratch)
            assert torch.equal(single[:, 0], got[:, t])
