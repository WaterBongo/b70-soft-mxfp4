"""Resident top-8 MoE with live XPU expert IDs and no per-token host routing."""
import torch
from . import _dynamic


@torch.no_grad()
def resident(x, ids, coeff, bank, *, match_decode=False):
    """Return FP32 routed activations. Out-of-range IDs yield a NaN token row.

    match_decode preserves single-token split-K order for speculative chunks.
    x is contiguous BF16/FP16 [B,H], ids int64 [B,8], coeff FP32 [B,8].
    All tensors, including the packed experts, must be on the same XPU.
    Order and retain inputs until the current XPU stream has consumed them.
    """
    e, h, inter, gate, down = bank
    if x.ndim != 2:
        raise ValueError("expected [batch, hidden]")
    b = x.shape[0]
    if not (1 <= b <= 1024 and 1 <= e <= 1024 and h > 0 and inter > 0
            and h % 32 == inter % 32 == 0 and x.shape == (b, h)
            and x.dtype in (torch.bfloat16, torch.float16)
            and x.device.type == "xpu" and x.data_ptr() % 64 == 0
            and ids.shape == coeff.shape == (b, 8) and ids.dtype == torch.int64
            and coeff.dtype == torch.float32 and 8*b*max(h, inter) < 2**31):
        raise ValueError("invalid top-8 XPU route, precision, alignment or dimensions")
    for (w, s), width, k in ((gate, 2*inter, h), (down, h, inter)):
        if (w.dtype != torch.uint8 or s.dtype != torch.uint8 or w.data_ptr() % 16
                or w.shape != (e*width//16, k//32, 16, 16) or s.shape != w.shape[:-1]):
            raise ValueError("invalid packed expert bank")
    if any(t.device != x.device or not t.is_contiguous() or t.is_neg()
           for t in (x, ids, coeff, *gate, *down)):
        raise ValueError("expected contiguous tensors with materialized signs on one XPU")

    rows = b * 8
    tile = 1 if b == 1 else 8 if b <= 8 else 16
    # Each active expert needs one tile. Every additional tile for the
    # same expert requires at least 'tile' further assignments.
    active = min(rows, e)
    cap = active + (rows - active) // tile
    meta = x.new_empty((1 + 3*cap + rows,), dtype=torch.int32)
    a = x if b == 1 else x.new_empty((rows, h))
    z = x.new_empty((rows, inter))
    d = x.new_empty((rows, h), dtype=torch.float32)
    y = x.new_empty((b, h), dtype=torch.float32)
    queue = torch.xpu.current_stream(x.device).sycl_queue
    _dynamic.run(queue, *(t.data_ptr() for t in (x, ids, coeff, *gate, *down, meta, a, z, d, y)),
                 b, e, h, inter, cap, tile, x.dtype == torch.bfloat16, match_decode)
    return y
