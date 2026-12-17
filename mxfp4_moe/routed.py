"""Inference on precomputed routes. No expert transfers during execution."""
from typing import NamedTuple

import torch
from torch.nn import functional as F
import mxfp4_xpu as mx
from . import prepare


class Experts(NamedTuple):
    count: int
    hidden: int
    inter: int
    gate_up: mx.Packed
    down: mx.Packed


def pack_experts(gate_up, down):
    """Pack two (q, s) pairs. Q is [E,N,K/2] and S is [E,N,K/32].

    Gate occupies the first I rows of the first matrix, up the last I.
    The second projects I back to H. Expert order must match the router.
    """
    q1, s1 = gate_up
    q2, s2 = down
    if q1.ndim != 3 or q2.ndim != 3:
        raise ValueError("expected [experts, width, packed K]")
    e, h, half_i = q2.shape
    i = 2 * half_i
    if (not e or not h or not i or h % 32 or i % 32 or q1.shape != (e, 2*i, h//2)
            or s1.shape != (e, 2*i, h//32) or s2.shape != (e, h, i//32)
            or q1.device != q2.device):
        raise ValueError("incompatible gate/up and down dimensions or devices")

    def pack(q, s):
        # Limit intermediate reordering buffers for the 256-expert case.
        n, half = q.shape[1:]
        tiles = (e*n//16, half//16, 16)
        out = mx.Packed(q.new_empty((*tiles, 16)), s.new_empty(tiles))
        for start in range(0, e, 4):
            chunk = mx.repack_mxfp4(q[start:start+4].flatten(0, 1),
                                    s[start:start+4].flatten(0, 1))
            for dst, src in zip(out, chunk):
                dst[start*n//16:(start+4)*n//16].copy_(src)
        return out

    return Experts(e, h, i, pack(q1, s1), pack(q2, s2))


class Route:
    """Reusable top-k route bound to one XPU stream. Coefficients are caller supplied."""

    def __init__(self, expert_ids, num_experts, device, *, backend="auto"):
        if (expert_ids.ndim != 2 or expert_ids.dtype not in (torch.int32, torch.int64)
                or not expert_ids.shape[1] or num_experts <= 0):
            raise ValueError("expected integral [batch, top_k] expert indices")
        self.batch, self.top_k = expert_ids.shape
        # Plan creation is intentionally explicit. GPU router inputs require
        # a host synchronization to prepare the variable-size launch table.
        ids = expert_ids.to(device="cpu", dtype=torch.long).flatten()
        if ((ids < 0) | (ids >= num_experts)).any():
            raise ValueError("expert index outside the weight bank")
        order = ids.argsort(stable=True)
        counts = ids.bincount(minlength=num_experts).tolist()
        self.plan = prepare(counts, device, backend="fused" if backend == "auto" else backend)
        # Hot BF16 experts benefit from reusing each panel over up to 64 rows.
        self.bf16_plan = (prepare(counts, device, backend="bucketed")
                          if backend == "auto" and max(counts) > 16 else self.plan)
        self.gather = (order // self.top_k).to(self.plan.device)
        self.inverse = order.argsort().to(self.plan.device)

    @torch.no_grad()
    def __call__(self, x, weights, coeff):
        """Return [batch, H] in FP32. Recreate the route if the expert IDs change."""
        if (weights.count != len(self.plan.counts) or x.shape != (self.batch, weights.hidden)
                or coeff.shape != (self.batch, self.top_k) or not coeff.is_floating_point()
                or x.device != self.plan.device or coeff.device != self.plan.device):
            raise ValueError("route, experts and token tensors must agree")
        a = x.index_select(0, self.gather)
        plan = self.bf16_plan if x.dtype == torch.bfloat16 else self.plan
        if plan.fused:
            z = plan.gate(a, weights.gate_up)
        else:
            g, u = plan.linear(a, weights.gate_up).chunk(2, dim=1)
            z = (F.silu(g) * u).to(a.dtype)
        y = plan.linear(z, weights.down).index_select(0, self.inverse)
        return (y.view(self.batch, self.top_k, weights.hidden) * coeff.float().unsqueeze(-1)).sum(1)
