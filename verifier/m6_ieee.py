"""CPU V4.1 reference with single-rounding roots, without global torch patches.

Only the four methods containing FP32 tensor root operations are overridden.
Scalar math.sqrt dimensions, GEMMs and storage boundaries stay unchanged.
"""

import math
import torch
from torch.nn import functional as F

from verifier.m6_reference import BF, Reference


def sqrt32(x):
    return x.double().sqrt().float()


def rsqrt32(x):
    return (1.0 / x.double().sqrt()).float()


class IEEEReference(Reference):
    def _rms(self, x, key):
        a = x.float()
        z = rsqrt32(a.square().mean(-1, keepdim=True) + self.eps)
        return (a * z * self.w[key + ".weight"].float()).to(BF)

    def _engram(self, h, layer, ids):
        path = f"layers.{layer}.engram."
        rows = self.hash_rows(layer, ids)

        def gather(name):
            v = self.w[path + "embed." + name]
            return v.view(torch.uint8)[rows].view(v.dtype).float()

        table = gather("weight").unflatten(-1, (-1, 32)) * gather("scale").unsqueeze(-1)
        kv = self._linear(table.flatten(1).to(BF), path + "wkv").float()
        key, value = kv.split([4 * h.size(2), h.size(2)], dim=1)
        key = key.reshape_as(h)
        weight = self.w[path + "q_weight"].float() * self.w[path + "k_weight"].float()
        z = h.float()
        similarity = (z * weight * key).sum(-1)
        boost = rsqrt32(z.square().mean(-1) + self.eps) * rsqrt32(
            key.square().mean(-1) + self.eps
        )
        similarity = similarity * boost / math.sqrt(h.size(-1))
        gate = torch.copysign(
            sqrt32(similarity.abs().clamp_min(1e-6)), similarity
        ).sigmoid()
        return (z + gate[..., None] * value[:, None]).to(BF)

    def _hc(self, h, path):
        x = h.flatten(1).float()
        logits = F.linear(x, self.w[path + "fn"])
        logits *= rsqrt32(x.square().mean(-1, keepdim=True) + self.eps)
        gains = self.w[path + "scale"].repeat_interleave(torch.tensor([4, 4, 16]))
        gate, inject, matrix = (logits * gains + self.w[path + "base"]).split(
            [4, 4, 16], dim=1
        )
        eps = self.cfg["hc_eps"]
        matrix = matrix.reshape(-1, 4, 4).softmax(-1) + eps
        for step in range(self.cfg["hc_sinkhorn_iters"]):
            if step:
                matrix = matrix / (matrix.sum(2, keepdim=True) + eps)
            matrix = matrix / (matrix.sum(1, keepdim=True) + eps)
        return gate.sigmoid() + eps, 2 * inject.sigmoid(), matrix

    def _moe(self, layer, x):
        path = f"layers.{layer}.ffn."
        logits = F.linear(x.float(), self.w[path + "gate.weight"].float())
        weights = sqrt32(F.softplus(logits))
        adjusted = weights + self.w[path + "gate.bias"]
        chosen = adjusted.argsort(dim=1, descending=True, stable=True)[
            :, : self.cfg["num_experts_per_tok"]
        ]
        prob = weights.gather(1, chosen)
        prob = (
            prob
            / (prob.sum(1, keepdim=True) + 1.0e-20)
            * self.cfg["routed_scaling_factor"]
        )
        routed = torch.zeros_like(x, dtype=torch.float32)
        for j in chosen.unique(sorted=True).tolist():
            token, slot = torch.where(chosen == j)
            routed[token] += self._expert(
                f"{path}experts.{j}.", x[token], prob[token, slot]
            ).float()
        shared = self._expert(path + "shared_experts.", x)
        return (routed + shared.float()).to(BF), chosen.contiguous()
