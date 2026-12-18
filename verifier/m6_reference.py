"""Independent text-only V4.1 oracle. CPU PyTorch, one complete causal prefix.

This uses FP32 matrix products with explicit BF16 storage boundaries. Activations
to quantized projections and both KV paths are rounded to the model formats.
No production loader, kernel, cache policy, or checkpoint Python code is used.
All history is materialized, including a dense attention mask, so this reference
is intended for short sequences and selected real layers only.
"""

import json
import math
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import load_file
from torch.nn import functional as F

BF = torch.bfloat16
FP8 = torch.float8_e4m3fn
LEVELS = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0])
HALFWAY = (LEVELS[1:] + LEVELS[:-1]) * 0.5
SIGNED = torch.cat((LEVELS, -LEVELS))
PAIRS = torch.stack([SIGNED.repeat(16), SIGNED.repeat_interleave(16)], dim=-1)


class _Shards:
    """Map individual names lazily, including the Engram sidecar."""

    def __init__(self, root):
        self.root = Path(root)
        self.index = json.loads(
            (self.root / "model.safetensors.index.json").read_text()
        )["weight_map"]
        self.sidecar = load_file(self.root / "engram_meta.safetensors", device="cpu")
        self.handles = {}

    def __getitem__(self, name):
        if name in self.sidecar:
            return self.sidecar[name]
        filename = self.index[name]
        if filename not in self.handles:
            self.handles[filename] = safe_open(
                self.root / filename, framework="pt", device="cpu"
            )
        return self.handles[filename].get_tensor(name)


def _pow2scale(x):
    mantissa, exponent = torch.frexp(x)
    return torch.ldexp(torch.ones_like(x), exponent - (mantissa == 0.5).int())


def _a8(x):
    """Round to scaled E4M3, then decode to FP32 for the dot product."""
    groups = x.float().unflatten(-1, (-1, 32))
    scale = _pow2scale(
        groups.abs().amax(-1, keepdim=True).clamp_min(1.0e-4) * (1 / 448)
    )
    q = (groups / scale).clamp(-448, 448).to(FP8)
    return (q.float() * scale).reshape(x.shape)


def _a4(x, group):
    """E2M1 nearest, ties to even, with different scales for index and KV."""
    blocks = x.float().unflatten(-1, (-1, group))
    peak = blocks.abs().amax(-1, keepdim=True)
    if group == 16:
        scale = (peak / 6).clamp_min(2**-9).to(FP8).float()
    else:
        scale = _pow2scale((peak * (1 / 6)).clamp_min(2**-126))
    z = blocks.abs() / scale
    i = torch.bucketize(z, HALFWAY)
    # bucketize gives the lower code on equality. Choose the upper only
    # when that is the even code, including 1.75 and 3.5 boundaries.
    i += ((i % 2 == 1) & (i < 7) & (z == HALFWAY[i.clamp_max(6)])).long()
    rounded = torch.copysign(LEVELS[i] * scale, blocks)
    return rounded.reshape(x.shape).to(BF)


def _dequant(w, s):
    if w.dtype == torch.int8:
        values = PAIRS[w.view(torch.uint8).long()].flatten(1)
        return (values.unflatten(1, (-1, 32)) * s.float().unsqueeze(2)).flatten(1)
    assert w.dtype == FP8
    tiled = w.float().view(w.size(0) // 32, 32, w.size(1) // 32, 32)
    return (tiled * s.float()[:, None, :, None]).reshape(w.shape)


def _fp_linear(x, w):
    return F.linear(x.float(), w.float()).to(BF)


def _mix(h, mix):
    return (h.float() * mix[:, :, None]).sum(1).to(BF)


class Reference:
    """CPU reference accepting standard raw checkpoint tensors or a lazy mapping."""

    def __init__(self, config, weights):
        self.cfg = config["text_config"]
        self.w = weights
        self.eps = self.cfg["rms_norm_eps"]
        self.shared = {}

    @classmethod
    def load(cls, path):
        return cls(json.loads((Path(path) / "config.json").read_text()), _Shards(path))

    def _linear(self, x, key):
        weight = _dequant(self.w[key + ".weight"], self.w[key + ".scale"])
        return _fp_linear(_a8(x), weight)

    def _rms(self, x, key):
        a = x.float()
        z = torch.rsqrt(a.square().mean(-1, keepdim=True) + self.eps)
        return (a * z * self.w[key + ".weight"].float()).to(BF)

    def _rope(self, x, compressed, stride=1, reverse=False):
        c = self.cfg
        d = c["qk_rope_head_dim"]
        base = c["compress_rope_theta" if compressed else "rope_theta"]
        pairs = torch.arange(d // 2)
        freq = 1 / (base ** (pairs.float() * (2 / d)))
        if compressed:
            spec = c["rope_scaling"]
            training = spec["original_max_position_embeddings"]

            def band(rotations):
                return (
                    math.log(training / (math.tau * rotations))
                    * d
                    / (2 * math.log(base))
                )

            a = max(0, math.floor(band(spec["beta_fast"])))
            b = min(d - 1, math.ceil(band(spec["beta_slow"])))
            native = 1 - ((pairs - a) / max(b - a, 0.001)).clamp(0, 1)
            freq = native * freq + (1 - native) * (freq / spec["factor"])
        positions = torch.arange(x.size(0)) * (-stride if reverse else stride)
        angle = torch.outer(positions.float(), freq)
        if x.ndim == 3:
            angle = angle.unsqueeze(1)
        u, v = x[..., -d:].float().unflatten(-1, (-1, 2)).unbind(-1)
        cs, sn = angle.cos(), angle.sin()
        tail = torch.stack([u * cs - v * sn, v * cs + u * sn], dim=-1).flatten(-2)
        return torch.cat([x[..., :-d], tail.to(BF)], dim=-1)

    def hash_rows(self, layer, ids):
        """Compute every Engram row from tokens, including left padding."""
        number = self.cfg["engram_layer_ids"].index(layer)
        mult = self.w["engram.hash_multipliers"][number]
        primes = self.w["engram.hash_primes"][number]
        offsets = self.w["engram.hash_offsets"][number]
        mapped = self.w["engram.token_map"][ids].long()
        pad = int(self.w["engram.pad_id"].item())
        history = F.pad(mapped, (mult.numel() - 1, 0), value=pad)
        cols = history.unfold(0, mult.numel(), 1).flip(1) * mult
        hashes = []
        z = cols[:, 0]
        for j in range(primes.shape[0]):
            z = z ^ cols[:, j + 1]
            hashes.append(z[:, None].remainder(primes[j]))
        return torch.cat(hashes, dim=-1) + offsets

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
        boost = torch.rsqrt(z.square().mean(-1) + self.eps) * torch.rsqrt(
            key.square().mean(-1) + self.eps
        )
        similarity = similarity * boost / math.sqrt(h.size(-1))
        gate = torch.copysign(
            similarity.abs().clamp_min(1e-6).sqrt(), similarity
        ).sigmoid()
        return (z + gate[..., None] * value[:, None]).to(BF)

    def _hc(self, h, path):
        x = h.flatten(1).float()
        logits = F.linear(x, self.w[path + "fn"])
        logits *= torch.rsqrt(x.square().mean(-1, keepdim=True) + self.eps)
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

    def _compress(self, path, x, ratio):
        w = self.w[path + "wkv.weight"]
        if ratio == 1:
            pooled = _fp_linear(x, w)
        else:
            used = x.size(0) // ratio * ratio
            inputs = x[:used].float()
            values = F.linear(inputs, w.float()).unflatten(0, (-1, ratio))
            gate = F.linear(inputs, self.w[path + "wgate.weight"].float()).reshape_as(
                values
            )
            pooled = (gate.softmax(1) * values).sum(1).to(BF)
        return self._rms(pooled, path + "norm")

    def _index(self, path, layer, x, q_low, ratio):
        c = self.cfg
        n, d = c["index_n_heads"], c["index_head_dim"]
        queries = self._linear(q_low, path + "wq_b").unflatten(1, (n, d))
        quantized = _a4(self._rope(queries, True), 32)
        importance = _fp_linear(x, self.w[path + "weights_proj.weight"])
        importance = (importance.float() / math.sqrt(n * d)).to(BF)
        dots = (quantized.float() @ self.shared["keys"].float().T).to(BF)
        score = (dots.relu() * importance.unsqueeze(2)).sum(1).float()
        visible = torch.arange(1, x.size(0) + 1) // ratio
        score[torch.arange(score.size(1))[None, :] >= visible[:, None]] = -torch.inf
        source, size = c["candidate_source_layer_id"], c["candidate_block_size"]
        if layer == source:
            # Force inclusion of the newest (possibly incomplete) block.
            blocks = F.pad(score, (0, -score.size(-1) % size), value=-torch.inf)
            best = blocks.unflatten(-1, (-1, size)).amax(-1)
            cur = (visible - 1) // size
            best[torch.arange(best.size(1))[None, :] == cur[:, None]] = torch.inf
            ranks = best.argsort(dim=1, descending=True, stable=True).argsort(1)
            keep = ranks < c["candidate_topk_blocks"]
            self.shared["candidates"] = keep.repeat_interleave(size, 1)[
                :, : score.size(1)
            ]
        elif 0 <= source < layer:
            score[~self.shared["candidates"]] = -torch.inf
        ranks = score.argsort(dim=1, descending=True, stable=True).argsort(1)
        self.shared["selected"] = score.isfinite() & (ranks < c["index_topk"])

    def _attention(self, layer, x):
        c = self.cfg
        ratio = c["compress_ratios"][layer]
        key = f"layers.{layer}.attn."
        low = self._rms(self._linear(x, key + "wq_a"), key + "q_norm")
        q = self._linear(low, key + "wq_b").unflatten(1, (-1, c["head_dim"]))
        q = self._rope(q, bool(ratio))
        kv = self._rms(self._linear(x, key + "wkv"), key + "kv_norm")
        kv = _a8(self._rope(kv, bool(ratio))).to(BF)
        positions = torch.arange(x.size(0))
        age = positions[:, None] - positions[None, :]
        mask = (age >= 0) & (age < c["sliding_window"])
        if ratio and x.size(0) >= ratio:
            index = key + "indexer."
            if layer in c["kv_source_layer_ids"]:
                latent = self._compress(key + "compressor.", x, ratio)
                k = self._rms(
                    _fp_linear(latent, self.w[index + "wk.weight"]), index + "k_norm"
                )
                self.shared["keys"] = _a4(self._rope(k, True, ratio), 32)
                self.shared["kv"] = _a4(self._rope(latent, True, ratio), 16)
            if layer in c["index_source_layer_ids"]:
                self._index(index, layer, x, low, ratio)
            kv = torch.cat([kv, self.shared["kv"]])
            mask = torch.cat([mask, self.shared["selected"]], dim=1)
        # Add a zero-valued key for the per-head attention sink.
        scores = (q.float() @ kv.float().T) / math.sqrt(c["head_dim"])
        scores.masked_fill_(~mask.unsqueeze(1), -torch.inf)
        sink = self.w[key + "attn_sink"].expand(x.size(0), -1).unsqueeze(-1)
        mass = torch.cat([scores, sink], dim=2).softmax(2)[..., :-1]
        output = (mass @ kv.float()).to(BF)
        output = self._rope(output, bool(ratio), reverse=True)
        groups = c["o_groups"]
        grouped = _a8(output.reshape(x.size(0), groups, -1))
        proj = _dequant(self.w[key + "wo_a.weight"], self.w[key + "wo_a.scale"])
        reduced = torch.einsum("sgd,grd->sgr", grouped, proj.unflatten(0, (groups, -1)))
        return self._linear(reduced.flatten(1).to(BF), key + "wo_b")

    def _expert(self, path, x, coefficient=None):
        bound = self.cfg["swiglu_limit"]
        gate = self._linear(x, path + "w1").float().clamp_max(bound)
        up = self._linear(x, path + "w3").float().clamp(-bound, bound)
        activated = F.silu(gate) * up
        if coefficient is not None:
            activated = activated * coefficient[:, None]
        return self._linear(activated.to(BF), path + "w2")

    def _moe(self, layer, x):
        path = f"layers.{layer}.ffn."
        logits = F.linear(x.float(), self.w[path + "gate.weight"].float())
        weights = F.softplus(logits).sqrt()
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

    @torch.inference_mode()
    def block(self, layer, ids, x, pre):
        """Single layer replay. Inputs are the residual before Engram and prior HC pre-mix.

        Standalone probes need an uncompressed layer or a KV/index source.
        Other layers consume shared state created by preceding blocks.
        """
        path = f"layers.{layer}."
        if layer in self.cfg["engram_layer_ids"]:
            x = self._engram(x, layer, ids)
        for kind in ("attn", "ffn"):
            next_pre, gain, transition = self._hc(x, path + "hc_" + kind + "_")
            reduced = self._rms(_mix(x, pre), path + kind + "_norm")
            if kind == "attn":
                out = self._attention(layer, reduced)
            else:
                out, routes = self._moe(layer, reduced)
            residual = transition.transpose(1, 2) @ x.float()
            x = (residual + gain.unsqueeze(2) * out.float().unsqueeze(1)).to(BF)
            pre = next_pre
        return x, pre, routes

    @torch.inference_mode()
    def forward(self, ids):
        self.shared.clear()
        ids = torch.as_tensor(ids, dtype=torch.long, device="cpu").reshape(-1)
        x = self.w["embed.weight"][ids].unsqueeze(1).expand(-1, 4, -1)
        pre = torch.zeros(ids.numel(), 4)
        pre[:, 0] = 1
        result = {"layers": [], "pre": [], "routes": []}
        for layer in range(self.cfg["num_hidden_layers"]):
            x, pre, routes = self.block(layer, ids, x, pre)
            result["layers"].append(x)
            result["pre"].append(pre)
            result["routes"].append(routes)
        y = self._rms(_mix(x, pre), "norm")
        result["logits"] = F.linear(y.float(), self.w["head.weight"].float())
        return result
