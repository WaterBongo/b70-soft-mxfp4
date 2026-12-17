"""Weight-only Qwen3 MoE. Each forward consumes a contiguous sequence suffix."""
from pathlib import Path

import torch
from torch.nn import functional as F

from mxfp4_dynamic import resident
from mxfp4_offload import Engine
from mxfp4_xpu import gemm_w4a16
from .loader import Loader
from . import _fused


def norm(x, weight, eps):
    f = x.float()
    return (f * torch.rsqrt(f.square().mean(-1, keepdim=True) + eps)).to(x.dtype) * weight


def rotate(x, cos, sin):
    lo, hi = x.chunk(2, -1)
    return x*cos + torch.cat((-hi, lo), dim=-1)*sin


class Linear:
    def __init__(self, loader, name):
        self.packed = name + ".weight_packed" in loader.index
        self.w = loader.packed(name) if self.packed else loader.weight(name)

    def __call__(self, x):
        if self.packed:
            y = gemm_w4a16(x.flatten(0, 1).contiguous(), self.w)
            return y.view(*x.shape[:-1], -1)
        return F.linear(x, self.w)


class Layer:
    def __init__(self, loader, j, offload, cache_slots, fused):
        c = loader.config
        self.eps = c["rms_norm_eps"]
        self.h = c["hidden_size"]
        self.d = c["head_dim"]
        self.nkv = c["num_key_value_heads"]
        self.nq = c["num_attention_heads"]
        key = f"model.layers.{j}."
        self.pre = loader.weight(key+"input_layernorm")
        self.post = loader.weight(key+"post_attention_layernorm")
        self.router = loader.weight(key+"mlp.gate")
        attn = key+"self_attn."
        self.qnorm = loader.weight(attn+"q_norm")
        self.knorm = loader.weight(attn+"k_norm")
        self._load_attention(loader, attn, fused)
        bank = loader.experts(j, offload)
        self.engine = Engine(bank, self.h, c["moe_intermediate_size"],
                             cache_slots=cache_slots) if offload else None
        self.bank = None if offload else bank

    def _load_attention(self, loader, attn, fused):
        self.q, self.k, self.v, self.o = (Linear(loader, attn+proj+"_proj") for proj in "qkvo")
        self.fused = (fused and (self.h, self.d, self.nq, self.nkv) == (2048, 128, 32, 4)
                      and not any(p.packed for p in (self.q, self.k, self.v)))
        if self.fused:
            if (self.pre.shape != (2048,) or self.post.shape != (2048,)
                    or self.qnorm.shape != (128,) or self.knorm.shape != (128,)
                    or self.q.w.shape != (4096, 2048)
                    or self.k.w.shape != (512, 2048) or self.v.w.shape != (512, 2048)):
                raise ValueError("invalid Qwen3 norm or projection dimensions")
            self.qkv = torch.cat((self.q.w, self.k.w, self.v.w))
            del self.q, self.k, self.v
            self.queue = torch.xpu.current_stream(self.pre.device).sycl_queue

    def _project_qkv(self, x):
        return F.linear(x, self.qkv)

    def _project_o(self, x):
        return self.o(x)

    def moe(self, x, match_decode=False):
        # Match the BF16 router rounding before the FP32 M2 reduction.
        p = F.linear(x, self.router).float().softmax(-1)
        # Large row counts select a spilling PyTorch subgroup sort on Xe2.
        # Partition the independent tokens, never the expert dimension.
        if p.shape[0] <= 128:
            c, ids = p.topk(8, dim=-1)
        else:
            selected = [part.topk(8, dim=-1) for part in p.split(128)]
            c = torch.cat([part.values for part in selected])
            ids = torch.cat([part.indices for part in selected])
        coeff = (c / c.sum(-1, keepdim=True)).bfloat16().float()
        if self.engine is not None:
            return self.engine(x, ids, coeff)
        if len(x) <= 1024:
            return resident(x, ids, coeff, self.bank, match_decode=match_decode)
        return torch.cat([resident(a, i, w, self.bank)
                          for a, i, w in zip(x.split(1024), ids.split(1024), coeff.split(1024))])

    def __call__(self, x, rope, pos, mark):
        b, s, h = x.shape
        if mark:
            mark("other")
        end = pos+s
        fused = self.fused and x.is_contiguous() and x.dtype == torch.bfloat16
        if fused:
            if (h != self.h or x.device != self.pre.device or b != self.keys.size(0)
                    or pos < 0 or end > self.keys.size(2)
                    or len(rope) != 2 or any(t.shape != (1, s, 128) or not t.is_contiguous()
                                             or t.dtype != x.dtype or t.device != x.device
                                             for t in rope)):
                raise ValueError("invalid activation, rotary or KV geometry")
            z = torch.empty_like(x)
            _fused.norm(self.queue, x.data_ptr(), self.pre.data_ptr(), z.data_ptr(),
                        0, b*s, self.eps)
            if mark:
                mark("dense")
            packed = self._project_qkv(z)
            if (packed.dtype != torch.bfloat16 or not packed.is_contiguous()
                    or packed.shape != (b, s, 5120)):
                raise ValueError("expected contiguous BF16 QKV with width 5120")
            if mark:
                mark("attention")
            q = x.new_empty((b, 32, s, 128))
            _fused.qkv(self.queue, packed.data_ptr(), self.qnorm.data_ptr(),
                       self.knorm.data_ptr(), rope[0].data_ptr(), rope[1].data_ptr(),
                       q.data_ptr(), self.keys.data_ptr(), self.values.data_ptr(),
                       b, s, pos, self.keys.size(2), self.eps)
        else:
            z = norm(x, self.pre, self.eps)
            if mark:
                mark("dense")
            if self.fused:
                q, k, v = F.linear(z, self.qkv).split((4096, 512, 512), -1)
            else:
                q, k, v = self.q(z), self.k(z), self.v(z)
            if mark:
                mark("attention")
            cos, sin = (t.unsqueeze(1) for t in rope)
            q = norm(q.view(b, s, self.nq, self.d), self.qnorm, self.eps).transpose(1, 2)
            k = norm(k.view(b, s, self.nkv, self.d), self.knorm, self.eps).transpose(1, 2)
            v = v.view(b, s, self.nkv, self.d).transpose(1, 2)
            q, k = rotate(q, cos, sin), rotate(k, cos, sin)
            self.keys[:, :, pos:end].copy_(k)
            self.values[:, :, pos:end].copy_(v)

        repeat = self.nq // self.nkv
        k = self.keys[:, :, :end]
        v = self.values[:, :, :end]
        if fused and pos and b == 1 and 1 < s <= 9:
            # Match the reduction geometry and live prefix of greedy GQA.
            # Projections, routing and the MoE stay grouped across tokens.
            rows = []
            queries = q.transpose(1, 2).contiguous().view(s, 1, self.nkv, repeat, self.d)
            for i, query in enumerate(queries.unbind(0)):
                live = pos + i + 1
                row = F.scaled_dot_product_attention(query, k[:, :, :live], v[:, :, :live])
                rows.append(row.reshape(1, 1, -1))
            y = torch.cat(rows, dim=1)
        elif fused and s == 1:
            q = q.view(b, self.nkv, repeat, self.d)
            y = F.scaled_dot_product_attention(q, k, v).reshape(b, 1, -1)
        else:
            k = k.repeat_interleave(repeat, dim=1)
            v = v.repeat_interleave(repeat, dim=1)
            mask = None
            if pos and s > 1:
                mask = torch.ones(s, end, device=x.device, dtype=torch.bool).tril(pos)
            y = F.scaled_dot_product_attention(q, k, v, attn_mask=mask,
                                               is_causal=(pos == 0 and s > 1))
            y = y.transpose(1, 2).reshape(b, s, -1)
        if mark:
            mark("dense")
        y = self._project_o(y)
        if mark:
            mark("other")
        if fused:
            # The private projection output can hold the residual. Preserve
            # incoming hidden states so callers may retain a full layer trace.
            if y.shape != x.shape or y.dtype != torch.bfloat16:
                raise ValueError("attention output must match the BF16 residual")
            y = y.contiguous()
            a = z.view(-1, h)
            _fused.add_norm(self.queue, x.data_ptr(), self.post.data_ptr(),
                            a.data_ptr(), y.data_ptr(), b*s, self.eps)
            x = y
        else:
            x = x + y
            a = norm(x, self.post, self.eps).view(-1, h)
        if mark:
            mark("moe")
        z = self.moe(a, match_decode=bool(pos and b == 1 and 1 < s <= 9))
        if mark:
            mark("other")
        return x + z.view_as(x).to(x.dtype)


class Model:
    """Single-stream, lockstep batches on xpu:0. Reset between unrelated prompts."""

    layer_type = Layer

    @torch.inference_mode()
    def __init__(self, path, *, offload=False, cache_slots=16, variant="auto"):
        if variant not in ("base", "auto", "fused"):
            raise ValueError("unknown inference variant")
        if torch.xpu.current_device() != 0:
            raise ValueError("expected current device xpu:0")
        src = Loader(Path(path))
        c = self.config = src.config
        if (c["model_type"] != "qwen3_moe" or c["num_experts_per_tok"] != 8
                or not c["norm_topk_prob"] or c.get("rope_scaling") or c.get("attention_bias")
                or c.get("use_sliding_window") or c.get("mlp_only_layers")
                or c.get("decoder_sparse_step", 1) != 1 or c["hidden_act"] != "silu"):
            raise ValueError("expected top-8 Qwen3 MoE with unscaled rotary embeddings")
        if (c["num_attention_heads"] % c["num_key_value_heads"]
                or c["head_dim"] % 2 or not 8 <= c["num_experts"] <= 1024):
            raise ValueError("unsupported expert count or attention geometry")
        self.stream = torch.xpu.current_stream()
        self.embed = src.weight("model.embed_tokens")
        self.lm_head = src.weight("lm_head")
        self.final_norm = src.weight("model.norm")
        if (self.embed.shape != (c["vocab_size"], c["hidden_size"])
                or self.lm_head.shape != self.embed.shape
                or self.final_norm.shape != (c["hidden_size"],)):
            raise ValueError("invalid embedding, final norm or head dimensions")
        self.layers = [self.layer_type(src, j, offload, cache_slots, variant != "base")
                       for j in range(c["num_hidden_layers"])]
        self.mark = None
        self.batch = self.capacity = self.position = 0
        self.device = self.embed.device

    def _project_head(self, x):
        return F.linear(x, self.lm_head).float()

    def _check_stream(self):
        if torch.is_autocast_enabled("xpu"):
            raise ValueError("disable XPU autocast for weight-only BF16 execution")
        if torch.xpu.current_stream(self.device) != self.stream:
            raise RuntimeError("use the model on its construction stream")

    @torch.inference_mode()
    def allocate(self, batch, capacity):
        self._check_stream()
        c = self.config
        if min(batch, capacity) <= 0 or capacity > c["max_position_embeddings"]:
            raise ValueError("invalid batch or KV capacity")
        d = c["head_dim"]
        inv = 1.0 / (c["rope_theta"] ** (torch.arange(0, d, 2, device=self.device).float() / d))
        freqs = torch.arange(capacity, device=self.device).float()[:, None] * inv[None]
        angles = torch.cat((freqs, freqs), -1).unsqueeze(0)
        self.rope = (angles.cos().bfloat16(), angles.sin().bfloat16())
        shape = (batch, c["num_key_value_heads"], capacity, d)
        for layer in self.layers:
            layer.keys = self.embed.new_empty(shape)
            layer.values = self.embed.new_empty(shape)
        self.batch, self.capacity = batch, capacity
        self.reset()

    def reset(self):
        # Only the live prefix can be attended. Rewind without zeroing the allocation.
        self.position = 0

    @torch.inference_mode()
    def rewind(self, position):
        """Discard tentative KV entries. Subsequent calls overwrite the discarded tail."""
        self._check_stream()
        if type(position) is not int or not 0 <= position <= self.position:
            raise ValueError("KV rewind outside live prefix")
        self.position = position

    @torch.inference_mode()
    def forward(self, ids, trace=None, *, all_logits=False):
        self._check_stream()
        if (ids.ndim != 2 or len(ids) != self.batch or ids.shape[1] <= 0 or not self.batch
                or ids.dtype != torch.long or ids.device != self.device):
            raise ValueError("expected [allocated batch, tokens] int64 XPU input")
        start, end = self.position, self.position + ids.shape[1]
        if end > self.capacity:
            raise ValueError("KV capacity exceeded")
        mark = self.mark
        if mark:
            mark("other")
        rope = tuple(t[:, start:end] for t in self.rope)
        x = F.embedding(ids, self.embed)
        for layer in self.layers:
            x = layer(x, rope, start, mark)
            if trace is not None:
                trace.append(x)
        x = norm(x if all_logits else x[:, -1], self.final_norm, self.config["rms_norm_eps"])
        if mark:
            mark("dense")
        logits = self._project_head(x)
        self.position = end
        return logits
