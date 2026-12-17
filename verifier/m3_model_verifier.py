"""M3. Stream an independent layer at a time through PyTorch on the XPU."""
import argparse
import json
from pathlib import Path
import random
import time

import torch
import torch.nn.functional as F
from safetensors import safe_open
from transformers import AutoTokenizer, Qwen3MoeConfig
from transformers.models.qwen3_moe.modeling_qwen3_moe import (
    Qwen3MoeAttention, Qwen3MoeRMSNorm, Qwen3MoeRotaryEmbedding,
)
from verifier.mxfp4_verifier import dequant_mxfp4_fp32
from verifier.m2b_offload import trace

D = torch.device("xpu:0")
BF = torch.bfloat16
PROMPTS = [
    "Write a Python function that returns the first non-repeating character in a string.",
    "Explain why a binary search requires sorted input in one sentence.",
    "A train travels 90 km in 1.5 hours. What is its mean speed? Show the arithmetic.",
    "Return JSON for the call get_weather(city, unit) for Tokyo in Celsius.",
    "Translate into English: La biblioteca está al lado del río.",
    "How many edges does a cube have? Answer with only the number.",
]


def prompts(tokenizer, seed):
    rng = random.Random(seed)
    a, b = rng.randrange(20, 900), rng.randrange(10, 80)
    texts = PROMPTS + [f"Compute {a} times {b}. Show your work.",
                       f"Write a SQL query that returns the {b} most recent orders."]
    result = []
    for text in texts:
        ids = tokenizer.apply_chat_template([dict(role="user", content=text)],
                                            tokenize=True, add_generation_prompt=True)
        result.append(torch.tensor([ids], dtype=torch.long, device=D))
    return texts, result


class Checkpoint:
    def __init__(self, root):
        self.cfg = Qwen3MoeConfig.from_pretrained(root, local_files_only=True)
        self.cfg._attn_implementation = "sdpa"
        c = self.cfg
        assert (c.num_hidden_layers, c.num_experts, c.num_experts_per_tok,
                c.hidden_size, c.moe_intermediate_size) == (48, 128, 8, 2048, 768)
        self.index = json.loads((root / "model.safetensors.index.json").read_text())["weight_map"]
        self.files = {s: safe_open(root/s, framework="pt", device="cpu") for s in set(self.index.values())}

    def cpu(self, k):
        return self.files[self.index[k]].get_tensor(k)

    def weight(self, k):
        t = self.cpu(k + ".weight")
        if t.dtype == BF:
            return t.to(D)
        assert t.dtype == torch.float8_e4m3fn
        scales = self.cpu(k + ".weight_scale")
        assert scales.dtype == torch.uint8 and scales.shape == (t.size(0), t.size(1)//32)
        # FP8 expansion on CPU avoids requiring XPU FP8 cast instructions.
        x = t.float().to(D).view(*scales.shape, 32)
        return (x * torch.exp2(scales.to(D).float() - 127).unsqueeze(-1)).view(t.shape).bfloat16()

    def experts(self, prefix):
        out = []
        for proj, n, k in (("gate", 768, 2048), ("up", 768, 2048), ("down", 2048, 768)):
            weight = torch.empty((128, n, k), device=D, dtype=BF)
            for start in range(0, 128, 8):
                keys = [f"{prefix}.mlp.experts.{j}.{proj}_proj" for j in range(start, start+8)]
                q, s = (torch.cat([self.cpu(key+suffix) for key in keys]).to(D)
                        for suffix in (".weight_packed", ".weight_scale"))
                assert q.shape == (8*n, k//2) and s.shape == (8*n, k//32)
                weight[start:start+8].copy_(dequant_mxfp4_fp32(q, s).view(8, n, k))
            out.append(weight)
        return out

    def norm(self, k):
        m = Qwen3MoeRMSNorm(2048, eps=self.cfg.rms_norm_eps)
        m.weight = torch.nn.Parameter(self.weight(k), requires_grad=False)
        return m


class Reference:
    def __init__(self, src, layer):
        k = f"model.layers.{layer}"
        self.pre = src.norm(k+".input_layernorm")
        self.post = src.norm(k+".post_attention_layernorm")
        self.router = src.weight(k+".mlp.gate")
        with torch.device("meta"):
            self.attn = Qwen3MoeAttention(src.cfg, layer)
        state = {key: src.weight(k+".self_attn."+key.removesuffix(".weight"))
                 for key in self.attn.state_dict()}
        self.attn.load_state_dict(state, strict=True, assign=True)
        self.attn.eval()
        self.g, self.u, self.d = src.experts(k)

    def attention(self, x, rope):
        return x + self.attn(self.pre(x), position_embeddings=rope, attention_mask=None)[0]

    def moe(self, a, fp32):
        # No candidate routing, packed layout, kernels or result buffers.
        prob = F.linear(a, self.router).float().softmax(-1)
        c, ids = prob.topk(8, dim=-1)
        c = (c / c.sum(-1, keepdim=True)).to(BF)
        order = ids.flatten().argsort(stable=True)
        counts = torch.bincount(ids.flatten().cpu(), minlength=128).tolist()
        result = torch.zeros_like(a, dtype=torch.float32 if fp32 else BF)
        start = 0
        for j, count in enumerate(counts):
            if not count:
                continue
            ix = order[start:start+count]
            start += count
            x = a.index_select(0, ix//8)
            scale = c.flatten().index_select(0, ix).unsqueeze(-1)
            if fp32:
                gate = x.float() @ self.g[j].float().T
                up = x.float() @ self.u[j].float().T
                z = (F.silu(gate) * up).to(BF)
                y = (z.float() @ self.d[j].float().T) * scale.float()
            else:
                gate = F.linear(x, self.g[j])
                up = F.linear(x, self.u[j])
                y = F.linear(F.silu(gate) * up, self.d[j]) * scale
            result.index_add_(0, ix//8, y)
        return result

    def block(self, x, rope):
        r = self.attention(x, rope)
        return r + self.moe(self.post(r).flatten(0, 1), False).view_as(x)


def rel(y, ref):
    assert y.shape == ref.shape and torch.isfinite(y).all() and torch.isfinite(ref).all()
    return float((y.float()-ref.float()).norm() / ref.float().norm().clamp_min(1.e-12))


def metrics(y, ref):
    assert y.shape == ref.shape and y.shape[-1] == 151936
    y, ref = y.double().cpu(), ref.double().cpu()
    assert torch.isfinite(y).all() and torch.isfinite(ref).all()
    a, b = y.topk(5).indices, ref.topk(5).indices
    overlap = (a.unsqueeze(-1) == b.unsqueeze(-2)).any(-1)
    kl = (ref.softmax(-1) * (ref.log_softmax(-1) - y.log_softmax(-1))).sum(-1)
    return dict(max_diff=(y-ref).abs().max().item(), mean_diff=(y-ref).abs().mean().item(),
                cosine=F.cosine_similarity(y, ref).mean().item(), kl=kl.mean().item(),
                top1=(a[:, 0] == b[:, 0]).double().mean().item(),
                top5_set=overlap.all(-1).double().mean().item(),
                top5_overlap=overlap.double().mean().item(),
                reference_top1_in_5=(a == b[:, :1]).any(-1).double().mean().item(),
                predicted=a.tolist(), expected=b.tolist(), per_prompt_kl=kl.tolist())


def layer_speed(ref, model, inputs, rotary):
    # A complete transformer block, including routing. Same inputs, XPU and cache flush.
    flush = torch.empty(64*2**20, device=D, dtype=torch.uint8)
    report = []
    for n in (1, 8, 128):
        x = inputs[:n].view(1, n, -1).contiguous()
        rope = rotary(x, torch.arange(n, device=D)[None, :])
        model.allocate(1, n)
        for name, fn in (("torch_bf16", lambda: ref.block(x, rope)),
                         ("candidate", lambda: model.layers[0](x, rope, 0, None))):
            times = []
            for step in range(12):
                flush.zero_()
                torch.xpu.synchronize()
                t0 = time.perf_counter_ns()
                y = fn()
                torch.xpu.synchronize()
                elapsed = (time.perf_counter_ns()-t0)/1e3
                assert y.shape == x.shape and torch.isfinite(y).all()
                if step >= 2:
                    times.append(elapsed)
            report.append(dict(name=name, n=n, us=sorted(times)[5], samples_us=times))
    return report


@torch.inference_mode()
def run(args, output):
    from mxfp4_infer import Model
    src = Checkpoint(args.root)
    tokenizer = AutoTokenizer.from_pretrained(args.root, local_files_only=True)
    texts, inputs = prompts(tokenizer, args.seed)
    model = Model(args.root, offload=args.offload, cache_slots=16, variant=args.variant)
    assert len(model.layers) == 48
    lengths = [t.shape[1] for t in inputs]
    last = torch.tensor(lengths, device=D)-1
    batch = torch.arange(len(inputs), device=D)
    ids = torch.nn.utils.rnn.pad_sequence([t[0] for t in inputs], batch_first=True)
    valid = torch.arange(ids.size(1), device=D)[None, :] <= last[:, None]
    # Execute the candidate independently, with no forced hidden states or router IDs.
    observations, logits, cached = [], [], []
    for t in inputs:
        model.allocate(1, t.shape[1]+1)
        states = []
        logits.append(model.forward(t, trace=states))
        assert len(states)==48 and model.position == t.shape[1]
        assert all(y.shape==(1, t.shape[1], 2048) and y.dtype==BF for y in states)
        observations.append(states)
        model.reset()
        model.forward(t[:, :-1])
        cached.append(model.forward(t[:, -1:]))
        assert model.position == t.shape[1]
    logits = torch.cat(logits)
    cached = torch.cat(cached)
    output.update(prompts=texts, lengths=lengths, cached_vs_full=metrics(cached, logits))
    x = F.embedding(ids, src.weight("model.embed_tokens"))
    rotary = Qwen3MoeRotaryEmbedding(src.cfg, device=D)
    rope = rotary(x, torch.arange(ids.size(1), device=D)[None, :])
    norm = src.norm("model.norm")
    head = src.weight("lm_head")
    def lens(y):
        return F.linear(norm(y), head).float()

    checks = []
    for j, layer in enumerate(model.layers):
        ref = Reference(src, j)
        r = ref.attention(x, rope)
        a = ref.post(r)
        live = a[valid].contiguous()
        expected = ref.moe(live, True)
        if j == 0:
            out, transfers, copies, kernels = trace(lambda: layer.moe(live), None, "layer0")
            output["probe"] = dict(spill=0, copies=copies, kernels=kernels)
            if not args.offload:
                assert not copies, "unexpected route transfer"
        else:
            out = layer.moe(live)
        assert out.dtype == torch.float32 and out.device == D
        local = rel(out, expected)
        if j == 0:
            end = torch.tensor(lengths, device=D).cumsum(0)-1
            residual = r[batch, last]
            output["layer0"] = metrics(lens(residual + out[end].to(BF)),
                                        lens(residual + expected[end].to(BF)))
            output["layer0"]["moe_rel_l2"] = local
            assert int(valid.sum()) >= 128
            output["first_block"] = layer_speed(ref, model, x[valid], rotary)
        x = r + ref.moe(a.flatten(0, 1), False).view_as(r)
        got = torch.cat([seq[j][0] for seq in observations])
        target = x[valid]
        checks.append(dict(layer=j, moe_rel_l2=local, hidden_rel_l2=rel(got,target),
                           hidden_cos=F.cosine_similarity(got.float(), target.float()).mean().item()))
        if j == 0 or (j+1)%4 == 0:
            print(checks[-1], flush=True)
        del ref, expected, out

    reference = lens(x[batch, last])
    output.update(layers=checks, logits=metrics(logits, reference),
                  cached_vs_reference=metrics(cached, reference))
    torch.xpu.synchronize()
    # Explicit gate on layer zero. Record all isolated and accumulated errors.
    # Set overlap and rank agreement are reported independently of cosine.
    assert output["layer0"]["moe_rel_l2"] <= 0.001, output["layer0"]
    assert len(checks) == 48
    assert output["logits"]["cosine"] > .98 and output["cached_vs_reference"]["cosine"] > .98
    assert output["cached_vs_full"]["cosine"] > .98
    assert all(c["moe_rel_l2"] <= .001 for c in checks), max(c["moe_rel_l2"] for c in checks)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("assertions required")
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--offload", action="store_true")
    p.add_argument("--variant", default="auto")
    p.add_argument("--seed", type=int, default=271828)
    args = p.parse_args()
    torch.set_num_threads(4)
    torch.manual_seed(args.seed)
    report = dict(seed=args.seed, offload=args.offload, variant=args.variant, passed=False)
    try:
        with torch.xpu.stream(torch.xpu.Stream()):
            run(args, report)
        report["passed"] = True
    finally:
        args.output.write_text(json.dumps(report, indent=2, allow_nan=False)+"\n")
    print("PASS", args.variant, args.offload)
