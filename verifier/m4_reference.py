"""Independent BF16 decoding on XPU, streamed experts beyond available VRAM."""
import torch
import torch.nn.functional as F
from transformers import DynamicCache
from verifier.m3_model_verifier import BF, D, Checkpoint, Reference, Qwen3MoeRotaryEmbedding


class Pinned:
    """Store dense BF16 rows once. Transfer only the active experts at each step."""
    def __init__(self, weight):
        self.storage = torch.empty_like(weight, device="cpu", pin_memory=True)
        self.storage.copy_(weight)

    def __getitem__(self, j):
        return self.storage[j].to(D, non_blocking=True)


def corpus_pass(root, inputs, emit):
    src = Checkpoint(root)
    x = F.embedding(inputs, src.weight("model.embed_tokens"))
    rotary = Qwen3MoeRotaryEmbedding(src.cfg, device=D)
    rope = rotary(x, torch.arange(x.size(1), device=D)[None])
    for j in range(48):
        layer = Reference(src, j)
        x = torch.cat([layer.block(part, rope) for part in x.split(4)])
        del layer
    norm = src.norm("model.norm")
    head = src.weight("lm_head")
    for part in x:
        emit(F.linear(norm(part), head).float())


class Decoder:
    """Reuse the M3 eager reference MoE, HF attention, cache and dense weights."""
    def __init__(self, root):
        src = Checkpoint(root)
        self.embed = src.weight("model.embed_tokens")
        self.norm = src.norm("model.norm")
        self.head = src.weight("lm_head")
        self.rotary = Qwen3MoeRotaryEmbedding(src.cfg, device=D)
        self.layers = []
        for j in range(48):
            layer = Reference(src, j)
            if j >= 12:
                for name in ("g", "u", "d"):
                    setattr(layer, name, Pinned(getattr(layer, name)))
            self.layers.append(layer)
        torch.xpu.synchronize()

    def answer(self, sequences, stops, limit):
        # Left padding is excluded both in attention and in rotary positions.
        # Stopped rows cannot affect other rows and no longer need any experts.
        width = max(map(len, sequences))
        ids = torch.tensor([[0]*(width-len(s)) + s for s in sequences],
                           device=D, dtype=torch.long)
        pad = width - torch.tensor(list(map(len, sequences)), device=D)[:, None]
        cache = DynamicCache()
        done = [False]*len(sequences)
        answers = [[] for _ in done]
        for step in range(limit):
            before = 0 if not step else width+step-1
            positions = torch.arange(before, width+step, device=D)
            keys = torch.arange(width+step, device=D)
            valid = keys[None, :] >= pad
            mask = (valid[:, None, None, :] &
                    (keys[None, :] <= positions[:, None])[None, None])
            live = (positions[None, :] >= pad) & torch.tensor(
                [not d for d in done], device=D, dtype=torch.bool)[:, None]
            indices = live.flatten().nonzero().flatten()
            x = F.embedding(ids, self.embed)
            rope = self.rotary(x, (positions[None, :] - pad).clamp_min(0))
            for layer in self.layers:
                y = layer.attn(layer.pre(x), position_embeddings=rope, attention_mask=mask,
                               past_key_values=cache, cache_position=positions)[0]
                x = (x+y).contiguous()
                rows = layer.post(x).flatten(0, 1).index_select(0, indices)
                values = layer.moe(rows, False)
                x.flatten(0, 1).index_add_(0, indices, values)
            logits = F.linear(self.norm(x[:, -1]), self.head)
            assert torch.isfinite(logits).all()
            ids = logits.argmax(-1, keepdim=True)
            for j, token in enumerate(ids[:, 0].cpu().tolist()):
                if not done[j]:
                    answers[j].append(token)
                    done[j] = token in stops
            if step%8 == 0:
                print("BF16 step", step, "remaining", done.count(False), flush=True)
            if all(done):
                break
        return answers
