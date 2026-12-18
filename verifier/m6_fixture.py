"""Seeded, CPU-only miniature DeepSeek V4.1 text checkpoint.

Use standard checkpoint names and physical dtypes, including int8 containers
for pairs of FP4 weights. The Engram sidecar holds the actual hash parameters
for this fixture. No checkpoint downloads or production imports are needed.
"""

import json
import math
from pathlib import Path

import torch
from safetensors.torch import save_file


def fixture(seed: int, length: int = 13):
    """Return (HF-style config, flat tensor mapping, prompt IDs)."""
    if length < 1:
        raise ValueError("empty fixture prompt")
    rng = torch.Generator(device="cpu").manual_seed(seed)
    h, i, v = 256, 128, 512
    layers, owners, indexers = [0, 2, 2, 1, 1], [1, 3], [1, 3, 4]
    dim, nh, groups, qrank, orank = 128, 4, 2, 128, 64
    n_index, d_index = 32, 128
    # Synthetic hash buckets are prime-sized, nonuniform and disjoint.
    primes = [
        p for p in range(29, 400) if all(p % j for j in range(2, math.isqrt(p) + 1))
    ]
    sizes = torch.tensor(primes[:48], dtype=torch.long).reshape(2, 3, 8)
    rows = sizes.sum((1, 2)).tolist()
    compressed = 383
    text = {
        "model_type": "deepseek_v41_text",
        "vocab_size": v,
        "hidden_size": h,
        "moe_intermediate_size": i,
        "num_hidden_layers": len(layers),
        "num_attention_heads": nh,
        "num_key_value_heads": 1,
        "head_dim": dim,
        "qk_rope_head_dim": 64,
        "q_lora_rank": qrank,
        "o_lora_rank": orank,
        "o_groups": groups,
        "hidden_act": "silu",
        "swiglu_limit": 10.0,
        "rms_norm_eps": 1e-20,
        "max_position_embeddings": 4096,
        "rope_theta": 10000,
        "compress_rope_theta": 160000,
        "rope_scaling": {
            "rope_type": "yarn",
            "factor": 16,
            "original_max_position_embeddings": 65536,
            "beta_fast": 32,
            "beta_slow": 1,
        },
        "n_routed_experts": 384,
        "num_experts_per_tok": 6,
        "n_shared_experts": 1,
        "scoring_func": "sqrtsoftplus",
        "topk_method": "noaux_tc",
        "norm_topk_prob": True,
        "routed_scaling_factor": 1.5,
        "sliding_window": 4,
        "compress_ratios": layers,
        "kv_source_layer_ids": owners,
        "index_source_layer_ids": indexers,
        "index_n_heads": n_index,
        "index_head_dim": d_index,
        "index_topk": 4,
        "candidate_source_layer_id": 3,
        "candidate_topk_blocks": 4,
        "candidate_block_size": 2,
        "hc_mult": 4,
        "hc_sinkhorn_iters": 20,
        "hc_eps": 1e-6,
        "engram_layer_ids": [1, 3],
        "engram_num_embeddings": rows,
        "engram_max_ngram_size": 4,
        "engram_vocab_size": 29,
        "engram_n_heads": 8,
        "engram_head_dim": 256,
        "engram_pad_token_id": 2,
        "engram_compressed_vocab_size": compressed,
        "num_nextn_predict_layers": 0,
        "dspark_block_size": 0,
    }
    cfg = {
        "architectures": ["DeepseekV41ForCausalLM"],
        "model_type": "deepseek_v41",
        "dtype": "bfloat16",
        "bos_token_id": 0,
        "eos_token_id": 1,
        "pad_token_id": 2,
        "text_config": text,
        "quantization_config": {
            "quant_method": "fp8",
            "activation_scheme": "dynamic",
            "weight_block_size": [32, 32],
            "scale_fmt": "ue8m0",
            "expert_dtype": "fp4",
        },
    }
    bf, fp8, e8 = torch.bfloat16, torch.float8_e4m3fn, torch.float8_e8m0fnu

    def norm(*shape):
        return torch.randn(*shape, generator=rng, dtype=torch.float32)

    def scales(shape, lo):
        return torch.randint(lo, lo + 3, shape, generator=rng, dtype=torch.uint8).view(
            e8
        )

    token_map = torch.randperm(v, generator=rng).remainder(compressed).int()
    buckets = sizes.flatten(1)
    w = {
        "engram.token_map": token_map,
        "engram.pad_id": token_map[2:3].clone(),
        "engram.hash_multipliers": torch.randint(1, 2**41, (2, 4), generator=rng) * 2
        + 1,
        "engram.hash_offsets": buckets.cumsum(-1) - buckets,
        "engram.hash_primes": sizes,
        "embed.weight": norm(v, h).to(bf),
        "head.weight": (norm(v, h) / math.sqrt(h)).to(bf),
        "norm.weight": (1 + 0.1 * norm(h)).to(bf),
    }

    def linear(key, n, k):
        w[key + ".weight"] = (norm(n, k) * 72).clamp(-448, 448).to(fp8)
        exponent = round(math.log2(0.75 / (72 * math.sqrt(k))))
        w[key + ".scale"] = scales((n // 32, k // 32), 126 + exponent)

    for layer, ratio in enumerate(layers):
        base = f"layers.{layer}."
        for kind in ("attn", "ffn"):
            hc = base + f"hc_{kind}_"
            w[hc + "fn"] = norm(24, 4 * h) / math.sqrt(4 * h)
            w[hc + "scale"] = torch.tensor([0.35, 0.30, 0.50])
            w[hc + "base"] = norm(24) * 0.75
            w[base + kind + "_norm.weight"] = (1 + 0.1 * norm(h)).to(bf)
        attn = base + "attn."
        w[attn + "attn_sink"] = norm(nh) * 0.4
        w[attn + "q_norm.weight"] = (1 + 0.1 * norm(qrank)).to(bf)
        w[attn + "kv_norm.weight"] = (1 + 0.1 * norm(dim)).to(bf)
        linear(attn + "wq_a", qrank, h)
        linear(attn + "wq_b", nh * dim, qrank)
        linear(attn + "wkv", dim, h)
        linear(attn + "wo_a", orank * groups, nh * dim // groups)
        linear(attn + "wo_b", h, orank * groups)
        if layer in owners:
            c = attn + "compressor."
            w[c + "norm.weight"] = (1 + 0.1 * norm(dim)).to(bf)
            w[c + "wkv.weight"] = (norm(dim, h) / math.sqrt(h)).to(bf)
            if ratio > 1:
                w[c + "wgate.weight"] = (norm(dim, h) / math.sqrt(h)).to(bf)
            w[attn + "indexer.wk.weight"] = (norm(d_index, dim) / math.sqrt(dim)).to(bf)
            w[attn + "indexer.k_norm.weight"] = (1 + 0.1 * norm(d_index)).to(bf)
        if layer in indexers:
            linear(attn + "indexer.wq_b", n_index * d_index, qrank)
            w[attn + "indexer.weights_proj.weight"] = (
                norm(n_index, h) / math.sqrt(h)
            ).to(bf)
        if layer in text["engram_layer_ids"]:
            count = rows[text["engram_layer_ids"].index(layer)]
            eg = base + "engram."
            w[eg + "embed.weight"] = (norm(count, 256) * 72).clamp(-448, 448).to(fp8)
            w[eg + "embed.scale"] = scales((count, 8), 119)
            for name in ("q_weight", "k_weight"):
                w[eg + name] = (1 + 0.15 * norm(4, h)).to(bf)
            linear(eg + "wkv", 5 * h, 24 * 256)
        ffn = base + "ffn."
        w[ffn + "gate.weight"] = (norm(384, h) / math.sqrt(h)).to(bf)
        w[ffn + "gate.bias"] = 0.13 * norm(384)
        w[ffn + "gate.bias_vl"] = 0.13 * norm(384)
        for role, n, k in (("w1", i, h), ("w2", h, i), ("w3", i, h)):
            linear(ffn + "shared_experts." + role, n, k)
            # All nibble codes including +/-0. A few high-magnitude channels
            # put pressure on the asymmetric gate/up saturation.
            data = torch.randint(
                -128, 128, (384, n, k // 2), generator=rng, dtype=torch.int8
            )
            scale = scales((384, n, k // 32), 120 if role != "w2" else 121)
            if role != "w2":
                scale.view(torch.uint8)[:, 0, :] += 3
            for j in range(384):
                p = f"{ffn}experts.{j}.{role}."
                w[p + "weight"] = data[j]
                w[p + "scale"] = scale[j]
    ids = torch.randint(3, v, (length,), generator=rng)
    ids[0] = 0
    return cfg, w, ids


def write_fixture(path, seed: int, length: int = 13):
    """Materialize an indexed shard and Engram sidecar. Return the prompt IDs."""
    root = Path(path)
    root.mkdir(parents=True, exist_ok=True)
    cfg, weights, ids = fixture(seed, length)
    side = {k: weights.pop(k) for k in list(weights) if k.startswith("engram.")}
    shard = "model-00001-of-00001.safetensors"
    index = {
        "metadata": {"total_size": sum(t.nbytes for t in weights.values())},
        "weight_map": dict.fromkeys(weights, shard),
    }
    (root / "config.json").write_text(json.dumps(cfg, indent=2) + "\n")
    (root / "model.safetensors.index.json").write_text(json.dumps(index) + "\n")
    save_file(weights, root / shard)
    save_file(side, root / "engram_meta.safetensors")
    return ids
