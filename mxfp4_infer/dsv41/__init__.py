"""Single-sequence V4.1 text inference on a B70 with a local checkpoint."""

import json
import math
from pathlib import Path

import torch
from safetensors.torch import load_file

from .storage import layout, _header


def _rotations(config, capacity):
    """Build the two RoPE tables once using the host tensor math library."""
    width = config["qk_rope_head_dim"]
    pairs = torch.arange(width // 2, dtype=torch.float32, device="cpu")
    pos = torch.arange(capacity, dtype=torch.float32, device="cpu")
    tables = []
    for key in ("rope_theta", "compress_rope_theta"):
        theta = config[key]
        freq = 1 / (theta ** (pairs * (2 / width)))
        if key == "compress_rope_theta":
            spec = config["rope_scaling"]

            def boundary(beta):
                ratio = spec["original_max_position_embeddings"] / (math.tau * beta)
                return width * math.log(ratio) / (2 * math.log(theta))

            lo = max(0, math.floor(boundary(spec["beta_fast"])))
            hi = min(width - 1, math.ceil(boundary(spec["beta_slow"])))
            native = 1 - ((pairs - lo) / max(hi - lo, 0.001)).clamp(0, 1)
            freq = native * freq + (1 - native) * (freq / spec["factor"])
        angles = torch.outer(pos, freq)
        tables.append(torch.stack((angles.cos(), angles.sin()), dim=-1))
    return torch.stack(tables).numpy()


def _inventory(root, c):
    """Validate every dense view before passing byte offsets to native code."""
    h, i, v, nh, d, qr, groups, o, ni, di = [
        c[k]
        for k in (
            "hidden_size",
            "moe_intermediate_size",
            "vocab_size",
            "num_attention_heads",
            "head_dim",
            "q_lora_rank",
            "o_groups",
            "o_lora_rank",
            "index_n_heads",
            "index_head_dim",
        )
    ]
    expected = {
        "embed.weight": ("BF16", v, h),
        "head.weight": ("BF16", v, h),
        "norm.weight": ("BF16", 1, h),
    }
    for layer, ratio in enumerate(c["compress_ratios"]):
        p = f"layers.{layer}."

        def add(key, n, k=1, dtype="BF16"):
            expected[p + key] = (dtype, n, k)

        def fp8(key, n, k):
            add(key + ".weight", n, k, "F8_E4M3")
            add(key + ".scale", n // 32, k // 32, "F8_E8M0")

        for kind in ("attn", "ffn"):
            add(kind + "_norm.weight", h)
            add(f"hc_{kind}_fn", 24, 4 * h, "F32")
            add(f"hc_{kind}_scale", 3, dtype="F32")
            add(f"hc_{kind}_base", 24, dtype="F32")
        add("attn.attn_sink", nh, dtype="F32")
        add("attn.q_norm.weight", qr)
        add("attn.kv_norm.weight", d)
        fp8("attn.wq_a", qr, h)
        fp8("attn.wq_b", nh * d, qr)
        fp8("attn.wkv", d, h)
        fp8("attn.wo_a", o * groups, nh * d // groups)
        fp8("attn.wo_b", h, o * groups)
        if layer in c["kv_source_layer_ids"]:
            add("attn.compressor.norm.weight", d)
            add("attn.compressor.wkv.weight", d, h)
            if ratio > 1:
                add("attn.compressor.wgate.weight", d, h)
            add("attn.indexer.wk.weight", di, d)
            add("attn.indexer.k_norm.weight", di)
        if layer in c["index_source_layer_ids"]:
            fp8("attn.indexer.wq_b", ni * di, qr)
            add("attn.indexer.weights_proj.weight", ni, h)
        if layer in c["engram_layer_ids"]:
            add("engram.q_weight", 4, h)
            add("engram.k_weight", 4, h)
            fp8("engram.wkv", 5 * h, 6144)
        add("ffn.gate.weight", 384, h)
        add("ffn.gate.bias", 384, dtype="F32")
        for role, n, k in (("w1", i, h), ("w2", h, i), ("w3", i, h)):
            fp8("ffn.shared_experts." + role, n, k)
    files = json.loads((root / "model.safetensors.index.json").read_bytes())[
        "weight_map"
    ]
    dense = {}
    for shard in sorted({files[key] for key in expected}):
        if Path(shard).name != shard:
            raise ValueError(shard)
        path = root / shard
        base, header = _header(path)
        for key, (dtype, n, k) in expected.items():
            if files[key] != shard:
                continue
            info = header[key]
            a, b = info["data_offsets"]
            width = {"BF16": 2, "F32": 4}.get(dtype, 1)
            shape = [n, k] if min(n, k) > 1 else [n * k]
            if (
                info["shape"] != shape
                or info["dtype"] != dtype
                or b - a != width * n * k
                or a < 0
                or base + b > path.stat().st_size
            ):
                raise ValueError(f"invalid tensor {key}")
            dense[key] = (dtype, n, k, str(path), base + a, b - a)
    return dense


def _host_slots(
    h,
    inter,
    requested,
    *,
    meminfo="/proc/meminfo",
    cgroup="/sys/fs/cgroup",
    membership="/proc/self/cgroup",
):
    """Size the direct I/O bank from available memory, including cgroup v2."""
    values = {}
    for line in Path(meminfo).read_text().splitlines():
        name, _, fields = line.partition(":")
        if name in ("MemAvailable", "MemTotal"):
            values[name] = int(fields.split()[0]) * 1024
    total, available = values["MemTotal"], values["MemAvailable"]
    root = Path(cgroup)
    # An unlimited leaf may live under a constrained session or slice.
    nodes = [root]
    for line in Path(membership).read_text().splitlines():
        if line.startswith("0::/"):
            for part in Path(line[4:]).parts:
                if part == "..":
                    break
                nodes.append(nodes[-1] / part)
            break
    for node in nodes:
        try:
            limit = (node / "memory.max").read_text().strip()
            if limit != "max":
                left = int(limit) - int((node / "memory.current").read_text())
                total, available = min(total, int(limit)), min(available, left)
        except FileNotFoundError:
            continue

    # Two aligned O_DIRECT regions allow a leading partial page each.
    def region(n):
        return ((n + 8190) // 4096) * 4096

    stride = region(3 * h * inter // 2) + region(3 * h * inter // 32)
    budget = min(total * 85 // 100, available - (8 << 30), 104 << 30)
    slots = min(budget // stride, 384 * 40)
    count = slots if requested is None else requested
    if not 384 <= count <= slots:
        raise ValueError("insufficient available RAM for requested expert residency")
    return count


class Engine:
    """Start a new sequence at position 0. Later chunks must be consecutive."""

    def __init__(
        self,
        path,
        force=-1,
        max_prefill=2048,
        capacity=4096,
        cpu_cold=False,
        vslots=None,
        hslots=None,
    ):
        from ._engine import Decoder

        root = Path(path).resolve(strict=True)
        c = json.loads((root / "config.json").read_bytes())["text_config"]
        # The official list also includes three DSpark prediction layers.
        c["compress_ratios"] = c["compress_ratios"][: c["num_hidden_layers"]]
        dims = tuple(
            c[k]
            for k in (
                "hidden_size",
                "moe_intermediate_size",
                "num_hidden_layers",
                "vocab_size",
                "num_attention_heads",
                "head_dim",
                "q_lora_rank",
                "o_groups",
                "o_lora_rank",
            )
        )
        fixed = dict(
            n_routed_experts=384,
            num_experts_per_tok=6,
            n_shared_experts=1,
            hc_mult=4,
            hc_sinkhorn_iters=20,
            hc_eps=1e-6,
            rms_norm_eps=1e-20,
            routed_scaling_factor=1.5,
            swiglu_limit=10,
            qk_rope_head_dim=64,
            index_n_heads=32,
            index_head_dim=128,
            scoring_func="sqrtsoftplus",
            topk_method="noaux_tc",
        )
        if (
            dims
            not in (
                (256, 128, 5, 512, 4, 128, 128, 2, 64),
                (5120, 2304, 40, 129280, 64, 512, 1280, 8, 1024),
            )
            or any(c[k] != v for k, v in fixed.items())
            or len(c["compress_ratios"]) != dims[2]
            or not 1 <= max_prefill <= min(capacity, 2048)
            or capacity > 4096
            or force not in (-1, 0, 1, 2)
        ):
            raise ValueError("unsupported V4.1 configuration")
        if dims[2] == 5:
            vslots = hslots = 5 * 384
        else:
            if force in (0, 1) or (
                vslots is not None and not 384 <= vslots <= 384 * 40
            ):
                raise ValueError("invalid VRAM residency")
            vslots = 0 if vslots is None else vslots
            hslots = _host_slots(dims[0], dims[1], hslots)
        metadata = {
            k.split(".")[-1]: t.reshape(-1).long().tolist()
            for k, t in load_file(root / "engram_meta.safetensors").items()
        }
        if (
            any(
                len(metadata[k]) != n
                for k, n in dict(
                    token_map=dims[3],
                    hash_primes=48,
                    hash_offsets=48,
                    hash_multipliers=8,
                    pad_id=1,
                ).items()
            )
            or min(metadata["hash_primes"]) < 1
        ):
            raise ValueError("invalid Engram sidecar")
        self._decoder = Decoder(
            c,
            _inventory(root, c),
            metadata,
            *layout(root),
            max_prefill,
            capacity,
            vslots,
            hslots,
            force,
            cpu_cold,
            _rotations(c, capacity),
        )

    def stats(self):
        return self._decoder.stats()

    def run(self, ids, start=0, detail=False, *, greedy=False):
        result = self._decoder.run(list(ids), start, detail, greedy)
        if greedy:
            return result
        result["logits"] = torch.from_numpy(result["logits"])
        if detail:

            def bf(a):
                return torch.from_numpy(a).view(torch.bfloat16)

            result["inputs"] = [
                (bf(x), torch.from_numpy(p)) for x, p in result["inputs"]
            ]
            result["layers"] = [bf(x) for x in result["layers"]]
            result["pre"] = [torch.from_numpy(p) for p in result["pre"]]
            result["routes"] = [torch.from_numpy(r).long() for r in result["routes"]]
        return result
