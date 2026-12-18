"""Direct-I/O index for the original V4.1 safetensors. Never maps tensor data."""

import json
from pathlib import Path


def _header(path):
    with path.open("rb") as fp:
        n = int.from_bytes(fp.read(8), "little")
        if n < 2 or n > 100_000_000 or n + 8 > path.stat().st_size:
            raise ValueError(f"bad safetensors header length in {path}")
        return n + 8, json.loads(fp.read(n))


def layout(path):
    """Return filenames, expert extents and Engram tables for dsv::Store.

    Safetensors offsets are relative to the end of a variable-length header.
    Weight and scale arrays are planar, and expert names may sort in *lexical*
    order on disk. Never infer one expert's location from its neighbour.
    """
    root = Path(path).resolve(strict=True)
    cfg = json.loads((root / "config.json").read_bytes())
    c = cfg.get("text_config", cfg)
    layers, count = c["num_hidden_layers"], c["n_routed_experts"]
    h, i = c["hidden_size"], c["moe_intermediate_size"]
    if min(h, i, layers, count) <= 0 or h % 32 or i % 32:
        raise ValueError("invalid MXFP4 expert dimensions")
    index = json.loads((root / "model.safetensors.index.json").read_bytes())[
        "weight_map"
    ]
    files = []
    opened = {}

    def extent(key, dtype, rows, cols):
        name = index[key]
        if name not in opened:
            if Path(name).name != name or not name.endswith(".safetensors"):
                raise ValueError(f"invalid shard name {name}")
            shard = root / name
            start, header = _header(shard)
            opened[name] = len(files), start, header, shard.stat().st_size
            files.append(str(shard))
        fid, start, header, limit = opened[name]
        tensor = header[key]
        a, b = tensor["data_offsets"]
        if (
            tensor["dtype"] != dtype
            or tensor["shape"] != [rows, cols]
            or a < 0
            or b - a != rows * cols
            or start + b > limit
        ):
            raise ValueError(f"invalid {key} metadata in {name}")
        return fid, start + a

    experts = []
    for layer in range(layers):
        for expert in range(count):
            stem = f"layers.{layer}.ffn.experts.{expert}."
            bases = []
            for part, dtype, pack in (("weight", "I8", 2), ("scale", "F8_E8M0", 32)):
                spans = [
                    extent(f"{stem}w{j + 1}.{part}", dtype, n, k // pack)
                    for j, (n, k) in enumerate(((i, h), (h, i), (i, h)))
                ]
                fid, start = spans[0]
                if spans != [(fid, start + j * h * i // pack) for j in range(3)]:
                    raise ValueError(f"expected consecutive w1,w2,w3 for {stem}{part}")
                bases.append((fid, start))
            if bases[0][0] != bases[1][0]:
                raise ValueError(f"split expert across shards: {stem}")
            experts.append([bases[0][0], bases[0][1], bases[1][1]])

    engrams = []
    for layer, rows in zip(
        c["engram_layer_ids"], c["engram_num_embeddings"], strict=True
    ):
        key = f"layers.{layer}.engram.embed."
        fid, w = extent(key + "weight", "F8_E4M3", rows, 256)
        sfid, s = extent(key + "scale", "F8_E8M0", rows, 8)
        if sfid != fid:
            raise ValueError(f"split Engram table across shards: {key}")
        engrams.append([layer, fid, w, s, rows])
    return files, experts, engrams
