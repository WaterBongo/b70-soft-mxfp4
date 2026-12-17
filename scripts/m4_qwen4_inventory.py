"""Inspect pinned Qwen4 metadata using exact HTTP range reads, without loading model code."""
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
from math import prod
from pathlib import Path
import re
import struct

import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry


REPO = "intel-ai/Qwen4-35B-A3B-MXFP4-AutoRound"
REV = "e93758b012550e2cdbfa338fde7f70b305f05ebc"
BASE = f"https://huggingface.co/{REPO}/resolve/{REV}/"
PREFIX = "model.language_model."
BYTES = {"I64": 8, "U8": 1, "BF16": 2, "F8_E4M3": 1}


def session():
    s = requests.Session()
    retries = Retry(total=4, backoff_factor=1, status_forcelist=(429, 500, 502, 503, 504))
    s.mount("https://", HTTPAdapter(max_retries=retries))
    return s


def header(name):
    def get(start, end):
        with conn.get(BASE+name, headers={"Range": f"bytes={start}-{end}"},
                      stream=True, timeout=60) as r:
            if r.status_code != 206:
                raise ValueError((name, r.status_code))
            span, size = r.headers["Content-Range"].split("/")
            if span != f"bytes {start}-{end}" or len(r.content) != end-start+1:
                raise ValueError((name, span))
            return r.content, int(size)
    with session() as conn:
        initial, size = get(0, 7)
        n, = struct.unpack("<Q", initial)
        assert 0 < n <= 32*1024*1024
        data, total = get(8, 7+n)
    assert total == size
    rows = json.loads(data)
    rows.pop("__metadata__", None)
    end = 0
    for t in sorted(rows.values(), key=lambda t: t["data_offsets"][0]):
        a, b = t["data_offsets"]
        assert end == a and b-a == prod(t["shape"])*BYTES[t["dtype"]]
        end = b
    assert end+8+n == size
    return name, dict(header_sha256=sha256(initial+data).hexdigest(), header_bytes=8+n,
                      total_bytes=size, tensors=len(rows)), rows


def classify(name):
    if name.startswith("model.visual."):
        return "vision"
    if name.startswith("mtp."):
        return "mtp"
    if name == "lm_head.weight":
        return "head"
    assert name.startswith(PREFIX), name
    if ".mlp.experts." in name:
        return "routed"
    if ".ngram_embedding.shard_" in name:
        return "ngram"
    if ".ple." in name:
        return "ple_other"
    if ".linear_attn." in name:
        return "linear_attention"
    if ".self_attn." in name:
        return "full_attention"
    if "hyper_connection" in name:
        return "hyper_connections"
    if ".mlp." in name:
        return "router_and_shared"
    if name.endswith("embed_tokens.weight"):
        return "embedding"
    raise ValueError(name)


def main():
    if not __debug__:
        raise RuntimeError("assertions required")
    hashes = {}
    with session() as conn:
        def metadata(name):
            r = conn.get(BASE+name, timeout=60)
            r.raise_for_status()
            hashes[name] = sha256(r.content).hexdigest()
            return r.json()
        config = metadata("config.json")
        index = metadata("model.safetensors.index.json")
    weights = index["weight_map"]
    files, tables, sizes = {}, {}, Counter()
    tensors = {}
    with ThreadPoolExecutor(max_workers=5) as pool:
        for shard, info, rows in pool.map(header, sorted(set(weights.values()))):
            files[shard] = info
            for key, t in rows.items():
                assert weights[key] == shard and key not in tensors
                tensors[key] = (t["dtype"], t["shape"])
                category = classify(key)
                a, b = t["data_offsets"]
                sizes[category] += b-a
                series = re.sub(r"(?<=[._])\d+(?=[.]|$)", "*", key)
                label = f"{series} {t['dtype']} {t['shape']}"
                tables[label] = tables.get(label, 0)+1
    assert tensors.keys() == weights.keys() and sum(sizes.values()) == index["metadata"]["total_size"]
    c = config["text_config"]
    h, i, e, layers = (c[k] for k in ("hidden_size", "moe_intermediate_size", "num_experts", "num_hidden_layers"))
    for layer in range(layers):
        for expert in range(e):
            for name, n, k in (("gate", i, h), ("up", i, h), ("down", h, i)):
                field = PREFIX+f"layers.{layer}.mlp.experts.{expert}.{name}_proj."
                assert tensors[field+"weight_packed"] == ("U8", [n, k//2])
                assert tensors[field+"weight_scale"] == ("U8", [n, k//32])
    text = sum(sizes.values())-sizes["vision"]-sizes["mtp"]
    per_expert = 3*h*i*17//32
    assert sizes["routed"] == per_expert*e*layers
    result = dict(repo=REPO, revision=REV, hashes=hashes, files=files, tensors=len(tensors),
                  shapes=tables, bytes=sizes, total_bytes=sum(sizes.values()), text_bytes=text,
                  text_without_routed_bytes=text-sizes["routed"], per_expert_bytes=per_expert,
                  capped_text_bytes=text-sizes["routed"]+(16+2*4)*layers*per_expert,
                  type=config["model_type"], text=c, blocks=Counter(c["layer_types"]))
    path = Path("benchmarks/m4_qwen4_inventory.json")
    path.write_text(json.dumps(result, indent=2, sort_keys=True)+"\n")
    print(path, len(files), len(tensors), sizes, result["blocks"])


if __name__ == "__main__":
    main()
