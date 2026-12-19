"""Run the two complete first CPU blocks under isolated reciprocal-root policies."""

import argparse
import fcntl
import json
import sys
from pathlib import Path

import torch
from bench_m6 import LOCK, ROOT

sys.path.insert(0, str(ROOT))
from m6_root_split import sqrt32, two_roundings
from m6_router_margin import GPU_HASH, capture
from m6_seed_controls import variant

from verifier.m6_dsv41_verifier import digest, require
from verifier.m6_v2_verifier import MODEL
from verifier.m6_v3_verifier import IEEE_HASHES


@torch.inference_mode()
def main(a):
    gpu, routes = capture(a.gpu)
    ieee, gold = capture(a.ieee)
    require(digest(ieee["logits"]) == IEEE_HASHES[0], "wrong CPU capture")
    require(digest(gpu["logits"]) == GPU_HASH, "wrong GPU capture")
    ids = gpu["ids"].long()
    require(torch.equal(ids, ieee["ids"]), "IDs")
    original = json.loads(
        (ROOT / "benchmarks/m6_v3_results/root_split.json").read_text()
    )["runs"]["two_roundings"]["sha256"]
    results = {}
    for method in ["_hc", "_rms", "_engram"]:
        ref = variant(sqrt32, two_roundings, method).load(MODEL)
        h = ref.w["embed.weight"][ids].unsqueeze(1).expand(-1, 4, -1)
        pre = torch.zeros(len(ids), 4)
        pre[:, 0] = 1
        rows = []
        for layer in range(2):
            h, pre, selection = ref.block(layer, ids, h, pre)
            ref.w.handles.clear()
            row = {
                "layer": layer,
                "bf16_sha256": digest(h),
                "pre_sha256": digest(pre),
                "routes_sha256": digest(selection),
                "matches_original_routes": digest(selection)
                == original[f"routes{layer}"],
            }
            for name, endpoint, route in [("gpu", gpu, routes), ("ieee", ieee, gold)]:
                row[name] = {
                    "elements": int(
                        (
                            h.view(torch.int16)
                            != endpoint["layers"][layer].view(torch.int16)
                        ).sum()
                    ),
                    "pre": int((pre != endpoint["pre"][layer]).sum()),
                    "tokens": (selection.sort(1).values != route[layer].sort(1).values)
                    .any(1)
                    .nonzero()
                    .flatten()
                    .tolist(),
                }
            rows.append(row)
        results[method] = rows
        print(method, [(r["gpu"], r["ieee"]) for r in rows], flush=True)
    with a.out.open("x") as f:
        json.dump(results, f, indent=2)
        f.write("\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--gpu", type=Path, required=True, help="P128 original GPU oracle.pt"
    )
    parser.add_argument(
        "--ieee", type=Path, required=True, help="P128 IEEE CPU oracle.pt"
    )
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    require(not args.out.exists(), "use a fresh output")
    with LOCK.open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        main(args)
