"""Untimed M5 replay with captured live routes and the locked output digests.

Count matrix payloads, including repeated expert tiles. KV reads are a
compulsory lower bound (unique K and V bytes per call), not DRAM counters.
"""
import argparse
from collections import Counter
from pathlib import Path
import json
import subprocess

import torch
from transformers import AutoTokenizer

from mxfp4_infer.speed import SpeedModel
from verifier import m5_speed_verifier as gate

KV = 48 * 4 * 128 * 2 * 2
EXPERT = 3 * 2048 * 768 * 17 // 32


def summarize(rows, weights):
    totals = Counter()
    groups = Counter()
    for pos, b, s, ids, tile in rows:
        assert ids.shape == (48, b*s, 8)
        assert ids.amin() >= 0 and ids.amax() < 128
        assert ids.sort().values.diff().amin() > 0
        counts = torch.zeros((48, 128), dtype=torch.int32)
        counts.scatter_add_(1, ids.flatten(1), torch.ones((48, b*s*8), dtype=torch.int32))
        distinct = torch.count_nonzero(counts).item()
        tiles = ((counts + tile - 1) // tile).sum().item()
        assert distinct <= tiles <= b * s * 48 * 8
        groups[s] += 1
        totals.update(calls=1, target_tokens=b*s, unique_expert_bytes=EXPERT*distinct,
                      expert_tile_bytes=EXPERT*tiles, attention=weights["attention"],
                      router=weights["router"], head=weights["head"],
                      norm_parameters=weights["norms"], embedding_rows=b*s*2048*2,
                      kv_min_read=b*(pos+s)*KV, kv_write=b*s*KV)
    totals["unique_matrix_bytes"] = sum(totals[key] for key in (
        "unique_expert_bytes", "attention", "head", "router"))
    totals["issued_matrix_bytes"] = (totals["unique_matrix_bytes"] +
                                     totals["expert_tile_bytes"] - totals["unique_expert_bytes"])
    return dict(totals=dict(totals), target_lengths=dict(groups))


def replay(model, tok, mode, result, flush):
    weights = gate.weights(model, False)
    assert result["complete"] and result["passed"] and result["mode"] == mode
    assert result["weight_bytes"] == weights and not result["baseline"]
    assert result["commit"] == subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    for ref in result["rows"]:
        p, b, k, n = (ref[key] for key in ("prompt", "batch", "k", "tg"))
        prompt = (gate.code(tok, p, result["seed"]) if mode == "code" else
                  gate.m3_timing.prompts(tok, b, p, result["seed"]))
        assert gate.digest_ids(prompt) == ref["prompt_hash"]
        first = gate.prefill(model, prompt.to(model.device), flush)
        assert first.flatten().tolist() == ref["first"]
        captured = []
        forward = model.predict

        def record(x):
            pos = model.position
            pred = forward(x)
            captured.append((pos, x.size(0), x.size(1), model.native.last_routes.clone(),
                             model.native.last_tile))
            return pred

        model.predict = record
        try:
            ids, metrics = gate.generate(model, prompt[0].tolist(), first, n, k, False)
        finally:
            model.predict = forward
        assert len(captured) == metrics.get("calls", n)
        assert all(all(t[key] == v for key, v in metrics.items()) for t in ref["trials"])
        tail = ids[:, -1:].contiguous()
        outputs = [ids]
        for _ in range(2):
            tail = gate.full(model, tail).argmax(-1)
            outputs.append(tail)
        assert gate.digest_ids(torch.cat(outputs, dim=1)) == ref["output_with_suffix_hash"]
        data = summarize([(pos, a, s, x.cpu(), tile) for pos, a, s, x, tile in captured], weights)
        print(mode, p, n, k, data["totals"]["issued_matrix_bytes"] / (b*n), flush=True)
        yield dict(mode=mode, prompt=p, batch=b, k=k, tg=n, **data)


@torch.inference_mode()
def main(a):
    if not __debug__:
        raise RuntimeError("assertions required")
    torch.set_num_threads(4)
    model = SpeedModel(a.path)
    tok = AutoTokenizer.from_pretrained(str(a.path), local_files_only=True)
    flush = torch.empty(64 << 20, device=model.device, dtype=torch.uint8)
    rows = []
    for mode in ("b1", "b8", "b16", "code"):
        result = json.loads((a.root / (mode + ".json")).read_text())
        rows.extend(replay(model, tok, mode, result, flush))
    assert len(rows) == 36
    gate.m4.write(a.root / "traffic.json", dict(rows=rows, passed=True))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("path", type=Path)
    p.add_argument("root", type=Path)
    with torch.xpu.stream(torch.xpu.Stream()):
        main(p.parse_args())
