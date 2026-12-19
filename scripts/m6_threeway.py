"""Read-only P128 three-way replay analysis plus four-window token scoring."""

import argparse
import json
import math
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from m6_windows import windows

from verifier import m6_v2_verifier as v2
from verifier.m6_dsv41_verifier import compare, digest, require
from verifier.m6_ieee import rsqrt32, sqrt32


def load(path):
    return torch.load(path, weights_only=True, mmap=True, map_location="cpu")


def comparison(control, trial, truth):
    result = compare(control["logits"], trial["logits"])
    result.pop("passed")
    result["top1_diffs"] = int(
        (trial["logits"].argmax(1) != control["logits"].argmax(1)).sum()
    )
    result["ppl_delta_percent"] = 100 * (
        v2.score(trial["logits"], truth)["ppl"]
        / v2.score(control["logits"], truth)["ppl"]
        - 1
    )
    blocks = []
    for i in range(40):
        ref, cur = control["routes"][i], trial["routes"][i]
        require(ref.shape == cur.shape == (128, 6), "route shape")
        lost = (ref[:, :, None] != cur[:, None, :]).all(2).sum(1)
        vals = compare(control["layers"][i], trial["layers"][i])
        vals.pop("passed")
        tokens = lost.nonzero().flatten().tolist()
        blocks.append(
            dict(
                layer=i,
                **vals,
                replaced=int(lost.sum()),
                changed_tokens=tokens,
                bf16_diffs=int((control["layers"][i] != trial["layers"][i]).sum()),
            )
        )
    result.update(
        first_flip=next((d["layer"] for d in blocks if d["replaced"]), None),
        replaced=sum(d["replaced"] for d in blocks),
        layers=blocks,
    )
    return result


def roots(x):
    def check(a, b):
        gap = (a.view(torch.int32) - b.view(torch.int32)).abs()
        return {"different": int(gap.count_nonzero()), "max_ulp": int(gap.max())}

    return {
        "count": x.numel(),
        "sqrt": check(x.sqrt(), sqrt32(x)),
        "rsqrt": check(torch.rsqrt(x), rsqrt32(x)),
        "two_roundings": check(1.0 / sqrt32(x), rsqrt32(x)),
    }


def pooled(scores):
    losses = [n for s in scores for n in s["nll_nats"]]
    return {
        "count": len(losses),
        "correct": sum(s["correct"] for s in scores),
        "ppl": math.exp(math.fsum(losses) / len(losses)),
        "sha256": [s["sha256"] for s in scores],
    }


@torch.inference_mode()
def analyze(a):
    prompts, truth, meta = windows(a)
    default = v2.load_cpu(a.default, prompts[0].long())
    gpu = load(a.gpu / "oracle.pt")
    require(torch.equal(gpu["ids"], default["ids"]), "different prompt")
    ids = load(a.cpu / "ieee0/oracle.pt")
    expected = "919ea746859f758af664a60a064614dca53938e83dfc195c4261724bd13b3cf5"
    require(digest(gpu["logits"]) == expected, "incorrect GPU capture")
    results = {}
    for label, left, right in [
        ("m6_gpu_vs_cpu_ieee", gpu, ids),
        ("cpu_default_vs_cpu_ieee", default, ids),
        ("m6_gpu_vs_cpu_default", gpu, default),
    ]:
        results[label] = comparison(right, left, truth[0])
        print(label, {k: v for k, v in results[label].items() if k != "layers"})
    scores = {"cpu_ieee": [], "m6_gpu": [], "stock": []}
    captures = {}
    for engine, folder in [("m6_gpu", "m6"), ("stock", "stock")]:
        p = a.windows / folder
        record = json.loads((p / "result.json").read_bytes())
        logit_file = p / "logits.f32"
        require(
            record["input"] == meta and record["logits"] == v2.sha(logit_file),
            "archive mismatch",
        )
        require(logit_file.stat().st_size == 4 * 128 * v2.VOCAB * 4, "archive length")
        captures[engine] = torch.from_file(
            str(logit_file), size=4 * 128 * v2.VOCAB, dtype=torch.float32
        ).reshape(4, 128, -1)
    require(digest(captures["m6_gpu"][0]) == expected, "GPU window mismatch")
    receipt = []
    for i in range(4):
        d = load(a.cpu / f"ieee{i}/oracle.pt")
        require(torch.equal(d["ids"], prompts[i]), "CPU mismatch")
        for key, records in scores.items():
            logits = d["logits"] if key == "cpu_ieee" else captures[key][i]
            records.append(v2.score(logits, truth[i]))
        receipt.append(
            dict(
                window=i,
                **{
                    key: {k: row[-1][k] for k in ["ppl", "correct", "sha256"]}
                    for key, row in scores.items()
                },
            )
        )
    out = {
        "input": meta,
        "root_check": roots(torch.rand(1024, generator=torch.Generator().manual_seed(0))),
        "cpu_default": v2.score(default["logits"], truth[0]),
        "comparisons": results,
        "windows": receipt,
        "pooled": {k: pooled(s) for k, s in scores.items()},
    }
    print("pooled", {k: v["ppl"] for k, v in out["pooled"].items()})
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("default", "cpu", "gpu", "windows", "out"):
        p.add_argument("--" + key, type=Path, required=True)
    p.add_argument("--model", type=Path, default=v2.MODEL)
    p.add_argument("--corpus", type=Path, default=v2.CORPUS)
    p.add_argument(
        "--baseline", type=Path, default=Path.home() / "b70-integration/dsv41-real"
    )
    args = p.parse_args()
    v2.save(args.out, analyze(args))
