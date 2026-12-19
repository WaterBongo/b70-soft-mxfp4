"""Reproduce a single seed on a specific extension and compare CPU root policies.

This supplemental diagnostic does not replace mini. None of its control
variants participate in the locked verifier's decision.
"""

import argparse
import fcntl
import hashlib
import json
import sys
import tempfile
from pathlib import Path
from types import FunctionType

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.bench_m6 import LOCK, idle, save
from scripts.m6_root_split import VARIANTS, two_roundings
from verifier.m6_dsv41_verifier import BUILD, compare, digest, require
from verifier.m6_fixture import write_fixture
from verifier.m6_ieee import IEEEReference, rsqrt32, sqrt32
from verifier.m6_v2_verifier import sha


def variant(sqrt, rsqrt, only=None):
    def bind(f):
        op = rsqrt32 if f.__name__ == only else rsqrt
        return FunctionType(f.__code__, dict(f.__globals__, sqrt32=sqrt, rsqrt32=op))

    return type(
        "Control",
        (IEEEReference,),
        {
            k: bind(getattr(IEEEReference, k))
            for k in ("_moe", "_hc", "_engram", "_rms")
        },
    )


def forward(ref, ids):
    # Save selected attention indices and quantized compressed values at
    # every index producer, including the producer used by the append.
    snapshots = {}
    index = ref._index

    def record(path, layer, x, low, ratio):
        index(path, layer, x, low, ratio)
        snapshots[layer] = {k: ref.shared[k].clone() for k in ("selected", "kv")}

    ref._index = record
    try:
        return ref.forward(ids), snapshots
    finally:
        del ref._index


def attention_diffs(actual, control):
    return {
        i: {key: int((t != control[i][key]).sum()) for key, t in item.items()}
        for i, item in actual.items()
    }


def analyze(cpu, gpu):
    records = []
    for i, (a, b) in enumerate(zip(cpu["layers"], gpu["layers"], strict=True)):
        count = (a != b).flatten(1).sum(1)
        ids = cpu["routes"][i]
        other = gpu["routes"][i]
        changed = (
            (ids.sort(1).values != other.sort(1).values).any(1).nonzero().flatten()
        )
        records.append(
            {
                "differing_bf16": int(count.sum()),
                "affected_rows": {
                    int(j): int(count[j]) for j in count.nonzero().flatten()
                },
                "route_changes": {
                    int(j): {"cpu": ids[j].tolist(), "gpu": other[j].tolist()}
                    for j in changed
                },
                **compare(a, b),
            }
        )
    return records


@torch.inference_mode()
def run(a):
    sys.path.insert(0, str(a.source.resolve()))
    from mxfp4_infer.dsv41 import Engine, _engine

    lib = Path(_engine.__file__).resolve()
    require(lib.parent == (a.source / "mxfp4_infer/dsv41").resolve(), "wrong extension")
    result = {"extension": sha(lib), "seed": a.seed, "gt_idle": idle(), "policies": {}}
    with tempfile.TemporaryDirectory(dir=BUILD) as work:
        ids = write_fixture(work, a.seed)
        model = Engine(work, force=0, max_prefill=32, capacity=64)
        gpu = model.run(ids.tolist(), detail=True)
        step = model.run([int(ids[2])], start=len(ids), detail=True)
        signature = [
            digest(t)
            for row in (gpu, step)
            for t in [*row["layers"], *row["pre"], *row["routes"], row["logits"]]
        ]
        result["fingerprint"] = hashlib.sha256("".join(signature).encode()).hexdigest()
        result["signature"] = signature
        print(result["extension"], result["fingerprint"])
        policies = {"two_roundings": VARIANTS["two_roundings"], **VARIANTS}
        for method in ("_engram", "_rms", "_hc"):
            policies["single" + method] = (sqrt32, two_roundings, method)
        for k, roots in policies.items():
            ref = variant(*roots).load(Path(work))
            cpu, prefix_index = forward(ref, ids)
            append, full_index = forward(ref, torch.cat([ids, ids[2:3]]))
            if k == "two_roundings":
                base_index, base_full = prefix_index, full_index
                base_routes = append["routes"]
            layers = analyze(cpu, gpu)
            x = compare(cpu["logits"], gpu["logits"])
            y = compare(append["logits"][-1:], step["logits"])
            result["policies"][k] = {
                "layers": layers,
                "prefill": x,
                "append": y,
                "prefix_index_vs_two_roundings": attention_diffs(
                    prefix_index, base_index
                ),
                "full_index_vs_two_roundings": attention_diffs(full_index, base_full),
                "append_route_changes_vs_two_roundings": [
                    int((left.sort(-1).values != right.sort(-1).values).any(1).sum())
                    for left, right in zip(append["routes"], base_routes, strict=True)
                ],
                "append_route_diffs": [
                    int((a[-1].sort().values != b[-1].sort().values).any())
                    for a, b in zip(append["routes"], step["routes"], strict=True)
                ],
                "within_thresholds": all(d["passed"] for d in [*layers, x, y]),
            }
            print(
                k,
                [i["differing_bf16"] for i in layers],
                [list(i["route_changes"]) for i in layers],
                x["rel_l2"],
                y["rel_l2"],
            )
    if a.receipt:
        mini = json.loads(a.receipt.read_bytes())
        require(mini["seed"] == a.seed and mini["identical"], "wrong mini receipt")
        ieee = result["policies"]["ieee"]
        for tier in mini["tiers"]:
            require(
                tier["fingerprint"] == result["fingerprint"], "different engine output"
            )
            checks = [*ieee["layers"], ieee["prefill"], ieee["append"]]
            for check, actual in zip(tier["checks"], checks, strict=True):
                require(
                    all(actual[key] == value for key, value in check.items()),
                    "mini metrics changed",
                )
        result["mini_sha256"] = sha(a.receipt)
    require(not a.out.exists(), "use a fresh output path")
    save(a.out, result)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source", type=Path, default=ROOT)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument(
        "--receipt", type=Path, help="require an exact match to a locked mini receipt"
    )
    args = p.parse_args()
    with LOCK.open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        run(args)
