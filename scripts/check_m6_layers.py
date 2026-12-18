"""Supplementary real layer replay. Never substitutes for a locked result.

Layer 39 consumes layer 20's compressed keys/values and layer 36's selection.
Populate both from the exact same engine inputs before the isolated replay.
Also record the original 0,1,14,39 order as a control on the same outputs.
"""

import argparse
import fcntl
import json
import os
import sys
from pathlib import Path

from bench_m6 import LOCK, ROOT, check_digests, idle

sys.path.insert(0, str(ROOT))


def replay(model, ids, output):
    from verifier.m6_dsv41_verifier import Reference, compare

    ref = Reference.load(model)
    c = ref.cfg
    results = {}
    for key, order in (
        ("control", (0, 1, 14, 39)),
        ("with_sources", (0, 1, 14, 20, 36, 39)),
    ):
        ref.shared.clear()
        results[key] = {}
        for i in order:
            x, pre = output["inputs"][i]
            y, next_pre, routes = ref.block(i, ids, x, pre)
            state = compare(y, output["layers"][i])
            state["pre"] = compare(next_pre, output["pre"][i])
            state["changed_routes"] = int(
                (routes.sort(1).values != output["routes"][i].sort(1).values).sum()
            )
            state["ratio"] = c["compress_ratios"][i]
            state["cached_rows"] = len(ref.shared.get("kv", ()))
            results[key][i] = state
            print(key, i, state, flush=True)
    return results


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument(
        "--model",
        type=Path,
        default=Path.home() / "b70-mxfp4/models/DeepSeek-V4.1-Flash",
    )
    p.add_argument(
        "--baseline", type=Path, default=Path.home() / "b70-integration/dsv41-real"
    )
    a = p.parse_args()
    a.p = 128
    os.environ["ZE_ENABLE_TRACING_LAYER"] = "1"
    os.environ.setdefault("OMP_NUM_THREADS", "8")
    with LOCK.open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        hashes = check_digests()
        import torch
        from verifier.m6_dsv41_verifier import prompt, traced, audit
        from mxfp4_infer.dsv41 import Engine

        ids = torch.tensor(prompt(a)[:8])
        print("GT idle", idle())
        log = Path(str(a.out) + ".trace")
        with torch.inference_mode(), traced(log):
            model = Engine(a.model)
            output = model.run(ids.tolist(), detail=True)
            del model
        results = replay(a.model, ids, output)
        results.update(trace=audit([log]), hashes=hashes)
        if check_digests() != hashes:
            raise RuntimeError("changed build")
        results["passed"] = all(
            x["passed"] and x["pre"]["passed"] and not x["changed_routes"]
            for x in results["with_sources"].values()
        )
        with a.out.open("x") as f:
            json.dump(results, f, indent=2, allow_nan=False)
        if not results["passed"]:
            raise RuntimeError("supplementary replay failed")


if __name__ == "__main__":
    main()
