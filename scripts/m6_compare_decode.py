"""Measure exact GPU logits on P128 and all 128 stock continuation inputs.

Run once for each isolated production extension. Output hashes cover FP32
rows, including P128 prefill and decode. No teacher token is scored twice.
"""

import argparse
import fcntl
import sys
from pathlib import Path

import numpy as np
import torch
from bench_m6 import LOCK, ROOT, cold, idle, save


def run(a):
    sys.path[:0] = [str(a.source), str(ROOT)]
    from mxfp4_infer.dsv41 import Engine, _engine
    from verifier import m6_v2_verifier as v2

    native = Path(_engine.__file__).resolve()
    v2.require(
        native.parent == (a.source / "mxfp4_infer/dsv41").resolve(), "wrong extension"
    )
    ids, truth = v2.prompt(a.model, a.corpus)
    (archived,) = (a.baseline / "runs").glob("p128-parity*-stock/logits.f32")
    v2.require(v2.sha(archived) == v2.v1.GOLD[128], "wrong stock inputs")
    history = np.fromfile(archived, "<f4").reshape(129, -1).argmax(1).tolist()
    record = {
        "extension": v2.sha(native),
        "cpu_cold": False,
        "evicted": sum(cold(a.model)[-1].values()),
        "idle": idle(),
    }
    engine = Engine(a.model)
    full = engine.run(ids.tolist(), detail=True)
    del full["inputs"]
    full["ids"] = ids
    result = v2.score(full["logits"], truth)
    record.update(sha256=result["sha256"], ppl=result["ppl"])
    if a.capture:
        a.capture.mkdir(exist_ok=False)
        torch.save(full, a.capture / "oracle.pt")
    rows = [full["logits"][-1]]
    for i, token in enumerate(history[:-1]):
        rows.append(engine.run([token], start=128 + i)["logits"][-1])
    x = torch.stack(rows)
    v2.require(x.shape == (129, 129280) and torch.isfinite(x).all(), "bad decode")
    record.update(
        rows=v2.digest(x),
        row_hashes=[v2.digest(row) for row in rows],
        ids=x.argmax(-1).tolist(),
    )
    if a.compare:
        import json

        base = json.loads(a.compare.read_bytes())
        record.update(
            changed_rows=[
                i
                for i, h in enumerate(record["row_hashes"])
                if h != base["row_hashes"][i]
            ],
            same_prefill=base["sha256"] == record["sha256"],
        )
    save(a.out, record)
    print(record["sha256"], record["rows"], record.get("changed_rows", []), flush=True)
    if a.compare:
        v2.require(
            record["same_prefill"] and not record["changed_rows"], "logits changed"
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source", type=Path, default=ROOT)
    p.add_argument(
        "--model",
        type=Path,
        default=Path.home() / "b70-mxfp4/models/DeepSeek-V4.1-Flash",
    )
    p.add_argument(
        "--corpus",
        type=Path,
        default=Path.home() / "b70-mxfp4/models/m4-corpus/test.txt",
    )
    p.add_argument(
        "--baseline", type=Path, default=Path.home() / "b70-integration/dsv41-real"
    )
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--capture", type=Path)
    p.add_argument("--compare", type=Path)
    args = p.parse_args()
    with LOCK.open("a") as lock, torch.inference_mode():
        fcntl.flock(lock, fcntl.LOCK_EX)
        run(args)
