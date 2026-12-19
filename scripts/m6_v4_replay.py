"""Independent layer-by-layer audit of all four V4 WikiText-2 windows.

The release verdict comes from the locked suite. This repeat also measures
differences in BF16 residuals and FP32 pre-mixes, and counts the expert batch
sizes exercised by the real prompts. Supply the suite's cpu_ppl.json receipt.
"""

import argparse
import fcntl
import json
import os
from collections import Counter
from pathlib import Path

import torch
from bench_m6 import idle

from verifier import m6_v3_verifier as v3
from verifier import m6_v4_verifier as v4
from verifier.m6_dsv41_verifier import audit, digest, require, traced
from verifier.m6_v2_verifier import CORPUS, LOCK, MODEL, save, sha


def bitdiff(a, b):
    require(a.dtype == b.dtype and a.shape == b.shape, "tensor mismatch")
    integer = {torch.float32: torch.int32, torch.bfloat16: torch.int16}[a.dtype]
    return int((a.contiguous().view(integer) != b.contiguous().view(integer)).sum())


@torch.inference_mode()
def repeat(args):
    hashes = v4.identity()
    report = json.loads(args.receipt.read_bytes())
    require(report["hashes"] == hashes and report["mode"] == "cpu_ppl", "wrong receipt")
    prompts, targets = v3.windows(args.model, args.corpus)
    log = args.out.with_suffix(".trace")
    stats = Counter()
    rows = []
    fraction = idle()
    from mxfp4_infer.dsv41 import Engine

    with traced(log):
        engine = Engine(args.model)
        for i, ids in enumerate(prompts):
            ref = torch.load(
                args.cpu / f"ieee{i}/oracle.pt",
                mmap=True,
                weights_only=True,
                map_location="cpu",
            )
            require(torch.equal(ref["ids"], ids), "different prompt")
            require(digest(ref["logits"]) == v3.IEEE_HASHES[i], "CPU logits")
            require(
                digest(torch.stack(ref["routes"])) == v3.ROUTE_HASHES[i], "CPU routes"
            )
            gpu = engine.run(ids.tolist(), detail=True)
            expected = report["windows"][i]["gpu"]["sha256"]
            require(digest(gpu["logits"]) == expected, "GPU replay did not repeat")
            layers = []
            for layer in range(40):
                path = gpu["routes"][layer]
                stats.update(torch.bincount(path.flatten(), minlength=384).tolist())
                layers.append(
                    {
                        "layer": layer,
                        "residual": bitdiff(gpu["layers"][layer], ref["layers"][layer]),
                        "pre": bitdiff(gpu["pre"][layer], ref["pre"][layer]),
                        "route_slots": int((path != ref["routes"][layer]).sum()),
                    }
                )
            rows.append(
                {
                    "window": i,
                    "sha256": expected,
                    "logits": bitdiff(gpu["logits"], ref["logits"]),
                    "top1": int(
                        (gpu["logits"].argmax(-1) != ref["logits"].argmax(-1)).sum()
                    ),
                    "targets": len(targets[i]),
                    "totals": {
                        k: sum(r[k] for r in layers)
                        for k in ("residual", "pre", "route_slots")
                    },
                    "layers": layers,
                }
            )
            print(i, rows[-1]["totals"], flush=True)
            del ref, gpu
    require(hashes == v4.identity(), "build changed during replay")
    require(
        sum(stats.values()) == 160 * 384
        and sum(n * m for n, m in stats.items()) == 512 * 40 * 6,
        "missing assignments",
    )
    save(
        args.out,
        {
            "windows": rows,
            "expert_batch_histogram": dict(sorted(stats.items())),
            "hashes": hashes,
            "receipt_sha256": sha(args.receipt),
            "trace": audit([log]),
            "trace_sha256": sha(log),
            "gt_idle": fraction,
        },
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", type=Path, default=MODEL)
    p.add_argument("--corpus", type=Path, default=CORPUS)
    p.add_argument("--cpu", type=Path, default=v3.CPU)
    p.add_argument("--receipt", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    require(not args.out.exists(), "use a new receipt")
    os.environ["ZE_ENABLE_TRACING_LAYER"] = "1"
    with LOCK.open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        repeat(args)
