"""CPU-only capture. Hold the shared lock across simultaneous CPU windows."""

import argparse
import os
import resource
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from m6_windows import windows
from verifier import m6_v2_verifier as v2
from verifier.m6_ieee import IEEEReference
from verifier.m6_reference import _mix


@torch.inference_mode()
def capture(a):
    inputs, targets, meta = windows(a)
    ids, truth = inputs[a.window].long(), targets[a.window]
    a.out.mkdir(exist_ok=False, parents=True)
    t = time.monotonic()
    ref = IEEEReference.load(a.model)
    h = ref.w["embed.weight"][ids].unsqueeze(1).expand(-1, 4, -1)
    pre = torch.zeros(len(ids), 4)
    pre[:, 0] = 1
    data = dict(ids=ids, layers=[], pre=[], routes=[])
    for i in range(ref.cfg["num_hidden_layers"]):
        h, pre, r = ref.block(i, ids, h, pre)
        ref.w.handles.clear()
        data["layers"].append(h)
        data["pre"].append(pre)
        data["routes"].append(r)
        print(a.window, i, round(time.monotonic() - t, 2), flush=True)
    y = ref._rms(_mix(h, pre), "norm")
    data["logits"] = torch.nn.functional.linear(y.float(), ref.w["head.weight"].float())
    result = dict(
        input=meta,
        window=a.window,
        seconds=time.monotonic() - t,
        threads=torch.get_num_threads(),
        peak_rss_gib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20,
        torch=torch.__version__,
        cpu=v2.score(data["logits"], truth),
        oracle=v2.sha(Path("verifier/m6_ieee.py")),
        base=v2.sha(Path("verifier/m6_reference.py")),
    )
    torch.save(data, a.out / "oracle.pt")
    v2.save(a.out / "result.json", result)
    print(a.window, result["cpu"]["ppl"])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", type=Path, default=v2.MODEL)
    p.add_argument("--corpus", type=Path, default=v2.CORPUS)
    p.add_argument("--window", type=int, choices=range(4), required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument(
        "--baseline", type=Path, default=Path.home() / "b70-integration/dsv41-real"
    )
    capture(p.parse_args())
