"""Supplemental public API gate and timing, with the locked M2 oracle and timer."""
import argparse
import json
from pathlib import Path
import sys

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from verifier import m2_moe_verifier as v
from mxfp4_moe.routed import Experts, Route


def one_case(weights, name, dims, kind, batch, dt, seed, flush):
    e, h, inter = dims
    bank = Experts(e, h, inter, weights[0][2], weights[1][2])
    ids = v.routing(e, batch, kind, seed)
    ids_gpu = ids.to(v.DEVICE)
    route = Route(ids_gpu, e, v.DEVICE)
    perm = ids.flatten().argsort(stable=True)
    tokens = (perm // ids.shape[1]).to(v.DEVICE)
    torch.manual_seed(seed + 1)
    x = torch.randn((batch, h), dtype=v.DTYPES[dt], device=v.DEVICE)
    coeff = torch.randn(ids.shape, device=v.DEVICE).softmax(1)
    count = tuple(ids.flatten().bincount(minlength=e).tolist())
    active = sum(c > 0 for c in count)
    chosen = route.bf16_plan if dt == "bf16" else route.plan
    assert count == chosen.counts
    label = f"Route/{name}/{kind}{batch}/{dt}"
    y = x.index_select(0, tokens)
    _, _, output = v.oracle(y, weights, count)
    target = torch.zeros((batch, h), device=v.DEVICE)
    target.index_add_(0, tokens, output * coeff.view(-1, 1).index_select(0, perm.to(v.DEVICE)))

    def layer():
        return route(x, bank, coeff)

    rel = v.check(layer(), target, label)
    launches = v.probe(label, layer)
    assert launches == (6 if chosen.fused else 9)
    unique = active * 3 * inter * h * 17 // 32
    info = dict(geometry=name, kind=kind, b=batch, dt=dt, active=active,
                backend="fused" if chosen.fused else "bucketed", unique_bytes=unique,
                launches=launches, spill=0, max_rel=rel)
    if flush is not None:
        us = v.measure(layer, flush)
        info.update(us=us, bw=unique / (us * 1e3))
        # Include the explicit top-k index transfer, sort and plan construction.
        # Routing logits and selection of experts remain outside this interval.
        info["with_plan_us"] = v.measure(lambda: Route(ids_gpu, e, v.DEVICE)(x, bank, coeff), flush)
        if kind == "spec":
            singles = [Route(row[None, :], e, v.DEVICE) for row in ids]
            pieces = list(zip(singles, x.split(1), coeff.split(1)))

            def ungrouped():
                return torch.cat([r(a, bank, c) for r, a, c in pieces])
            v.check(ungrouped(), target, label + "/naive")
            v.probe(label + "/naive", ungrouped)
            info["naive_us"] = v.measure(ungrouped, flush)
    print("PASS", label, info)
    return info


@torch.no_grad()
def run(args):
    if not __debug__:
        raise RuntimeError("Requires assertions")
    print("seed", args.seed, "full-output validation")
    rows = []
    with torch.xpu.stream(torch.xpu.Stream()):
        flush = None if args.audit else torch.empty(v.L2_FLUSH_BYTES, device=v.DEVICE, dtype=torch.uint8)
        for i, (name, dims) in enumerate(v.GEOMETRIES.items()):
            torch.xpu.empty_cache()
            weights = v.make_weights(*dims, args.seed + 10 + 2*i)
            for j, (kind, b) in enumerate(v.REGIMES):
                for dt in v.DTYPES:
                    rows.append(one_case(weights, name, dims, kind, b, dt,
                                         args.seed + i*100 + j, flush))
            del weights
    torch.xpu.synchronize()
    assert len(rows) == 28
    args.output.write_text(json.dumps(rows, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    parser.add_argument("--seed", type=int, default=20261217)
    parser.add_argument("--audit", action="store_true")
    run(parser.parse_args())
