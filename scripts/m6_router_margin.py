"""Localize the first expert-set change between each pair of P128 captures.

Read-only CPU diagnostic. Replay captured inputs through attention in the
original matrix shapes. Stop at each router without reading routed experts.
Only CPU scores are reconstructed. The GPU capture contains expert IDs.
"""

import argparse
import json
import sys
from pathlib import Path

import torch
from torch.nn import functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from verifier.m6_dsv41_verifier import PROMPTS, digest, require
from verifier.m6_ieee import IEEEReference, sqrt32
from verifier.m6_reference import Reference
from verifier.m6_v2_verifier import CPU_HASHES, MODEL

GPU_HASH = "919ea746859f758af664a60a064614dca53938e83dfc195c4261724bd13b3cf5"


def capture(path):
    data = torch.load(path, mmap=True, map_location="cpu", weights_only=True)
    require(digest(data["ids"].int()) == PROMPTS[128], "incorrect P128 IDs")
    for key in ("layers", "pre", "routes"):
        require(len(data[key]) == 40, f"incomplete {key}")
    routes = torch.stack(tuple(data["routes"])).long()
    require(routes.shape == (40, 128, 6), "wrong route shape")
    require(((routes >= 0) & (routes < 384)).all(), "invalid expert")
    require((routes.sort(-1).values.diff(dim=-1) > 0).all(), "duplicate expert")
    return data, routes


def first_flip(a, b):
    """Compare selected sets, independently of permutation within the top six."""
    changed = (a.sort(-1).values != b.sort(-1).values).any(-1)
    if not changed.any():
        return None
    layer, token = changed.nonzero()[0].tolist()
    old, new = set(a[layer, token].tolist()), set(b[layer, token].tolist())
    return {
        "layer": layer,
        "token": token,
        "lost": sorted(old - new),
        "gained": sorted(new - old),
        "tokens_changed_this_layer": changed[layer].nonzero().flatten().tolist(),
        "changed_rows_all_layers": int(changed.sum()),
    }


def router_inputs(base, model, data, wanted):
    class AtRouter(Exception):
        pass

    class Probe(base):
        def _moe(self, layer, x):
            raise AtRouter(x)

    ref = Probe.load(model)
    ids = data["ids"].long()
    x = ref.w["embed.weight"][ids].unsqueeze(1).expand(-1, 4, -1)
    pre = torch.zeros(len(ids), 4)
    pre[:, 0] = 1
    # Each block receives its own captured inputs while previous calls publish
    # the KV and index dependencies in this reference's private shared state.
    for i in range(max(wanted) + 1):
        if i:
            x, pre = data["layers"][i - 1], data["pre"][i - 1]
        try:
            ref.block(i, ids, x, pre)
        except AtRouter as stop:
            if i in wanted:
                key = f"layers.{i}.ffn.gate."
                yield i, stop.args[0], ref.w[key + "weight"], ref.w[key + "bias"]
        else:
            raise RuntimeError("reference did not enter MoE")
        ref.w.handles.clear()


def fp32_index(t):
    """Count representable FP32 steps, merging the two signed zeros."""
    require(t.dtype == torch.float32 and torch.isfinite(t), "invalid boundary score")
    bits = int(t.view(torch.int32))
    return bits if bits >= 0 else -(1 << 31) - bits


def top(scores):
    return scores.argsort(dim=1, descending=True, stable=True)[:, :7]


def boundary(scores, indices, row, competitors):
    order = indices[row].tolist()
    a, b = scores[row, order[5]], scores[row, order[6]]
    return {
        "top7": order,
        "score_6": float(a),
        "score_7": float(b),
        "gap": float(a) - float(b),
        "fp32_steps": fp32_index(a) - fp32_index(b),
        "exact_tie": bool(a == b),
        "changed_expert_scores": {e: float(scores[row, e]) for e in competitors},
    }


def score_controls(x, weight, bias, ieee, captured):
    """Change only the last root or only the gate dot-product precision."""
    root, other = (sqrt32, torch.sqrt) if ieee else (torch.sqrt, sqrt32)
    mass = F.softplus(F.linear(x.float(), weight.float()))
    scores = root(mass) + bias
    order = top(scores)
    require(
        torch.equal(order[:, :6], captured), "CPU replay did not match captured routes"
    )
    alternate = other(mass) + bias
    wide = root(F.softplus(F.linear(x.double(), weight.double()).float())) + bias
    return {
        "as_captured": (scores, order),
        "swap_only_gate_sqrt": (alternate, top(alternate)),
        "fp64_gate_dot_to_fp32": (wide, top(wide)),
    }


@torch.inference_mode()
def inspect(args):
    runs, routes, hashes = {}, {}, {}
    for name in ("default", "ieee", "gpu"):
        runs[name], routes[name] = capture(getattr(args, name))
        hashes[name] = digest(runs[name]["logits"])
    require(hashes["default"] == CPU_HASHES["logits"], "wrong default CPU reference")
    require(hashes["gpu"] == GPU_HASH, "unexpected GPU logits")
    pairs = [("default", "ieee"), ("gpu", "ieee"), ("gpu", "default")]
    flips = {f"{a}_to_{b}": first_flip(routes[a], routes[b]) for a, b in pairs}
    events = {}
    wanted = set()
    for flip in flips.values():
        if flip is None:
            continue
        i, t = flip["layer"], flip["token"]
        wanted.add(i)
        events[i, t] = {
            "layer": i,
            "token": t,
            "gpu_top6": routes["gpu"][i, t].tolist(),
        }
    inputs = {}
    for name, base in (("default", Reference), ("ieee", IEEEReference)):
        if not wanted:
            break
        for layer, x, weight, bias in router_inputs(
            base, args.model, runs[name], wanted
        ):
            tests = score_controls(x, weight, bias, name == "ieee", routes[name][layer])
            for (i, t), item in events.items():
                if i != layer:
                    continue
                selected = [set(r[i, t].tolist()) for r in routes.values()]
                ids = sorted(set.union(*selected) - set.intersection(*selected))
                item[name] = {k: boundary(*v, t, ids) for k, v in tests.items()}
                if name == "default":
                    inputs[i, t] = x[t].clone()
                else:
                    item["different_cpu_router_inputs"] = int(
                        (x[t] != inputs[i, t]).sum()
                    )
                    item["router_input_width"] = x.shape[1]
    return {
        "logits_sha256": hashes,
        "threads": torch.get_num_threads(),
        "first_set_changes": flips,
        "boundaries": [events[key] for key in sorted(events)],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("default", "ieee", "gpu", "out"):
        parser.add_argument("--" + name, required=True, type=Path)
    parser.add_argument("--model", default=MODEL, type=Path)
    args = parser.parse_args()
    report = inspect(args)
    with args.out.open("x") as f:
        json.dump(report, f, indent=2, allow_nan=False)
        f.write("\n")
    print(json.dumps(report["first_set_changes"]))


if __name__ == "__main__":
    main()
