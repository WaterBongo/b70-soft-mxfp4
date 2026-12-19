"""P128 CPU root ablation. Hold the shared B70 lock during checkpoint reads.

Each replay runs from the embeddings through layer 0 and stops immediately
after selecting layer 1 experts. The three full captures are read-only.
"""

import argparse
import json
import sys
from pathlib import Path
from types import FunctionType

import torch
from torch.nn import functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.m6_router_margin import GPU_HASH, boundary, capture, top
from verifier.m6_dsv41_verifier import BUILD, digest, require
from verifier.m6_ieee import IEEEReference, rsqrt32, sqrt32
from verifier.m6_v2_verifier import CPU_HASHES, MODEL

IEEE_HASH = "2bda6b8d4977a603ae959bb21d1046626a7c43fbcae1c8c57aff83233a3ae2d3"


def two_roundings(x):
    # Model the sequence of operations in dsv41_reduce.hpp on the CPU.
    return torch.ones_like(x) / sqrt32(x)


VARIANTS = {
    "default": (torch.sqrt, torch.rsqrt),
    "sqrt_only": (sqrt32, torch.rsqrt),
    "rsqrt_only": (torch.sqrt, rsqrt32),
    "two_roundings": (sqrt32, two_roundings),
    "ieee": (sqrt32, rsqrt32),
}


def replay(model, ids, sqrt, rsqrt):
    # Bind the identical method bytecode to a private namespace. Never
    # assign to torch, module globals or methods on either reference class.
    def bind(fn):
        env = dict(fn.__globals__, sqrt32=sqrt, rsqrt32=rsqrt)
        return FunctionType(fn.__code__, env)

    experts = bind(IEEEReference._moe)

    class AtGate(Exception):
        pass

    class Probe(IEEEReference):
        _rms = bind(IEEEReference._rms)
        _hc = bind(IEEEReference._hc)
        _engram = bind(IEEEReference._engram)

        def _moe(self, layer, x):
            if layer == 0:
                return experts(self, layer, x)
            key = f"layers.{layer}.ffn.gate."
            logits = F.linear(x.float(), self.w[key + "weight"].float())
            scores = sqrt(F.softplus(logits)) + self.w[key + "bias"]
            raise AtGate(scores, top(scores))

    ref = Probe.load(model)
    h = ref.w["embed.weight"][ids].unsqueeze(1).expand(-1, 4, -1)
    pre = torch.zeros(len(ids), 4)
    pre[:, 0] = 1
    h, pre, r0 = ref.block(0, ids, h, pre)
    ref.w.handles.clear()
    try:
        ref.block(1, ids, h, pre)
    except AtGate as stop:
        scores, order = stop.args
        return (
            {"layer0": h, "pre0": pre, "routes0": r0, "routes1": order[:, :6]},
            scores,
            order,
        )
    raise RuntimeError("layer 1 router was not reached")


def differences(run, endpoint):
    truth = endpoint["layer0"]
    require(run["layer0"].shape == truth.shape == (128, 4, 5120), "residual shape")
    require(run["layer0"].dtype == truth.dtype == torch.bfloat16, "residual dtype")
    changed = run["layer0"].view(torch.int16) != truth.view(torch.int16)
    counts = changed.flatten(1).sum(1)
    info = {
        "layer0_bf16_differences": int(counts.sum()),
        "layer0_differences_by_token": {i: int(n) for i, n in enumerate(counts) if n},
        "layer0_rel_l2": float(
            (run["layer0"].double() - truth.double()).norm() / truth.double().norm()
        ),
        "pre0_fp32_differences": int(
            (run["pre0"].view(torch.int32) != endpoint["pre0"].view(torch.int32)).sum()
        ),
    }
    for key in ("routes0", "routes1"):
        old, new = endpoint[key], run[key]
        changed = (old.sort(1).values != new.sort(1).values).any(1)
        rows = {}
        for i in changed.nonzero().flatten().tolist():
            a, b = set(old[i].tolist()), set(new[i].tolist())
            rows[i] = {"lost": sorted(a - b), "gained": sorted(b - a)}
        info[key] = {"changed_tokens": len(rows), "endpoint_to_run": rows}
    return info


@torch.inference_mode()
def inspect(args):
    endpoints = {}
    hashes = {}
    for name, expected in (
        ("default", CPU_HASHES["logits"]),
        ("ieee", IEEE_HASH),
        ("gpu", GPU_HASH),
    ):
        ref, routes = capture(getattr(args, name))
        require(digest(ref["logits"]) == expected, f"wrong {name} capture")
        ids = ref["ids"].long()
        endpoints[name] = {
            "layer0": ref["layers"][0],
            "pre0": ref["pre"][0],
            "routes0": routes[0],
            "routes1": routes[1],
        }
        hashes[name] = {
            "logits": expected,
            **{k: digest(v) for k, v in endpoints[name].items()},
        }
    report = {
        "prompt_sha256": digest(ids.int()),
        "threads": torch.get_num_threads(),
        "torch": torch.__version__,
        "endpoint_sha256": hashes,
        "runs": {},
    }
    for name, (sqrt, rsqrt) in VARIANTS.items():
        run, scores, order = replay(args.model, ids, sqrt, rsqrt)
        actual = {k: digest(v) for k, v in run.items()}
        if name in endpoints:
            for k, value in actual.items():
                require(value == hashes[name][k], f"{name} differs from capture at {k}")
        comparisons = {k: differences(run, v) for k, v in endpoints.items()}
        events = {}
        for i in range(len(ids)):
            selected = [
                set(x["routes1"][i].tolist()) for x in (*endpoints.values(), run)
            ]
            competitors = sorted(set.union(*selected) - set.intersection(*selected))
            if competitors:
                events[i] = boundary(scores, order, i, competitors)
        report["runs"][name] = {
            "sqrt": sqrt.__name__,
            "rsqrt": rsqrt.__name__,
            "sha256": actual,
            "vs": comparisons,
            "layer1_boundaries": events,
        }
        print(
            name,
            {
                k: (m["layer0_bf16_differences"], list(m["routes1"]["endpoint_to_run"]))
                for k, m in comparisons.items()
            },
            flush=True,
        )
    return report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--default", type=Path, default=BUILD / "bisect/v15/cpu/oracle.pt")
    p.add_argument("--ieee", type=Path, default=BUILD / "v3/ieee0/oracle.pt")
    p.add_argument("--gpu", type=Path, default=BUILD / "v3/gpu0/oracle.pt")
    p.add_argument("--model", type=Path, default=MODEL)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    require(not args.out.exists(), "use a new output file")
    result = inspect(args)
    with args.out.open("x") as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
        stream.write("\n")


if __name__ == "__main__":
    main()
