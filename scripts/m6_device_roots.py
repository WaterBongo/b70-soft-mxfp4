"""Replay the CPU model through the layer-1 router with only root ops on B70.

No production extension is loaded. Use the same precise SYCL flags and the
same reciprocal expression. Keep this AOT inventory separate from V3.
"""

import argparse
import fcntl
import json
import os
import re
import subprocess
import sys
from pathlib import Path

import torch
import yaml
from bench_m6 import LOCK, ROOT, idle
from m6_root_split import replay, two_roundings
from m6_router_margin import GPU_HASH, capture

from verifier.m6_dsv41_verifier import digest, require, traced
from verifier.m6_ieee import rsqrt32, sqrt32
from verifier.m6_v2_verifier import MODEL, sha


def build(folder):
    dump = folder / "igc"
    dump.mkdir()
    includes = subprocess.check_output(
        [sys.executable, "-m", "pybind11", "--includes"], text=True
    ).split()
    args = [
        "icpx",
        "-std=c++20",
        "-O3",
        "-fPIC",
        "-fsycl",
        "-fsycl-targets=spir64_gen",
        "-fno-fast-math",
        "-ffp-contract=off",
        "-foffload-fp32-prec-div",
        "-foffload-fp32-prec-sqrt",
        "-Icsrc",
        *includes,
        "scripts/m6_device_roots.cpp",
        "-shared",
        "-Xs",
        "-device bmg_g31 -options -cl-fp32-correctly-rounded-divide-sqrt",
        "-o",
        str(folder / "_m6_roots.so"),
    ]
    subprocess.run(
        args,
        env=dict(os.environ, IGC_ShaderDumpEnable="1", IGC_DumpToCustomDir=str(dump)),
        cwd=ROOT,
        check=True,
    )
    kernels = [
        k
        for f in dump.rglob("*.zeinfo")
        for k in yaml.safe_load(f.read_text())["kernels"]
    ]
    regs = {k["name"]: k["execution_env"]["grf_count"] for k in kernels}
    require(len(regs) == 2 and set(regs.values()) == {128}, "probe AOT inventory")
    return regs


def distance(a, b):
    # Inputs and results are nonnegative, so the FP32 bit encoding is monotone.
    d = (a.contiguous().view(torch.int32) - b.contiguous().view(torch.int32)).abs()
    return {"different": int(d.count_nonzero()), "max_ulp": int(d.max())}


def measure(operation, x, reciprocal):
    require(x.dtype == torch.float32 and x.device.type == "cpu", "expected CPU FP32")
    require(
        torch.isfinite(x).all() and (x > 0 if reciprocal else x >= 0).all(), "domain"
    )
    y = torch.from_numpy(operation(x.contiguous().view(-1).numpy())).view_as(x)
    require(torch.isfinite(y).all(), "nonfinite probe result")
    ieee = rsqrt32(x) if reciprocal else sqrt32(x)
    default = x.rsqrt() if reciprocal else x.sqrt()
    fp32 = two_roundings(x) if reciprocal else ieee
    return y, {
        "operation": "inv_sqrt" if reciprocal else "sqrt",
        "values": x.numel(),
        "input_sha256": digest(x),
        "device_sha256": digest(y),
        "vs_cpu_default": distance(y, default),
        "vs_cpu_ieee": distance(y, ieee),
        "vs_fp32_sequence": distance(y, fp32),
    }


def audit(log, inventory, expected):
    names = []
    for line in log.read_text().splitlines():
        if line.startswith("ZE_METADATA"):
            m = re.fullmatch(
                r"ZE_METADATA spill=0 private=\d+ local=\d+ simd=16 name=(\S+)", line
            )
            require(m, f"invalid launch {line}")
            names.append(m[1])
    require(set(names) == set(inventory) and len(names) == expected, "trace coverage")
    return {"grf": inventory, "launches": len(names), "spill": 0, "sha256": sha(log)}


@torch.inference_mode()
def run(a):
    root = ROOT / "benchmarks/m6_v3_results"
    baseline = json.loads((root / "root_split.json").read_text())
    data, routes = capture(a.gpu)
    require(digest(data["logits"]) == GPU_HASH, "wrong original engine capture")
    require(digest(data["ids"].int()) == baseline["prompt_sha256"], "wrong prompt")
    require(torch.get_num_threads() == baseline["threads"], "use eight CPU threads")
    regs = build(a.out)
    sys.path.insert(0, str(a.out))
    import _m6_roots

    log = a.out / "probe.trace"
    result = {"gpu_logits": GPU_HASH, "gt_idle": idle(), "torch": torch.__version__}
    calls = []
    with traced(log):
        probe = _m6_roots.Probe()
        result["device"] = probe.name
        x = torch.rand(1024, generator=torch.Generator().manual_seed(0))
        result["random"] = [
            measure(probe.sqrt, x, False)[1],
            measure(probe.inv_sqrt, x, True)[1],
        ]

        def root(x, reciprocal):
            op = probe.inv_sqrt if reciprocal else probe.sqrt
            y, row = measure(op, x, reciprocal)
            calls.append(row)
            return y

        replayed, _, _ = replay(
            a.model,
            data["ids"].long(),
            lambda x: root(x, False),
            lambda x: root(x, True),
        )
    result["trace"] = audit(log, regs, len(calls) + 2)
    result["calls"] = calls
    result["replay_sha256"] = {k: digest(t) for k, t in replayed.items()}
    result["matches_cpu_controls"] = [
        name
        for name, control in baseline["runs"].items()
        if result["replay_sha256"] == control["sha256"]
    ]
    result["gpu_route_set_diffs"] = [
        int(
            (replayed[f"routes{i}"].sort(1).values != routes[i].sort(1).values)
            .any(1)
            .sum()
        )
        for i in (0, 1)
    ]
    result["gpu_layer0_bf16_diffs"] = int(
        (
            replayed["layer0"].view(torch.int16) != data["layers"][0].view(torch.int16)
        ).sum()
    )
    result["totals"] = {}
    for op in ("sqrt", "inv_sqrt"):
        subset = [c for c in calls if c["operation"] == op]
        require(subset, "missing root operation")
        result["totals"][op] = {
            "calls": len(subset),
            "values": sum(c["values"] for c in subset),
            **{
                ref: {
                    "different": sum(c[ref]["different"] for c in subset),
                    "max_ulp": max(c[ref]["max_ulp"] for c in subset),
                }
                for ref in ("vs_cpu_default", "vs_cpu_ieee", "vs_fp32_sequence")
            },
        }
    (a.out / "result.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({k: v for k, v in result.items() if k != "calls"}, indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--gpu", type=Path, required=True, help="original P128 oracle.pt")
    p.add_argument("--model", type=Path, default=MODEL)
    args = p.parse_args()
    args.out = args.out.resolve()
    args.out.mkdir(exist_ok=False, parents=True)
    with LOCK.open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        subprocess.run(
            ["sha256sum", "--quiet", "-c", "verifier/M6_V3_VERIFIER.sha256"],
            cwd=ROOT,
            check=True,
        )
        run(args)
