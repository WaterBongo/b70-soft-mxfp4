"""Generate an M2-A comparison from a scored round with matching routes."""
import argparse
import json
import math
from pathlib import Path
from statistics import geometric_mean


ROOT = Path(__file__).resolve().parents[1]
VENDORS = ["onemkl_bf16", "torch_bf16"]
CANDIDATES = ["moe-tilemap", "moe-persistent", "moe-fused-swiglu", "moe-bucketed"]
BASELINE = ROOT / "benchmarks/m2_results/score-20261217T095047Z"


def rows(path, vendor):
    assert (path / "status.txt").read_text().strip() == "PASS"
    data = json.loads((path / "results.json").read_text())
    result = {}
    for r in data:
        key = (r["geometry"], r["kind"], r["b"], r["dt"])
        assert key not in result and r["spill"] == 0 and r["max_rel"] <= 1e-3
        assert r["active"] == sum(c > 0 for c in r["counts"])
        assert sum(r["counts"]) == r["rows"] == 8 * r["b"]
        h, i = (2048, 512) if key[0] == "small" else (4096, 1536)
        expected = 3 * h * i * 17 // 32 * r["active"]
        assert expected == r["unique_bytes"] and math.isfinite(r["us"]) and r["us"] > 0
        if not vendor:
            assert math.isclose(expected / (1e3 * r["us"]), r["bw"])
        result[key] = r
    assert len(result) == (14 if vendor else 28)
    return result


def line(*columns):
    print("| " + " | ".join(map(str, columns)) + " |")


def header(*columns):
    line(*columns)
    line(*["---"] * len(columns))


def label(key):
    g, kind, b, dt = key
    return f"{g} {kind} {b} {dt.upper()}"


def report(folder):
    ref = {v: rows((folder if (folder/v).exists() else BASELINE)/v, True) for v in VENDORS}
    names = [name for name in CANDIDATES if (folder/name).exists()]
    print("# B70 GPU-resident MoE · " + folder.name + "\n")
    print("Expert shapes are synthetic. Small uses 64 experts, H=2048 and I=512. "
          "Large uses 256 experts, H=4096 and I=1536. Both route top-8. "
          "Decode and prefill sizes are token counts and spec sizes are draft lengths.\n")
    print("Full layer medians include token gather, gate/up, SwiGLU, down and weighted token combine. "
          "They exclude plan construction, model loading and routing decisions. "
          "Each of 30 samples follows a synchronized 64 MiB flush. Each projection must be one launch. "
          "All scored calls require zero Level Zero spill bytes.\n")
    runs = {}
    header("Strategy", "Revision", "Gate", "GRF", "Spill", "Layer launches",
           "≥456 GB/s¹", "≥517 GB/s¹", "vs oneMKL²", "vs PyTorch²", "Peak rel L2")
    for name in names:
        tree = folder / name
        short = (tree / "commit.txt").read_text().strip()[:10]
        status = (tree / "status.txt").read_text().strip()
        if status != "PASS":
            line(name, short, status, *["—"]*8)
            continue
        data = runs[name] = rows(tree, False)
        assert (tree / "grf.txt").read_text().strip() == "128"
        for k, row in data.items():
            for v in VENDORS:
                assert ref[v][k[:3]+("bf16",)]["counts"] == row["counts"]
        timed = [r["bw"] for r in data.values() if r["kind"] != "prefill"]
        speeds = [geometric_mean(ref[v][k[:3]+("bf16",)]["us"] / r["us"]
                                 for k, r in data.items()) for v in VENDORS]
        line(name, short, status, 128, "0 B",
             ", ".join(map(str, sorted({r["launches"] for r in data.values()}))),
             *(f"{sum(x >= bar for x in timed)}/{len(timed)}" for bar in (456, 517)),
             *(f"{x:.3f}×" for x in speeds), f"{max(r['max_rel'] for r in data.values()):.3g}")
    if not runs:
        return
    print("\n¹ Only decode and speculation. Unique bytes = active experts × 3 × H × I × 17/32, "
          "counted once per layer regardless of tiling. This is effective bandwidth.\n")
    print("² Geometric mean of per-case speedups over the respective dense BF16 expert loops, "
          "equally weighting both activation types. Those baselines also include Python launch overhead.\n")
    keys = list(next(iter(runs.values())))
    print("## Full routed layer\n")
    print("Each candidate cell shows µs, unique GB/s and speedup over direct oneMKL BF16. "
          "Bold timing identifies the fastest candidate per row.\n")
    header("Case", "Active", "oneMKL µs", "PyTorch µs", *runs)
    for k in keys:
        dense = [ref[v][k[:3]+("bf16",)]["us"] for v in VENDORS]
        actual = [run[k] for run in runs.values()]
        best = min(row["us"] for row in actual)
        cells = []
        for r in actual:
            t = f"{r['us']:.3f}"
            if r["us"] == best:
                t = "**" + t + "**"
            cells.append(f"{t} · {r['bw']:.2f} · {dense[0]/r['us']:.3f}×")
        line(label(k), actual[0]["active"], *(f"{t:.3f}" for t in dense), *cells)
    print("\n## Speculative verification\n")
    print("Each candidate cell gives the measured token-at-a-time latency in µs and its ratio to "
          "the grouped full layer. Six experts are shared across a draft. The reuse factor divides "
          "routed expert calls by distinct active experts. Speedup also includes fewer launches.\n")
    header("Case", "Reuse", *runs)
    for k in keys:
        if k[1] != "spec":
            continue
        actual = [run[k] for run in runs.values()]
        line(label(k), f"{actual[0]['rows']/actual[0]['active']:.3f}×",
             *(f"{r['naive_us']:.3f} · {r['naive_us']/r['us']:.3f}×" for r in actual))
    print("\n## Single-launch gate and up projection\n")
    print("Cells give µs and unique gate/up GB/s. The fused path includes SwiGLU. "
          "Other paths emit both FP32 projections. Down is separate on all paths.\n")
    header("Case", *runs)
    for k in keys:
        line(label(k), *(f"{run[k]['proj_us']:.3f} · {run[k]['proj_bw']:.2f}"
                         for run in runs.values()))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    report(parser.parse_args().folder)
