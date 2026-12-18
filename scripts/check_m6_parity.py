"""Cross-check a complete parity replay, including failed locked checks.

Run from the worktree after collecting traces. This reads the locked result
files and never changes them or the verifier. A numerical failure returns
nonzero even if every supplemental check passed.
"""

import argparse
import hashlib
import json
import math
import sys
from pathlib import Path

from bench_m6 import ROOT, check_digests
from m6_ppl import score_captures
from m6_ppl_stock import sha, verify_objects

sys.path.insert(0, str(ROOT))
from verifier.m6_dsv41_verifier import audit, require


def read(path):
    return json.loads(path.read_bytes())


def summarize(folder, cpu_dir=None, stock_dir=None):
    identity = check_digests()

    def result(key):
        record = read(folder / f"{key}.json")
        if "hashes" in record:
            require(record["hashes"] == identity, f"wrong build for {key}")
        return record

    checks = {}
    seeds = {}
    traces = []

    def locked(key, mode):
        entry = result(key)
        require(entry["mode"] == mode and not entry["hybrid"], key)
        if mode != "coverage":
            log = folder / f"{key}.json.trace"
            require(audit([log]) == entry["trace"], f"trace mismatch for {key}")
            traces.append(log)
        checks[key] = entry["passed"]
        return entry

    names = ["mini1234839972", "mini1470735240", "mini1867136665"]
    for key in names + [f"fresh{i}" for i in range(1, 6)]:
        entry = locked(key, "mini")
        seed = entry["seed"]
        require(seed not in seeds and (key not in names or key == f"mini{seed}"), key)
        require([t["tier"] for t in entry["tiers"]] == [0, 1, 2], key)
        require(entry["identical"], key)
        metrics = [c for t in entry["tiers"] for c in t["checks"]]
        require(len(metrics) == 21 and all(c["passed"] for c in metrics) == entry["passed"], key)
        seeds[seed] = {
            "max_relative_l2": max(c["rel_l2"] for c in metrics),
            "min_cosine": min(c["cosine"] for c in metrics),
            "tier_identical": entry["identical"],
            "passed": entry["passed"],
        }

    layers = locked("layers", "layers")["layers"]
    sources = result("sources")
    for layer, row in layers.items():
        replay = sources["control"][layer]
        require(all(replay[k] == v for k, v in row.items()), f"control mismatch at {layer}")
    require(set(sources["with_sources"]) == {"0", "1", "14", "20", "36", "39"}, "layer set")
    checks["dependency_replay"] = all(
        r["passed"] and r["pre"]["passed"] and not r["changed_routes"]
        for r in sources["with_sources"].values()
    )
    oracle = result("oracle")
    require(len(oracle["layers"]) == 40, "short oracle replay")
    checks["full_cpu"] = oracle["all_prompt_logits"]["passed"] and not oracle["changed_top1"]
    for key, row in (("sources", sources), ("oracle", oracle)):
        path = folder / f"{key}.json.trace"
        require(audit([path]) == row["trace"], key)
        traces.append(path)
    ppl = result("ppl")
    args = argparse.Namespace(
        baseline=Path.home() / "b70-integration/dsv41-real",
        model=Path.home() / "b70-mxfp4/models/DeepSeek-V4.1-Flash",
        corpus=Path.home() / "b70-mxfp4/models/m4-corpus/test.txt",
        cpu=cpu_dir or folder / "cpu",
        stock=stock_dir or folder / "stock",
        m6=folder / "ppl_capture",
    )
    _, _, _, objects = verify_objects(args.baseline)
    stock = read(args.stock / "result.json")
    require(objects == stock["hashes"], "stock object provenance")
    require(ppl == score_captures(args), "PPL differs from replay of raw captures")
    capture = read(folder / "ppl_capture/result.json")
    require(capture["hashes"] == identity, "PPL build")
    require(
        ppl["count"] == 128
        and ppl["engines"]["cpu"]["sha256"] == oracle["cpu_digest"]
        and ppl["engines"]["m6"]["sha256"] == oracle["gpu_digest"] == capture["logits"]
        and ppl["stock_last_vs_archived"]["bit_diffs"] == 0,
        "independent PPL capture differs from replay",
    )
    for label in ("cpu", "stock"):
        checks[f"ppl_vs_{label}"] = ppl["comparisons"][f"m6_vs_{label}"]["within_0p1_percent"]
    traces.append(folder / "ppl_capture/m6.trace")
    require(audit(traces[-1:]) == capture["trace"], "PPL trace")

    # Frozen patched xe-serve cold averages from the M6 baseline.
    baseline = {128: (47.4035, 5.85405), 512: (57.9485, 4.88395), 2048: (86.513, 4.6513)}
    speeds = {}
    for p, (ttft, rate) in baseline.items():
        raw = locked(f"traj{p}", "trajectory")["teacher_forced"]
        require(raw["rows"] == 129 and raw["p"] == p, "wrong trajectory")
        gpu = result(f"match{p}")["gpu"]
        require(
            gpu["p"] == p and not gpu["hybrid"] and not gpu["cold_pages"]
            and gpu["gt_idle"] >= 0.9 and len(gpu["ids"]) == 129
            and gpu["ndiff"] == raw["ndiff"] and not gpu["memory"]["VmSwap"]
            and 0 < gpu["memory"]["vram0"] <= 29.5 * (1 << 30),
            f"invalid cold run for P{p}",
        )
        for name in ("cosine", "rel_l2"):
            require(math.isclose(raw[name], gpu["gold_metrics"][name], rel_tol=1e-10), name)
        checks[f"speed{p}"] = gpu["ttft_s"] < ttft and gpu["tg128"] > rate
        prev = read(ROOT / f"benchmarks/m6_results/matched{p}.json")["gpu"]
        speeds[p] = {
            "ttft_s": gpu["ttft_s"],
            "tg64": gpu["tg64"],
            "tg128": gpu["tg128"],
            "percent_vs_pr200": 100 * (gpu["tg128"] / rate - 1),
            "percent_vs_prior_m6": 100 * (gpu["tg128"] / prev["tg128"] - 1),
        }
    coverage = locked("coverage", "coverage")
    union = audit(traces)
    require(all(coverage[k] == v for k, v in union.items()), "combined trace mismatch")
    checks["zero_spill"] = union["passed"] and union["spill"] == 0 and union["grf"] == 128
    return {
        "hashes": identity,
        "provenance": {
            "stock_revision": stock["revision"],
            "relinked_driver_sha256": sha(args.baseline / "driver/stock"),
            "raw_scores_recomputed": True,
        },
        "checks": checks,
        "passed": all(checks.values()),
        "seeds": seeds,
        "speed": speeds,
        "trace": union,
        "trace_sha256": {
            str(p.relative_to(folder)): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted(traces)
        },
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--cpu", type=Path)
    parser.add_argument("--stock", type=Path)
    args = parser.parse_args()
    report = summarize(args.folder, args.cpu, args.stock)
    with args.out.open("x") as stream:
        json.dump(report, stream, allow_nan=False, indent=2)
        stream.write("\n")
    print(json.dumps(report["checks"], indent=2))
    if not report["passed"]:
        raise SystemExit("M6 parity failed")
