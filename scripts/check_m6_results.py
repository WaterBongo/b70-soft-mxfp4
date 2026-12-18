"""Cross-check M6 evidence. A failed numerical gate is always a nonzero exit.

Collects already completed runs, including negative results. Use the locked
verifier separately for the raw launch audit. This command does not edit any
result, rebuild the engine, select seeds or create tags.
"""

import argparse
import hashlib
import json
import math
import subprocess
from pathlib import Path

from bench_m6 import ROOT, check_digests


def read(path):
    return json.loads(path.read_bytes())


def require(condition, what):
    if not condition:
        raise ValueError(what)


def validate_run(folder, hashes, turn):
    setup = read(folder / "setup.json")
    done = read(folder / "done.json")
    memory = read(folder / "memory.json")
    peak = memory["peak_bytes"]
    require(setup["hashes"] == done["hashes"] == hashes, folder)
    require(memory["exitcode"] == 0 and not peak["VmSwap"], folder)
    require(0 < peak["vram0"] <= 29.5 * 2**30 and peak["gtt"] > 0, folder)
    require(setup["gt_idle"] >= 0.9 and len(setup["residency_pages"][-1]) == 49, folder)
    require(not any(setup["residency_pages"][-1].values()), folder)
    require(sum(setup["stats"][f"tier{i}"] for i in range(3)) == 0, folder)
    row = read(folder / f"{turn}.json")
    require(row["p"] == setup["p"] and len(row["ids"]) == 129, folder)
    require(len(row["step_ns"]) == 128 and min(row["step_ns"]) > 0, folder)
    for k in (64, 128):
        rate = k * 1.0e9 / sum(row["step_ns"][:k])
        require(math.isclose(rate, row[f"tg{k}"], rel_tol=1e-9), folder)
    phases = {}
    for phase, count in [("prefill", row["p"]), ("decode", 128)]:
        values = row[phase]
        hits = [values[f"tier{i}"] for i in range(3)]
        require(min(hits) >= 0 and sum(hits) > 0, folder)
        require(values["engram_rows"] == count * 48, folder)
        require(values["expert_read_bytes"] >= hits[2] * 18800640, folder)
        cold_gpu = 0 if phase == "decode" and setup["mode"] == "hybrid" else hits[2]
        require(values["expert_h2d_bytes"] == (hits[1] + cold_gpu) * 18800640, folder)
        if phase == "decode":
            require(sum(hits) == 40 * 6 * 128, folder)
        elif turn == "cold":
            require(hits[0] == hits[1] == 0, folder)
        phases[phase] = hits
    return {
        "p": row["p"],
        "mode": setup["mode"],
        "turn": turn,
        "ttft_s": row["ttft_s"],
        "tg64": row["tg64"],
        "tg128": row["tg128"],
        "hits": phases,
        "peak_bytes": peak,
        "load_s": setup["load_s"],
        "ndiff_xe": row["ndiff_xe"],
        "ndiff_cold": row["ndiff_cold"],
        "first_diff_xe": row["first_diff_xe"],
        "decode_read_bytes": row["decode"]["expert_read_bytes"],
        "decode_h2d_bytes": row["decode"]["expert_h2d_bytes"],
        "id_fingerprint": hashlib.sha256(json.dumps(row["ids"]).encode()).hexdigest(),
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--trials", type=Path, nargs="+", required=True)
    p.add_argument("--mini", type=Path, nargs="+", required=True)
    p.add_argument("--layers", type=Path, required=True)
    p.add_argument("--coverage", type=Path, required=True)
    p.add_argument("--trajectory", type=Path, nargs=3, required=True)
    p.add_argument("--matched", type=Path, nargs=3, required=True)
    a = p.parse_args()
    hashes = check_digests()
    subprocess.run(
        ["python", "scripts/isa_m6.py", "--check"],
        cwd=ROOT,
        check=True,
        stdout=subprocess.DEVNULL,
    )
    mini = [read(path) for path in a.mini]
    layers, coverage = read(a.layers), read(a.coverage)
    trajectory = [read(path) for path in a.trajectory]
    checks = {}
    require(len({r["seed"] for r in mini}) == len(mini), "duplicate seed")
    require(layers["mode"] == "layers" and coverage["mode"] == "coverage", "gates")
    for r in mini:
        require(
            r["mode"] == "mini" and [t["tier"] for t in r["tiers"]] == [0, 1, 2],
            "bad mini",
        )
    checks["three_tier_bits"] = all(r["identical"] for r in mini)
    checks["mini_numerics"] = all(r["passed"] for r in mini)
    checks["layers"] = layers["passed"]
    require(
        {r["teacher_forced"]["p"] for r in trajectory} == {128, 512, 2048}, "prefixes"
    )
    for r in trajectory:
        t = r["teacher_forced"]
        require(t["rows"] == 129 and r["mode"] == "trajectory", "incomplete trajectory")
        checks[f"trajectory_{t['p']}"] = r["passed"] and t["ndiff"] == 0
    checks["spill"] = (
        coverage["passed"]
        and coverage["grf"] == 128
        and coverage["spill"] == 0
        and coverage["distinct"] == coverage["compiled"] > 0
    )
    matched = [read(path) for path in a.matched]
    require({r["gpu"]["p"] for r in matched} == {128, 512, 2048}, "matched runs")
    for r in matched:
        require(r["hashes"] == hashes and r["gpu"]["cold_pages"] == 0, "matched hashes")
        t = next(
            x["teacher_forced"]
            for x in trajectory
            if x["teacher_forced"]["p"] == r["gpu"]["p"]
        )
        require(
            t["ndiff"] == r["gpu"]["ndiff"]
            and math.isclose(
                t["rel_l2"], r["gpu"]["gold_metrics"]["rel_l2"], rel_tol=1e-6
            ),
            "traced and timed trajectories disagree",
        )
    pairs = [r["gpu_vs_hybrid"] for r in matched if "gpu_vs_hybrid" in r]
    checks["cpu_cold"] = bool(pairs) and all(r["passed"] for r in pairs)
    runs = []
    for parent in a.trials:
        settings = read(parent / "settings.json")
        require(
            settings["script"]
            == hashlib.sha256((ROOT / "scripts/bench_m6.py").read_bytes()).hexdigest(),
            "benchmark source changed",
        )
        for folder in sorted(parent.glob("p*-*-*")):
            runs.extend(
                validate_run(folder, hashes, name) for name in ["cold", "warm1"]
            )
    gpu = {r["p"]: r for r in runs if r["mode"] == "gpu" and r["turn"] == "cold"}
    require(
        {(r["mode"], r["p"]) for r in runs}
        == {(mode, p) for mode in ("gpu", "hybrid") for p in (128, 512, 2048)},
        "benchmark matrix",
    )
    baseline = {
        128: (47.4035, 5.85405),
        512: (57.9485, 4.88395),
        2048: (86.513, 4.6513),
    }
    checks["warm_ids"] = all(not r["ndiff_cold"] for r in runs)
    checks["performance"] = all(
        gpu[p]["ttft_s"] < t and gpu[p]["tg128"] > speed
        for p, (t, speed) in baseline.items()
    )
    report = {
        "checks": checks,
        "passed": all(checks.values()),
        "hashes": hashes,
        "runs": runs,
    }
    with a.out.open("x") as f:
        json.dump(report, f, indent=2, allow_nan=False)
    print(json.dumps(checks, indent=2))
    if not report["passed"]:
        raise SystemExit("M6 remains unverified")


if __name__ == "__main__":
    main()
