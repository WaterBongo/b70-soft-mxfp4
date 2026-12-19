"""M6 V4 retains the V3 IEEE gates and permits changed GPU output bits.

The original replay failure is a permanent regression in addition to the
five fresh seeds. Prove reciprocal rounding separately from model metrics.
"""

import argparse
import fcntl
import json
import os
import secrets
import subprocess
import sys
from pathlib import Path

import torch

from verifier import m6_dsv41_verifier as v1
from verifier import m6_v3_verifier as v3
from verifier.m6_dsv41_verifier import ROOT, require
from verifier.m6_v2_verifier import CORPUS, LOCK, MODEL, save, sha

MANIFEST = ROOT / "verifier/M6_V4_VERIFIER.sha256"
REGRESSION_SEEDS = (*v3.REGRESSION_SEEDS, 1896557589)


def identity():
    subprocess.run(["sha256sum", "--quiet", "-c", MANIFEST], cwd=ROOT, check=True)
    return {
        **v3.identity(),
        MANIFEST.name: sha(MANIFEST),
        "dsv41_reduce.hpp": sha(ROOT / "csrc/dsv41_reduce.hpp"),
    }


def cpu_ppl(a, Engine):
    # V3 checks the corpus, targets, 40-layer CPU hashes and router hashes,
    # scores all four windows, and exposes the strict V2 predicate separately.
    report = v3.cpu_ppl(a, Engine)
    return {**report, "passed": report["strict_p128"]}


WORKLOADS = {**v3.WORKLOADS, "cpu_ppl": cpu_ppl}


def draw_seeds():
    seeds = list(REGRESSION_SEEDS)
    while len(seeds) < len(REGRESSION_SEEDS) + 5:
        fresh = secrets.randbits(31)
        if fresh not in seeds:
            seeds.append(fresh)
    return seeds


def suite(a, hashes):
    """Separate processes release the previous engine and all device allocations."""
    a.out.mkdir(parents=True, exist_ok=False)
    seeds = draw_seeds()
    save(a.out / "seeds.json", seeds)
    jobs = [(f"mini{i}", "mini", seed) for i, seed in enumerate(seeds, start=1)]
    jobs.extend(
        [
            ("layers", "layers", None),
            ("cpu_ppl", "cpu_ppl", None),
            ("greedy", "greedy", seeds[-1]),
        ]
    )
    # The probe compiles the production header separately. Its two test
    # kernels cannot inflate the production Level Zero coverage numerator.
    root_dir = a.out / "roots"
    probe = subprocess.run(
        [
            sys.executable,
            "scripts/m6_v4_roots.py",
            "--out",
            root_dir,
            "--model",
            a.model,
            "--corpus",
            a.corpus,
        ],
        cwd=ROOT,
        check=False,
    )
    roots = json.loads((root_dir / "result.json").read_bytes())
    require(probe.returncode == (0 if roots["passed"] else 1), "aborted root probe")
    require(
        all(hashes[k] == v for k, v in roots["hashes"].items()), "root probe identity"
    )
    require(roots["header_sha256"] == hashes["dsv41_reduce.hpp"], "root header changed")
    checks, logs = {"roots": roots["passed"]}, []
    for name, mode, seed in jobs:
        path = a.out / f"{name}.json"
        cmd = [
            sys.executable,
            "-u",
            "-m",
            "verifier.m6_v4_verifier",
            mode,
            "--out",
            path,
            "--model",
            a.model,
            "--corpus",
            a.corpus,
            "--cpu",
            a.cpu,
        ]
        if seed is not None:
            cmd.extend(["--seed", str(seed)])
        process = subprocess.run(cmd, cwd=ROOT, check=False)
        require(path.exists(), f"{name} failed without a result")
        row = json.loads(path.read_bytes())
        require(row["mode"] == mode and row["hashes"] == hashes, "workload identity")
        require(seed is None or row["seed"] == seed, "seed mismatch")
        require(process.returncode == (0 if row["passed"] else 1), "aborted workload")
        checks[name] = row["passed"]
        logs.append(Path(str(path) + ".trace"))
    union = v3.coverage(logs, hashes)
    save(a.out / "coverage.json", dict(**union, mode="coverage", hashes=hashes))
    checks["coverage"] = union["passed"]
    return {
        "seeds": seeds,
        "checks": checks,
        "roots_sha256": sha(root_dir / "result.json"),
        "trace": union,
        "passed": all(checks.values()),
    }


def run(a):
    require(__debug__, "optimized interpreter")
    require(not a.out.exists(), "use a fresh output path")
    hashes = identity()
    if a.mode == "suite":
        result = suite(a, hashes)
        path = a.out / "summary.json"
    else:
        path = a.out
        path.parent.mkdir(exist_ok=True, parents=True)
        if a.mode == "coverage":
            result = v3.coverage(a.traces, hashes)
        else:
            with LOCK.open("a") as lock:
                fcntl.flock(lock, fcntl.LOCK_EX)
                require(identity() == hashes, "build changed while waiting for GPU")
                subprocess.run(
                    ["bash", "-c", "source scripts/idle.sh && idle"],
                    cwd=ROOT,
                    check=True,
                )
                from mxfp4_infer.dsv41 import Engine

                log = Path(str(path) + ".trace")
                print("running", a.mode, "seed", a.seed, flush=True)
                with torch.inference_mode(), v1.traced(log):
                    result = WORKLOADS[a.mode](a, Engine)
                result.update(trace=v1.audit([log]), trace_sha256=sha(log))
    require(identity() == hashes, "build changed during verification")
    result.update(mode=a.mode, hashes=hashes)
    save(path, result)
    print(path, "PASS" if result["passed"] else "FAIL", flush=True)
    return 0 if result["passed"] else 1


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=[*WORKLOADS, "coverage", "suite"])
    parser.add_argument("--model", type=Path, default=MODEL)
    parser.add_argument("--corpus", type=Path, default=CORPUS)
    parser.add_argument("--cpu", type=Path, default=v3.CPU)
    parser.add_argument(
        "--out",
        type=Path,
        required=True,
        help="new directory for suite, new JSON file otherwise",
    )
    parser.add_argument("--seed", type=int)
    parser.add_argument("--traces", type=Path, nargs="+")
    a = parser.parse_args()
    if (a.mode == "coverage") != bool(a.traces):
        parser.error("--traces is required for coverage only")
    if a.seed is not None and a.mode not in ("mini", "greedy"):
        parser.error("--seed is only for a single mini or greedy run")
    if a.seed is None:
        a.seed = secrets.randbits(31)
    os.environ["ZE_ENABLE_TRACING_LAYER"] = "1"
    return run(a)


if __name__ == "__main__":
    sys.exit(main())
