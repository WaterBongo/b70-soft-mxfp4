"""V3 full-path CPU checks with isolated, single-rounded tensor roots.

The v1/v2 sources remain frozen. V2 still governs input identity, trace
integrity, full build coverage, greedy comparison and eight-seed protocol.
"""

import argparse
import fcntl
import hashlib
import json
import math
import os
import secrets
import subprocess
import sys
import tempfile
from pathlib import Path

import torch
from tokenizers import Tokenizer

from scripts import isa_m6
from verifier import m6_dsv41_verifier as v1
from verifier import m6_v2_verifier as v2
from verifier.m6_dsv41_verifier import BUILD, ROOT, compare, digest, require
from verifier.m6_fixture import write_fixture
from verifier.m6_ieee import IEEEReference
from verifier.m6_v2_verifier import (
    CORPUS,
    LAYER_ORDER,
    LOCK,
    MODEL,
    REGRESSION_SEEDS,
    ROWS,
    greedy,
    layer_metric,
    prompt,
    save,
    sha,
)

MANIFEST = ROOT / "verifier/M6_V3_VERIFIER.sha256"
CPU = BUILD / "v3"
P128 = "919ea746859f758af664a60a064614dca53938e83dfc195c4261724bd13b3cf5"
TARGETS = "c96172ed6e312f22be0403081ee591886e6e2964b5bf6a0c03b1cacc3daad078"


def identity():
    subprocess.run(["sha256sum", "--quiet", "-c", MANIFEST], cwd=ROOT, check=True)
    result = v2.identity()
    result[MANIFEST.name] = sha(MANIFEST)
    raw = isa_m6.resolve(BUILD / "igc_path")
    files = sorted(sha(p) for p in raw.rglob("*.asm"))
    require(files, "no raw assembly")
    result["asm"] = hashlib.sha256("".join(files).encode()).hexdigest()
    return result


def coverage(logs, hashes):
    result = v2.coverage(logs, hashes)
    rows = list(
        isa_m6.inventory(
            isa_m6.resolve(BUILD / "igc_path"), isa_m6.resolve(BUILD / "dump_path")
        )
    )
    entries = [r for r in rows if r["scope"] == "entry"]
    loops = [r for r in rows if r["scope"] == "K"]
    require(loops and len(entries) == result["compiled"], "incomplete ISA inventory")

    def counts(items):
        return {k: sum(r[k] for r in items) for k in ("mul_acc", "macl")}

    result["isa"] = {
        "k_loops": len(loops),
        "inner": counts(loops),
        "whole_entry": counts(entries),
    }
    result["passed"] &= not any(counts(loops).values())
    return result


def windows(model, corpus):
    ids, truth = prompt(model, corpus)
    tok = Tokenizer.from_file(str(model / "tokenizer.json"))
    stream = tok.encode(corpus.read_text(), add_special_tokens=False).ids
    offsets = [i * len(stream) // 4 for i in range(4)]
    ys = torch.tensor([stream[i : i + ROWS] for i in offsets])
    xs = torch.cat((ids[0].expand(4, 1), ys[:, :-1]), dim=1)
    require(torch.equal(xs[0], ids) and torch.equal(ys[0], truth), "invalid prefix")
    require(digest(ys.int()) == TARGETS, "wrong windows")
    return xs, ys


def pool(records):
    losses = [loss for r in records for loss in r["nll_nats"]]
    require(len(losses) == 512 and all(map(math.isfinite, losses)), "invalid losses")
    return math.exp(math.fsum(losses) / len(losses))


def cpu_ppl(a, Engine):
    xs, ys = windows(a.model, a.corpus)
    engine = Engine(a.model)
    rows = []
    for i, (ids, truth) in enumerate(zip(xs, ys, strict=True)):
        ref = torch.load(
            a.cpu / f"ieee{i}/oracle.pt",
            map_location="cpu",
            weights_only=True,
            mmap=True,
        )
        require(torch.equal(ref["ids"], ids) and len(ref["layers"]) == 40, "CPU replay")
        require(digest(ref["logits"]) == IEEE_HASHES[i], "wrong CPU capture")
        require(
            digest(torch.stack(ref["routes"])) == ROUTE_HASHES[i], "wrong CPU routes"
        )
        out = engine.run(ids.tolist(), detail=True)
        require(len(out["layers"]) == 40, "short GPU replay")
        r = v2.evaluate(ref["logits"], out["logits"], truth)
        r["strict_prefix_metrics_pass"] = r.pop("passed")
        r["window"] = i
        lost = [
            int((cpu[:, :, None] != gpu[:, None, :]).all(-1).sum())
            for cpu, gpu in zip(ref["routes"], out["routes"], strict=True)
        ]
        r["first_expert_change"] = next((i for i, n in enumerate(lost) if n), None)
        r["expert_replacements"] = lost
        r["beats_stock"] = r["gpu"]["ppl"] < STOCK_PPL[i]
        rows.append(r)
        del ref, out
    return quality(rows)


ROUTE_HASHES = (
    "42fcecfac76bb284735f0466289713f987c1a33c4751cab848bc6bd1e849331c",
    "0110a1b65d926e2e3a7eb3206d9e0369313dcf6953101ed8f006766681f5cb2e",
    "7bfe5931ccdf013eb44dadc2945efe15fcc0e010159f45c4a3f0aa23bf7e7abd",
    "a825f33549f000ffa92f5d19485f2c2076ee46f64e750ddbb027fdc891a735be",
)
IEEE_HASHES = (
    "2bda6b8d4977a603ae959bb21d1046626a7c43fbcae1c8c57aff83233a3ae2d3",
    "f3143f3d7d9a9dc0decdd99c58544e84684c2bf89be6e5fdcf3befc4967f49cb",
    "887c6bd60f7cb897da60e932a296f78ebfc9865e05fb6ae7355026fc67bf7480",
    "9af1670ea0de6ea689cd632b4c732dd180d5d7e55dfbe7f2e7c43cebccab6ac8",
)
STOCK_PPL = (
    1.7543496087756776,
    9.871605312031141,
    10.5992298472053,
    12.076083091084364,
)


def quality(rows):
    """P128 is authoritative. There was no gate-only GEMM tie in the diagnostic.

    Score all four fixed windows as a second, transparent sensitivity check.
    A favorable comparison with stock cannot waive CPU accuracy.
    """
    require(len(rows) == 4, "missing window")
    first = rows[0]
    cpu = pool([r["cpu"] for r in rows])
    gpu = pool([r["gpu"] for r in rows])
    exact = first["gpu"]["sha256"] == P128
    strict = first["strict_prefix_metrics_pass"]
    stable = all(
        r["gpu"]["sha256"] == h for r, h in zip(rows, ORIGINAL_HASHES, strict=True)
    )
    return {
        "passed": exact and strict,
        "cpu_ppl": first["cpu"]["ppl"],
        "gpu_ppl": first["gpu"]["ppl"],
        "ppl_delta_percent": first["ppl_delta_percent"],
        "mean_cosine": first["mean_cosine"],
        "rel_l2": first["rel_l2"],
        "ndiff": first["ndiff"],
        "p128_exact": exact,
        "strict_p128": strict,
        "extended": {
            "targets": 512,
            "cpu_ppl": cpu,
            "gpu_ppl": gpu,
            "ppl_delta_percent": 100 * (gpu / cpu - 1),
            "within_0p1_percent": abs(gpu / cpu - 1) <= 0.001,
            "all_window_logits_unchanged": stable,
            "beats_stock_all": all(r["beats_stock"] for r in rows),
        },
        "windows": rows,
    }


ORIGINAL_HASHES = (
    "919ea746859f758af664a60a064614dca53938e83dfc195c4261724bd13b3cf5",
    "b5bcc2b8d10928f32ad719c9ed974acb83ab54ccaeef9463629521b306b1a48a",
    "6f684c556f73131ffd1f171982e433ad77f2278275b202cc33b72788bdbe2b66",
    "0ffdec36dd1d41e759e1f84124deb35048c896c09b970db69d939837706adfeb",
)


def mini(a, Engine):
    with tempfile.TemporaryDirectory(dir=BUILD) as root:
        ids = write_fixture(root, a.seed)
        oracle = IEEEReference.load(Path(root))
        ref = oracle.forward(ids)
        append = oracle.forward(torch.cat([ids, ids[2:3]]))
        records, baseline = [], None
        passes = True
        for tier in (0, 1, 2):
            m = Engine(root, force=tier, max_prefill=32, capacity=64)
            before = m.stats()
            got = m.run(ids.tolist(), detail=True)
            step = m.run([int(ids[2])], start=len(ids), detail=True)
            counts = [x - y for x, y in zip(m.stats(), before)]
            require(
                counts[tier] > 0 and sum(counts[:3]) == counts[tier],
                f"tier bypass {counts}",
            )
            require(
                counts[5] > 0
                and (tier == 0 or counts[4] > 0)
                and (tier != 2 or counts[3] > 0),
                f"missing physical transfers {counts}",
            )
            require(len(got["layers"]) == len(ref["layers"]) == 5, "incomplete fixture")
            checks = [compare(x, y) for x, y in zip(ref["layers"], got["layers"])]
            checks.append(compare(ref["logits"], got["logits"]))
            checks.append(compare(append["logits"][-1:], step["logits"]))
            signature = [
                digest(t)
                for row in (got, step)
                for t in [*row["layers"], *row["pre"], *row["routes"], row["logits"]]
            ]
            if baseline is None:
                baseline = signature
            require(baseline == signature, f"tier {tier} changed output bits")
            checks_pass = all(r["passed"] for r in checks)
            passes &= checks_pass
            records.append(
                {
                    "tier": tier,
                    "counters": counts,
                    "checks": checks,
                    "fingerprint": hashlib.sha256(
                        "".join(signature).encode()
                    ).hexdigest(),
                    "passed": checks_pass,
                }
            )
            del m
        return {"tiers": records, "identical": True, "seed": a.seed, "passed": passes}


def layers(a, Engine):
    """Isolate each block with the actual residual and HC input from the GPU.

    At M=8, layer 14 builds four compressed rows. Layer 20 replaces them
    with eight. Layer 36 computes the last selection that layer 39 reuses.
    """
    ids = prompt(a.model, a.corpus)[0][:8]
    engine = Engine(a.model)
    got = engine.run(ids.tolist(), detail=True)
    del engine
    ref = IEEEReference.load(a.model)
    rows = {}
    for i in LAYER_ORDER:
        x, pre = got["inputs"][i]
        y, next_pre, route = ref.block(i, ids, x, pre)
        cached = len(ref.shared.get("kv", ()))
        if i >= 20:
            require(cached == len(ids), "incomplete shared KV")
            require(ref.shared["selected"].shape == (8, 8), "incomplete selection")
        row = layer_metric(y, got["layers"][i])
        row["pre"] = layer_metric(next_pre, got["pre"][i])
        row["cached_rows"] = cached
        row["changed_routes"] = int(
            (route.sort(1).values != got["routes"][i].sort(1).values).sum()
        )
        rows[i] = row
    return {
        "layers": rows,
        "passed": all(
            r["passed"] and r["pre"]["passed"] and r["changed_routes"] == 0
            for r in rows.values()
        ),
    }


WORKLOADS = {"mini": mini, "layers": layers, "greedy": greedy, "cpu_ppl": cpu_ppl}


def suite(a, hashes):
    """Separate processes release the previous engine and all device allocations."""
    a.out.mkdir(parents=True, exist_ok=False)
    seeds = list(REGRESSION_SEEDS)
    while len(seeds) < 8:
        fresh = secrets.randbits(31)
        if fresh not in seeds:
            seeds.append(fresh)
    save(a.out / "seeds.json", seeds)
    jobs = [(f"mini{i}", "mini", seed) for i, seed in enumerate(seeds, start=1)]
    jobs.extend(
        [
            ("layers", "layers", None),
            ("cpu_ppl", "cpu_ppl", None),
            ("greedy", "greedy", seeds[-1]),
        ]
    )
    checks, logs = {}, []
    for name, mode, seed in jobs:
        path = a.out / f"{name}.json"
        cmd = [
            sys.executable,
            "-u",
            "-m",
            "verifier.m6_v3_verifier",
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
    union = coverage(logs, hashes)
    save(a.out / "coverage.json", dict(**union, mode="coverage", hashes=hashes))
    checks["coverage"] = union["passed"]
    return {
        "seeds": seeds,
        "checks": checks,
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
            result = coverage(a.traces, hashes)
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
    parser.add_argument("--cpu", type=Path, default=CPU)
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
