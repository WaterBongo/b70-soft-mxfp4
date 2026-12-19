"""Cold AB/BA and retained-cache trials, one process per cold start.

source env.sh
python scripts/bench_m6_v2.py --out build/m6/v2/trials --mode gpu hybrid
python scripts/bench_m6_v2.py --out build/m6/v2/readback --readback --p 128 --repeats 1 --warm 0

The reference rates are from the archived PR #200 timing trials. The new
paired runs alternate GPU-only and hybrid when both modes are requested.
By default each model follows its own greedy history. --matched separately
controls the input history using archived token IDs. Never use a matched run
as a measurement of free generation.
"""

import argparse
import csv
import fcntl
import itertools
import json
import math
import multiprocessing as mp
import os
import statistics
import subprocess
import sys
import time
from pathlib import Path

from bench_m6 import (
    LOCK,
    ROOT,
    check_digests,
    cold,
    delta,
    idle,
    memory,
    save,
    snapshot,
)
from m6_ppl_stock import sha

PR_TRIALS = "4e9672b2b0df9d82bad8eb4315eda372a8adb6503729f3021c61bc4b62a350f9"
METRICS = ("ttft_s", "tg64", "tg128")
MODES = ("gpu", "hybrid")
LENGTHS = (128, 512, 2048)
CAP = int(29.5 * 2**30)


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def archive(base):
    subprocess.run(
        ["sha256sum", "--quiet", "-c", "protocol.digest"], cwd=base, check=True
    )
    path = base / "report/trials.csv"
    require(sha(path) == PR_TRIALS, "wrong PR #200 timings")
    with path.open() as stream:
        rows = [r for r in csv.DictReader(stream) if r["mode"] == "timing"]
    medians = {}
    for p in LENGTHS:
        pair = [r for r in rows if int(r["p"]) == p]
        expected = (
            ["stock", "patched", "patched", "stock"]
            if p == 512
            else ["patched", "stock", "stock", "patched"]
        )
        require([r["side"] for r in pair] == expected, "invalid archived trial order")
        require(
            all(int(r["max_spill"]) == int(r["mincore_bytes"]) == 0 for r in pair),
            "invalid archived control",
        )
        medians[p] = {
            mode: {
                k: statistics.median(float(r[k]) for r in pair if r["side"] == mode)
                for k in METRICS
            }
            for mode in ("stock", "patched")
        }
    return {
        "revision": {
            key: (base / (key + ".revision")).read_text().strip()
            for key in ("stock", "patched")
        },
        "trials_sha256": PR_TRIALS,
        "medians": medians,
    }


def build_stamp():
    hashes = check_digests()
    lock = ROOT / "verifier/M6_V2_VERIFIER.sha256"
    subprocess.run(["sha256sum", "--quiet", "-c", lock], cwd=ROOT, check=True)
    hashes[lock.name] = sha(lock)
    return hashes


def generate(engine, ids, readback, history):
    def predict(tokens, start):
        if readback:
            logits = engine.run(tokens, start=start)["logits"][-1]
            require(
                logits.device.type == "cpu" and logits.numel() == 129280, "bad logits"
            )
            winner = int(logits.argmax())
            require(math.isfinite(float(logits[winner])), "bad score")
        else:
            winner = int(engine.run(tokens, start=start, greedy=True)["token"])
        require(0 <= winner < 129280, "bad token")
        return winner

    before = snapshot(engine)
    start = time.perf_counter_ns()
    generated = [predict(ids, 0)]
    ttft = (time.perf_counter_ns() - start) / 1e9
    middle = snapshot(engine)
    ticks = [time.perf_counter_ns()]
    for i in range(128):
        token = history[i] if history is not None else generated[-1]
        generated.append(predict([token], len(ids) + i))
        ticks.append(time.perf_counter_ns())
    after = snapshot(engine)
    decode = delta(middle, after)
    require(
        sum(decode[t] for t in ("tier0", "tier1", "tier2")) == 128 * 40 * 6,
        "tier count",
    )
    return {
        "p": len(ids),
        "ttft_s": ttft,
        # First 32 steps align with the untimed hardware profile.
        "tg32": 32e9 / (ticks[32] - ticks[0]),
        "tg64": 64e9 / (ticks[64] - ticks[0]),
        "tg128": 128e9 / (ticks[-1] - ticks[0]),
        "ids": generated,
        "step_ns": [v - u for u, v in itertools.pairwise(ticks)],
        "prefill": delta(before, middle),
        "decode": decode,
        "totals": after,
    }


def differences(a, b):
    return sum(x != y for x, y in zip(a, b, strict=True))


def trial(a, out, mode, length, repeat):
    sys.path.insert(0, str(ROOT))
    with LOCK.open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        require(build_stamp() == a.hashes, "build changed before trial")
        import numpy as np

        from mxfp4_infer.dsv41 import Engine
        from verifier.m6_dsv41_verifier import GOLD, prompt

        a.p = length
        ids = prompt(a)
        require(len(ids) == length, "prompt length")
        (gold,) = (a.baseline / "runs").glob(f"p{length}-parity*-stock/logits.f32")
        require(sha(gold) == GOLD[length], "reference logits")
        expected = np.fromfile(gold, "<f4").reshape(129, 129280).argmax(1).tolist()
        pages = cold(a.model)
        fraction = idle()
        start = time.perf_counter()
        engine = Engine(a.model, cpu_cold=mode == "hybrid")
        load = time.perf_counter() - start
        setup = {
            "mode": mode,
            "p": length,
            "repeat": repeat,
            "hashes": a.hashes,
            "readback": a.readback,
            "matched": a.matched,
            "load_s": load,
            "residency_pages": pages,
            "gt_idle": fraction,
            "stats": snapshot(engine),
        }
        save(out / "setup.json", setup)
        for turn in range(1 + (0 if repeat and a.warm_once else a.warm)):
            row = generate(engine, ids, a.readback, expected if a.matched else None)
            if turn == 0:
                cold_ids = row["ids"]
            row["ndiff_xe"] = differences(row["ids"], expected)
            row["ndiff_cold"] = differences(row["ids"], cold_ids)
            row["turn"] = turn
            save(out / (f"warm{turn}.json" if turn else "cold.json"), row)
            print(
                out.name,
                turn,
                *(round(row[k], 4) for k in METRICS),
                row["ndiff_cold"],
                flush=True,
            )
        require(build_stamp() == a.hashes, "build changed during trial")
        save(out / "done.json", {"hashes": a.hashes, "memory": memory(os.getpid())})
        del engine


def launch(a, mode, p, repeat):
    label = f"p{p}-{repeat}-{mode}"
    out = a.out / label
    out.mkdir()
    proc = mp.get_context("spawn").Process(target=trial, args=(a, out, mode, p, repeat))
    proc.start()
    samples = []
    while proc.is_alive():
        try:
            samples.append({"time_ns": time.time_ns(), "bytes": memory(proc.pid)})
        except (ProcessLookupError, FileNotFoundError):
            break
        proc.join(1.5)
    proc.join()
    done = out / "done.json"
    if done.is_file():
        samples.append(
            {
                "time_ns": time.time_ns(),
                "bytes": json.loads(done.read_bytes())["memory"],
            }
        )
    peak = {}
    for sample in samples:
        for key, value in sample["bytes"].items():
            peak[key] = max(peak.get(key, 0), value)
    save(
        out / "memory.json",
        {"exitcode": proc.exitcode, "samples": samples, "peak_bytes": peak},
    )
    require(proc.exitcode == 0 and done.is_file(), f"{label} failed")
    require(
        0 < peak.get("vram0", 0) <= CAP and peak["VmSwap"] == 0,
        f"{label} memory {peak}",
    )


def summarize(a, archived):
    results = []
    for p in a.p:
        for mode in a.mode:
            runs = [a.out / f"p{p}-{i}-{mode}" for i in range(a.repeats)]
            peak = [
                json.loads((d / "memory.json").read_bytes())["peak_bytes"] for d in runs
            ]
            for turn in range(a.warm + 1):
                row_files = [
                    d / (f"warm{turn}.json" if turn else "cold.json") for d in runs
                ]
                if turn and a.warm_once:
                    row_files = row_files[:1]
                rows = [json.loads(path.read_bytes()) for path in row_files]
                values = {k: statistics.median(r[k] for r in rows) for k in METRICS}
                values["tg32"] = statistics.median(r["tg32"] for r in rows)
                entry = {
                    "p": p,
                    "mode": mode,
                    "turn": turn,
                    "trials": len(rows),
                    "median": values,
                    "peak_vram_gib": max(r["vram0"] for r in peak) / 2**30,
                    "peak_rss_gib": max(r["VmHWM"] for r in peak) / 2**30,
                    "ndiff_cold": [r["ndiff_cold"] for r in rows],
                    "ndiff_xe": [r["ndiff_xe"] for r in rows],
                    "ndiff_repeat0": [
                        differences(rows[0]["ids"], r["ids"]) for r in rows
                    ],
                    "tier_fractions": [r["decode"]["tier_fractions"] for r in rows],
                }
                if mode == "hybrid" and "gpu" in a.mode:
                    entry["ndiff_gpu"] = [
                        differences(
                            row["ids"],
                            json.loads(
                                (a.out / f"p{p}-{i}-gpu" / path.name).read_bytes()
                            )["ids"],
                        )
                        for i, (row, path) in enumerate(
                            zip(rows, row_files, strict=True)
                        )
                    ]
                if turn == 0:
                    entry["delta_percent"] = {
                        side: {k: 100 * (values[k] / baseline[k] - 1) for k in METRICS}
                        for side, baseline in archived["medians"][p].items()
                    }
                results.append(entry)
    return {
        "hashes": a.hashes,
        "archive": archived,
        "readback": a.readback,
        "matched": a.matched,
        "results": results,
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument(
        "--model",
        type=Path,
        default=Path.home() / "b70-mxfp4/models/DeepSeek-V4.1-Flash",
    )
    p.add_argument(
        "--baseline", type=Path, default=Path.home() / "b70-integration/dsv41-real"
    )
    p.add_argument("--p", type=int, nargs="+", choices=LENGTHS, default=list(LENGTHS))
    p.add_argument("--mode", nargs="+", choices=MODES, default=["gpu"])
    p.add_argument("--repeats", type=int, default=2)
    p.add_argument("--warm", type=int, default=1)
    p.add_argument(
        "--warm-once",
        action="store_true",
        help="retain warm turns on the first repetition only",
    )
    p.add_argument(
        "--readback",
        action="store_true",
        help="copy the vocabulary and do argmax on CPU",
    )
    p.add_argument(
        "--matched",
        action="store_true",
        help="teacher-force the frozen stock trajectory",
    )
    a = p.parse_args()
    if (
        a.repeats < 1
        or a.warm < 0
        or len(set(a.mode)) != len(a.mode)
        or len(set(a.p)) != len(a.p)
    ):
        p.error("invalid repetition count or duplicate mode/prompt")
    if os.getenv("ZE_ENABLE_TRACING_LAYER") == "1":
        p.error("disable tracing during timing")
    os.environ.setdefault("OMP_NUM_THREADS", "8")
    os.environ.setdefault("OMP_WAIT_POLICY", "PASSIVE")
    os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
    a.hashes = build_stamp()
    reference = archive(a.baseline)
    a.out.mkdir(parents=True, exist_ok=False)
    save(
        a.out / "settings.json",
        {
            **vars(a),
            "argv": sys.argv,
            "script": sha(Path(__file__)),
            "omp_threads": os.environ["OMP_NUM_THREADS"],
        },
    )
    for i, length in enumerate(a.p):
        for repeat in range(a.repeats):
            for mode in a.mode if (i + repeat) % 2 == 0 else a.mode[::-1]:
                launch(a, mode, length, repeat)
    require(a.hashes == build_stamp(), "changed build")
    save(a.out / "summary.json", summarize(a, reference))


if __name__ == "__main__":
    main()
