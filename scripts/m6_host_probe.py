"""Compare first touch of the expert bank with faults in ordinary greedy decode."""

import argparse
import fcntl
import hashlib
import os
import re
import resource
import sys
import time
from pathlib import Path

from bench_m6 import LOCK, ROOT, cold, delta, idle, memory, save, snapshot
from bench_m6_v2 import build_stamp


def bank_pages(size):
    """Find the anonymous bank by address extent. Never access mapped data."""
    candidates = []
    for section in re.split(
        r"(?m)(?=^[a-f0-9]+-[a-f0-9]+ )", Path("/proc/self/smaps").read_text()
    ):
        if not section:
            continue
        hdr = section.splitlines()[0].split()
        if len(hdr) != 5 or hdr[1] != "rw-p" or hdr[4] != "0":
            continue
        values = {
            k: int(n) * 1024
            for k, n in re.findall(
                r"(?m)^(Size|Rss|Swap|AnonHugePages):\s+(\d+) kB", section
            )
        }
        if values["Size"] >= size:
            candidates.append(values)
    if len(candidates) != 1:
        raise RuntimeError(
            f"expected one bank of at least {size} bytes, found {candidates}"
        )
    return candidates[0]


def probe(a):
    sys.path.insert(0, str(ROOT))
    import numpy as np

    from mxfp4_infer.dsv41 import Engine
    from verifier.m6_dsv41_verifier import GOLD, prompt

    if os.getenv("ZE_ENABLE_TRACING_LAYER") == "1":
        raise RuntimeError("disable tracing")
    ids = prompt(a)
    (gold,) = (a.baseline / "runs").glob("p128-parity*-stock/logits.f32")
    if hashlib.sha256(gold.read_bytes()).hexdigest() != GOLD[a.p]:
        raise RuntimeError("archive changed")
    history = np.fromfile(gold, "<f4").reshape(129, 129280).argmax(1).tolist()
    result = {
        "hashes": build_stamp(),
        "cold_pages": sum(cold(a.model)[-1].values()),
        "idle": idle(),
        "turns": [],
    }
    engine = Engine(a.model)
    for turn in ("cold", "retained"):
        chosen = [int(engine.run(ids, greedy=True)["token"])]
        s = snapshot(engine)
        before = bank_pages(s["host_pool_bytes"])
        u = resource.getrusage(resource.RUSAGE_SELF)
        start = time.perf_counter_ns()
        for i, token in enumerate(history[:32]):
            chosen.append(int(engine.run([token], start=a.p + i, greedy=True)["token"]))
        elapsed = time.perf_counter_ns() - start
        end = resource.getrusage(resource.RUSAGE_SELF)
        change = delta(s, snapshot(engine))
        after = bank_pages(s["host_pool_bytes"])
        usage = {
            name: getattr(end, name) - getattr(u, name)
            for name in (
                "ru_minflt",
                "ru_majflt",
                "ru_utime",
                "ru_stime",
                "ru_nvcsw",
                "ru_nivcsw",
            )
        }
        result["turns"].append(
            {
                "turn": turn,
                "before": before,
                "after": after,
                "elapsed_ns": elapsed,
                "usage": usage,
                "decode": change,
                "ids": chosen,
                "mem": memory(os.getpid()),
            }
        )
        print(turn, usage, before, after, flush=True)
    if result["hashes"] != build_stamp():
        raise RuntimeError("build changed")
    save(a.out, result)


if __name__ == "__main__":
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
    p.set_defaults(p=128)
    a = p.parse_args()
    with LOCK.open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        probe(a)
