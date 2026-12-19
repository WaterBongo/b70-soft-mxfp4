"""Profile a short, cold, teacher-forced DeepSeek replay. Never score the profiled rate.

    source env.sh
    export OMP_NUM_THREADS=8 OMP_WAIT_POLICY=PASSIVE
    python scripts/m6_xray_build.py --build build/m6/profile
    python scripts/m6_xray.py --build build/m6/profile --out build/m6/xray --greedy
    python scripts/m6_xray_report.py build/m6/xray --peak 608

The build helper accepts --source for an earlier, clean worktree. Omit --greedy
for the original host readback. Both runs follow archived stock token history.
--host-only disables GPU collection as a timing control. All variants acquire
the GPU lock and evict the checkpoint first. Use fresh output directories.
"""

import argparse
import ctypes
import fcntl
import hashlib
import inspect
import json
import math
import os
import resource
import shutil
import signal
import struct
import subprocess
import sys
import time
from pathlib import Path

from bench_m6 import (
    CARD,
    LOCK,
    ROOT,
    cold,
    delta,
    idle,
    memory,
    resident_pages,
    save,
    snapshot,
)


def monitor(pid, path):
    freq = CARD / "tile0/gt0/freq0"
    with path.open("x") as out:
        while True:
            try:
                row = {"time": time.time_ns(), **memory(pid)}
                for field in ("cur_freq", "act_freq", "rp0_freq", "throttle/status"):
                    src = freq / field
                    if src.exists():
                        row[field] = int(src.read_text())
                print(json.dumps(row), file=out, flush=True)
            except (FileNotFoundError, ProcessLookupError):
                break
            time.sleep(0.025)


def pages(model):
    count = 0
    for path in model.glob("*.safetensors"):
        with path.open("rb") as f:
            count += resident_pages(f.fileno())
    return count


def usage():
    u = resource.getrusage(resource.RUSAGE_SELF)
    return {
        k: getattr(u, "ru_" + k)
        for k in ("utime", "stime", "minflt", "majflt", "nvcsw", "nivcsw")
    }


def launch(args, out, workers):
    if shutil.which(args[0]):
        with out.open("xb") as log:
            workers.append(
                subprocess.Popen(
                    args, stdout=log, stderr=log, env={**os.environ, "LC_ALL": "C"}
                )
            )


def run(a, workers):
    if not a.host_only:
        os.environ["ZE_ENABLE_TRACING_LAYER"] = "1"
    sys.path[:0] = [str(a.build), str(ROOT)]
    lib = ctypes.CDLL(str(a.build / "profile.so"), mode=ctypes.RTLD_GLOBAL)
    lib.xray_now.restype = ctypes.c_uint64
    if rc := lib.xray_start(int(not a.host_only)):
        raise RuntimeError(f"PTI start failed ({rc})")
    from mxfp4_infer.dsv41 import Engine
    from verifier.m6_dsv41_verifier import GOLD, prompt

    ids = prompt(a)
    (gold,) = (a.baseline / "runs").glob(f"p{a.p}-parity*-stock/logits.f32")
    if hashlib.sha256(gold.read_bytes()).hexdigest() != GOLD[a.p]:
        raise RuntimeError("invalid archived stock logits")
    history = struct.unpack("<129i", gold.with_name("ids.i32").read_bytes())
    raw = {
        "p": a.p,
        "steps": a.steps,
        "pti": not a.host_only,
        "device": str(CARD.resolve()),
        "build": str(a.build),
        "source": json.loads((a.build / "source.json").read_bytes()),
    }
    raw["evicted"] = sum(cold(a.model)[-1].values())
    raw["idle"] = idle()
    launch(
        [
            sys.executable,
            str(Path(__file__).resolve()),
            "--monitor",
            str(os.getpid()),
            "--out",
            str(a.out / "sysfs.jsonl"),
        ],
        a.out / "monitor.log",
        workers,
    )
    launch(["iostat", "-y", "-xz", "1"], a.out / "iostat.log", workers)
    print("Loading profile replica", a.build, "idle", raw["idle"], flush=True)
    engine = Engine(a.model)
    raw["setup"] = snapshot(engine)
    raw["resident_after_setup"] = pages(a.model)
    raw["greedy"] = a.greedy
    if a.greedy and "greedy" not in inspect.signature(engine.run).parameters:
        raise ValueError("profiled build lacks device greedy support")

    def predict(chunk, off):
        if raw["greedy"]:
            return int(engine.run(chunk, start=off, greedy=True)["token"])
        logits = engine.run(chunk, start=off)["logits"][-1]
        winner = int(logits.argmax())
        if not math.isfinite(logits[winner]):
            raise RuntimeError("nonfinite logit")
        return winner

    print("Prefill", a.p, flush=True)
    raw["prefill_start"] = lib.xray_now()
    first = predict(ids, 0)
    raw["prefill_end"] = lib.xray_now()
    middle = snapshot(engine)
    raw["prefill"] = delta(raw["setup"], middle)
    raw["resident_after_prefill"] = pages(a.model)
    launch(
        [
            "perf",
            "stat",
            "-x,",
            "-e",
            "task-clock,context-switches,cpu-migrations,minor-faults,major-faults,cycles,instructions",
            "-p",
            str(os.getpid()),
        ],
        a.out / "perf.log",
        workers,
    )
    time.sleep(0.15)
    print("Decode", a.steps, flush=True)
    chosen, ticks = [first], []
    usage0 = usage()
    ticks.append(lib.xray_now())
    for i, token in enumerate(history[: a.steps]):
        chosen.append(predict([token], a.p + i))
        ticks.append(lib.xray_now())
    raw["usage"] = {k: v - usage0[k] for k, v in usage().items()}
    raw["ticks"] = ticks
    raw["chosen"] = chosen
    raw["decode"] = delta(middle, snapshot(engine))
    raw["resident_after_decode"] = pages(a.model)
    raw["memory"] = memory(os.getpid())
    raw["timestamp_errors"] = lib.xray_stop(os.fsencode(a.out / "timeline.tsv"))
    save(a.out / "run.json", raw)
    print("Captured", raw["decode"], "PTI rc", raw["timestamp_errors"], flush=True)
    if raw["timestamp_errors"]:
        raise RuntimeError("PTI reported missing or invalid timestamps")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--build", type=Path)
    ap.add_argument("--p", type=int, choices=(128, 512, 2048), default=128)
    ap.add_argument("--steps", type=int, choices=range(1, 129), default=32)
    ap.add_argument("--host-only", action="store_true")
    ap.add_argument(
        "--greedy", action="store_true", help="use the native GPU argmax path"
    )
    ap.add_argument("--monitor", type=int, help=argparse.SUPPRESS)
    ap.add_argument(
        "--baseline", type=Path, default=Path.home() / "b70-integration/dsv41-real"
    )
    ap.add_argument(
        "--model",
        type=Path,
        default=Path.home() / "b70-mxfp4/models/DeepSeek-V4.1-Flash",
    )
    a = ap.parse_args()
    if a.monitor:
        monitor(a.monitor, a.out)
        return
    if not a.build:
        ap.error("--build is required")
    a.build = a.build.resolve(strict=True)
    a.out.mkdir(parents=True, exist_ok=False)
    workers = []
    with LOCK.open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        subprocess.run(
            ["sha256sum", "--quiet", "-c", "verifier/M6_VERIFIER.sha256"],
            cwd=ROOT,
            check=True,
        )
        try:
            run(a, workers)
        finally:
            for worker in workers:
                if worker.poll() is None:
                    worker.send_signal(
                        signal.SIGINT if worker.args[0] == "perf" else signal.SIGTERM
                    )
                    worker.wait(timeout=10)
    subprocess.run(
        [sys.executable, Path(__file__).with_name("m6_xray_report.py"), a.out],
        check=True,
    )


if __name__ == "__main__":
    main()
