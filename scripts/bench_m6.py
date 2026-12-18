"""Cold and retained-tier DeepSeek-V4.1 trials on one B70.

source env.sh
python scripts/bench_m6.py --out build/m6/trials --mode gpu hybrid --repeats 2 --samples

The launcher samples its child's DRM and process memory independently of the
Python GIL. Each child obtains the shared lock and starts a single engine.
The CPU oracle and validation passes must run separately from timed trials.
"""

import argparse
import ctypes as ct
import fcntl
import hashlib
import itertools
import json
import math
import mmap
import multiprocessing as mp
import os
import re
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BUILD = ROOT / "build/m6"
LOCK = Path("/tmp/b70-mxfp4-gpu.lock")
CARD = Path("/sys/class/drm/card0/device")
COUNTERS = (
    "tier0",
    "tier1",
    "tier2",
    "expert_read_bytes",
    "expert_h2d_bytes",
    "engram_rows",
    "engram_read_bytes",
    "host_pool_bytes",
    "store_device_bytes",
    "pinned_window_bytes",
    "arena_bytes",
    "attention_bytes",
)
QUESTIONS = {
    "coding": "Write a Python function that returns the first repeated integer in a list, or None. Show just the function.",
    "math": "A train covers 90 km in 75 minutes. How fast is it in km/h? Show the arithmetic briefly.",
    "reasoning": "Ava finished before Ben. Cara finished after Ben. Who finished in the middle? Explain in one sentence.",
}


def save(path, obj):
    with path.open("x") as f:
        json.dump(obj, f, indent=2, allow_nan=False, default=str)
        f.write("\n")


def check_digests():
    result = {}
    for path in (ROOT / "verifier/M6_VERIFIER.sha256", BUILD / "binaries.digest"):
        subprocess.run(["sha256sum", "--quiet", "-c", path], cwd=ROOT, check=True)
        result[path.name] = hashlib.sha256(path.read_bytes()).hexdigest()
    return result


def resident_pages(fd):
    """Count page-cache hits without faulting the mapped file into RAM."""
    size = os.fstat(fd).st_size
    pages = (size + mmap.PAGESIZE - 1) // mmap.PAGESIZE
    flags = (ct.c_ubyte * pages)()
    libc = ct.CDLL(None, use_errno=True)
    with mmap.mmap(fd, 0, access=mmap.ACCESS_COPY) as view:
        address = ct.addressof(ct.c_char.from_buffer(view))
        if libc.mincore(ct.c_void_p(address), ct.c_size_t(size), flags):
            raise OSError(ct.get_errno(), "mincore")
    # mincore defines only the low bit of each returned byte.
    return bytes(flags).translate(bytes([0, 1]) * 128).count(1)


def cold(model):
    files = sorted(model.glob("model-*-of-*.safetensors"))
    if len(files) != 48:
        raise RuntimeError(f"expected 48 model shards, got {len(files)}")
    files.append(model / "engram_meta.safetensors")
    attempts = []
    for _ in range(3):
        for path in files:
            with path.open("rb") as f:
                os.posix_fadvise(f.fileno(), 0, 0, os.POSIX_FADV_DONTNEED)
        counts = {}
        for path in files:
            with path.open("rb") as f:
                counts[path.name] = resident_pages(f.fileno())
        attempts.append(counts)
        if not any(counts.values()):
            return attempts
        time.sleep(0.5)
    raise RuntimeError(f"model still resident after eviction: {counts}")


def idle():
    if (CARD / "device").read_text().strip() != "0xe223":
        raise RuntimeError("card0 is not the expected Arc Pro B70")
    path = CARD / "tile0/gt0/gtidle/idle_residency_ms"
    for _ in range(120):
        t, before = time.monotonic(), int(path.read_text())
        time.sleep(0.25)
        fraction = (int(path.read_text()) - before) / ((time.monotonic() - t) * 1000)
        if fraction >= 0.9:
            return min(fraction, 1)
    raise RuntimeError("GT0 busy for 30 seconds")


def memory(pid):
    proc = Path(f"/proc/{pid}")
    status = (proc / "status").read_text()
    peaks = {
        k: int(v) * 1024
        for k, v in re.findall(
            r"^(VmRSS|VmHWM|VmSwap):\s*(\d+) kB", status, re.MULTILINE
        )
    }
    clients = {}
    for info in (proc / "fdinfo").iterdir():
        try:
            text = info.read_text()
        except (FileNotFoundError, ProcessLookupError):
            continue
        client = re.search(r"^drm-client-id:\s*(\d+)", text, re.MULTILINE)
        if not client or client[1] in clients:
            continue
        regions = {}
        for name, size, unit in re.findall(
            r"^drm-resident-([\w-]+):\s*(\d+)[ \t]*(\w*)$", text, re.MULTILINE
        ):
            regions[name] = (
                int(size)
                * {"": 1, "B": 1, "bytes": 1, "KiB": 1024, "MiB": 2**20, "GiB": 2**30}[
                    unit
                ]
            )
        clients[client[1]] = regions
    for regions in clients.values():
        for k, v in regions.items():
            peaks[k] = peaks.get(k, 0) + v
    return peaks


def read_bytes():
    return int(
        re.search(
            r"^read_bytes:\s*(\d+)", Path("/proc/self/io").read_text(), re.MULTILINE
        )[1]
    )


def snapshot(engine):
    stats = dict(zip(COUNTERS, engine.stats(), strict=True))
    stats["process_read_bytes"] = read_bytes()
    # Whole-device sectors are a cross-check, not process attribution.
    stats["nvme_read_bytes"] = (
        int(Path("/sys/block/nvme0n1/stat").read_text().split()[2]) * 512
    )
    return stats


def delta(before, after):
    out = {k: v - before[k] for k, v in after.items() if k not in COUNTERS[-5:]}
    count = sum(out[k] for k in COUNTERS[:3])
    if count:
        out["tier_fractions"] = [out[k] / count for k in COUNTERS[:3]]
    return out


def generate(engine, ids, steps, eos=None):
    # CPU logits imply completion of the queued graph. Include the host
    # argmax in each interval. Do not read the gold tokens during inference.
    def predict(tokens, start):
        logits = engine.run(tokens, start=start)["logits"]
        if logits.device.type != "cpu" or logits.shape[-1] != 129280:
            raise ValueError("expected full vocabulary logits on CPU")
        winner = int(logits[-1].argmax())
        if not math.isfinite(logits[-1, winner].item()):
            raise RuntimeError("nonfinite greedy score")
        return winner

    before = snapshot(engine)
    t = time.perf_counter_ns()
    tokens = [predict(ids, 0)]
    ttft = (time.perf_counter_ns() - t) / 1e9
    middle = snapshot(engine)
    ticks = [time.perf_counter_ns()]
    for j in range(steps):
        if tokens[-1] == eos:
            break
        tokens.append(predict([tokens[-1]], len(ids) + j))
        ticks.append(time.perf_counter_ns())
    after = snapshot(engine)
    n = len(tokens) - 1
    if sum(after[k] - middle[k] for k in COUNTERS[:3]) != n * 40 * 6:
        raise RuntimeError("missing decode expert assignments")
    rates = {
        f"tg{k}": k * 1e9 / (ticks[k] - ticks[0]) for k in {64, 128, n} if 0 < k <= n
    }
    return dict(
        p=len(ids),
        ttft_s=ttft,
        **rates,
        ids=tokens,
        step_ns=[b - a for a, b in itertools.pairwise(ticks)],
        prefill=delta(before, middle),
        decode=delta(middle, after),
        totals=after,
    )


def chat(engine, model, out):
    from jinja2.sandbox import ImmutableSandboxedEnvironment
    from tokenizers import Tokenizer

    tok = Tokenizer.from_file(str(model / "tokenizer.json"))
    env = ImmutableSandboxedEnvironment(
        extensions=["jinja2.ext.loopcontrols"], trim_blocks=True, lstrip_blocks=True
    )
    template = env.from_string((model / "chat_template.jinja").read_text())
    eos = tok.token_to_id("<｜end▁of▁sentence｜>")
    history = []
    for key, question in QUESTIONS.items():
        history.append({"role": "user", "content": question})
        rendered = template.render(
            messages=history, thinking_mode="chat", add_generation_prompt=True
        )
        ids = tok.encode(rendered, add_special_tokens=False).ids
        row = generate(engine, ids, 127, eos)
        answer = tok.decode(row["ids"], skip_special_tokens=True)
        row.update(
            prompt=rendered, question=question, answer=answer, eos=row["ids"][-1] == eos
        )
        save(out / f"{key}.json", row)
        history.append({"role": "assistant", "content": answer})
        print(key, answer, flush=True)


def trial(a, out, mode, p):
    sys.path.insert(0, str(ROOT))
    with LOCK.open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        hashes = check_digests()
        from mxfp4_infer.dsv41 import Engine
        from verifier.m6_dsv41_verifier import GOLD, prompt

        a.p = p
        if p:
            ids = prompt(a)
            if len(ids) != p:
                raise RuntimeError("wrong prompt length")
        pages = cold(a.model)
        fraction = idle()
        t = time.perf_counter()
        engine = Engine(
            a.model, cpu_cold=mode == "hybrid", vslots=a.vslots, hslots=a.hslots
        )
        load = time.perf_counter() - t
        save(
            out / "setup.json",
            {
                "hashes": hashes,
                "mode": mode,
                "p": p,
                "load_s": load,
                "residency_pages": pages,
                "gt_idle": fraction,
                "stats": snapshot(engine),
            },
        )
        if p:
            rows = []
            for turn in range(a.warm + 1):
                row = generate(engine, ids, 128)
                rows.append(row)
                print(
                    out.name, turn, row["ttft_s"], row["tg64"], row["tg128"], flush=True
                )
            # Compare the freely generated continuation only after all timers stop.
            import numpy as np

            (gold,) = (a.baseline / "runs").glob(f"p{p}-parity*-stock/logits.f32")
            if hashlib.sha256(gold.read_bytes()).hexdigest() != GOLD[p]:
                raise RuntimeError("gold digest mismatch")
            expected = np.fromfile(gold, "<f4").reshape(129, -1).argmax(1)
            for turn, row in enumerate(rows):
                diff = np.flatnonzero(expected != row["ids"])
                row.update(
                    ndiff_xe=int(diff.size),
                    first_diff_xe=int(diff[0]) if diff.size else None,
                    ndiff_cold=int(
                        np.count_nonzero(np.array(rows[0]["ids"]) != row["ids"])
                    ),
                )
                save(out / ("cold.json" if not turn else f"warm{turn}.json"), row)
        else:
            chat(engine, a.model, out)
        if hashes != check_digests():
            raise RuntimeError("binaries or verifier changed during trial")
        save(
            out / "done.json",
            {
                "hashes": hashes,
                "stats": snapshot(engine),
                "memory": memory(os.getpid()),
            },
        )
        del engine


def launch(a, label, mode, p):
    out = a.out / label
    out.mkdir()
    proc = mp.get_context("spawn").Process(target=trial, args=(a, out, mode, p))
    proc.start()
    samples = []
    while proc.is_alive():
        try:
            samples.append({"time_ns": time.time_ns(), "bytes": memory(proc.pid)})
        except (ProcessLookupError, FileNotFoundError):
            break
        proc.join(1.5)
    proc.join()
    if (out / "done.json").exists():
        samples.append(
            {
                "time_ns": time.time_ns(),
                "bytes": json.loads((out / "done.json").read_text())["memory"],
            }
        )
    peaks = {}
    for entry in samples:
        for k, v in entry["bytes"].items():
            peaks[k] = max(v, peaks.get(k, 0))
    save(
        out / "memory.json",
        {"samples": samples, "peak_bytes": peaks, "exitcode": proc.exitcode},
    )
    if not any(k.startswith("vram") for k in peaks):
        print(f"WARNING: {label} lacks DRM VRAM samples", file=sys.stderr)
    if proc.exitcode or not (out / "done.json").exists() or peaks.get("VmSwap", 0):
        raise RuntimeError(
            f"{label} failed or swapped: exit {proc.exitcode}, peaks {peaks}"
        )


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--model",
        type=Path,
        default=Path.home() / "b70-mxfp4/models/DeepSeek-V4.1-Flash",
    )
    ap.add_argument(
        "--baseline", type=Path, default=Path.home() / "b70-integration/dsv41-real"
    )
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument(
        "--p", type=int, nargs="*", choices=[128, 512, 2048], default=[128, 512, 2048]
    )
    ap.add_argument("--mode", nargs="+", choices=["gpu", "hybrid"], default=["gpu"])
    ap.add_argument("--repeats", type=int, default=1)
    ap.add_argument("--warm", type=int, default=1)
    ap.add_argument("--samples", action="store_true")
    ap.add_argument("--vslots", type=int, default=1088)
    ap.add_argument("--hslots", type=int, default=5700)
    a = ap.parse_args()
    if a.warm < 0 or a.repeats < 1 or (not a.p and not a.samples):
        ap.error("use positive repeats and specify prompts or --samples")
    if os.getenv("ZE_ENABLE_TRACING_LAYER") == "1":
        ap.error("disable tracing for timed runs")
    os.environ.setdefault("OMP_NUM_THREADS", "8")
    os.environ.setdefault("OMP_WAIT_POLICY", "PASSIVE")
    os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
    a.out.mkdir(parents=True, exist_ok=True)
    save(
        a.out / "settings.json",
        dict(
            **vars(a),
            argv=sys.argv,
            omp_threads=os.environ["OMP_NUM_THREADS"],
            script=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        ),
    )
    for i, p in enumerate(a.p):
        for rep in range(a.repeats):
            for mode in a.mode if (i + rep) % 2 == 0 else a.mode[::-1]:
                launch(a, f"p{p}-{rep}-{mode}", mode, p)
    if a.samples:
        launch(a, "chat-" + a.mode[0], a.mode[0], 0)


if __name__ == "__main__":
    main()
