"""Follow the archived stock prefixes to control for different greedy histories.

Timing is separate from the locked, traced trajectory. Materialize each
full-vocabulary vector on the CPU as in bench_m6.py and include argmax.
Never use the archived logits in the engine. Feed one reference ID only
after the previous prediction is complete.
"""

import argparse
import fcntl
import hashlib
import os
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

sys.path.insert(0, str(ROOT))


def measure(a, hybrid, ids, reference):
    import torch

    from mxfp4_infer.dsv41 import Engine
    from verifier.m6_dsv41_verifier import compare, digest

    expected = reference.argmax(-1).tolist()
    pages = cold(a.model)
    fraction = idle()
    started = time.perf_counter()
    engine = Engine(a.model, cpu_cold=hybrid)
    setup = time.perf_counter() - started
    before = snapshot(engine)
    rows, choices = [], []

    def predict(chunk, offset):
        scores = engine.run(chunk, start=offset)["logits"][-1]
        choices.append(int(scores.argmax()))
        rows.append(scores)

    t = time.perf_counter()
    predict(ids, 0)
    ttft = time.perf_counter() - t
    middle = snapshot(engine)
    ticks = [time.perf_counter_ns()]
    for j, token in enumerate(expected[:-1]):
        predict([token], len(ids) + j)
        ticks.append(time.perf_counter_ns())
    after = snapshot(engine)
    decode = delta(middle, after)
    if sum(decode[f"tier{i}"] for i in range(3)) != 128 * 240:
        raise RuntimeError("missing decode experts")
    if hybrid and not decode["tier2"]:
        raise RuntimeError("CPU cold fallback unexercised")
    mem = memory(os.getpid())
    if mem["VmSwap"] or mem["vram0"] > 29.5 * 2**30:
        raise RuntimeError(f"memory outside budget {mem}")
    got = torch.stack(rows)
    record = {
        "p": a.p,
        "hybrid": hybrid,
        "setup_s": setup,
        "ttft_s": ttft,
        "tg64": 64e9 / (ticks[64] - ticks[0]),
        "tg128": 128e9 / (ticks[128] - ticks[0]),
        "prefill": delta(before, middle),
        "decode": decode,
        "memory": mem,
        "cold_pages": sum(pages[-1].values()),
        "gt_idle": fraction,
        "ndiff": sum(x != y for x, y in zip(expected, choices, strict=True)),
        "logits_digest": digest(got),
        "gold_metrics": compare(reference, got),
        "ids": choices,
    }
    print(a.p, hybrid, record["ttft_s"], record["tg128"], record["ndiff"], flush=True)
    return record, got


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--p", required=True, type=int, choices=(128, 512, 2048))
    p.add_argument("--pair", action="store_true")
    p.add_argument(
        "--model",
        type=Path,
        default=Path.home() / "b70-mxfp4/models/DeepSeek-V4.1-Flash",
    )
    p.add_argument(
        "--baseline", type=Path, default=Path.home() / "b70-integration/dsv41-real"
    )
    a = p.parse_args()
    if a.out.exists() or os.getenv("ZE_ENABLE_TRACING_LAYER") == "1":
        raise ValueError("use a fresh output path with tracing disabled")
    os.environ.setdefault("OMP_WAIT_POLICY", "PASSIVE")
    os.environ.setdefault("OMP_NUM_THREADS", "8")
    with LOCK.open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        hashes = check_digests()
        import numpy as np
        import torch

        from verifier.m6_dsv41_verifier import GOLD, compare, prompt

        ids = prompt(a)
        (f,) = (a.baseline / "runs").glob(f"p{a.p}-parity*-stock/logits.f32")
        if hashlib.sha256(f.read_bytes()).hexdigest() != GOLD[a.p]:
            raise RuntimeError("changed gold logits")
        ref = torch.from_numpy(np.fromfile(f, dtype="<f4")).reshape(129, 129280)
        with torch.inference_mode():
            gpu, scores = measure(a, False, ids, ref)
            result = {"hashes": hashes, "gpu": gpu}
            if a.pair:
                hybrid, other = measure(a, True, ids, ref)
                parity = compare(scores, other)
                parity["ndiff"] = int((scores.argmax(-1) != other.argmax(-1)).sum())
                parity["bit_differences"] = int(
                    (scores.view(torch.int32) != other.view(torch.int32)).sum()
                )
                result.update(hybrid=hybrid, gpu_vs_hybrid=parity)
        if hashes != check_digests():
            raise RuntimeError("build changed")
        save(a.out, result)
        if a.pair and not result["gpu_vs_hybrid"]["passed"]:
            raise RuntimeError("CPU cold parity failed")


if __name__ == "__main__":
    main()
