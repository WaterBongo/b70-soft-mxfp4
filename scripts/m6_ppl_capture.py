"""Collect all 128 FP32 vocabulary rows from an untimed, traced M6 forward."""

import argparse
import fcntl
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.bench_m6 import LOCK, check_digests, cold, idle, save


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument(
        "--model",
        type=Path,
        default=Path.home() / "b70-mxfp4/models/DeepSeek-V4.1-Flash",
    )
    parser.add_argument(
        "--baseline", type=Path, default=Path.home() / "b70-integration/dsv41-real"
    )
    a = parser.parse_args()
    a.p = 128
    a.out.mkdir(parents=True, exist_ok=False)
    os.environ["ZE_ENABLE_TRACING_LAYER"] = "1"
    os.environ.setdefault("OMP_NUM_THREADS", "8")
    with LOCK.open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        hashes = check_digests()
        import torch

        from mxfp4_infer.dsv41 import Engine
        from verifier.m6_dsv41_verifier import PROMPTS, audit, digest, prompt, traced

        ids = prompt(a)
        trace = a.out / "m6.trace"
        pages = cold(a.model)
        before = idle()
        with traced(trace):
            engine = Engine(a.model, max_prefill=128)
            logits = engine.run(ids, detail=True)["logits"].cpu().contiguous()
            del engine
        meta = {
            "hashes": hashes,
            "cold": pages,
            "idle_before": before,
            "idle_after": idle(),
            "trace": audit([trace]),
            "input": PROMPTS[128],
            "logits": digest(logits),
        }
        if (
            logits.shape != (128, 129280)
            or logits.dtype != torch.float32
            or not torch.isfinite(logits).all()
            or check_digests() != hashes
        ):
            raise RuntimeError("M6 capture failed")
        logits.numpy().tofile(a.out / "logits.f32")
        save(a.out / "result.json", meta)
        print("M6 P128 captured", meta["logits"], "launches", meta["trace"]["launches"])


if __name__ == "__main__":
    main()
