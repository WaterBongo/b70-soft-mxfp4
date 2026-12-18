"""Untimed P128 drift diagnostic. This does not replace the locked trajectory test.

source env.sh
python scripts/check_m6_oracle.py --prepare  # once, CPU only (~5 min), populates file cache
python scripts/check_m6_oracle.py --out build/m6/diagnostic.json
"""

import argparse
import fcntl
import hashlib
import json
import os
import resource
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.bench_m6 import BUILD, LOCK, check_digests, idle, save, snapshot


def prepare(a, ids):
    """Replay the locked oracle, releasing per-shard mappings between layers."""
    import torch

    from verifier.m6_dsv41_verifier import digest
    from verifier.m6_reference import Reference, _mix

    a.reference.mkdir(parents=True, exist_ok=False)
    t = time.perf_counter()
    ref = Reference.load(a.model)
    x = ref.w["embed.weight"][ids].unsqueeze(1).expand(-1, 4, -1)
    pre = torch.zeros(len(ids), 4)
    pre[:, 0] = 1
    result = {"ids": ids, "layers": [], "pre": [], "routes": []}
    for i in range(ref.cfg["num_hidden_layers"]):
        x, pre, routes = ref.block(i, ids, x, pre)
        ref.w.handles.clear()
        result["layers"].append(x)
        result["pre"].append(pre)
        result["routes"].append(routes)
        print("CPU layer", i, flush=True)
    y = ref._rms(_mix(x, pre), "norm")
    result["logits"] = torch.nn.functional.linear(
        y.float(), ref.w["head.weight"].float()
    )
    elapsed = time.perf_counter() - t
    torch.save(result, a.reference / "oracle.pt")
    info = {
        "elapsed_s": elapsed,
        "threads": torch.get_num_threads(),
        "peak_rss_gib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20,
        "logits_digest": digest(result["logits"]),
    }
    save(a.reference / "result.json", info)
    print(info)


def inspect(ref, got, gold):
    import torch

    from verifier.m6_dsv41_verifier import compare, digest

    records = []
    for i in range(40):
        x, y = ref["layers"][i], got["layers"][i]
        routes = ref["routes"][i]
        candidate = got["routes"][i]
        if routes.shape != candidate.shape or routes.shape != (128, 6):
            raise ValueError("invalid routing tensor")
        # Count replacements as set differences, ignoring order among the top six.
        lost = (routes[:, :, None] != candidate[:, None, :]).all(-1).sum(1)
        changed = (lost > 0).nonzero().flatten().tolist()
        row = {
            "layer": i,
            "state": compare(x, y),
            "state_bf16_differences": int(
                (x.view(torch.int16) != y.view(torch.int16)).sum()
            ),
            "pre": compare(ref["pre"][i], got["pre"][i]),
            "changed_route_tokens": changed,
            "replaced_experts": int(lost.sum()),
        }
        records.append(row)
        print(
            f"{i:02d} state rel_l2 {row['state']['rel_l2']:.7f}, cosine {row['state']['cosine']:.7f}, route changes {len(changed)}/128"
        )
    cpu = ref["logits"]
    gpu = got["logits"]
    return {
        "layers": records,
        "all_prompt_logits": compare(cpu, gpu),
        "changed_top1": int((cpu.argmax(1) != gpu.argmax(1)).sum()),
        "final_prompt_logits": compare(cpu[-1:], gpu[-1:]),
        "xe_vs_cpu": compare(gold, cpu[-1:]),
        "xe_vs_gpu": compare(gold, gpu[-1:]),
        "final_ids": {
            key: int(logits[-1].argmax())
            for key, logits in [("xe", gold), ("cpu", cpu), ("gpu", gpu)]
        },
        "cpu_digest": digest(cpu),
        "gpu_digest": digest(gpu),
    }


def diagnostic(a, ids):
    import numpy as np
    import torch

    from mxfp4_infer.dsv41 import Engine
    from verifier.m6_dsv41_verifier import GOLD, audit, digest, traced

    hashes = check_digests()
    oracle = torch.load(
        a.reference / "oracle.pt", weights_only=True, mmap=True, map_location="cpu"
    )
    info = json.loads((a.reference / "result.json").read_text())
    if (
        not torch.equal(oracle["ids"], ids)
        or digest(oracle["logits"]) != info["logits_digest"]
    ):
        raise ValueError("mismatched CPU replay")
    (path,) = (a.baseline / "runs").glob("p128-parity*-stock/logits.f32")
    if hashlib.sha256(path.read_bytes()).hexdigest() != GOLD[128]:
        raise ValueError("mismatched xe-serve reference")
    xe = torch.from_numpy(np.fromfile(path, dtype="<f4", count=129280)).reshape(1, -1)
    log = Path(str(a.out) + ".trace")
    print("GT idle", idle(), flush=True)
    with traced(log):
        engine = Engine(a.model, max_prefill=128, cpu_cold=a.hybrid)
        result = engine.run(ids.tolist(), detail=True)
        counters = snapshot(engine)
        del engine
    report = inspect(oracle, result, xe)
    report.update(hybrid=a.hybrid, counters=counters, hashes=hashes, trace=audit([log]))
    if hashes != check_digests():
        raise RuntimeError("binaries or verifier changed during diagnostic")
    save(a.out, report)
    print(json.dumps({k: v for k, v in report.items() if k != "layers"}, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model",
        type=Path,
        default=Path.home() / "b70-mxfp4/models/DeepSeek-V4.1-Flash",
    )
    parser.add_argument(
        "--baseline", type=Path, default=Path.home() / "b70-integration/dsv41-real"
    )
    parser.add_argument("--reference", type=Path, default=BUILD / "cpu128")
    parser.add_argument("--hybrid", action="store_true")
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--prepare", action="store_true")
    action.add_argument("--out", type=Path)
    a = parser.parse_args()
    a.p = 128
    if a.out and a.out.exists():
        parser.error("use a fresh output file")
    os.environ.setdefault("OMP_NUM_THREADS", "8")
    if not a.prepare:
        os.environ["ZE_ENABLE_TRACING_LAYER"] = "1"
    with LOCK.open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        subprocess.run(
            ["sha256sum", "--quiet", "-c", "verifier/M6_VERIFIER.sha256"],
            cwd=ROOT,
            check=True,
        )
        import torch

        from verifier.m6_dsv41_verifier import prompt

        with torch.inference_mode():
            ids = torch.tensor(prompt(a))
            if a.prepare:
                prepare(a, ids)
            else:
                diagnostic(a, ids)


if __name__ == "__main__":
    main()
