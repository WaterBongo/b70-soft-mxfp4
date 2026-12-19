"""M6 v2 CPU gates for DeepSeek-V4.1-Flash. Run scripts/run_m6_v2.sh.

The CPU prefix is the independent reference. No xe-serve logits, continuations,
or performance measurements enter these decisions. The v1 manifest, verifier,
reference, fixture, and tracer remain unchanged.
"""

import argparse
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import secrets
import subprocess
import sys
import tempfile

import torch
import yaml
from tokenizers import Tokenizer

from verifier import m6_dsv41_verifier as v1
from verifier.m6_dsv41_verifier import BUILD, ROOT, compare, digest, require
from verifier.m6_fixture import write_fixture
from verifier.m6_reference import Reference

LOCK = Path("/tmp/b70-mxfp4-gpu.lock")
MANIFEST = ROOT / "verifier/M6_V2_VERIFIER.sha256"
MODEL = Path.home() / "b70-mxfp4/models/DeepSeek-V4.1-Flash"
CORPUS = Path.home() / "b70-mxfp4/models/m4-corpus/test.txt"
CPU = BUILD / "cpu128"
ROWS, VOCAB = 128, 129280
REGRESSION_SEEDS = (1234839972, 1470735240, 1867136665)
LAYER_ORDER = (0, 1, 14, 20, 36, 39)
MODEL_HASHES = {
    "config.json": "8be45ce0476004a3f529fd896115a4a2e800a129ad2d3ec05b16050f52e21879",
    "tokenizer.json": "c90dfa01249db1be4245780a052ede752e1361c612ac6d08e2bdada7d599476b",
    "model.safetensors.index.json": "74b0686a3d2891980d5e303251b075a3bccae2c2ff650747db2620a649b98fa8",
    "engram_meta.safetensors": "c619d2ecf7e02bff105c96c7ef9e2e1ef02c1cfb7d55369045d5da672561d88e",
}
CORPUS_HASH = "696cca6b65a171b0a358a4be6732cdfdf2dd6164a32e20fd70e3c13fc4dfae83"
TARGET_HASH = "8bd37fd9c37c26fbdf964e4a381ce974505bb1b654c96820c9d6c69a3a985768"
# Two independent 40-layer CPU replays on the benchmark host yielded these
# tensor hashes. Validate contents, not torch.save container metadata.
CPU_HASHES = {
    "layers": "0a5c88d9bf7ca8027ec2501243000d6db9ff5f0aca9b1e8c3dc1d5aed413190d",
    "pre": "453b7482aa36b721631150581ff82f57a0a4b28340076527d919ba0fabdcc658",
    "routes": "395127ed1ef78f31bb3db60a6d326623bca9d72b9d7cfe70265b234df28e2654",
    "logits": "53c47dd77066b1d1b1e2b183e66bb7147dd501b54e5920973bc583c0c72937c7",
}


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def identity():
    """Reject modified locks, a changed extension, or mixed AOT inventories."""
    files = (MANIFEST, ROOT / "verifier/M6_VERIFIER.sha256", BUILD / "binaries.digest")
    subprocess.run(["sha256sum", "--quiet", "-c", *files], cwd=ROOT, check=True)
    raw = Path((BUILD / "igc_path").read_text().strip())
    normalized = Path((BUILD / "dump_path").read_text().strip())
    result = {p.name: sha(p) for p in files}
    for label, folder in (("igc", raw), ("inventory", normalized)):
        parts = sorted(sha(f) for f in folder.rglob("*.zeinfo"))
        require(parts, f"missing {label} kernel inventory")
        result[label] = hashlib.sha256("".join(parts).encode()).hexdigest()
    return result


def prompt(model, corpus):
    for name, expected in MODEL_HASHES.items():
        require(sha(model / name) == expected, f"unexpected {name}")
    require(len(list(model.glob("model-*-of-*.safetensors"))) == 48, "missing shards")
    require(sha(corpus) == CORPUS_HASH, "WikiText-2 corpus changed")
    tokenizer = Tokenizer.from_file(str(model / "tokenizer.json"))
    bos = json.loads((model / "config.json").read_bytes())["bos_token_id"]
    tokens = [bos] + tokenizer.encode(corpus.read_text(), add_special_tokens=False).ids
    ids, truth = torch.tensor(tokens[:ROWS]), torch.tensor(tokens[1 : ROWS + 1])
    require(digest(ids.int()) == v1.PROMPTS[ROWS], "wrong P128 prompt")
    require(digest(truth.int()) == TARGET_HASH, "wrong next-token targets")
    return ids, truth


def load_cpu(folder, ids):
    """Regenerate with scripts/check_m6_oracle.py --prepare --reference DIR."""
    ref = torch.load(folder / "oracle.pt", mmap=True, weights_only=True, map_location="cpu")
    require(torch.equal(ref["ids"], ids), "CPU input mismatch")
    for key in ("layers", "pre", "routes"):
        require(len(ref[key]) == 40, f"short CPU replay: {key}")
        h = hashlib.sha256()
        for row in ref[key]:
            h.update(row.contiguous().view(torch.uint8).numpy())
        require(h.hexdigest() == CPU_HASHES[key], f"changed CPU {key}")
    require(digest(ref["logits"]) == CPU_HASHES["logits"], "changed CPU logits")
    return ref


def layer_metric(ref, got):
    ck = compare(ref, got)
    ck["passed"] = ck["cosine"] >= 0.9999 and ck["rel_l2"] <= 0.001
    return ck


def layers(a, Engine):
    """Isolate each block with the actual residual and HC input from the GPU.

    At M=8, layer 14 builds four compressed rows. Layer 20 replaces them
    with eight. Layer 36 computes the last selection that layer 39 reuses.
    """
    ids = prompt(a.model, a.corpus)[0][:8]
    engine = Engine(a.model)
    got = engine.run(ids.tolist(), detail=True)
    del engine
    ref = Reference.load(a.model)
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
        "passed": all(r["passed"] and r["pre"]["passed"] for r in rows.values()),
    }


def score(logits, truth):
    require(logits.shape == (ROWS, VOCAB), "missing vocabulary rows")
    require(logits.dtype == torch.float32 and torch.isfinite(logits).all(), "bad logits")
    x = logits.double()
    nll = torch.logsumexp(x, dim=1) - x[torch.arange(ROWS), truth]
    return {
        "sha256": digest(logits),
        "ppl": math.exp(float(nll.mean())),
        "correct": int((logits.argmax(1) == truth).sum()),
        "nll_nats": nll.tolist(),
    }


def evaluate(cpu, gpu, truth):
    reference, observed = score(cpu, truth), score(gpu, truth)
    delta = (observed["ppl"] - reference["ppl"]) / reference["ppl"]
    metric = compare(cpu, gpu)
    return {
        "cpu": reference,
        "gpu": observed,
        "ppl_delta_percent": delta * 100,
        "mean_cosine": metric["cosine"],
        "rel_l2": metric["rel_l2"],
        "ndiff": int((cpu.argmax(1) != gpu.argmax(1)).sum()),
        "passed": abs(delta) <= 0.001 and metric["cosine"] >= 0.999,
    }


def cpu_ppl(a, Engine):
    ids, truth = prompt(a.model, a.corpus)
    ref = load_cpu(a.cpu, ids)
    engine = Engine(a.model)
    out = engine.run(ids.tolist(), detail=True)
    require(len(out["layers"]) == 40, "short GPU replay")
    result = evaluate(ref["logits"], out["logits"], truth)
    result.update(
        count=ROWS,
        prompt_sha256=digest(ids.int()),
        target_sha256=digest(truth.int()),
        cpu_hashes=CPU_HASHES,
        residuals=[compare(ref["layers"][i], out["layers"][i]) for i in range(40)],
    )
    return result


def greedy(a, Engine):
    """Compare device argmax with host argmax for prefill and four continuations."""
    with tempfile.TemporaryDirectory(dir=BUILD) as path:
        ids = write_fixture(path, a.seed).tolist()
        expected, observed = [], []
        for fast, target in ((False, expected), (True, observed)):
            engine = Engine(path, force=2, max_prefill=32, capacity=64)
            for i in range(5):
                chunk = ids if i == 0 else [expected[i - 1]]
                start = 0 if i == 0 else len(ids) + i - 1
                if fast:
                    step = engine.run(chunk, start=start, greedy=True)
                    require("logits" not in step, "device argmax returned host logits")
                    target.append(int(step["token"]))
                else:
                    step = engine.run(chunk, start=start)
                    target.append(int(step["logits"][-1].argmax()))
            del engine
        return dict(seed=a.seed, expected=expected, observed=observed, passed=expected == observed)


WORKLOADS = {"mini": v1.mini, "layers": layers, "cpu_ppl": cpu_ppl, "greedy": greedy}


def save(path, record):
    with path.open("x") as stream:
        json.dump(record, stream, indent=2, allow_nan=False)
        stream.write("\n")


def kernels(folder):
    result = set()
    for f in folder.rglob("*.zeinfo"):
        for k in yaml.safe_load(f.read_bytes())["kernels"]:
            require(k["execution_env"]["grf_count"] == 128, f"bad GRF count in {f}")
            require(k["name"] not in result, f"duplicate entry in {f}")
            result.add(k["name"])
    require(result, "empty AOT inventory")
    return result


def coverage(paths, hashes):
    """Require every trace to match its original receipt and the same build."""
    require(paths and len(set(paths)) == len(paths), "empty or repeated trace list")
    traces = {}
    for log in paths:
        require(log.suffix == ".trace", "expected .json.trace")
        receipt = json.loads(log.with_suffix("").read_bytes())
        require(receipt["mode"] in WORKLOADS, "unexpected workload")
        require(receipt["hashes"] == hashes, "mixed build or changed manifest")
        require(sha(log) == receipt["trace_sha256"], "trace digest mismatch")
        require(v1.audit([log]) == receipt["trace"], "changed launch inventory")
        require(log.name not in traces, "ambiguous trace names")
        traces[log.name] = receipt["trace_sha256"]
    raw = kernels(Path((BUILD / "igc_path").read_text().strip()))
    normalized = kernels(Path((BUILD / "dump_path").read_text().strip()))
    combined = v1.audit(paths)
    require(raw == normalized and len(raw) == combined["compiled"], "bad AOT inventory")
    return dict(**combined, traces=traces)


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
    jobs.extend([("layers", "layers", None), ("cpu_ppl", "cpu_ppl", None),
                 ("greedy", "greedy", seeds[-1])])
    checks, logs = {}, []
    for name, mode, seed in jobs:
        path = a.out / f"{name}.json"
        cmd = [
            sys.executable, "-u", "-m", "verifier.m6_v2_verifier", mode,
            "--out", path, "--model", a.model, "--corpus", a.corpus, "--cpu", a.cpu,
        ]
        if seed is not None:
            cmd.extend(["--seed", str(seed)])
        process = subprocess.run(cmd, cwd=ROOT)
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
    return dict(seeds=seeds, checks=checks, trace=union, passed=all(checks.values()))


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
                subprocess.run(["bash", "-c", "source scripts/idle.sh && idle"], cwd=ROOT, check=True)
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
    parser.add_argument("--out", type=Path, required=True,
                        help="new directory for suite, new JSON file otherwise")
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
