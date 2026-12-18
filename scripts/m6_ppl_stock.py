"""Capture all teacher-forced P128 vocabulary rows via the archived stock engine."""

import argparse
import fcntl
import hashlib
import json
import os
import re
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.bench_m6 import LOCK, idle, save


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify_objects(base):
    """Relink the frozen audit driver to verify every cached host object."""
    revision = (base / "stock.revision").read_text().strip()
    if revision != "af54ae12c44184c882c3675c7eaee80c9848268b":
        raise RuntimeError("wrong xe-serve build")
    subprocess.run(
        ["sha256sum", "--quiet", "-c", "protocol.digest"], cwd=base, check=True
    )
    stock = base / "stock"
    objects = [
        stock / f"{name}.o"
        for name in (
            "deepseek_v41_model",
            "deepseek_v41_engram",
            "l0_runtime",
            "safetensors",
        )
    ]
    archive = base / "driver"
    with tempfile.TemporaryDirectory() as tmp:
        output = Path(tmp) / "stock"
        subprocess.run(
            [
                "g++", "-std=c++20", "-O3", "-DNDEBUG", "-Wall", "-Wextra",
                "-I../stock/src", "driver.cc", *objects, "-lze_loader",
                "-pthread", "-o", output,
            ],
            check=True,
            cwd=archive,
        )
        if sha(output) != sha(archive / "stock"):
            raise RuntimeError("relinked xe-serve driver differs from frozen stock")
    driver = ROOT / "scripts/m6_ppl_stock.cc"
    hashes = {str(p): sha(p) for p in [driver, *objects]}
    return revision, driver, objects, hashes


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--baseline", type=Path, default=Path.home() / "b70-integration/dsv41-real"
    )
    ap.add_argument(
        "--model",
        type=Path,
        default=Path.home() / "b70-mxfp4/models/DeepSeek-V4.1-Flash",
    )
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    base, model, out = a.baseline.resolve(), a.model.resolve(), a.out.resolve()
    stock = base / "stock"
    out.mkdir(parents=True, exist_ok=False)
    revision, driver, objects, hashes = verify_objects(base)
    binary = out / "stock"
    subprocess.run(
        [
            "g++",
            "-std=c++20",
            "-O3",
            "-DNDEBUG",
            "-I",
            stock / "src",
            driver,
            *objects,
            "-lze_loader",
            "-pthread",
            "-o",
            binary,
        ],
        check=True,
    )
    prompt = base / "prompts/128.i32"
    if (
        sha(prompt)
        != "c5325a222d44f6a17dd964b6ad0a93bebf8677738250baaec89fbdff67020c5c"
    ):
        raise RuntimeError("wrong input")
    target = out / "logits.f32"
    meta = {
        "revision": revision,
        "hashes": hashes,
        "driver": sha(binary),
        "input": sha(prompt),
    }
    print("Waiting for B70 lock", flush=True)
    with LOCK.open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        subprocess.run(
            ["sha256sum", "--quiet", "-c", "verifier/M6_VERIFIER.sha256"],
            cwd=ROOT,
            check=True,
        )
        files = {
            p.name: [p.stat().st_size, p.stat().st_mtime_ns, p.stat().st_ino]
            for p in model.iterdir()
            if p.suffix in (".safetensors", ".json")
        }
        if files != json.loads((base / "checked.json").read_text()):
            raise RuntimeError("archived checkpoint inventory mismatch")
        meta["cold"] = json.loads(subprocess.check_output([base / "evict", model]))
        if meta["cold"]["resident_after"] or meta["cold"]["files"] != len(files):
            raise RuntimeError("checkpoint still resident")
        meta["idle_before"] = idle()
        start = time.perf_counter()
        print("Stock P128 starts, GT idle", meta["idle_before"], flush=True)
        env = {
            k: os.environ[k]
            for k in ("HOME", "PATH", "USER", "LOGNAME", "LANG")
            if k in os.environ
        }
        env.update(XE_L0_KERNEL_PROPS="1", LC_ALL="C")
        with (
            (out / "stdout").open("xb") as stdout,
            (out / "stderr").open("xb") as stderr,
        ):
            subprocess.run(
                [binary, model, stock / "aot", prompt, target],
                env=env,
                check=True,
                stdout=stdout,
                stderr=stderr,
                pass_fds=(lock.fileno(),),
            )
        meta["wall_s"] = time.perf_counter() - start
        meta["idle_after"] = idle()
        subprocess.run(
            ["sha256sum", "--quiet", "-c", "verifier/M6_VERIFIER.sha256"],
            cwd=ROOT,
            check=True,
        )
    logs = (out / "stdout").read_text() + "\n" + (out / "stderr").read_text()
    kernels = re.findall(r"\[L0\] kernel ([^:]+): spillMemSize=(\d+)", logs)
    if (
        not {"dsv41_argmax_rows", "dsv41_moe_fp4_linear"} <= {k[0] for k in kernels}
        or len(kernels) != logs.count("spillMemSize=")
        or "SPIR-V JIT" in logs
        or any(int(k[1]) for k in kernels)
    ):
        raise RuntimeError("missing native Level Zero properties or nonzero spills")
    meta.update(
        spill_bytes=0, kernels=sorted({k[0] for k in kernels}), logits=sha(target)
    )
    if target.stat().st_size != 128 * 129280 * 4:
        raise RuntimeError("invalid logits size")
    save(out / "result.json", meta)
    print("Complete", meta["wall_s"], meta["idle_after"], len(kernels), meta["logits"])


if __name__ == "__main__":
    main()
