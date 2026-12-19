"""Optional exhaustive positive-finite test with a fresh build of the probe from M6 V4."""

import argparse
import ctypes
import fcntl
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
from bench_m6 import LOCK, ROOT, idle, save
from m6_device_roots import audit
from m6_v4_roots import build, identity

from verifier.m6_dsv41_verifier import require, traced
from verifier.m6_v2_verifier import sha


def run(out):
    stamps = identity()
    with tempfile.TemporaryDirectory(dir=out) as tmp:
        folder = Path(tmp)
        lib = folder / "nearest.so"
        subprocess.run(
            [
                "g++",
                "-std=c++20",
                "-O3",
                "-shared",
                "-fPIC",
                "tests/dsv41_rsqrt.cpp",
                "-o",
                lib,
            ],
            cwd=ROOT,
            check=True,
        )
        check = ctypes.CDLL(str(lib)).mismatches
        check.argtypes = [
            ctypes.c_uint32,
            np.ctypeslib.ndpointer(np.float32, ndim=1, flags="C_CONTIGUOUS"),
            ctypes.c_uint32,
        ]
        check.restype = ctypes.c_uint32
        for x, y in [(1.0, 1.0), (4.0, 0.5), (16.0, 0.25)]:
            i = int(np.float32(x).view(np.uint32))
            candidates = np.array([y], np.float32)
            require(check(i, candidates, 1) == 0, "oracle rejected an exact root")
            for direction in (-np.inf, np.inf):
                require(
                    check(i, np.nextafter(candidates, np.float32(direction)), 1) == 1,
                    "oracle missed adjacent answer",
                )
        inventory = build(folder)
        sys.path.insert(0, str(folder))
        import _m6_roots

        # Exercise the companion sqrt kernel once so the separate probe
        # trace is complete. Only reciprocal outputs enter the certificate.
        log = out / "sweep.trace"
        count = errors = 0
        fraction = idle()
        with traced(log):
            probe = _m6_roots.Probe()
            probe.sqrt(np.ones(1, np.float32))
            for exponent in range(255):
                start = max(1, exponent << 23)
                inputs = np.arange(start, (exponent + 1) << 23, dtype=np.uint32)
                result = probe.inv_sqrt(inputs.view(np.float32))
                require(result.shape == inputs.shape, "short device result")
                errors += check(start, result, len(inputs))
                count += len(inputs)
        require(
            count == 0x7F7FFFFF and identity() == stamps,
            "incomplete sweep or changed build",
        )
        row = {
            "device": probe.name,
            "values": count,
            "mismatches": errors,
            "hashes": stamps,
            "oracle_sha256": sha(ROOT / "tests/dsv41_rsqrt.cpp"),
            "gt_idle": fraction,
            "trace": audit(log, inventory, 256),
            "passed": errors == 0,
        }
        save(out / "result.json", row)
        print(json.dumps(row))
        require(row["passed"], "rounding error")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    out = parser.parse_args().out.resolve()
    out.mkdir(parents=True, exist_ok=False)
    with LOCK.open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        run(out)
