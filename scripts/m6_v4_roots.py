"""Standalone V4 reciprocal-root check on B70, separate from inference traces.

Exercise every significand at both exponent parities, all positive subnormals,
and both the original and corrected P128 root inputs. Only the test oracle
uses double precision. The midpoint check uses integer arithmetic throughout.
"""

import argparse
import fcntl
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch
from bench_m6 import LOCK, ROOT, idle, save
from m6_device_roots import audit, build, distance, measure
from m6_root_split import replay, two_roundings

from verifier.m6_dsv41_verifier import digest, require, traced
from verifier.m6_ieee import rsqrt32, sqrt32
from verifier.m6_v2_verifier import CORPUS, MODEL, prompt, sha

MANIFEST = ROOT / "verifier/M6_V4_VERIFIER.sha256"
REDUCE = ROOT / "csrc/dsv41_reduce.hpp"


def integer_errors(bits, output):
    """Test x * midpoint**2 on both sides of the candidate for 1 <= x < 4.

    x = m * 2**(e-23), y = p * 2**-24. Each midpoint is (2p +/- 1)
    * 2**-25. At y=1 only x=1 can round up to it, so use that directly.
    No midpoint ties are possible because the odd factor exceeds one.
    """
    require(np.all((output >= 0.5) & (output <= 1)), "candidate outside range")
    m = ((bits & 0x7FFFFF) | 0x800000).astype(np.uint64)
    e = (bits >> 23) - 127
    p = (output * np.float32(1 << 24)).astype(np.uint64)
    # Compare the high bits of m*(2p +/- 1)**2 to 2**(73-e).
    # Split the square at bit 24 to keep all partial products within uint64.
    # An odd factor prevents equality, so the upper comparison can use >=.
    threshold = np.where(e == 0, np.uint64(1 << 49), np.uint64(1 << 48))

    def above(mid):
        square = mid * mid
        high = m * (square >> 24) + ((m * (square & 0xFFFFFF)) >> 24)
        return high >= threshold

    failed = above(2 * p - 1) | ~above(2 * p + 1)
    failed |= (output == 1) != (bits == 0x3F800000)
    return int(np.count_nonzero(failed))


def vectors():
    yield "all_significands", np.arange(0x3F800000, 0x40800000, dtype=np.uint32)
    yield "subnormals", np.arange(1, 0x800000, dtype=np.uint32)
    yield (
        "random_normals",
        np.random.default_rng(0).integers(
            0x800000, 0x7F800000, size=1 << 20, dtype=np.uint32
        ),
    )
    yield (
        "special",
        np.array(
            [0, 0x80000000, 0x7F800000, 0xFF800000, 0x7FC00001, 0xBF800000, 0x80000001],
            np.uint32,
        ),
    )
    powers = np.arange(1, 255, dtype=np.uint32) << 23
    yield (
        "boundaries",
        np.concatenate(
            (
                powers - 1,
                powers,
                powers + 1,
                np.array([1, 0x4009F038, 0x7F7FFFFF], np.uint32),
            )
        ),
    )


def sweep(probe, name, bits):
    if name == "special":
        result = probe.inv_sqrt(bits.view(np.float32))
        different = int(
            np.count_nonzero(result[:3].view(np.uint32) != [0x7F800000, 0xFF800000, 0])
        )
        different += int(np.count_nonzero(~np.isnan(result[3:])))
        return {"values": len(bits), "different": different, "passed": different == 0}

    x = torch.from_numpy(bits.view(np.float32))
    y = torch.from_numpy(probe.inv_sqrt(x.numpy()))
    require(
        y.shape == x.shape and torch.isfinite(y).all() and (y > 0).all(),
        "invalid results",
    )
    row = {
        "values": len(bits),
        "input_sha256": digest(x),
        "device_sha256": digest(y),
        **distance(y, rsqrt32(x)),
    }
    if name == "all_significands":
        row["integer_errors"] = sum(
            integer_errors(block, output)
            for block, output in zip(
                np.split(bits, 16), np.split(y.numpy(), 16), strict=True
            )
        )
    row["passed"] = row["different"] == 0 and row.get("integer_errors", 0) == 0
    return row


def real(probe, model, ids, historical, baseline):
    calls = []

    def root(x, reciprocal):
        op = probe.inv_sqrt if reciprocal else probe.sqrt
        y, row = measure(op, x, reciprocal)
        calls.append(row)
        if historical:
            # Freeze the input stream for the original 2,560 comparisons.
            # The corrected replay below feeds back only actual device values.
            return two_roundings(x) if reciprocal else sqrt32(x)
        return y

    observed, _, _ = replay(
        model, ids, lambda x: root(x, False), lambda x: root(x, True)
    )
    if historical:
        prior = json.loads(
            (ROOT / "benchmarks/m6_v3_replay/device/result.json").read_text()
        )
        for old, new in zip(prior["calls"], calls, strict=True):
            for key in ("operation", "values", "input_sha256"):
                require(old[key] == new[key], f"changed historical {key}")
    totals = {}
    for op in ("sqrt", "inv_sqrt"):
        subset = [row for row in calls if row["operation"] == op]
        totals[op] = {
            "calls": len(subset),
            "values": sum(c["values"] for c in subset),
            "different": sum(c["vs_cpu_ieee"]["different"] for c in subset),
            "max_ulp": max(c["vs_cpu_ieee"]["max_ulp"] for c in subset),
        }
    require(totals["inv_sqrt"]["values"] == 2560, "incomplete replay")
    control = "two_roundings" if historical else "ieee"
    hashes = {k: digest(t) for k, t in observed.items()}
    matches = hashes == baseline["runs"][control]["sha256"]
    return {
        "control": control,
        "matches_control": matches,
        "replay_sha256": hashes,
        "totals": totals,
        "calls": calls,
        "passed": matches and all(t["different"] == 0 for t in totals.values()),
    }


def identity():
    subprocess.run(
        ["sha256sum", "--quiet", "-c", MANIFEST, "build/m6/binaries.digest"],
        cwd=ROOT,
        check=True,
    )
    return {
        p.name: sha(p) for p in (MANIFEST, REDUCE, ROOT / "build/m6/binaries.digest")
    }


@torch.inference_mode()
def run(out, model, corpus):
    hashes = identity()
    baseline = json.loads(
        (ROOT / "benchmarks/m6_v3_results/root_split.json").read_text()
    )
    ids, _ = prompt(model, corpus)
    require(digest(ids.int()) == baseline["prompt_sha256"], "incorrect input")
    require(torch.get_num_threads() == baseline["threads"], "use eight CPU threads")
    regs = build(out)
    require(sha(REDUCE) == hashes[REDUCE.name], "header changed during build")
    sys.path.insert(0, str(out))
    import _m6_roots

    log = out / "probe.trace"
    result = {
        "header_sha256": hashes[REDUCE.name],
        "hashes": hashes,
        "gt_idle": idle(),
        "torch": torch.__version__,
    }
    with traced(log):
        probe = _m6_roots.Probe()
        result["device"] = probe.name
        result["sweeps"] = {name: sweep(probe, name, bits) for name, bits in vectors()}
        result["historical"] = real(probe, model, ids, True, baseline)
        result["corrected"] = real(probe, model, ids, False, baseline)
    replays = [result["historical"], result["corrected"]]
    count = len(result["sweeps"]) + sum(len(r["calls"]) for r in replays)
    result["trace"] = audit(log, regs, count)
    require(hashes == identity(), "identity changed during root probe")
    result["passed"] = all(r["passed"] for r in [*replays, *result["sweeps"].values()])
    save(out / "result.json", result)
    print(
        result["device"],
        result["sweeps"],
        [r["totals"] for r in replays],
        result["trace"],
    )
    return 0 if result["passed"] else 1


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--model", type=Path, default=MODEL)
    p.add_argument("--corpus", type=Path, default=CORPUS)
    args = p.parse_args()
    output = args.out.resolve()
    output.mkdir(parents=True, exist_ok=False)
    with LOCK.open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        sys.exit(run(output, args.model, args.corpus))
