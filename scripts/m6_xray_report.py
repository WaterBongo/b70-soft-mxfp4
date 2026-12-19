"""Reduce a PTI/host trace. Busy time is a union. Overlapping durations cannot be added.

exclusive_ms assigns overlaps in ORDER priority, an accounting convention,
not causal critical-path attribution. direct_io runs from ring submission
through completion, including syscall time. matrix_GB_s uses packed model
weight and scale bytes divided by PTI matrix kernel time. op_GB_s includes
the other GPU kernels enqueued inside that scope. Neither is a DRAM counter.
Memory residency is sampled with DRM fdinfo. Zero growth between samples
cannot exclude brief evictions. Major and minor faults are process-wide.
"""

import argparse
import csv
import json
import math
from bisect import bisect_left
from collections import Counter, defaultdict, namedtuple
from pathlib import Path
from statistics import median

Row = namedtuple("Row", "kind start end append size engine name")
OPS = {"wq_a", "wq_b", "wo_a", "wo_b", "wkv", "shared_moe", "routed_moe", "lm_head"}
# Host intervals waiting on worker progress or waiting on the in-order compute stream.
WAIT = {
    "router_readback",
    "result_readback",
    "wait_cold",
    "wait_warm",
    "argmax_readback",
}
ORDER = ["ccs", "expert_bcs", "other_copy", "direct_io", "packing", "main_wait", "rest"]


def stats(xs):
    if not xs:
        return {}
    x = sorted(xs)
    return {
        "n": len(x),
        "min": x[0],
        "max": x[-1],
        "mean": sum(x) / len(x),
        "median": median(x),
        "p95": x[math.ceil(0.95 * len(x)) - 1],
    }


def batches(rows, name):
    batch = [r for r in rows if r.kind == "H" and r.name == name]
    return {
        "batch_us": stats([(r.end - r.start) / 1e3 for r in batch]),
        "queued": dict(sorted(Counter(r.size for r in batch).items())),
    }


# The warm path can transfer quarter-experts. No ordinary decode copy
# approaches that size. Check the classification against all submitted
# bytes, PTI engine ordinals and independent store counters below.
EXPERT_BYTES = 3 * 5120 * 2304 * 17 // 32


def expert_dma(r):
    return r.kind == "M" and r.size in (EXPERT_BYTES, EXPERT_BYTES // 4)


def breakdown(rows, lo, hi, n):
    """Sweep timed events in the common PTI clock. No overlap is counted twice."""
    edge = [(lo, "rest", 1), (hi, "rest", -1)]
    for r in rows:
        label = None
        if r.kind == "K":
            label = "ccs"
        elif r.kind == "M":
            label = "expert_bcs" if expert_dma(r) else "other_copy"
        elif r.name in ("engram_read", "expert_read"):
            label = "direct_io"
        elif r.name == "pack":
            label = "packing"
        elif r.name in WAIT:
            label = "main_wait"
        if label:
            edge.append((max(lo, r.start), label, 1))
            edge.append((min(hi, r.end), label, -1))
    state, union, split, overlap = Counter(), Counter(), Counter(), Counter()
    prev = lo
    for t, label, increment in sorted(edge):
        elapsed = t - prev
        if elapsed:
            active = [k for k in ORDER if state[k]]
            split[active[0]] += elapsed
            for i, k in enumerate(active[:-1]):
                union[k] += elapsed
                for j in active[i + 1 : -1]:
                    overlap[k + "+" + j] += elapsed
        prev = t
        state[label] += increment
    assert sum(split.values()) == hi - lo
    return {
        k: {m: v / (n * 1e6) for m, v in counts.items()}
        for k, counts in [
            ("busy_ms", union),
            ("exclusive_ms", split),
            ("overlap_ms", overlap),
        ]
    }


def operations(rows, n, peak):
    """Pair the host enqueue scopes with PTI kernel appends, not kernel starts."""
    ks = sorted((r for r in rows if r.kind == "K"), key=lambda r: r.append)
    t = [r.append for r in ks]
    data = defaultdict(Counter)
    for scope in rows:
        if scope.kind != "H" or scope.name not in OPS:
            continue
        sub = ks[bisect_left(t, scope.start) : bisect_left(t, scope.end)]
        mat = [q for q in sub if "DsvLinear" in q.name or "DsvExpert" in q.name]
        expected = {"routed_moe": 2, "shared_moe": 3}.get(scope.name, 1)
        d = data[scope.name]
        d["scopes"] += 1
        if len(mat) != expected:
            d["unmatched"] += 1
            continue
        d["bytes"] += scope.size
        d["matrix_ns"] += sum(r.end - r.start for r in mat)
        d["op_ns"] += sum(r.end - r.start for r in sub)
    for d in data.values():
        if d["matrix_ns"]:
            d["matrix_GB_s"] = d["bytes"] / d["matrix_ns"]
            d["matrix_pct"] = d["matrix_GB_s"] * 100 / peak
            d["op_GB_s"] = d["bytes"] / d["op_ns"]
            d["op_ms_per_step"] = d["op_ns"] / (n * 1e6)
    return data


def summarize(folder, peak=608):
    a = json.loads((folder / "run.json").read_text())
    with (folder / "timeline.tsv").open() as f:
        reader = csv.reader(f, delimiter="\t")
        next(reader)
        trace = [Row(line[0], *map(int, line[1:6]), line[6]) for line in reader]
    ticks = a["ticks"]
    n = len(ticks) - 1
    lo, hi = ticks[0], ticks[-1]
    rows = [r for r in trace if r.start < hi and r.end > lo]
    pre = [r for r in trace if a["prefill_start"] <= r.start < a["prefill_end"]]
    meter = [
        json.loads(line) for line in (folder / "sysfs.jsonl").read_text().splitlines()
    ]
    samples = [r for r in meter if lo <= r["time"] <= hi]
    z = {
        "steps": n,
        "p": a["p"],
        "peak_GB_s": peak,
        "wall_ms": stats([(x - y) / 1e6 for x, y in zip(ticks[1:], ticks)]),
        "pti": a["pti"],
        "host_ms": {
            key: sum(r.end - r.start for r in rows if r.name == key) / (1e6 * n)
            for key in sorted({r.name for r in rows if r.kind == "H"})
        },
        "cpu": a["usage"],
        "memory": a["memory"],
        "pages": {k: v for k, v in a.items() if k.startswith("resident_after")},
        "decode": a["decode"],
        "perf": (folder / "perf.log").read_text()
        if (folder / "perf.log").exists()
        else "perf unavailable",
    }
    for tag, values in [("prefill", pre), ("decode", rows)]:
        z[tag + "_io"] = {
            key: batches(values, key)
            for key in ("expert_read", "engram_read", "io_submit")
        }
    z["timeline"] = breakdown(rows, lo, hi, n)
    z["kernel_count"] = sum(r.kind == "K" for r in rows)
    z["kernel_count_by_engine"] = dict(Counter(r.engine for r in rows if r.kind == "K"))
    z["memory_copy_bytes_by_engine"] = {}
    kernel_us = defaultdict(list)
    for r in rows:
        if r.kind == "K":
            kernel_us[r.name].append((r.end - r.start) / 1e3)
    z["kernels"] = {
        name: {"duration_us": stats(xs), "ms_per_step": sum(xs) / (1e3 * n)}
        for name, xs in sorted(kernel_us.items(), key=lambda it: -sum(it[1]))
    }
    # Sum main-thread stop points only. BCS and disk worker waits run in parallel.
    waits = {key for key in WAIT | {"engram_read"} if key in z["host_ms"]}
    z["main_wait_including_engram_ms"] = sum(z["host_ms"][k] for k in sorted(waits))
    z["other_main_wall_ms"] = z["wall_ms"]["mean"] - z["main_wait_including_engram_ms"]
    z["main_enqueue_ms"] = sum(z["host_ms"].get(k, 0) for k in sorted(OPS))
    z["main_enqueue_excludes"] = (
        "non-matrix ops, routing, layer setup, metadata transfers, host prediction"
    )
    z["greedy"] = a["greedy"]
    z["expert_host_submit_bytes"] = sum(r.size for r in rows if r.name == "bcs_put")
    z["copy_histogram"] = dict(
        Counter(f"ordinal {r.engine}: {r.size} B" for r in rows if r.kind == "M")
    )
    for r in rows:
        if r.kind == "M":
            groups = z["memory_copy_bytes_by_engine"]
            groups[r.engine] = groups.get(r.engine, 0) + r.size
    dma = [r for r in rows if expert_dma(r)]
    z["expert_DMA_bytes"] = sum(r.size for r in dma)
    z["expert_DMA_engines"] = sorted({r.engine for r in dma})
    z["expert_DMA_copies"] = len(dma)
    if dma:
        z["expert_DMA_GB_s"] = z["expert_DMA_bytes"] / sum(r.end - r.start for r in dma)
    z["sysfs_decode"] = {
        k: stats([r[k] for r in samples if k in r])
        for k in (
            "act_freq",
            "cur_freq",
            "rp0_freq",
            "throttle/status",
            "gtt",
            "vram0",
            "VmSwap",
        )
    }
    z["peak_vram"] = max(r.get("vram0", 0) for r in meter)
    if a["pti"]:
        z["ops"] = operations(rows, n, peak)
        z["complete"] = (
            z["expert_DMA_bytes"]
            == a["decode"]["expert_h2d_bytes"]
            == z["expert_host_submit_bytes"]
            and set(z["expert_DMA_engines"]).isdisjoint(z["kernel_count_by_engine"])
            and z["ops"]["routed_moe"]["bytes"]
            == n * 40 * 6 * 3 * 5120 * 2304 * 17 // 32
            and all(
                z["ops"][k]["scopes"] == n * 40 for k in OPS - {"routed_moe", "lm_head"}
            )
            and z["ops"]["lm_head"]["scopes"] == n
            and len([r for r in rows if r.name == "router_readback"]) == 40 * n
            and not a["timestamp_errors"]
            and z["ops"].keys() == OPS
            and all(not op["unmatched"] for op in z["ops"].values())
            and len(samples) > 0
        )
    return z


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--peak", type=float, default=608)
    a = parser.parse_args()
    summary = summarize(a.folder, a.peak)
    (a.folder / "summary.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False) + "\n"
    )
    print(
        json.dumps(
            {
                k: summary[k]
                for k in ("wall_ms", "timeline", "ops", "complete")
                if k in summary
            },
            indent=2,
        )
    )
    if summary.get("complete") is False:
        raise SystemExit("incomplete PTI capture, inspect timeline")
