"""Partition the P128 PTI decode staging time by the origin of each expert.

The store always transfers a layer's warm hits before its new disk reads.
Only the latter incur a transpose on V3. Reconcile inferred counts and byte
ranges with the independent store counters before accepting any timings.
"""

import argparse
import csv
import json
import math
from pathlib import Path

from m6_xray_report import EXPERT_BYTES, Row, stats

# Checkpoint layout: 17 1-MiB reads for the weights, 2 for scales. Both
# counts are unchanged by a displacement of less than one 4-KiB page.
READS_PER_EXPERT = 19


def require(ok, why):
    if not ok:
        raise ValueError(why)


def slots(packs):
    """Combine segmented copies without including barrier-to-submission gaps."""
    times = []
    size = ns = 0
    for p in packs:
        require(p.size > 0 and p.end > p.start, "invalid packing interval")
        size += p.size
        ns += p.end - p.start
        require(size <= EXPERT_BYTES, "cross-expert segment")
        if size == EXPERT_BYTES:
            times.append(ns)
            size = ns = 0
    require(size == 0, "partial slot")
    return times


def partition(rows, steps, counters):
    warm, cold = [], []
    group = None
    markers = [
        r._replace(start=r.end, name="layer_end") for r in rows if r.name == "layer"
    ]
    for r in sorted(markers + rows, key=lambda row: row.start):
        if r.name == "layer":
            if group is not None:
                raise ValueError("layer overlap")
            group = r
            requests = 0
            packs = []
        else:
            require(group is not None and r.end <= group.end, "orphan event")
            if r.name == "pack":
                packs.append(r)
            elif r.name == "expert_read":
                requests += r.size
        if r.name == "layer_end":
            require(r.start == group.end, "layer boundary mismatch")
            require(requests % READS_PER_EXPERT == 0, "unrecognized checkpoint")
            n = requests // READS_PER_EXPERT
            times = slots(packs)
            require(n <= len(times) <= 6, "invalid single-token wave")
            cut = len(times) - n
            warm.extend(times[:cut])
            cold.extend(times[cut:])
            group = None
    require(group is None, "incomplete trace")
    require(len(warm) == counters["tier1"], "warm count")
    require(len(cold) == counters["tier2"], "cold count")
    require(
        (len(warm) + len(cold)) * EXPERT_BYTES == counters["expert_h2d_bytes"],
        "H2D size",
    )

    def measures(values):
        return {
            "experts": len(values),
            "ms_per_step": sum(values) / 1e6 / steps,
            "per_expert_us": stats([v / 1e3 for v in values]),
        }

    return {"warm": measures(warm), "cold": measures(cold)}


def analyze(folder):
    run = json.loads((folder / "run.json").read_bytes())
    summary = json.loads((folder / "summary.json").read_bytes())
    ticks = run["ticks"]
    rows = []
    with (folder / "timeline.tsv").open() as f:
        for line in csv.DictReader(f, delimiter="\t"):
            if line["kind"] != "H" or line["name"] not in {
                "layer",
                "expert_read",
                "pack",
            }:
                continue
            r = Row(
                "H",
                int(line["start"]),
                int(line["end"]),
                0,
                int(line["size"]),
                0,
                line["name"],
            )
            if ticks[0] <= r.start < ticks[-1]:
                rows.append(r)
    layers = [r for r in rows if r.name == "layer"]
    steps = len(ticks) - 1
    require([r.size for r in layers] == list(range(40)) * steps, "wrong layers")
    result = partition(rows, steps, summary["decode"])
    total = sum(r["ms_per_step"] for r in result.values())
    require(math.isclose(total, summary["host_ms"]["pack"]), "missing host time")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("profile", type=Path)
    print(json.dumps(analyze(parser.parse_args().profile), indent=2))
