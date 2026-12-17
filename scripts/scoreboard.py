"""Print an M1 round as Markdown from the main checkout's recorded evidence."""
import argparse
import csv
import json
import math
from pathlib import Path
import re


RESULTS = Path(__file__).resolve().parents[1] / "benchmarks" / "results"
VENDORS = {
    "onemkl_bf16": "oneMKL BF16", "torch_bf16": "PyTorch BF16",
    "onednn_bf16": "oneDNN BF16", "onednn_int8": "oneDNN INT8",
}
TYPES = {"bfloat16": "BF16", "float16": "FP16", "int8": "INT8"}
PROBE = re.compile(r"probe (?:torch\.)?(\w+) (\d+) (\d+) (\d+)")
DISPATCH = re.compile(r"dispatch (\w+) m=(\d+) n=(\d+) k=(\d+)")


def first(path):
    return path.read_text().split("\n", 1)[0].strip() if path.exists() else ""


def spills(path, marker):
    """Preserve missing probes as unknown. Use the largest allocation per call."""
    result = {}
    key = None
    if path.exists():
        for line in path.read_text().splitlines():
            if match := marker.match(line):
                kind, *dims = match.groups()
                key = kind, tuple(map(int, dims))
            elif key and line.startswith("ZE_METADATA"):
                if match := re.search(r"\bspill=(\d+)", line):
                    if result.get(key, 0) is not None:
                        result[key] = max(result.get(key, 0), int(match[1]))
                else:
                    result[key] = None
    return result


def measurements(rows, field, probes):
    measured = {}
    for row in rows:
        dims = tuple(int(row[x]) for x in ("m", "n", "k"))
        key = row[field], dims
        values = tuple(float(row[x]) for x in ("us", "gbps", "tflops", "speedup"))
        if key in measured or not all(math.isfinite(x) and x > 0 for x in values):
            raise ValueError(f"Duplicate or invalid measurement for {key}")
        measured[key] = (*values, probes.get(key))
    return measured


def goal(dims, data, refs):
    m = dims[0]
    _, gbps, rate, speed, _ = data
    if m <= 16:
        return gbps >= 456 and speed >= 3
    if m <= 64:
        return speed >= 1.5
    if m >= 256:
        return rate >= 0.7 * refs["onemkl_bf16", dims][2]
    raise ValueError(f"No M1 goal for M={m}")


def cell(data, label=""):
    if data is None:
        return "—"
    us, gbps, rate, speed, spill = data
    allocation = "unknown" if spill is None else f"{spill} B"
    return (f"**{us:.3f} µs** · {speed:.3f}×<br>{gbps:.3f} GB/s · {rate:.3f} T/s"
            f"<br>Spill {allocation}{label}")


def line(*fields):
    print("| " + " | ".join(str(f).replace("|", r"\|") for f in fields) + " |")


def header(*fields):
    line(*fields)
    line(*(["---"] * len(fields)))


def report(folder):
    with (RESULTS / "baselines.csv").open() as csv_file:
        refs = measurements(csv.DictReader(csv_file), "backend",
                            spills(RESULTS / "vendor_spills.log", DISPATCH))
    shapes = [dims for backend, dims in refs if backend == "onemkl_bf16"]
    trees = sorted(p.parent for p in folder.glob("*/status.txt"))
    if not trees:
        raise ValueError(f"No contender status files in {folder}")

    print(f"# Intel Arc Pro B70 MXFP4 · {folder.name}\n")
    print("Only Gate 1 passes receive scores. W4A16 checks BF16 and FP16. "
          "W4A8 checks exact activation planes and native INT8.\n")
    print("**INT8 timings are provisional.** Gate 1 covers its own cases. The separate "
          "full-output audit of merged build `49c2927` found native INT8 mismatches "
          "against FP32. The shape counts below measure performance only. "
          "See `benchmarks/m1_audit.md` for the evidence.\n")
    header("Contender", "Commit", "Gate 1", "GRFs", "Shape goals met", "≥111 T/s at M ≥ 256")
    runs = {}
    for tree in trees:
        status = first(tree / "status.txt")
        commit = first(tree / "commit.txt")[:12]
        hits = high = "No score"
        if status == "PASS":
            rows = json.loads((tree / "scores.json").read_text())
            data = measurements(rows, "dtype", spills(tree / "spill.log", PROBE))
            if not data or any(t not in TYPES or d not in shapes for t, d in data):
                raise ValueError(f"Missing or unknown measurements for {tree.name}")
            runs[tree.name] = data
            hits = f"{sum(goal(d, v, refs) for (_, d), v in data.items())}/{len(data)}"
            large = [v[2] for (_, d), v in data.items() if d[0] >= 256]
            high = f"{sum(t >= 111 for t in large)}/{len(large)}" if large else "—"
        line(tree.name, f"`{commit}`" if commit else "—", status or "Unknown",
             first(tree / "grf.txt") or "—", hits, high)

    print("\nEach cell gives median latency, speedup vs direct oneMKL BF16, effective bandwidth, "
          "throughput and peak Level Zero spill allocation per launch. "
          "T/s means TFLOPS for floating inputs and TOPS for INT8, counting 2MNK operations. "
          "Medians use 30 synchronized samples with a 64 MiB flush before each.\n")
    for decode in (True, False):
        subset = [d for d in shapes if (d[0] <= 16) == decode]
        columns = [(name, t) for t in TYPES for name, data in runs.items()
                   if any((t, d) in data for d in subset)]
        print("## Decode\n" if decode else "## Prefill and small batches\n")
        if not columns:
            print("No eligible scores.\n")
            continue
        if decode:
            print("The goal requires both ≥456 GB/s (75% of peak) and ≥3× speedup.\n")
        else:
            print("The goal is ≥1.5× speedup through M=64 and ≥70% of direct oneMKL BF16 "
                  "throughput for M≥256. The 111 T/s threshold is reported separately.\n")
        header("M×N×K", "Goal", *(f"{name} {TYPES[t]}" for name, t in columns))
        for dims in subset:
            target = "456 GB/s + 3×" if decode else "1.5×"
            if dims[0] >= 256:
                target = f"{0.7 * refs['onemkl_bf16', dims][2]:.3f} T/s"
            cells = []
            for name, dtype in columns:
                data = runs[name].get((dtype, dims))
                label = ""
                if data:
                    label = " · Met" if goal(dims, data, refs) else " · Miss"
                    if dims[0] >= 256:
                        label += " · ≥111" if data[2] >= 111 else " · <111"
                cells.append(cell(data, label))
            line("×".join(map(str, dims)), target, *cells)
        print()

    print("## Dense references\n")
    print("Stock PyTorch dispatches to bundled oneDNN 3.14.1. Direct oneDNN 3.13.2 and "
          "oneMKL use preallocated outputs. Dense INT8 produces INT32.\n")
    header("M×N×K", *VENDORS.values())
    for dims in shapes:
        line("×".join(map(str, dims)), *(cell(refs[b, dims]) for b in VENDORS))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("round", type=Path)
    report(parser.parse_args().round)
