"""Rebuild the Phase 3 tables from locked replay evidence."""
import argparse
import json
from pathlib import Path
from statistics import geometric_mean


def line(*cells):
    print("| " + " | ".join(map(str, cells)) + " |")


def header(*cells):
    line(*cells)
    line(*["---"]*len(cells))


def read(tree):
    assert (tree/"status.txt").read_text().strip() == "PASS", tree
    data = json.loads((tree/"results.json").read_text())
    if tree.name == "pcie":
        return data
    assert len(data) == 36
    result = {}
    for r in data:
        assert r["max_rel"] <= 0.001 and r["spill"] == 0
        if r["geometry"] == "edge":
            continue
        k = (r["geometry"], r["regime"], r["batch"], r["dt"])
        assert len(r["samples_us"]) == 30 and sorted(r["samples_us"])[15] == r["us"]
        assert k not in result
        result[k] = r
    assert len(result) == 28
    return result


def label(k):
    return f"{k[0]} {k[1]} {k[2]} {k[3].upper()}"


def report(folder, extra, merged=None):
    print("# M2-B · Changing routes and expert offload\n")
    print("Changing top-8 IDs, FP32 outputs. Small is 64 experts, H=2048, I=512. "
          "Large is 256 experts, H=4096, I=1536. Every timed output is checked. "
          "All qualifying runs had zero Level Zero spills. Medians use 30 synchronized "
          "wall-clock samples after eight warmups with 64 MiB flushed before each.\n")
    data = {p.name:read(p) for p in sorted(folder.iterdir()) if p.is_dir()}
    paths = {p.name:p for p in folder.iterdir() if p.is_dir()}
    for p in extra:
        data[p.name] = read(p)
        paths[p.name] = p
    bus = data.pop("pcie")
    print("## Host to device payload throughput\n")
    header("Payload", "Pinned", "Bytes", "Median µs", "GB/s", "Verified")
    for r in bus["results"]:
        line(r["label"], r["pinned"], r["bytes"], f"{r['us']:.3f}", f"{r['gbps']:.3f}",
             r["verified_copies"])
    host = data["route-host"]
    for run in data.values():
        for k, row in run.items():
            assert row["unique"] == host[k]["unique"] and row["seed"] == host[k]["seed"]
    if merged:
        winner, = [p for p in merged.glob("offload-*") if p.is_dir()]
        device = read(merged / "route-device")
        cache = read(winner)
        commit = (winner/"commit.txt").read_text().strip()
        assert commit == (merged/"route-device"/"commit.txt").read_text().strip()
        print(f"\n## Merged results · {commit[:10]}\n")
        print(f"Separate replay in `{merged.name}` using `route-device` and `{winner.name}`. "
              "All times are in µs. The old route column comes from the baseline run. "
              "Hit rate and mean weight traffic describe the offload cache.\n")
        header("Workload", "Old route", "GPU median", "GPU p95", "Saved", "Offload median",
               "Offload p95", "Hit rate", "MiB")
        for k, old in host.items():
            g, c = device[k], cache[k]
            for row in (g, c):
                assert row["unique"] == old["unique"] and row["seed"] == old["seed"]
            line(label(k), *(f"{x:.2f}" for x in (old["us"], g["us"], g["p95_us"],
                 old["us"] - g["us"], c["us"], c["p95_us"])), f"{c['hit_rate']:.1%}",
                 f"{c['avg_mib']:.2f}")
    print("\n## Tournament evidence\n")
    header("Run directory", "Strategies")
    for group in sorted({p.parent for p in paths.values()}):
        line(group.name, ", ".join(n for n,p in paths.items() if p.parent == group))
    print("\n## GPU-resident weights with changing expert IDs\n")
    print("Median µs, p95 µs, speedup over rebuilding the M2-A route. "
          "The terms hot, cold and mixed describe access patterns here. All weights stay on XPU.\n")
    routes = ["route-host", "route-direct", "route-device"]
    header("Workload", *routes)
    for k in host:
        line(label(k), *(f"{r['us']:.2f} · {r['p95_us']:.2f} · {host[k]['us']/r['us']:.2f}×"
                         for r in (data[n][k] for n in routes)))
    off = ["offload-serial", "offload-double", "offload-lru", "offload-hot"]
    off += [n for n in data if n not in routes + off]
    print("\n## Pinned host weights\n")
    print("Cells show median µs, p95 µs, mean weight payload in MiB and cache hit "
          "percentage by unique expert request. Each cache has 16 persistent slots "
          "and two staging windows of four experts. Serial uses one window.\n")
    print("Bold indicates the lowest median across all offload strategies for that row.\n")
    for j in range(0, len(off), 3):
        subset = off[j:j+3]
        header("Workload", *subset)
        for k in host:
            best = min(data[n][k]["us"] for n in off)
            cells = []
            for n in subset:
                r = data[n][k]
                t = f"{r['us']:.2f}"
                if r["us"] == best:
                    t = "**"+t+"**"
                cells.append(f"{t} · {r['p95_us']:.2f} · {r['avg_mib']:.2f} · {r['hit_rate']:.1%}")
            line(label(k), *cells)
        print()
    print("## Hardware checks\n")
    print("Overlap is the intersection of copy and compute intervals on the device clock "
          "during separate probes, summed over all full-size cases. Wall time includes all waits. "
          "Speedups are geometric means of per-case median ratios against route-host for resident strategies or offload-serial for offload.\n")
    header("Strategy", "Commit", "Relative speed", "Worst relative L2", "Spill B",
           "Overlap µs", "Compute overlapped", "Copy commands per probe¹")
    for n in routes + off:
        run = data[n]
        ref = host if n in routes else data["offload-serial"]
        ratio = geometric_mean(ref[k]["us"]/r["us"] for k,r in run.items())
        checks = [p for r in run.values() for p in r["probes"]]
        events = [p["timing"] for p in checks if p["timing"]]
        overlap = sum(p["intersection_us"] for p in events)
        compute = sum(p["compute_us"] for p in events)
        cmds = [p["copies"] for p in checks]
        line(n, (paths[n]/"commit.txt").read_text().strip()[:10], f"{ratio:.3f}×",
             f"{max(r['max_rel'] for r in run.values()):.3g}", 0,
             f"{overlap:.1f}" if events else "—", f"{overlap/compute:.1%}" if compute else "—",
             f"{min(cmds)}–{max(cmds)}")
    print("\n¹ All traced memory-copy commands, including index and descriptor transfers. "
          "The weight payload count includes only transfers from the pinned source bank.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    parser.add_argument("extra", nargs="*", type=Path)
    parser.add_argument("--merged", type=Path)
    args = parser.parse_args()
    report(args.folder, args.extra, args.merged)
