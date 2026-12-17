"""Join the merged public Route measurements to the same-seed vendor round."""
import argparse
import json
from pathlib import Path
from statistics import geometric_mean

from m2_scoreboard import VENDORS, rows, header, line, label


def report(route, tournament):
    assert (route / "status.txt").read_text().strip() == "PASS"
    audit = json.loads((route / "audit.json").read_text())
    data = json.loads((route / "results.json").read_text())
    assert len(data) == len(audit) == 28
    vendors = [rows(tournament / name, True) for name in VENDORS]
    print("# Merged M2-A public Route measurements\n")
    print(f"Source build `{(route / 'commit.txt').read_text().strip()[:12]}`. "
          f"[Route evidence](m2_results/{route.name}/) and "
          f"[dense comparison](m2_results/{tournament.name}/).\n")
    print("Both latencies run from top-k IDs and coefficients already supplied by the caller. "
          "The prepared column reuses a fixed routing plan. The rebuild column also copies the "
          "indices from GPU to host, sorts them, builds the tile map and uploads metadata. "
          "Router logits, selection, model loading and repacking are excluded. All dense comparisons "
          "use prepared plans. The speculative column compares separate one-token routed calls "
          "with the same weights against one grouped verification batch.\n")
    print("Small uses E=64, H=2048, I=512. Large uses E=256, H=4096, I=1536. Both use top-8. "
          "GB/s counts the unique active experts’ packed weight bytes once per full layer.\n")
    header("Shape", "Path", "Active", "Prepared µs", "Rebuild µs", "GB/s",
           "vs oneMKL", "vs PyTorch", "Naive µs", "vs naive", "Launches", "Spill B")
    speedups = []
    for r in data:
        key = r["geometry"], r["kind"], r["b"], "bf16"
        t = r["us"]
        base = [v[key] for v in vendors]
        assert all(row["active"] == r["active"] for row in base)
        assert r["spill"] == 0 and r["max_rel"] <= .001
        speed = [row["us"]/t for row in base]
        speedups.append(speed)
        naive = r.get("naive_us")
        line(label((*key[:3], r["dt"])), r["backend"], r["active"], f"{t:.3f}",
             f"{r['with_plan_us']:.3f}", f"{r['bw']:.2f}",
             *(f"{s:.3f}×" for s in speed), f"{naive:.3f}" if naive else "—",
             f"{naive/t:.3f}×" if naive else "—", r["launches"], r["spill"])
    mkl, torch = map(geometric_mean, zip(*speedups))
    print(f"\nGeometric mean of the 28 per-case speedups is {mkl:.3f}× vs direct oneMKL "
          f"and {torch:.3f}× vs PyTorch BF16.\n")
    for name in ("small", "large"):
        timed = [r for r in data if r["geometry"] == name and r["kind"] != "prefill"]
        hit = sum(r["bw"] >= 456 for r in timed)
        print(f"- {name.title()} met 456 GB/s on {hit}/{len(timed)} decode and verification cases.")
    peak = max(r["max_rel"] for r in data + audit)
    print(f"\nPeak relative L2 across scored and fresh public-API cases was {peak:.3g}.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("route", type=Path)
    parser.add_argument("tournament", type=Path)
    args = parser.parse_args()
    report(args.route, args.tournament)
