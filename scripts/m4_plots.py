"""Render the B70 figures as self-contained SVG using the Python standard library.

Run in the repository root: python scripts/m4_plots.py benchmarks/m4_results/<spec>.json
"""
import argparse
import csv
import json
import math
from html import escape
from pathlib import Path

BENCH = Path("benchmarks")
M1 = BENCH / "results/score-20261217T092331Z/combined/scores.json"
DENSE = BENCH / "results/baselines.csv"
M2 = BENCH / "m2_results/route-20261217T100042Z/results.json"
M3 = BENCH / "m3_results/main-20261217T110627Z"
BANDWIDTH = 608.0  # GDDR6 specification in decimal GB/s, ENVIRONMENT.md
INK, MUTED, GRID = "#132C43", "#455C70", "#DFE6EC"
BLUE, ORANGE, GREEN = "#1267A8", "#C05417", "#008273"
WIDTH, HEIGHT = 1560, 898


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def check(ok, why):
    if not ok:
        raise ValueError(why)


class Figure:
    def __init__(self, number, title, subtitle, description):
        self.lines = [
            f'<svg xmlns="http://www.w3.org/2000/svg" width="{WIDTH}" height="{HEIGHT}" '
            f'viewBox="0 0 {WIDTH} {HEIGHT}" role="img" aria-labelledby="title desc">',
            f'<title id="title">{escape(title)}</title><desc id="desc">{escape(description)}</desc>',
            '<style>text{font-family:"Liberation Sans",Arial,sans-serif;'
            'font-variant-numeric:tabular-nums}</style>',
            '<rect width="100%" height="100%" fill="white"/>',
        ]
        self.text(46, 40, f"FIGURE {number}    /    INTEL ARC PRO B70", 16, GREEN, 700)
        self.text(46, 89, title, 37, INK, 700)
        self.text(46, 125, subtitle, 21, MUTED)
        self.line(46, 148, WIDTH-46, 148)
        self.line(780, 173, 780, 756)
        self.line(46, 784, WIDTH-46, 784)

    def text(self, x, y, value, size=17, color=INK, weight=400, anchor="start", angle=0):
        self.lines.append(f'<text transform="translate({x:.2f} {y:.2f}) rotate({angle})" '
                          f'font-size="{size}" font-weight="{weight}" text-anchor="{anchor}" '
                          f'fill="{color}">{escape(str(value))}</text>')

    def line(self, x1, y1, x2, y2, color=GRID, width=1.4, dash="none"):
        self.lines.append(f'<line x1="{x1:.2f}" y1="{y1:.2f}" x2="{x2:.2f}" y2="{y2:.2f}" '
                          f'stroke="{color}" stroke-width="{width}" stroke-dasharray="{dash}"/>')

    def mark(self, x, y, bf, title):
        r, fill, stroke = (4.4, BLUE, "white") if bf else (7.3, "none", ORANGE)
        self.lines.append(f'<circle cx="{x:.2f}" cy="{y:.2f}" r="{r}" fill="{fill}" '
                          f'stroke="{stroke}" stroke-width="{1 if bf else 2.3}">'
                          f'<title>{escape(title)}</title></circle>')

    def bar(self, x, y, length, color, title):
        self.lines.append(f'<rect x="{x}" y="{y}" width="{length:.2f}" height="25" '
                          f'fill="{color}"><title>{escape(title)}</title></rect>')

    def save(self, path):
        path.write_text("\n".join([*self.lines, "</svg>", ""]), encoding="utf-8")


def roofline():
    with DENSE.open(encoding="utf-8", newline="") as src:
        peak = max(float(row["tflops"]) for row in csv.DictReader(src)
                   if row["backend"] == "onemkl_bf16")
    knee = peak * 1000 / BANDWIDTH
    f = Figure("01", "MXFP4 throughput on dense and routed layers",
               "Both axes use logarithmic scales. The dashed guide combines the GDDR6 specification "
               "with the fastest measured oneMKL BF16 result.",
               "W4A16 dense GEMM and prepared top-eight MoE. Each point uses the measured "
               "latency of one shape. Concentric symbols show nearly equal BF16 and FP16 rates.")
    for dense, left in ((True, 46), (False, 816)):
        f.text(left, 193, "M1    Dense GEMM" if dense else "M2-A    Prepared top-8 MoE", 25, INK, 700)
        for offset, label in ((504, "BF16"), (608, "FP16")):
            f.mark(left + offset, 185, label == "BF16", label)
            f.text(left + offset + 16, 191, label, 17, INK, 700)
        f.text(left, 228, "TFLOPS", 16, MUTED, 700)
        x0, width, top, bottom = left + 60, 628, 254, 671
        xmax = 2048 if dense else 512

        def x(v):
            return x0 + width * math.log2(v / 2) / math.log2(xmax / 2)

        def y(v):
            return bottom - (bottom - top) * math.log2(v) / 8

        for power in range(9):
            val = 2**power
            f.line(x0, y(val), x0+width, y(val))
            f.text(x0-12, y(val)+6, val, 16, MUTED, anchor="end")
        for power in range(1, int(math.log2(xmax))+1):
            val = 2**power
            f.line(x(val), top, x(val), bottom)
            f.text(x(val), bottom+27, val, 16, MUTED, anchor="middle")
        f.text(x0+width/2, 731, "Arithmetic intensity (FLOP per byte)", 19, INK, 700, "middle")
        f.line(x(2), y(2*BANDWIDTH/1000), x(knee), y(peak), MUTED, 2.4, "8 5")
        f.line(x(knee), y(peak), x(xmax), y(peak), MUTED, 2.4, "8 5")
        f.text(x(xmax), y(peak)-10, f"{peak:.1f} TFLOPS", 17, MUTED, 700, "end")
        angle = math.degrees(math.atan2(y(2)-y(1), x(4)-x(2)))
        f.text(x(4)-20, y(4*BANDWIDTH/1000)-14, "608 GB/s", 17, MUTED, 700, angle=angle)

        dots, labels = [], {}
        if dense:
            for row in read(M1):
                if row["dtype"] not in ("float16", "bfloat16"):
                    continue  # W4A8 is experimental and uses integer operations.
                m, n, k = row["m"], row["n"], row["k"]
                ops = 2*m*n*k
                payload = 17*n*k//32 + 2*m*(k+n)
                rate = ops / row["us"] / 1e6
                check(math.isclose(rate, row["tflops"]), "inconsistent M1 rate")
                dots.append((row["dtype"] == "bfloat16", ops/payload, rate,
                             f"{m} × {n} × {k}"))
                label = f"M={m}" if m == 1 else str(m)
                if row["dtype"] == "bfloat16":
                    labels.setdefault(label, (ops/payload, rate))
        else:
            for row in read(M2):
                if row["geometry"] != "large":
                    continue
                b, h, i, u = row["b"], 4096, 1536, row["active"]
                ops = 6*b*8*h*i
                payload = 3*u*h*i*17//32
                check(row["unique_bytes"] == payload, "inconsistent M2-A payload")
                rate = ops / row["us"] / 1e6
                kind = {"decode": "Decode", "spec": "Verify", "prefill": "Prefill"}[row["kind"]]
                label = f"{kind} {b}"
                dots.append((row["dt"] == "bf16", ops/payload, rate, f"{label}, {u} experts"))
                if row["dt"] == "bf16":
                    labels[label] = ops/payload, rate

        check(len(dots) == (24 if dense else 14), "missing roofline samples")
        for bf, intensity, rate, label in sorted(dots):
            dt = "BF16" if bf else "FP16"
            f.mark(x(intensity), y(rate), bf,
                   f"{label}, {dt}  ·  {intensity:.3f} FLOP/B  ·  {rate:.3f} TFLOPS")
        for label, (intensity, rate) in labels.items():
            dx, dy = (0, 29) if dense else (15, 20)
            if dense:
                dx, dy = {"M=1": (36, 6), "16": (4, 31), "256": (-9, 43),
                          "512": (-4, 32), "2048": (20, 55)}.get(label, (dx, dy))
            else:
                dx, dy = {"Decode 1": (17, 17), "Decode 8": (16, 12),
                          "Verify 4": (14, 25), "Verify 8": (30, 19),
                          "Verify 16": (28, 10)}.get(label, (dx, dy))
            xx, yy = x(intensity), y(rate)
            if dy > 30:
                f.line(xx, yy+9, xx+dx, yy+dy-16, MUTED, 1)
            elif dx > 24:
                f.line(xx+10, yy, xx+dx-(20 if dense else 4), yy+dy-6, MUTED, 1)
            f.text(xx+dx, yy+dy, label, 16, INK, 700, "middle" if dense else "start")

    f.text(46, 819, "M1", 17, BLUE, 700)
    f.text(129, 819, "Labels show M. Bytes include packed weights, scales, input and output. "
           "The 24 points cover 12 matrix shapes in two precisions.")
    f.text(46, 848, "M2-A", 17, GREEN, 700)
    f.text(129, 848, "Labels show batch size. Bytes count each active expert’s packed weights and "
           "scales once. H = 4,096 and I = 1,536.")
    f.text(129, 877, "Both panels count two FLOPs per multiply-add. The byte counts estimate logical payloads. "
           "Physical DRAM traffic was not measured.", 17, MUTED)
    return f


def speculative(data):
    check(data["passed"] and not data["mismatches"] and not data["audit"],
          "expected a passing measured speculative replay")
    check(data["steps_after_first"] == 48 and data["measured_reps"] == 3,
          "expected 48 decode steps and three repetitions")
    fixed = [c for c in data["cases"] if c["novel"] is False]
    check(len(fixed) == 6 and {c["index"] for c in fixed} == set(range(6)),
          "expected six distinct fixed prompts")
    groups = []
    for category, label in (("code", "Code edits"), ("rag", "RAG answers"),
                            ("general", "General")):
        pair = [c for c in fixed if c["category"] == category]
        check(len(pair) == 2, f"expected two {category} prompts")
        rates = []
        for k in ("0", "4", "8"):
            times = [c["summary"][k]["median_s"] for c in pair]
            check(all(0 < s < math.inf for s in times), f"invalid {category} time")
            rates.append(96 / sum(times))
        groups.append((label, rates))
    return groups


def throughput(spec):
    left = {}
    for suffix in ("", "-offload"):
        run = read(M3 / f"timing{suffix}.json")
        check(run["steps"] == 16 and run["offload"] == bool(suffix), "wrong M3 replay")
        for case in run["cases"]:
            entry = (case["batch"], case["prompt_tokens"])
            left.setdefault(entry, []).append(case["median"]["tokens_per_s"])
    order = [(1, 128), (1, 512), (1, 2048), (8, 128)]
    check(set(left) == set(order) and [len(left[p]) for p in order] == [2, 1, 1, 2],
          "expected six M3 results")
    m3 = [(f"{b} × {p:,}", left[b, p]) for b, p in order]
    m4 = speculative(spec)
    f = Figure("02", "Qwen3-30B-A3B decode throughput",
               "Measured tokens per second after prefill. Rates include all batch rows. "
               "Each panel has its own scale and prompt set.",
               "M3 compares resident and host-backed experts at different batch and prompt "
               "sizes. M4 compares independent greedy decoding and speculative decoding "
               "with two draft lengths on six fixed prompts.")
    for prev, x, groups in ((True, 46, m3), (False, 816, m4)):
        f.text(x, 192, "M3    Expert placement" if prev else "M4    Speculative decoding", 25, INK, 700)
        f.text(x, 225, "Batch × prompt tokens per row" if prev else
               "Batch 1, two prompts per category", 19, MUTED)
        keys = ("Resident", "Host-backed") if prev else ("Greedy", "Draft k = 4", "Draft k = 8")
        colors = (BLUE, ORANGE) if prev else (BLUE, GREEN, ORANGE)
        for j, (name, color) in enumerate(zip(keys, colors)):
            lx = x + j*179
            f.line(lx, 264, lx+26, 264, color, 13)
            f.text(lx+36, 270, name, 18, INK, 700)
        highest = max(max(rates) for _, rates in groups)
        step = next(v for power in range(-2, 6) for multiple in (1, 2, 2.5, 5)
                    if (v := multiple * 10**power) >= highest / 6)
        ticks = math.ceil(highest / step)
        x0, width, top, bottom = x+155, 476, 299, 669
        for j in range(ticks+1):
            xx = x0 + width*j/ticks
            f.line(xx, top, xx, bottom)
            f.text(xx, bottom+28, f"{j*step:g}", 17, MUTED, anchor="middle")
        band = (bottom-top)/len(groups)
        for i, (label, rates) in enumerate(groups):
            center = top + band*(i+.5)
            f.text(x0-15, center+6, label, 18, INK, 700, "end")
            for j, rate in enumerate(rates):
                length = width*rate/(ticks*step)
                yy = center + (j - (len(rates)-1)/2)*32
                f.bar(x0, yy-12.5, length, colors[j],
                      f"{label}  ·  {keys[j]}  ·  {rate:.3f} tokens/s")
                f.text(x0+length+9, yy+6, f"{rate:.1f}", 18, INK, 700)
        f.text(x0+width/2, 733, "Tokens per second", 19, INK, 700, "middle")

    f.text(46, 819, "M3", 17, BLUE, 700)
    f.text(129, 819, "Each timed replay includes 16 decode steps. Host-backed inference "
           "was measured only at a prompt length of 128.")
    f.text(46, 848, "M4", 17, GREEN, 700)
    f.text(129, 848, "Each rate divides 96 tokens by the sum of two prompt times. Each prompt "
           "time is the median of three 48-token decodes.")
    f.text(129, 877, "Speculative timings include proposal, verification and any single-token replay. "
           "Both protocols exclude prefill and the first selected token.", 17, MUTED)
    return f


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("spec", type=Path, help="JSON from m4_spec_eval.run()")
    parser.add_argument("--out", type=Path, default=BENCH / "plots")
    args = parser.parse_args()
    figures = {"roofline": roofline(), "throughput": throughput(read(args.spec))}
    args.out.mkdir(exist_ok=True, parents=True)
    for name, figure in figures.items():
        path = args.out / (name + ".svg")
        figure.save(path)
        print(path)


if __name__ == "__main__":
    main()
