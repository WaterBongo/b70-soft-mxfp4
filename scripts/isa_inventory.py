"""Inventory IGC machine .asm files for a build, including backward branches.

Usage: python scripts/isa_inventory.py ROOT > inventory.csv
ROOT can be build/ (with one dump_path per component) or a snapshot of
component/*.asm. Ignore .visaasm, metadata and labels, but count syncs and
the loop back edge. For each DPAS, take the smallest backward span covering
it. Emit one row per such loop (multiple shapes in one bucketed kernel).
For non-DPAS kernels select the longest loop. Counts are static.
"""
import csv
from hashlib import sha256
from pathlib import Path
import re
import sys


UNITS = ("decode", "prefill", "int8", "moe", "dynamic", "mxfp8", "native", "infer")


def read_asm(data, path):
    text = data.decode()
    assert "//.platform XE2" in text
    labels, inst = {}, []
    for line in text.splitlines():
        line = line.partition("//")[0].strip()
        if not line:
            continue
        if line.endswith(":"):
            labels[line[:-1]] = len(inst)
            continue
        op = re.sub(r"^\([^)]*\)\s*", "", line).split()[0]
        inst.append((op, line))
    loops = []
    for i, (op, line) in enumerate(inst):
        if op in {"while", "jmpi", "goto", "brd", "brc"}:
            for label in line.split():
                if label in labels and labels[label] <= i:
                    loops.append((labels[label], i + 1))
    dpas = [i for i, (op, _) in enumerate(inst) if op.startswith("dpas.")]

    def span(pair):
        return pair[1] - pair[0]

    selected = set()
    for pc in dpas:
        match = [(a, b) for a, b in loops if a <= pc < b]
        if not match:
            raise ValueError(f"DPAS loop not found in {path} at {pc}")
        selected.add(min(match, key=span))
    if not selected:
        selected.add(max(loops, key=span, default=(0, 0)))

    def field(name):
        return int(re.search(r"^//\." + name + r"[: ]+([0-9]+)", text, re.M)[1])

    if field("instCount") != len(inst):
        raise ValueError(f"instruction count disagrees with IGC in {path}")
    for start, end in sorted(selected):
        body = inst[start:end]
        yield dict(
            kernel=text.splitlines()[0].split()[1],
            grf=int(re.search(r"numGRF=(\d+)", text)[1]),
            igc=field("instCount"), lines=len(inst), bank=field("BankConflicts"),
            sync=field("syncInstCount"), loops=len(loops),
            start=start, end=end, length=end - start, dpas=sum(start <= pc < end for pc in dpas),
            mul=sum(op == "mul" for op, _ in body),
            mul_acc=sum(op == "mul" and "acc0." in line and ":f" not in line
                        for op, line in body),
            macl=sum(op == "macl" for op, _ in body),
            fp_mul=sum(op == "mul" and ":f" in line for op, line in body),
            goto=sum(op == "goto" for op, _ in body),
            loop_sync=sum(op.startswith("sync.") for op, _ in body),
            stream=sum(".st.uc" in op for op, _ in body),
            sha256=sha256(data).hexdigest())


def inventory(root):
    for unit in UNITS:
        folder = root / unit
        link = folder / "dump_path"
        if link.is_file():
            folder = Path(link.read_text().strip())
        files = list(folder.glob("*.asm"))
        rows = [r for p in files for r in read_asm(p.read_bytes(), p)]
        assert rows and len({r["kernel"] for r in rows}) == len(files), unit
        for r in sorted(rows, key=lambda x: x["kernel"]):
            yield dict(unit=unit, **r)


if __name__ == "__main__":
    rows = list(inventory(Path(sys.argv[1])))
    writer = csv.DictWriter(sys.stdout, fieldnames=rows[0], lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
