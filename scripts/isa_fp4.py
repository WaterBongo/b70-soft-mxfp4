"""Count Xe2 MXFP4 DPAS loop bodies in the final IGC .asm output.

Pass dump directories as name=path. Each CSV row is a static instruction
count for a natural loop found by a backward control-flow edge. Alternative
paths inside a loop are counted once each, irrespective of runtime frequency.
"""
import csv
from pathlib import Path
import re
import sys


def loops(path):
    text = path.read_text()
    if "//.platform XE2" not in text:
        raise ValueError(f"{path}: expected Xe2 IGC assembly")
    kernel = re.search(r"//\.kernel (\S+)", text)[1]
    grfs = int(re.search(r"numGRF=(\d+)", text)[1])
    total = int(re.search(r"//\.instCount (\d+)", text)[1])
    blocks = {}
    edges = []
    for line in text.splitlines():
        header = re.match(r"// B(\d+):.*Succs:\{(.*?)\}", line)
        if header:
            block = int(header[1])
            blocks[block] = []
            for dst in map(int, re.findall(r"B(\d+)", header[2])):
                if dst <= block:
                    edges.append((dst, block))
        elif line.strip() and not line.startswith("//") and not line.endswith(":"):
            blocks[block].append(line.split("//")[0].strip())
    count = sum(map(len, blocks.values()))
    if count != total:
        raise ValueError(f"{path}: counted {count} lines vs .instCount {total}")
    for head, tail in edges:
        ops = [re.sub(r"^\(\S*\)\s*", "", line) for bid in range(head, tail + 1)
               for line in blocks[bid]]
        dpas = sum(op.startswith("dpas.") for op in ops)
        if not dpas:
            continue
        yield [kernel, grfs, total, head, tail, len(ops), dpas,
               sum(op.startswith("mul ") for op in ops),
               sum(op.startswith("macl ") for op in ops),
               sum(op.startswith("asr (32|") for op in ops),
               sum(op.startswith("sync.") for op in ops), path.name]


if __name__ == "__main__":
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(["component", "kernel", "grf", "total", "head", "tail",
                     "loop", "dpas", "mul", "macl", "asr32", "sync", "asm"])
    for arg in sys.argv[1:]:
        name, folder = arg.split("=", 1)
        rows = [row for path in Path(folder).glob("*.asm") for row in loops(path)]
        if not rows:
            raise ValueError(f"{arg}: no DPAS loops")
        writer.writerows([[name, *row] for row in sorted(rows)])
