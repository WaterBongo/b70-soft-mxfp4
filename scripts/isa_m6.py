"""Inventory M6 Xe2 machine instructions, including every backward span.

Run from the checkout as python scripts/isa_m6.py > build/m6/isa.csv.
The optional path is an IGC directory or a text file pointing to one.
Input must include the original .asm and .zeinfo files from the same link.

Each CSV row covers either a whole entry or a half-open span in static
instruction ordinals, including the backward branch. Spans can overlap and
must not be added together. K marks the smallest span enclosing each DPAS
or SIMD floating-point MAD. No loop is silently dropped. SIMD goto and
uniform jumps are reported separately. A branch count does not establish
runtime divergence. Flag moves reported by IGC are distinct from Level
Zero register spill bytes, which require the independent launch tracer.
"""

import argparse
import csv
from hashlib import sha256
from pathlib import Path
import re
import sys

import yaml


def require(condition, message):
    if not condition:
        raise ValueError(message)


def documents(root):
    docs = {}
    for path in sorted(root.rglob("*.zeinfo")):
        require(path.name not in docs, f"duplicate .zeinfo file {path}")
        docs[path.name] = yaml.safe_load(path.read_text())
    require(docs, f"no .zeinfo in {root}")
    return docs


def metadata(root, checked):
    docs = documents(root)
    if checked is not None:
        require(
            docs == documents(checked),
            f"raw IGC and verifier .zeinfo disagree: {root}, {checked}",
        )
    entries = {}
    for file, doc in docs.items():
        # kernels_misc_info repeats symbols to describe argument types only.
        require(doc["kernels"], f"{file} contains no kernels")
        for k in doc["kernels"]:
            name = k["name"]
            require(name not in entries, f"duplicate kernel {name}")
            entries[name] = k["execution_env"]
    return entries


def decode(text):
    labels, inst = {}, []
    for line in text.splitlines():
        code = line.partition("//")[0].strip()
        if not code:
            continue
        if code.endswith(":"):
            labels[code[:-1]] = len(inst)
            continue
        code = re.sub(r"^\([^)]*\)\s*", "", code)
        inst.append((code.split()[0], code))
    loops = set()
    for pc, (op, code) in enumerate(inst):
        if op in {"while", "jmpi", "goto", "brd", "brc"}:
            for label in code.split():
                if label in labels and labels[label] <= pc:
                    loops.add((labels[label], pc + 1))
    return inst, sorted(loops)


def vector_mad(op, line):
    return op == "mad" and ":f" in line and "(1|" not in line


def k_spans(inst, loops):
    hot = set()
    for pc, (op, code) in enumerate(inst):
        dpas = op.startswith("dpas.")
        if dpas or vector_mad(op, code):
            spans = [(a, b) for a, b in loops if a <= pc < b]
            if spans:
                hot.add(min(spans, key=lambda ab: ab[1] - ab[0]))
            elif dpas:
                # A fully unrolled projection would need a new audit.
                raise ValueError(f"no K-loop for DPAS instruction {pc}")
    return hot


def counts(body):
    return dict(
        length=len(body),
        dpas=sum(op.startswith("dpas.") for op, _ in body),
        mad_fp=sum(vector_mad(op, line) for op, line in body),
        asr32=sum(op == "asr" and "(32|" in line for op, line in body),
        stream=sum(".st.uc" in op for op, _ in body),
        mul_acc=sum(
            op == "mul" and "acc0." in line and ":f" not in line for op, line in body
        ),
        macl=sum(op == "macl" for op, _ in body),
        goto=sum(op == "goto" for op, _ in body),
        jmpi=sum(op == "jmpi" for op, _ in body),
        sync=sum(op.startswith("sync.") for op, _ in body),
    )


def inventory(root, checked=None):
    pending = metadata(root, checked)
    for path in sorted(root.rglob("*.asm")):
        data = path.read_bytes()
        text = data.decode()
        require("//.platform XE2" in text, f"not Xe2 assembly: {path}")
        name = re.search(r"^//\.kernel (\S+)", text, re.M)[1]
        require(name in pending, f"duplicate or undeclared assembly: {path}")
        env = pending.pop(name)
        grf, simd = env["grf_count"], env["simd_size"]
        require(grf == int(re.search(r"numGRF=(\d+)", text)[1]) == 128, name)
        require(f"_simd{simd}_" in path.name, f"SIMD mismatch: {path}")
        inst, loops = decode(text)
        require(
            len(inst) == int(re.search(r"//\.instCount (\d+)", text)[1]),
            f"instruction count disagrees with IGC: {path}",
        )
        require(
            any(op.startswith("dpas.") for op, _ in inst) == env.get("has_dpas", False),
            f"DPAS usage disagrees with metadata: {path}",
        )
        hot = k_spans(inst, loops)
        flags = re.findall(r"^//\.spill flag (?:load|store) (\d+)", text, re.M)
        header = dict(
            kernel=name,
            grf=grf,
            simd=simd,
            loops=len(loops),
            flag_moves=sum(map(int, flags)),
            file=path.relative_to(root),
            sha256=sha256(data).hexdigest(),
        )
        yield dict(**header, scope="entry", start=0, end=len(inst), **counts(inst))
        for a, b in loops:
            yield dict(
                **header,
                scope="K" if (a, b) in hot else "loop",
                start=a,
                end=b,
                **counts(inst[a:b]),
            )
    require(not pending, f"no machine assembly for {sorted(pending)}")


def resolve(path):
    return Path(path.read_text().strip()) if path.is_file() else path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "dump", type=Path, nargs="?", help="raw IGC directory or pointer file"
    )
    parser.add_argument(
        "--inventory", type=Path, help="verifier inventory for YAML comparison"
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="also fail on integer mul acc0 / macl in K-loops",
    )
    args = parser.parse_args()
    # By default compare the raw compiler output with what the locked
    # verifier sees. A standalone scratch build may have no inventory.
    if args.dump is None:
        args.dump = Path("build/m6/igc_path")
        args.inventory = args.inventory or Path("build/m6/dump_path")
    checked = resolve(args.inventory) if args.inventory else None
    rows = sorted(inventory(resolve(args.dump), checked), key=lambda r: r["kernel"])
    writer = csv.DictWriter(sys.stdout, fieldnames=rows[0], lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    entries = [r for r in rows if r["scope"] == "entry"]
    hot = [r for r in rows if r["scope"] == "K"]
    issues = [r for r in hot if r["mul_acc"] or r["macl"]]
    print(
        f"{len(entries)} kernels, {len(rows) - len(entries)} backward spans, "
        f"{len(hot)} K-loops, {len(issues)} with mul acc0 or macl",
        file=sys.stderr,
    )
    for r in issues:
        print(
            f"{r['kernel']} [{r['start']},{r['end']}) "
            f"mul acc0={r['mul_acc']} macl={r['macl']}",
            file=sys.stderr,
        )
    if args.check and issues:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
