"""Give the M6 inventory reader an unambiguous, equivalent YAML layout.

IGC 2.41 writes both actual entrypoints (kernels) and argument descriptions
(kernels_misc_info) with the same list indentation. The locked text reader
counts every two-space name. Preserve the original dump in full. Indent
argument metadata by two additional spaces, then independently check YAML
equality, the one-to-one entry list and all raw GRF values. Do not discard
any section, field or kernel.
"""

import re
import sys
from pathlib import Path

import yaml


def main(src, dst):
    dst.mkdir(exist_ok=False)
    files = list(src.rglob("*.zeinfo"))
    if not files:
        raise RuntimeError("missing raw .zeinfo")
    for path in files:
        raw = path.read_text()
        doc = yaml.safe_load(raw)
        entries = [k["name"] for k in doc["kernels"]]
        out = []
        misc = False
        for line in raw.splitlines(keepends=True):
            if line.strip() and not line[0].isspace():
                misc = line.startswith("kernels_misc_info:")
                out.append(line)
            else:
                out.append(("  " if misc else "") + line)
        data = "".join(out)
        if (
            yaml.safe_load(data) != doc
            or re.findall(r"^  - name:\s+(\S+)", data, re.M) != entries
        ):
            raise RuntimeError(f"YAML inventory mismatch {path}")
        if any(k["execution_env"]["grf_count"] != 128 for k in doc["kernels"]):
            raise RuntimeError(f"incorrect GRF mode in {path}")
        with (dst / path.name).open("x") as f:
            f.write(data)


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:]))
