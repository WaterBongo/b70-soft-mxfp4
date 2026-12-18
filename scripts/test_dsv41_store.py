"""Emit direct-byte index on stdout for the standalone C++ storage check."""

import json
import runpy
import sys
from pathlib import Path


def main():
    folder = Path(sys.argv[1])
    source = Path(__file__).resolve().parents[1] / "mxfp4_infer/dsv41/storage.py"
    files, experts, tables = runpy.run_path(str(source))["layout"](folder)
    config = json.loads((folder / "config.json").read_bytes())
    cfg = config.get("text_config", config)
    print(
        cfg["hidden_size"],
        cfg["moe_intermediate_size"],
        cfg["n_routed_experts"],
        cfg["num_hidden_layers"],
        len(tables),
        len(files),
    )
    for name in files:
        print(name)
    for row in experts + tables:
        print(*row)


if __name__ == "__main__":
    main()
