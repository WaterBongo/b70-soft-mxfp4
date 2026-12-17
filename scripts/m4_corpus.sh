#!/usr/bin/env bash
# Run from the repo root. An optional argument overrides the output directory.
set -euo pipefail
out=${1:-models/m4-corpus}
mkdir -p -- "$out"
tmp=$(mktemp -d -- "$out/.fetch.XXXXXXXX")
trap 'rm -rf -- "$tmp"' EXIT
url=https://huggingface.co/datasets/Salesforce/wikitext/resolve/b08601e04326c79dfdd32d625aee71d232d685c3/wikitext-2-raw-v1/test-00000-of-00001.parquet
parquet=5f1bea067869d04849c0f975a2b29c4ff47d867f484f5010ea5e861eab246d91
text=696cca6b65a171b0a358a4be6732cdfdf2dd6164a32e20fd70e3c13fc4dfae83

curl --fail --silent --show-error --location --retry 3 --proto '=https' \
    --output "$tmp/test.parquet" "$url"
(cd "$tmp" && echo "$parquet  test.parquet" | sha256sum --check -)
uv run --no-project --isolated --with duckdb==1.4.4 python - "$tmp" <<'PY'
import sys
from pathlib import Path

import duckdb

root = Path(sys.argv[1])
rows = duckdb.execute(
    "SELECT text FROM read_parquet(?, file_row_number=true) ORDER BY file_row_number",
    [str(root / "test.parquet")],
).fetchall()
# Keep blank rows and all existing whitespace. No extra newline after the join.
(root / "test.txt").write_bytes("\n\n".join(row[0] for row in rows).encode("utf-8"))
PY
(cd "$tmp" && echo "$text  test.txt" | sha256sum --check -)
mv -f -- "$tmp/test.parquet" "$tmp/test.txt" "$out/"
