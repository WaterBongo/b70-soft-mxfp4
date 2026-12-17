#!/usr/bin/env bash
# Add only pinned packages to the provisioned M2-B environment.
set -eo pipefail
cd "$(dirname "$0")/.."
source ./env.sh
set -u
mkdir -p build
uv pip freeze >build/m3-existing.txt
uv pip install --no-deps --constraint build/m3-existing.txt -r scripts/m3_requirements.txt
uv pip freeze >build/m3-current.txt
test -z "$(comm -23 <(sort build/m3-existing.txt) <(sort build/m3-current.txt))"
python - <<'PY'
from importlib.metadata import version
from pathlib import Path
from huggingface_hub import snapshot_download
import hashlib

assert version("torch") == "2.16.0+xpu" and version("intel-sycl-rt") == "2026.2.0"
repo = "intel-ai/Qwen3-30B-A3B-Instruct-2507-MXFP4-Mixed-CT-AutoRound"
revision = "c4b3dbe18eeff69eebc02b243b190ab44cbcb3fd"
dest = Path("models") / repo.split("/")[-1]
def valid(entry):
    digest, name = entry.split()
    if not (dest / name).is_file():
        return False
    with (dest / name).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest() == digest
entries = Path("verifier/M3_MODEL.sha256").read_text().splitlines()
if not all(map(valid, entries)):
    snapshot_download(repo, revision=revision, local_dir=dest, max_workers=4)
    if not all(map(valid, entries)):
        raise RuntimeError("checkpoint checksum mismatch")
print("Verified", dest, revision)
PY
