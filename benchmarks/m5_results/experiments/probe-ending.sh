#!/usr/bin/env bash
set -eo pipefail
source ./env.sh
source scripts/idle.sh
export PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=4
unset PYTHONPATH PYTHONOPTIMIZE ZE_ENABLE_TRACING_LAYER
exec 9>/tmp/b70-mxfp4-gpu.lock
flock 9
verify() {
    git diff --quiet 63c9d5d -- verifier/
    test -z "$(git status --porcelain -- verifier/ mxfp4_* csrc scripts tests)"
    for f in verifier/*VERIFIER.sha256 scripts/M4_*.sha256 scripts/M5_*.sha256 build/m5/ending.sha256 "$1/native.sha256"; do sha256sum -c --quiet "$f"; done
}
verify "$1"
idle | tee "$1/ending-idle.log"
python -u -m build.m5.endings "$1" >"$1/ending.json"
verify "$1"
