#!/bin/bash
set -eo pipefail
cd "$(dirname "$0")/.."
export PYTHONDONTWRITEBYTECODE=1 OMP_WAIT_POLICY=PASSIVE OMP_NUM_THREADS=8 PYTHONPATH="$PWD"
source env.sh
source scripts/idle.sh
exec 9>/tmp/b70-mxfp4-gpu.lock
flock 9
sha256sum -c --quiet verifier/M6_VERIFIER.sha256
sha256sum -c --quiet build/m6/binaries.digest
idle
export ZE_ENABLE_TRACING_LAYER=1
python -u -m verifier.m6_dsv41_verifier "$@"
sha256sum -c --quiet verifier/M6_VERIFIER.sha256
sha256sum -c --quiet build/m6/binaries.digest
