#!/usr/bin/env bash
# The verifier serializes each hardware workload under the shared B70 lock.
set -eo pipefail
cd "$(dirname "$0")/.."
source env.sh
export PYTHONDONTWRITEBYTECODE=1 OMP_WAIT_POLICY=PASSIVE OMP_NUM_THREADS=8
export PYTHONPATH="$PWD" ZE_ENABLE_TRACING_LAYER=1
sha256sum --quiet -c verifier/M6_V3_VERIFIER.sha256
exec python -u -m verifier.m6_v3_verifier "$@"
