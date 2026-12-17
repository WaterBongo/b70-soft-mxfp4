#!/usr/bin/env bash
# Run from the prepared B70 checkout. Options pass through to the streaming demo.
set -eo pipefail
cd "$(dirname "$0")/.."
source "$HOME/b70-mxfp4/env.sh"
source scripts/idle.sh
set -u
export PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=4
unset PYTHONPATH PYTHONOPTIMIZE MXFP4_MOE_BACKEND ZE_ENABLE_TRACING_LAYER
sha256sum -c verifier/M4_VERIFIER.sha256
exec 9>/tmp/b70-mxfp4-gpu.lock
flock 9
idle
python -u -m mxfp4_infer.demo "$@"
