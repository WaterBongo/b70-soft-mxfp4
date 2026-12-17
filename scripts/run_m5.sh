#!/usr/bin/env bash
# One isolated process per gate. Build the extensions before invoking the runner.
set -eo pipefail
cd "$(dirname "$0")/.."
root=$PWD
source ./env.sh
source scripts/idle.sh
set -u
export PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=4
unset PYTHONPATH PYTHONOPTIMIZE MXFP4_MOE_BACKEND ONEDNN_VERBOSE MKL_VERBOSE ZE_ENABLE_TRACING_LAYER
model="$root/models/Qwen3-30B-A3B-Instruct-2507-MXFP4-Mixed-CT-AutoRound"
lock=63c9d5d377c5a6a165d4a6166ab703f1a5fd79fe
commit=$(git rev-parse HEAD)
out=${M5_OUTPUT:-"$root/build/m5/$(date -u +%Y%m%dT%H%M%SZ)"}
mkdir -p "$out"
opts=()
if [[ ${1:-} == --baseline ]]; then
    opts=(--baseline)
    shift
    git diff --quiet "$lock" -- mxfp4_* csrc
    sha256sum -c benchmarks/m4_results/native.sha256
    if [[ $# == 0 ]]; then set -- b1 b8 b16 code; fi
fi
if [[ $# == 0 ]]; then set -- trace prefill serial audit tests batches b1 b8 b16 code traffic; fi
verify() {
    test "$(git rev-parse HEAD)" = "$commit"
    git merge-base --is-ancestor "$lock" HEAD
    git diff --exit-code --quiet "$lock" -- verifier/ scripts/M4_*.sha256
    test -z "$(git log --format=%H "$lock"..HEAD -- verifier/)"
    test -z "$(git status --porcelain --untracked-files=all -- verifier/ mxfp4_* csrc scripts tests)"
    test -z "$(git ls-files --others --ignored --exclude-standard -- verifier/ | grep -vE '^verifier/__pycache__/[^/]+[.]pyc$')"
    for file in verifier/*VERIFIER.sha256 scripts/M4_*.sha256 scripts/M5_*.sha256; do sha256sum -c "$file"; done
    sha256sum -c "$out/native.sha256"
}
echo "Evidence in $out at $commit"
if [[ -e $out/commit.txt ]]; then
    test "$(cat "$out/commit.txt")" = "$commit"
else
    echo "$commit" >"$out/commit.txt"
    sha256sum build/m2b_trace.so mxfp4_*/*.so >"$out/native.sha256"
fi
verify >>"$out/preflight.log"
(cd "$model"; xargs -P8 -n1 -d '\n' bash -c 'echo "$1" | sha256sum -c -' _ < "$root/verifier/M3_MODEL.sha256") >"$out/checkpoint.log"
for mode in "$@"; do (
    exec 9>/tmp/b70-mxfp4-gpu.lock
    flock 9
    test ! -f "$out/$mode.status"
    echo FAIL >"$out/$mode.status"
    verify >>"$out/preflight.log"
    idle | tee -a "$out/preflight.log"
    seed=42317
    if [[ $mode == trace ]]; then export ZE_ENABLE_TRACING_LAYER=1; fi
    # The growing B16 KV prefix can otherwise fragment the 32 GB allocator.
    if [[ $mode == b16 || $mode == traffic || $mode == audit ]]; then
        export PYTORCH_ALLOC_CONF=expandable_segments:True
        echo "PYTORCH_ALLOC_CONF=$PYTORCH_ALLOC_CONF" >"$out/$mode.env"
    fi
    case "$mode" in
        trace|audit|prefill|serial) seed=$(python -c 'import secrets; print(secrets.randbits(31))') ;;
    esac
    echo "$(date -u) $mode seed=$seed"
    if [[ $mode == tests ]]; then
        python -m pytest -qs tests >"$out/tests.log" 2>&1
    elif [[ $mode == batches ]]; then
        python -u -m scripts.m5_batch_quality "$model" --logits "${M4_LOGITS:-$root/build/m4/reference.bin}" \
            --output "$out/batches.json" >"$out/batches.log" 2>&1
    elif [[ $mode == traffic ]]; then
        python -u -m scripts.m5_traffic "$model" "$out" >"$out/traffic.log" 2>&1
    else
        python -u -m verifier.m5_speed_verifier "$model" "$mode" "${opts[@]}" \
            --logits "${M4_LOGITS:-$root/build/m4/reference.bin}" --seed "$seed" \
            --output "$out/$mode.json" >"$out/$mode.log" 2>&1
    fi
    verify >>"$out/preflight.log"
    echo PASS | tee "$out/$mode.status"
); done
