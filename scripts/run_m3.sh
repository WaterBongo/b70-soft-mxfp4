#!/usr/bin/env bash
# One process per mode. Keep the reference, timing and CLI allocators separate.
set -eo pipefail
cd "$(dirname "$0")/.."
root=$PWD
source ./env.sh
source scripts/idle.sh
set -u
test "$(git branch --show-current)" = main
lock=8b7c91a2d2a27d11d6edbaa7e420b868250402d4
model="$root/models/Qwen3-30B-A3B-Instruct-2507-MXFP4-Mixed-CT-AutoRound"
export PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=4
unset PYTHONPATH PYTHONOPTIMIZE MXFP4_MOE_BACKEND ZE_ENABLE_TRACING_LAYER
verify() (
    cd "$1"
    local native="$lock"
    if [[ "$1" == "$root" ]]; then
        local lock=3692b63bac1c68becc6221aec015f62c3473a45b
        native=49c38ee981a9ca479b96074dc11a9e2c31057043
        git merge-base --is-ancestor "$native" HEAD
        sha256sum -c verifier/M4_VERIFIER.sha256
    fi
    sha256sum -c verifier/VERIFIER.sha256
    sha256sum -c verifier/M2_VERIFIER.sha256
    sha256sum -c verifier/M2B_VERIFIER.sha256
    sha256sum -c verifier/M3_VERIFIER.sha256
    git merge-base --is-ancestor "$lock" HEAD
    git diff --exit-code --quiet "$lock" -- verifier/
    git diff --exit-code --quiet "$native" -- mxfp4_xpu mxfp4_dynamic mxfp4_moe mxfp4_offload csrc
    test -z "$(git log --format=%H "$lock"..HEAD -- verifier/)"
    test -z "$(git status --porcelain --untracked-files=all -- verifier/ mxfp4_* csrc)"
    test -z "$(git ls-files --others --ignored --exclude-standard -- verifier/ | grep -vE '^verifier/__pycache__/[^/]+[.]pyc$')"
)
name=${1:?use main or m3 worktree name}
shift
tree="$HOME/b70-mxfp4-wt/$name"
if [[ $name == main ]]; then tree=$root; fi
test -d "$tree/mxfp4_infer"
test "$#" -gt 0
exec 9>/tmp/b70-mxfp4-gpu.lock
flock 9
round="$root/benchmarks/m3_results/$name-$(date -u +%Y%m%dT%H%M%SZ)"
mkdir "$round"
echo "$round"
cd "$tree"
verify "$tree" >"$round/preflight.log"
verify "$root" >>"$round/preflight.log"
git rev-parse HEAD >"$round/commit.txt"
(cd "$model"; xargs -P 8 -n 1 -d '\n' bash -c 'echo "$1" | sha256sum -c -' _ < "$tree/verifier/M3_MODEL.sha256") >"$round/checkpoint.log"
mkdir -p build
icpx -fPIC -O2 -shared verifier/m2b_trace.cpp -lze_loader -o build/m2b_trace.so
if [[ $tree != "$root" ]]; then
    cp "$root"/build/_vendor*.so build/
    for so in "$root"/mxfp4_{dynamic,xpu,moe,offload}/*.so; do
        cp "$so" "$(basename "$(dirname "$so")")/"
    done
fi
if [[ -x scripts/build_infer.sh ]]; then
    scripts/build_infer.sh >"$round/build.log" 2>&1
    dump=$(cat build/infer/dump_path)
    grep -hE '(grf_count|simd_size|spill|scratch|name: .*Norm|name: .*Qkv)' "$dump"/*.zeinfo >"$round/igc.log"
fi
sha256sum build/_vendor*.so build/m2b_trace.so mxfp4_*/*.so >"$round/native.sha256"
for mode in "$@"; do
    opts=()
    if [[ $mode == *-offload ]]; then opts+=(--offload); fi
    verify "$tree" >>"$round/preflight.log"
    verify "$root" >>"$round/preflight.log"
    idle | tee -a "$round/preflight.log"
    echo "$mode"
    echo FAIL >"$round/$mode.status"
    case $mode in
      parity*|audit*)
        if [[ $mode == audit* ]]; then opts+=(--seed "$(python -c 'import secrets;print(secrets.randbits(31))')"); fi
        ZE_ENABLE_TRACING_LAYER=1 python -u -m verifier.m3_model_verifier "$model" "${opts[@]}" --output "$round/$mode.json" >"$round/$mode.log" 2>&1 ;;
      timing*)
        python -u -m verifier.m3_timing "$model" "${opts[@]}" --output "$round/$mode.json" >"$round/$mode.log" 2>&1 ;;
      context*)
        python -u -m scripts.m3_context "$model" "${opts[@]}" --output "$round/$mode.json" >"$round/$mode.log" 2>&1 ;;
      diagnostics*)
        ZE_ENABLE_TRACING_LAYER=1 python -u -m scripts.m3_diagnostics "$model" "${opts[@]}" --output "$round/$mode.json" >"$round/$mode.log" 2>&1 ;;
      examples*)
        python -u -m mxfp4_infer --model "$model" --examples "${opts[@]}" --output "$round/$mode.json" >"$round/$mode.log" 2>&1 ;;
      *) exit 2 ;;
    esac
    verify "$tree" >>"$round/preflight.log"
    verify "$root" >>"$round/preflight.log"
    sha256sum -c "$round/native.sha256" >>"$round/preflight.log"
    test "$(git rev-parse HEAD)" = "$(cat "$round/commit.txt")"
    echo PASS | tee "$round/$mode.status"
done
