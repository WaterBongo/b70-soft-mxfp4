#!/usr/bin/env bash
# Rebuild from the prepared M3 checkout and use a new output directory by default.
set -eo pipefail
cd "$(dirname "$0")/.."
root=$PWD
source ./env.sh
source scripts/idle.sh
set -u
test "$(git branch --show-current)" = main
model="$root/models/Qwen3-30B-A3B-Instruct-2507-MXFP4-Mixed-CT-AutoRound"
export PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=4
unset PYTHONPATH PYTHONOPTIMIZE MXFP4_MOE_BACKEND ONEDNN_VERBOSE MKL_VERBOSE ZE_ENABLE_TRACING_LAYER
exec 9>/tmp/b70-mxfp4-gpu.lock
flock 9
r=${M4_OUTPUT:-"$root/build/m4/run-$(date -u +%Y%m%dT%H%M%SZ)"}
mkdir -p "$r"
echo "Evidence in $r"
if [[ $# -eq 0 ]]; then
    set -- reference resident offload math-reference math-resident math-offload parity parity-offload \
        tests probe probe-offload spec audit bandwidth live demo
fi
lock=3692b63bac1c68becc6221aec015f62c3473a45b
supplement=9b04059104305966a0bbf63defdc46d50403ad9f
commit=$(git rev-parse HEAD)
verify() {
    test "$(git rev-parse HEAD)" = "$commit"
    git merge-base --is-ancestor "$lock" HEAD
    git merge-base --is-ancestor "$supplement" HEAD
    git diff --exit-code --quiet "$lock" -- verifier/ scripts/m3_diagnostics.py scripts/m4_corpus.sh
    git diff --exit-code --quiet "$supplement" -- scripts/{M4_*.sha256,m4_math.py,m4_bandwidth.py,m4_live.py}
    test -z "$(git log --format=%H "$lock"..HEAD -- verifier/)"
    test -z "$(git status --porcelain --untracked-files=all -- verifier/ mxfp4_* csrc scripts tests)"
    test -z "$(git ls-files --others --ignored --exclude-standard -- verifier/ | grep -vE '^verifier/__pycache__/[^/]+[.]pyc$')"
    for file in verifier/*VERIFIER.sha256 scripts/M4_*.sha256; do sha256sum -c "$file"; done
}
verify >"$r/preflight.log"
echo "$commit" > "$r/commit.txt"
(cd "$model"; xargs -P8 -n1 -d '\n' bash -c 'echo "$1" | sha256sum -c -' _ < "$root/verifier/M3_MODEL.sha256") > "$r/checkpoint.log"
mkdir -p build/m4
if [[ ! -f models/m4-corpus/test.txt ]]; then scripts/m4_corpus.sh; fi
icpx -fPIC -O2 -shared verifier/m2b_trace.cpp -lze_loader -o build/m2b_trace.so
for component in dynamic infer; do
    "scripts/build_$component.sh" >"$r/$component-build.log" 2>&1
    dump=$(cat "build/$component/dump_path")
    grep -hE '(grf_count|simd_size|spill|scratch)' "$dump"/*.zeinfo >"$r/$component-igc.log"
done
sha256sum build/_vendor*.so build/m2b_trace.so mxfp4_*/*.so >"$r/native.sha256"
fresh() { python -c 'import secrets; print(secrets.randbits(31))'; }
run() {
    local mode=$1
    local output="$r/$mode.json"
    case "$mode" in
        reference|resident|offload|spec|audit|probe|probe-offload)
            local opts=()
            if [[ $mode == probe* ]]; then export ZE_ENABLE_TRACING_LAYER=1; fi
            if [[ $mode == probe* || $mode == audit ]]; then opts=(--seed "$(fresh)"); fi
            python -u -m verifier.m4_eval_verifier "$model" "$mode" --reference "$r/reference.json" \
                --logits "${M4_LOGITS:-$r/reference.bin}" --output "$output" "${opts[@]}" ;;
        math-reference|math-resident|math-offload)
            if [[ $mode == math-reference ]]; then
                echo "${M4_MATH_SEED:-$(fresh)}" > "$r/math.seed"
            fi
            python -u -m scripts.m4_math "$model" "${mode#math-}" --seed "$(cat "$r/math.seed")" --output "$output" ;;
        parity|parity-offload)
            local opts=()
            if [[ $mode == parity-offload ]]; then opts=(--offload); fi
            ZE_ENABLE_TRACING_LAYER=1 python -u -m verifier.m3_model_verifier "$model" --seed "$(fresh)" \
                --output "$output" "${opts[@]}" ;;
        tests)
            python -B verifier/m4_tasks.py --self-test
            python -m pytest -qs tests/test_speculate.py tests/test_infer.py tests/test_moe.py tests/test_offload.py ;;
        bandwidth)
            python -u -m scripts.m4_bandwidth "$model" "$r/spec.json" --output "$output" ;;
        live)
            python -u -m scripts.m4_live "$model" "$r/spec.json" --output "$output" ;;
        demo)
            python -u -m mxfp4_infer.demo --model "$model" --output "$output" ;;
        *) echo "Unknown M4 gate $mode"; exit 2 ;;
    esac
}
for mode in "$@"; do
    echo "$mode"
    echo FAIL > "$r/$mode.status"
    verify >> "$r/preflight.log"
    sha256sum -c "$r/native.sha256" >> "$r/preflight.log"
    idle | tee -a "$r/preflight.log"
    (run "$mode") > "$r/$mode.log" 2>&1
    verify >> "$r/preflight.log"
    sha256sum -c "$r/native.sha256" >> "$r/preflight.log"
    echo PASS | tee "$r/$mode.status"
done
