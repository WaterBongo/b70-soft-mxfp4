#!/usr/bin/env bash
# Balanced repeats of the entire M1 score to expose run-to-run variance.
# Run from the candidate root. Supply the verified M5 checkout, the
# candidate's run_isa.sh evidence directory and a new output directory.
set -eo pipefail
source ./env.sh
source scripts/idle.sh
set -u
m5=$(realpath "$1")
isa=$PWD
evidence=$(realpath "$2")
out=$(realpath -m "$3")
mkdir "$out"
unset PYTHONPATH PYTHONOPTIMIZE ZE_ENABLE_TRACING_LAYER ONEDNN_VERBOSE MKL_VERBOSE
export OMP_NUM_THREADS=4 PYTHONDONTWRITEBYTECODE=1
check() {
    test "$(git rev-parse HEAD)" = "$1"
    git diff --quiet 433dc17650839d3630dbb0c7565f2932d3e2a1ba -- verifier/ scripts/score.py
    test -z "$(git status --porcelain --untracked-files=all -- verifier/ mxfp4_* csrc scripts tests)"
    for f in verifier/*VERIFIER.sha256 scripts/*.sha256 "$2/native.sha256"; do
        sha256sum --quiet -c "$f"
    done
}
exec 9>/tmp/b70-mxfp4-gpu.lock
flock 9
for i in {1..6}; do
    order=(m5 isa)
    if ((i % 2 == 0)); then order=(isa m5); fi
    seed=$(python -c 'import secrets;print(secrets.randbits(31))')
    for tag in "${order[@]}"; do
        cd "${!tag}"
        commit=$(cat "$evidence/commit.txt")
        hashes=$evidence
        if [[ $tag == m5 ]]; then
            commit=433dc17650839d3630dbb0c7565f2932d3e2a1ba
            hashes=benchmarks/m5_results
        fi
        check "$commit" "$hashes"
        echo "Pair $i $tag $commit seed=$seed"
        idle
        python -u scripts/score.py "$PWD" combined score "$out/$i-$tag.json" --seed "$seed" >"$out/$i-$tag.log" 2>&1
        check "$commit" "$hashes"
    done
done
echo PASS
