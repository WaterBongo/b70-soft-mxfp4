#!/usr/bin/env bash
# Full clean-candidate checks on a prepared B70. Set M4_LOGITS as for run_m5.sh.
set -eo pipefail
cd "$(dirname "$0")/.."
source ./env.sh
source scripts/idle.sh
set -u
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=4 HF_HUB_OFFLINE=1
unset PYTHONPATH PYTHONOPTIMIZE ZE_ENABLE_TRACING_LAYER MXFP4_MOE_BACKEND ONEDNN_VERBOSE MKL_VERBOSE
export M5_OUTPUT=${M5_OUTPUT:-"$PWD/build/isa-$(date -u +%Y%m%dT%H%M%SZ)"}
out=$M5_OUTPUT
base=433dc17650839d3630dbb0c7565f2932d3e2a1ba
commit=$(git rev-parse HEAD)
mkdir -p build/m5
mkdir "$out"
echo "Candidate $commit, results $out"
verify() {
    test "$(git rev-parse HEAD)" = "$commit"
    git merge-base --is-ancestor "$base" HEAD
    test -z "$(git log --format=%H "$base"..HEAD -- verifier/)"
    git diff --quiet "$base" -- verifier/ scripts/*.sha256 scripts/{score.py,run_m5.sh,check_m5_results.py}
    test -z "$(git status --porcelain --untracked-files=all -- verifier/ mxfp4_* csrc scripts tests)"
    for f in verifier/*VERIFIER.sha256 scripts/*.sha256; do sha256sum -c --quiet "$f"; done
    if [[ -f "$out/native.sha256" ]]; then sha256sum -c --quiet "$out/native.sha256"; fi
}
verify
icpx -fPIC -O2 -shared scripts/spills.cpp -lze_loader -o build/spills.so
# The build scripts enable shader dumps and create a new IGC directory per link.
pids=()
for op in decode prefill int8; do
    scripts/build_kernel.sh "$op" >"$out/$op-build.log" 2>&1 &
    pids+=("$!")
done
scripts/build_moe.sh >"$out/moe-build.log" 2>&1 &
pids+=("$!")
scripts/build_m5.sh
for pid in "${pids[@]}"; do wait "$pid"; done
sha256sum build/m2b_trace.so mxfp4_*/*.so >"$out/native.sha256"
sha256sum build/spills.so >"$out/spills.sha256"
printf '%s\n' "$commit" >"$out/commit.txt"
for op in decode prefill int8 moe dynamic infer mxfp8 native; do
    dump=$(cat "build/$op/dump_path")
    grf=$(awk '/grf_count:/{print $2}' "$dump"/*.zeinfo | sort -u)
    test "$grf" = 128 || { echo "$op GRFs $grf"; exit 1; }
    if [[ ! -s "$out/$op-igc.log" ]]; then
        grep -hE '(^  - name:|grf_count|simd_size|spill|scratch)' "$dump"/*.zeinfo >"$out/$op-igc.log"
    fi
done
verify
fresh_seed() { python -c 'import secrets;print(secrets.randbits(31))'; }
for mode in score audit; do (
    exec 9>/tmp/b70-mxfp4-gpu.lock
    flock 9
    verify
    sha256sum -c --quiet "$out/spills.sha256"
    idle | tee -a "$out/dense-idle.log"
    echo "$(date -u) M1 + M2 $mode"
    python -u scripts/score.py "$PWD" combined "$mode" "$out/m1.json" --seed "$(fresh_seed)" >"$out/m1-$mode.log" 2>&1
    export ZE_ENABLE_TRACING_LAYER=1
    opts=()
    if [[ $mode == score ]]; then
        python -u scripts/score.py "$PWD" combined trace /dev/null 2>"$out/m1.trace"
        awk '/^probe /{if (n && seen!=1) exit 1; n++; seen=0}
             /^ZE_METADATA /{if ($2!="spill=0") exit 1; seen++}
             END{if (n!=29 || seen!=1) exit 1}' "$out/m1.trace"
    fi
    for kind in fused bucketed; do
        name=moe-bucketed
        if [[ $kind == fused ]]; then name=moe-fused-swiglu; fi
        if [[ $mode == audit ]]; then opts=(--audit --seed "$(fresh_seed)"); fi
        log="$out/m2-$kind-$mode"
        verify
        idle | tee -a "$out/dense-idle.log"
        MXFP4_MOE_BACKEND=$kind python -u verifier/m2_moe_verifier.py "$name" "$PWD" "$log.json" "${opts[@]}" >"$log.log" 2>&1
        tail -1 "$log.log"
    done
    verify
    sha256sum -c --quiet "$out/spills.sha256"
    echo PASS >"$out/dense-$mode.status"
); done
scripts/run_m5.sh trace audit prefill serial batches tests b1 code b8 b16 traffic
# The prior M4 control and the additional EOS measurements use M5's original artifacts.
cp -R benchmarks/m5_results/baseline "$out/"
cp benchmarks/m5_results/experiments/{live.py,probe-live.sh,live.sha256,endings.py,probe-ending.sh,ending.sha256} build/m5/
bash build/m5/probe-ending.sh "$out"
bash build/m5/probe-live.sh "$out"
verify
python scripts/check_m5_results.py "$out" | tee "$out/check.log"
