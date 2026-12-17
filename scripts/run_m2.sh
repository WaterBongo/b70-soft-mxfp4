#!/usr/bin/env bash
# Run from main. Each measurement has a preflight, gate, probes and postflight.
set -eo pipefail
cd "$(dirname "$0")/.."
root=$PWD
source ./env.sh
set -u
source scripts/idle.sh
[[ $(git branch --show-current) == main ]]
exec 9>/tmp/b70-mxfp4-gpu.lock
flock 9
export PYTHONDONTWRITEBYTECODE=1 ZE_ENABLE_TRACING_LAYER=1
unset PYTHONPATH PYTHONOPTIMIZE ONEDNN_VERBOSE MKL_VERBOSE MXFP4_MOE_BACKEND
lock=a1669a25c034e7b81e0874e8cf4a9dadcb01b976
verify() (
    cd "$1" || exit 1
    if [[ "$1" == "$root" ]]; then
        lock=3692b63bac1c68becc6221aec015f62c3473a45b
        sha256sum -c verifier/M4_VERIFIER.sha256 || exit 1
        sha256sum -c verifier/M3_VERIFIER.sha256 || exit 1
        sha256sum -c verifier/M2B_VERIFIER.sha256 || exit 1
    fi
    sha256sum -c verifier/VERIFIER.sha256 &&
    sha256sum -c verifier/M2_VERIFIER.sha256 &&
    git merge-base --is-ancestor "$lock" HEAD &&
    git diff --exit-code --quiet "$lock" -- verifier/ &&
    test -z "$(git log --format=%H "$lock"..HEAD -- verifier/)" &&
    test -z "$(git status --porcelain --untracked-files=all -- verifier/)" &&
    test -z "$(git ls-files --others --ignored --exclude-standard -- verifier/ | grep -vE '^verifier/__pycache__/[^/]+[.]pyc$')"
)
verify "$root" || exit 1
names=(onemkl_bf16 torch_bf16 moe-tilemap moe-persistent moe-fused-swiglu moe-bucketed)
mode=score
opts=()
case "${1:-}" in
 --vendors) names=(onemkl_bf16 torch_bf16) ;;
 --contenders) names=("${names[@]:2}") ;;
 --audit|--main-audit|--main-score|--one)
   names=("${2:?strategy name}")
   case "$1" in
     --audit|--main-audit)
        mode=audit
        opts=(--audit --seed "$(python -c 'import secrets; print(secrets.randbits(31))')");;
   esac ;;
 "") ;;
 *) exit 2 ;;
esac
round="benchmarks/m2_results/$mode-$(date -u +%Y%m%dT%H%M%SZ)"
mkdir -p build benchmarks/m2_results
mkdir "$round"
echo "$round"
icpx -fPIC -O2 -shared scripts/spills.cpp -lze_loader -o build/spills.so
fail=0
for name in "${names[@]}"; do
    tree=$root
    case "$name" in
        onemkl_bf16|torch_bf16) ;;
        moe-tilemap|moe-persistent|moe-fused-swiglu|moe-bucketed)
            [[ ${1:-} == --main-* ]] || tree="$HOME/b70-mxfp4-wt/$name" ;;
        *) exit 2 ;;
    esac
    dir=$round/$name
    mkdir "$dir"
    echo "=== $name ==="
    git -C "$tree" rev-parse HEAD > "$dir/commit.txt"
    if ! verify "$tree" > "$dir/preflight.log"; then
        echo DISQUALIFIED | tee "$dir/status.txt"
        fail=1
        continue
    fi
    echo FAIL > "$dir/status.txt"
    set +e
    (
        set -e
        [[ -z $(git -C "$tree" status --porcelain -- csrc scripts/build_moe.sh mxfp4_moe) ]]
        if [[ $name == moe-* ]]; then
            "$tree/scripts/build_moe.sh" > "$dir/build.log" 2>&1
            dump=$(cat "$tree/build/moe/dump_path")
            grep -hE '^//\.(kernel|thread_config|instCount)' "$dump"/*.asm > "$dir/isa.txt"
            grep -h 'grf_count:' "$dump"/*.zeinfo | awk '{print $2}' | sort -un > "$dir/grf.txt"
            [[ $(cat "$dir/grf.txt") == 128 ]]
        fi
        verify "$root" >> "$dir/preflight.log"
        verify "$tree" >> "$dir/preflight.log"
        idle | tee -a "$dir/preflight.log"
        if [[ $tree == "$root" && $name == moe-bucketed ]]; then
            export MXFP4_MOE_BACKEND=bucketed
        fi
        python -u verifier/m2_moe_verifier.py "$name" "$tree" "$dir/results.json" "${opts[@]}" > "$dir/gates.log" 2>&1
        [[ $(git -C "$tree" rev-parse HEAD) == "$(cat "$dir/commit.txt")" ]]
        [[ -z $(git -C "$tree" status --porcelain -- csrc scripts/build_moe.sh mxfp4_moe) ]]
    )
    rc=$?
    set -e
    if ! verify "$tree" >> "$dir/preflight.log" || ! verify "$root" >> "$dir/preflight.log"; then
        echo DISQUALIFIED | tee "$dir/status.txt"
        fail=1
    elif (( rc )); then
        echo "FAIL see $dir" >&2
        fail=1
    else
        echo PASS | tee "$dir/status.txt"
    fi
done
if [[ $mode == score && -f scripts/m2_scoreboard.py ]]; then
    python scripts/m2_scoreboard.py "$round" > "$round/scoreboard.md"
    if (( ${#names[@]} >= 4 )); then cp "$round/scoreboard.md" benchmarks/m2_scoreboard.md; fi
fi
exit "$fail"
