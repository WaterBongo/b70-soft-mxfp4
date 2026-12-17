#!/usr/bin/env bash
# Always run from the main checkout. This lock also excludes M1 / M2-A runs.
set -eo pipefail
cd "$(dirname "$0")/.."
root=$PWD
source ./env.sh
set -u
source scripts/idle.sh
test "$(git branch --show-current)" = main
exec 9>/tmp/b70-mxfp4-gpu.lock
flock 9
export PYTHONDONTWRITEBYTECODE=1 ZE_ENABLE_TRACING_LAYER=1
unset PYTHONPATH PYTHONOPTIMIZE ONEDNN_VERBOSE MKL_VERBOSE MXFP4_MOE_BACKEND
lock=898039a643b854447b0e520fcc87426ae1d62d44
verify() (
    cd "$1" || exit 1
    if [[ "$1" == "$root" ]]; then
        lock=3692b63bac1c68becc6221aec015f62c3473a45b
        sha256sum -c verifier/M4_VERIFIER.sha256 || exit 1
        sha256sum -c verifier/M3_VERIFIER.sha256 || exit 1
    fi
    sha256sum -c verifier/VERIFIER.sha256 &&
    sha256sum -c verifier/M2_VERIFIER.sha256 &&
    sha256sum -c verifier/M2B_VERIFIER.sha256 &&
    git merge-base --is-ancestor "$lock" HEAD &&
    git diff --quiet "$lock" -- verifier/ &&
    test -z "$(git log --format=%H "$lock"..HEAD -- verifier/)" &&
    test -z "$(git status --porcelain --untracked-files=all -- verifier/)" &&
    test -z "$(git ls-files --others --ignored --exclude-standard -- verifier/ | grep -vE '^verifier/__pycache__/[^/]+[.]pyc$')"
)
verify "$root" || exit 1
mode=score
merged=0
opts=()
case "${1:-}" in
  --audit|--main-audit)
    if [[ $1 == --main-audit ]]; then merged=1; fi
    mode=audit
    opts=(--audit --seed "$(python -c 'import secrets; print(secrets.randbits(31))')")
    shift ;;
  --main) merged=1; shift ;;
esac
full=0
if (( $# == 0 )); then
    (( merged == 0 )) || exit 2
    full=1
    set -- pcie route-host route-direct route-device offload-serial offload-double \
        offload-lru offload-hot offload-copy offload-dma offload-ahead offload-pipeline offload-meta
fi
if (( merged )); then mode=merged-$mode; fi
round=benchmarks/m2b_results/$mode-$(date -u +%Y%m%dT%H%M%SZ)
mkdir -p benchmarks/m2b_results build
mkdir "$round"
echo "$round"
icpx -fPIC -O2 -shared verifier/m2b_trace.cpp -lze_loader -o build/m2b_trace.so
fail=0
for name in "$@"; do
    tree=$root
    case "$name" in
        pcie|route-host) ;;
        route-direct|route-device|offload-serial|offload-double|offload-lru|offload-hot|offload-copy|offload-dma|offload-ahead|offload-pipeline|offload-meta)
            if (( ! merged )); then tree="$HOME/b70-mxfp4-wt/$name"; fi ;;
        *) echo "Unknown contender" >&2; exit 2 ;;
    esac
    if (( merged )) && [[ $name != route-device && $name != offload-meta && $name != route-host && $name != pcie ]]; then
        echo "The merged implementation does not contain $name" >&2
        exit 2
    fi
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
        paths=(csrc scripts/build_offload.sh scripts/build_dynamic.sh mxfp4_dynamic mxfp4_offload mxfp4_moe mxfp4_xpu)
        [[ -z $(git -C "$tree" status --porcelain -- "${paths[@]}") ]]
        policy=$name
        case $name in
            offload-copy|offload-ahead|offload-pipeline|offload-meta) policy=offload-lru ;;
            offload-dma) policy=offload-hot ;;
        esac
        echo "strategy=$name policy=$policy" >> "$dir/preflight.log"
        if [[ $name == offload-* && -f "$tree/scripts/build_offload.sh" ]]; then
            "$tree/scripts/build_offload.sh" > "$dir/build.log" 2>&1
        fi
        if [[ ( $name == route-* || $name == offload-ahead || $name == offload-pipeline || $name == offload-meta ) && $name != route-host && -f "$tree/scripts/build_dynamic.sh" ]]; then
            "$tree/scripts/build_dynamic.sh" >> "$dir/build.log" 2>&1
            dump=$(cat "$tree/build/dynamic/dump_path")
            grep -h 'grf_count:' "$dump"/*.zeinfo | awk '{print $2}' | sort -un > "$dir/grf.txt"
            grep -hE '^//\.(kernel|thread_config|instCount)' "$dump"/*.asm > "$dir/isa.txt"
        fi
        verify "$root" >> "$dir/preflight.log"
        verify "$tree" >> "$dir/preflight.log"
        idle | tee -a "$dir/preflight.log"
        if [[ $name == pcie ]]; then
            python -u verifier/m2b_pcie.py --output "$dir/results.json" --pageable > "$dir/gates.log" 2>&1
        else
            python -u verifier/m2b_offload.py "$policy" "$tree" "$dir/results.json" "${opts[@]}" > "$dir/gates.log" 2>&1
        fi
        [[ $(git -C "$tree" rev-parse HEAD) == "$(cat "$dir/commit.txt")" ]]
        [[ -z $(git -C "$tree" status --porcelain -- "${paths[@]}") ]]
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
if [[ $mode == score && $full == 1 && $fail == 0 ]]; then
    python scripts/m2b_scoreboard.py "$round" > "$round/scoreboard.md"
    cp "$round/scoreboard.md" benchmarks/m2b_scoreboard.md
fi
exit "$fail"
