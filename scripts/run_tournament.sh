#!/usr/bin/env bash
# Always invoke from the main checkout. Run all contenders, or --combined
# after merging, or --audit NAME for an untimed fresh-seed verification.
set -eo pipefail
root=$(cd "$(dirname "$0")/.." && pwd)
cd "$root"
[[ $(git branch --show-current) == main ]] || { echo 'Use main' >&2; exit 1; }
source "$root/env.sh"
set -u
exec 9>/tmp/b70-mxfp4-gpu.lock
flock 9
export PYTHONDONTWRITEBYTECODE=1
unset PYTHONOPTIMIZE PYTHONPATH ZE_ENABLE_TRACING_LAYER ONEDNN_VERBOSE MKL_VERBOSE
# Pin the committed manifest, too. Regenerating a matching hash in a contender
# cannot make a modified verifier eligible.
lock_commit=3c6aef3cc84a8b0bd4f90a94b1e42d2ad5b00835
verify_tree() (
    cd "$1" || exit 1
    local expected="$lock_commit"
    if [[ "$1" = "$root" ]]; then
        expected=3692b63bac1c68becc6221aec015f62c3473a45b
        sha256sum -c verifier/M4_VERIFIER.sha256 || exit 1
        sha256sum -c verifier/M3_VERIFIER.sha256 || exit 1
        sha256sum -c verifier/M2B_VERIFIER.sha256 || exit 1
        sha256sum -c verifier/M2_VERIFIER.sha256 || exit 1
    fi
    sha256sum -c verifier/VERIFIER.sha256 &&
    git diff --exit-code --quiet "$expected" -- verifier/ &&
    test -z "$(git status --porcelain --untracked-files=all -- verifier/)" &&
    test -z "$(git log --format=%H "$expected"..HEAD -- verifier/)" &&
    test -z "$(git ls-files --others --ignored --exclude-standard -- verifier/ | grep -vE '^verifier/__pycache__/[^/]+[.]pyc$')"
)
verify_tree "$root" || { echo 'Main verifier diverged' >&2; exit 1; }
source "$root/scripts/idle.sh"
mode=score
names=(decode-esimd decode-triton prefill-w4a8 prefill-w4a16)
case "${1:-}" in
    --audit) names=("${2:?worktree name required}"); mode=audit ;;
    --combined) names=(combined) ;;
    "") ;;
    *) echo "usage: $0 [--combined | --audit NAME]" >&2; exit 2 ;;
esac
stamp=$(date -u +%Y%m%dT%H%M%SZ)
round="benchmarks/results/${mode}-$stamp"
mkdir -p build
mkdir "$round"
echo "$round"
icpx -fPIC -O2 -shared scripts/spills.cpp -lze_loader -o build/spills.so
failures=0
for name in "${names[@]}"; do
    tree="$HOME/b70-mxfp4-wt/$name"
    case "$name" in
        decode-esimd) op=decode; builds=(decode) ;;
        decode-triton) op=decode; builds=() ;;
        prefill-w4a16) op=prefill; builds=(prefill) ;;
        prefill-w4a8) op=int8; builds=(int8) ;;
        combined) op=combined; tree="$root"; builds=(decode prefill int8) ;;
        *) exit 2 ;;
    esac
    dir=$round/$name
    mkdir "$dir"
    echo "=== $name ==="
    git -C "$tree" rev-parse HEAD > "$dir/commit.txt"
    if ! verify_tree "$tree"; then
        echo DISQUALIFIED | tee "$dir/status.txt"
        failures=1
        continue
    fi
    echo FAIL > "$dir/status.txt"
    # Source and compiled artifacts must correspond to the recorded commit.
    if [[ -n $(git -C "$tree" status --porcelain -- csrc mxfp4_xpu scripts/build_kernel.sh) ]]; then
        echo 'Uncommitted kernel sources' >&2
        failures=1
        continue
    fi
    # Use a subshell so the next contender still runs after a failed build or gate.
    set +e
    (
        set -e
        if (( ${#builds[@]} )); then
            for kernel in "${builds[@]}"; do
                "$tree/scripts/build_kernel.sh" "$kernel" >> "$dir/build.log" 2>&1
                dump=$(cat "$tree/build/$kernel/dump_path")
                grep -h 'grf_count:' "$dump"/*.zeinfo | awk '{print $2}' >> "$dir/grf.raw"
                grep -hE '^//\.(kernel|thread_config|instCount)' "$dump"/*.asm >> "$dir/isa.txt"
            done
            sort -un "$dir/grf.raw" | paste -sd, > "$dir/grf.txt"
            rm "$dir/grf.raw"
        else
            echo '256 (requested)' > "$dir/grf.txt"
        fi
        seed=$(python -c 'import secrets; print(secrets.randbits(32))')
        verify_tree "$tree" | tee "$dir/preflight.log"
        idle | tee -a "$dir/preflight.log"
        python -u scripts/score.py "$tree" "$op" "$mode" "$dir/scores.json" --seed "$seed" 2>&1 | tee "$dir/gates.log"
        if [[ $mode == audit && $name == combined ]]; then
            # Check all outputs of the same inputs as the integrated timings,
            # then new random data. Preserve both logs even when one fails.
            audit_rc=0
            python -u scripts/check_full_outputs.py --benchmark-inputs > "$dir/bench.log" 2>&1 || audit_rc=1
            python -u scripts/check_full_outputs.py --seed "$seed" > "$dir/fresh.log" 2>&1 || audit_rc=1
            if (( audit_rc )); then
                echo "Full-output failure. See $dir/bench.log and $dir/fresh.log" >&2
                exit 1
            fi
        fi
        if [[ $mode == score ]]; then
            ZE_ENABLE_TRACING_LAYER=1 python -u scripts/score.py "$tree" "$op" trace /dev/null 2> "$dir/spill.log"
            # Each probe must have exactly one recorded kernel launch.
            awk '/^probe /{if (n && seen!=1) exit 1; n++; seen=0} /^ZE_METADATA spill=/{seen++} END{if (!n || seen!=1) exit 1}' "$dir/spill.log"
        fi
        [[ -z $(git -C "$tree" status --porcelain -- csrc mxfp4_xpu scripts/build_kernel.sh) ]]
        [[ $(git -C "$tree" rev-parse HEAD) == "$(cat "$dir/commit.txt")" ]]
    )
    rc=$?
    set -e
    if ! verify_tree "$tree"; then
        echo DISQUALIFIED | tee "$dir/status.txt"
        failures=1
    elif (( rc )); then
        echo "FAIL, see $dir" >&2
        failures=1
    else
        echo PASS | tee "$dir/status.txt"
    fi
done
if [[ $mode == score ]]; then
    python scripts/scoreboard.py "$round" > "$round/scoreboard.md"
    if [[ ${names[0]} == combined ]]; then
        cp "$round/scoreboard.md" benchmarks/m1_combined.md
    else
        cp "$round/scoreboard.md" benchmarks/m1_scoreboard.md
    fi
fi
exit "$failures"
