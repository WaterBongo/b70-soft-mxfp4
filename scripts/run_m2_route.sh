#!/usr/bin/env bash
# Validate the public dispatcher after both individual kernels pass the tournament.
set -eo pipefail
cd "$(dirname "$0")/.."
source ./env.sh
source scripts/idle.sh
set -u
export PYTHONDONTWRITEBYTECODE=1 ZE_ENABLE_TRACING_LAYER=1
unset PYTHONPATH PYTHONOPTIMIZE MXFP4_MOE_BACKEND ONEDNN_VERBOSE MKL_VERBOSE
exec 9>/tmp/b70-mxfp4-gpu.lock
flock 9
verify() {
    local lock=3692b63bac1c68becc6221aec015f62c3473a45b
    sha256sum -c verifier/M4_VERIFIER.sha256
    sha256sum -c verifier/M3_VERIFIER.sha256
    sha256sum -c verifier/M2B_VERIFIER.sha256
    sha256sum -c verifier/VERIFIER.sha256
    sha256sum -c verifier/M2_VERIFIER.sha256
    git diff --exit-code --quiet "$lock" -- verifier/
    test -z "$(git status --porcelain --untracked-files=all -- verifier/ csrc mxfp4_moe)"
    test -z "$(git log --format=%H "$lock"..HEAD -- verifier/)"
}
verify
dir="benchmarks/m2_results/route-$(date -u +%Y%m%dT%H%M%SZ)"
echo "$dir"
mkdir -p "$dir" build
git rev-parse HEAD > "$dir/commit.txt"
echo FAIL > "$dir/status.txt"
icpx -fPIC -O2 -shared scripts/spills.cpp -lze_loader -o build/spills.so
scripts/build_moe.sh > "$dir/build.log" 2>&1
dump=$(cat build/moe/dump_path)
grep -h 'grf_count:' "$dump"/*.zeinfo | awk '{print $2}' | sort -un > "$dir/grf.txt"
[[ $(cat "$dir/grf.txt") == 128 ]]
grep -hE '^//\.(kernel|thread_config|instCount)' "$dump"/*.asm > "$dir/isa.txt"
verify >> "$dir/preflight.log"
idle | tee -a "$dir/preflight.log"
seed=$(python -c 'import secrets; print(secrets.randbits(31))')
python -u scripts/check_m2_route.py "$dir/audit.json" --audit --seed "$seed" > "$dir/audit.log" 2>&1
verify >> "$dir/preflight.log"
idle | tee -a "$dir/preflight.log"
python -u scripts/check_m2_route.py "$dir/results.json" > "$dir/gates.log" 2>&1
verify >> "$dir/preflight.log"
test "$(git rev-parse HEAD)" = "$(cat "$dir/commit.txt")"
echo PASS | tee "$dir/status.txt"
