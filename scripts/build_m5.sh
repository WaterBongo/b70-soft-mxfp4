#!/usr/bin/env bash
# M5 adds three native translation units to a prepared M4 installation.
set -eo pipefail
cd "$(dirname "$0")/.."
source ./env.sh
set -u
for f in verifier/*VERIFIER.sha256 scripts/M4_*.sha256; do sha256sum -c --quiet "$f"; done
out=${M5_OUTPUT:-"$PWD/build/m5/build"}
mkdir -p "$out"
icpx -fPIC -O2 -shared verifier/m2b_trace.cpp -lze_loader -o build/m2b_trace.so
for component in dynamic infer mxfp8 native; do
    echo "Building $component"
    "scripts/build_$component.sh" >"$out/$component-build.log" 2>&1
    dump=$(cat "build/$component/dump_path")
    grep -hE '(^  - name:|grf_count|simd_size|spill|scratch)' "$dump"/*.zeinfo >"$out/$component-igc.log"
    awk '/grf_count:/ {n++; if ($2 != 128) bad++} END {exit !n || bad}' "$out/$component-igc.log"
done
