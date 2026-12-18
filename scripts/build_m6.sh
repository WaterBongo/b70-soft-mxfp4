#!/usr/bin/env bash
# Separate translation units keep the Xe2 AOT dump and host identity auditable.
set -eo pipefail
cd "$(dirname "$0")/.."
source env.sh
export PYTHONDONTWRITEBYTECODE=1
sha256sum -c --quiet verifier/M6_VERIFIER.sha256
out=build/m6
mkdir -p "$out"
flags=(-std=c++20 -O3 -ffp-contract=off -fPIC -fsycl -fsycl-targets=spir64_gen)
ext="mxfp4_infer/dsv41/_engine$(python -m pybind11 --extension-suffix)"
includes=($(python -m pybind11 --includes))
compile() {
  local src=csrc/dsv41_$1.cpp target=$out/$1.o
  if [[ "$src" -nt "$target" || scripts/build_m6.sh -nt "$target" || csrc/dpas.hpp -nt "$target" || -n $(find csrc -name 'dsv41*.hpp' -newer "$target" -print -quit 2>/dev/null) ]]; then
    local extra=()
    if [[ $1 == blocks || $1 == attn || $1 == moe ]];then extra=(-fno-fast-math -ffp-contract=off -foffload-fp32-prec-div -foffload-fp32-prec-sqrt);fi
    icpx "${flags[@]}" "${includes[@]}" "${extra[@]}" -c "$src" -o "$target.new"
    mv "$target.new" "$target"
  fi
}
if [[ $# -gt 0 ]];then
    for unit in "$@";do compile "$unit";done
    exit 0
fi
pids=()
for unit in linear blocks moe attn store engine;do
    compile "$unit" &
    pids+=("$!")
done
g++ -std=c++20 -O3 -fPIC -ffp-contract=off -fopenmp -march=native -c csrc/dsv41_cpu.cc -o "$out/cpu.o"
g++ -O2 -std=c++20 -shared -fPIC verifier/m2b_trace.cpp -lze_loader -o "$out/trace.so"
for pid in "${pids[@]}";do wait "$pid";done
export IGC_ShaderDumpEnable=1 IGC_DumpToCustomDir="$(mktemp -d "$PWD/$out/igc.XXXXXXXX")"
icpx "${flags[@]}" -shared -Xs "-device bmg_g31 -options -cl-fp32-correctly-rounded-divide-sqrt" "$out"/{linear,blocks,moe,attn,store,engine,cpu}.o -lze_loader -lgomp -pthread -o "$ext.new"
mv "$ext.new" "$ext"
echo "$IGC_DumpToCustomDir" > "$out/igc_path"
python scripts/m6_zeinfo.py "$IGC_DumpToCustomDir" "$IGC_DumpToCustomDir.inventory"
echo "$IGC_DumpToCustomDir.inventory" > "$out/dump_path"
sha256sum "$ext" "$out/trace.so" mxfp4_infer/dsv41/*.py > "$out/binaries.digest"
