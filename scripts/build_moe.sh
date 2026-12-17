#!/usr/bin/env bash
set -eo pipefail
cd "$(dirname "$0")/.."
source "$HOME/b70-mxfp4/env.sh"
set -u
target=build/moe
mkdir -p "$target"
export IGC_ShaderDumpEnable=1
export IGC_DumpToCustomDir="$(mktemp -d "$PWD/$target/igc.XXXXXXXX")"
echo "$IGC_DumpToCustomDir" > "$target/dump_path"
flags=(-std=c++20 -O3 -fPIC -fsycl -fsycl-targets=spir64_gen)
icpx -std=c++20 -O3 -fPIC -fsycl -fsycl-host-only $(python -m pybind11 --includes) \
    -c csrc/moe_binding.cpp -o "$target/binding.o"
icpx "${flags[@]}" -c csrc/moe.cpp -o "$target/kernel.o"
icpx "${flags[@]}" -c csrc/moe_bucketed.cpp -o "$target/bucketed.o"
icpx "${flags[@]}" -shared -Xs "-device bmg_g31" "$target/binding.o" "$target/kernel.o" "$target/bucketed.o" \
    -o "mxfp4_moe/_native$(python -m pybind11 --extension-suffix)"
