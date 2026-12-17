#!/usr/bin/env bash
set -eo pipefail
cd "$(dirname "$0")/.."
source "$HOME/b70-mxfp4/env.sh"
set -u
target=build/mxfp8
mkdir -p "$target"
export IGC_ShaderDumpEnable=1
export IGC_DumpToCustomDir="$(mktemp -d "$PWD/$target/igc.XXXXXXXX")"
echo "$IGC_DumpToCustomDir" > "$target/dump_path"
flags=(-std=c++20 -O3 -ffp-contract=off -fPIC -fsycl)
icpx "${flags[@]}" -fsycl-host-only $(python -m pybind11 --includes) \
    -c csrc/mxfp8_binding.cpp -o "$target/binding.o"
icpx "${flags[@]}" -fsycl-targets=spir64_gen -shared -Xs "-device bmg_g31" \
    "$target/binding.o" csrc/mxfp8.cpp \
    -o "mxfp4_infer/_mxfp8$(python -m pybind11 --extension-suffix)"
