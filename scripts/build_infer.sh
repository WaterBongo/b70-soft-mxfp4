#!/usr/bin/env bash
set -eo pipefail
cd "$(dirname "$0")/.."
source "$HOME/b70-mxfp4/env.sh"
set -u
target=build/infer
mkdir -p "$target"
export IGC_ShaderDumpEnable=1
export IGC_DumpToCustomDir="$(mktemp -d "$PWD/$target/igc.XXXXXXXX")"
echo "$IGC_DumpToCustomDir" > "$target/dump_path"
icpx -std=c++20 -O3 -ffp-contract=off -fPIC -shared -fsycl -fsycl-targets=spir64_gen \
    $(python -m pybind11 --includes) -Xs "-device bmg_g31" mxfp4_infer/fused.cpp \
    -o "mxfp4_infer/_fused$(python -m pybind11 --extension-suffix)"
