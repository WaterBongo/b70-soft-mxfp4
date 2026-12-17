#!/usr/bin/env bash
# Run after build_dynamic.sh and build_mxfp8.sh in the same checkout.
set -eo pipefail
cd "$(dirname "$0")/.."
source "$HOME/b70-mxfp4/env.sh"
set -u
target=build/native
mkdir -p "$target"
export IGC_ShaderDumpEnable=1
export IGC_DumpToCustomDir="$(mktemp -d "$PWD/$target/igc.XXXXXXXX")"
echo "$IGC_DumpToCustomDir" > "$target/dump_path"
suffix=$(python -m pybind11 --extension-suffix)
flags=(-std=c++20 -O3 -ffp-contract=off -fPIC -fsycl -fsycl-targets=spir64_gen)
for unit in native native_head gqa; do
    icpx "${flags[@]}" $(python -m pybind11 --includes) -c "csrc/$unit.cpp" -o "$target/$unit.o"
done
# Link the same shared objects used during prefill to avoid a second copy
# of the MXFP8 and dynamic MoE kernels or a changed FP contraction policy.
icpx "${flags[@]}" -shared -Xs "-device bmg_g31" "$target"/{native,native_head,gqa}.o \
    -Lmxfp4_infer -l:"_mxfp8$suffix" -Lmxfp4_dynamic -l:"_dynamic$suffix" \
    -Wl,-rpath,'$ORIGIN:$ORIGIN/../mxfp4_dynamic' -o "mxfp4_infer/_native$suffix"
