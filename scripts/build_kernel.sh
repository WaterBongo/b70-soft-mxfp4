#!/usr/bin/env bash
set -eo pipefail
cd "$(dirname "$0")/.."
source "$HOME/b70-mxfp4/env.sh"
set -u
op=${1:?specify decode, prefill or int8}
defs=()
case "$op" in
    decode|prefill) ;;
    int8) defs+=(-DW4A8) ;;
    *) exit 2 ;;
esac
target=build/$op
torch_dir="$VIRTUAL_ENV/lib/python3.12/site-packages/torch"
mkdir -p "$target"
# A fresh IGC directory ties the resource report to this exact compilation.
export IGC_ShaderDumpEnable=1
export IGC_DumpToCustomDir="$(mktemp -d "$PWD/$target/igc.XXXXXXXX")"
echo "$IGC_DumpToCustomDir" > "$target/dump_path"
flags=(-std=c++20 -O3 -fPIC -fsycl -fsycl-targets=spir64_gen)
icpx -std=c++20 -O3 -fPIC -fsycl -fsycl-host-only -I"$torch_dir/include" \
    $(python -m pybind11 --includes) -DMXFP4_ENTRYPOINT="$op" -DMODULE_NAME="_$op" "${defs[@]}" \
    -c csrc/binding.cpp -o "$target/binding.o"
icpx "${flags[@]}" -c "csrc/$op.cpp" -o "$target/kernel.o"
icpx "${flags[@]}" -shared -Xs "-device bmg_g31 -options -ze-opt-large-register-file" \
    "$target/binding.o" "$target/kernel.o" -L"$torch_dir/lib" \
    -ltorch_python -ltorch_cpu -lc10_xpu -lc10 \
    -o "mxfp4_xpu/_$op$(python -m pybind11 --extension-suffix)"
