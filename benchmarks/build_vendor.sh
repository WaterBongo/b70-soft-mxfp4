#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
: "${DNNLROOT:?source ~/b70-mxfp4/env.sh before compiling}"
: "${MKLROOT:?source ~/b70-mxfp4/env.sh before compiling}"
mkdir -p build
# Host bridge only. Both libraries supply their own GPU binaries.
icpx -O3 -std=c++20 -fsycl -fPIC -shared \
    $(python -m pybind11 --includes) -I"$DNNLROOT/include" -I"$MKLROOT/include" \
    benchmarks/vendor.cpp -L"$DNNLROOT/lib" -L"$MKLROOT/lib" \
    -ldnnl -lmkl_sycl_blas -lmkl_intel_lp64 -lmkl_gnu_thread -lmkl_core -lgomp \
    -o "build/_vendor$(python -m pybind11 --extension-suffix)"
