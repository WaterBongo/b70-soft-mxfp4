#!/usr/bin/env bash
set -eo pipefail
cd "$(dirname "$0")/.."
source "$HOME/b70-mxfp4/env.sh"
set -u
icpx -O3 -std=c++20 -fPIC -shared -fsycl -fsycl-host-only \
    $(python -m pybind11 --includes) csrc/copy_queue.cpp -lze_loader -lsycl \
    -o "mxfp4_offload/_copy_queue$(python -m pybind11 --extension-suffix)"
