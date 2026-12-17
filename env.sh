#!/usr/bin/env bash
export PATH="$HOME/.local/bin:$PATH"
source /opt/intel/oneapi/setvars.sh --force >/dev/null 2>&1
export ONEAPI_DEVICE_SELECTOR=level_zero:gpu
export TRITON_INTEL_DEVICE_ARCH=20.2.0
source "$HOME/b70-mxfp4/.venv/bin/activate"
