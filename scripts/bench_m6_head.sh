#!/usr/bin/env bash
# Run after scripts/build_m6.sh and scripts/check_m6_oracle.py --prepare.
set -eo pipefail
cd "$(dirname "$0")/.."
source env.sh
source scripts/idle.sh
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=8 PYTHONPATH="$PWD"
out=$(mktemp -d "$PWD/build/m6/head.XXXXXXXX")
echo "$out"
sha256sum --quiet -c verifier/M6_VERIFIER.sha256
sha256sum --quiet -c build/m6/binaries.digest
sha256sum build/m6/{binaries.digest,linear.o} tests/dsv41_head.cpp scripts/bench_m6_head.sh > "$out/run.digest"
icpx -std=c++20 -fPIC -shared -fsycl -fsycl-targets=spir64_gen -Xs "-device bmg_g31" \
    -ffp-contract=off -O3 -Icsrc tests/dsv41_head.cpp build/m6/linear.o -o "$out/head.so"
sha256sum "$out/head.so" >> "$out/run.digest"
exec 9>/tmp/b70-mxfp4-gpu.lock
flock 9
checks() {
    sha256sum --quiet -c verifier/M6_VERIFIER.sha256
    sha256sum --quiet -c build/m6/binaries.digest
    sha256sum --quiet -c "$out/run.digest"
}
checks
idle
export ZE_ENABLE_TRACING_LAYER=1
python -u - "$out" <<'PY'
import ctypes as ct
import json
import sys
from pathlib import Path

import numpy as np
import torch

from verifier.m6_reference import Reference, _mix
from verifier.m6_dsv41_verifier import audit, compare, digest, traced

folder = Path(sys.argv[1])
root = Path("build/m6/cpu128")
oracle = torch.load(root / "oracle.pt", weights_only=True, mmap=True, map_location="cpu")
assert digest(oracle["logits"]) == json.loads((root / "result.json").read_text())["logits_digest"]
ref = Reference.load(Path.home() / "b70-mxfp4/models/DeepSeek-V4.1-Flash")
x = ref._rms(_mix(oracle["layers"][-1][-1:], oracle["pre"][-1][-1:]), "norm").contiguous()
weight = ref.w["head.weight"]
expected = oracle["logits"][-1:]
assert x.shape == (1, 5120) and weight.shape == (129280, 5120)
assert x.dtype == weight.dtype == torch.bfloat16 and weight.is_contiguous()
measure = ct.CDLL(str(folder / "head.so")).measure_head
measure.argtypes = [ct.c_void_p]*4 + [ct.c_int]
measure.restype = ct.c_int
timings = np.empty(64, dtype=np.float64)

def run(n):
    y = torch.empty_like(expected)
    if measure(weight.data_ptr(), x.data_ptr(), y.data_ptr(), timings.ctypes.data, n):
        raise RuntimeError("failed to execute head")
    return y

# Time the synchronized kernel before installing the per-launch callbacks.
y = run(len(timings))
trace = folder / "head.trace"
with traced(trace):
    check = run(0)
assert torch.equal(check, y), "repeat mismatch"
result = compare(expected, y)
sec = float(np.median(timings))
nbytes = weight.nbytes
stats = dict(weight_bytes=nbytes, activation_digest=digest(x), linear_sha256=
             (folder / "run.digest").read_text().splitlines()[1].split()[0],
             warmup=8, median_ms=sec*1000, p10_ms=float(np.percentile(timings,10))*1000,
             p90_ms=float(np.percentile(timings,90))*1000,
             weight_GB_s=nbytes/sec/1e9, peak_fraction=nbytes/sec/608e9,
             max_abs_error=float((expected-y).abs().max()), parity=result,
             cpu_id=int(expected.argmax()), gpu_id=int(y.argmax()), trace=audit([trace]))
print(json.dumps(stats,indent=2))
stats["seconds"]=timings.tolist()
(folder / "result.json").write_text(json.dumps(stats,indent=2,allow_nan=False)+"\n")
if not result["passed"] or stats["cpu_id"] != stats["gpu_id"]:
    raise RuntimeError("head parity")
PY
checks
