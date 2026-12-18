#!/bin/bash
# Standalone raw-byte and cache-policy check. The optional argument is a
# real V4.1 checkpoint directory. It is never required for the fixture.
set -eo pipefail
cd "$(dirname "$0")/.."
source env.sh
source scripts/idle.sh
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=4 PYTHONPATH="$PWD"
sha256sum -c --quiet verifier/M6_VERIFIER.sha256
mkdir -p build/m6
out="$(mktemp -d "$PWD/build/m6/store.XXXXXXXX")"
echo "Store check output $out"
icpx -std=c++20 -O3 -fsycl -fsycl-host-only -Icsrc tests/dsv41_store_test.cpp \
  csrc/dsv41_store.cpp -lze_loader -lsycl -pthread -o "$out/check"
python -m pytest -q tests/test_dsv41_storage.py
exec 9>/tmp/b70-mxfp4-gpu.lock
flock 9
sha256sum -c --quiet verifier/M6_VERIFIER.sha256
idle
python - "$out/fixture" <<'PY'
import secrets
import sys
from verifier.m6_fixture import write_fixture
seed = secrets.randbits(32)
print("Fixture seed", seed)
write_fixture(sys.argv[1], seed)
PY
python scripts/test_dsv41_store.py "$out/fixture" > "$out/mini"
for args in '384 768 -1' '1920 384 0' '384 1920 1' '384 384 2'; do
    "$out/check" $args < "$out/mini" | tee -a "$out/mini.log"
done
if [[ $# -gt 0 ]]; then
    python scripts/test_dsv41_store.py "$1" > "$out/full"
    "$out/check" 384 768 -1 < "$out/full" | tee "$out/full.log"
fi
sha256sum -c --quiet verifier/M6_VERIFIER.sha256
