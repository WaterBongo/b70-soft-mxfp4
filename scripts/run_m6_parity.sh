#!/usr/bin/env bash
# Rebuild once, lock the binary identity and retain every numerical failure.
# Each GPU runner holds /tmp/b70-mxfp4-gpu.lock itself.
set -eo pipefail
cd "$(dirname "$0")/.."
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=8 OMP_WAIT_POLICY=PASSIVE
source env.sh
sha256sum -c --quiet verifier/M6_VERIFIER.sha256
bash scripts/build_m6.sh
out=$(mktemp -d "$PWD/build/m6/parity.XXXXXXXX")
echo "M6 replay in $out"
cp build/m6/binaries.digest "$out/"
python scripts/isa_m6.py --check >"$out/isa.csv"
python -m pytest -q tests/test_dsv41*.py | tee "$out/tests.log"
python scripts/m6_ppl_stock.py --out "$out/stock"
python -u scripts/check_m6_oracle.py --prepare --reference "$out/cpu"
run_check() {
    local key=$1
    shift
    echo "Running $key"
    cmp "$out/binaries.digest" build/m6/binaries.digest
    if "$@" --out "$out/$key.json" >"$out/$key.log" 2>&1; then
        test -s "$out/$key.json"
    else
        tail -8 "$out/$key.log" >&2
        # Only an explicit failed result may be deferred to the cross-check.
        python - "$out/$key.json" <<'PY'
import json, sys
from pathlib import Path
result = json.loads(Path(sys.argv[1]).read_text())
if result.get("passed") is not False:
    raise SystemExit("Run failed without an explicit gate result")
PY
    fi
}
locked() {
    local key=$1
    shift
    run_check "$key" bash scripts/run_m6.sh "$@"
}
for seed in 1234839972 1470735240 1867136665; do
    locked "mini$seed" mini --seed "$seed"
done
for i in 1 2 3 4 5; do
    locked "fresh$i" mini
done
locked layers layers
run_check sources python scripts/check_m6_layers.py
run_check oracle python scripts/check_m6_oracle.py --reference "$out/cpu"
python scripts/m6_ppl_capture.py --out "$out/ppl_capture"
run_check ppl python scripts/m6_ppl.py --cpu "$out/cpu" --stock "$out/stock" --m6 "$out/ppl_capture"
for n in 128 512 2048; do
    locked "traj$n" trajectory --p "$n"
    run_check "match$n" python scripts/check_m6_matched.py --p "$n"
done
locked coverage coverage --traces "$out"/*.trace "$out/ppl_capture/m6.trace"
cmp "$out/binaries.digest" build/m6/binaries.digest
python scripts/check_m6_parity.py "$out" --out "$out/summary.json"
