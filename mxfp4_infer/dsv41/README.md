# Experimental V4.1 text engine

This single-sequence engine runs the official 48-shard Flash checkpoint on
one Arc Pro B70. The model directory is read-only. The native extension
uses SYCL and Level Zero directly. No model server is needed. See the
[measured limitations](../../benchmarks/m6_dsv41_audit.md) before use.
Full-model numerical parity remains unresolved.

## Build and run

Use the B70 checkout's Python environment and oneAPI 2026.2. Run from
the root of the M6 worktree. Leave the checkpoint in the existing model
directory. The build needs PyTorch, safetensors, pybind11 and PyYAML.
The chat samples also need tokenizers and Jinja2. Direct storage needs a
local filesystem that supports O_DIRECT and Linux io_uring.

```bash
source env.sh
bash scripts/build_m6.sh
python scripts/isa_m6.py --check >build/m6/isa.csv
out=$(mktemp -d "$PWD/build/m6/test.XXXXXXXX")
bash scripts/run_m6.sh mini --out "$out/mini.json"
```

The verifier uses a fresh random seed by default. It exits nonzero on a
failure and retains the JSON and Level Zero trace. Keep failed runs.
Do not reuse a result filename or update a locked checksum to accept a
numerical change. The [audit](../../benchmarks/m6_dsv41_audit.md)
documents the real-checkpoint tests and their outcomes.

A manual forward must also use the shared lock. This example consumes
pretokenized input and produces two greedy IDs.

```bash
source env.sh
(
  exec 9>/tmp/b70-mxfp4-gpu.lock
  flock 9
  source scripts/idle.sh
  idle
  sha256sum --quiet -c verifier/M6_VERIFIER.sha256
  sha256sum --quiet -c build/m6/binaries.digest
  OMP_NUM_THREADS=8 OMP_WAIT_POLICY=PASSIVE python - <<'PY'
from pathlib import Path
from mxfp4_infer.dsv41 import Engine

model = Engine(Path.home() / "b70-mxfp4/models/DeepSeek-V4.1-Flash")
prompt = [0, 271, 438, 10498]
first = int(model.run(prompt)["logits"][0].argmax())
second = int(model.run([first], start=len(prompt))["logits"][0].argmax())
print(first, second)
PY
)
```

## Interface and limits

- Pass a nonempty list of token IDs. `start=0` begins a new sequence and
  retains the expert caches. Subsequent chunks start at the total number
  of tokens already submitted. The default maximum chunk is 2,048 tokens
  and total capacity is 4,096. Use one caller per engine.
- `run` returns one CPU FP32 logit row by default. `detail=True` returns
  logits for each input token along with block inputs, outputs, pre-mix
  projections and routes. This diagnostic mode is limited to 128 rows.
- `stats()` exposes cumulative tier and I/O counters followed by allocation
  sizes. Use `scripts/bench_m6.py` for named fields, per-phase deltas and
  process memory. The reported host pool is a reservation. Pinned DMA
  windows, device slots and scratch are separate.
- `cpu_cold=True` is an experiment for single-token cache misses. A change
  in residency can change predictions. Default GPU execution uses one
  fused expert implementation for every tier. Forced residency is for
  the miniature checkpoint only when the whole bank must fit.
- Text only. The engine does not run vision, speculative prediction
  layers, sampling, batched requests or a serving API.
