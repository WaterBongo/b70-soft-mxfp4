# Xe2 inspection and trial protocol

[Results](../m5_isa_report.md) · [M5 counts](m5.csv) · [Final counts](isa.csv) · [IGC machine assembly](xe2-asm.tar.gz)

The control is `433dc17`. The inference and dense kernels in the final run were built at `fba3d77`. Both were compiled for `bmg_g31`. The build scripts set `IGC_ShaderDumpEnable=1` and `IGC_DumpToCustomDir` to a new directory for each component. We collected the per-link dumps under `/tmp/isa_xray`. For M5 we took the archived M5 extension dumps and rebuilt the older M1/M2 objects. The control's [binary digests](control/idle.log) passed the original [M5 manifest](../m5_results/native.sha256).

The archive holds 129 control and 128 candidate machine assembly files. `start` is a zero-based instruction index and `end` is exclusive. The static span includes the backward branch, intervening control paths and synchronization instructions. Each DPAS loop has a row. In kernels without DPAS, the longest backward span is shown, or zero for a straight-line kernel. `igc` is the compiler's `.instCount` and `lines` is an independent count. `bank` and `sync` are whole-kernel compiler counts. `mul_acc` counts non-FP32 `mul` instructions targeting acc0, including scalar address math. `stream` counts `.st.uc` loads in the selected span. These are static diagnostics. Runtime stalls and physical DRAM transactions were not sampled.

## GPU reproduction

Use a prepared B70 per [the M5 audit](../m5_speed_audit.md) with the original checkpoint, corpus, BF16 logits, oneAPI, vendor and offload dependencies. The M1 and M2 runners for earlier tournaments assume a checkout named main. [run_isa.sh](../../scripts/run_isa.sh) invokes the same scoring entry points from this branch, with the locked M1, M2 and M5 code unchanged. It includes independent fresh seeds, probes, the full long matrix, traffic replay and the original EOS probes. The M4 baseline is the existing matched M5 control.

```bash
source ./env.sh
export M5_OUTPUT="$PWD/build/isa-$(date -u +%Y%m%dT%H%M%SZ)"
export M4_LOGITS="$HOME/b70-mxfp4/build/m4/reference.bin"
scripts/run_isa.sh
python scripts/isa_inventory.py build > "$M5_OUTPUT/asm.csv"
# M5_CONTROL points to a separate prepared checkout at 433dc17.
scripts/isa_dense_pairs.sh "$M5_CONTROL" "$M5_OUTPUT" "$M5_OUTPUT/pairs"

# A separate cross-build check covers all 29 dense shapes.
(
  set -eo pipefail
  source scripts/idle.sh
  unset PYTHONPATH PYTHONOPTIMIZE
  export OMP_NUM_THREADS=4
  exec 9>/tmp/b70-mxfp4-gpu.lock
  flock 9
  for f in verifier/*VERIFIER.sha256 scripts/*.sha256 "$M5_OUTPUT/native.sha256"; do
    sha256sum -c --quiet "$f"
  done
  (cd "$M5_CONTROL" && sha256sum -c --quiet benchmarks/m5_results/native.sha256)
  mkdir -p "$M5_OUTPUT/component"
  seed=$(python -c 'import secrets; print(secrets.randbits(31))')
  idle
  python scripts/isa_dense_parity.py "$M5_CONTROL" "$seed" >"$M5_OUTPUT/component/dense-m5.json"
  idle
  python scripts/isa_dense_parity.py "$PWD" "$seed" >"$M5_OUTPUT/component/dense-isa.json"
)
```

The [paired log](control/paired.log) and [all twelve scores](control/pairs/) alternate M5-first and ISA-first, using a new correctness seed for each pair. Each score is the full 29-shape M1 run. Results in [first](control/first/) document the discarded two-block FP16 prefetch schedule. Its M1 and M2 runs passed but the M=2048 FP16 median regressed. We stopped that earlier suite after the batch parity gate, then rebuilt and restarted all gates. The subsequent [sweep](control/first/choices.log) and [repeat trials](control/first/confirm.log) identified `p1w16`, a one-block lookahead with sixteen column subgroups.

## Component trials

- [MXFP4](fp4/README.md) includes an instruction-level excerpt and per-loop counts.
- [MXFP8](mxfp8/README.md) counts all 192 real projections and compares a 16-layer sweep at seven row counts.
- [Vocabulary](head/README.md) compares independent processes, cache policies and unroll factors. The [integrated head](../isa_results/component/head.json) and [integrated MXFP8](../isa_results/component/mxfp8.json) also replay the same inputs after the final link.
- The [dynamic MoE ablation](dynamic/result.log) used real experts, sampled routes from 48 layers, seeded random activations and uniform coefficients. Each row gives median milliseconds for the 48 calls. Columns are M5, paired shift masks, masks with streaming weights, masks with fixed split geometry, both improvements, then both with a local-only barrier. The retained implementation uses both improvements and the original group barrier. This isolates dispatch and projection cost outside model timing.
- [GQA](gqa/final.jsonl) uses seeded BF16 queries and 48 distinct KV buffers with NaN tails, eight timed sweeps per variant in rotating order, plus separate [spill probes](gqa/final.trace). Each row compares M5 then the candidate. [Changing only the head count](gqa/pair.jsonl) was insufficient for serial decode. We also mask uniform shared-memory reads, avoid division for a single query, and prefetch the next valid KV pair. A discarded test loaded multiple experimental kernels with duplicate SYCL names and encountered a device-lost error. The selected comparison used unique names and matched every reference output byte. The independent full runs use one build per process.

To replay GQA, build the standalone comparison object in the candidate checkout. Rename the two kernel types to keep the device registry distinct from M5. Use the prepared M5 control for the first library.

```bash
source ./env.sh
source scripts/idle.sh
mkdir -p build/gqa
sed 's/GqaPartial/TrialPartial/g;s/GqaFinalize/TrialFinalize/g' csrc/gqa.cpp >build/gqa/selected.cpp
icpx -std=c++20 -O3 -ffp-contract=off -fPIC -fsycl -fsycl-targets=spir64_gen \
    -Icsrc -shared -Xs "-device bmg_g31" build/gqa/selected.cpp -o build/gqa/selected.so
(
  set -eo pipefail
  exec 9>/tmp/b70-mxfp4-gpu.lock
  flock 9
  for f in verifier/*VERIFIER.sha256 scripts/*.sha256; do sha256sum -c --quiet "$f"; done
  (cd "$M5_CONTROL" && sha256sum -c --quiet benchmarks/m5_results/native.sha256)
  libs=("$M5_CONTROL"/mxfp4_infer/_native*.so build/gqa/selected.so)
  idle
  ZE_ENABLE_TRACING_LAYER=1 python scripts/isa_gqa.py --trace "${libs[@]}"
  idle
  python scripts/isa_gqa.py "${libs[@]}"
)
```

For the archived evidence alone, run `python3 scripts/check_isa_results.py` from the repository root. This recounts the compressed Xe2 assembly directly, verifies the paired comparisons, runs the original M5 checker and requires all logit and generation hashes to match M5.
