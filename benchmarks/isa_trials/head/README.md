# Vocabulary projection on one B70

The control is the archived M5 native extension. The candidate changes only
`csrc/native_head.cpp` relative to M5. Both project the same checkpoint's
151,936 × 2,048 BF16 vocabulary matrix, with the original DPAS accumulation
order, seeded random BF16 activations and preallocated buffers.

[Measurement script](../../../scripts/isa_head.py) · [ISA counts](assembly.csv) · [Exploratory sweep](sweep.csv)

Each extension ran in a separate process under the shared GPU lock after
the manifest and idle checks. Every launch followed a 64 MiB flush outside
the timer. Each file contains 31 wall-clock samples in nanoseconds after
eight warmups per shape. Timing includes queue submission and completion.
Effective weight GB/s divides 622,329,856 bytes by the median nanoseconds.
It excludes activation and output bytes and counts no assumed cache hits.

Two fresh seeds tested the chosen configuration, first M5 then candidate
(`*-1.json`), then candidate followed by M5 (`*-2.json`). Each pair has
identical output SHA-256 digests at all three batch sizes. Separate untimed
Level Zero traces cover all three compiled tile heights.

| Rows | M5 GB/s | Candidate GB/s | Candidate share of 608 GB/s |
| ---: | ---: | ---: | ---: |
| 1 | 571.60 | 589.80 | 97.01% |
| 8 | 560.03 | 578.96 | 95.22% |
| 16 | 551.50 | 571.63 | 94.02% |

This table uses the median of all 62 measured latencies per version and
batch size across both seeds. Reproduce one run after building the
corresponding native extension on the prepared server. For the M5
control, use the same measurement script against the M5 checkout and
confirm the extension hash against `benchmarks/m5_results/native.sha256`.

```bash
set -eo pipefail
source env.sh
source scripts/idle.sh
(
    exec 9>/tmp/b70-mxfp4-gpu.lock
    flock 9
    for f in verifier/*VERIFIER.sha256 scripts/M*.sha256; do
        sha256sum -c --quiet "$f"
    done
    model=models/Qwen3-30B-A3B-Instruct-2507-MXFP4-Mixed-CT-AutoRound
    grep model-00001 verifier/M3_MODEL.sha256 | (cd "$model" && sha256sum -c -)
    idle
    OMP_NUM_THREADS=4 python -m scripts.isa_head "$model" --seed 1081731146
    idle
    ZE_ENABLE_TRACING_LAYER=1 python -m scripts.isa_head "$model" --trace
)
```

## Reading the sweep

The sweep used one additional seed ([control](m5-sweep.json)). All variants
matched the control output digests. In `sweep.csv`, the numbers after
`u` and `w` specify K-loop unroll and workgroup size. The suffix after
`a` identifies the experiment.

| Suffix | Change from M5 apart from unroll and workgroup size |
| --- | --- |
| 1 | Original activation reads and default cache policy |
| 4 | Four-row block read with one valid activation row at B1 |
| mx | Change unrolling only for B1 |
| sg | As mx with a subgroup block read of 32 BF16 activations at B1 |
| cc, sc, su, uc, uu | Weight cache hints for L1 and L2, respectively. c means cached, s streaming and u uncached |

The selected policy uses streaming L1 and uncached L2 (`.st.uc`) for
weights with 64 threads per workgroup. Four-way unrolling won at B1
and B8. B16 retained two-way unrolling. Full uncached reads (`.uc.uc`)
reduced effective throughput to about 150 GB/s.

In `assembly.csv`, `kernel` is IGC's `.instCount`. The static `loop`
spans the K-loop label through its back edge, including synchronization
instructions. `loop_dynamic` multiplies that count by the iteration count
and subtracts the final skipped counter update and back edge. The
`sync`, `weight_loads` and `dpas` counts are per static loop. Each hash
identifies the original IGC assembly file.
