# M6 · DeepSeek-V4.1-Flash on one B70

**M6 was faster at all three lengths but failed numerical verification.**
With stock continuations held fixed, GPU-only throughput exceeded PR #200
by 24.3%, 19.9% and 13.7% at 128, 512 and 2,048 prompt tokens.
Only the longest prompt matched every stock greedy ID. Even there the
full logit vectors exceeded the 1% relative error limit. See the [audit](m6_dsv41_audit.md) for the
locked results and [allocation plan](m6_dsv41_plan.md) for the byte budget.

## Cold greedy generation

TTFT is measured in seconds after initialization. Rates are in tokens
per second after the first token. Warm trials repeat the request after
resetting sequence state while retaining both expert caches.

| Prompt | Engine | TTFT | tg64 | tg128 | Warm TTFT | Warm tg128 | VRAM GiB | GTT GiB | RSS GiB |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 128 | xe-serve stock | 48.11 | 5.219 | 5.401 | — | — | 29.30 | 80.02 | 0.88 |
| 128 | xe-serve PR #200 | 47.40 | 5.643 | 5.854 | — | — | 29.30 | 80.02 | 0.88 |
| 128 | M6 GPU | 18.79 | 7.112 | 7.426 | 6.54 | 8.206 | 29.28 | 0.46 | 100.68 |
| 128 | M6 hybrid | 18.67 | 7.678 | 7.925 | 6.81 | 8.429 | 29.28 | 0.44 | 100.69 |
| 512 | xe-serve stock | 61.24 | 3.888 | 4.564 | — | — | 29.30 | 80.03 | 0.89 |
| 512 | xe-serve PR #200 | 57.95 | 4.119 | 4.884 | — | — | 29.30 | 80.03 | 0.89 |
| 512 | M6 GPU | 33.20 | 4.962 | 5.785 | 15.91 | 7.459 | 29.28 | 0.45 | 100.69 |
| 512 | M6 hybrid | 33.09 | 5.542 | 6.310 | 16.20 | 7.661 | 29.28 | 0.46 | 100.69 |
| 2048 | xe-serve stock | 98.68 | 3.710 | 4.361 | — | — | 29.30 | 80.05 | 0.93 |
| 2048 | xe-serve PR #200 | 86.51 | 3.921 | 4.651 | — | — | 29.30 | 80.05 | 0.93 |
| 2048 | M6 GPU | 66.33 | 4.423 | 5.265 | 39.36 | 7.112 | 29.28 | 0.46 | 100.69 |
| 2048 | M6 hybrid | 66.26 | 5.086 | 5.990 | 39.28 | 7.748 | 29.28 | 0.46 | 100.69 |

The archived xe-serve results average two cold trials per build from
the original AB/BA audit on this host. M6 has one cold and one warm
trial per mode and length. Treat small differences cautiously. The GPU
mode runs every expert on the B70. Hybrid uses eight CPU threads per
NVMe miss during single-token decode. **Keep hybrid opt-in.** Its CPU
and GPU paths can make different token decisions as residency changes.

## Same input at every step

Both engines see the saved WikiText-2 prefix and the same 128 stock
continuation IDs, one at a time. M6 computes the whole vocabulary and
host argmax. The next input is fixed independently of that argmax.
This controls for text history, though routing can still differ.
The M6 timings here come from separate untraced cold runs.

| Prompt | M6 GPU TTFT | tg64 | tg128 | tg128 vs PR #200 | Different predictions / 129 | Expert reads GiB |
|---:|---:|---:|---:|---:|---:|---:|
| 128 | 18.63 | 7.157 | 7.278 | +24.3% | 11 | 28.75 |
| 512 | 33.15 | 4.960 | 5.856 | +19.9% | 6 | 54.04 |
| 2048 | 66.31 | 4.421 | 5.288 | +13.7% | 0 | 68.30 |

## Decode traffic and greedy divergence

Each decode covers 30,720 expert selections. Shares are percentages of
VRAM hits, host hits and NVMe misses, in that order. NVMe and DMA figures
cover only the experts, including direct-read padding on NVMe.
The two ID columns count greedy mismatches over all 129 predictions.

| Prompt | Mode | Cold VRAM / RAM / NVMe % | Warm VRAM / RAM / NVMe % | Cold NVMe GiB | Cold DMA GiB | Cold vs stock | Warm vs cold |
|---:|---|---|---|---:|---:|---:|---:|
| 128 | GPU | 65.1 / 30.1 / 4.8 | 66.6 / 30.7 / 2.7 | 25.82 | 187.56 | 76 | 0 |
| 128 | hybrid | 65.6 / 29.6 / 4.9 | 67.1 / 29.7 / 3.2 | 26.12 | 159.07 | 76 | 75 |
| 512 | GPU | 62.2 / 27.7 / 10.1 | 63.9 / 32.2 / 3.9 | 54.22 | 203.06 | 122 | 0 |
| 512 | hybrid | 60.5 / 28.9 / 10.7 | 64.1 / 31.1 / 4.8 | 57.35 | 155.24 | 124 | 118 |
| 2048 | GPU | 63.4 / 23.9 / 12.7 | 64.1 / 31.1 / 4.8 | 68.30 | 196.96 | 0 | 0 |
| 2048 | hybrid | 62.0 / 25.5 / 12.4 | 64.5 / 31.1 / 4.3 | 66.88 | 137.41 | 4 | 4 |

GPU-only produced the same greedy IDs on each warm replay. At P2048 it
matched all 129 archived stock IDs. The P128 and P512 greedy paths first
departed at predictions 52 and 6 respectively, counting the TTFT prediction
as number one. The [matched-history audit](m6_dsv41_audit.md) separates
individual decision changes from divergence later in the continuation.

M6 uses 1,088 GPU slots and 5,700 host slots. The original xe-serve
comparison used 1,213 GPU and 4,568 pinned host slots. M6's larger host
cache and changed routing confound any attribution to DPAS alone.
GTT is per-process DRM residency. RSS includes M6's anonymous host
cache, while xe-serve's pinned bank appears mostly in GTT. Do not add
these columns. No timed M6 trial process swapped.

## Xe2 machine code

The [full inventory](m6_results/isa.csv) covers 39 128-GRF entries.
These static inner loops come from BMG-G31 assembly. Counts are per loop
body. Single-use loads use streaming L1 and uncached L2 where indicated.
DPAS operand expansion has no subgroup fallback.

| Loop | Instructions | DPAS | SIMD32 ASR | .st.uc | mul acc0 / macl |
|---|---:|---:|---:|---:|---:|
| MXFP4 gate + up, decode | 419 | 4 | 32 | 2 | 0 / 0 |
| MXFP4 gate + up, prefill | 515 | 4 | 32 | 2 | 0 / 0 |
| MXFP4 down, decode | 216 | 2 | 16 | 1 | 0 / 0 |
| MXFP4 down, prefill | 293 | 2 | 16 | 1 | 0 / 0 |
| FP8 projection, decode | 214 | 2 | 0 | 1 | 0 / 0 |
| FP8 projection, prefill | 209 | 2 | 0 | 1 | 0 / 0 |
| Vocabulary head, decode | 24 | 2 | 0 | 2 | 0 / 0 |
| Router projection, decode | 28 | 2 | 0 | 2 | 0 / 0 |

The 1,323,827,200-byte vocabulary head took **2.272 ms** at
**582.54 GB/s** (95.8% of 608 GB/s) on the normalized
P128 CPU replay vector. This is weight bandwidth over 64 synchronized
samples after eight warmups. CPU and GPU chose ID 18844.
Sparse attention uses SIMD FP32 reductions. Pair compression uses BF16
DPAS. The CPU orchestrates one complete 40-layer native forward per call.

## Three-turn chat

The following text was decoded directly from the model's greedy IDs using
its local chat template. Each new turn includes previous messages. Cache
reuse is at the expert level, with a fresh KV sequence each turn.

### Coding

Write a Python function that returns the first repeated integer in a list, or None. Show just the function.

~~~~text
```python
def first_repeated(lst):
    seen = set()
    for x in lst:
        if x in seen:
            return x
        seen.add(x)
    return None
```
~~~~

### Math

A train covers 90 km in 75 minutes. How fast is it in km/h? Show the arithmetic briefly.

~~~~text
75 minutes = 1.25 hours

90 ÷ 1.25 = **72 km/h**
~~~~

### Reasoning

Ava finished before Ben. Cara finished after Ben. Who finished in the middle? Explain in one sentence.

~~~~text
**Ben** finished in the middle — Ava was before Ben, and Cara was after Ben, so Ben is between them.
~~~~

## Measurement protocol

- One Arc Pro B70, Threadripper PRO 9965WX and Samsung 990 PRO. The
  existing official checkpoint has 48 shards and 510,296,708,312 bytes.
  The same pretokenized prompts and archived logits were SHA-256 checked.
- Each cold trial acquired the shared lock, evicted only the model
  files and verified zero resident pages using mincore. GT idle had
  to reach 90%. SSD controller caching was outside the test's control.
- One sequence, 4,096-token capacity, one prefill call. TTFT starts
  after construction and includes the first synchronized greedy decision.
  tg64 and tg128 share a prefix. M6 copies FP32 logits to the host
  for argmax. The archived xe-serve engines used GPU argmax.
- The baseline is the archived stock af54ae1 and patched 6f13da2 audit.
  No upstream code was incorporated. See [raw metrics](m6_results/summary.json)
  for initialization times, integer tier counts, ID fingerprints and memory.
