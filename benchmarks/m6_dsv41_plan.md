# M6 · DeepSeek-V4.1-Flash on one B70

Start from the local M5 ISA tag `78b979b`. Use the existing official
`deepseek-ai/DeepSeek-V4.1-Flash` snapshot at HF revision
`314113f8a7dadb388215396ba5fbee2c610a04d6`. Its 48 safetensors files
occupy 510,296,708,312 bytes including headers. The Engram hash sidecar
is additional. No weight conversion on disk. Text-only, batch one,
4,096 token capacity, 2,048 prefill rows. DSpark, vision and prefix
reuse are out of scope for the matched cold run.

## Allocation plan

The table uses decimal bytes throughout. Run `python scripts/m6_budget.py
MODEL_DIR` to reproduce this inventory including the individual layers.
The scan reads only safetensors headers.

| Checkpoint component | Bytes | Placement |
|---|---:|---|
| BF16 vocabulary embedding | 1,323,827,200 | GPU |
| Q, KV, O, indexers, compressors, norms and sinks | 5,151,556,608 | GPU |
| Shared experts with block scales | 1,416,960,000 | GPU |
| Text and vision router weights and biases | 157,409,280 | GPU |
| 80 four-stream mixing projections, biases and scales | 157,295,040 | GPU |
| Block and final RMS weights | 829,440 | GPU |
| Two Engram projections and gate weights | 315,043,840 | GPU |
| BF16 vocabulary head | 1,323,827,200 | GPU |
| **Dense subtotal** | **9,846,748,608** | |
| 15,360 routed experts | 288,777,830,400 | NVMe backing with two caches |
| Layer 1 Engram, 384,006,168 rows | 101,377,628,352 | NVMe |
| Layer 14 Engram, 384,016,682 rows | 101,380,404,048 | NVMe |
| Vision, aligner, image markers, speculative weights | 8,903,411,592 | Unused |
| **All tensor payloads** | **510,286,023,000** | |

- **Tier 0.** Cap device memory at 31,675,383,808 bytes (29.5 GiB).
  Start with 1,024 slots × 18,800,640 = 19,251,855,360 bytes. This leaves
  2,576,779,840 bytes for KV, attention and MoE scratch, runtime and
  allocator overhead. The window needs 40 × 128 × 512 × 2 = 5,242,880
  bytes. Four compressed owners at 2,048 / 2,048 / 2,048 / 4,096 rows
  need 10,485,760 bytes of BF16 KV. Provision index and temporary
  attention storage separately. Size final slots from measured allocations.
- **Tier 1.** Reserve 5,480 aligned slots × 18,808,832 = 103,072,399,360
  bytes of pinned host memory. Verify process swap and actual device file
  descriptor GTT residency. Avoid reading all experts into host memory at
  initialization. Respect the in-order compute stream and fence BCS uploads.
- **Tier 2.** For every expert the three raw matrices occupy 17,694,720
  bytes and the adjacent scale span 1,105,920 bytes. Address both by
  absolute safetensors offsets. Aligned direct reads must tolerate EOF
  padding. Engram addresses 24 × (256 + 8) bytes per row and layer,
  using token history, layer-specific multipliers, primes and offsets.

## Gates and sequence

Lock the independent reference, fixture, tracer and verifier before tuning.
Exercise all experts through the same routed kernel and require identical
outputs under forced VRAM, host and direct-storage residency. Require all
XPU kernel entries to use 128 GRFs, real Level Zero launch metadata with
zero spill bytes, cosine at least 0.999 and relative L2 at most 0.01 on
the synthetic oracle. Run fresh seeds and test the real source layers
0, 1, 14 and 39 before accepting the integrated model. Compare all saved
next-token logits at matched teacher-forced prefixes separately from the
greedy sequence comparison.

The benchmark uses the same BOS + WikiText-2 prefixes and zero resident
checkpoint pages before each cold process. Exclude initialization and
measure through the first host-visible token, then the next 64 and 128
steps. Preserve the shared GPU lock, monitor memory and collect warm
continuations separately. Report raw results and any failed gates. A
verified tag requires passed correctness, spill and performance checks.

## Allocation measured after implementation

The plan above records the pre-optimization budget at commit `7a0914d`.
The timed build changed the split as follows.

| Region | Bytes | Detail |
|---|---:|---|
| Dense GPU tensors | 9,846,687,168 | Excludes 40 unused vision router biases, 61,440 bytes |
| Decoder scratch | 716,226,560 | Includes activation staging, residuals, logits and expert workspaces |
| Attention arena | 244,989,952 | Includes window, compressed KV and index storage |
| VRAM expert bank | 20,455,096,320 | 1,088 slots |
| **Tracked GPU total** | **31,263,000,000** | Before driver overhead |
| Host cache | 107,210,342,400 | 5,700 lazily populated direct-read slots |
| Pinned DMA buffers | 451,215,360 | Two windows of 12 experts each |

Linux refused direct reads into native SYCL host USM. Importing anonymous
pages allowed direct I/O and BCS on smaller banks, but large imports
triggered a Xe driver VM error. The measured engine therefore copies
from a pageable bank to two small pinned windows. A dedicated reader
issues io_uring reads, another worker schedules Level Zero copies on a
copy-only queue, and compute handles shared and resident experts. The
three recency lists promote repeated hits and keep first touches on
probation. The [audit](m6_dsv41_audit.md) records observed residency.
