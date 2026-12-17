# M2-B · Expert offload and changing routes on the B70

The [scoreboard](m2b_scoreboard.md) separates PCIe payload throughput, end-to-end layer latency and device event overlap. Measurements use synthetic MXFP4 weights and live, changing IDs. No checkpoint, router network, attention, CPU token sampling or full-model decode loop is included.

## Protocol and evidence

- The [M2-B manifest](../verifier/M2B_VERIFIER.sha256) was committed at `898039a` before the contenders. The [offload verifier](../verifier/m2b_offload.py) SHA-256 is `36a0411ec45ae0691dfa60ffef118bea90860640e68abd111d899c5a596addb9`. It uses the M2-A FP32 reference. The [Level Zero tracer](../verifier/m2b_trace.cpp) and [PCIe test](../verifier/m2b_pcie.py) were locked together with it. The M1 and M2-A hashes stayed fixed.
- The [runner](../scripts/run_m2b.sh) holds the common GPU lock for the round. It checks all three manifests, verifier history, clean source, recorded commit and GT0 idle residency of at least 90% before scoring. Each contender lives in its own B70 worktree. All implementations were built by GPT agents. Strategies differ in code, schedule and cache policy.
- Both shapes use top-8 with BF16 and FP16 activations. The small shape has 64 experts, H=2048 and I=512. The large shape has 256 experts, H=4096 and I=1536. Decode uses one token with a rotating hot pool of 12, disjoint successive groups of eight, six hot plus two rotating assignments or a pool that changes every ten calls. Other cases use skewed eight-token decode, shared eight-token verification and 256-token prefill.
- Each full-size case has eight warmups and 30 measured calls with a 64 MiB flush and completed XPU synchronization before the timer. The call and final synchronization are inside the timer. The interval starts with IDs, activations and coefficients already on the device. It includes routing, cache decisions, transfers, gate, up, SiLU, down and weighted aggregation. Checkpoint packing, initial allocation of the engine and the reference are outside. Results use sorted indices 15 and 28 for median and p95. Each strategy contributes 840 timed outputs.
- Every output is checked for finite FP32 values, elementwise relative and absolute tolerance 0.02 and relative L2 at most 0.001. Eight additional cases exercise tails, repeated IDs, changing values at reused addresses, in-flight outputs and invalidation. Replays change IDs in a reused tensor, exercise a non-default stream and require previous outputs to remain unchanged. Full scoring checks 1,144 outputs per resident implementation and 1,188 per offload implementation including untimed calls.
- On separate probes the tracer reads Level Zero kernel spill properties and the exact byte ranges transferred from the pinned bank. Each fetched expert must be active and account for a full row, with no preloaded initial hits. The measured traffic table uses the reported per-call misses times the row stride, cross-checked on traced calls. The verifier retains original quantized tensors on XPU for its independent FP32 reference and drops the resident packed bank before testing offload. The separate capacity exercise starts from CPU-only source bytes.
- The first direct-route probe and the initial serial and double-buffer controls failed copy accounting. The failed logs remain in [the direct probe](m2b_results/audit-20261217T101843Z/) and [the control probes](m2b_results/audit-20261217T102018Z/). Revised implementations removed extra device copies. No verifier changes or failing rows were used to score.

## Transfers

The [raw PCIe run](m2b_results/score-20261217T102118Z/pcie/results.json) records 32 GT/s ×16 on the upstream link at `0000:10:01.1` and `0000:11:00.0` during outstanding H2D bursts. The internal downstream functions, including the GPU endpoint, separately report 2.5 GT/s ×1. Transfer rates below come from measured payload size and synchronized wall time.

Each of 300 transfers used a fresh payload and a full byte-for-byte readback. A 256 MiB transfer achieved 56.348 GB/s pinned and 17.954 GB/s pageable. A single large expert (10,027,008 bytes) achieved 48.385 GB/s pinned. A contiguous large top-8 payload (80,216,064 bytes) took 1,470.409 µs at 54.554 GB/s. The offload engine issues four copies per missing expert into projection-major storage, so this contiguous transfer is a separate calibration.

## Review of the selected paths

**Resident routing.** The [kernel](../csrc/dynamic.cpp) uses live IDs for both projections. Batch one reads X directly and needs three launches including combine. Larger batches use local histograms, scans and assignment ranks, a gather, two projections and combine. A zero-count expert needs no tile. Extra tiles after the first require at least a full tile of additional assignments. The launch bound covers tails and repeated IDs. Invalid indices never address outside the bank and propagate as NaN on the affected token. Packed weight storage is reread every call. There are no host reads of ID values, cached plans or output shortcuts. The speedup includes launch and gather savings as well as removal of the host round trip.

**Offload.** The [engine](../mxfp4_offload/__init__.py) keeps 16 protected LRU slots and two alternating windows of four. Every hit is reserved before selecting eviction victims. Distinct misses are uploaded once, including when several tokens share an expert. Cache fills target disjoint slots. A window waits for its previous reader, and compute waits for the corresponding copy event. Each call orders prior readers before reuse, including across streams. Invalidation drains the queues before a weight update. Interrupted submissions clear the mapping and drain both streams before reuse. The [tests](../tests/test_offload.py) inject a failure following an actual upload and check the old expert is fetched again. A fully warm offload call still downloads IDs and uploads physical slot indices. The CPU-free path is the separate resident API.

The [copy extension](../csrc/copy_queue.cpp) selects an in-order asynchronous copy-only Level Zero command list in the existing context. It checks that SYCL preserved the native handle. One owner is retained per device for the external PyTorch stream. Ordinary XPU streams showed no event intersection in this diagnostic. Timings come from uninstrumented calls. Overlap is the intersection of separate device event spans around copies and grouped projection work including scatter. This is a queue-level measurement and does not quantify simultaneous execution of individual instructions or time saved on its own.

## Selection

The [initial round](m2b_results/score-20261217T102118Z/scoreboard.md) compared PCIe, the prior route, two live routes and four host schedules. Separate worktrees then tested [native LRU](m2b_results/score-20261217T102655Z/offload-copy/), [decaying admission](m2b_results/score-20261217T102717Z/offload-dma/), [early submission](m2b_results/score-20261217T102827Z/offload-ahead/), [batched routing](m2b_results/score-20261217T102927Z/offload-pipeline/) and [short-batch ordering](m2b_results/score-20261217T103424Z/offload-meta/). They use the corresponding locked LRU or hot-cache gate, recorded alongside the actual strategy and commit in each preflight. All score rounds used the same seed, live routing sequence, memory budget and timing procedure.

- The device-only route `84b8ce3` averaged 1.835× the previous rebuild path by geometric mean across 28 median pairs. The direct PyTorch alternative reached 0.811× overall despite improving single-token latency. The new kernel handles shared experts without expanding the weights. All 108 resident probes recorded zero memory-copy commands.
- The pipelined LRU first passed the [premerge check](m2b_results/audit-20261217T103023Z/) with seed 1000103656 alongside the resident winner, followed by [integrated checks](m2b_results/merged-audit-20261217T103127Z/) with seed 1791324568. The [initial merged replay](m2b_results/merged-score-20261217T103212Z/) still had an important limitation. On short pipelines the two weight batches could block routing copies and serialize computation.
- The follow-up `ae6a8e2` sends metadata before the weights when there are at most two batches. Longer queues start both windows early, allowing the CPU to prepare routing descriptors during the first transfers. The change preserves every slot dependency, assignment, byte count and projection. The [fresh audit](m2b_results/audit-20261217T103511Z/offload-meta/) passed with seed 625840361 before merging.
- The final contender averaged 2.160× serial offload across the 28 median pairs. It does not win every regime. In large BF16 single-token cases the short-batch change moved six hits plus two misses from 647.97 to 526.77 µs and eight misses from 1,764.29 to 1,694.51 µs. The first cold probe had its second transfer at 753.229–1,501.302 µs and first compute span at 753.958–891.666 µs on the same device clock. The full-size probe sum was 95.656 ms of intersection across 108.362 ms of compute envelopes and 505.397 ms of transfer envelopes. That covers 88.3% of compute and 18.9% of transfer time. A fully warm call has no weight transfer to overlap. Some short transfers finish before compute begins.

## Integrated build and limits

Both winners were rebuilt at `a68c191`. [Final audit](m2b_results/merged-audit-20261217T103549Z/) seed 1277587634 checked 220 resident and 264 offloaded outputs. Worst relative L2 was 0.00009964. IGC reported 128 GRFs. Level Zero probes recorded zero spill bytes. [Final scoring](m2b_results/merged-score-20261217T103632Z/) repeated the original fixed seeds after integration.

The [historical M2-A result](m2_dispatch.md) for large BF16 decode was 173.271 µs with a fixed plan and 253.782 µs with a rebuild, a difference of 80.511 µs. M2-B uses changing live inputs and a different replay. Its own large BF16 batch-one hot-pool baseline measured 302.715 µs. The merged resident call measured 179.500 µs (183.837 µs p95) with no device-to-host routing step. The 123.215 µs difference between these two M2-B medians is an end-to-end change, including three fewer kernel launches. On the small geometry the corresponding case went from 176.00 to 57.69 µs. For an application with enough VRAM and a changing top-8 router, use `mxfp4_dynamic.resident`. The M2-A fixed plan remains available for repeated identical assignments and other values of k.

Both final scoring runs passed all 36 cases, with worst relative L2 0.000484. Across the 28 median pairs the integrated resident path averaged 1.824× the M2-A rebuild baseline and integrated offload averaged 2.196× serial pinned offload. The latter comparison includes the benefit of caching. The eight-miss comparison isolates the case with the same weight payload and no cache hits. The final offload event sum intersected 94.397 ms of 105.650 ms of compute and 506.264 ms of transfer envelopes.

| Large BF16 workload | Median µs | p95 µs | Mean H2D weight MiB |
| --- | --- | --- | --- |
| Resident hot pool, changing IDs | 179.50 | 183.84 | 0 |
| Offload, hot pool | 235.47 | 244.12 | 0 |
| Offload, six hits and two misses | 511.73 | 522.57 | 19.12 |
| Offload, eight misses | 1,685.42 | 1,704.47 | 76.50 |
| Offload, hot pool changes every ten steps | 233.88 | 1,680.30 | 11.47 |
| Offload, decode batch 8 | 9,624.13 | 10,568.32 | 478.76 |
| Offload, verification batch 8 | 3,807.72 | 4,002.69 | 190.29 |
| Offload, prefill batch 256 | 43,424.54 | 44,535.56 | 2,178.02 |

A hot offload call was about 56 µs slower than fully resident routing in the large BF16 replay. It still reads IDs on the CPU, resolves the cache and uploads slot metadata. It issues two traced copies on a hit-only top-8 call and transfers zero weight bytes. The first ID read is a dependency for demand fetching. No future-token prediction is assumed. The high p95 when the hot set moves is significant. For prefill, a layer with 256 large experts needs about 2.39 GiB to stay fully resident, and using that space when available avoids streaming most of the layer per call.

## Capacity and reproduction

The [capacity exercise](../scripts/m2b_capacity.py) holds 14 independently initialized synthetic layers of 256 large experts each. CPU packing uses an iterator in router order with one pinned destination per layer. The test regenerates only the selected raw bytes for the independent FP32 check. It exercises eight cold fetches then a new permutation of those eight IDs with different inputs and coefficients on each layer. This is a capacity and correctness test, with no speed claim for an entire model.

The [first capacity run](m2b_results/capacity-ce70011.log) and [final capacity run](m2b_results/capacity-a68c191.log) each held 35,936,796,672 bytes (33.47 GiB) of pinned tensor payload simultaneously, exceeding the device's reported 34,242,297,856 bytes. The payload excludes host allocator reserves and temporary buffers. The default cache and staging allocation totals 229.5 MiB per layer or 3.145 GiB for all 14. All 28 cold and warm outputs passed on both runs. Peak XPU allocated memory including reference tensors was 3.409 GiB. The [regression suite](m2b_results/tests-a68c191.log) includes CPU packer versus XPU byte layout, non-default streams, empty caches, small windows, invalid IDs, stale weights, independent outputs and failure recovery.

See the [usage and replay commands](../README.md#changing-expert-ids-and-host-offload-m2-b). Rebuild this exact scoreboard from the archived JSON on the main checkout with the following command.

```bash
d=benchmarks/m2b_results
python scripts/m2b_scoreboard.py "$d"/score-20261217T102118Z \
  "$d"/score-20261217T102655Z/offload-copy \
  "$d"/score-20261217T102717Z/offload-dma \
  "$d"/score-20261217T102827Z/offload-ahead \
  "$d"/score-20261217T102927Z/offload-pipeline \
  "$d"/score-20261217T103424Z/offload-meta \
  --merged "$d"/merged-score-20261217T103632Z
```
