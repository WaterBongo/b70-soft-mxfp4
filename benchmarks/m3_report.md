# Qwen3-30B-A3B on one Intel Arc Pro B70

The merged weight-only runner generated **108.3 tokens/s at batch one** after a 128-token prompt. With eight requests the aggregate rate was **506.1 tokens/s**. Peak resident tensor allocation across the tested shapes reached **17.68 GiB**. The capped host-backed configuration used **5.69 GiB** at batch one and generated **44.4 tokens/s**.

These are single-device measurements from build `7af6b63` using the real [Intel AutoRound checkpoint](https://huggingface.co/intel-ai/Qwen3-30B-A3B-Instruct-2507-MXFP4-Mixed-CT-AutoRound/tree/c4b3dbe18eeff69eebc02b243b190ab44cbcb3fd). All 48 layers, the actual router and the 151,936-way language head run on every generation step. Experts retain MXFP4 weights. Attention expands from MXFP8 to BF16 at load time. Activations use BF16. The [audit](m3_audit.md) explains the reference, precision differences and exact gates. [CLI instructions](../README.md#real-model-inference-m3) cover both modes.

## End-to-end performance

| Placement | Batch | Prompt tokens per row | TTFT ms | Decode tokens/s | Steps/s | Peak allocated GiB | Peak reserved GiB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Resident | 1 | 128 | 34.32 | 108.34 | 108.34 | 17.31 | 17.49 |
| Resident | 1 | 512 | 85.62 | 104.22 | 104.22 | 17.41 | 17.56 |
| Resident | 1 | 2048 | 317.07 | 92.88 | 92.88 | 17.68 | 17.83 |
| Resident | 8 | 128 | 149.95 | 506.10 | 63.26 | 17.61 | 17.83 |
| Capped | 1 | 128 | 204.61 | 44.43 | 44.43 | 5.69 | 6.24 |
| Capped | 8 | 128 | 412.08 | 119.32 | 14.91 | 5.99 | 6.37 |

[Resident samples](m3_results/main-20261217T110627Z/timing.json) and [offload samples](m3_results/main-20261217T110627Z/timing-offload.json) include token IDs, prompt hashes, peak allocator counters, KV positions, submissions and wall durations. TTFT starts from token IDs on XPU with an allocated cache and ends after the first greedy selection and device synchronization. It excludes model load, tokenization, allocation and text rendering. Each decode interval feeds back 16 additional greedy tokens per row, includes the last synchronization and counts all rows. The fixed-length replay keeps going through EOS. Prompt sizes refer to exact tokenizer lengths of generated report-style texts. Batch eight uses eight distinct rows. The cache is static within each run.

Resident rows show medians of five measured replays after two warmups. Offload uses three after one. Each independent replay flushes 64 MiB and synchronizes before timing. The weight cache persists, while KV position rewinds. The resident 128-token batch-one samples ranged from 108.04 to 108.48 tokens/s. Allocator peaks include the test buffers and retained logits. They exclude driver memory and host memory.

## Accuracy on the real checkpoint

| Execution | Max absolute logit difference | Mean absolute difference | Mean cosine | Mean KL in nats | Top-1 | Exact top-five set | Top-five IDs shared |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| [Resident](m3_results/main-20261217T110627Z/parity.json) | 0.6875 | 0.09839 | 0.999776 | 0.001074 | 8/8 | 7/8 | 39/40 |
| Resident, cached last token | 1.0000 | 0.11115 | 0.999641 | 0.000464 | 8/8 | 8/8 | 40/40 |
| [Offload](m3_results/main-20261217T110627Z/parity-offload.json) | 0.7500 | 0.09947 | 0.999640 | 0.001354 | 8/8 | 7/8 | 39/40 |
| Offload, cached last token | 0.8125 | 0.10964 | 0.999700 | 0.001700 | 8/8 | 8/8 | 40/40 |

These are eight chat prompts at the fixed seed. All comparisons use full 48-layer BF16 reference logits. In the separate fresh-seed run, resident matched eight of eight top tokens and offload matched seven. For the latter, “We” and “To” traded first and second place. This is a small parity sample with different arithmetic and independent routing, so exact token agreement on arbitrary prompts is not guaranteed.

On identical real activations the isolated layer-zero MoE relative L2 was 0.00000319 resident and 0.00000309 offloaded. Both layer-zero logit probes matched top one and the complete top-five set for every prompt. Across all 48 isolated comparisons the largest relative L2 was 0.0000277 against the 0.001 limit. The [audit](m3_audit.md) distinguishes these local results from accumulated hidden-state differences and includes the batched and long-context checks.

## Where memory goes

The tensor inventory is 17,606,012,928 bytes (16.397 GiB) before expansion. The same 30,532,122,624 parameters as BF16 require 61,064,245,248 bytes (56.871 GiB), exceeding the B70's 31.89 GiB reported capacity even before KV or workspaces. The raw weight saving is 40.474 GiB. The runtime holds about 17.21 GiB of resident weights after expanding attention. No full-BF16 allocation was attempted. The full BF16 reference streams one layer at a time.

Offload pins all expert rows in host RAM. There are 16 hot slots plus two four-expert staging windows per layer. Each expert uses 2,506,752 bytes including scales. The resulting GPU expert budget is 2.689 GiB across all 48 layers, versus 14.344 GiB in full residency. This caps expert storage. Attention, embeddings, the language head, KV and scratch are additional. The offload decode replays averaged 179.1 transferred experts per batch-one step and 981.8 per batch-eight step across all layers. Expert IDs still visit the CPU in this mode. Keeping this checkpoint resident is faster when memory permits.

## Head-to-head comparison

| First transformer block, tokens | Eager BF16 µs | Resident µs | Speedup |
| --- | ---: | ---: | ---: |
| 1 | 1,026.60 | 223.43 | 4.59× |
| 8 | 3,384.88 | 449.98 | 7.52× |
| 128 | 7,413.11 | 863.41 | 8.59× |

The [first-block comparison](m3_results/main-20261217T110627Z/parity.json) uses the same embeddings and real first-layer weights for both implementations. It times attention, normalization, routing, gate, up, SiLU, down and residuals. The reference is eager PyTorch with an explicit host loop over active experts, using dequantized BF16 weights already on XPU. Its host scheduling contributes to the difference. Each result is the upper median of ten synchronized, flushed calls after two warmups. These ratios apply to this block and implementation only.

## Optimization results

| Implementation | Batch 1 at 128 | Batch 1 at 512 | Batch 1 at 2048 | Batch 8 at 128 |
| --- | ---: | ---: | ---: | ---: |
| [Separate projections](m3_results/m3-base-20261217T105752Z/timing.json) | 47.47 | 48.62 | 49.70 | 356.05 |
| [Combined QKV and shared decode KV](m3_results/m3-qkv-20261217T105840Z/timing.json) | 54.78 | 54.14 | 54.40 | 410.78 |
| [Fused SYCL normalization, rotary and KV writes](m3_results/m3-fused-20261217T105930Z/timing.json) | 107.83 | 103.55 | 92.21 | 499.36 |
| [Fused with native buffer checks](m3_results/m3-checked-20261217T110051Z/timing.json) | 108.30 | 104.06 | 92.56 | 501.04 |
| [Final bounded top-k](m3_results/main-20261217T110627Z/timing.json) | 108.34 | 104.22 | 92.88 | 506.10 |

Values are aggregate tokens/s. The combined projection cuts three linear calls to one. At decode the eight queries sharing a KV head attend to the same live prefix without expanding the cache. The fused version also combines normalization with the residual and writes rotated keys and raw values directly to static storage. At 128 tokens and batch one the baseline host took 21.00 ms per step to submit work. The merged runner took 7.55 ms per step to submit, with 9.23 ms per step elapsed. CPU submission overlaps device execution. Bounding the top-k launch eliminated register spills at the cost of increasing 2,048-token TTFT from 294.59 ms on the initial merge to 317.07 ms.

## Component diagnostics

| Mode, batch × prompt | Dense ms | Attention and KV ms | Router and MoE ms | Other ms | Instrumented stream ms |
| --- | ---: | ---: | ---: | ---: | ---: |
| Resident 1 × 128 | 6.39 | 1.37 | 6.31 | 2.11 | 16.18 |
| Resident 1 × 512 | 6.37 | 1.33 | 6.24 | 2.09 | 16.04 |
| Resident 1 × 2048 | 5.75 | 2.35 | 5.88 | 2.22 | 16.20 |
| Resident 8 × 128 | 5.19 | 0.82 | 9.94 | 1.07 | 17.02 |
| Capped 1 × 128 | 7.51 | 0.99 | 48.81 | 1.48 | 58.79 |
| Capped 8 × 128 | 6.94 | 0.90 | 71.64 | 1.17 | 80.64 |

Each row is a separate decode step with per-segment stream events. Dense includes the language head. Other covers embedding, residuals, outer norms and selection. MoE includes scheduling and transfer dependencies. Frequent event recording adds overhead and captures queue gaps. For example, 16.18 ms instrumented for the first row compares with 9.23 ms uninstrumented. The diagnostic does not enter the speed table. Longer contexts increase attention cost, and offload makes expert movement the largest cost.

## CPU overhead and generated outputs

The [resident thread profile](m3_results/main-20261217T110627Z/diagnostics.json) sampled eight greedy decode calls with cProfile and a CPU thread clock. At batch one after 128 tokens, exclusive runner Python time averaged 2.59 ms per step, other Python frames 0.71 ms and native functions 7.71 ms. At batch eight these were 2.64, 0.74 and 8.04 ms. The [offload thread profile](m3_results/main-20261217T110627Z/diagnostics-offload.json) recorded 8.80 ms of runner Python at batch one and 18.18 ms at batch eight. Profiling adds overhead and the thread clock excludes blocked time. These values are diagnostic and cannot be added to the device intervals.

The CLI uses the local chat template and tokenizes function schemas. [Resident generation](m3_results/main-20261217T110627Z/examples.json) and [offload generation](m3_results/main-20261217T110627Z/examples-offload.json) include prompts, generated text, untrimmed token IDs and stop information. The tool example only emits a proposed call. It does not invoke a service.

Both modes completed each example at EOS with the same visible text. The generated Python implements `is_even(n)` as `n % 2 == 0` and includes two assertions. The arithmetic response gives 49 apples from 37 − 12 + 3 × 8. The function call requests `get_weather` for Kyoto in Celsius.
