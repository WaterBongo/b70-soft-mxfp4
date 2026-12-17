# M4-B · Qwen4-35B-A3B feasibility on a single B70

**Stop at the architecture decision.** A text-only, expert-offloaded deployment looks plausible on paper. The existing Qwen3 forward pass cannot faithfully execute the Qwen4 text decoder. A separate implementation and independent reference are needed before claiming generation, accuracy or tokens/s. The `m4-verified` tag stays on Qwen3 at `096ddee`.

## What was checked

After tagging M4-A, the B70 read the [pinned model configuration](https://huggingface.co/intel-ai/Qwen4-35B-A3B-MXFP4-AutoRound/blob/e93758b012550e2cdbfa338fde7f70b305f05ebc/config.json), [index](https://huggingface.co/intel-ai/Qwen4-35B-A3B-MXFP4-AutoRound/blob/e93758b012550e2cdbfa338fde7f70b305f05ebc/model.safetensors.index.json) and all 33 safetensors headers. The [inventory](m4_qwen4_inventory.json) accounts for all 63,720 tensor names and verifies every dtype, shape-derived byte length, shard assignment, contiguous offset range and total file size. It records digests of the metadata, including each header. Only 8,974,496 header bytes were requested from the weight shards. No remote model code ran. Tensor contents, nibble order and actual scale values still require verification from weight payloads.

All 40 × 256 routed experts have three packed projection pairs. Gate and up each store U8 [512,1024] with U8 [512,64] scales. Down stores U8 [2048,256] with U8 [2048,16] scales. H=2048, I=512 and top-k=8 match M2's shape requirements. Each packed expert is 1,671,168 bytes. This part is a promising reuse point for M2.

## Memory budget

| Component | GiB |
| --- | ---: |
| All tensor payloads | 43.301 |
| Vision tower excluded for text | 0.832 |
| Optional multi-token prediction branch excluded for greedy | 1.599 |
| **Text and language head, excluding both above** | **40.870** |
| Of that, MXFP8 n-gram embeddings and scales | 19.670 |
| Of that, all packed routed experts | 15.938 |
| Of that, other text weights | 5.263 |
| Text with all routed experts removed | 24.933 |
| 16 cache slots and two 4-expert staging windows per layer | 1.494 |
| **Estimated static GPU weights with capped experts** | **26.427** |

The 43.31 GiB figure includes headers. Even omitting vision and multi-token prediction leaves more text weights than the card's 31.89 GiB. Keeping compressed n-gram tables resident and staging routed experts would leave roughly 5.46 GiB for recurrent state, KV, indexer state, temporary tensors, allocator margins and runtime. This is a capacity estimate. It excludes model-loading peaks. It assumes a loader that never expands the whole 20.48-billion-entry n-gram table to BF16. The pinned CPU expert bank would require approximately 15.94 GiB.

## Decisions needed before bring-up

1. **Implement a separate Qwen4 text decoder.** The nested `qwen4_moe_text` configuration alternates 30 Gated DeltaNet layers with 10 indexed full-attention layers. Linear attention needs convolution and recurrent state. Full attention has 16 query heads, two KV heads, dimension 256, partial rotary embeddings and output gating. There are hyper-connections and a separately gated shared expert in every block. The [Qwen3 runner](../mxfp4_infer/model.py) uses a single residual stream and static attention KV for all layers. Changing prefixes and tensor dimensions would omit required computation. Rewinding a KV cursor alone cannot roll back recurrent state.
2. **Implement the n-gram lookup before memory testing.** All 128 PLE tables use F8_E4M3 [1250028,128] plus U8 [1250028,4] group scales. Keep these tables compressed, reproduce the token-history hashing and selected-row dequantization, and validate offsets, causal convolution and mixing. Start with device-resident tables and M2-B expert streaming. The [Intel model card](https://huggingface.co/intel-ai/Qwen4-35B-A3B-MXFP4-AutoRound/blob/e93758b012550e2cdbfa338fde7f70b305f05ebc/README.md) describes a patched serving path and validates resident PLE on different hardware.
3. **Choose the reference precision contract.** The checkpoint advertises dynamic 4-bit input quantization for routed experts. M2's validated W4A16 path keeps activations in BF16. The recommended first experiment is explicitly weight-only, against a dequantized BF16 reference from the same checkpoint. Faithfully reproducing the published W4A4 path is a separate activation-quantization project. The installed Transformers 4.57.6 registry has neither `qwen4_moe` nor `qwen4_moe_text`. Establish the independent reference in an isolated environment, without changing the verified B70 environment.

Start any implementation in a separate worktree with locked tests of the tokenizer, n-gram lookup, recurrent and indexed blocks, shared and routed paths, cache transitions, all-layer logits and spill allocation. A measured memory check is required before choosing a context length. There is no Qwen4 performance or parity claim in this inspection.

## Reproduce the metadata inspection

```bash
cd ~/b70-mxfp4
source ./env.sh
sha256sum -c scripts/qwen4_inventory.sha256
python -B scripts/m4_qwen4_inventory.py
git diff --exit-code -- benchmarks/m4_qwen4_inventory.json
```
