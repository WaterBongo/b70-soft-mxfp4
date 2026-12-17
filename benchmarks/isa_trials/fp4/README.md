# MXFP4 loop inspection

[Before](before.csv) covers `433dc17`. [After](after.csv) covers the verified kernel build at `fba3d77`. The [counter](../../../scripts/isa_fp4.py) checks each Xe2 assembly file against IGC's whole-kernel `.instCount`, then counts the blocks from each back-edge target through the source block, including the branch, DPAS and sync instructions. It reports only loops containing DPAS. A kernel can have several such loops, and the same MoE source is built into two extensions. The counts describe static code size. They do not measure cycles, dynamic executions or stall time.

| BF16 K=32 work per subgroup | M5 instructions | M5 mul / macl | ISA instructions | ISA mul / macl |
|---|---:|---:|---:|---:|
| Dense decode, 1 row | 204 | 16 / 16 | 189 | 0 / 0 |
| Dense decode, 8 rows | 214 | 17 / 17 | 197 | 0 / 0 |
| Qwen gate + up, 1 row | 386 | 32 / 32 | 353 | 0 / 0 |
| Qwen down, 1 row | 201 | 16 / 16 | 184 | 0 / 0 |
| Prefill, 32 × 16 | 244 | 17 / 17 | 224 | 0 / 0 |
| Prefill, 64 × 16, 128 GRFs | 291 | 17 / 17 | 271 | 0 / 0 |

The extra multiply pair in the 17-pair rows is address arithmetic. The final BF16 code eliminates both instructions in all 58 DPAS loops across dense decode, prefill and both MoE extensions. FP16 decode retains its floating-point rescaling multiply.

## First BF16 pair in 1-row dense decode

Selected operations from block B010, with interleaved independent operations and compiler comments omitted. The signed 16-bit shift broadcasts each nonzero flag across its own halfword. A SIMD16 subgroup processes 32 halfwords. Each magnitude-plus-seven nibble is at most 14. No borrow or carry can cross from the low halfword into the high one.

```diff
-    and (16|M0)   r38.0<1>:d   r33.0<1;1,0>:d    524296:d         {I@3}
-(W) mul (16|M0)   acc0.0<1>:d  r38.0<1;1,0>:d    r30.0<2;1,0>:uw {I@3}
-    macl (16|M0)  r38.0<1>:d   r38.0<1;1,0>:d    r30.0<1;1,0>:d  {Compacted}
+    shl (16|M0)   r37.0<1>:d   r29.0<1;1,0>:d    12:w             {Compacted,I@3}
+(W) asr (32|M0)   r38.0<1>:w   r37.0<1;1,0>:w    15:w             {I@3}
+    and (16|M0)   acc2.0<1>:d  r38.0<1;1,0>:d    acc0.0<1;1,0>:d {I@7}
```

## Prefill

The old 256-GRF wide kernel had its own unpacker. Its BF16 64 × 32 loop had 837 static instructions. The ordinary path executed B005 + B006 + B008 (63 + 251 + 206 = 520) with no multiply pair. The high-scale fallback swapped in B007 (317 instructions including 32 multiply pairs), totaling 586. FP16 had 333 instructions. Both used 32 DPAS operations.

With only 128 GRFs, the old tile would consume the entire budget on FP32 accumulators. The new 64 × 16 tile uses 64 accumulators and 16 DPAS operations. For BF16, eight adjacent subgroups prefetch disjoint 8-row slices of the same 64-row panel two K blocks ahead. For FP16, up to sixteen subgroups share the panel and look ahead one block. Two tiles cover the same work in 542 BF16 or 360 FP16 static instructions. A shorter single-tile loop alone cannot establish a speedup. A two-panel lookahead trial spilled 1,600 and 3,008 bytes in IGC and was rejected before timing. A trial widening small split-K groups exceeded their 64-column shared-memory layout and failed the correctness gate. The retained 32-row path caps groups at four column subgroups.

The [control](before.log) and [trial](trial.log) are exploratory standalone prefill runs using `scripts/score.py "$PWD" prefill score` and the locked timer under the GPU lock. The trial used the first 128-GRF candidate. The final FP16 tuning reduced sync instructions from ten to eight and loop length from 182 to 180. The full benchmark runs in the [ISA report](../../m5_isa_report.md) take precedence over these trial medians.

## Recount after rebuilding

Run in each checkout with its original IGC dumps.

```sh
python3 scripts/isa_fp4.py decode="$(cat build/decode/dump_path)" \
  moe="$(cat build/moe/dump_path)" dynamic="$(cat build/dynamic/dump_path)" \
  prefill="$(cat build/prefill/dump_path)"
```
