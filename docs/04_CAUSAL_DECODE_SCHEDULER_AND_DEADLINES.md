# Compressed Plug Streamer (`CPS`) — Within-Token Causal Decode Scheduler & Nonlinear Deadlines

- **Repository:** `Jadon-Fox/compressed-plug-streamer` (GitHub Project 6)
- **Historical Lineage Tombstone:** Migrated and renamed from Project 6 `GLINT` (`CAUSAL_DECODE_SCHEDULER_2026-11-09`, GitHub Project #6 issues `#111/#112/#113`), updated to `CPSPIN01` v2 / `CPSMDL01` primitives while preserving all pre-registered causal scheduling hypotheses and `falsifyIf` gates.

---

## 1. Actual Within-Token Dependency Graph & Nonlinear Deadlines

The compiler and runtime know the static Transformer operation graph in advance, **but** do not know which dynamic folded-column bitplane plugs (`plug_hi4`, `plug_lo3`, `plug_fp32_tail16`, `CpsOutlierPatch8`) will dominate numerically at token `t` until live activations materialize.

*(Note: Columns baked natively in-layer at export time via `CPS_COL_BAKED_FLAG` are already resident inside the layer base slab at full `BF16`/`FP32` precision and carry zero dynamic prefetch dependency.)*

| Consumer Projection | Canonical Input Available When | Earliest Structural Dependency | First Exact Current-Input Selection | Latest Lawful Plug Deadline (Before Nonlinearity) |
| --- | --- | --- | --- | --- |
| **Layer `L` `qkv_proj`** | Post-input `RMSNorm` | Before Layer `L` (known shape `[QKV, H]`) | Immediately after `in_norm` | **Before** final `Q/K/V`, `RoPE`, attention `softmax`, and canonical `KV` write |
| **Layer `L` Causal GQA** | Completed `Q` and cached `K/V` | Static sequence position & GQA layout | After `Q/K` pre-softmax scores | **Before** online-softmax output is consumed by `o_proj` |
| **Layer `L` `o_proj`** | Attention output (`after softmax * V`) | Attention head layout known | Immediately after attention combine | **Before** residual addition and `post_norm` (`RMSNorm`) |
| **Layer `L` `gate_up_proj`** | Post-attention normalized residual | Known shape `[2*I, H]` | Immediately after `post_norm` | **Before** `SwiGLU` (`SiLU(gate) * up`) |
| **Layer `L` `down_proj`** | Canonical `SwiGLU` activation | Known shape `[H, I]` | Immediately after `SwiGLU` | **Before** residual addition and Layer `L+1` `in_norm` |
| **Layer `L+1` `qkv` & `MLP`** | Corresponding `L+1` normalized inputs | Operation graph known | After `L+1` inputs materialize | **Before** their respective Layer `L+1` nonlinear consumer deadlines |

Early residuals, folded base previews (`cps_pointer_rmsnorm_mag_kernel`, `cps_pointer_swiglu_mag_kernel`), pre-softmax `Q/K` affinities, prior tokens (`W=8` recency bitset), and prior-layer states are **causal predictors** for upcoming folded-column demand — never guaranteed current-input oracle data. Any mismatch between early predicted tiers `P_pred` and canonical-input tiers `P_exact` is resolved by `cps_reconcile_pointer_miss_delta` (`P_exact \ P_pred`).

---

## 2. Pre-Registered Causal Scheduling Hypotheses & `falsifyIf` Contracts

### H-R2-1: Causal Earlier Signals Rank Future Folded-Column Plug Demand
- **Test:** At each layer and projection, record when each candidate pointer signal (static costate + `W=8` recency, prior token, prior layer, folded preview `RMSNorm`/`SwiGLU`, and early pre-softmax `Q/K` affinity) becomes available relative to the earliest `dma_stream` prefetch launch; record current-input oracle top-`k` strictly offline. Compare top-`|c|` landing-effect coverage, lead time, `Zone 1B` SRRIP cache misses, and Two-Leg Dense-Teacher LTT flips at matched transferred H2D bytes on held-out prompts.
- **`falsifyIf`:** Predictive pointer signals offer zero useful lead time at the required byte budget, or missed critical plugs cause Two-Leg Teacher LTT decided flips (`> Delta`) despite nominal top-`k` overlap.

### H-R3-1: Contiguous Burst DMA Transport Improves Throughput Without Changing Arithmetic
- **Test:** Hold selected `(col_k, tier)` channel sets and sequential `k = 0..K-1` `__fmaf_rn` (`RI-004`) summation order identical across: (A) per-column `cudaMemcpyAsync` slot staging, (B) contiguous host-packed `16 MiB` burst DMA slab + GDDR6 scatter, and (C) lossless `IBP-RLE` stream transfer + on-GPU RLE unpack. Record PCIe transaction sizes, fresh H2D bytes, `Schema M4` `%clock64` active clocks, and peak VRAM (`<= B`).
- **`falsifyIf`:** Grouping increases fresh bytes or `Zone 1B` working-set pressure enough that end-to-end token decode is not faster under identical `0-ULP` arithmetic.

### H-R3-2: Graduated Broad-to-Narrow Prefetch Cone (`l+2 -> l+1 -> l`) Is a Net Win
- **Test:** Stage a broad candidate plug set early using causal `l+2` / Layer-0 / `Q/K` signals into bounded `Zone 1B` SRRIP + `SpillArena` slots, then narrow to `P_exact` once canonical input activations materialize (`cps_reconcile_pointer_miss_delta`). Compare against non-speculative local selection at identical `VRAM <= B`.
- **`falsifyIf`:** Early pointers arrive too close to the nonlinear deadline, speculative overfetch (`M4.4` `speculative_or_pruned_bits`) saturates PCIe, or `Zone 1B` eviction pressure degrades `W=8` hit rate.

### H-R4-1: Persistent Linear Accumulator Retention Enables Immediate Ephemeral Plug Release
- **Test:** On identical canonical input `x`, verify `0.0-ULP` parity between dense `BF16`/`FP32` GEMV and `CPS` inline bitplane inflation into persistent `FP32` output registers (`acc`), unpinning `CacheArena` / `SpillArena` plug slots immediately upon `compute_done_event` prior to the nonlinear consumer (`RMSNorm`, `softmax`, `SwiGLU`).
- **`falsifyIf`:** Any reassociation violates `0-ULP` full-plug parity or Two-Leg Teacher LTT gates, any nonlinear consumer commits before all selected plugs accumulate, or any slot is overwritten prior to `compute_done_event`. *(Status: **DEMONSTRATED** on `Ms-2080` `sm_86` in `test_cps_gpu` and `cps_cli --self-test`.)*

### H-R4-2: Explicit MLIR Async Graph Transformation Improves Decode Over Manual Stream Scheduling
- **Test:** Once multi-layer async pointer overlap is established over `DeviceContext` / CUDA streams, apply one explicit MLIR async dependency/tiling pass and measure before/after same-bundle, same-prompt decode (`total_h2d_bytes`, `Schema M4` `%clock64`, register count `<= 38`, `VRAM <= B`, and Two-Leg Teacher LTT).
- **`falsifyIf`:** The MLIR transformation introduces unsupported hardware assumptions on `sm_86` / `sm_75`, alters numerical outputs, or yields zero end-to-end gain. *(Status: **`0x07 OPEN`** — explicitly unclaimed until measured.)*
