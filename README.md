# Fold-Unfold (`Jadon-Fox/fold-unfold`)

**Project 6 — Reversible Bitplane Model Compression to Full `0-ULP` BF16 / FP32 Fidelity via Progressive Plugs, Two-Boundary RAM-to-VRAM Streaming Topology, and Model-Internal Pointer Prefetching.**

> **Architectural Boundary:**
> 1. **Compressed, NOT Quantized:** `fold-unfold` is **not** a lossy quantization codec (`NF4`, `GPTQ`, or `4+4` Gaussian codebooks). It decomposes IEEE **BF16 (`1+8+7`)** and **FP32 (`1+8+23`)** weights into a directly navigable `4-bit` GPU fold plus progressive bitplane plugs in system RAM that reconstruct **`0-ULP` bit-exact IEEE BF16** (`~12.1 bits/weight`, `< 1.0x` lossless compression) and **`0-ULP` bit-exact IEEE FP32** (`~28.1 bits/weight`, `< 1.0x` lossless compression) before nonlinear deadlines (`RMSNorm`, `softmax`, `SwiGLU`).
> 2. **Standalone Project 6 Engine:** Completely decoupled from `Jadon-Fox/research-ledger` (`0` `SSRLDB`/`HANID` bricks or documentary custody sidecars), enforcing **Mojo 1.0 + CUDA (`sm_86` & `sm_75`) + C11/C++20** (`0` Python on runtime/eval paths).
> 3. **Supersedes `Jadon-Fox/glint`:** Replaces the legacy `Jadon-Fox/glint` repository cleanly without lossy `GLINT_CELLS` lattice baggage.

---

## Five Canonical Mechanisms

### 1. Octave-Anchored Reversible Bitplane Fold + Plug Compression (`include/fold_unfold_format.h`, `src/fold_unfold_codec.cpp`)
- **Column-Major `[K, N_pad]` `32 B`-Sector-Aligned Slabs (`FUPIN01`):** Every input channel `k` starts on an exact `32 B` GDDR6 sector boundary (`N_pad = (N + 63) & ~63`), making host-to-VRAM active-channel DMA a single contiguous span per plane while GPU warps coalesce `>= 16 B/warp` across `32` consecutive output rows.
- **Four Pointwise-Monotone Progressive Compute Tiers ($W = F_{\text{T0}} + \Delta_{\text{T1}} + \Delta_{\text{T2}} + \Delta_{\text{T3}}$):**
  - **`FU_TIER0_FOLD_4B` (`0.5 B/w`):** Directly navigable IEEE float (`sign + 7 hot octaves` anchored at `e_max[k]`, inline `±0.0f`, `0` float `absmax` lookup tables).
  - **`FU_TIER1_PROG_8B` (`1.0 B/w`):** `fold4 + plug_hi4` (`21`-octave IEEE exponent range + top `4` mantissa bits).
  - **`FU_TIER2_EXACT_BF16` (`~1.51 B/w`, further compressed via lossless IBP byte-plane RLE):** `fold4 + plug_hi4 + plug_lo4 + FuOutlierPatch8` $\to$ **`0-ULP` bit-exact IEEE BF16 across all `65,536` 16-bit patterns** (including `±0.0f`, subnormals, `±Inf`, and `NaN` payloads).
  - **`FU_TIER3_EXACT_FP32` (`~3.51 B/w`):** `Tier 2 + plug_fp32_tail16` $\to$ **`0-ULP` bit-exact IEEE FP32 across all $2^{32}$ 32-bit patterns**.

### 2. Two-Boundary RAM-to-VRAM Streaming Topology (`include/fold_unfold_topology.h`, `cuda/streaming_topology.cu`)
- **Boundary 1 (`Pinned Host DDR4 -> Bounded Moving GPU VRAM <= B`):**
  - **Regime 1 (`FU_REGIME1_RESIDENT_FOLD`):** Navigable `4-bit` fold resides in GPU VRAM while progressive bitplane plugs stream from pinned system RAM.
  - **Regime 2 (`FU_REGIME2_MASSIVE_ROLLING_ALL`):** For models whose `4-bit` fold exceeds GPU VRAM (`14B–70B+` on `8 GB sm_75` / `12 GB sm_86` + `128 GB` DDR4), both fold slabs and plugs live in pinned host RAM and stream through a double-buffered rolling fold ring + plug pool under a hard `VRAM <= B` allocator lock.
  - **3-Zone `WAYS=16` `CacheArena` + Conflict-Free `spill_arena`:** Eliminates set-associative pin collisions (`pin_conflicts == 0`) and drives `0-SM` Copy-Engine `cudaMemcpyAsync` synchronized via GPU `cudaEventDisableTiming` (`mid_token_host_syncs == 0`).
- **Boundary 2 (`GPU VRAM -> Warp Registers / Shared Memory`):** Coalesced H-TILE progressive inflation (`cuda/htile_unfold_inflate.cu`) compiled for both Ampere `sm_86` and Turing `sm_75` (`<= 38` registers, `0` bytes spill).

### 3. Model-Internal Pointer Prefetching (`include/fold_unfold_pointers.h`, `cuda/model_pointer_prefetch.cu`)
- **Birddog Intra-Layer & Cross-Layer Fold Pointing:** Folded outputs pass through fast GPU preview `RMSNorm` (`norm(x + o_fold) -> gate_up`, `norm(x + down_fold) -> L+1 qkv`) and `SwiGLU` (`silu(gate_fold) * up_fold -> down`) to emit RAM-to-VRAM channel pointers before exact compute arrives, followed by `fu_reconcile_birddog_miss_delta` set-difference gather so zero required channels are dropped.
- **Graduated Lookahead Cone & Isolated Disposable Preview KV:** Multi-step fold lookahead writes strictly to disposable `d_preview_k/v` buffers (verified against canonical KV FNV-1a64 integrity lock; tamper exits fail-closed with code `4`), backed by the `W=8` 8-plane cross-token recency bitset.
- **G-FOLD Continuous Interior Costate Weighting:** Offline BF16/FP32 adjoint sensitivities $g_{l,c} > 0$ weight live activation pointers across interior shares $0 < s_{\text{floor}} \le s_{l,c} \le s_{\text{cap}} < 1$ (`0` hot-loop solvers; binary `0.0` / `1.0` bang-bang cliffs fail closed with exit code `3`).

### 4. Persistent FP32 Accumulators, Immediate Plug Eviction & `RI-004` Column Invariance
- Partial activations accumulate deterministically in canonical `k = 0..K-1` order ($A_{k+1} = A_k + X_k(F_k + \Delta_k)$) so streamed cache/spill execution matches dense BF16 and dense FP32 GEMV at **`0.0` ULP (`CACHE_BIT_EXACT`)**, while transient plug pins release immediately before nonlinear deadlines.

### 5. Standalone `Schema M4` Hardware Causal-Bit Telemetry & Mojo 1.0 `max.gpu` Twins
- Native `64 B` `FuCausalBitLedgerRecord64` (`include/fold_unfold_causal_ledger.h`, `mojo/fold_unfold/causal_ledger.mojo`) records structural overhead, useful payload bits, physical `64 B` CPU cachelines / `32 B` GDDR6 sectors, and Ring-3 `RDPMC`/`RDTSCP` or GPU PTX `%clock64` (`G2_WARP_LEADER_GATE_SHMEM`) deltas with zero inner wall-clock calls.

---

## Quick Verification

```bash
# 1. Day-One isolation firewall (0 Python, 0 system-temp, 0 cross-project leakage, 0 wall-clocks)
make isolation

# 2. Exhaustive 65,536-pattern BF16 + 262,144-weight FP32 0-ULP + 20/20 monotonicity + UBSan/ASan
make cpu check-vnni test-cpu

# 3. CUDA sm_86 & sm_75 build + <=38-reg / 0-spill ptxas gate + live GPU & negative-control tests
make cuda-sm86 cuda-sm75 check-ptxas test-gpu test-negatives

# 4. Mojo 1.0 CPU + live max.gpu verification (inside 40-Runtime-Deps modular pixi environment)
mojo run -I mojo mojo/test_fold_unfold.mojo
```
