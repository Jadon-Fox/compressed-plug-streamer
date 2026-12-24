# Project 6 — Compressed Plug Streamer: Canonical Architecture (`CPSPIN01` / `CPSMDL01`)

> **Historical Lineage Tombstone (`Formerly GLINT`):** Project 6 (`https://github.com/users/Jadon-Fox/projects/6`) was originally incubated under `GLINT` (`Jadon-Fox/glint`, frozen intact at `fb8aeb9` as a historical receipt archive). Its clean-room reversible `0-ULP` model-compression, `3-Zone` RAM-to-VRAM plug-streaming, and activation-pointer prefetch architecture lives in `Jadon-Fox/compressed-plug-streamer` (see [`docs/00_NAMING_AND_GLINT_TOMBSTONE.md`](docs/00_NAMING_AND_GLINT_TOMBSTONE.md) and the revelatory mechanism series starting at [`docs/01_BASE_MECHANISMS_AND_DISJOINT_PRIMITIVES.md`](docs/01_BASE_MECHANISMS_AND_DISJOINT_PRIMITIVES.md)).

## 1. Governing Principle: Reversible Compressed Model Streaming (Not Lossy Quantization)

Lossy quantization discards exponent and mantissa bits permanently so weights fit inside GPU VRAM. **Project 6 (`compressed-plug-streamer`)** decouples **stored model capacity** (pinned system RAM) from **active GPU VRAM working-set residency** (`VRAM <= B`) while preserving exact `0-ULP` reconstruction up to the pretrained `BF16` (`1+8+7`) or `FP32` (`1+8+23`) teacher.

### 1.1 In-Layer Native Baking + Octave-Anchored Reversible IEEE Bitplane Decomposition (`CPSPIN01`)

For each linear weight matrix $W \in \mathbb{R}^{N \times K}$ stored column-major by input channel $k \in [0, K)$ with `32 B` GDDR6-sector row padding $N_{\text{pad}} = (N + 63) \ \& \ \sim 63$:

0. **Compile / Export-Time In-Layer Native Baking (`col_map[k] & 0x80000000`):** High-sensitivity / outlier-heavy columns (or entire layers, guided by offline terminal logit-margin adjoint costates) are left **baked directly inside the layer's contiguous base slab at native IEEE `BF16` (`2 B/w`) or `FP32` (`4 B/w`)** at model-build time. Baked weights carry **zero plugs, zero outlier patches, zero cache ways, zero pointer scoring, and zero runtime heavy-hitter tracking or descriptor bandwidth** — they execute natively inside the layer during both draft and verify.
1. **Per-Folded-Column IEEE Exponent Anchor (`e_max[f]`):** For the remaining $K_{\text{fold}} = K - K_{\text{baked}}$ compressible columns, exact maximum normal biased exponent $e_{\max}[f] \in [7, 254]$ (1 byte per folded column; zero floating-point absmax multiplication drift).
2. **Tier 0 — `base4` (`4 bits/weight`):** Sign bit + 3-bit exponent offset $\Delta e = e_{\max}[k] - e \in \{0,\dots,6\}$ (code `7` = exact zero / sub-window tail). Directly navigable as an IEEE float without any lookup table.
3. **Tier 1 — `plug_hi4` (`+4 bits/weight`):** Top 4 `BF16` mantissa bits (`m[6:3]`) inside the hot 7-octave window, or $+14$ extended lower octaves (`21` total octaves) when code `7` is active.
4. **Tier 2 — `plug_lo3` (`+3 bits/weight` packed on disk / `plug_lo4` aligned in flight) + Sparse `CpsOutlierPatch8`:** Bottom 3 `BF16` mantissa bits (`m[2:0]`) plus exact IEEE patches for out-of-window elements (`< 0.6%` on trained weights) and non-zero subnormals/specials. Reconstructs **`0-ULP` bitwise-identical IEEE `BF16`** across all `65,536` 16-bit patterns (`~11.13–11.95 bits/weight` with lossless PackBits `IBP-RLE`).
5. **Tier 3 — `plug_fp32_tail16` (`+16 bits/weight` for `FP32` checkpoints):** Lower 16 IEEE `FP32` mantissa bits (`m[15:0]`), reconstructing **`0-ULP` bitwise-identical IEEE `FP32`** across all $2^{32}$ patterns (`~27.30–28.94 bits/weight`).

Because every column is encoded independently without cross-column Optimal Brain Surgeon (OBS) coupling, progressive partial-channel and partial-tier refinement is **20/20 monotone** (eliminating the `6/20` non-monotone cancellation failures of single-precision OBS-compensated holes). Pre-quantized `NF4` / `bitsandbytes` checkpoints fail closed with **`CPS_EXIT_NF4_REQUANT_BLOCKED` (`exit 5`)**.

---

## 2. Two-Boundary 3-Zone RAM-to-VRAM Streaming Topology (`VRAM <= B`)

### Boundary 1: NUMA-Pinned Host DDR4 $\to$ Bounded Moving GPU VRAM (`VRAM <= B`)

- **Regime 1 (`CPS_REGIME1_RESIDENT_BASE`):** Full `4-bit` navigable base remains in VRAM; progressive plugs stream on demand from NUMA-pinned host DDR4.
- **Regime 2 (`CPS_REGIME2_MASSIVE_ROLLING_ALL`):** When even the `4-bit` base exceeds GPU VRAM (e.g., `14B–70B+` on `8 GB sm_75` / `12 GB sm_86` backed by `128 GB` ECC DDR4), both base slabs and plugs reside in system RAM and double-buffer through a bounded VRAM ring under a hard `VRAM <= B` ceiling.
- **Regime 3 (`CPS_REGIME3_THREE_ZONE_HYBRID`):**
  - **Zone 1A (Resident Layer Bases with In-Layer Baked Weights):** Early high-costate layers' contiguous base slabs + all layers' attention (`qkv`, `o`) base slabs (containing both their natively baked `BF16`/`FP32` columns and `4-bit` folded columns) remain resident in VRAM (`0` PCIe bytes/token on base/draft passes).
  - **Zone 1B (Moving Conditional Plug Pool):** `WAYS=16` **2-bit SRRIP** `CacheArena` (`rrpv=1` for `W=8` recency-hot channels, `rrpv=2` for cold channels, `rrpv=0` on hit) paired with a conflict-free linear `SpillArena` (`pin_conflicts == 0`), addressed by compact `4-byte` `uint32_t` plug-slot words (`0 B` H2D descriptor transfer when no dynamic plugs are active).
  - **Zone 2 (KV State & Chunked Vocabulary Head):** Canonical KV + isolated disposable preview KV (canonical tamper fails closed with **`exit 4`**) + double-buffered chunked `lm_head` + opt-in `--audit-kv-velocity`.
  - **Zone 3 (Async Rolling MLP Ring):** Double-buffered rolling MLP (`gate_up`, `down`) ring staged via `0-SM` Copy-Engine `cudaMemcpyAsync` (`cudaEventDisableTiming`, `0` mid-token CPU synchronization stalls).

### Boundary 2: GPU VRAM $\to$ Warp Registers (`<= 38` Registers, `0` Spills)

Warp-coalesced `[K, N_pad]` loads (`>= 16 B/warp`, `32 B` GDDR6 sector aligned) inflate selected tiers directly in registers via deterministic sequential `k = 0..K-1` `__fmaf_rn` into persistent `FP32` accumulators before nonlinear deadlines (`RMSNorm`, `softmax`, `SwiGLU`), immediately unpinning transient plug slots.

---

## 3. Model-Internal Activation Pointers, Adjoint Costates & Two-Leg Teacher LTT

1. **GPU Folded Activation Pointers & Miss-Delta Set Difference:**
   - Preview `RMSNorm(x + o_base)` points to `gate_up` plug channels; preview `SwiGLU(gu_base)` points to `down` plug channels; preview `RMSNorm(x + down_base)` points to layer $L+1$ `qkv` plug channels.
   - Set-difference reconciliation (`P_exact \ P_pred`) stages only unpredicted channels, dropping `0` required plugs and transferring `0` duplicate bytes.
2. **Offline Terminal Logit-Margin Adjoint Costates & Middle-Waist Shadow Price:**
   - Exact backward-pass sensitivities $g_{l,c} = \|\partial (z_{\text{top1}} - z_{\text{top2}})/\partial y_{l,c}\|_2 > 0$ weight live channel scores $g_{l,c} |x_k| \|\Delta_{:,k}\|_2$ inside a strict continuous interior $0 < s_{\text{floor}} \le s_{l,c} \le s_{\text{cap}} < 1$ (rejecting `0.0` or `1.0` bang-bang schedules with **`exit 3`**), trimmed smoothly by the middle semantic-waist shadow price $\lambda_t$.
3. **Two-Leg Teacher Learn-Then-Test (LTT) & Schema M4 Causal Bit Telemetry:**
   - Every fidelity gate is scored against the unquantized dense `BF16`/`FP32` teacher across both Leg 1 (forced teacher prefix) and Leg 2 (free-running self-prefix + bounded KV velocity $v_{\text{KV}}$).
   - Every hardware boundary seals a `64 B` `CpsCausalBitLedgerRecord64` (`schema-m4-causal-bit-ledger-64b/1`) using hardware body clocks (`%clock64`, Ring-3 `RDPMC`, or `RDTSCP`) with `0` inner wall-clock timers.
