# Compressed Plug Streamer (`CPS`) — Scratchpad 02: Revealed Current Implementation Outline and First-Principles WHY

**Series Role:** Document 02 of 03 in the **Compressed Plug Streamer (`Jadon-Fox/compressed-plug-streamer`, Project 6)** Revelatory Documentation Series.

- **Historical Lineage Tombstone (`Formerly GLINT`):** Project 6 was originally incubated under `GLINT` (`Jadon-Fox/glint`, now frozen intact at `fb8aeb9` as a historical Wave 0–3B receipt archive). All active Project 6 reversible `0-ULP` model-compression, `3-Zone` RAM-to-VRAM plug-streaming, model-pointer prefetch, and `Schema M4` causal-bit engineering now lives in **`Jadon-Fox/compressed-plug-streamer`**. See [00_NAMING_AND_GLINT_TOMBSTONE.md](00_NAMING_AND_GLINT_TOMBSTONE.md).
- **Series Navigation:**
  - **Entry Gate (Document 01):** [01_BASE_MECHANISMS_AND_DISJOINT_PRIMITIVES.md](01_BASE_MECHANISMS_AND_DISJOINT_PRIMITIVES.md) · [Google Doc Scratchpad 01](https://docs.google.com/document/d/1EE69YaeW-IqVOTKIm3wiHBp2a9Qr72iCd7kqivsy2wA/edit) — Start there first for the plain-English base layout of each mechanism, its disjoint operation set, and what it has nothing to do with.
  - **Technical Reveal (Document 02 — This Document):** [Google Doc Scratchpad 02](https://docs.google.com/document/d/1lQIuxKOaBOlvM9S2GvRG626BrvYNLK40NiNpjWyPTQc/edit) — Reveals **how** every mechanism (`Mechanism 01` through `Mechanism 10`) is currently implemented in `Jadon-Fox/compressed-plug-streamer`, and **most importantly, WHY** physics, mathematics, and falsified alternatives forced every design choice.
  - **Master Scope & Unforgotten Ledger (Document 03):** [03_MASTER_PROJECT_OUTLINE_AND_OPEN_LEDGER.md](03_MASTER_PROJECT_OUTLINE_AND_OPEN_LEDGER.md) · [Google Doc Scratchpad 03](https://docs.google.com/document/d/1RGfho1sdOjZhdT6Ncvh5bEolLwXHmWiKJMvlwjRQ0Mg/edit) — Full reconciliation against the Project 6 Google Drive corpus (`2026-09-24` to `2026-12-24`) and the `0x07 OPEN` roadmap.

---

## 0. Architectural Premise and Governing Telos Lock

### Clean-Room Zero-Python Stack
- **`Jadon-Fox/compressed-plug-streamer`:** Implemented in **Mojo 1.0 (`max.gpu`)**, **CUDA C++ (`sm_86` & `sm_75`, `<= 34` registers, `0` spills)**, and **C11 / C++20** (`0` Python files anywhere in the repository). Realizes reversible compressed model storage and execution (`CPSPIN01` v2 / `CPSMDL01`) that reconstructs **`0-ULP` bitwise-identical IEEE `BF16` (`1+8+7`) and `FP32` (`1+8+23`)** weights inside GPU warp registers before nonlinear activation deadlines (`RMSNorm`, `softmax`, `SwiGLU`).

### Governing Telos Lock (Priority Hierarchy Override 1)
- **Capacity and `BF16`/`FP32`-Teacher Fidelity Rank Strictly Over Peak `tok/s`:** The purpose of Compressed Plug Streamer is separating **stored model weight capacity** (pinned `128 GB` system DDR4) from **permanent GPU VRAM residency** (`VRAM <= B`) while landing on the original pretrained teacher's trajectory. Hiding `100%` of PCIe latency (`0.0 ms` stall) is an optimization target, **never** a veto that justifies starving decompression bytes below teacher landing or refusing to run a `30 GB–140 GB` model on an `8 GB` or `12 GB` GPU.

---

## Mechanism 01 Revealed: Export-Time In-Layer Native Baking

### How We Currently Implement It (`include/cps_format.h`, `src/cps_codec.cpp`, `cuda/streaming_topology.cu`)
- Every linear weight matrix `W` (`rows_n x cols_k`, padded to `rows_n_pad = (rows_n + 63) & ~63` so every column nibble slice aligns to a `32 B` GDDR6 sector) partitions its `K` input channels offline at export time into `K = baked_cols_count + cols_fold`.
- `col_map[K]` (`uint32_t` per input channel) sets bit 31 (`CPS_COL_BAKED_FLAG = 0x80000000U`) when channel `k` is baked natively in-layer, storing its contiguous baked slot index `b in [0, K_baked)` in bits `[30:0]`. When bit 31 is `0`, bits `[30:0]` store the folded column index `f in [0, K_fold)`.
- Inside `cuda/streaming_topology.cu` (`cps_gpu_register_linear`), each layer's base slab is packed as **one single contiguous 64B-aligned pinned/device buffer**: `[col_map | baked_bf16_or_fp32 | e_max | base4]`.
- Inside `cuda/htile_inflate_gemv.cu` (`cps_streamed_htile_gemv_kernel`), when `CPS_COL_IS_BAKED(cmap)` is true, the warp performs **one direct coalesced native `BF16` (`uint16_t << 16`) or `FP32` (`uint32_t`) read** straight into `__fmaf_rn(xk, w, acc)` — touching `0` bitplane nibbles, `0` outlier patches, `0` `CacheArena` ways, and `0` plug-slot words.
- `cps_compute_column_plug_l2_norms` sets `col_l2[k] = 0.0f` on every baked column, and `rank_and_emit_plan` (`cuda/model_pointer_prefetch.cu`) skips `CPS_COL_IS_BAKED(h_col_map[k])` in `O(1)`.

### First-Principles WHY (And What Failed Before `58c9d07`)
- **Why Runtime "Heavy-Hitter" Sidecars Failed (`145d954 -> 58c9d07`):** An earlier build (`145d954`) extracted permanent heavy-hitter columns into separate runtime sidecar buffers (`d_perm_hi4`, `d_perm_lo4`, `d_perm_tail16`, `d_perm_patches`) and uploaded a `64-byte` `CpsDeviceColDesc64` descriptor per column (`64 B * K`) over PCIe on every linear call — even on base/draft passes.
- **Why Export-Time In-Layer Baking Wins Unconditionally:** If an input channel (such as a chronic Transformer activation-outlier channel or high-costate early projection slice) needs full `BF16`/`FP32` fidelity on every token anyway, decomposing it into `4-bit` base + `4-bit` hi + `4-bit` lo + `8 B` outlier patches and reassembling it at runtime via sidecar pointers burns *more* bytes, *more* descriptors, and *more* registers for zero compression benefit. Leaving those columns natively baked inside the layer slab at export time cut measured `sm_86` runtime `total_h2d_bytes` by **`-29.0%`** (`10,531,696 B -> 7,472,696 B`), cut peak VRAM by **`-529.6 KB`**, reduced `kv_velocity_err_max` by **`-16.4%`** (`0.043542 -> 0.036423`), and dropped base/draft descriptor H2D traffic to **`0 B`**.

---

## Mechanism 02 Revealed: Octave-Anchored 0-ULP Bitplane Compression and IBP-RLE

### How We Currently Implement It (`include/cps_format.h`, `src/cps_codec.cpp`, `mojo/cps/bitplane.mojo`)
- Operates directly on raw IEEE-754 bit fields (`BF16 = 1 sign + 8 exp + 7 mantissa`; `FP32 = 1 sign + 8 exp + 23 mantissa`) with **zero floating-point scale division or rounding drift**.
- **Per-Folded-Column Anchor `e_max[f]` (`1 B/col`):** Maximum normal biased exponent `e in [7, 254]` across row elements in folded column `f`.
- **Tier 0 — `base4` (`4 bits/weight`):** `bit 3 = IEEE sign`; `bits [2:0] = code3 = e_max[f] - e` for weights within the top `7` exponent octaves (`0..6`), or `code3 = 7` for zero / sub-window weights. Directly computable as a valid IEEE float (`sign | ((e_max - code3) << 23)`) with **zero lookup tables**.
- **Tier 1 — `plug_hi4` (`+4 bits/weight`):** Holds top 4 mantissa bits `m[6:3]` when `code3 < 7`. When `code3 == 7`, `hi4 in 1..14` encodes `+14` extended lower exponent octaves (`e_ext = e_max - (6 + hi4)`), spanning **`21` dynamic exponent octaves (`> 6.3` orders of magnitude)** before needing a patch.
- **Tier 2 — `plug_lo3` (`+3 bits/weight` packed on disk, `plug_lo4` nibble-aligned in flight) + `CpsOutlierPatch8` (`8 B`):** Supplies bottom 3 `BF16` mantissa bits `m[2:0]`. For the `< 0.6%` of weights falling below `21` octaves or non-zero IEEE subnormals/specials (`code3 == 7 && hi4 == 15`), a sorted CSR array (`col_patch_ptr[K_fold + 1]`, `patches[outlier_count]`) stores exact `{row_idx, exact_bf16, exact_fp32_lo}`. Reconstructs **`0-ULP` bitwise-exact `BF16`** across all `65,536` possible 16-bit patterns (`11.64–11.95 b/w` total).
- **Tier 3 — `plug_fp32_tail16` (`+16 bits/weight`):** Appends `FP32` mantissa bits `m[15:0]`, reconstructing **`0-ULP` bitwise-exact `FP32`** (`28.88 b/w` on `262,144` test weights).
- **Lossless `IBP-RLE` Disk Stream:** `cps_ibp_rle_compress` applies PackBits byte-plane Run-Length Encoding across packed bitplanes on disk (`64 B` `CpsTensorHeader64` protected by dual Castagnoli CRC32C checksums).

### First-Principles WHY
- **Why Lossy Quantization & Cross-Column GPTQ/OBS Compensation Were Rejected:**
  1. Lossy 4-bit/8-bit quantization permanently throws away mantissa and tail exponent structure; no amount of streaming can recover bits deleted at export time.
  2. During historical `GLINT` Wave 1 residual-codec tests (`T3-ref` and `PR #107`), pairing partial-channel selection (`0 < k < 100%`) with single-precision OBS/GPTQ Hessian-compensated holes degraded **worse than `0%` base-only on `6 / 20` partial shares** (`PPL 5.480 -> 5.742`) because GPTQ pre-cancels column `A`'s error inside column `B` — so selectively refining column `A` *un-cancels* the error baked into column `B`. Encoding each column independently around exact IEEE `e_max[f]` makes partial-channel and partial-tier refinement **`20 / 20` strictly monotone**.
- **Current Implementation Seam:** `.cpspin` files store `IBP-RLE` compressed plugs on disk, while `cps_gpu_register_linear` currently expands `hi4`/`lo4`/`tail16` into pinned host RAM at load time for direct `O(1)` column-offset DMA; streaming RLE-packed bytes directly over PCIe and decoding RLE on-GPU is tracked in Document 03 (`U1`).

---

## Mechanism 03 Revealed: Zero-Python Multi-Shard SafeTensors and NF4 Firewall

### How We Currently Implement It (`src/cps_safetensors.cpp`, `mojo/cps/safetensors.mojo`)
- Native C++20 and Mojo 1.0 parsers read 8-byte little-endian SafeTensors JSON header lengths, parse single checkpoints (`model.safetensors`) or multi-shard maps (`model.safetensors.index.json`, up to `64+` shards), and parse `config.json` hyperparameters (`hidden_size`, `intermediate_size`, `num_attention_heads`, `num_key_value_heads`, `rope_theta`, `longrope` scaling, `tie_word_embeddings`) across `llama`, `phi4` (`3.8B` & `14.7B`), `qwen2/3`, and `gemma4` text subgraphs.
- Transposes row-major `[N, K]` linear tensors directly into `32 B`-sector-aligned column-major `[K, N_pad]` `CPSPIN01` v2 files inside a `CPSMDL01` bundle directory (`cps_bundle.cfg`, `layer_LLL_{qkv,o,gu,down}.cpspin`, `.col_l2`, `.f32` norms/embeddings), rejecting forbidden system temp directories.
- Scans every tensor name and dtype metadata entry for pre-quantized `NF4` / `FP4` / `bitsandbytes` markers (`.absmax`, `.quant_map`, `nested_absmax`, `quant_state`, `nf4`, `fp4`), aborting immediately with **`CPS_EXIT_NF4_REQUANT_BLOCKED` (`exit 5`)**.

### First-Principles WHY
- **Why Zero Python (Rule 04 & Rule 05):** Python float loops took over an hour on multi-gigabyte checkpoints and introduced hidden dependency drift on bare-metal execution nodes (`dl380-gen10`). Native C++20 / Mojo 1.0 shard seeking runs at NVMe/DDR4 wire speed with zero Python runtime anywhere in the repository.
- **Why Fail-Closed `exit 5` on `NF4`:** Compressing an already-4-bit-quantized `NF4` tensor into `0-ULP` `BF16` bitplanes creates **fake precision** (preserving `NF4` quantization noise to `0-ULP` while claiming `BF16` teacher fidelity). Blocking pre-quantized sources at the front door guarantees every `CPSMDL01` bundle originates from genuine dense `BF16`/`FP16`/`FP32` weights.

---

## Mechanism 04 Revealed: Register-Level Unfold and Persistent-Accumulator GEMV

### How We Currently Implement It (`cuda/htile_inflate_gemv.cu`, `mojo/cps/gpu_kernels.mojo`)
- **Inline Bitwise Register Inflation (`cps_inflate_inline_u32`):** Inside `cps_streamed_htile_gemv_kernel`, each thread owns one output row `row_n` and holds a persistent `FP32` register accumulator `float acc`. Across `k = 0..cols_k - 1` (`#pragma unroll 1`), folded nibbles (`b4`, `h4`, `l4`, `t16`) are shifted and ORed directly into an IEEE-754 `uint32_t` float bit-pattern in `6` integer ALU instructions (plus binary-search CSR `CpsOutlierPatch8` replacement only when `code3 == 7 && h4 != 0`), then fused directly into `acc = __fmaf_rn(xk, __uint_as_float(w_u32), acc)`.
- **Compact `4-Byte` Folded Plug-Slot Words (`cps_pack_plug_word32`):** Dynamic plug locations in `Zone 1B` are passed via one `32-bit` word per folded column (`bits [1:0] = tier`, `bit 2 = is_spill`, `bits [19:3] = 17-bit slot_idx`, `bits [31:20] = 12-bit patch_count`). On base/draft passes (`active_plugs == 0`), `d_fold_plug_words` is `NULL` (`0 B` descriptor H2D transfer).
- **Strict Register & Zero-Spill Budget:** Compiled with single-argument `__launch_bounds__(256)` + `-maxrregcount=38` across both `sm_86` (RTX 3060) and `sm_75` (RTX 2080). Verified by `make check-ptxas`: all `11` CUDA kernels use **`10..32` registers on `sm_86`** and **`10..34` registers on `sm_75`** (`<= 38` ceiling) with **`0` bytes stack frame and `0` bytes local-memory spill**.

### First-Principles WHY
- **Why Unfold Must Happen in Registers Into Persistent Accumulators Before Nonlinearities (`Oct 27 Scratchpad Section 3` & `RI-004`):**
  1. *Memory Conservation:* Linear algebra obeys `Y = X * (F + Delta) = X * F + X * Delta`. By accumulating directly into `acc` (`FP32` output state) and immediately unpinning `Delta`'s plug slot on `compute_done_event`, VRAM holds only the active micro-working-set of plugs — **never** a materialized dense `BF16` weight matrix.
  2. *Nonlinear Deadlines:* `RMSNorm(y)`, `softmax(QK^T)`, and `SwiGLU(gate, up)` are **nonlinear**: `f(X*F) + f(X*Delta) != f(X*F + X*Delta)`. Every required plug contribution for a projection **must** be accumulated into `acc` *before* the nonlinear kernel executes.
  3. *Deterministic `RI-004` Column-Invariant Summation:* Floating-point addition is non-associative. Stepping `k = 0..K-1` in identical sequential channel order (`__fmaf_rn`) guarantees **`0.0-ULP` bitwise parity** between `cps_dense_gemv_kernel`, `cps_htile_direct_gemv_kernel`, and `cps_streamed_htile_gemv_kernel` across Regimes 1, 2, and 3.
  4. *Register Spill Trap Caught During Build:* Two-argument `__launch_bounds__(256, 4)` silently overrode `-maxrregcount=38` in `ptxas` (`43` regs); switching to single-argument `__launch_bounds__(256)` + `#pragma unroll 1` locked registers to `12..34` (`0` L1/local spills).
- **Current Implementation Seam:** `cps_streamed_htile_gemv_kernel` currently processes `M = 1` token column per call, whereas historical `GLINT` Wave 2/3B verified `M = k` (`BCOL = 8`, up to `k = 16`) drafted columns in one `RI-004` pass (`Tv_mean` scaling only `1.077x` from `k=1` to `k=8`). Porting `M = k` batching into `cps` is queued in Document 03 (`M8B`).

---

## Mechanism 05 Revealed: Two-Boundary 3-Zone RAM-to-VRAM Streaming Topology

### How We Currently Implement It (`include/cps_topology.h`, `cuda/streaming_topology.cu`, `cuda/transformer_runtime.cu`)
- **Hard Fail-Closed VRAM Cap (`alloc_vram_checked` & `cps_gpu_streamer_charge_vram`):** Every device allocation checks `vram_allocated_bytes + nbytes <= vram_budget_bytes` (`B`) *before* calling `cudaMalloc` (returning `-10` if exceeded). Host buffers are page-locked via `cudaHostAlloc` and optionally NUMA-bound to the GPU's root complex via raw Linux `SYS_mbind` (`CPS_NUMA_NODE=1` on `dl380-gen10`).
- **Three Supported Residency Regimes (`CpsSplitRegime`):**
  - **Regime 1 (`CPS_REGIME1_RESIDENT_BASE`):** All `4*L` layer base slabs (`[col_map | baked | e_max | base4]`) stay resident in VRAM; dynamic plugs stream from pinned DDR4 into `Zone 1B`.
  - **Regime 2 (`CPS_REGIME2_MASSIVE_ROLLING_ALL`):** When even the `4-bit` base exceeds GPU VRAM (e.g., `14B–70B+` on an `8 GB` GPU), **zero** layer bases stay permanently in VRAM; both layer base slabs (`d_rolling_base[2]`) and plugs double-buffer from pinned `128 GB` host DDR4 inside `VRAM <= B`.
  - **Regime 3 (`CPS_REGIME3_THREE_ZONE_HYBRID` — Solved by `cps_solve_3zone_residency`):**
    - **Zone 1A (Permanent High-Leverage Layer Bases):** Keeps all layers' compact attention base slabs (`qkv`, `o` — including their in-layer baked columns) plus as many early high-costate full layers (`[0 .. L_res)`) as fit inside `B` permanently resident in VRAM (`0` PCIe bytes/token on base passes).
    - **Zone 1B (Moving Conditional Plug Pool):** Fixed-budget `WAYS=16` 2-bit SRRIP `CacheArena` + `SpillArena` serving dynamic folded-column plugs across all layers.
    - **Zone 2 (KV State & Double-Buffered Chunked `lm_head`):** Canonical `KV`, isolated disposable `preview_kv`, opt-in `ref_kv` (`--audit-kv-velocity`), and `2 x v_chunk` double-buffered `d_lm_chunk[2]` tiles streamed over `head_dma_stream` so `100k–200k` vocabulary heads (`1.0–2.4 GB` in FP32/BF16) never blow out VRAM.
    - **Zone 3 (Async Rolling MLP Ring):** `2`-slot double-buffered rolling base ring (`d_rolling_base[2]`) streaming only the remaining non-resident late-layer MLP (`gate_up`, `down`) base slabs via `0-SM` Copy-Engine `cudaMemcpyAsync` (`cudaStreamNonBlocking` + `cudaEventDisableTiming`).

### First-Principles WHY
- **Why Both Regime 2 and `3-Zone` Regime 3 Are Necessary:**
  1. During historical `GLINT` Wave 3B on `dl380-gen10` (`8 GiB` RTX 2080 + `128 GiB` DDR4), `Regime 2` (`2`-slot rolling base ring) proved that a `29.32 GB` BF16 `microsoft/phi-4` `14.7B` checkpoint executes cleanly in **`2,416.0 MiB` peak live VRAM** with **`0 / 2,073` decided teacher flips** — **but** left `~5.2 GiB` of the `8 GiB` RTX 2080 idle while re-streaming all `40` layers' bases (`20.38–25.17 GB/cycle`) over PCIe (`0.44–0.48 tok/s`).
  2. `Regime 3` (`3-Zone`) harvests that unused VRAM ceiling safely up to `B`: keeping all-layer `qkv+o` and early `L00–L19` bases in `Zone 1A` (where `14.7B` costate calibration measured `6.48x` higher `o_proj` and `5.73x` higher `down_proj` adjoint sensitivity) while rolling only late oversized MLPs through `Zone 3`. On `Ms-2080` `sm_86`, `Regime 3` immediately cut runtime H2D traffic by **`-44.7%`** relative to `Regime 2` (`4,412,084 B` vs. `7,978,452 B`) at identical `0-ULP` accuracy.
- **Current Implementation Seam:** Removing the inter-sublayer `cudaDeviceSynchronize()` barriers in `cuda/transformer_runtime.cu` so `Zone 3` prefetches layer `l+1` MLP base concurrently during layer `l` compute, and running `Regime 3` at `14.7B–70B` scale on `dl380-gen10`, are queued in Document 03 (`M5B`).

---

## Mechanism 06 Revealed: 16-Way 2-Bit SRRIP Plug CacheArena and SpillArena

### How We Currently Implement It (`cuda/streaming_topology.cu`, `mojo/cps/topology_and_pointers.mojo`)
- **Geometry:** `num_sets` (dynamically scaled power-of-two `16..128` sets within `<= 25%` of `vram_budget_bytes`) x `CPS_CACHE_WAYS = 16` slots per set, storing separate device plane arrays `d_cache_{hi4,lo4,tail16,patches}` + a linear conflict-overflow `SpillArena` (`d_spill_{hi4,lo4,tail16,patches}`, sized to `max_cols`).
- **2-Bit SRRIP Replacement & In-Place Tier Promotion (`SrripCacheSlotMeta`):**
  - Each slot tracks `64-bit tag = (linear_uid << 32) | folded_col_f`, `resident_tier`, `pinned_this_op`, and `2-bit rrpv in {0, 1, 2, 3}` (initialized to `3` = immediate victim).
  - **Cache Hit (`tag` match):** Sets `pinned_this_op = 1` and promotes `rrpv = 0` (near-immediate re-reference). If `resident_tier >= req_t`, **`0` PCIe bytes** move (`++cache_hits`). If `resident_tier < req_t` (e.g., `Tier 1 hi4` is already cached and current token upgrades channel `f` to `Tier 2 Exact BF16`), **only the missing delta plane (`lo4 + patches`)** is transferred via `cudaMemcpyAsync`.
  - **Cache Miss (`victim` selection):** Scans unpinned ways for `rrpv == 3`, aging unpinned `rrpv < 3` ways upward until a victim is found. Channels active in the `W=8` recency bitset insert at `rrpv = 1` (scan-resistant retention); one-off cold channels insert at `rrpv = 2` (distant re-reference, evicted first if not reused).
  - **Overflow to `SpillArena`:** If all `16` ways in a hot set are simultaneously pinned by the current projection, allocation routes to `d_spill_*[spill_cursor++]` (`is_spill = 1` in the `4 B` plug word), keeping **`pin_conflicts == 0`**.

### First-Principles WHY
- **Why Free-List Compaction (`Nov 14`) Failed:** Early prefix-sum GPU free-list compaction launched `768` serial single-block kernels per token (`77–81 ms/tok` vs `54 ms` ephemeral) and crashed with `overflow=1` at `55%` share.
- **Why 8-Way Hash Without Spill (`Wave 2B`) Thrashed:** An `8`-way set-associative cache eliminated compaction crashes, **but** under dense `k`-token verify bursts, birthday-paradox hash collisions across `8` ways caused **`3.51M–4.02M` `pin_conflicts`**, forcing `728–872 MB/cycle` of slow `16-byte` uncoalesced PCIe zero-copy reads.
- **Why `WAYS=16` 2-Bit SRRIP + `SpillArena` Solved Both:** On `dl380-gen10` 72-thread 10K-step sweeps (`98.96%` hit rate) and `Ms-2080` `sm_86` (`selftest_sm86_receipt.json`, `4,936` hits), `16`-way 2-bit SRRIP prevented one-token burst scans from flushing `W=8` working-set channels while `SpillArena` drove **`pin_conflicts` identically to `0`**.

---

## Mechanism 07 Revealed: Model-Internal Activation Pointers and Miss-Delta Prefetch

### How We Currently Implement It (`include/cps_pointers.h`, `cuda/model_pointer_prefetch.cu`, `mojo/cps/gpu_kernels.mojo`)
- **GPU Folded Preview Pointer Kernels:**
  - `cps_pointer_rmsnorm_mag_kernel` (and Mojo `gpu_pointer_rmsnorm_kernel`): Fuses residual addition `h = d_residual[i] + d_base_out[i]` and block-shared `rsqrtf` RMSNorm to emit post-norm channel magnitudes `|v[i]|` directly on GPU (`PTX %clock64` metered) — pointing from `o_proj` base output to `gate_up` input demand, or from `down_proj` base output to Layer `L+1` `qkv` input demand.
  - `cps_pointer_swiglu_mag_kernel`: Evaluates `|SiLU(gate_base[i]) * up_base[i]|` directly on GPU — pointing from `gate_up` base output to `down_proj` input demand (`17,920` channels on `Phi-4` 14B).
- **Costate + Plug-Norm + `W=8` Recency Ranking (`rank_and_emit_plan`):**
  - Skips baked in-layer columns (`CPS_COL_IS_BAKED`) in `O(1)`.
  - Scores each folded channel `k` by `score(k) = costate_g * |act[k]| * ||Delta_{:,k}||_2 * (1 + 0.05 * popcount(history_w8[k]))`, where `CpsRecencyBitsetW8` maintains an 8-token shift register per channel (`popcount >= 2 -> is_hot_w8 = 1`).
  - Slices the ranked interior shares into `n_exact = ceil(share_exact * K_fold)` (`Tier 2/3` `0-ULP`) and `n_prog = floor(share_prog8 * K_fold)` (`Tier 1` `8-bit`).
- **Miss-Delta Set-Difference Reconciler (`cps_reconcile_pointer_miss_delta`):**
  - Given early-predicted staged tiers `P_pred` and canonical-activation required tiers `P_exact`, emits strictly the set difference `Delta_P = { k in P_exact : staged_tier[k] < exact_tier[k] }` — transferring `0` duplicate bytes and dropping `0` required plugs.

### First-Principles WHY
- **Why the Model Must Point for Itself (No External Routers, No Uniform Shares):**
  1. Transformer activations are extreme heavy-tailed distributions (in `Phi-4-mini` Layer 3 `down_proj`, `max |x| = 2,800` vs. `RMS = 0.68`). Across an `8`-token window (`W=8`), **`95.0%–98.0%`** of active plug bytes repeat, and fold-only preview predicts **`88.6%–95.1%`** of exact channels (`92%–98%` combined with recency).
  2. Ranking by raw `|x|` alone ignores how large the missing weight residual `||Delta_{:,k}||_2` is and how strongly projection `(l, c)` moves terminal teacher logits (`costate_g`). Weighting `|x| * ||Delta||_2` by `costate_g` cut worst-case omitted logit-margin error by **`78.8%`** and lifted top-`|c|` recall by **`+10.99 to +13.51` percentage points** at equal byte share.
- **Current Implementation Seam:** `cps_emit_model_pointers_gpu` and `cps_reconcile_pointer_miss_delta` are GPU-verified in `test_cps_gpu.cu`, while `transformer_runtime.cu` currently runs `cps_emit_pointers_from_activation_host` synchronously per projection; overlapping `cps_emit_model_pointers_gpu` one sublayer ahead + adding `Oct 27` pre-softmax `Q/K` pointing is tracked in Document 03 (`M7A/M7B`).

---

## Mechanism 08 Revealed: Coarse Draft Navigation and Isolated Preview KV

### How We Currently Implement It (`cuda/model_pointer_prefetch.cu`, `cuda/transformer_runtime.cu`)
- **Strictly Isolated Disposable Preview KV (`CpsIsolatedPreviewKv`):**
  - Allocates physically disjoint device buffers `d_canonical_{k,v}` and `d_preview_{k,v}` alongside a 64-bit FNV-1a attestation digest `canonical_hash64` over canonical KV memory.
  - Base-only coarse navigation (`mode == 0` in `transformer_runtime.cu`, using resident/rolling `base4` + in-layer baked columns with `0 B` plug descriptors) reads prior context and writes tentative lookahead keys/values **exclusively into `d_preview_{k,v}`**.
  - `cps_preview_kv_verify_canonical_untouched` re-hashes `d_canonical_{k,v}` and aborts fail-closed with **`CPS_EXIT_STALE_CACHE_DETECTED` (`exit 4`)** (`--inject-stale-cache`) if a single bit of canonical KV was touched by preview execution.
  - Canonical `d_k` / `d_v` is written **only** by the plug-refined verify pass (`mode == 1`).

### First-Principles WHY
- **Why Coarse Navigation Works Without Corrupting Autoregressive Trajectories:**
  - The `4-bit` octave-anchored base (+ baked outlier columns) is **not** dead storage waiting for decompression — it is an active, navigable coarse dynamical system (`93.6%–95.6%` token-step agreement on `14.7B` under a `0.50`-logit margin stop gate).
  - However, if a coarse draft pass ever leaves its approximate K/V vectors inside canonical attention memory, small phase errors compound across dozens of future tokens (`carried KV error velocity`). Isolating preview KV into disposable scratch (`exit 4` on tamper) and committing **only** plug-verified K/V guarantees that coarse draft uncertainty can at worst shorten lookahead horizon `k` (costing time, **never** fidelity).

---

## Mechanism 09 Revealed: Offline Adjoint Costates and Continuous Interior G-FOLD

### How We Currently Implement It (`cuda/transformer_runtime.cu`, `cuda/model_pointer_prefetch.cu`)
- **Offline Backward-Pass Terminal Logit-Margin Adjoint Probe (`cps_calibrate_offline_teacher_costates`):**
  - Runs the unquantized dense teacher forward across calibration sequences to the terminal decided margin `M = z_{top1} - z_{top2}` (`e_top1 - e_top2` at the output of `lm_head`).
  - Propagates exact analytical adjoints **backward** through `lm_head`, `final_norm` (`cpu_rmsnorm_bwd`), and every layer `L-1 .. 0` (`residual -> down_proj -> SwiGLU derivative -> gate_up_proj -> post_norm -> o_proj -> causal GQA softmax Jacobian -> RoPE transpose -> qkv_proj -> in_norm`), measuring `costate_g = ||d(z_{top1} - z_{top2}) / d(y_{l,c})||_2 > 0` for every `(layer, role)` projection (`4 * L` entries).
  - Maps `sqrt(costate_g)` smoothly into **strictly interior open-interval shares** `0 < CPS_INTERIOR_S_FLOOR_MIN (0.01) <= share_exact, share_exact + share_prog8 <= CPS_INTERIOR_S_CAP_MAX (0.99) < 1` plus offline export-time `baked_col_fraction`, serialized to TSV (`cps_save_calibration_tsv`).
- **Fail-Closed Bang-Bang Rejection (`exit 3`):**
  - `cps_validate_interior_entry` rejects any table containing `0.0` (`0%` starvation), `1.0` (`100%` blind dump), `costate_g <= 0`, or `NaN`/`Inf` with **`CPS_EXIT_BANG_BANG_REJECTED` (`exit 3`)** (`--inject-bang-bang` verified in CI).
- **O(1) Middle-Waist Shadow-Price `lambda_t` Trim (`cps_waist_update_shadow_lambda`):**
  - Modulates interior shares smoothly between tokens via `s_eff = clamp(s_ref / sqrt(lambda_t), 0.08, 0.88)` (`0` online iterative solvers in the token loop): relaxing `lambda_t *= 0.80` (widening plug aperture) whenever draft margin dips below `target_margin_delta` or middle-waist KV drift exceeds `0.08`, and tightening `lambda_t *= 1.08` when margin headroom exceeds `2.5x` target with drift `< 0.03`.

### First-Principles WHY
- **Why G-FOLD Means Convex Straight-Line Interior Differentiation — NOT Rocket `0%/100%` Bang-Bang:**
  1. Rocket G-FOLD produces `0%` coast / `100%` max-burn bang-bang *only* because rocket thrust has a flameout hole and minimizes a *linear* scalar propellant integral. In a Transformer, sorting heavy-tailed channels by `g_{l,c} * |x_k| * ||Delta_{:,k}||_2` yields a **strictly convex diminishing-error curve** (`E''(s) > 0`), placing KKT stationarity (`E'(s) + lambda * B = 0`) strictly in the **smooth interior `(0, 1)`** across all layers.
  2. Live empirical proof (`Set A` 384-position sweep): `15%` uniform + `100%` bang-bang `gate_up` bloated latency **`2.36x` to `133.3 ms/tok`** hauling dead near-zero channels, whereas a **`+5%` smooth interior shift (`15% -> 20%`)** achieved the exact same **`0` decided flips in `56.5 ms/tok` (`17.70 tok/s`)**.
  3. **Why Middle Semantic Waist (`L20`) Governs `lambda_t`:** On `microsoft/phi-4` `14.7B`, degenerate repetition thrashing caused usable active capacity at the **`L20` middle semantic waist** to collapse **`3.52x`** (`4.387 -> 1.247`), whereas late pre-logit **`L36` inverted `1.96x` higher** (`19.49 -> 38.18`) because repetition loops constructively align late heads onto the repeated token.

---

## Mechanism 10 Revealed: Two-Leg Teacher LTT Gate and Schema M4 Causal Bit Telemetry

### How We Currently Implement Both Orthogonal Measurement Planes
- **Plane 10A — Exterior Behavioral Fidelity (`cps_score_two_leg_teacher_ltt` + `--audit-kv-velocity`):**
  - **Leg 1 (Forced-Context Trajectory):** Evaluates both the unquantized dense `BF16`/`FP32` teacher and the streamed candidate along identical teacher tokens, counting decided flips where `teacher_logits[top1_teacher] - teacher_logits[top1_cand] > Delta` for `Delta in {0.125, 0.25, 0.375, 0.50}`.
  - **Leg 2 (Free-Running Self-Prefix Trajectory + `v_KV`):** Runs unforced free-running generation on the streamed candidate, then evaluates the **dense `BF16`/`FP32` teacher step-by-step along the candidate's own realized prefix**, checking whether any candidate token choice erodes teacher logit headroom by `> Delta`, while `--audit-kv-velocity` measures per-step relative Frobenius KV drift velocity `v_KV = |rel_err_t - rel_err_{t-1}|`.
- **Plane 10B — `64 B` `Schema M4` Hardware Body-Clock Causal Bit Ledger (`include/cps_causal_ledger.h`, `mojo/cps/causal_ledger.mojo`):**
  - Wire contract `schema-m4-causal-bit-ledger-64b/1` (`64 bytes`, `alignas(64)`, 1 CPU cache line / 2 GPU 32B GDDR6 sectors):
    - `[0..8)` `M4.1` `overhead_structural_bits` (headers, `col_map`, `e_max`, `4 B` plug words)
    - `[8..16)` `M4.2` `payload_useful_bits_moved` (logical weight/plug/activation bits moved)
    - `[16..24)` `M4.3` `physical_line_or_sector_bits` (`64 B` CPU lines * `512` or `32 B` GDDR6 sectors * `256`)
    - `[24..32)` `M4.4` `speculative_or_pruned_bits` (discarded draft / unaccepted lookahead bits)
    - `[32..40)` `M4.5` `committed_bits_generated` (settled output bits)
    - `[40..48)` `active_clocks_delta` (GPU PTX `%clock64` warp-leader gate or x86 Linux `perf_event_open` Ring-3 `RDPMC` core cycles / `RDTSCP` fallback — **`0` inner wall-clock calls**)
    - `[48..52)` FNV-1a 32-bit `mechanism_id_hash32`; `[52..54)` `stage_gate_id`; `[54]` `route_polarity_code` (`+1, 0, -1, 0x07 OPEN`); `[55]` `clock_and_plane_flags` (bit 7 = `0x80` `MVE_NOT_METER_LOCK` mandatory `1`); `[56..60)` `atms_pruned_branch_count` (skipped channels/cache hits); `[60..64)` hardware SSE4.2 / device Castagnoli `CRC32C` (`0x82F63B78`).

### First-Principles WHY
- **Why Raw Greedy Token-ID Matching & Quantized Proxies Were Banned:**
  1. Scoring against a lossy `8-bit`/`4+4` proxy hid `~2%` top-1 degradation relative to the real `BF16` teacher.
  2. Under raw greedy free-running token-ID matching, `~48%` of divergences happen at **`0.00`-logit exact `BF16` ties** (where two tokens have identical teacher probability, yet `1` ULP flips step 1 and diverges the entire subsequent sentence — causing chaotic `1, 32, 1` matched-prefix scores as bytes *increase*). Evaluating the dense `BF16` teacher along the candidate's own self-prefix (Leg 2) + bounding `v_KV` tests real multi-step semantic fidelity without punishing exact `0.00`-logit ties.
- **Why Wall-Clock Timers & `%globaltimer` Were Replaced by `Schema M4` Body Clocks:**
  - OS wall-clock timers mix OS scheduler preemption, PCIe IRQ jitter, and DVFS thermal throttling into algorithmic measurements, while CUDA `%globaltimer` quantizes at coarse `1,024 ns` steps on sub-`50 us` micro-tiles. Reading SM shader cycles via warp-leader PTX `%clock64` and CPU core cycles via seqlocked Ring-3 `RDPMC` paired with exact physical `32 B` GDDR6 sector bit counts (`M4.1`–`M4.5`) records **causal physical bit work** deterministically across C11, C++20, CUDA, and Mojo 1.0 — while `MVE_NOT_METER_LOCK` (`0x80`) ensures hardware bit telemetry is never confused with an LLMVE semantic `Omega` meter.

---

## Next Stop: Complete Project Scope & Unforgotten Mechanism Ledger

Continue to [03_MASTER_PROJECT_OUTLINE_AND_OPEN_LEDGER.md](03_MASTER_PROJECT_OUTLINE_AND_OPEN_LEDGER.md) ([Google Doc Scratchpad 03](https://docs.google.com/document/d/1RGfho1sdOjZhdT6Ncvh5bEolLwXHmWiKJMvlwjRQ0Mg/edit)) for the line-by-line audit of our SHA-256-sealed Pre-Drive Baseline against every Project 6 Google Drive document (`2026-09-24` through `2026-12-24`), including every `0x07 OPEN` mechanism preserved for next execution.
