# Compressed Plug Streamer (`CPS`) — Scratchpad 01: Base Mechanisms, Disjoint Operation Sets, and Specific Primitives

**START HERE — Document 01 of 03 in the Compressed Plug Streamer (`Jadon-Fox/compressed-plug-streamer`, Project 6) Revelatory Documentation Series.**

- **Historical Lineage Tombstone (`Formerly GLINT`):** Project 6 was originally incubated under the name **`GLINT`** (`Jadon-Fox/glint`, now frozen intact at `fb8aeb9` as a historical receipt archive). Its clean-room reversible `0-ULP` model-compression, `3-Zone` RAM-to-VRAM plug-streaming, and activation-pointer prefetch engine now lives in **`Jadon-Fox/compressed-plug-streamer`**. See [00_NAMING_AND_GLINT_TOMBSTONE.md](00_NAMING_AND_GLINT_TOMBSTONE.md).
- **How This Revelatory Series Works:**
  - **Document 01 (This Document — Base Concept & Primitive Firewall):** [Google Doc Scratchpad 01](https://docs.google.com/document/d/1EE69YaeW-IqVOTKIm3wiHBp2a9Qr72iCd7kqivsy2wA/edit) — Explains each mechanism in **Compressed Plug Streamer (`CPS`)** at the plainest, most unmistakable base level so nobody ever confuses one mechanism for another. Every mechanism below is a **separate concept** with its **own disjoint operation set** and its **own specific primitives** that have **nothing to do with anything else**.
  - **Document 02 (The Technical & Causal Reveal):** [02_REVEALED_IMPLEMENTATION_AND_FIRST_PRINCIPLES_WHY.md](02_REVEALED_IMPLEMENTATION_AND_FIRST_PRINCIPLES_WHY.md) · [Google Doc Scratchpad 02](https://docs.google.com/document/d/1lQIuxKOaBOlvM9S2GvRG626BrvYNLK40NiNpjWyPTQc/edit) — Holds the complete, code-exact outline of **how** we currently implement every mechanism, and **most importantly, WHY** physics and falsified alternatives forced every single choice. Every brief explanation below points directly to its revealed deep-dive section in Document 02.
  - **Document 03 (Master Project Scope & Unforgotten Mechanism Ledger):** [03_MASTER_PROJECT_OUTLINE_AND_OPEN_LEDGER.md](03_MASTER_PROJECT_OUTLINE_AND_OPEN_LEDGER.md) · [Google Doc Scratchpad 03](https://docs.google.com/document/d/1RGfho1sdOjZhdT6Ncvh5bEolLwXHmWiKJMvlwjRQ0Mg/edit) — Reconciles our SHA-256-sealed Pre-Drive On-Disk Lock against every Project 6 Google Drive document (`2026-09-24` through `2026-12-24`) so zero mechanisms or `0x07 OPEN` items are ever forgotten.

---

## What Compressed Plug Streamer (`CPS`, Project 6) Actually Is in Plain English

Suppose you have a massive `30 GB` to `140 GB` AI model (`BF16` or `FP32` floating-point weights) and a server with `128 GB` of system `RAM`, but your graphics card (`GPU`) only has `8 GB` or `12 GB` of `VRAM`.

- **What Lossy Quantization Does (NOT `CPS`):** Permanently chops off most of every weight's bits so the shrunken numbers fit inside `VRAM`. Those deleted bits are gone forever; no amount of compute can recover them.
- **What `Compressed Plug Streamer` Does:** Keeps the **full, un-ruined compressed model in system `RAM`**, keeps a **strictly bounded working set (`VRAM <= B`) on the `GPU`**, uses the model's own live activations as **internal pointers** to stream *only* the missing precision `plugs` needed next, snaps those `plugs` onto a drivable `4-bit` base inside `GPU` registers **before nonlinear math gates (`RMSNorm`, `softmax`, `SwiGLU`)**, keeps the finished output numbers, and evicts the temporary `plugs` immediately.
- **Strict Repo Isolation:** `Jadon-Fox/compressed-plug-streamer` is a standalone zero-Python Mojo 1.0 / CUDA / C11 / C++20 engine (`scripts/check-project-isolation.mjs` `exit 0`). It has **nothing to do with** lossy quantization codebooks, Mixture-of-Experts (`MoE`), `CRA/CRT`, or sibling database/vector repositories.

---

## Quick Disjointness Map: 10 Different Concepts, 10 Different Operation Sets

| # | Mechanism Name | One-Line Job | Owns Primitives | Has NOTHING To Do With |
| --- | --- | --- | --- | --- |
| **01** | Export-Time In-Layer Native Baking | Leave always-hot outlier weight columns in raw `BF16`/`FP32` right inside the layer file at export time | `col_map` `bit 31` (`0x80000000`), `baked_bf16` / `baked_fp32` | Runtime "heavy-hitter" caches, sidecar tensors, or `LLM.int8()` runtime outlier search |
| **02** | Reversible `0-ULP` Bitplane Compression & `IBP-RLE` | Slice compressible floats into exponent anchor + stackable bitplanes that rebuild `100%` exact `BF16`/`FP32` | `e_max`, `base4`, `plug_hi4`, `plug_lo3`, `plug_fp32_tail16`, `CpsOutlierPatch8`, `IBP-RLE` | Lossy `NF4`/`INT4`/`GPTQ` codebooks or `PCIe` DMA transport |
| **03** | Zero-Python SafeTensors Ingest & `NF4` Firewall | Convert multi-shard SafeTensors into aligned `CPSMDL01` bundles in C++20/Mojo and block `NF4` garbage (`exit 5`) | `CPSMDL01`, `rows_n_pad` (`32 B` sector align), `exit 5` | Python `transformers` scripts or GPU matrix math |
| **04** | Register-Level Unfold & Persistent Accumulators | Snap `base4 + plugs` back into IEEE floats inside GPU registers, add into `FP32` `acc` before nonlinearities, drop plug | `cps_inflate_inline_u32`, `4 B` `plug_word32`, `FP32` `acc`, `__fmaf_rn` | Unpacking whole dense `BF16` matrices into `VRAM` for cuBLAS |
| **05** | Two-Boundary `3-Zone` RAM-to-VRAM Topology | Fit any-size model inside hard `VRAM <= B` across Resident (`Zone 1A`), Plug Pool (`1B`), State/Head (`2`), and Rolling MLP (`3`) | `CpsSplitRegime` (`1/2/3`), `Zone 1A/1B/2/3`, `alloc_vram_checked`, `SYS_mbind`, `0-SM` Copy Engine | Running layers on slow CPU (`device_map="auto"`) or OS swap thrashing |
| **06** | `16-Way` 2-Bit SRRIP Plug Cache & `SpillArena` | Keep `95%–98%` repeating `W=8` plugs warm in `VRAM` with scan resistance and zero hash-collision drops | `WAYS=16`, `2-bit RRPV`, tier-delta upgrade, `SpillArena` (`pin_conflicts == 0`) | GPU free-list compaction kernels or `PagedAttention` KV tables |
| **07** | Model-Internal Activation Pointers & Miss-Delta | Read the model's own live preview `RMSNorm`/`SwiGLU` activations to point at needed `RAM` plugs and fetch only missing ones | `cps_pointer_rmsnorm/swiglu`, `W=8` bitset, `P_exact \ P_pred` set difference | Learned `MoE` routers or auxiliary predictor neural networks |
| **08** | Coarse Draft Navigation & Isolated Preview KV | Scout ahead with the `4-bit` base into disposable scratch `KV` without ever touching real `Canonical KV` (`exit 4`) | `CpsIsolatedPreviewKv`, `canonical_hash64`, margin gate, `exit 4` | Separate small `1B` speculative draft LLMs or in-place `KV` writes |
| **09** | Offline Adjoint Costates & Interior G-FOLD | Backprop from teacher logit margin offline to assign smooth `(0%, 100%)` layer shares (`exit 3` on `0%` or `100%` bang-bang) | `costate_g`, `share_exact`, `share_prog8`, `shadow_lambda`, `exit 3` | Rocket `0%/100%` bang-bang dumps or online hot-loop convex solvers |
| **10** | Two-Leg Teacher LTT & `64 B` `Schema M4` Clock-Bit Ledger | Grade accuracy against real `BF16` teacher on forced + self-prefix (`0` tie penalty); meter bits & `%clock64`/`RDPMC` cycles | `CpsTwoLegLttResult`, `v_KV`, `CpsCausalBitLedgerRecord64` (`64 B`), `%clock64`, `RDPMC` | Quantized proxy grading, wall-clock timers, or LLMVE `Omega` meters |

---

## Mechanism 01: Export-Time In-Layer Native Baking

- **Plain-English Base Explanation:** A small fraction of weight columns in each layer are chronic outliers that matter on every single token. Instead of compressing those columns into plugs and building a "heavy-hitter" runtime tracker that burns `PCIe` bandwidth and `VRAM` cache slots moving them around for zero benefit, we simply **leave those outlier columns sitting directly inside the layer in raw `BF16` or `FP32` when the model file is built**. At runtime, the `GPU` reads them straight out of the layer in one step.
- **Disjoint Operation Set:**
  - Offline column split (`K = baked_cols_count + cols_fold`) during model export.
  - Single-bit route check (`bit 31` of `col_map[k]`).
  - Direct native `BF16` or `FP32` load inside the layer pass (`0` plugs, `0` patches, `0` pointers, `0` cache ways).
- **Specific Primitives:** `CPS_COL_BAKED_FLAG` (`0x80000000`), `col_map[K]`, in-layer `baked_bf16` / `baked_fp32` sub-slab, `col_l2[k] == 0.0f`.
- **Has NOTHING To Do With:** Runtime heavy-hitter caches, sidecar tensors (`d_perm_*`), runtime activation outlier search (`LLM.int8()`), LoRA adapters, or `PCIe` plug streaming.
- **Revealed Implementation & First-Principles WHY:** [Repo Doc 02 — Mechanism 01](02_REVEALED_IMPLEMENTATION_AND_FIRST_PRINCIPLES_WHY.md#mechanism-01-revealed-export-time-in-layer-native-baking) · [Google Doc Scratchpad 02 — Mechanism 01](https://docs.google.com/document/d/1lQIuxKOaBOlvM9S2GvRG626BrvYNLK40NiNpjWyPTQc/edit#heading=h.qgnom2m7fjf5)

---

## Mechanism 02: Reversible 0-ULP Bitplane Compression and Lossless IBP-RLE

- **Plain-English Base Explanation:** Standard floating-point weights (`BF16` or `FP32`) are exact IEEE bit patterns (`1` sign bit + `8` exponent bits + `7` or `23` mantissa detail bits). For every compressible column, we save its biggest exponent (`1 byte`), slice every weight into stackable bit layers (`base4` coarse octave size -> `plug_hi4` upper detail -> `plug_lo3` lower detail -> `plug_fp32_tail16` `FP32` detail, plus tiny `8-byte` exact patches for `< 0.6%` extreme values), and pack repeated bytes on disk with lossless `IBP-RLE`. Stack all layers back together and you recover the **exact, `0-ULP` bit-identical original `BF16` or `FP32` weight** — and because every column is encoded on its own, adding partial plugs always improves accuracy smoothly (`20/20` monotone).
- **Disjoint Operation Set:**
  - Integer bit-field extraction of IEEE-754 sign, biased exponent, and mantissa (zero floating-point scale division).
  - Per-column octave offset encoding (`21` exponent octaves across `base4 + hi4`) + sorted CSR `8-byte` exact outlier patching.
  - `3-bit` disk bit-packing (`plug_lo3`) and lossless PackBits byte-plane Run-Length Encoding (`IBP-RLE`).
- **Specific Primitives:** `e_max[K_fold]`, `base4`, `plug_hi4`, `plug_lo3` / `plug_lo4`, `plug_fp32_tail16`, `CpsOutlierPatch8` (`8 B`), `CpsTensorHeader64` (`64 B` + dual CRC32C).
- **Has NOTHING To Do With:** Lossy `NF4`, `INT4`, `AWQ`, or `GPTQ` quantization codebooks (which permanently destroy bits and cross-couple columns so partial updates break), `PCIe` DMA queues, or cache eviction.
- **Revealed Implementation & First-Principles WHY:** [Repo Doc 02 — Mechanism 02](02_REVEALED_IMPLEMENTATION_AND_FIRST_PRINCIPLES_WHY.md#mechanism-02-revealed-octave-anchored-0-ulp-bitplane-compression-and-ibp-rle) · [Google Doc Scratchpad 02 — Mechanism 02](https://docs.google.com/document/d/1lQIuxKOaBOlvM9S2GvRG626BrvYNLK40NiNpjWyPTQc/edit#heading=h.8whby7hvmktr)

---

## Mechanism 03: Zero-Python Multi-Shard SafeTensors Ingestion and NF4 Firewall

- **Plain-English Base Explanation:** This is the front-door converter that reads raw multi-file HuggingFace `.safetensors` checkpoints + `config.json` directly in compiled C++20 / Mojo 1.0 (zero Python anywhere) and writes `32-byte`-aligned `CPSMDL01` model bundles. If someone feeds it an already-quantized `NF4` or `bitsandbytes` checkpoint, it **refuses immediately with `exit 5`** so ruined 4-bit weights can never masquerade as a compressed `BF16`/`FP32` model.
- **Disjoint Operation Set:**
  - Native multi-shard SafeTensors JSON header + byte-offset parsing and `config.json` hyperparameter extraction.
  - `[N, K] -> [K, N_pad]` transpose padded to `64` rows (`32 B` GDDR6 memory sectors).
  - Pre-quantized tensor name/dtype contamination scan (`exit 5` hard block).
- **Specific Primitives:** `CPSMDL01` (`cps_bundle.cfg`), `rows_n_pad`, `CPS_EXIT_NF4_REQUANT_BLOCKED` (`exit 5`).
- **Has NOTHING To Do With:** Python `torch`/`transformers` loaders, live GPU kernel execution, or runtime pointer prediction.
- **Revealed Implementation & First-Principles WHY:** [Repo Doc 02 — Mechanism 03](02_REVEALED_IMPLEMENTATION_AND_FIRST_PRINCIPLES_WHY.md#mechanism-03-revealed-zero-python-multi-shard-safetensors-and-nf4-firewall) · [Google Doc Scratchpad 02 — Mechanism 03](https://docs.google.com/document/d/1lQIuxKOaBOlvM9S2GvRG626BrvYNLK40NiNpjWyPTQc/edit#heading=h.epp03ui767x)

---

## Mechanism 04: Register-Level Unfold and Persistent-Accumulator Math

- **Plain-English Base Explanation:** `Unfold` is the storage-to-compute transformation, and `Refine` is adding plug detail into the answer. We **never** inflate a compressed layer into a full `BF16` matrix in `VRAM`. Instead, inside `GPU` warp registers (`<= 38` registers, `0` spills), each thread shifts `base4` and active plug bits straight back into an IEEE float, multiplies by input `x[k]`, and adds into a persistent `FP32` output register (`acc`) **before** any nonlinear squashing gate (`RMSNorm`, `softmax`, `SwiGLU`) runs. The moment the linear layer finishes, `acc` keeps the full-fidelity result and the temporary plug slot is released.
- **Disjoint Operation Set:**
  - `6`-instruction integer bit-shift/OR IEEE float inflation (`cps_inflate_inline_u32`) + binary-search CSR patch apply.
  - Compact `4-byte` plug-slot word decode (`0 B` transferred on base/draft passes).
  - Deterministic sequential `k = 0..K-1` fused multiply-add (`__fmaf_rn`, `RI-004` order) into persistent `FP32` `acc` prior to nonlinear boundaries, followed by immediate slot unpinning.
- **Specific Primitives:** `cps_inflate_inline_u32`, `cps_pack_plug_word32` (`4 B`), persistent `FP32` `acc`, nonlinear deadline gates (`RMSNorm`, `softmax`, `SwiGLU`).
- **Has NOTHING To Do With:** Materializing dense unfolded `BF16` weight tensors in `VRAM` for cuBLAS, `PCIe` transfer scheduling, or patching activations *after* a nonlinearity has already distorted them.
- **Revealed Implementation & First-Principles WHY:** [Repo Doc 02 — Mechanism 04](02_REVEALED_IMPLEMENTATION_AND_FIRST_PRINCIPLES_WHY.md#mechanism-04-revealed-register-level-unfold-and-persistent-accumulator-gemv) · [Google Doc Scratchpad 02 — Mechanism 04](https://docs.google.com/document/d/1lQIuxKOaBOlvM9S2GvRG626BrvYNLK40NiNpjWyPTQc/edit#heading=h.4fu1yaihcib)

---

## Mechanism 05: Two-Boundary 3-Zone RAM-to-VRAM Streaming Topology

- **Plain-English Base Explanation:** This is the physical memory-layout and `PCIe` conveyor-belt architecture that lets a `30 GB` to `140 GB+` model living in `128 GB` of pinned server `RAM` run inside a strict `GPU VRAM` box (`VRAM <= B`, e.g., `<= 7.5 GiB` on an `8 GB` `RTX 2080`) without ever crashing (`OOM`). Under `Regime 3` (`3-Zone`), `VRAM` is divided into **Zone 1A** (compact attention bases and early-layer bases permanently parked on the `GPU`), **Zone 1B** (the moving plug cache), **Zone 2** (`KV` state + a 2-tile conveyor belt for the huge vocabulary `lm_head`), and **Zone 3** (a 2-slot `0-SM` hardware Copy-Engine conveyor belt rolling oversized late `MLP` bases in and out from `RAM` — or `Regime 2`, rolling *all* layer bases when even attention bases exceed `B`).
- **Disjoint Operation Set:**
  - Fail-closed `VRAM <= B` device budget enforcement (`alloc_vram_checked`).
  - Linux `SYS_mbind` local-NUMA host DDR4 page-locking.
  - `cps_solve_3zone_residency` zone sizing and `0-SM` Copy-Engine `cudaMemcpyAsync` double-buffering (`d_rolling_base[2]`, `d_lm_chunk[2]`).
- **Specific Primitives:** `CpsSplitRegime` (`Regime 1 / 2 / 3`), `CpsThreeZonePlan` (`Zone 1A / 1B / 2 / 3`), `alloc_vram_checked`, non-blocking `dma_stream` + `cudaEventDisableTiming`.
- **Has NOTHING To Do With:** Running overflow layers on slow CPU cores (`device_map="auto"`), OS swap / `cudaMallocManaged` page-fault thrashing, or multi-GPU tensor splitting.
- **Revealed Implementation & First-Principles WHY:** [Repo Doc 02 — Mechanism 05](02_REVEALED_IMPLEMENTATION_AND_FIRST_PRINCIPLES_WHY.md#mechanism-05-revealed-two-boundary-3-zone-ram-to-vram-streaming-topology) · [Google Doc Scratchpad 02 — Mechanism 05](https://docs.google.com/document/d/1lQIuxKOaBOlvM9S2GvRG626BrvYNLK40NiNpjWyPTQc/edit#heading=h.4l6ng85mzrmj)

---

## Mechanism 06: 16-Way 2-Bit SRRIP Moving Plug CacheArena and SpillArena

- **Plain-English Base Explanation:** Across an `8`-word window (`W=8`), **`95%–98%` of active plug columns repeat**. Zone 1B is a fixed-size `16-way` set-associative `VRAM` plug cache governed by a `2-bit` scan-resistant counter (`SRRIP`) so a sudden one-word burst never flushes out genuinely repeating working-set plugs — and if `Tier 1` (`8-bit`) is already parked when a column needs `Tier 2` (`exact BF16`), it transfers *only* the missing `3-bit` plane. If more than `16` active columns ever collide in the same hash set during a single step, overflow lands cleanly in a linear `SpillArena` (`pin_conflicts == 0`).
- **Disjoint Operation Set:**
  - `64-bit` `(linear_uid, folded_col)` tag matching and Fibonacci set hashing.
  - `2-bit` `RRPV` (`0..3`) hit promotion (`0`), `W=8`-hot insertion (`1`), cold insertion (`2`), and victim aging (`3`).
  - Incremental missing-plane tier promotion and zero-drop `SpillArena` overflow routing.
- **Specific Primitives:** `CPS_CACHE_WAYS = 16`, `SrripCacheSlotMeta`, `d_cache_{hi4,lo4,tail16,patches}`, `d_spill_{hi4,lo4,tail16,patches}` (`pin_conflicts == 0`).
- **Has NOTHING To Do With:** Serial GPU free-list compaction kernels, `PagedAttention` `KV`-cache block tables, or permanent static weight pinning.
- **Revealed Implementation & First-Principles WHY:** [Repo Doc 02 — Mechanism 06](02_REVEALED_IMPLEMENTATION_AND_FIRST_PRINCIPLES_WHY.md#mechanism-06-revealed-16-way-2-bit-srrip-plug-cachearena-and-spillarena) · [Google Doc Scratchpad 02 — Mechanism 06](https://docs.google.com/document/d/1lQIuxKOaBOlvM9S2GvRG626BrvYNLK40NiNpjWyPTQc/edit#heading=h.f4xaz48x5kzb)

---

## Mechanism 07: Model-Internal Activation Pointers, W=8 Recency, and Miss-Delta Prefetch

- **Plain-English Base Explanation:** We do **not** attach an external neural router or guess blind columns. **The model's own live activations point to which `RAM` plugs are needed next.** Lightweight `GPU` pointer kernels take a quick `RMSNorm` or `SwiGLU` preview of the coarse projection output, weight each folded channel by `costate_g * |act[k]| * ||Delta_{:,k}||_2` plus an `8-word` repeat-history boost (`W=8`), skip in-layer baked columns in `O(1)`, and compute the set difference (`P_exact \ P_pred`) so `PCIe` stages *only* the plugs not already present.
- **Disjoint Operation Set:**
  - GPU preview `RMSNorm` and `SwiGLU` channel magnitude evaluation.
  - `8-bit` `W=8` recency shift-register tracking (`popcount >= 2` -> hot) and `O(1)` baked-column skipping.
  - Costate-weighted channel ranking, interior tier slicing (`Exact` vs. `Prog8`), and `P_exact \ P_pred` miss-delta reconciliation.
- **Specific Primitives:** `cps_pointer_rmsnorm_mag_kernel`, `cps_pointer_swiglu_mag_kernel`, `CpsRecencyBitsetW8`, `CpsChannelPlanEntry`, `cps_reconcile_pointer_miss_delta`.
- **Has NOTHING To Do With:** Mixture-of-Experts (`MoE`) learned gating networks, external auxiliary neural predictors, or speculative token-tree draft models.
- **Revealed Implementation & First-Principles WHY:** [Repo Doc 02 — Mechanism 07](02_REVEALED_IMPLEMENTATION_AND_FIRST_PRINCIPLES_WHY.md#mechanism-07-revealed-model-internal-activation-pointers-and-miss-delta-prefetch) · [Google Doc Scratchpad 02 — Mechanism 07](https://docs.google.com/document/d/1lQIuxKOaBOlvM9S2GvRG626BrvYNLK40NiNpjWyPTQc/edit#heading=h.2biux8v35uj)

---

## Mechanism 08: Coarse Draft Navigation and Strictly Isolated Disposable Preview KV

- **Plain-English Base Explanation:** Because the `4-bit` base (+ in-layer baked columns) is already computationally navigable, it can run ahead (`draft`) with `0` plug descriptors to gauge confidence (`top1 - top2` logit margin) and give prefetching lead time. **Hard safety wall:** coarse draft passes write **exclusively** into a separate disposable scratch buffer (`Preview KV`) and are **forbidden** from touching `Canonical KV`. A `64-bit` hash seal checks `Canonical KV` and terminates immediately with **`exit 4`** on any mutation; only plug-verified states are ever committed to `Canonical KV`.
- **Disjoint Operation Set:**
  - `0 B`-descriptor base-only lookahead pass writing into `d_preview_{k,v}` and reading draft logit margin.
  - `64-bit` FNV-1a canonical `KV` integrity attestation (`exit 4` on tamper).
  - Verified-pass overwrite of `d_canonical_{k,v}`.
- **Specific Primitives:** `CpsIsolatedPreviewKv` (`d_canonical_k/v`, `d_preview_k/v`, `canonical_hash64`), `CPS_EXIT_STALE_CACHE_DETECTED` (`exit 4`).
- **Has NOTHING To Do With:** Speculative decoding using a second smaller pretrained `1B` LLM, or mutating canonical `KV` memory during unverified draft steps.
- **Revealed Implementation & First-Principles WHY:** [Repo Doc 02 — Mechanism 08](02_REVEALED_IMPLEMENTATION_AND_FIRST_PRINCIPLES_WHY.md#mechanism-08-revealed-coarse-draft-navigation-and-isolated-preview-kv) · [Google Doc Scratchpad 02 — Mechanism 08](https://docs.google.com/document/d/1lQIuxKOaBOlvM9S2GvRG626BrvYNLK40NiNpjWyPTQc/edit#heading=h.xnpdnt6wrgew)

---

## Mechanism 09: Offline Teacher Adjoint Costates and Continuous Interior G-FOLD

- **Plain-English Base Explanation:** Different layers move the final word choice by hugely different amounts. Offline (before serving), we backpropagate exact derivatives from the real `BF16` teacher's `top1 - top2` winning logit margin backwards through every layer to measure each projection's exact leverage (`costate_g`). G-FOLD convexification turns jagged on/off cliffs into **smooth straight-line interior plug budgets** (`0% < share < 100%` per projection — **never** `0%` starvation and **never** `100%` blind full-layer dumps, which abort with **`exit 3`**, and **zero** slow optimization solvers running inside the live token loop), gently trimmed between tokens by a single scalar (`lambda_t`) watching middle-layer (`L20` semantic waist) drift.
- **Disjoint Operation Set:**
  - Offline dense-teacher backward adjoint pass `g_{l,c} = ||d(z_top1 - z_top2)/d(y_{l,c})||_2`.
  - Strict open-interval `(0.01, 0.99)` calibration table validation (`exit 3` on `0.0`, `1.0`, or `NaN`).
  - `O(1)` per-token `1 / sqrt(lambda_t)` aperture scaling driven by draft margin headroom and middle-waist drift.
- **Specific Primitives:** `CpsInteriorCalibEntry` (`costate_g`, `share_exact`, `share_prog8`, `baked_col_fraction`), `CPS_EXIT_BANG_BANG_REJECTED` (`exit 3`), `shadow_lambda`.
- **Has NOTHING To Do With:** Rocket-engine `0% / 100%` bang-bang fuel switching, running `SOCP`/`LP` convex solvers inside the live decode loop, or uniform hand-guessed percentages.
- **Revealed Implementation & First-Principles WHY:** [Repo Doc 02 — Mechanism 09](02_REVEALED_IMPLEMENTATION_AND_FIRST_PRINCIPLES_WHY.md#mechanism-09-revealed-offline-adjoint-costates-and-continuous-interior-g-fold) · [Google Doc Scratchpad 02 — Mechanism 09](https://docs.google.com/document/d/1lQIuxKOaBOlvM9S2GvRG626BrvYNLK40NiNpjWyPTQc/edit#heading=h.of1hel2zkzlk)

---

## Mechanism 10: Two-Leg Dense-Teacher LTT Gate and Schema M4 Causal Bit Telemetry

- **Plain-English Base Explanation:** Two completely separate scoreboards verify correctness and physical hardware work:
  - **10A — Two-Leg Dense-Teacher LTT (Behavioral Truth):** Grades strictly against the real unquantized `BF16`/`FP32` teacher on **Leg 1** (identical forced prefix) and **Leg 2** (evaluating the real `BF16` teacher step-by-step along our model's own generated self-prefix + checking `KV` error velocity `v_KV`), so `0.00`-logit exact `50/50` teacher coin-flips are never miscounted as errors while real margin flips (`> Delta`) are caught immediately.
  - **10B — `64 B` `Schema M4` Hardware-Clock Causal Bit Ledger (Physical Work):** Eliminates noisy OS wall-clock timers inside mechanisms. Every stage seals a `64-byte` `CRC32C`-checked binary record counting exact header bits, active payload bits, physical `32-byte` `GDDR6` sectors / `64-byte` CPU cache lines touched, discarded speculative bits, committed output bits, and raw silicon clock cycles (`GPU PTX %clock64` and `CPU Ring-3 RDPMC`).
- **Disjoint Operation Set:**
  - Two-leg forced + self-prefix dense-teacher logit-loss and `v_KV` drift scoring.
  - Warp-leader PTX `%clock64` and seqlocked Linux `perf_event_open` Ring-3 `RDPMC` / `RDTSCP` cycle metering.
  - `64 B` `M4.1..M4.5` bit/sector packing, `CRC32C` sealing, mandatory `0x80` `MVE_NOT_METER_LOCK`, and fail-closed `0x07 OPEN` zero-downstream enforcement.
- **Specific Primitives:** `CpsTwoLegLttResult`, `v_KV`, `CpsCausalBitLedgerRecord64` (`64 B`), `CpsM4BodyClock`, PTX `%clock64`, `CPS_M4_FLAG_MVE_NOT_METER_LOCK` (`0x80`).
- **Has NOTHING To Do With:** Grading against quantized proxy baselines, raw greedy string matching across `0.00`-logit ties, wall-clock timers, or LLMVE semantic `Omega` meters.
- **Revealed Implementation & First-Principles WHY:** [Repo Doc 02 — Mechanism 10](02_REVEALED_IMPLEMENTATION_AND_FIRST_PRINCIPLES_WHY.md#mechanism-10-revealed-two-leg-teacher-ltt-gate-and-schema-m4-causal-bit-telemetry) · [Google Doc Scratchpad 02 — Mechanism 10](https://docs.google.com/document/d/1lQIuxKOaBOlvM9S2GvRG626BrvYNLK40NiNpjWyPTQc/edit#heading=h.b1feejakl82p)

---

## Where to Go Next (Revelatory Handoff)

- **Read the Full Current Implementation & First-Principles WHY (Document 02):** [02_REVEALED_IMPLEMENTATION_AND_FIRST_PRINCIPLES_WHY.md](02_REVEALED_IMPLEMENTATION_AND_FIRST_PRINCIPLES_WHY.md) · [Google Doc Scratchpad 02](https://docs.google.com/document/d/1lQIuxKOaBOlvM9S2GvRG626BrvYNLK40NiNpjWyPTQc/edit)
- **Read the Full Google Drive Project 6 Reconciliation & Unforgotten `0x07 OPEN` Ledger (Document 03):** [03_MASTER_PROJECT_OUTLINE_AND_OPEN_LEDGER.md](03_MASTER_PROJECT_OUTLINE_AND_OPEN_LEDGER.md) · [Google Doc Scratchpad 03](https://docs.google.com/document/d/1RGfho1sdOjZhdT6Ncvh5bEolLwXHmWiKJMvlwjRQ0Mg/edit)
- **Domain Architecture Reference Suite:**
  - [00_NAMING_AND_GLINT_TOMBSTONE.md](00_NAMING_AND_GLINT_TOMBSTONE.md)
  - [04_CAUSAL_DECODE_SCHEDULER_AND_DEADLINES.md](04_CAUSAL_DECODE_SCHEDULER_AND_DEADLINES.md)
  - [05_GFOLD_INTERIOR_CONVEXIFICATION_AND_COSTATES.md](05_GFOLD_INTERIOR_CONVEXIFICATION_AND_COSTATES.md)
  - [06_HTILE_SECTOR_COALESCING_AND_UNIVERSAL_KERNELS.md](06_HTILE_SECTOR_COALESCING_AND_UNIVERSAL_KERNELS.md)
  - [07_TEACHER_LTT_GATES_AND_MASSIVE_SPLIT_BOUNDS.md](07_TEACHER_LTT_GATES_AND_MASSIVE_SPLIT_BOUNDS.md)
