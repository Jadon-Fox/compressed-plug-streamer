# Project 6 (`Fold-Unfold`) — Canonical Architecture & Provenance Firewall

## 1. Telos: Separating Stored Model Capacity from Permanent VRAM Residency Without Quantization Loss

The primary purpose of **Fold-Unfold** is enabling massive pretrained BF16 and FP32 models (whose dense weights far exceed active GPU VRAM) to reside in compressed bitplane form across system RAM (`128 GB` ECC DDR4) and a strictly bounded moving GPU VRAM working set ($\text{VRAM} \le B$), dynamically unfolding/reconstructing weights into full **BF16 (`16-bit`)** or **FP32 (`32-bit`)** compute representations before nonlinear deadlines (`RMSNorm`, `softmax`, `SwiGLU`).

- **Compressed, NOT Quantized:** Quantized models permanently discard information and substitute a low-bit surrogate distribution. `Fold-Unfold` preserves the complete IEEE bit information in progressive bitplane plugs (`FUPIN01`: `fold4` + `plug_hi4` + `plug_lo4` + `FuOutlierPatch8` + `plug_fp32_tail16` + lossless IBP byte-plane RLE) so full plug application yields **`0-ULP` bit-exact IEEE BF16** and **`0-ULP` bit-exact IEEE FP32**.
- **Capacity & Teacher Fidelity Over Zero-Stall Veto:** Zero exposed PCIe deficit is an optimization target of model-pointer prefetching and `WAYS=16` `CacheArena` reuse—never a justification to starve plug decompression below pretrained BF16/FP32 teacher landing fidelity.

## 2. Five Distinct Primitives (Never Conflated)

1. **Fold (`fold4`):** Compact `4-bit` octave-anchored navigable representation (`0.5 B/w`) directly computable on GPU without `absmax` lookup tables.
2. **Unfold (`fu_inflate_inline_u32` / H-TILE Inflate):** First-class storage-to-compute bitplane transformation reconstructing progressive `8-bit`, exact `16-bit` BF16, or exact `32-bit` FP32 floats with explicit `Schema M4` causal-bit telemetry.
3. **Conditional Relational Refinement:** Pointwise-monotone additive bitplane refinement ($A \leftarrow A + X_k \Delta_k$) into persistent FP32 accumulators prior to nonlinearities, evicting transient plug buffers immediately upon their last consumer event.
4. **Stream (Two-Boundary Topology):** Boundary-1 `0-SM` Copy-Engine `cudaMemcpyAsync` from pinned host DDR4 into bounded VRAM (`Regime 1` resident fold or `Regime 2` double-buffered rolling fold ring + `WAYS=16` `CacheArena` + conflict-free `spill_arena`) coupled to Boundary-2 `32 B`-sector-coalesced warp loads.
5. **Model-Internal Pointer Prefetch (`Birddog` + Lookahead Cone + G-FOLD Interior Costates):** Using the model's own folded activations (`RMSNorm` / `SwiGLU` Birddog lookahead), isolated disposable preview-KV horizon cones, `W=8` cross-token recency bitsets, and offline BF16/FP32 adjoint costates ($0 < s_{\text{floor}} \le s_{l,c} \le s_{\text{cap}} < 1$) to prefetch active RAM plug channels ahead of compute.

## 3. Epistemic State Discipline (`Designed != Implemented != Demonstrated`)

- **Implemented & Demonstrated in Repository CI / Hardware Self-Tests:**
  - Exhaustive `65,536 / 65,536` `0-ULP` IEEE BF16 bit-pattern bijection and `262,144`-weight `< 1.0x` lossless BF16 & FP32 compression + `20/20` partial-channel monotonicity (`tests/test_bitplane_exact_cpu.cpp`).
  - Live GPU (`sm_86` RTX 3060 & `sm_75` Turing binary target) `0.0-ULP` `CACHE_BIT_EXACT` Boundary-1 + Boundary-2 streaming under Regime 1 and Regime 2 (`VRAM <= B`), `WAYS=16` + `spill_arena` `0` `pin_conflicts`, `0` mid-token host syncs, Birddog RMSNorm/SwiGLU GPU pointer generation + miss-delta reconciliation, `W=8` recency tracking, isolated disposable preview-KV verification, `<= 38`-register / `0`-spill `G2` `%clock64` `Schema M4` telemetry, and Mojo 1.0 `max.gpu` kernel parity (`tests/test_fold_unfold_gpu.cu`, `mojo/test_fold_unfold.mojo`).
- **Kept Explicitly `0x07 OPEN` Until Full Multi-Layer Checkpoint Campaign Receipts Land:**
  - Multi-layer end-to-end `14B–70B` free-running checkpoint decode throughput and Two-Leg LTT curves under the new `FUPIN01` bitplane container on `dl380-gen10` (`128 GB` DDR4 + `RTX 2080 sm_75`).
