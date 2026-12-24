# Compressed Plug Streamer (`CPS`) — `32 B` Sector Coalescing, Inline Register Inflation & Universal Kernels

- **Repository:** `Jadon-Fox/compressed-plug-streamer` (GitHub Project 6)
- **Historical Lineage Tombstone:** Migrated and renamed from Project 6 `GLINT` (`HTILE_SMEM.md` and `KERNEL_FACTORY.md`), upgraded from historical lossy codebook table lookups to lookup-free `0-ULP` IEEE bitplane register inflation (`CPSPIN01` v2) across Ampere `sm_86` and Turing `sm_75`.

---

## 1. Universal Model-Agnostic Kernel Principle ("Do Not Generate a New Kernel Per LLM")

`Compressed Plug Streamer` compiles **one** universal set of zero-Python C++20 / CUDA (`sm_86` & `sm_75`) / Mojo 1.0 (`max.gpu`) kernels (`cps_codec.cpp`, `cps_safetensors.cpp`, `htile_inflate_gemv.cu`, `streaming_topology.cu`, `model_pointer_prefetch.cu`, `transformer_runtime.cu`, and `mojo/cps/*.mojo`).

Any dense `BF16` or `FP32` SafeTensors checkpoint (`llama`, `phi4` `3.8B` & `14.7B`, `qwen2/3`, `gemma4` text backbone) converts offline into a standardized `CPSMDL01` bundle without recompiling or specializing kernels per model:

```text
Multi-Shard SafeTensors (BF16 / FP16 / FP32) + config.json
        |  cps_cli --convert-safetensors (0 Python; NF4 -> exit 5 HARD_BLOCK)
        v
CPSMDL01 Bundle (cps_bundle.cfg + layer_LLL_{qkv,o,gu,down}.cpspin + .col_l2 + .f32 norms/emb)
        |  CpsGpuStreamer (Regime 1 Resident | Regime 2 Full Rolling | Regime 3 3-Zone SRRIP+Spill)
        v
cps_streamed_htile_gemv_kernel (In-Layer Baked BF16/FP32 + Inline 4-Tier 0-ULP Register Inflate)
```

---

## 2. Boundary-2 Coalesced `[K, N_pad]` GDDR6 Sector Layout (`32 B` Alignment)

In early unaligned row-major prototypes, adjacent threads in a 32-thread warp stepped across `N` output rows separated by `K / 2` bytes, touching dozens of scattered `32-byte` GDDR6 memory sectors per step.

In `CPSPIN01` v2 (`include/cps_format.h`, `cuda/htile_inflate_gemv.cu`):
1. **Column-Major `[K, N_pad]` Transposition:** Every linear matrix `W[N, K]` is stored column-major by input channel `k`, with output rows padded to `N_pad = (N + 63) & ~63` (`CPS_ROW_PAD_MULTIPLE = 64` nibbles = **`32 bytes` = exact `1` GDDR6 hardware sector**).
2. **Coalesced Warp Sector Reads:** Threads `tid = 0..31` in a warp map to contiguous output rows `row_n = blockIdx.x * 256 + tid`. At step `k`:
   - If `CPS_COL_IS_BAKED(col_map[k])` is `1` (in-layer baked native column), `32` consecutive threads read `32` contiguous `BF16` (`64 B` = `2` sectors) or `FP32` (`128 B` = `4` sectors) elements in **one coalesced transaction** with `1.000x` sector utilization (`M4.3 == M4.2`).
   - If `CPS_COL_IS_BAKED(col_map[k])` is `0` (folded column `f`), `32` consecutive threads read `16` contiguous packed nibble bytes (`byte_off = row_n >> 1`) from `d_base4_slab` (and from `Zone 1B` `d_cache_*` or `d_spill_*` when `tier >= CPS_TIER1_PROG_8B`), broadcasting `d_x[k]`, `d_e_max[f]`, and `d_fold_plug_words[f]` uniformly across the entire 32-lane warp.
3. **Zero Shared-Memory / Constant-Memory Codebook Bottleneck:** Because `cps_inflate_inline_u32` reconstructs exact IEEE-754 bit patterns purely with `6` integer shift/mask ALU operations (`sign | ((e_anchor - code3) << 23) | (man7 << 16) | lo16`), `CPS` eliminates `__constant__` and `__shared__` codebook lookup tables completely!

---

## 3. Register Pressure, Zero-Spill Gate & PTX `%clock64` Epilogue (`sm_86` & `sm_75`)

Every CUDA kernel in `cuda/` enforces single-argument `__launch_bounds__(BLOCK)` paired with `-maxrregcount=38` and `#pragma unroll 1` on inner reduction loops so `ptxas` never spills to local memory on either Ampere `sm_86` (`RTX 3060`) or Turing `sm_75` (`RTX 2080`).

Verified via `make check-ptxas` (`0` bytes stack frame, `0` bytes spill stores/loads across all `11` kernels):
- `cps_htile_direct_gemv_kernel` & `cps_streamed_htile_gemv_kernel`: `30..32` regs (`sm_86`), `32..34` regs (`sm_75`), `0` spills.
- `cps_pointer_rmsnorm_mag_kernel` & `cps_pointer_swiglu_mag_kernel`: `16..20` regs, `0` spills.
- `cps_dense_gemv_kernel`, `cps_rmsnorm_kernel`, `cps_rope_and_kv_write_kernel`, `cps_gqa_attention_kernel`, `cps_swiglu_kernel`, `cps_residual_add_kernel`: `10..27` regs, `0` spills.
- Warp-leader (`lane == 0`) PTX `clock64()` entry/exit timestamps reduce across `8` warps in `64 B` of `__shared__` memory (`s_warp_clocks[8]`) with **zero global atomics** and **zero `%globaltimer` `1,024 ns` quantization**.
