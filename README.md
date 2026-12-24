# Compressed Plug Streamer (`CPSPIN01` / `CPSMDL01`)

**GitHub Project 6** — Standalone reversible IEEE `BF16` / `FP32` bitplane model-compression, Two-Boundary `3-Zone` RAM-to-VRAM plug-streaming, and model-internal activation-pointer prefetch runtime in **Mojo 1.0 (`max.gpu`)**, **CUDA (`sm_86` & `sm_75`)**, and **C11 / C++20** (zero Python).

> **Historical Lineage Tombstone (`Formerly GLINT`):** Project 6 (`users/Jadon-Fox/projects/6`) was originally incubated under `GLINT` (`Jadon-Fox/glint`, frozen intact at `fb8aeb9` as a historical receipt archive). All active Project 6 reversible `0-ULP` model-compression and `3-Zone` plug-streaming engineering lives here in `Jadon-Fox/compressed-plug-streamer` (see [`docs/00_NAMING_AND_GLINT_TOMBSTONE.md`](docs/00_NAMING_AND_GLINT_TOMBSTONE.md)).

## Core Capabilities

- **`0-ULP` Reversible Bitplane Compression (`CPSPIN01`):** Compresses dense `BF16` (`1+8+7`) and `FP32` (`1+8+23`) weights into an octave-anchored `4-bit` navigable base + progressive `hi4` + `3-bit` packed `lo3` + sparse exact IEEE patches + optional `fp32_tail16` + lossless PackBits `IBP-RLE`. Reconstructs **`0-ULP` bitwise-exact `BF16`** across all `65,536` 16-bit patterns (`~11.1–12.0 bits/weight`) and **`0-ULP` bitwise-exact `FP32`** (`~27.3–28.9 bits/weight`) with `20/20` partial-channel monotone decay. Pre-quantized `NF4`/`bitsandbytes` inputs fail closed (`exit 5`).
- **Two-Boundary `3-Zone` RAM-to-VRAM Streaming (`VRAM <= B`, Zero Runtime Heavy-Hitter Sidecars):**
  - High-sensitivity / outlier columns stay **baked directly inside each layer's `CPSPIN01` slab at export time** in native `BF16`/`FP32` (`0` plugs, `0` patches, `0` cache ways, `0` runtime pointer/descriptor bandwidth).
  - `Regime 1` (resident layer bases + streamed DDR4 plugs), `Regime 2` (full massive split rolling layer bases + plugs from pinned host DDR4), and `Regime 3` (`3-Zone` Hybrid: **Zone 1A** resident early & attention layer bases, **Zone 1B** `WAYS=16` 2-bit SRRIP `CacheArena` + conflict-free `SpillArena` with `pin_conflicts == 0` and compact `4 B` plug-slot words / `0 B` draft descriptors, **Zone 2** canonical KV + isolated disposable preview KV [`exit 4` on tamper] + chunked `lm_head`, and **Zone 3** `0-SM` async Copy-Engine rolling MLP ring).
- **Model-Internal Activation Pointers & Offline Adjoint Costates:** GPU `RMSNorm`/`SwiGLU` preview pointer kernels, `W=8` 8-plane cross-token recency bitset, set-difference miss-delta reconciler, offline exact backward-pass terminal logit-margin costate calibrator (`0 < s_floor <= s <= s_cap < 1`; bang-bang `0.0`/`1.0` rejected with `exit 3`), middle-waist shadow-price $\lambda_t$ trim, multi-shard SafeTensors Transformer runtime, and Two-Leg Teacher LTT verifier.
- **Hardware-Clock Causal Bit Telemetry (`Schema M4`):** `64 B` `CpsCausalBitLedgerRecord64` (`schema-m4-causal-bit-ledger-64b/1`) metered via GPU PTX `%clock64` and x86 Ring-3 `RDPMC` / `RDTSCP` (`0` inner wall-clocks).

## Repository Layout

- `include/` — C11/C++20/CUDA headers (`cps_causal_ledger.h`, `cps_format.h`, `cps_topology.h`, `cps_pointers.h`, `cps_transformer.h`)
- `src/` — `0-ULP` bitplane + `IBP-RLE` codec (`cps_codec.cpp`) and zero-Python multi-shard SafeTensors parser/converter (`cps_safetensors.cpp`)
- `cuda/` — `sm_86` & `sm_75` (`<= 38` regs, `0` spills) inflate GEMV, `3-Zone` SRRIP/Spill streamer, GPU pointer kernels, and multi-layer Transformer runtime
- `mojo/` — Mojo 1.0 `cps` package (`causal_ledger.mojo`, `bitplane.mojo`, `safetensors.mojo`, `topology_and_pointers.mojo`, `gpu_kernels.mojo`) and `test_cps_mojo.mojo`
- `tools/cps_cli.cpp` — End-to-end CLI (`--self-test`, `--convert-safetensors`, `--calibrate-costates`, `--inject-bang-bang`, `--inject-stale-cache`, `--inject-nf4-requant`)
- `tests/` — Exhaustive CPU (`test_cps_cpu.cpp`, ASan/UBSan) and live GPU (`test_cps_gpu.cu`) test suites
- `docs/` — Revelatory mechanism architecture series & migrated Project 6 specifications:
  - [`docs/00_NAMING_AND_GLINT_TOMBSTONE.md`](docs/00_NAMING_AND_GLINT_TOMBSTONE.md) — Official naming authority & historical `GLINT` tombstone
  - [`docs/01_BASE_MECHANISMS_AND_DISJOINT_PRIMITIVES.md`](docs/01_BASE_MECHANISMS_AND_DISJOINT_PRIMITIVES.md) — **Start Here:** Base concepts, disjoint operation sets & specific primitives
  - [`docs/02_REVEALED_IMPLEMENTATION_AND_FIRST_PRINCIPLES_WHY.md`](docs/02_REVEALED_IMPLEMENTATION_AND_FIRST_PRINCIPLES_WHY.md) — Revealed implementation outline & first-principles `WHY`
  - [`docs/03_MASTER_PROJECT_OUTLINE_AND_OPEN_LEDGER.md`](docs/03_MASTER_PROJECT_OUTLINE_AND_OPEN_LEDGER.md) — Master Project 6 outline reconciliation & unforgotten `0x07 OPEN` ledger
  - [`docs/04_CAUSAL_DECODE_SCHEDULER_AND_DEADLINES.md`](docs/04_CAUSAL_DECODE_SCHEDULER_AND_DEADLINES.md) — Within-token causal dependency graph & nonlinear deadlines (`H-R2`–`H-R4`)
  - [`docs/05_GFOLD_INTERIOR_CONVEXIFICATION_AND_COSTATES.md`](docs/05_GFOLD_INTERIOR_CONVEXIFICATION_AND_COSTATES.md) — G-FOLD continuous interior convexification, adjoint costates & `L20` waist `lambda_t`
  - [`docs/06_HTILE_SECTOR_COALESCING_AND_UNIVERSAL_KERNELS.md`](docs/06_HTILE_SECTOR_COALESCING_AND_UNIVERSAL_KERNELS.md) — `32 B` GDDR6 sector coalescing, inline register inflation & universal kernels
  - [`docs/07_TEACHER_LTT_GATES_AND_MASSIVE_SPLIT_BOUNDS.md`](docs/07_TEACHER_LTT_GATES_AND_MASSIVE_SPLIT_BOUNDS.md) — Two-Leg Teacher LTT gates, negative controls & `14B–70B+` split bounds
- `scripts/check-project-isolation.mjs` — Fail-closed zero-Python, zero-system-temp, zero-cross-project, and zero-wall-clock isolation firewall

## Build & Verify

```bash
node scripts/check-project-isolation.mjs
make all test-cpu test-gpu test-negatives
./build/cps_cli --self-test
pixi run mojo run -I mojo mojo/test_cps_mojo.mojo
```
