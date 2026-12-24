# Compressed Plug Streamer (`CPS`) — Naming Authority & Historical `GLINT` Tombstone

- **Active Repository:** `Jadon-Fox/compressed-plug-streamer` (`/home/workspace/fractal-deployment/compressed-plug-streamer`)
- **Project Board:** GitHub Project 6 (`https://github.com/users/Jadon-Fox/projects/6`)
- **Binary Wire Contracts:** `CPSPIN01` v2 (per-linear compressed tensor slab), `CPSMDL01` (multi-layer model bundle), `schema-m4-causal-bit-ledger-64b/1` (`64 B` hardware-clock causal bit ledger)
- **Historical Lineage Tombstone (`Formerly GLINT`):**
  - Project 6 was originally incubated under the repository name **`GLINT`** (`Jadon-Fox/glint`, with early October 2026 board drafts briefly misnumbered `"Project 7"`).
  - On `2026-12-22`–`2026-12-24`, `Jadon-Fox/glint` (`main @ fb8aeb9`) was **frozen intact as a historical archive** so earlier lossy-codebook and `RI-006` `Phi-4-mini` (3.8B) / `microsoft/phi-4` (14.7B) empirical receipts remain byte-verifiable in place.
  - All active Project 6 engineering — **reversible `0-ULP` IEEE `BF16`/`FP32` bitplane model compression, export-time in-layer native baking, Two-Boundary `3-Zone` RAM-to-VRAM plug streaming (`WAYS=16` 2-bit SRRIP `CacheArena` + `SpillArena`), model-internal activation-pointer prefetch, offline backward-pass adjoint costate G-FOLD convexification, Two-Leg Teacher LTT, and `64 B` `Schema M4` causal bit telemetry** — lives exclusively in **`Jadon-Fox/compressed-plug-streamer`**.

---

## 1. Terminology Migration Map (`Historical GLINT` -> `Compressed Plug Streamer`)

To prevent conceptual confusion when reading migrated architectural documents or historical Project 6 Drive records, every legacy `GLINT` term maps to its clean-room `Compressed Plug Streamer` (`CPS`) primitive as follows:

| Historical `GLINT` Term (Tombstoned) | Active `Compressed Plug Streamer` (`CPS`) Primitive | Why the Name & Representation Changed |
| --- | --- | --- |
| `GLINT` (Project 6 incubation repo) | **Compressed Plug Streamer (`CPS`)** (`Jadon-Fox/compressed-plug-streamer`) | Names the exact physical function: reversible compressed model storage in system RAM + on-demand plug streaming into bounded GPU VRAM (`VRAM <= B`). |
| `4-bit Gaussian Hole` / `nearest_pin_v1` | **Contiguous Layer Base Slab (`[col_map \| baked_bf16/fp32 \| e_max \| base4]`)** | Replaces lossy lookup codebooks with export-time in-layer native `BF16`/`FP32` baked outlier columns plus a lookup-free `1 B` IEEE exponent anchor `e_max` and `4-bit` octave offset `base4`. |
| `4-bit Child Plug` / `RI-006 Q4_sym` | **Progressive Reversible Bitplane Plugs (`plug_hi4`, `plug_lo3`, `plug_fp32_tail16`, `CpsOutlierPatch8`, `IBP-RLE`)** | Reconstructs **`0-ULP` bitwise-identical IEEE `BF16` and `FP32`** across `100%` of float patterns with strict `20/20` partial-channel monotonicity (not lossy quantization). |
| `Runtime Heavy-Hitter Sidecar` (`d_perm_*`) | **Export-Time In-Layer Native Baking (`CPS_COL_BAKED_FLAG = 0x80000000`)** | Always-hot outlier columns stay natively inside the layer at export time (`0` plugs, `0` cache ways, `0` runtime tracking, `-29.0%` runtime H2D bytes). |
| `2-Slot Whole-Layer Ring` / `8-Way Hash Pool` | **Two-Boundary `3-Zone` Topology + `WAYS=16` 2-Bit SRRIP `CacheArena` & `SpillArena`** | Eliminates `3.5M–4.0M` 8-way hash `pin_conflicts` (`pin_conflicts == 0`), keeps early + all-layer attention bases resident (`Zone 1A`), and rolls oversized late MLPs via `0-SM` Copy-Engine DMA (`Zone 3`). |
| `Bird-Dog Skeleton` / `|x| Rank` | **Model-Internal GPU `RMSNorm`/`SwiGLU` Activation Pointers + `W=8` Recency + Miss-Delta (`P_exact \ P_pred`)** | Uses the model's own intermediate activations weighted by `costate_g * |act[k]| * ||Delta_{:,k}||_2` to stage only unpredicted missing plug tiers. |
| `ref100m` Agreement / Wall-Clock `ms/tok` | **Two-Leg Dense-Teacher LTT (`Leg 1` Forced + `Leg 2` Self-Prefix + `v_KV`) & `64 B` `Schema M4` Body-Clock Ledger** | Anchors fidelity strictly to the unquantized `BF16`/`FP32` teacher and meters physical `32 B` GDDR6 sector bits against GPU PTX `%clock64` and CPU Ring-3 `RDPMC`. |

---

## 2. Hard Isolation Invariants (`scripts/check-project-isolation.mjs`)

Every commit in `Jadon-Fox/compressed-plug-streamer` is gated fail-closed by `node scripts/check-project-isolation.mjs`:

1. **Zero Python (`0` `.py` files anywhere in the repo):** All codecs, SafeTensors converters, costate calibrators, GPU kernels, and LTT verifiers are native **Mojo 1.0 (`max.gpu`)**, **CUDA C++ (`sm_86` & `sm_75`)**, and **C11 / C++20**.
2. **Zero Cross-Project Coupling:** Zero imports, headers, or custody bricks from non-LLM sibling database repositories, vector stores, or training harnesses.
3. **Zero Lossy Codebooks or Misnumbered Identifiers:** Legacy lossy codebook tables and misnumbered October 2026 `"Project 7"` symbol prefixes remain permanently quarantined to the frozen `Jadon-Fox/glint` archive.
4. **Zero Runtime Wall-Clock Timers:** Runtime and kernel files (`include/`, `src/`, `cuda/`, `mojo/cps/`) use hardware body clocks (`%clock64`, Ring-3 `RDPMC`, `RDTSCP`) exclusively.
