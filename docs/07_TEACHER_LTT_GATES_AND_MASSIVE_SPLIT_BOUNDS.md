# Compressed Plug Streamer (`CPS`) — Two-Leg Teacher LTT Gates & Massive RAM/VRAM Split Bounds

- **Repository:** `Jadon-Fox/compressed-plug-streamer` (GitHub Project 6)
- **Historical Lineage Tombstone:** Migrated and renamed from Project 6 `GLINT` (`GATE_RULES.md`, `MOJO_GLINT_DECODE_2026-11-09.md`, `FEASIBILITY_20B_PRELIM_2026-11-09.md`, and the `2026-12-12` Priority Hierarchy Override #1), updated to `CPSPIN01` v2 `0-ULP` reconstruction and Two-Leg Dense-Teacher Learn-Then-Test (`LTT`) verification.

---

## 1. Priority Hierarchy Lock: Capacity & Dense-Teacher Fidelity Over Raw `tok/s`

1. **Primary Telos (`P2` Lock):** Enable a massive LLM whose uncompressed `BF16`/`FP32` weights far exceed GPU VRAM (`14B` = `29.3 GB` BF16; `32B` = `64 GB` BF16; `70B` = `140 GB` BF16) to reside in compressed pinned system RAM (`128 GB` ECC DDR4 on `dl380-gen10`), stream through a strictly bounded GPU working set (`VRAM <= B`, e.g., `<= 7.5 GiB` on `8 GB sm_75` or `<= 11.0 GiB` on `12 GB sm_86`), inflate in registers before nonlinear deadlines (`RMSNorm`, `softmax`, `SwiGLU`), and land on the **original pretrained `BF16`/`FP32` teacher's trajectory**.
2. **Latency Hiding Is an Optimization Target, Never a Fidelity Veto:** Zero exposed PCIe deficit (`B_fresh <= R_PCIe * t_compute`) is pursued aggressively via export-time in-layer baking, `3-Zone` residency, `WAYS=16` 2-bit SRRIP + `SpillArena`, and model-pointer prefetch — **never** by starving plug shares below dense-teacher landing or capping parameter scale.

---

## 2. Pre-Registered Correctness, Behavioral & Negative-Control Gates

Every `CPS` build (`make all test-cpu test-gpu test-negatives && ./build/cps_cli --self-test && pixi run mojo run -I mojo mojo/test_cps_mojo.mojo`) must pass all five hard gates:

### Gate G1 — `0-ULP` Reversible Weight & Full-Plug Streamed Parity Gate
- **Codec Exhaustive Proof:** `CPS_TIER2_EXACT_BF16` must reconstruct **`0-ULP` bitwise-identical `BF16`** across all `65,536` 16-bit IEEE patterns (including signed zeros, subnormals, normals across all `254` exponents, and quiet NaNs/Infs); `CPS_TIER3_EXACT_FP32` must reconstruct **`0-ULP` bitwise-identical `FP32`**; partial-channel progression (`0% -> 5% -> ... -> 100%`) must exhibit **`20 / 20` monotone Frobenius error decay**.
- **Transport Bit-Identity Across Regimes 1, 2 & 3:** Under `full_exact_verify = 1`, `Regime 1` (resident base), `Regime 2` (full rolling base + plugs), and `Regime 3` (`3-Zone` hybrid) must produce **`0.0-ULP` (`max_logit_ulp_diff_vs_dense == 0`) bitwise-identical output logits** to the unquantized dense teacher rollout (`cps_transformer_dense_teacher_rollout`).

### Gate G2 — Two-Leg Dense-Teacher Learn-Then-Test (`LTT`) & KV Velocity Gate
- **Never** score fidelity against a quantized proxy or raw greedy token-ID string match across `0.00`-logit exact teacher ties (`decided_steps_tie050` filters positions where `z_{top1} - z_{top2} > 0.50` logits).
- **Leg 1 (Forced Teacher Prefix):** `0` decided flips (`teacher_loss = z_teacher[top1_teacher] - z_teacher[top1_cand] > Delta`) at `Delta <= 0.25` logits along identical teacher-forced prefixes.
- **Leg 2 (Free-Running Self-Prefix + `v_KV`):** Candidate generates unforced free-running tokens; the dense `BF16`/`FP32` teacher evaluates the candidate's own realized prefix step-by-step, requiring **`0` decided flips at `Delta <= 0.25`** and bounded per-step KV carried-error velocity `v_KV = |rel_err_t - rel_err_{t-1}| <= eps_KV` (`--audit-kv-velocity`).

### Gate G3 — Bounded VRAM (`VRAM <= B`) & Zero-Conflict `Zone 1B` Arena Gate
- `peak_vram_allocated_bytes <= vram_budget_bytes` (`B`) enforced fail-closed prior to every `cudaMalloc`.
- `total_pin_conflicts == 0` under `WAYS=16` 2-bit SRRIP `CacheArena` + `SpillArena`.
- `Regime 3` (`3-Zone`) must transfer strictly fewer H2D bytes than `Regime 2` full rolling (`4,412,084 B < 7,978,452 B`, **`-44.7%`** verified on `sm_86`).

### Gate G4 — Mandatory Fail-Closed Negative Controls
- `./build/cps_cli --inject-bang-bang` -> **must exit `3`** (`CPS_EXIT_BANG_BANG_REJECTED` on `0.0` or `1.0` shares).
- `./build/cps_cli --inject-stale-cache` -> **must exit `4`** (`CPS_EXIT_STALE_CACHE_DETECTED` on canonical KV mutation during preview lookahead).
- `./build/cps_cli --inject-nf4-requant` -> **must exit `5`** (`CPS_EXIT_NF4_REQUANT_BLOCKED` on pre-quantized `NF4`/`bitsandbytes` SafeTensors).

### Gate G5 — `Schema M4` Hardware Body-Clock & `ptxas` Register Gate
- All `11` CUDA kernels must compile at **`<= 38` registers with `0` bytes local/stack spill** on both `sm_86` and `sm_75` (`make check-ptxas`) and **`0` leaked `vpdp*` VNNI instructions** in cross-host binaries (`make check-vnni`).
- Every `64 B` `CpsCausalBitLedgerRecord64` must validate Castagnoli `CRC32C`, `0x80` `MVE_NOT_METER_LOCK`, non-zero hardware `%clock64` / `RDPMC` / `RDTSCP` cycles on active passes, and `M4.2 == M4.4 == M4.5 == 0` whenever `route_polarity_code == 0x07` (`OPEN`).

---

## 3. Massive-Model (`14B–70B+`) RAM/VRAM Split Arithmetic (`Ms-2080` & `dl380-gen10`)

| Model Scale | Raw `BF16` (`16 b/w`) | `CPSPIN01` v2 Full `0-ULP` Host RAM (`~11.8 b/w` w/ `IBP-RLE`) | `4-Bit` Folded Base + `6.25%` In-Layer Baked (`~4.81 b/w`) | Active Execution Regime on `8 GiB` `sm_75` (`dl380-gen10`, `128 GB` DDR4) | Active Execution Regime on `12 GiB` `sm_86` (`Ms-2080`) |
| --- | ---: | ---: | ---: | --- | --- |
| **`3.8B` (`Phi-4-mini`)** | `7.6 GB` | `~5.6 GB` | `~2.3 GB` | `Regime 1` Resident Base (`<= 4.5 GiB` VRAM) | `Regime 1` Resident Base (`<= 4.5 GiB` VRAM) |
| **`14.7B` (`Phi-4` 14B)** | `29.3 GB` | `~21.6 GB` | `~8.8 GB` | **`Regime 3` (`3-Zone`)** (`Zone 1A` all-attn + early layers + `Zone 1B` `1 GiB` SRRIP/Spill + `Zone 3` MLP ring `<= 7.5 GiB`) | `Regime 1` or **`Regime 3` (`3-Zone`)** (`<= 11.0 GiB` VRAM) |
| **`32B` (`Qwen3-32B` class)** | `64.0 GB` | `~47.2 GB` | `~19.2 GB` | **`Regime 3` (`3-Zone`)** (all-attn or early bases in `Zone 1A` + `Zone 3` rolling ring `<= 7.5 GiB`) | **`Regime 3` (`3-Zone`)** (`<= 11.0 GiB` VRAM) |
| **`70B` (`Llama-70B` class)** | `140.0 GB` | `~103.3 GB` (fits `128 GB` DDR4!) | `~42.1 GB` | **`Regime 2` / `Regime 3`** (rolling bases + `Zone 1B` SRRIP/Spill + chunked `lm_head` `<= 7.5 GiB`) | **`Regime 2` / `Regime 3`** (requires `>= 128 GB` host RAM) |

### PCIe Roofline & Reuse Leverage
- Measured pinned host-to-device DMA bandwidth: **`11.28–11.60 GB/s`** (`Ms-2080` Gen3 x16) and **`8.36 GB/s` H2D / `9.28 GB/s` D2H** (`dl380-gen10` NUMA-1 pinned Gen3 x16, currently `6/12` DDR4 channels @ `2133 MT/s` = `63.86 GB/s` STREAM Triad).
- Because `W=8` cross-token recency retains **`95%–98%`** of active folded-column plugs inside `Zone 1B` (`WAYS=16` 2-bit SRRIP + `SpillArena`) and `Zone 1A` keeps high-costate early + attention bases resident in VRAM, steady-state PCIe traffic drops from full-model streaming to `Zone 3` late-MLP base slices (amortizable `k`-fold across multi-token `RI-004` verify windows) plus the `< 5%` `P_exact \ P_pred` plug miss delta.
