# Compressed Plug Streamer (`CPS`) — G-FOLD Continuous Interior Convexification & Adjoint Costates

- **Repository:** `Jadon-Fox/compressed-plug-streamer` (GitHub Project 6)
- **Historical Lineage Tombstone:** Migrated and renamed from Project 6 `GLINT` (`GFOLD_SELECTION_2026-11-15` and the `2026-11-18` / `2026-12-12` G-FOLD Convexification Scratchpad), reconciled with clean-room `CPSPIN01` v2 in-layer native baking, `cps_calibrate_offline_teacher_costates`, and the `2026-12-17` middle semantic-waist (`L20`) discovery.

---

## 1. Functional Isomorphism (`P3 / P4` & `S38`: Straight-Line Interior Medium, Never Rocket Bang-Bang)

We do **not** use G-FOLD (Acikmese & Blackmore lossless convexification) for aerospace fuel minimization or `0% / 100%` bang-bang thrust switching. In aerospace landing, bang-bang switching is an artifact of minimizing a *linear* scalar propellant integral across a thrust-flameout hole.

In **Compressed Plug Streamer (`CPS`)**, G-FOLD convexification transforms three jagged, non-convex inference cliffs into **three smooth straight-line manifolds** ordered toward a fixed exterior landing standard (the pretrained `BF16`/`FP32` teacher) with **zero online iterative solvers inside the token hot loop**:

| G-FOLD Functional Role | `Compressed Plug Streamer` (`CPS`) Realization | Preserved Mathematical Relation & Domain Delta (`S38`) |
| --- | --- | --- |
| **Fixed Terminal Landing Cone** | Pretrained dense `BF16`/`FP32` teacher decided logit margin (`Delta`) + bounded KV carried-error velocity (`v_KV <= eps_KV`) | Fidelity is a **fixed exterior viability set** (`Two-Leg Teacher LTT`), never an open-ended scalar loss or quantized proxy (`ref100m`). |
| **Linear Pre-Deadline Dynamics** | `y = W_baked * x_baked + W_base4 * x_fold + sum_{f} u_f(tier) * Delta_f(tier) * x_f` before `RMSNorm`, `softmax`, or `SwiGLU` | Exactly linear in progressive folded-column plug controls `u_f` up to the nonlinear activation deadline (`Oct 27` persistent-accumulator identity). |
| **Strictly Convex Interior Curve (`E''(s) > 0`)** | Sorting folded channels by `costate_g * |x_k| * ||Delta_{:,k}||_2` over continuous share `0 < s_floor <= s_{l,c} <= s_cap < 1` | Heavy-tailed Transformer activations produce a **strictly convex diminishing-error curve** (`E''(s) > 0`), so KKT stationarity (`E'(s) + lambda * B = 0`) sits strictly in the **open interior `(0, 1)`** — never at `0%` starvation or `100%` dead-channel dumps (`exit 3`). |
| **Backward-Propagated Costate (`g_{l,c}`)** | `costate_g = ||d(z_{top1} - z_{top2}) / d(y_{l,c})||_2 > 0` (`cps_calibrate_offline_teacher_costates`) | Exact terminal logit-margin sensitivity propagated backward through `lm_head`, `RMSNorm`, `SwiGLU`, and causal `GQA` across all `4*L` projections. |
| **Receding-Horizon Scalar Shadow Price (`lambda_t`)** | `cps_waist_update_shadow_lambda` & `cps_apply_shadow_lambda_to_entry` (`s_eff = clamp(s_ref / sqrt(lambda_t), 0.08, 0.88)`) | `O(1)` inter-token scalar aperture trim driven by draft logit margin headroom and middle semantic-waist KV drift (`S78`; `0` hot-loop solvers). |

---

## 2. Three Historical Empirical Proofs That Shaped the `CPS` Control Law

*(Recorded from verified Project 6 hardware sweeps during the historical `GLINT` incubation phase and enforced structurally in `compressed-plug-streamer`.)*

### 2.1 Why Unweighted `g_{l,c} == 1` Absolute-Energy Pricing Failed (`H-G1` Null, `S66`)
- On `2,047` teacher-forced `Phi-4-mini` positions, a global one-price threshold with `g_{l,c} = 1` underperformed per-linear selection at `10%`, `25%`, and `40%` byte budgets (`95.21% / 95.65% / 97.02%` vs. `95.60% / 96.68% / 97.66%` top-1).
- **Physical Reason (`S66`):** Every projection feeds a residual stream rescaled by `RMSNorm`. Counting raw unweighted `|x|^2 ||Delta||^2` optimizes absolute "miles per gallon" energy instead of **relational terminal margin impact**. Introducing true backward-pass terminal logit-margin adjoint costates `g_{l,c}` lifted top-`|c|` landing-effect recall by **`+10.99` to `+13.51` percentage points** at equal bytes, cut worst-case omitted margin error by **`78.8%`**, and revealed a **`6.48x` (`o_proj`) and `5.73x` (`down_proj`) sensitivity gradient** between early (`L00–L19`) and late (`L20–L39`) layers on `Phi-4` `14.7B`.

### 2.2 Why `0% / 100%` Layerwise Bang-Bang Failed (`2.36x` Latency Penalty)
- On `384` forced-context `Set A` positions, `15%` uniform + `100%` bang-bang `gate_up` bloated decode latency from `56.5 ms/tok` to **`133.3 ms/tok` (`2.36x` slower!)** hauling `> 60%` near-zero dead channels, while achieving the exact same **`0` decided flips** as a smooth `+5%` interior increase (`15% -> 20%` interior share at `17.70 tok/s`).
- Consequently, `cps_validate_interior_entry` (`include/cps_pointers.h`, `cuda/model_pointer_prefetch.cu`) enforces `0.01 <= share_exact <= share_exact + share_prog8 <= 0.99` and `costate_g > 0`, terminating fail-closed with **`CPS_EXIT_BANG_BANG_REJECTED` (`exit 3`)** on any `0.0` or `1.0` bang-bang schedule (`cps_cli --inject-bang-bang`).

### 2.3 Why Middle Semantic Waist (`L20`) Governs `lambda_t` Instead of Pre-Logit Late Layers (`L36`)
- On `96`-token `microsoft/phi-4` `14.7B` trajectories (`2026-12-17` `G4` `96 GB` Blackwell probe), degenerate repetition thrashing caused usable active capacity `Phi_{E,t}` (`Parseval` orthogonality verified to `<= 1.832e-7`) at **`L20_o_proj` (middle semantic waist)** to drop **`3.52x`** (`4.387 -> 1.247`), whereas late pre-logit **`L36_o_proj` inverted `1.96x` higher** (`19.49 -> 38.18`) because repetition loops constructively align late attention heads onto the repeated token.
- Therefore, `CPS` couples `shadow_lambda` (`cps_waist_update_shadow_lambda`) to both draft logit margin headroom and carried state/KV drift rather than trusting late-layer activation norms alone.

---

## 3. Dual Use of Offline Adjoint Costates in `CPSMDL01`

In `Jadon-Fox/compressed-plug-streamer`, `cps_calibrate_offline_teacher_costates` drives **two** complementary mechanisms without runtime overhead:
1. **Export-Time In-Layer Native Baking (`baked_col_fraction`):** Guides which chronic high-impact columns in high-costate projections stay baked directly inside each layer's `CPSPIN01` v2 base slab in native `BF16`/`FP32` (`0` runtime plugs or pointers).
2. **Dynamic Folded-Column Interior Shares (`share_exact`, `share_prog8`):** Governs how many remaining folded columns (`K_fold`) are promoted dynamically per step to `Tier 2/3` (`0-ULP` exact `BF16`/`FP32`) and `Tier 1` (`8-bit` progressive `base4 + hi4`).
