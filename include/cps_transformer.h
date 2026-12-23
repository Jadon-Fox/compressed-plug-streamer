/* cps_transformer.h — Multi-Layer Dense SafeTensors Transformer Runtime, Adjoint Costates & LTT.
 *
 * Project 6 (Compressed Plug Streamer) full dense multi-layer LLM pipeline:
 *   1. Pure C++20 zero-Python single-shard & multi-shard SafeTensors + config.json parser/writer
 *      supporting dense BF16 / FP16 / FP32 checkpoints (llama, phi4 3.8B & 14B, qwen2/3, gemma4)
 *      with fail-closed HARD_BLOCK (exit code 5) on pre-quantized NF4 / bitsandbytes inputs.
 *   2. CPSMDL01 compressed model bundle exporter: bakes offline-calibrated high-sensitivity /
 *      outlier columns directly into each layer's CPSPIN01 slab at native BF16/FP32 while folding
 *      the remaining compressible columns into 0-ULP reversible base4 + progressive plugs.
 *   3. Offline BF16/FP32 Backward-Pass Terminal Margin Adjoint Costate Calibrator: computes exact
 *      d(margin_teacher)/d(y_{l,c}) across all 4*L linears to guide export-time in-layer baking
 *      and continuous interior plug shares 0 < s_floor <= s_{l,c} <= s_cap < 1.
 *   4. GPU Streamed Multi-Layer Transformer Forward & Draft-Verify KV-Cache Autoregressive Decode
 *      with zero runtime heavy-hitter sidecar overhead.
 *   5. Native Two-Leg BF16/FP32-Teacher Learn-Then-Test (LTT) Verifier.
 */
#ifndef CPS_TRANSFORMER_H
#define CPS_TRANSFORMER_H

#include <stddef.h>
#include <stdint.h>
#include "cps_pointers.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct CpsTransformerConfig {
    CpsModelFamily family;
    CpsSourceDtype source_dtype;
    uint32_t       n_layers;
    uint32_t       hidden_dim;
    uint32_t       inter_dim;
    uint32_t       n_q_heads;
    uint32_t       n_kv_heads;
    uint32_t       head_dim;
    uint32_t       rot_dim;
    uint32_t       vocab_size;
    int            tied_embeddings;
    float          rms_eps;
    double         rope_theta;
    float          rope_scale;
    uint32_t       v_chunk;
} CpsTransformerConfig;

typedef struct CpsDecodeStepTrace {
    uint32_t step_idx;
    uint32_t prefix_token;
    uint32_t top1_token;
    uint32_t top2_token;
    float    top1_logit;
    float    top2_logit;
    float    margin_top1_top2;
    float    logit_at_teacher_top1;
    float    kv_step_velocity_err;
} CpsDecodeStepTrace;

typedef struct CpsDecodeRunSummary {
    CpsSplitRegime             regime;
    uint64_t                   vram_budget_bytes;
    uint64_t                   peak_vram_allocated_bytes;
    uint64_t                   total_h2d_bytes;
    uint64_t                   total_baked_layer_cols;
    uint64_t                   total_cache_hits;
    uint64_t                   total_cache_misses;
    uint64_t                   total_spill_allocs;
    uint64_t                   total_pin_conflicts;
    uint64_t                   total_mid_token_host_syncs;
    uint32_t                   draft_proposed_tokens;
    uint32_t                   draft_accepted_tokens;
    float                      max_logit_abs_diff_vs_dense;
    uint32_t                   max_logit_ulp_diff_vs_dense;
    float                      kv_velocity_err_mean;
    float                      kv_velocity_err_max;
    uint64_t                   total_gpu_clocks;
    CpsCausalBitLedgerRecord64 m4_decode;
} CpsDecodeRunSummary;

typedef struct CpsTwoLegLttResult {
    uint32_t total_steps;
    uint32_t decided_steps_tie050;
    uint32_t exact_top1_matches;
    uint32_t decided_flips_delta_0125;
    uint32_t decided_flips_delta_0250;
    uint32_t decided_flips_delta_0375;
    uint32_t decided_flips_delta_0500;
    float    max_margin_erosion;
    float    kv_velocity_err_max;
} CpsTwoLegLttResult;

int cps_safetensors_write_synthetic_checkpoint(
    const char                 *out_dir,
    const CpsTransformerConfig *cfg,
    uint32_t                    seed,
    int                         inject_nf4_contamination
);

/* Convert SafeTensors checkpoint to CPSMDL01 bundle, baking offline-calibrated high-sensitivity
 * columns directly into each layer's CPSPIN01 slab (default ~6.25% top-delta columns if calib_4L == NULL). */
int cps_safetensors_convert_to_bundle_with_calib(
    const char                  *safetensors_dir,
    const char                  *out_bundle_dir,
    const CpsInteriorCalibEntry *calib_4L,
    CpsTransformerConfig        *out_cfg,
    uint64_t                    *out_raw_linear_bytes,
    uint64_t                    *out_compressed_linear_bytes,
    CpsCausalBitLedgerRecord64  *out_m4
);

int cps_safetensors_convert_to_bundle(
    const char                 *safetensors_dir,
    const char                 *out_bundle_dir,
    CpsTransformerConfig       *out_cfg,
    uint64_t                   *out_raw_linear_bytes,
    uint64_t                   *out_compressed_linear_bytes,
    CpsCausalBitLedgerRecord64 *out_m4
);

int cps_calibrate_offline_teacher_costates(
    const char            *safetensors_dir,
    const uint32_t        *calib_tokens,
    uint32_t               n_seqs,
    uint32_t               seq_len,
    float                  max_baked_col_fraction,
    CpsInteriorCalibEntry *out_calib_4L
);

int cps_save_calibration_tsv(
    const char                  *tsv_path,
    const CpsInteriorCalibEntry *entries,
    uint32_t                     count
);

int cps_load_calibration_tsv(
    const char            *tsv_path,
    CpsInteriorCalibEntry *out_entries,
    uint32_t               max_entries,
    uint32_t              *out_count
);

int cps_transformer_dense_teacher_rollout(
    const char         *safetensors_dir,
    const uint32_t     *prompt_tokens,
    uint32_t            prompt_len,
    uint32_t            gen_tokens,
    const uint32_t     *forced_continuation,
    CpsDecodeStepTrace *out_steps,
    float              *out_final_logits
);

int cps_transformer_streamed_gpu_rollout(
    const char                  *bundle_dir,
    CpsSplitRegime               regime,
    uint64_t                     vram_budget_bytes,
    const CpsInteriorCalibEntry *calib_4L,
    int                          full_exact_verify,
    uint32_t                     draft_horizon_k,
    int                          audit_kv_velocity,
    const uint32_t              *prompt_tokens,
    uint32_t                     prompt_len,
    uint32_t                     gen_tokens,
    const uint32_t              *forced_continuation,
    CpsDecodeStepTrace          *out_steps,
    float                       *out_final_logits,
    CpsDecodeRunSummary         *out_summary
);

int cps_score_two_leg_teacher_ltt(
    const CpsDecodeStepTrace *teacher_steps,
    const float              *teacher_logits,
    const CpsDecodeStepTrace *candidate_steps,
    const float              *candidate_logits,
    uint32_t                  gen_tokens,
    uint32_t                  vocab_size,
    CpsTwoLegLttResult       *out_ltt
);

#ifdef __cplusplus
}
#endif

#endif /* CPS_TRANSFORMER_H */
