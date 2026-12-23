/* cps_transformer.h — Multi-Layer Dense SafeTensors Transformer Runtime, Adjoint Costates & LTT.
 *
 * Project 6 (Compressed Plug Streamer) full dense multi-layer LLM pipeline:
 *   1. Pure C++20 zero-Python single-shard & multi-shard SafeTensors + config.json parser/writer
 *      supporting dense BF16 / FP16 / FP32 checkpoints (llama, phi4 3.8B & 14B, qwen2/3, gemma4)
 *      with fail-closed HARD_BLOCK (exit code 5) on pre-quantized NF4 / bitsandbytes inputs.
 *   2. CPSMDL01 compressed model bundle exporter: converts all 4*L linear projections (qkv_proj,
 *      o_proj, gate_up_proj, down_proj) into 0-ULP reversible CPSPIN01 bitplane base + plug slabs
 *      while keeping embed_tokens, lm_head, and RMSNorm weights unquantized.
 *   3. Offline BF16/FP32 Backward-Pass Terminal Margin Adjoint Costate Calibrator: computes exact
 *      d(margin_teacher)/d(y_{l,c}) across all 4*L linears and emits continuous interior shares
 *      0 < s_floor <= s_{l,c} <= s_cap < 1 plus permanent heavy-hitter column budgets.
 *   4. GPU Streamed Multi-Layer Transformer Forward & Draft-Verify KV-Cache Autoregressive Decode:
 *      executes RMSNorm, double-precision host-table RoPE/LongRoPE, causal GQA online-softmax KV
 *      attention, SwiGLU MLP, double-buffered chunked lm_head, and 3-Zone / Regime-1 / Regime-2
 *      pointer-driven RAM-to-VRAM plug streaming inside hard VRAM <= B.
 *   5. Native Two-Leg BF16/FP32-Teacher Learn-Then-Test (LTT) Verifier (Leg 1 forced teacher prefix
 *      + Leg 2 free-running self-prefix + optional KV carried-error velocity v_KV).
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
    int            tied_embeddings; /* 1 = tied embed_tokens/lm_head, 0 = untied */
    float          rms_eps;
    double         rope_theta;
    float          rope_scale;      /* 1.0 standard, >1.0 LongRoPE attention scaling */
    uint32_t       v_chunk;         /* Double-buffered lm_head vocabulary tile size */
} CpsTransformerConfig;

/* Per-step decoded token & margin record for Two-Leg Teacher LTT evaluation */
typedef struct CpsDecodeStepTrace {
    uint32_t step_idx;
    uint32_t prefix_token;
    uint32_t top1_token;
    uint32_t top2_token;
    float    top1_logit;
    float    top2_logit;
    float    margin_top1_top2;
    float    logit_at_teacher_top1; /* Filled during Two-Leg LTT comparison */
    float    kv_step_velocity_err;  /* Populated when audit_kv_velocity == 1 */
} CpsDecodeStepTrace;

typedef struct CpsDecodeRunSummary {
    CpsSplitRegime             regime;
    uint64_t                   vram_budget_bytes;
    uint64_t                   peak_vram_allocated_bytes;
    uint64_t                   total_h2d_bytes;
    uint64_t                   total_permanent_heavy_hits;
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
    uint32_t decided_steps_tie050;        /* Steps where teacher margin > 0.50 */
    uint32_t exact_top1_matches;
    uint32_t decided_flips_delta_0125;
    uint32_t decided_flips_delta_0250;    /* Primary landing gate: must equal 0 */
    uint32_t decided_flips_delta_0375;
    uint32_t decided_flips_delta_0500;
    float    max_margin_erosion;
    float    kv_velocity_err_max;
} CpsTwoLegLttResult;

/* Write a deterministic multi-shard Hugging Face SafeTensors checkpoint (config.json +
 * model.safetensors.index.json + 2 shards) for clean-room end-to-end testing without external network.
 * If inject_nf4_contamination == 1, embeds a pre-quantized NF4 marker to test exit-5 HARD_BLOCK. */
int cps_safetensors_write_synthetic_checkpoint(
    const char                 *out_dir,
    const CpsTransformerConfig *cfg,
    uint32_t                    seed,
    int                         inject_nf4_contamination
);

/* Parse config.json + single/multi-shard .safetensors directory, block NF4 inputs (exit 5),
 * and convert all 4*L linear layers into a CPSMDL01 compressed bundle directory. */
int cps_safetensors_convert_to_bundle(
    const char                 *safetensors_dir,
    const char                 *out_bundle_dir,
    CpsTransformerConfig       *out_cfg,
    uint64_t                   *out_raw_linear_bytes,
    uint64_t                   *out_compressed_linear_bytes,
    CpsCausalBitLedgerRecord64 *out_m4
);

/* Offline Exact BF16/FP32 Backward-Pass Terminal Logit-Margin Adjoint Costate Probe:
 * Runs exact dense forward + backpropagation from d(z_top1 - z_top2) across all 4*L linears
 * on calibration token sequences, emitting continuous interior shares (0 < s_floor <= s <= s_cap < 1)
 * and permanent Zone 1A heavy-hitter column allocations. */
int cps_calibrate_offline_teacher_costates(
    const char            *safetensors_dir,
    const uint32_t        *calib_tokens,   /* [n_seqs * seq_len] */
    uint32_t               n_seqs,
    uint32_t               seq_len,
    uint32_t               permanent_heavy_cols_budget,
    CpsInteriorCalibEntry *out_calib_4L    /* [4 * n_layers] */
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

/* Exact unquantized dense BF16/FP32 multi-layer Transformer teacher rollout (forced or freerun) */
int cps_transformer_dense_teacher_rollout(
    const char         *safetensors_dir,
    const uint32_t     *prompt_tokens,
    uint32_t            prompt_len,
    uint32_t            gen_tokens,
    const uint32_t     *forced_continuation, /* NULL for free-running autoregressive generation */
    CpsDecodeStepTrace *out_steps,           /* [gen_tokens] */
    float              *out_final_logits     /* Optional [gen_tokens * vocab_size] */
);

/* Bounded-VRAM GPU streamed multi-layer Transformer rollout (Regime 1, Regime 2, or 3-Zone Regime 3)
 * supporting both full-plug 0-ULP reconstruction (full_exact_verify = 1) and pointer-driven
 * continuous interior G-FOLD prefetch + async base-draft lookahead (full_exact_verify = 0). */
int cps_transformer_streamed_gpu_rollout(
    const char                  *bundle_dir,
    CpsSplitRegime               regime,
    uint64_t                     vram_budget_bytes,
    const CpsInteriorCalibEntry *calib_4L,            /* [4 * n_layers], NULL -> uniform 100% exact */
    int                          full_exact_verify,   /* 1 = 100% active channels at top_exact_tier (0-ULP proof) */
    uint32_t                     draft_horizon_k,     /* 0 = direct decode, >=1 = async base draft-verify */
    int                          audit_kv_velocity,   /* 0 in prod (saves 2x pass), 1 in LTT audit */
    const uint32_t              *prompt_tokens,
    uint32_t                     prompt_len,
    uint32_t                     gen_tokens,
    const uint32_t              *forced_continuation, /* NULL for free-running decode */
    CpsDecodeStepTrace          *out_steps,           /* [gen_tokens] */
    float                       *out_final_logits,    /* Optional [gen_tokens * vocab_size] */
    CpsDecodeRunSummary         *out_summary
);

/* Score streamed rollout against dense BF16/FP32 teacher rollout under Two-Leg LTT */
int cps_score_two_leg_teacher_ltt(
    const CpsDecodeStepTrace *teacher_steps,
    const float              *teacher_logits, /* [gen_tokens * vocab_size] */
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
