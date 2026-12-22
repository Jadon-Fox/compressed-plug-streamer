/* fold_unfold_pointers.h — Model-Internal Pointer Prefetching, Birddog Lookahead & G-FOLD Shares.
 *
 * Project 6 (Fold-Unfold) uses information emitted by the model itself to prefetch plugs across
 * pinned system RAM -> bounded GPU VRAM ahead of nonlinear deadlines:
 *
 *   1. Birddog ("Bird-Hound Pointing") Intra-Layer & Cross-Layer Fold Pointing:
 *      - Live folded projection outputs pass through fast preview RMSNorm / SwiGLU on the GPU
 *        to point directly at the next linear's high-impact input channels while async H2D DMA
 *        stages their bitplane plugs:
 *          * norm(x + o_fold)    -> points gate_up plug channels
 *          * swiglu(gu_fold)     -> points down plug channels
 *          * norm(x + down_fold) -> points layer L+1 qkv plug channels
 *      - Once exact activations arrive, a set-difference delta gather fetches ONLY missed channels
 *        (miss-delta reconciliation) so zero required channels are dropped.
 *
 *   2. Graduated Lookahead Cone & Isolated Disposable Preview KV:
 *      - Folded lookahead drafts k steps / layers ahead using a strictly isolated disposable
 *        preview KV buffer (never mutating canonical KV) and a W=8 8-plane cross-token recency
 *        bitset so multi-token hot channels remain pinned in VRAM without redundant PCIe DMA.
 *
 *   3. G-FOLD Continuous Interior Costate Pointer Weighting:
 *      - Offline BF16/FP32 backward-pass terminal margin sensitivities g_{l,c} > 0 weight live
 *        channel magnitudes score_k = g_{l,c} * |x_k| * col_scale_k and assign continuous
 *        interior active shares 0 < s_floor <= s_{l,c} <= s_cap < 1 across progressive tiers
 *        (rejecting binary 0.0 / 1.0 bang-bang cliff schedules fail-closed with exit code 3).
 */
#ifndef FOLD_UNFOLD_POINTERS_H
#define FOLD_UNFOLD_POINTERS_H

#include <stddef.h>
#include <stdint.h>
#include "fold_unfold_topology.h"

#ifdef __cplusplus
extern "C" {
#endif

#define FU_EXIT_BANG_BANG_REJECTED    3
#define FU_EXIT_STALE_CACHE_DETECTED  4

#define FU_GFOLD_S_FLOOR_MIN          0.01f
#define FU_GFOLD_S_CAP_MAX            0.99f
#define FU_RECENCY_WINDOW_W8          8U

typedef enum FuLinearClass {
    FU_LIN_ATTN_QKV = 0,
    FU_LIN_ATTN_O   = 1,
    FU_LIN_MLP_GU   = 2,
    FU_LIN_MLP_DOWN = 3
} FuLinearClass;

/* Static offline G-FOLD interior flight calibration entry (compiled offline, 0 hot-loop solvers) */
typedef struct FuGFoldInteriorEntry {
    uint16_t      layer_id;
    uint16_t      linear_class;    /* FuLinearClass */
    float         costate_g;       /* d(margin_BF16)/d(y) adjoint sensitivity > 0 */
    float         share_exact;     /* Interior share promoted to EXACT_BF16 / EXACT_FP32 in (0, 1) */
    float         share_prog8;     /* Additional interior share promoted to PROG_8B in (0, 1) */
} FuGFoldInteriorEntry;

/* W=8 8-plane cross-token recency tracker (1 byte per input channel k = 8 token history bits) */
typedef struct FuRecencyBitsetW8 {
    uint32_t cols_k;
    uint8_t *history_bits; /* [K] bitmask of active hits across last 8 decode steps */
} FuRecencyBitsetW8;

/* Isolated disposable preview KV buffer vs canonical KV buffer (prevents lookahead KV corruption) */
typedef struct FuIsolatedPreviewKv {
    uint32_t num_tokens_cap;
    uint32_t kv_dim;
    float   *d_canonical_k;
    float   *d_canonical_v;
    float   *d_preview_k;   /* Disposable scratch written by fold lookahead */
    float   *d_preview_v;
    uint64_t canonical_hash64;
} FuIsolatedPreviewKv;

/* Validate G-FOLD interior calibration: rejects <= 0.0, >= 1.0, or sum >= 1.0 bang-bang entries
 * fail-closed, returning FU_EXIT_BANG_BANG_REJECTED (3) on any boundary cliff violation. */
int fu_validate_gfold_interior_entry(const FuGFoldInteriorEntry *entry);

int fu_validate_gfold_calibration_table(
    const FuGFoldInteriorEntry *entries,
    size_t                      count
);

/* W=8 recency bitset lifecycle & cross-token hotness query */
int  fu_recency_w8_init(FuRecencyBitsetW8 *rb, uint32_t cols_k);
void fu_recency_w8_free(FuRecencyBitsetW8 *rb);
void fu_recency_w8_step(
    FuRecencyBitsetW8        *rb,
    const FuChannelPlanEntry *active_plan,
    uint32_t                  plan_count
);
uint32_t fu_recency_w8_hot_count(const FuRecencyBitsetW8 *rb, uint8_t min_popcount);

/* Birddog intra/cross-layer pointer generation on GPU:
 *   1. Applies preview nonlinearity (RMSNorm or SwiGLU) to folded output on device without
 *      mutating persistent residual/KV state.
 *   2. Weights channel magnitudes by G-FOLD costate g_{l,c} * (2^{e_max[k]-127}) + W=8 recency bonus.
 *   3. Emits progressive channel prefetch plan (EXACT_FP32/EXACT_BF16 on top share_exact,
 *      PROG_8B on next share_prog8, FOLD_4B on cold interior complement). */
typedef enum FuBirddogOp {
    FU_BIRDDOG_RMSNORM_LOOKAHEAD = 0, /* norm(residual + proj_fold) -> next gate_up or L+1 qkv */
    FU_BIRDDOG_SWIGLU_LOOKAHEAD  = 1  /* silu(gate_fold) * up_fold  -> next down_proj */
} FuBirddogOp;

int fu_birddog_emit_pointers_gpu(
    FuBirddogOp                 op,
    const float                *d_residual_or_gate, /* [D] residual (RMSNorm) or gate_fold (SwiGLU) */
    const float                *d_fold_out_or_up,   /* [D] proj_fold (RMSNorm) or up_fold (SwiGLU) */
    const float                *d_norm_weight,      /* [D] RMSNorm gamma (NULL for SwiGLU) */
    uint32_t                    cols_k,
    const uint8_t              *h_e_max,            /* [K] target linear column exponent anchors */
    const FuGFoldInteriorEntry *gfold_cal,
    const FuRecencyBitsetW8    *recency_w8,         /* Optional W=8 cross-token recency state */
    FuUnfoldTier                top_exact_tier,     /* FU_TIER2_EXACT_BF16 or FU_TIER3_EXACT_FP32 */
    FuChannelPlanEntry         *out_plan,           /* [<= K] emitted channel prefetch pointers */
    uint32_t                   *out_plan_count,
    FuCausalBitLedgerRecord64  *out_m4
);

/* Set-difference miss-delta reconciliation:
 * Given Birddog predicted plan P_pred (already DMA-prefetched during prior compute) and exact
 * activation plan P_exact, emits ONLY the delta channels/tiers in P_exact \ P_pred so zero
 * required channels are missed and zero already-staged channels are re-transferred. */
void fu_reconcile_birddog_miss_delta(
    uint32_t                  cols_k,
    const FuChannelPlanEntry *pred_plan,
    uint32_t                  pred_count,
    const FuChannelPlanEntry *exact_plan,
    uint32_t                  exact_count,
    FuChannelPlanEntry       *out_delta_plan,
    uint32_t                 *out_delta_count,
    uint32_t                 *out_prefetch_hits
);

/* Isolated disposable preview KV lifecycle & integrity check (proves preview lookahead never
 * overwrites canonical KV; returns FU_EXIT_STALE_CACHE_DETECTED = 4 if tampered). */
int  fu_preview_kv_create(uint32_t num_tokens_cap, uint32_t kv_dim, FuIsolatedPreviewKv *out_kv);
void fu_preview_kv_destroy(FuIsolatedPreviewKv *kv);
int  fu_preview_kv_write_canonical(FuIsolatedPreviewKv *kv, uint32_t token_idx, const float *h_k, const float *h_v);
int  fu_preview_kv_run_disposable_lookahead(FuIsolatedPreviewKv *kv, uint32_t start_tok, uint32_t horizon_k);
int  fu_preview_kv_verify_canonical_untouched(const FuIsolatedPreviewKv *kv);

#ifdef __cplusplus
}
#endif

#endif /* FOLD_UNFOLD_POINTERS_H */
