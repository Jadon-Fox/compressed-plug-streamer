/* model_pointer_prefetch.cu — GPU Activation-Pointer Generation, W=8 Recency, Preview KV & Shares.
 *
 * Implements model-internal pointer prefetching across RAM -> VRAM ONLY for non-baked folded columns:
 *   - Columns already baked directly into the model layers (CPS_COL_IS_BAKED(col_map[k])) have
 *     0 plug residual and are skipped in O(1) — zero pointers emitted, zero cache contention,
 *     zero runtime bandwidth utilization.
 */
#include "cps_pointers.h"
#include <cuda_runtime.h>
#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <vector>

#define CPS_PTR_BLOCK 256

namespace {

__global__ __launch_bounds__(CPS_PTR_BLOCK)
void cps_pointer_rmsnorm_mag_kernel(
    const float * __restrict__ d_residual,
    const float * __restrict__ d_base_out,
    const float * __restrict__ d_gamma,
    float       * __restrict__ d_abs_act_out,
    uint64_t    * __restrict__ d_clocks_out,
    uint32_t     dim
) {
    __shared__ float s_sumsq[CPS_PTR_BLOCK];
    __shared__ uint64_t s_warp_clk[CPS_PTR_BLOCK / 32];
    const uint32_t tid = threadIdx.x;
    const uint32_t lane = tid & 31U;
    const uint32_t warp_id = tid >> 5U;

    uint64_t c0 = 0ULL;
    if (lane == 0U) c0 = static_cast<uint64_t>(clock64());

    float local_sq = 0.0f;
    for (uint32_t i = tid; i < dim; i += CPS_PTR_BLOCK) {
        float h = d_residual[i] + d_base_out[i];
        local_sq += h * h;
    }
    s_sumsq[tid] = local_sq;
    __syncthreads();

    for (uint32_t stride = CPS_PTR_BLOCK / 2U; stride > 0U; stride >>= 1U) {
        if (tid < stride) s_sumsq[tid] += s_sumsq[tid + stride];
        __syncthreads();
    }
    const float inv_rms = rsqrtf(s_sumsq[0] / static_cast<float>(dim) + 1e-5f);

    for (uint32_t i = tid; i < dim; i += CPS_PTR_BLOCK) {
        float g = d_gamma ? d_gamma[i] : 1.0f;
        float v = (d_residual[i] + d_base_out[i]) * inv_rms * g;
        d_abs_act_out[i] = fabsf(v);
    }

    if (lane == 0U) {
        uint64_t c1 = static_cast<uint64_t>(clock64());
        s_warp_clk[warp_id] = (c1 >= c0) ? (c1 - c0) : 0ULL;
    }
    __syncthreads();
    if (tid == 0U && d_clocks_out) {
        uint64_t mx = 0ULL;
        for (uint32_t w = 0; w < CPS_PTR_BLOCK / 32U; ++w) {
            if (s_warp_clk[w] > mx) mx = s_warp_clk[w];
        }
        d_clocks_out[0] = mx;
    }
}

__global__ __launch_bounds__(CPS_PTR_BLOCK)
void cps_pointer_swiglu_mag_kernel(
    const float * __restrict__ d_gate_base,
    const float * __restrict__ d_up_base,
    float       * __restrict__ d_abs_act_out,
    uint64_t    * __restrict__ d_clocks_out,
    uint32_t     dim
) {
    __shared__ uint64_t s_warp_clk[CPS_PTR_BLOCK / 32];
    const uint32_t tid = threadIdx.x;
    const uint32_t lane = tid & 31U;
    const uint32_t warp_id = tid >> 5U;

    uint64_t c0 = 0ULL;
    if (lane == 0U) c0 = static_cast<uint64_t>(clock64());

    for (uint32_t i = tid; i < dim; i += CPS_PTR_BLOCK) {
        float g = d_gate_base[i];
        float silu = g / (1.0f + expf(-g));
        d_abs_act_out[i] = fabsf(silu * d_up_base[i]);
    }

    if (lane == 0U) {
        uint64_t c1 = static_cast<uint64_t>(clock64());
        s_warp_clk[warp_id] = (c1 >= c0) ? (c1 - c0) : 0ULL;
    }
    __syncthreads();
    if (tid == 0U && d_clocks_out) {
        uint64_t mx = 0ULL;
        for (uint32_t w = 0; w < CPS_PTR_BLOCK / 32U; ++w) {
            if (s_warp_clk[w] > mx) mx = s_warp_clk[w];
        }
        d_clocks_out[0] = mx;
    }
}

__global__ __launch_bounds__(CPS_PTR_BLOCK)
void cps_preview_kv_lookahead_write_kernel(
    float   * __restrict__ d_preview_k,
    float   * __restrict__ d_preview_v,
    uint32_t offset_elems,
    uint32_t count_elems,
    float    seed_val
) {
    const uint32_t idx = blockIdx.x * CPS_PTR_BLOCK + threadIdx.x;
    if (idx < count_elems) {
        d_preview_k[offset_elems + idx] = seed_val + static_cast<float>(idx) * 0.001f;
        d_preview_v[offset_elems + idx] = -seed_val - static_cast<float>(idx) * 0.001f;
    }
}

uint64_t fnv1a64_bytes(const void *data, size_t nbytes) {
    const uint8_t *p = static_cast<const uint8_t *>(data);
    uint64_t h = 0xCBF29CE484222325ULL;
    for (size_t i = 0; i < nbytes; ++i) {
        h ^= static_cast<uint64_t>(p[i]);
        h *= 0x100000001B3ULL;
    }
    return h;
}

uint8_t popcount_u8(uint8_t v) {
    uint8_t c = 0U;
    while (v) {
        c += (v & 1U);
        v >>= 1U;
    }
    return c;
}

void rank_and_emit_plan(
    const float                 *abs_act,
    uint32_t                     cols_k,
    const uint32_t              *h_col_map,
    const float                 *h_col_plug_l2,
    const uint8_t               *h_e_max,
    const CpsInteriorCalibEntry *calib,
    const CpsRecencyBitsetW8    *recency_w8,
    CpsPlugTier                  top_exact_tier,
    CpsChannelPlanEntry         *out_plan,
    uint32_t                    *out_plan_count
) {
    struct ScoredCol {
        float    score;
        uint32_t col_k;
        uint8_t  is_hot;
    };
    std::vector<ScoredCol> ranked;
    ranked.reserve(cols_k);

    for (uint32_t k = 0; k < cols_k; ++k) {
        if (h_col_map && CPS_COL_IS_BAKED(h_col_map[k])) {
            /* Weight is already baked directly inside the layer — never emit runtime plug pointers! */
            continue;
        }
        const uint32_t f = h_col_map ? h_col_map[k] : k;
        float col_err_norm = 1.0f;
        if (h_col_plug_l2) {
            col_err_norm = h_col_plug_l2[k] + 1e-7f;
        } else if (h_e_max) {
            col_err_norm = std::ldexp(1.0f, static_cast<int>(h_e_max[f]) - 127);
        }
        uint8_t pop = 0U;
        if (recency_w8 && recency_w8->history_bits && k < recency_w8->cols_k) {
            pop = popcount_u8(recency_w8->history_bits[k]);
        }
        const float recency_boost = 1.0f + 0.05f * static_cast<float>(pop);
        ScoredCol sc;
        sc.score  = calib->costate_g * std::fabs(abs_act[k]) * col_err_norm * recency_boost;
        sc.col_k  = k;
        sc.is_hot = (pop >= 2U) ? 1U : 0U;
        ranked.push_back(sc);
    }

    const uint32_t fold_cnt = static_cast<uint32_t>(ranked.size());
    if (fold_cnt == 0U) {
        *out_plan_count = 0U;
        return;
    }

    std::sort(ranked.begin(), ranked.end(), [](const ScoredCol &a, const ScoredCol &b) {
        if (a.score != b.score) return a.score > b.score;
        return a.col_k < b.col_k;
    });

    uint32_t n_exact = static_cast<uint32_t>(std::ceil(calib->share_exact * static_cast<float>(fold_cnt)));
    if (n_exact < 1U) n_exact = 1U;
    if (n_exact >= fold_cnt) n_exact = (fold_cnt > 1U) ? (fold_cnt - 1U) : 1U;

    uint32_t n_prog = static_cast<uint32_t>(std::floor(calib->share_prog8 * static_cast<float>(fold_cnt)));
    if (n_exact + n_prog >= fold_cnt) {
        n_prog = (fold_cnt > n_exact + 1U) ? (fold_cnt - n_exact - 1U) : 0U;
    }

    uint32_t emitted = 0U;
    for (uint32_t i = 0; i < n_exact; ++i) {
        out_plan[emitted].col_k     = ranked[i].col_k;
        out_plan[emitted].tier      = top_exact_tier;
        out_plan[emitted].is_hot_w8 = ranked[i].is_hot;
        ++emitted;
    }
    for (uint32_t i = 0; i < n_prog; ++i) {
        out_plan[emitted].col_k     = ranked[n_exact + i].col_k;
        out_plan[emitted].tier      = CPS_TIER1_PROG_8B;
        out_plan[emitted].is_hot_w8 = ranked[n_exact + i].is_hot;
        ++emitted;
    }
    *out_plan_count = emitted;
}

} // namespace

extern "C" {

int cps_validate_interior_entry(const CpsInteriorCalibEntry *entry) {
    if (!entry) return -1;
    if (!(entry->costate_g > 0.0f) || std::isnan(entry->costate_g) || std::isinf(entry->costate_g)) {
        return CPS_EXIT_BANG_BANG_REJECTED;
    }
    if (entry->share_exact < CPS_INTERIOR_S_FLOOR_MIN || entry->share_exact > CPS_INTERIOR_S_CAP_MAX) {
        return CPS_EXIT_BANG_BANG_REJECTED;
    }
    if (entry->share_prog8 < 0.0f || (entry->share_exact + entry->share_prog8) > CPS_INTERIOR_S_CAP_MAX) {
        return CPS_EXIT_BANG_BANG_REJECTED;
    }
    if (entry->baked_col_fraction < 0.0f || entry->baked_col_fraction > 1.0f || std::isnan(entry->baked_col_fraction)) {
        return CPS_EXIT_BANG_BANG_REJECTED;
    }
    return 0;
}

int cps_validate_calibration_table(const CpsInteriorCalibEntry *entries, size_t count) {
    if (!entries || count == 0U) return -1;
    for (size_t i = 0; i < count; ++i) {
        int rc = cps_validate_interior_entry(&entries[i]);
        if (rc != 0) return rc;
    }
    return 0;
}

float cps_waist_update_shadow_lambda(
    float current_lambda,
    float draft_margin_delta,
    float target_margin_delta,
    float waist_rel_drift
) {
    float lam = (current_lambda > 0.05f) ? current_lambda : 1.0f;
    if (draft_margin_delta < target_margin_delta || waist_rel_drift > 0.08f) {
        lam *= 0.80f;
    } else if (draft_margin_delta > 2.5f * target_margin_delta && waist_rel_drift < 0.03f) {
        lam *= 1.08f;
    }
    if (lam < 0.25f) lam = 0.25f;
    if (lam > 2.50f) lam = 2.50f;
    return lam;
}

CpsInteriorCalibEntry cps_apply_shadow_lambda_to_entry(
    const CpsInteriorCalibEntry *base_entry,
    float                        shadow_lambda
) {
    CpsInteriorCalibEntry out = *base_entry;
    const float inv_sqrt_lam = 1.0f / std::sqrt(std::max(0.25f, shadow_lambda));
    float s_ex = std::clamp(base_entry->share_exact * inv_sqrt_lam, 0.08f, 0.88f);
    float s_pr = std::clamp(base_entry->share_prog8 * inv_sqrt_lam, 0.02f, 0.96f - s_ex);
    out.share_exact = s_ex;
    out.share_prog8 = std::max(0.0f, s_pr);
    return out;
}

int cps_recency_w8_init(CpsRecencyBitsetW8 *rb, uint32_t cols_k) {
    if (!rb || cols_k == 0U) return -1;
    rb->cols_k = cols_k;
    rb->history_bits = static_cast<uint8_t *>(std::calloc(cols_k, 1U));
    return rb->history_bits ? 0 : -2;
}

void cps_recency_w8_free(CpsRecencyBitsetW8 *rb) {
    if (!rb) return;
    std::free(rb->history_bits);
    rb->history_bits = nullptr;
    rb->cols_k = 0U;
}

void cps_recency_w8_step(
    CpsRecencyBitsetW8        *rb,
    const CpsChannelPlanEntry *active_plan,
    uint32_t                   plan_count
) {
    if (!rb || !rb->history_bits) return;
    for (uint32_t k = 0; k < rb->cols_k; ++k) {
        rb->history_bits[k] = static_cast<uint8_t>(rb->history_bits[k] << 1U);
    }
    for (uint32_t i = 0; i < plan_count; ++i) {
        uint32_t k = active_plan[i].col_k;
        if (k < rb->cols_k && active_plan[i].tier >= CPS_TIER1_PROG_8B) {
            rb->history_bits[k] |= 1U;
        }
    }
}

uint32_t cps_recency_w8_hot_count(const CpsRecencyBitsetW8 *rb, uint8_t min_popcount) {
    if (!rb || !rb->history_bits) return 0U;
    uint32_t cnt = 0U;
    for (uint32_t k = 0; k < rb->cols_k; ++k) {
        if (popcount_u8(rb->history_bits[k]) >= min_popcount) ++cnt;
    }
    return cnt;
}

uint8_t cps_recency_w8_is_hot(const CpsRecencyBitsetW8 *rb, uint32_t col_k, uint8_t min_popcount) {
    if (!rb || !rb->history_bits || col_k >= rb->cols_k) return 0U;
    return (popcount_u8(rb->history_bits[col_k]) >= min_popcount) ? 1U : 0U;
}

int cps_emit_model_pointers_gpu(
    CpsPointerLookaheadOp        op,
    const float                 *d_residual_or_gate,
    const float                 *d_base_out_or_up,
    const float                 *d_norm_weight,
    uint32_t                     cols_k,
    const uint32_t              *h_col_map,
    const float                 *h_col_plug_l2,
    const uint8_t               *h_e_max,
    const CpsInteriorCalibEntry *calib,
    const CpsRecencyBitsetW8    *recency_w8,
    CpsPlugTier                  top_exact_tier,
    CpsChannelPlanEntry         *out_plan,
    uint32_t                    *out_plan_count,
    CpsCausalBitLedgerRecord64  *out_m4
) {
    if (!d_residual_or_gate || !d_base_out_or_up || !calib || !out_plan || !out_plan_count || cols_k == 0U) {
        return -1;
    }
    int vrc = cps_validate_interior_entry(calib);
    if (vrc != 0) return vrc;

    float *d_abs_act = nullptr;
    uint64_t *d_clk = nullptr;
    if (cudaMalloc(&d_abs_act, cols_k * sizeof(float)) != cudaSuccess ||
        cudaMalloc(&d_clk, sizeof(uint64_t)) != cudaSuccess) {
        cudaFree(d_abs_act);
        cudaFree(d_clk);
        return -2;
    }

    if (op == CPS_PTR_RMSNORM_LOOKAHEAD) {
        cps_pointer_rmsnorm_mag_kernel<<<1, CPS_PTR_BLOCK>>>(
            d_residual_or_gate, d_base_out_or_up, d_norm_weight, d_abs_act, d_clk, cols_k
        );
    } else {
        cps_pointer_swiglu_mag_kernel<<<1, CPS_PTR_BLOCK>>>(
            d_residual_or_gate, d_base_out_or_up, d_abs_act, d_clk, cols_k
        );
    }

    std::vector<float> h_abs(cols_k, 0.0f);
    uint64_t gpu_clks = 0ULL;
    cudaMemcpy(h_abs.data(), d_abs_act, cols_k * sizeof(float), cudaMemcpyDeviceToHost);
    cudaMemcpy(&gpu_clks, d_clk, sizeof(uint64_t), cudaMemcpyDeviceToHost);
    cudaFree(d_abs_act);
    cudaFree(d_clk);

    rank_and_emit_plan(
        h_abs.data(), cols_k, h_col_map, h_col_plug_l2, h_e_max, calib, recency_w8, top_exact_tier, out_plan, out_plan_count
    );

    if (out_m4) {
        const uint64_t in_bytes = static_cast<uint64_t>(cols_k) * sizeof(float) * 2ULL;
        cps_m4_pack_and_seal(
            out_m4,
            sizeof(CpsInteriorCalibEntry) * 8ULL,
            in_bytes * 8ULL,
            ((in_bytes + 31ULL) / 32ULL) * 256ULL,
            0ULL,
            static_cast<uint64_t>(*out_plan_count) * sizeof(CpsChannelPlanEntry) * 8ULL,
            gpu_clks,
            cps_m4_fnv1a32(CPS_M4_MECH_POINTER_PREFETCH_STR),
            calib->layer_id,
            CPS_M4_POLARITY_PLUS1,
            static_cast<uint8_t>(CPS_M4_FLAG_MVE_NOT_METER_LOCK | CPS_M4_FLAG_GPU_32B_SECTOR | CPS_M4_CLOCK_GPU_SM_CLOCK64),
            cols_k - (*out_plan_count)
        );
    }
    return 0;
}

int cps_emit_pointers_from_activation_host(
    const float                 *h_x,
    uint32_t                     cols_k,
    const uint32_t              *h_col_map,
    const float                 *h_col_plug_l2,
    const uint8_t               *h_e_max,
    const CpsInteriorCalibEntry *calib,
    const CpsRecencyBitsetW8    *recency_w8,
    CpsPlugTier                  top_exact_tier,
    CpsChannelPlanEntry         *out_plan,
    uint32_t                    *out_plan_count
) {
    if (!h_x || !calib || !out_plan || !out_plan_count || cols_k == 0U) return -1;
    int vrc = cps_validate_interior_entry(calib);
    if (vrc != 0) return vrc;
    rank_and_emit_plan(h_x, cols_k, h_col_map, h_col_plug_l2, h_e_max, calib, recency_w8, top_exact_tier, out_plan, out_plan_count);
    return 0;
}

void cps_reconcile_pointer_miss_delta(
    uint32_t                   cols_k,
    const CpsChannelPlanEntry *pred_plan,
    uint32_t                   pred_count,
    const CpsChannelPlanEntry *exact_plan,
    uint32_t                   exact_count,
    CpsChannelPlanEntry       *out_delta_plan,
    uint32_t                  *out_delta_count,
    uint32_t                  *out_prefetch_hits
) {
    if (!out_delta_plan || !out_delta_count) return;
    std::vector<uint8_t> staged_tier(cols_k, static_cast<uint8_t>(CPS_TIER0_BASE_4B));
    for (uint32_t i = 0; i < pred_count; ++i) {
        if (pred_plan[i].col_k < cols_k && static_cast<uint8_t>(pred_plan[i].tier) > staged_tier[pred_plan[i].col_k]) {
            staged_tier[pred_plan[i].col_k] = static_cast<uint8_t>(pred_plan[i].tier);
        }
    }

    uint32_t delta_cnt = 0U;
    uint32_t hits = 0U;
    for (uint32_t i = 0; i < exact_count; ++i) {
        uint32_t k = exact_plan[i].col_k;
        if (k >= cols_k) continue;
        if (staged_tier[k] >= static_cast<uint8_t>(exact_plan[i].tier)) {
            ++hits;
        } else {
            out_delta_plan[delta_cnt++] = exact_plan[i];
        }
    }
    *out_delta_count = delta_cnt;
    if (out_prefetch_hits) *out_prefetch_hits = hits;
}

int cps_preview_kv_create(uint32_t num_tokens_cap, uint32_t kv_dim, CpsIsolatedPreviewKv *out_kv) {
    if (!out_kv || num_tokens_cap == 0U || kv_dim == 0U) return -1;
    std::memset(out_kv, 0, sizeof(*out_kv));
    out_kv->num_tokens_cap = num_tokens_cap;
    out_kv->kv_dim = kv_dim;
    const size_t nbytes = static_cast<size_t>(num_tokens_cap) * static_cast<size_t>(kv_dim) * sizeof(float);
    if (cudaMalloc(&out_kv->d_canonical_k, nbytes) != cudaSuccess ||
        cudaMalloc(&out_kv->d_canonical_v, nbytes) != cudaSuccess ||
        cudaMalloc(&out_kv->d_preview_k, nbytes) != cudaSuccess ||
        cudaMalloc(&out_kv->d_preview_v, nbytes) != cudaSuccess) {
        cps_preview_kv_destroy(out_kv);
        return -2;
    }
    cudaMemset(out_kv->d_canonical_k, 0, nbytes);
    cudaMemset(out_kv->d_canonical_v, 0, nbytes);
    cudaMemset(out_kv->d_preview_k, 0, nbytes);
    cudaMemset(out_kv->d_preview_v, 0, nbytes);

    std::vector<uint8_t> zeros(nbytes * 2U, 0U);
    out_kv->canonical_hash64 = fnv1a64_bytes(zeros.data(), zeros.size());
    return 0;
}

void cps_preview_kv_destroy(CpsIsolatedPreviewKv *kv) {
    if (!kv) return;
    cudaFree(kv->d_canonical_k);
    cudaFree(kv->d_canonical_v);
    cudaFree(kv->d_preview_k);
    cudaFree(kv->d_preview_v);
    std::memset(kv, 0, sizeof(*kv));
}

int cps_preview_kv_write_canonical(CpsIsolatedPreviewKv *kv, uint32_t token_idx, const float *h_k, const float *h_v) {
    if (!kv || !h_k || !h_v || token_idx >= kv->num_tokens_cap) return -1;
    const size_t off = static_cast<size_t>(token_idx) * kv->kv_dim;
    const size_t row_bytes = static_cast<size_t>(kv->kv_dim) * sizeof(float);
    cudaMemcpy(kv->d_canonical_k + off, h_k, row_bytes, cudaMemcpyHostToDevice);
    cudaMemcpy(kv->d_canonical_v + off, h_v, row_bytes, cudaMemcpyHostToDevice);

    const size_t total_elems = static_cast<size_t>(kv->num_tokens_cap) * kv->kv_dim;
    std::vector<float> snap(total_elems * 2U);
    cudaMemcpy(snap.data(), kv->d_canonical_k, total_elems * sizeof(float), cudaMemcpyDeviceToHost);
    cudaMemcpy(snap.data() + total_elems, kv->d_canonical_v, total_elems * sizeof(float), cudaMemcpyDeviceToHost);
    kv->canonical_hash64 = fnv1a64_bytes(snap.data(), snap.size() * sizeof(float));
    return 0;
}

int cps_preview_kv_run_disposable_lookahead(CpsIsolatedPreviewKv *kv, uint32_t start_tok, uint32_t horizon_k) {
    if (!kv || start_tok + horizon_k > kv->num_tokens_cap) return -1;
    const uint32_t off = start_tok * kv->kv_dim;
    const uint32_t cnt = horizon_k * kv->kv_dim;
    const uint32_t grid = (cnt + CPS_PTR_BLOCK - 1U) / CPS_PTR_BLOCK;
    cps_preview_kv_lookahead_write_kernel<<<grid, CPS_PTR_BLOCK>>>(
        kv->d_preview_k, kv->d_preview_v, off, cnt, 42.25f
    );
    return (cudaDeviceSynchronize() == cudaSuccess) ? 0 : -2;
}

int cps_preview_kv_verify_canonical_untouched(const CpsIsolatedPreviewKv *kv) {
    if (!kv || !kv->d_canonical_k || !kv->d_canonical_v) return -1;
    const size_t total_elems = static_cast<size_t>(kv->num_tokens_cap) * kv->kv_dim;
    std::vector<float> snap(total_elems * 2U);
    cudaMemcpy(snap.data(), kv->d_canonical_k, total_elems * sizeof(float), cudaMemcpyDeviceToHost);
    cudaMemcpy(snap.data() + total_elems, kv->d_canonical_v, total_elems * sizeof(float), cudaMemcpyDeviceToHost);
    uint64_t cur = fnv1a64_bytes(snap.data(), snap.size() * sizeof(float));
    return (cur == kv->canonical_hash64) ? 0 : CPS_EXIT_STALE_CACHE_DETECTED;
}

} // extern "C"
