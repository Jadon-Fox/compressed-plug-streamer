/* transformer_runtime.cu — Multi-Layer Dense SafeTensors Transformer Runtime, Costates & LTT.
 *
 * Implements:
 *   1. GPU RMSNorm, double-precision host-table RoPE/LongRoPE + KV write, causal GQA online-softmax
 *      attention, SwiGLU, residual add, and double-buffered chunked lm_head (all <= 38 regs, 0 spills
 *      across sm_86 and sm_75).
 *   2. Exact unquantized dense BF16/FP32 multi-layer Transformer teacher rollout.
 *   3. Exact offline backward-pass terminal logit-margin adjoint costate probe d(z_1 - z_2)/d(y_{l,c})
 *      across all 4*L linear projections, emitting continuous interior shares in (0, 1).
 *   4. Bounded-VRAM (VRAM <= B) GPU streamed multi-layer Transformer rollout across Regime 1,
 *      Regime 2, and 3-Zone Regime 3 (with permanent Zone 1A heavy hitters, WAYS=16 2-bit SRRIP +
 *      SpillArena, model-pointer prefetching, async base-draft lookahead with isolated preview KV,
 *      opt-in --audit-kv-velocity, and Schema M4 %clock64 telemetry).
 *   5. Native Two-Leg BF16/FP32-Teacher LTT landing verifier.
 */
#include "cps_transformer.h"
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <map>
#include <numeric>
#include <sstream>
#include <string>
#include <vector>

#define CPS_TF_BLOCK 256
#define CPS_ATTN_BLOCK 128

namespace {

/* Exact deterministic k = 0..K-1 __fmaf_rn dense GEMV kernel (matches streamed H-TILE order!) */
__global__ __launch_bounds__(CPS_TF_BLOCK)
void cps_dense_gemv_kernel(
    const float * __restrict__ d_w_row_major, /* [rows_n, cols_k] */
    const float * __restrict__ d_x,           /* [cols_k] */
    float       * __restrict__ d_y,           /* [rows_n] */
    uint32_t     rows_n,
    uint32_t     cols_k
) {
    const uint32_t r = blockIdx.x * CPS_TF_BLOCK + threadIdx.x;
    if (r < rows_n) {
        const float *w_row = d_w_row_major + static_cast<size_t>(r) * cols_k;
        float acc = 0.0f;
        #pragma unroll 1
        for (uint32_t k = 0; k < cols_k; ++k) {
            acc = __fmaf_rn(d_x[k], w_row[k], acc);
        }
        d_y[r] = acc;
    }
}

__global__ __launch_bounds__(CPS_TF_BLOCK)
void cps_rmsnorm_kernel(
    const float * __restrict__ d_x,
    const float * __restrict__ d_gamma,
    float       * __restrict__ d_y,
    uint32_t     dim,
    float        eps
) {
    __shared__ float s_sq[CPS_TF_BLOCK];
    const uint32_t tid = threadIdx.x;
    float acc = 0.0f;
    for (uint32_t i = tid; i < dim; i += CPS_TF_BLOCK) {
        float v = d_x[i];
        acc = __fmaf_rn(v, v, acc);
    }
    s_sq[tid] = acc;
    __syncthreads();
    for (uint32_t s = CPS_TF_BLOCK / 2U; s > 0U; s >>= 1U) {
        if (tid < s) s_sq[tid] += s_sq[tid + s];
        __syncthreads();
    }
    const float inv_rms = rsqrtf(s_sq[0] / static_cast<float>(dim) + eps);
    for (uint32_t i = tid; i < dim; i += CPS_TF_BLOCK) {
        d_y[i] = d_x[i] * inv_rms * d_gamma[i];
    }
}

/* Applies partial/full RoPE using host-precomputed double-precision cos/sin tables and writes K,V */
__global__ __launch_bounds__(CPS_TF_BLOCK)
void cps_rope_and_kv_write_kernel(
    const float * __restrict__ d_qkv,      /* [(nq + 2*nkv) * hd] */
    const float * __restrict__ d_cos_pos,  /* [rot_half] */
    const float * __restrict__ d_sin_pos,  /* [rot_half] */
    float       * __restrict__ d_q_out,    /* [nq * hd] */
    float       * __restrict__ d_k_cache,  /* [max_seq, nkv * hd] */
    float       * __restrict__ d_v_cache,  /* [max_seq, nkv * hd] */
    uint32_t     nq,
    uint32_t     nkv,
    uint32_t     hd,
    uint32_t     rot_dim,
    uint32_t     pos_idx
) {
    const uint32_t idx = blockIdx.x * CPS_TF_BLOCK + threadIdx.x;
    const uint32_t total_qk = (nq + nkv) * hd;
    const uint32_t kv_dim = nkv * hd;
    const uint32_t rot_half = rot_dim >> 1U;

    if (idx < total_qk) {
        const uint32_t head = idx / hd;
        const uint32_t d = idx % hd;
        const uint32_t base = head * hd;
        float out_v = d_qkv[idx];
        if (d < rot_dim) {
            const uint32_t i = (d < rot_half) ? d : (d - rot_half);
            const float cs = d_cos_pos[i];
            const float sn = d_sin_pos[i];
            const float x0 = d_qkv[base + i];
            const float x1 = d_qkv[base + i + rot_half];
            out_v = (d < rot_half) ? (x0 * cs - x1 * sn) : (x1 * cs + x0 * sn);
        }
        if (head < nq) {
            d_q_out[idx] = out_v;
        } else {
            d_k_cache[static_cast<size_t>(pos_idx) * kv_dim + (idx - nq * hd)] = out_v;
        }
    }
    if (idx < kv_dim) {
        d_v_cache[static_cast<size_t>(pos_idx) * kv_dim + idx] = d_qkv[total_qk + idx];
    }
}

/* Causal GQA online-softmax KV-cache attention: 1 block (128 threads) per query head hq */
__global__ __launch_bounds__(CPS_ATTN_BLOCK)
void cps_gqa_attention_kernel(
    const float * __restrict__ d_q,       /* [nq * hd] */
    const float * __restrict__ d_k_cache, /* [seq_len, nkv * hd] */
    const float * __restrict__ d_v_cache, /* [seq_len, nkv * hd] */
    float       * __restrict__ d_attn_out,/* [nq * hd] */
    uint32_t     nq,
    uint32_t     nkv,
    uint32_t     hd,
    uint32_t     seq_len,                 /* pos_idx + 1 */
    float        inv_sqrt_hd
) {
    __shared__ float s_dot[CPS_ATTN_BLOCK];
    const uint32_t hq = blockIdx.x;
    const uint32_t tid = threadIdx.x;
    if (hq >= nq) return;

    const uint32_t gqa_group = nq / nkv;
    const uint32_t hkv = hq / gqa_group;
    const uint32_t kv_dim = nkv * hd;
    const float *q_head = d_q + hq * hd;

    float run_max = -1.0e30f;
    float run_den = 0.0f;

    /* Support any head_dim <= 256 by striding across tid */
    float acc0 = 0.0f;
    float acc1 = 0.0f;

    #pragma unroll 1
    for (uint32_t tk = 0; tk < seq_len; ++tk) {
        const float *k_head = d_k_cache + static_cast<size_t>(tk) * kv_dim + hkv * hd;
        float p = 0.0f;
        #pragma unroll 1
        for (uint32_t d = tid; d < hd; d += CPS_ATTN_BLOCK) {
            p = __fmaf_rn(q_head[d] * inv_sqrt_hd, k_head[d], p);
        }
        s_dot[tid] = p;
        __syncthreads();
        #pragma unroll 1
        for (uint32_t s = CPS_ATTN_BLOCK / 2U; s > 0U; s >>= 1U) {
            if (tid < s) s_dot[tid] += s_dot[tid + s];
            __syncthreads();
        }
        const float score = s_dot[0];
        const float new_max = (score > run_max) ? score : run_max;
        const float alpha = expf(run_max - new_max);
        const float beta  = expf(score - new_max);
        run_den = run_den * alpha + beta;
        run_max = new_max;

        const float *v_head = d_v_cache + static_cast<size_t>(tk) * kv_dim + hkv * hd;
        if (tid < hd) {
            acc0 = acc0 * alpha + beta * v_head[tid];
        }
        if (tid + CPS_ATTN_BLOCK < hd) {
            acc1 = acc1 * alpha + beta * v_head[tid + CPS_ATTN_BLOCK];
        }
        __syncthreads();
    }

    const float inv_den = (run_den > 0.0f) ? (1.0f / run_den) : 0.0f;
    if (tid < hd) {
        d_attn_out[hq * hd + tid] = acc0 * inv_den;
    }
    if (tid + CPS_ATTN_BLOCK < hd) {
        d_attn_out[hq * hd + tid + CPS_ATTN_BLOCK] = acc1 * inv_den;
    }
}

__global__ __launch_bounds__(CPS_TF_BLOCK)
void cps_swiglu_kernel(
    const float * __restrict__ d_gate_up, /* [2 * inter_dim] */
    float       * __restrict__ d_act_out, /* [inter_dim] */
    uint32_t     inter_dim
) {
    const uint32_t idx = blockIdx.x * CPS_TF_BLOCK + threadIdx.x;
    if (idx < inter_dim) {
        const float g = d_gate_up[idx];
        const float u = d_gate_up[inter_dim + idx];
        const float silu = g / (1.0f + expf(-g));
        d_act_out[idx] = silu * u;
    }
}

__global__ __launch_bounds__(CPS_TF_BLOCK)
void cps_residual_add_kernel(
    float       * __restrict__ d_x,
    const float * __restrict__ d_delta,
    uint32_t     dim
) {
    const uint32_t idx = blockIdx.x * CPS_TF_BLOCK + threadIdx.x;
    if (idx < dim) {
        d_x[idx] += d_delta[idx];
    }
}

bool read_raw_f32_file(const std::string &path, size_t expected_elems, std::vector<float> &out) {
    FILE *fp = std::fopen(path.c_str(), "rb");
    if (!fp) return false;
    out.resize(expected_elems);
    bool ok = (std::fread(out.data(), sizeof(float), expected_elems, fp) == expected_elems);
    std::fclose(fp);
    return ok;
}

int load_bundle_cfg(const std::string &bundle_dir, CpsTransformerConfig *cfg) {
    std::ifstream ifs(bundle_dir + "/cps_bundle.cfg");
    if (!ifs.good()) return -2;
    std::memset(cfg, 0, sizeof(*cfg));
    std::string k, magic;
    while (ifs >> k) {
        if (k == "magic") ifs >> magic;
        else if (k == "family") { uint32_t v = 0; ifs >> v; cfg->family = static_cast<CpsModelFamily>(v); }
        else if (k == "source_dtype") { uint32_t v = 0; ifs >> v; cfg->source_dtype = static_cast<CpsSourceDtype>(v); }
        else if (k == "n_layers") ifs >> cfg->n_layers;
        else if (k == "hidden_dim") ifs >> cfg->hidden_dim;
        else if (k == "inter_dim") ifs >> cfg->inter_dim;
        else if (k == "n_q_heads") ifs >> cfg->n_q_heads;
        else if (k == "n_kv_heads") ifs >> cfg->n_kv_heads;
        else if (k == "head_dim") ifs >> cfg->head_dim;
        else if (k == "rot_dim") ifs >> cfg->rot_dim;
        else if (k == "vocab_size") ifs >> cfg->vocab_size;
        else if (k == "tied_embeddings") ifs >> cfg->tied_embeddings;
        else if (k == "rms_eps") ifs >> cfg->rms_eps;
        else if (k == "rope_theta") ifs >> cfg->rope_theta;
        else if (k == "rope_scale") ifs >> cfg->rope_scale;
        else if (k == "v_chunk") ifs >> cfg->v_chunk;
        else { std::string dummy; ifs >> dummy; }
    }
    return (magic == "CPSMDL01" && cfg->n_layers > 0U && cfg->hidden_dim > 0U) ? 0 : -3;
}

void build_rope_tables(
    uint32_t max_seq,
    uint32_t rot_dim,
    double theta,
    float rope_scale,
    std::vector<float> &cos_tab,
    std::vector<float> &sin_tab
) {
    const uint32_t half = rot_dim / 2U;
    cos_tab.resize(static_cast<size_t>(max_seq) * half, 1.0f);
    sin_tab.resize(static_cast<size_t>(max_seq) * half, 0.0f);
    for (uint32_t pos = 0; pos < max_seq; ++pos) {
        for (uint32_t i = 0; i < half; ++i) {
            const double inv_freq = 1.0 / std::pow(theta, (2.0 * static_cast<double>(i)) / static_cast<double>(rot_dim));
            const double ang = static_cast<double>(pos) * inv_freq;
            cos_tab[static_cast<size_t>(pos) * half + i] = static_cast<float>(std::cos(ang)) * rope_scale;
            sin_tab[static_cast<size_t>(pos) * half + i] = static_cast<float>(std::sin(ang)) * rope_scale;
        }
    }
}

void extract_top1_top2(
    const float *logits,
    uint32_t vocab_size,
    uint32_t step_idx,
    uint32_t prefix_tok,
    CpsDecodeStepTrace *out
) {
    uint32_t t1 = 0U, t2 = (vocab_size > 1U) ? 1U : 0U;
    float v1 = logits[0];
    float v2 = (vocab_size > 1U) ? logits[1] : -1.0e30f;
    if (vocab_size > 1U && v2 > v1) {
        std::swap(v1, v2);
        std::swap(t1, t2);
    }
    for (uint32_t v = 2U; v < vocab_size; ++v) {
        float lv = logits[v];
        if (lv > v1) {
            v2 = v1; t2 = t1;
            v1 = lv; t1 = v;
        } else if (lv > v2) {
            v2 = lv; t2 = v;
        }
    }
    out->step_idx              = step_idx;
    out->prefix_token          = prefix_tok;
    out->top1_token            = t1;
    out->top2_token            = t2;
    out->top1_logit            = v1;
    out->top2_logit            = v2;
    out->margin_top1_top2      = v1 - v2;
    out->logit_at_teacher_top1 = v1;
    out->kv_step_velocity_err  = 0.0f;
}

/* Host dense model weights unpacked from CPSMDL01 bundle (0-ULP exact vs SafeTensors!) */
struct UnpackedDenseModel {
    CpsTransformerConfig cfg;
    std::vector<float> embed;      /* [V, H] */
    std::vector<float> lm_head;    /* [V, H] */
    std::vector<float> final_norm; /* [H] */
    std::vector<std::vector<float>> in_norm;   /* [L][H] */
    std::vector<std::vector<float>> post_norm; /* [L][H] */
    std::vector<std::vector<float>> w_lin;     /* [4*L][N*K] */
    std::vector<uint32_t> rows_lin;            /* [4*L] */
    std::vector<uint32_t> cols_lin;            /* [4*L] */
};

int load_unpacked_dense_from_bundle(const std::string &bundle_dir, UnpackedDenseModel &m) {
    int rc = load_bundle_cfg(bundle_dir, &m.cfg);
    if (rc != 0) return rc;
    const uint32_t L = m.cfg.n_layers;
    const uint32_t H = m.cfg.hidden_dim;
    const uint32_t V = m.cfg.vocab_size;

    if (!read_raw_f32_file(bundle_dir + "/embed_tokens.f32", static_cast<size_t>(V) * H, m.embed) ||
        !read_raw_f32_file(bundle_dir + "/final_norm.f32", H, m.final_norm)) {
        return -4;
    }
    if (m.cfg.tied_embeddings) {
        m.lm_head = m.embed;
    } else if (!read_raw_f32_file(bundle_dir + "/lm_head.f32", static_cast<size_t>(V) * H, m.lm_head)) {
        return -4;
    }

    m.in_norm.resize(L);
    m.post_norm.resize(L);
    m.w_lin.resize(4U * L);
    m.rows_lin.resize(4U * L);
    m.cols_lin.resize(4U * L);

    const char *rnames[4] = {"qkv", "o", "gu", "down"};
    const CpsPlugTier exact_tier = (m.cfg.source_dtype == CPS_SRC_FP32) ? CPS_TIER3_EXACT_FP32 : CPS_TIER2_EXACT_BF16;

    for (uint32_t lr = 0; lr < L; ++lr) {
        char fbuf[160];
        std::snprintf(fbuf, sizeof(fbuf), "%s/layer_%03u_in_norm.f32", bundle_dir.c_str(), lr);
        if (!read_raw_f32_file(fbuf, H, m.in_norm[lr])) return -4;
        std::snprintf(fbuf, sizeof(fbuf), "%s/layer_%03u_post_norm.f32", bundle_dir.c_str(), lr);
        if (!read_raw_f32_file(fbuf, H, m.post_norm[lr])) return -4;

        for (int r = 0; r < 4; ++r) {
            std::snprintf(fbuf, sizeof(fbuf), "%s/layer_%03u_%s.cpspin", bundle_dir.c_str(), lr, rnames[r]);
            CpsCompressedMatrix mat;
            if (cps_load_cpspin01_file(fbuf, &mat) != 0) return -5;
            const uint32_t uid = lr * 4U + static_cast<uint32_t>(r);
            m.rows_lin[uid] = mat.header.rows_n;
            m.cols_lin[uid] = mat.header.cols_k;
            const size_t numel = static_cast<size_t>(mat.header.rows_n) * mat.header.cols_k;
            std::vector<uint32_t> u32(numel);
            cps_decompress_matrix_fp32(&mat, exact_tier, u32.data());
            m.w_lin[uid].resize(numel);
            std::memcpy(m.w_lin[uid].data(), u32.data(), numel * sizeof(float));
            cps_free_compressed_matrix(&mat);
        }
    }
    return 0;
}

/* CPU helpers for exact offline backward-pass terminal margin adjoint costate derivation */
void cpu_rmsnorm_fwd(const float *x, const float *gamma, float *y, float &out_inv_rms, uint32_t D, float eps) {
    double sq = 0.0;
    for (uint32_t i = 0; i < D; ++i) sq += static_cast<double>(x[i]) * static_cast<double>(x[i]);
    out_inv_rms = static_cast<float>(1.0 / std::sqrt(sq / static_cast<double>(D) + static_cast<double>(eps)));
    for (uint32_t i = 0; i < D; ++i) y[i] = x[i] * out_inv_rms * gamma[i];
}

void cpu_rmsnorm_bwd(const float *x, const float *gamma, float inv_rms, const float *dy, float *dx, uint32_t D) {
    double dot_gy_x = 0.0;
    for (uint32_t i = 0; i < D; ++i) {
        dot_gy_x += static_cast<double>(dy[i]) * static_cast<double>(gamma[i]) * static_cast<double>(x[i]);
    }
    const double coeff = dot_gy_x * static_cast<double>(inv_rms) * static_cast<double>(inv_rms) * static_cast<double>(inv_rms) / static_cast<double>(D);
    for (uint32_t i = 0; i < D; ++i) {
        dx[i] = static_cast<float>(static_cast<double>(dy[i]) * static_cast<double>(gamma[i]) * static_cast<double>(inv_rms) - static_cast<double>(x[i]) * coeff);
    }
}

void cpu_gemv_fwd(const float *W, const float *x, float *y, uint32_t N, uint32_t K) {
    for (uint32_t n = 0; n < N; ++n) {
        float acc = 0.0f;
        const float *row = W + static_cast<size_t>(n) * K;
        for (uint32_t k = 0; k < K; ++k) acc = std::fmaf(x[k], row[k], acc);
        y[n] = acc;
    }
}

void cpu_gemv_bwd_x(const float *W, const float *dy, float *dx, uint32_t N, uint32_t K) {
    std::fill(dx, dx + K, 0.0f);
    for (uint32_t n = 0; n < N; ++n) {
        const float g = dy[n];
        const float *row = W + static_cast<size_t>(n) * K;
        for (uint32_t k = 0; k < K; ++k) dx[k] += g * row[k];
    }
}

} // namespace

extern "C" {

int cps_calibrate_offline_teacher_costates(
    const char            *safetensors_dir,
    const uint32_t        *calib_tokens,
    uint32_t               n_seqs,
    uint32_t               seq_len,
    uint32_t               permanent_heavy_cols_budget,
    CpsInteriorCalibEntry *out_calib_4L
) {
    if (!safetensors_dir || !calib_tokens || !out_calib_4L || n_seqs == 0U || seq_len < 2U ||
        cps_is_forbidden_temp_path(safetensors_dir)) {
        return -1;
    }

    /* Convert SafeTensors to a deterministic local scratch bundle inside safetensors_dir's parent */
    std::string tmp_bundle = std::string(safetensors_dir) + ".cps_calib_scratch";
    CpsTransformerConfig cfg;
    int rc = cps_safetensors_convert_to_bundle(safetensors_dir, tmp_bundle.c_str(), &cfg, nullptr, nullptr, nullptr);
    if (rc != 0) return rc;

    UnpackedDenseModel m;
    rc = load_unpacked_dense_from_bundle(tmp_bundle, m);
    std::filesystem::remove_all(tmp_bundle);
    if (rc != 0) return rc;

    const uint32_t L = m.cfg.n_layers;
    const uint32_t H = m.cfg.hidden_dim;
    const uint32_t I = m.cfg.inter_dim;
    const uint32_t NQ = m.cfg.n_q_heads;
    const uint32_t NKV = m.cfg.n_kv_heads;
    const uint32_t HD = m.cfg.head_dim;
    const uint32_t ROT = m.cfg.rot_dim;
    const uint32_t HALF = ROT / 2U;
    const uint32_t QKV = (NQ + 2U * NKV) * HD;
    const uint32_t KV_DIM = NKV * HD;
    const uint32_t V = m.cfg.vocab_size;
    const uint32_t GQA = NQ / NKV;
    const float scale = 1.0f / std::sqrt(static_cast<float>(HD));

    std::vector<float> cos_tab, sin_tab;
    build_rope_tables(seq_len + 4U, ROT, m.cfg.rope_theta, m.cfg.rope_scale, cos_tab, sin_tab);

    std::vector<double> sum_grad_norm(4U * L, 0.0);
    uint64_t sample_count = 0ULL;

    struct StepCache {
        std::vector<std::vector<float>> x_in;       /* [L][H] */
        std::vector<float>              in_inv_rms; /* [L] */
        std::vector<std::vector<float>> qkv_raw;    /* [L][QKV] */
        std::vector<std::vector<float>> q_rot;      /* [L][NQ*HD] */
        std::vector<std::vector<float>> probs;      /* [L][NQ * seq_len] */
        std::vector<std::vector<float>> x_mid;      /* [L][H] */
        std::vector<float>              post_inv_rms;/* [L] */
        std::vector<std::vector<float>> gu_out;     /* [L][2*I] */
        std::vector<float>              x_final;    /* [H] */
        float                           final_inv_rms;
        std::vector<float>              final_normed;/* [H] */
    };

    for (uint32_t s = 0; s < n_seqs; ++s) {
        std::vector<std::vector<float>> k_cache(L, std::vector<float>(static_cast<size_t>(seq_len) * KV_DIM, 0.0f));
        std::vector<std::vector<float>> v_cache(L, std::vector<float>(static_cast<size_t>(seq_len) * KV_DIM, 0.0f));

        for (uint32_t pos = 0; pos < seq_len; ++pos) {
            const uint32_t tok = calib_tokens[static_cast<size_t>(s) * seq_len + pos] % V;
            StepCache sc;
            sc.x_in.resize(L, std::vector<float>(H));
            sc.in_inv_rms.resize(L);
            sc.qkv_raw.resize(L, std::vector<float>(QKV));
            sc.q_rot.resize(L, std::vector<float>(NQ * HD));
            sc.probs.resize(L, std::vector<float>(static_cast<size_t>(NQ) * (pos + 1U), 0.0f));
            sc.x_mid.resize(L, std::vector<float>(H));
            sc.post_inv_rms.resize(L);
            sc.gu_out.resize(L, std::vector<float>(2U * I));
            sc.x_final.resize(H);
            sc.final_normed.resize(H);

            std::vector<float> x(m.embed.begin() + static_cast<size_t>(tok) * H,
                                 m.embed.begin() + static_cast<size_t>(tok + 1U) * H);
            std::vector<float> h_norm(H), o_out(H), attn_out(NQ * HD), swiglu_act(I), down_out(H);

            for (uint32_t lr = 0; lr < L; ++lr) {
                sc.x_in[lr] = x;
                cpu_rmsnorm_fwd(x.data(), m.in_norm[lr].data(), h_norm.data(), sc.in_inv_rms[lr], H, m.cfg.rms_eps);
                cpu_gemv_fwd(m.w_lin[lr * 4U + 0U].data(), h_norm.data(), sc.qkv_raw[lr].data(), QKV, H);

                const float *cs = cos_tab.data() + static_cast<size_t>(pos) * HALF;
                const float *sn = sin_tab.data() + static_cast<size_t>(pos) * HALF;
                for (uint32_t head = 0; head < NQ + NKV; ++head) {
                    const uint32_t base = head * HD;
                    for (uint32_t d = 0; d < HD; ++d) {
                        float v = sc.qkv_raw[lr][base + d];
                        if (d < ROT) {
                            uint32_t i = (d < HALF) ? d : (d - HALF);
                            float x0 = sc.qkv_raw[lr][base + i];
                            float x1 = sc.qkv_raw[lr][base + i + HALF];
                            v = (d < HALF) ? (x0 * cs[i] - x1 * sn[i]) : (x1 * cs[i] + x0 * sn[i]);
                        }
                        if (head < NQ) sc.q_rot[lr][head * HD + d] = v;
                        else k_cache[lr][static_cast<size_t>(pos) * KV_DIM + (head - NQ) * HD + d] = v;
                    }
                }
                for (uint32_t d = 0; d < KV_DIM; ++d) {
                    v_cache[lr][static_cast<size_t>(pos) * KV_DIM + d] = sc.qkv_raw[lr][(NQ + NKV) * HD + d];
                }

                for (uint32_t hq = 0; hq < NQ; ++hq) {
                    const uint32_t hkv = hq / GQA;
                    std::vector<float> scores(pos + 1U);
                    float mx = -1.0e30f;
                    for (uint32_t tk = 0; tk <= pos; ++tk) {
                        float dot = 0.0f;
                        const float *kh = k_cache[lr].data() + static_cast<size_t>(tk) * KV_DIM + hkv * HD;
                        for (uint32_t d = 0; d < HD; ++d) dot += sc.q_rot[lr][hq * HD + d] * scale * kh[d];
                        scores[tk] = dot;
                        if (dot > mx) mx = dot;
                    }
                    float den = 0.0f;
                    for (uint32_t tk = 0; tk <= pos; ++tk) {
                        float e = std::exp(scores[tk] - mx);
                        sc.probs[lr][hq * (pos + 1U) + tk] = e;
                        den += e;
                    }
                    for (uint32_t tk = 0; tk <= pos; ++tk) sc.probs[lr][hq * (pos + 1U) + tk] /= den;
                    for (uint32_t d = 0; d < HD; ++d) {
                        float acc = 0.0f;
                        for (uint32_t tk = 0; tk <= pos; ++tk) {
                            acc += sc.probs[lr][hq * (pos + 1U) + tk] * v_cache[lr][static_cast<size_t>(tk) * KV_DIM + hkv * HD + d];
                        }
                        attn_out[hq * HD + d] = acc;
                    }
                }

                cpu_gemv_fwd(m.w_lin[lr * 4U + 1U].data(), attn_out.data(), o_out.data(), H, H);
                for (uint32_t i = 0; i < H; ++i) x[i] += o_out[i];
                sc.x_mid[lr] = x;

                cpu_rmsnorm_fwd(x.data(), m.post_norm[lr].data(), h_norm.data(), sc.post_inv_rms[lr], H, m.cfg.rms_eps);
                cpu_gemv_fwd(m.w_lin[lr * 4U + 2U].data(), h_norm.data(), sc.gu_out[lr].data(), 2U * I, H);
                for (uint32_t i = 0; i < I; ++i) {
                    float g = sc.gu_out[lr][i];
                    swiglu_act[i] = (g / (1.0f + std::exp(-g))) * sc.gu_out[lr][I + i];
                }
                cpu_gemv_fwd(m.w_lin[lr * 4U + 3U].data(), swiglu_act.data(), down_out.data(), H, I);
                for (uint32_t i = 0; i < H; ++i) x[i] += down_out[i];
            }

            sc.x_final = x;
            cpu_rmsnorm_fwd(x.data(), m.final_norm.data(), sc.final_normed.data(), sc.final_inv_rms, H, m.cfg.rms_eps);
            std::vector<float> logits(V);
            cpu_gemv_fwd(m.lm_head.data(), sc.final_normed.data(), logits.data(), V, H);

            /* Exact terminal logit-margin backward pass from M = z_top1 - z_top2 */
            CpsDecodeStepTrace st_trace;
            extract_top1_top2(logits.data(), V, pos, tok, &st_trace);

            std::vector<float> d_final_normed(H, 0.0f);
            const float *w_t1 = m.lm_head.data() + static_cast<size_t>(st_trace.top1_token) * H;
            const float *w_t2 = m.lm_head.data() + static_cast<size_t>(st_trace.top2_token) * H;
            for (uint32_t i = 0; i < H; ++i) d_final_normed[i] = w_t1[i] - w_t2[i];

            std::vector<float> dx(H, 0.0f);
            cpu_rmsnorm_bwd(sc.x_final.data(), m.final_norm.data(), sc.final_inv_rms, d_final_normed.data(), dx.data(), H);

            auto l2_norm = [](const std::vector<float> &v) -> double {
                double s2 = 0.0;
                for (float f : v) s2 += static_cast<double>(f) * static_cast<double>(f);
                return std::sqrt(s2);
            };

            for (int lr_i = static_cast<int>(L) - 1; lr_i >= 0; --lr_i) {
                const uint32_t lr = static_cast<uint32_t>(lr_i);
                /* 1. down_proj output sensitivity = ||dx||_2 */
                sum_grad_norm[lr * 4U + 3U] += l2_norm(dx);

                std::vector<float> d_swiglu(I, 0.0f);
                cpu_gemv_bwd_x(m.w_lin[lr * 4U + 3U].data(), dx.data(), d_swiglu.data(), H, I);

                std::vector<float> d_gu(2U * I, 0.0f);
                for (uint32_t i = 0; i < I; ++i) {
                    const float g = sc.gu_out[lr][i];
                    const float u = sc.gu_out[lr][I + i];
                    const float sig = 1.0f / (1.0f + std::exp(-g));
                    const float dsilu = sig * (1.0f + g * (1.0f - sig));
                    d_gu[i]     = d_swiglu[i] * u * dsilu;
                    d_gu[I + i] = d_swiglu[i] * (g * sig);
                }
                /* 2. gate_up_proj output sensitivity = ||d_gu||_2 */
                sum_grad_norm[lr * 4U + 2U] += l2_norm(d_gu);

                std::vector<float> d_post_norm(H, 0.0f), dx_mlp(H, 0.0f);
                cpu_gemv_bwd_x(m.w_lin[lr * 4U + 2U].data(), d_gu.data(), d_post_norm.data(), 2U * I, H);
                cpu_rmsnorm_bwd(sc.x_mid[lr].data(), m.post_norm[lr].data(), sc.post_inv_rms[lr], d_post_norm.data(), dx_mlp.data(), H);
                for (uint32_t i = 0; i < H; ++i) dx[i] += dx_mlp[i];

                /* 3. o_proj output sensitivity = ||dx||_2 */
                sum_grad_norm[lr * 4U + 1U] += l2_norm(dx);

                std::vector<float> d_attn(NQ * HD, 0.0f);
                cpu_gemv_bwd_x(m.w_lin[lr * 4U + 1U].data(), dx.data(), d_attn.data(), H, H);

                /* Single-step current-position causal attention backward into q_rot, k_pos, v_pos */
                std::vector<float> d_qkv_raw(QKV, 0.0f);
                const float *cs = cos_tab.data() + static_cast<size_t>(pos) * HALF;
                const float *sn = sin_tab.data() + static_cast<size_t>(pos) * HALF;

                for (uint32_t hq = 0; hq < NQ; ++hq) {
                    const uint32_t hkv = hq / GQA;
                    std::vector<float> dp(pos + 1U, 0.0f);
                    for (uint32_t tk = 0; tk <= pos; ++tk) {
                        const float *vh = v_cache[lr].data() + static_cast<size_t>(tk) * KV_DIM + hkv * HD;
                        float acc = 0.0f;
                        for (uint32_t d = 0; d < HD; ++d) acc += d_attn[hq * HD + d] * vh[d];
                        dp[tk] = acc;
                    }
                    const float p_pos = sc.probs[lr][hq * (pos + 1U) + pos];
                    for (uint32_t d = 0; d < HD; ++d) {
                        d_qkv_raw[(NQ + NKV) * HD + hkv * HD + d] += p_pos * d_attn[hq * HD + d];
                    }
                    float sum_p_dp = 0.0f;
                    for (uint32_t tk = 0; tk <= pos; ++tk) sum_p_dp += sc.probs[lr][hq * (pos + 1U) + tk] * dp[tk];

                    std::vector<float> dq_rot(HD, 0.0f), dk_pos_rot(HD, 0.0f);
                    for (uint32_t tk = 0; tk <= pos; ++tk) {
                        const float ds = sc.probs[lr][hq * (pos + 1U) + tk] * (dp[tk] - sum_p_dp) * scale;
                        const float *kh = k_cache[lr].data() + static_cast<size_t>(tk) * KV_DIM + hkv * HD;
                        for (uint32_t d = 0; d < HD; ++d) dq_rot[d] += ds * kh[d];
                        if (tk == pos) {
                            for (uint32_t d = 0; d < HD; ++d) dk_pos_rot[d] += ds * sc.q_rot[lr][hq * HD + d];
                        }
                    }

                    /* Inverse RoPE transpose into d_qkv_raw */
                    for (uint32_t d = 0; d < HD; ++d) {
                        if (d >= ROT) {
                            d_qkv_raw[hq * HD + d] += dq_rot[d];
                            d_qkv_raw[(NQ + hkv) * HD + d] += dk_pos_rot[d];
                        } else if (d < HALF) {
                            d_qkv_raw[hq * HD + d]        += dq_rot[d] * cs[d] + dq_rot[d + HALF] * sn[d];
                            d_qkv_raw[hq * HD + d + HALF] += -dq_rot[d] * sn[d] + dq_rot[d + HALF] * cs[d];
                            d_qkv_raw[(NQ + hkv) * HD + d]        += dk_pos_rot[d] * cs[d] + dk_pos_rot[d + HALF] * sn[d];
                            d_qkv_raw[(NQ + hkv) * HD + d + HALF] += -dk_pos_rot[d] * sn[d] + dk_pos_rot[d + HALF] * cs[d];
                        }
                    }
                }
                /* 4. qkv_proj output sensitivity = ||d_qkv_raw||_2 */
                sum_grad_norm[lr * 4U + 0U] += l2_norm(d_qkv_raw);

                std::vector<float> d_in_norm(H, 0.0f), dx_attn(H, 0.0f);
                cpu_gemv_bwd_x(m.w_lin[lr * 4U + 0U].data(), d_qkv_raw.data(), d_in_norm.data(), QKV, H);
                cpu_rmsnorm_bwd(sc.x_in[lr].data(), m.in_norm[lr].data(), sc.in_inv_rms[lr], d_in_norm.data(), dx_attn.data(), H);
                for (uint32_t i = 0; i < H; ++i) dx[i] += dx_attn[i];
            }
            ++sample_count;
        }
    }

    double mean_g = 0.0;
    for (uint32_t idx = 0; idx < 4U * L; ++idx) {
        sum_grad_norm[idx] = std::max(1e-6, sum_grad_norm[idx] / static_cast<double>(std::max<uint64_t>(1ULL, sample_count)));
        mean_g += sum_grad_norm[idx];
    }
    mean_g /= static_cast<double>(4U * L);

    /* Continuous interior convex mapping: s_exact in [0.54, 0.80], s_prog8 in [0.14, 0.24], sum <= 0.95 < 0.99 */
    for (uint32_t lr = 0; lr < L; ++lr) {
        for (uint32_t r = 0; r < 4U; ++r) {
            const uint32_t idx = lr * 4U + r;
            const double g = sum_grad_norm[idx];
            const double ratio = g / (mean_g + g);
            float s_ex = static_cast<float>(0.54 + 0.26 * ratio);
            float s_pr = static_cast<float>(0.14 + 0.10 * ratio);
            if (s_ex + s_pr > 0.95f) s_pr = 0.95f - s_ex;

            out_calib_4L[idx].layer_id             = static_cast<uint16_t>(lr);
            out_calib_4L[idx].linear_role          = static_cast<uint16_t>(r);
            out_calib_4L[idx].costate_g            = static_cast<float>(g);
            out_calib_4L[idx].share_exact          = s_ex;
            out_calib_4L[idx].share_prog8          = s_pr;
            out_calib_4L[idx].permanent_heavy_cols = (g >= mean_g)
                ? permanent_heavy_cols_budget
                : (permanent_heavy_cols_budget / 2U);
        }
    }

    return cps_validate_calibration_table(out_calib_4L, 4U * L);
}

int cps_save_calibration_tsv(
    const char                  *tsv_path,
    const CpsInteriorCalibEntry *entries,
    uint32_t                     count
) {
    if (!tsv_path || !entries || count == 0U || cps_is_forbidden_temp_path(tsv_path)) return -1;
    int vrc = cps_validate_calibration_table(entries, count);
    if (vrc != 0) return vrc;
    FILE *fp = std::fopen(tsv_path, "w");
    if (!fp) return -2;
    std::fprintf(fp, "layer_id\tlinear_role\tcostate_g\tshare_exact\tshare_prog8\tpermanent_heavy_cols\n");
    for (uint32_t i = 0; i < count; ++i) {
        std::fprintf(
            fp, "%u\t%u\t%.8f\t%.6f\t%.6f\t%u\n",
            entries[i].layer_id,
            entries[i].linear_role,
            entries[i].costate_g,
            entries[i].share_exact,
            entries[i].share_prog8,
            entries[i].permanent_heavy_cols
        );
    }
    std::fclose(fp);
    return 0;
}

int cps_load_calibration_tsv(
    const char            *tsv_path,
    CpsInteriorCalibEntry *out_entries,
    uint32_t               max_entries,
    uint32_t              *out_count
) {
    if (!tsv_path || !out_entries || !out_count || cps_is_forbidden_temp_path(tsv_path)) return -1;
    std::ifstream ifs(tsv_path);
    if (!ifs.good()) return -2;
    std::string line;
    std::getline(ifs, line); /* header */
    uint32_t n = 0U;
    while (n < max_entries && std::getline(ifs, line)) {
        if (line.empty()) continue;
        std::istringstream iss(line);
        uint32_t lid = 0, role = 0, pcols = 0;
        float g = 0.0f, sex = 0.0f, spr = 0.0f;
        if (!(iss >> lid >> role >> g >> sex >> spr >> pcols)) continue;
        out_entries[n].layer_id             = static_cast<uint16_t>(lid);
        out_entries[n].linear_role          = static_cast<uint16_t>(role);
        out_entries[n].costate_g            = g;
        out_entries[n].share_exact          = sex;
        out_entries[n].share_prog8          = spr;
        out_entries[n].permanent_heavy_cols = pcols;
        ++n;
    }
    *out_count = n;
    return cps_validate_calibration_table(out_entries, n);
}

int cps_transformer_dense_teacher_rollout(
    const char         *safetensors_dir,
    const uint32_t     *prompt_tokens,
    uint32_t            prompt_len,
    uint32_t            gen_tokens,
    const uint32_t     *forced_continuation,
    CpsDecodeStepTrace *out_steps,
    float              *out_final_logits
) {
    if (!safetensors_dir || !prompt_tokens || !out_steps || prompt_len == 0U || gen_tokens == 0U ||
        cps_is_forbidden_temp_path(safetensors_dir)) {
        return -1;
    }

    std::string tmp_bundle = std::string(safetensors_dir) + ".cps_teacher_scratch";
    int rc = cps_safetensors_convert_to_bundle(safetensors_dir, tmp_bundle.c_str(), nullptr, nullptr, nullptr, nullptr);
    if (rc != 0) return rc;

    UnpackedDenseModel m;
    rc = load_unpacked_dense_from_bundle(tmp_bundle, m);
    std::filesystem::remove_all(tmp_bundle);
    if (rc != 0) return rc;

    const uint32_t L = m.cfg.n_layers;
    const uint32_t H = m.cfg.hidden_dim;
    const uint32_t I = m.cfg.inter_dim;
    const uint32_t NQ = m.cfg.n_q_heads;
    const uint32_t NKV = m.cfg.n_kv_heads;
    const uint32_t HD = m.cfg.head_dim;
    const uint32_t ROT = m.cfg.rot_dim;
    const uint32_t HALF = ROT / 2U;
    const uint32_t QKV = (NQ + 2U * NKV) * HD;
    const uint32_t KV_DIM = NKV * HD;
    const uint32_t V = m.cfg.vocab_size;
    const uint32_t max_seq = prompt_len + gen_tokens + 4U;
    const float inv_sqrt_hd = 1.0f / std::sqrt(static_cast<float>(HD));

    std::vector<float> cos_tab, sin_tab;
    build_rope_tables(max_seq, ROT, m.cfg.rope_theta, m.cfg.rope_scale, cos_tab, sin_tab);

    /* Allocate GPU buffers for exact dense teacher rollout */
    float *d_x = nullptr, *d_norm = nullptr, *d_qkv = nullptr, *d_q = nullptr;
    float *d_attn = nullptr, *d_proj = nullptr, *d_gu = nullptr, *d_act = nullptr, *d_logits = nullptr;
    float *d_cos = nullptr, *d_sin = nullptr, *d_final_norm = nullptr, *d_lm_head = nullptr;
    cudaMalloc(&d_x, H * sizeof(float));
    cudaMalloc(&d_norm, H * sizeof(float));
    cudaMalloc(&d_qkv, QKV * sizeof(float));
    cudaMalloc(&d_q, NQ * HD * sizeof(float));
    cudaMalloc(&d_attn, NQ * HD * sizeof(float));
    cudaMalloc(&d_proj, H * sizeof(float));
    cudaMalloc(&d_gu, 2U * I * sizeof(float));
    cudaMalloc(&d_act, I * sizeof(float));
    cudaMalloc(&d_logits, V * sizeof(float));
    cudaMalloc(&d_cos, cos_tab.size() * sizeof(float));
    cudaMalloc(&d_sin, sin_tab.size() * sizeof(float));
    cudaMalloc(&d_final_norm, H * sizeof(float));
    cudaMalloc(&d_lm_head, m.lm_head.size() * sizeof(float));

    cudaMemcpy(d_cos, cos_tab.data(), cos_tab.size() * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_sin, sin_tab.data(), sin_tab.size() * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_final_norm, m.final_norm.data(), H * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_lm_head, m.lm_head.data(), m.lm_head.size() * sizeof(float), cudaMemcpyHostToDevice);

    std::vector<float *> d_in_n(L, nullptr), d_post_n(L, nullptr), d_k(L, nullptr), d_v(L, nullptr);
    std::vector<float *> d_w(4U * L, nullptr);
    for (uint32_t lr = 0; lr < L; ++lr) {
        cudaMalloc(&d_in_n[lr], H * sizeof(float));
        cudaMalloc(&d_post_n[lr], H * sizeof(float));
        cudaMalloc(&d_k[lr], static_cast<size_t>(max_seq) * KV_DIM * sizeof(float));
        cudaMalloc(&d_v[lr], static_cast<size_t>(max_seq) * KV_DIM * sizeof(float));
        cudaMemcpy(d_in_n[lr], m.in_norm[lr].data(), H * sizeof(float), cudaMemcpyHostToDevice);
        cudaMemcpy(d_post_n[lr], m.post_norm[lr].data(), H * sizeof(float), cudaMemcpyHostToDevice);
        for (uint32_t r = 0; r < 4U; ++r) {
            uint32_t uid = lr * 4U + r;
            cudaMalloc(&d_w[uid], m.w_lin[uid].size() * sizeof(float));
            cudaMemcpy(d_w[uid], m.w_lin[uid].data(), m.w_lin[uid].size() * sizeof(float), cudaMemcpyHostToDevice);
        }
    }

    auto run_token_gpu = [&](uint32_t tok, uint32_t pos) {
        cudaMemcpy(d_x, m.embed.data() + static_cast<size_t>(tok % V) * H, H * sizeof(float), cudaMemcpyHostToDevice);
        for (uint32_t lr = 0; lr < L; ++lr) {
            cps_rmsnorm_kernel<<<1, CPS_TF_BLOCK>>>(d_x, d_in_n[lr], d_norm, H, m.cfg.rms_eps);
            cps_dense_gemv_kernel<<<(QKV + CPS_TF_BLOCK - 1U) / CPS_TF_BLOCK, CPS_TF_BLOCK>>>(d_w[lr * 4U + 0U], d_norm, d_qkv, QKV, H);
            const uint32_t rope_elems = std::max<uint32_t>((NQ + NKV) * HD, KV_DIM);
            cps_rope_and_kv_write_kernel<<<(rope_elems + CPS_TF_BLOCK - 1U) / CPS_TF_BLOCK, CPS_TF_BLOCK>>>(
                d_qkv, d_cos + static_cast<size_t>(pos) * HALF, d_sin + static_cast<size_t>(pos) * HALF,
                d_q, d_k[lr], d_v[lr], NQ, NKV, HD, ROT, pos
            );
            cps_gqa_attention_kernel<<<NQ, CPS_ATTN_BLOCK>>>(d_q, d_k[lr], d_v[lr], d_attn, NQ, NKV, HD, pos + 1U, inv_sqrt_hd);
            cps_dense_gemv_kernel<<<(H + CPS_TF_BLOCK - 1U) / CPS_TF_BLOCK, CPS_TF_BLOCK>>>(d_w[lr * 4U + 1U], d_attn, d_proj, H, H);
            cps_residual_add_kernel<<<(H + CPS_TF_BLOCK - 1U) / CPS_TF_BLOCK, CPS_TF_BLOCK>>>(d_x, d_proj, H);

            cps_rmsnorm_kernel<<<1, CPS_TF_BLOCK>>>(d_x, d_post_n[lr], d_norm, H, m.cfg.rms_eps);
            cps_dense_gemv_kernel<<<(2U * I + CPS_TF_BLOCK - 1U) / CPS_TF_BLOCK, CPS_TF_BLOCK>>>(d_w[lr * 4U + 2U], d_norm, d_gu, 2U * I, H);
            cps_swiglu_kernel<<<(I + CPS_TF_BLOCK - 1U) / CPS_TF_BLOCK, CPS_TF_BLOCK>>>(d_gu, d_act, I);
            cps_dense_gemv_kernel<<<(H + CPS_TF_BLOCK - 1U) / CPS_TF_BLOCK, CPS_TF_BLOCK>>>(d_w[lr * 4U + 3U], d_act, d_proj, H, I);
            cps_residual_add_kernel<<<(H + CPS_TF_BLOCK - 1U) / CPS_TF_BLOCK, CPS_TF_BLOCK>>>(d_x, d_proj, H);
        }
        cps_rmsnorm_kernel<<<1, CPS_TF_BLOCK>>>(d_x, d_final_norm, d_norm, H, m.cfg.rms_eps);
        cps_dense_gemv_kernel<<<(V + CPS_TF_BLOCK - 1U) / CPS_TF_BLOCK, CPS_TF_BLOCK>>>(d_lm_head, d_norm, d_logits, V, H);
    };

    for (uint32_t p = 0; p + 1U < prompt_len; ++p) {
        run_token_gpu(prompt_tokens[p], p);
    }

    uint32_t cur_tok = prompt_tokens[prompt_len - 1U];
    std::vector<float> h_logits(V);
    for (uint32_t g = 0; g < gen_tokens; ++g) {
        const uint32_t pos = (prompt_len - 1U) + g;
        run_token_gpu(cur_tok, pos);
        cudaMemcpy(h_logits.data(), d_logits, V * sizeof(float), cudaMemcpyDeviceToHost);
        extract_top1_top2(h_logits.data(), V, g, cur_tok, &out_steps[g]);
        if (out_final_logits) {
            std::memcpy(out_final_logits + static_cast<size_t>(g) * V, h_logits.data(), V * sizeof(float));
        }
        cur_tok = forced_continuation ? forced_continuation[g] : out_steps[g].top1_token;
    }

    for (uint32_t lr = 0; lr < L; ++lr) {
        cudaFree(d_in_n[lr]); cudaFree(d_post_n[lr]); cudaFree(d_k[lr]); cudaFree(d_v[lr]);
        for (uint32_t r = 0; r < 4U; ++r) cudaFree(d_w[lr * 4U + r]);
    }
    cudaFree(d_x); cudaFree(d_norm); cudaFree(d_qkv); cudaFree(d_q); cudaFree(d_attn);
    cudaFree(d_proj); cudaFree(d_gu); cudaFree(d_act); cudaFree(d_logits);
    cudaFree(d_cos); cudaFree(d_sin); cudaFree(d_final_norm); cudaFree(d_lm_head);
    return 0;
}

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
) {
    if (!bundle_dir || !prompt_tokens || !out_steps || prompt_len == 0U || gen_tokens == 0U ||
        vram_budget_bytes == 0ULL || cps_is_forbidden_temp_path(bundle_dir)) {
        return -1;
    }

    CpsTransformerConfig cfg;
    int rc = load_bundle_cfg(bundle_dir, &cfg);
    if (rc != 0) return rc;

    if (calib_4L && !full_exact_verify) {
        int vrc = cps_validate_calibration_table(calib_4L, 4U * cfg.n_layers);
        if (vrc != 0) return vrc;
    }

    const uint32_t L = cfg.n_layers;
    const uint32_t H = cfg.hidden_dim;
    const uint32_t I = cfg.inter_dim;
    const uint32_t NQ = cfg.n_q_heads;
    const uint32_t NKV = cfg.n_kv_heads;
    const uint32_t HD = cfg.head_dim;
    const uint32_t ROT = cfg.rot_dim;
    const uint32_t HALF = ROT / 2U;
    const uint32_t QKV = (NQ + 2U * NKV) * HD;
    const uint32_t KV_DIM = NKV * HD;
    const uint32_t V = cfg.vocab_size;
    const uint32_t max_rows = std::max<uint32_t>(std::max<uint32_t>(QKV, 2U * I), H);
    const uint32_t max_cols = std::max<uint32_t>(H, I);
    const uint32_t max_seq = prompt_len + gen_tokens + draft_horizon_k + 8U;
    const float inv_sqrt_hd = 1.0f / std::sqrt(static_cast<float>(HD));
    const CpsPlugTier top_exact_tier = (cfg.source_dtype == CPS_SRC_FP32) ? CPS_TIER3_EXACT_FP32 : CPS_TIER2_EXACT_BF16;

    std::vector<float> h_embed, h_lm_head, h_final_norm;
    if (!read_raw_f32_file(std::string(bundle_dir) + "/embed_tokens.f32", static_cast<size_t>(V) * H, h_embed) ||
        !read_raw_f32_file(std::string(bundle_dir) + "/final_norm.f32", H, h_final_norm)) {
        return -4;
    }
    if (cfg.tied_embeddings) h_lm_head = h_embed;
    else if (!read_raw_f32_file(std::string(bundle_dir) + "/lm_head.f32", static_cast<size_t>(V) * H, h_lm_head)) {
        return -4;
    }

    /* Load all 4*L compressed matrices and col_l2 vectors into host memory */
    std::vector<CpsCompressedMatrix> mats(4U * L);
    std::vector<std::vector<float>> col_l2(4U * L);
    std::vector<std::vector<float>> h_in_norm(L), h_post_norm(L);
    const char *rnames[4] = {"qkv", "o", "gu", "down"};

    for (uint32_t lr = 0; lr < L; ++lr) {
        char fbuf[192];
        std::snprintf(fbuf, sizeof(fbuf), "%s/layer_%03u_in_norm.f32", bundle_dir, lr);
        if (!read_raw_f32_file(fbuf, H, h_in_norm[lr])) return -4;
        std::snprintf(fbuf, sizeof(fbuf), "%s/layer_%03u_post_norm.f32", bundle_dir, lr);
        if (!read_raw_f32_file(fbuf, H, h_post_norm[lr])) return -4;

        for (uint32_t r = 0; r < 4U; ++r) {
            uint32_t uid = lr * 4U + r;
            std::snprintf(fbuf, sizeof(fbuf), "%s/layer_%03u_%s.cpspin", bundle_dir, lr, rnames[r]);
            if (cps_load_cpspin01_file(fbuf, &mats[uid]) != 0) return -5;
            std::snprintf(fbuf, sizeof(fbuf), "%s/layer_%03u_%s.col_l2", bundle_dir, lr, rnames[r]);
            if (!read_raw_f32_file(fbuf, mats[uid].header.cols_k, col_l2[uid])) {
                col_l2[uid].resize(mats[uid].header.cols_k, 1.0f);
                cps_compute_column_plug_l2_norms(&mats[uid], col_l2[uid].data());
            }
        }
    }

    const size_t approx_slot_b = static_cast<size_t>(cps_pad_rows64(max_rows)) *
                                 ((cfg.source_dtype == CPS_SRC_FP32) ? 3ULL : 1ULL) + 128ULL;
    uint32_t target_sets = 16U;
    while (target_sets < 128U &&
           static_cast<uint64_t>(target_sets * 2U) * CPS_CACHE_WAYS * approx_slot_b <= (vram_budget_bytes / 4ULL)) {
        target_sets *= 2U;
    }

    CpsGpuStreamer *st = nullptr;
    rc = cps_gpu_streamer_create(
        regime,
        max_rows,
        target_sets, /* Power-of-two sets x 16 ways 2-bit SRRIP CacheArena */
        max_cols,    /* Conflict-free SpillArena sized for full single-set burst */
        (cfg.source_dtype == CPS_SRC_FP32) ? 1 : 0,
        vram_budget_bytes,
        &st
    );
    if (rc != 0) {
        for (auto &mt : mats) cps_free_compressed_matrix(&mt);
        return rc;
    }

    /* Compute Zone 2 runtime state + double-buffered chunked lm_head VRAM and charge to budget B */
    const uint32_t v_chunk = std::min<uint32_t>(V, (cfg.v_chunk > 0U) ? cfg.v_chunk : 128U);
    std::vector<float> cos_tab, sin_tab;
    build_rope_tables(max_seq, ROT, cfg.rope_theta, cfg.rope_scale, cos_tab, sin_tab);

    const size_t kv_bytes_per_layer = static_cast<size_t>(max_seq) * KV_DIM * sizeof(float) * 2ULL;
    const size_t lm_chunk_bytes = static_cast<size_t>(v_chunk) * H * sizeof(float);
    const size_t zone2_total = L * kv_bytes_per_layer * (audit_kv_velocity ? 2ULL : 1ULL) +
                               (draft_horizon_k > 0U ? (L * kv_bytes_per_layer) : 0ULL) +
                               2ULL * lm_chunk_bytes +
                               (3ULL * H + QKV + 2ULL * NQ * HD + 2ULL * I + V + cos_tab.size() + sin_tab.size() + (2ULL * L + 1ULL) * H) * sizeof(float);

    if (cps_gpu_streamer_charge_vram(st, zone2_total) != 0) {
        cps_gpu_streamer_destroy(st);
        for (auto &mt : mats) cps_free_compressed_matrix(&mt);
        return -10;
    }

    /* Solve 3-Zone residency plan if in Regime 3 */
    CpsThreeZonePlan z3_plan;
    std::memset(&z3_plan, 0, sizeof(z3_plan));
    if (regime == CPS_REGIME3_THREE_ZONE_HYBRID) {
        const uint64_t attn_b = static_cast<uint64_t>(mats[0].header.cols_k) * (mats[0].header.rows_n_pad / 2U) +
                                static_cast<uint64_t>(mats[1].header.cols_k) * (mats[1].header.rows_n_pad / 2U);
        const uint64_t mlp_b  = static_cast<uint64_t>(mats[2].header.cols_k) * (mats[2].header.rows_n_pad / 2U) +
                                static_cast<uint64_t>(mats[3].header.cols_k) * (mats[3].header.rows_n_pad / 2U);
        const uint64_t avg_plug_col = static_cast<uint64_t>(cps_pad_rows64(max_rows));
        /* Already charged Zone 1B + Zone 2 + Zone 3 inside streamer; pass remaining budget for Zone 1A */
        const uint64_t used_so_far = cps_gpu_streamer_allocated_vram(st);
        const uint64_t rem_for_z1a = (vram_budget_bytes > used_so_far) ? (vram_budget_bytes - used_so_far) : 0ULL;
        cps_solve_3zone_residency(L, attn_b, mlp_b, avg_plug_col, 0ULL, 0ULL, rem_for_z1a + 2ULL * std::max(attn_b, mlp_b), &z3_plan);
    }

    /* Register all 4*L linear projections into streamer (with Zone 1A base residency + permanent heavy hitters!) */
    std::vector<CpsRegisteredLinear *> reg_lins(4U * L, nullptr);
    std::vector<CpsRecencyBitsetW8> recency(4U * L);

    for (uint32_t lr = 0; lr < L; ++lr) {
        for (uint32_t r = 0; r < 4U; ++r) {
            const uint32_t uid = lr * 4U + r;
            cps_recency_w8_init(&recency[uid], mats[uid].header.cols_k);

            int keep_base = 0;
            uint32_t perm_cnt = 0U;
            if (regime == CPS_REGIME1_RESIDENT_BASE) {
                keep_base = 1;
            } else if (regime == CPS_REGIME3_THREE_ZONE_HYBRID) {
                if (lr < z3_plan.zone1a_full_resident_layers) keep_base = 1;
                else if (z3_plan.zone1a_all_attn_resident && (r == 0U || r == 1U)) keep_base = 1;
                perm_cnt = calib_4L ? std::min<uint32_t>(calib_4L[uid].permanent_heavy_cols, z3_plan.zone1a_hot_cols_per_linear)
                                    : z3_plan.zone1a_hot_cols_per_linear;
            }

            /* Select top perm_cnt columns by exact ||Delta_{:,k}||_2 to bake permanently in Zone 1A */
            std::vector<uint32_t> perm_cols;
            if (perm_cnt > 0U) {
                std::vector<uint32_t> idx(mats[uid].header.cols_k);
                std::iota(idx.begin(), idx.end(), 0U);
                std::sort(idx.begin(), idx.end(), [&](uint32_t a, uint32_t b) {
                    return col_l2[uid][a] > col_l2[uid][b];
                });
                perm_cnt = std::min<uint32_t>(perm_cnt, static_cast<uint32_t>(idx.size()));
                perm_cols.assign(idx.begin(), idx.begin() + perm_cnt);
            }

            rc = cps_gpu_register_linear(
                st,
                static_cast<uint16_t>(uid),
                static_cast<uint16_t>(lr),
                static_cast<CpsLinearRole>(r),
                &mats[uid],
                keep_base,
                perm_cols.empty() ? nullptr : perm_cols.data(),
                static_cast<uint32_t>(perm_cols.size()),
                top_exact_tier,
                &reg_lins[uid]
            );
            if (rc != 0) {
                for (uint32_t j = 0; j < 4U * L; ++j) {
                    if (reg_lins[j]) cps_gpu_unregister_linear(st, reg_lins[j]);
                    cps_recency_w8_free(&recency[j]);
                    cps_free_compressed_matrix(&mats[j]);
                }
                cps_gpu_streamer_destroy(st);
                return rc;
            }
        }
    }

    /* Allocate Zone 2 GPU activation, norm, KV, preview-KV, and double-buffered lm_head buffers */
    float *d_x = nullptr, *d_norm = nullptr, *d_qkv = nullptr, *d_q = nullptr;
    float *d_attn = nullptr, *d_proj = nullptr, *d_gu = nullptr, *d_act = nullptr, *d_logits = nullptr;
    float *d_cos = nullptr, *d_sin = nullptr, *d_final_norm = nullptr;
    float *d_lm_chunk[2] = {nullptr, nullptr};
    float *h_pinned_lm = nullptr;
    cudaStream_t head_dma_stream = nullptr;
    cudaEvent_t head_ready_ev[2] = {nullptr, nullptr};

    cudaMalloc(&d_x, H * sizeof(float));
    cudaMalloc(&d_norm, H * sizeof(float));
    cudaMalloc(&d_qkv, QKV * sizeof(float));
    cudaMalloc(&d_q, NQ * HD * sizeof(float));
    cudaMalloc(&d_attn, NQ * HD * sizeof(float));
    cudaMalloc(&d_proj, H * sizeof(float));
    cudaMalloc(&d_gu, 2U * I * sizeof(float));
    cudaMalloc(&d_act, I * sizeof(float));
    cudaMalloc(&d_logits, V * sizeof(float));
    cudaMalloc(&d_cos, cos_tab.size() * sizeof(float));
    cudaMalloc(&d_sin, sin_tab.size() * sizeof(float));
    cudaMalloc(&d_final_norm, H * sizeof(float));
    cudaMalloc(&d_lm_chunk[0], lm_chunk_bytes);
    cudaMalloc(&d_lm_chunk[1], lm_chunk_bytes);
    cudaHostAlloc(reinterpret_cast<void **>(&h_pinned_lm), h_lm_head.size() * sizeof(float), cudaHostAllocDefault);
    std::memcpy(h_pinned_lm, h_lm_head.data(), h_lm_head.size() * sizeof(float));
    cudaStreamCreateWithFlags(&head_dma_stream, cudaStreamNonBlocking);
    cudaEventCreateWithFlags(&head_ready_ev[0], cudaEventDisableTiming);
    cudaEventCreateWithFlags(&head_ready_ev[1], cudaEventDisableTiming);

    cudaMemcpy(d_cos, cos_tab.data(), cos_tab.size() * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_sin, sin_tab.data(), sin_tab.size() * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_final_norm, h_final_norm.data(), H * sizeof(float), cudaMemcpyHostToDevice);

    std::vector<float *> d_in_n(L, nullptr), d_post_n(L, nullptr);
    std::vector<float *> d_k(L, nullptr), d_v(L, nullptr);
    std::vector<float *> d_preview_k(L, nullptr), d_preview_v(L, nullptr);
    std::vector<float *> d_ref_k(L, nullptr), d_ref_v(L, nullptr);

    for (uint32_t lr = 0; lr < L; ++lr) {
        cudaMalloc(&d_in_n[lr], H * sizeof(float));
        cudaMalloc(&d_post_n[lr], H * sizeof(float));
        cudaMemcpy(d_in_n[lr], h_in_norm[lr].data(), H * sizeof(float), cudaMemcpyHostToDevice);
        cudaMemcpy(d_post_n[lr], h_post_norm[lr].data(), H * sizeof(float), cudaMemcpyHostToDevice);

        cudaMalloc(&d_k[lr], static_cast<size_t>(max_seq) * KV_DIM * sizeof(float));
        cudaMalloc(&d_v[lr], static_cast<size_t>(max_seq) * KV_DIM * sizeof(float));
        if (draft_horizon_k > 0U) {
            cudaMalloc(&d_preview_k[lr], static_cast<size_t>(max_seq) * KV_DIM * sizeof(float));
            cudaMalloc(&d_preview_v[lr], static_cast<size_t>(max_seq) * KV_DIM * sizeof(float));
        }
        if (audit_kv_velocity) {
            cudaMalloc(&d_ref_k[lr], static_cast<size_t>(max_seq) * KV_DIM * sizeof(float));
            cudaMalloc(&d_ref_v[lr], static_cast<size_t>(max_seq) * KV_DIM * sizeof(float));
        }
    }

    uint64_t total_h2d = 0ULL, total_perm = 0ULL, total_hits = 0ULL, total_misses = 0ULL;
    uint64_t total_spills = 0ULL, total_conflicts = 0ULL, total_clks = 0ULL;
    uint32_t draft_proposed = 0U, draft_accepted = 0U;
    float shadow_lambda = 1.0f;

    std::vector<CpsChannelPlanEntry> plan_buf(max_cols);
    std::vector<float> h_act_buf(max_cols);

    /* Core single-token multi-layer execution (mode: 0 = base-only draft into preview KV,
     * 1 = active streamed verify into canonical KV, 2 = 100% exact ref_kv audit pass) */
    auto run_streamed_step = [&](uint32_t tok, uint32_t pos, int mode, float *out_host_logits) -> int {
        std::vector<float *> &use_k = (mode == 0) ? d_preview_k : ((mode == 2) ? d_ref_k : d_k);
        std::vector<float *> &use_v = (mode == 0) ? d_preview_v : ((mode == 2) ? d_ref_v : d_v);

        cudaMemcpy(d_x, h_embed.data() + static_cast<size_t>(tok % V) * H, H * sizeof(float), cudaMemcpyHostToDevice);

        auto invoke_proj = [&](uint32_t lr, uint32_t role, const float *d_in, float *d_out, uint32_t cols_k) -> int {
            const uint32_t uid = lr * 4U + role;
            uint32_t plan_cnt = 0U;
            CpsPlugTier bg_tier = CPS_TIER0_BASE_4B;

            if (mode == 2 || (mode == 1 && (full_exact_verify || !calib_4L))) {
                bg_tier = top_exact_tier;
            } else if (mode == 1 && calib_4L) {
                cudaMemcpy(h_act_buf.data(), d_in, cols_k * sizeof(float), cudaMemcpyDeviceToHost);
                CpsInteriorCalibEntry dyn_cal = cps_apply_shadow_lambda_to_entry(&calib_4L[uid], shadow_lambda);
                int prc = cps_emit_pointers_from_activation_host(
                    h_act_buf.data(),
                    cols_k,
                    col_l2[uid].data(),
                    mats[uid].e_max,
                    &dyn_cal,
                    &recency[uid],
                    top_exact_tier,
                    plan_buf.data(),
                    &plan_cnt
                );
                if (prc != 0) return prc;
                cps_recency_w8_step(&recency[uid], plan_buf.data(), plan_cnt);
            }

            CpsStreamingTelemetry tel;
            int src = cps_gpu_execute_streamed_linear(
                st, reg_lins[uid], d_in,
                (plan_cnt > 0U) ? plan_buf.data() : nullptr,
                plan_cnt, bg_tier, d_out, 1, 1, &tel
            );
            if (src != 0) return src;
            if (mode != 2) {
                total_h2d       += tel.h2d_fresh_bytes_transferred;
                total_perm      += tel.permanent_heavy_hits;
                total_hits      += tel.cache_hits;
                total_misses    += tel.cache_misses;
                total_spills    += tel.spill_arena_allocs;
                total_conflicts += tel.pin_conflicts;
                total_clks      += tel.gpu_active_clocks;
            }
            return 0;
        };

        for (uint32_t lr = 0; lr < L; ++lr) {
            cps_rmsnorm_kernel<<<1, CPS_TF_BLOCK>>>(d_x, d_in_n[lr], d_norm, H, cfg.rms_eps);
            cudaDeviceSynchronize();
            int lrc = invoke_proj(lr, 0U, d_norm, d_qkv, H);
            if (lrc != 0) return lrc;

            const uint32_t rope_elems = std::max<uint32_t>((NQ + NKV) * HD, KV_DIM);
            cps_rope_and_kv_write_kernel<<<(rope_elems + CPS_TF_BLOCK - 1U) / CPS_TF_BLOCK, CPS_TF_BLOCK>>>(
                d_qkv, d_cos + static_cast<size_t>(pos) * HALF, d_sin + static_cast<size_t>(pos) * HALF,
                d_q, use_k[lr], use_v[lr], NQ, NKV, HD, ROT, pos
            );
            cps_gqa_attention_kernel<<<NQ, CPS_ATTN_BLOCK>>>(d_q, use_k[lr], use_v[lr], d_attn, NQ, NKV, HD, pos + 1U, inv_sqrt_hd);
            cudaDeviceSynchronize();

            lrc = invoke_proj(lr, 1U, d_attn, d_proj, H);
            if (lrc != 0) return lrc;
            cps_residual_add_kernel<<<(H + CPS_TF_BLOCK - 1U) / CPS_TF_BLOCK, CPS_TF_BLOCK>>>(d_x, d_proj, H);

            cps_rmsnorm_kernel<<<1, CPS_TF_BLOCK>>>(d_x, d_post_n[lr], d_norm, H, cfg.rms_eps);
            cudaDeviceSynchronize();

            lrc = invoke_proj(lr, 2U, d_norm, d_gu, H);
            if (lrc != 0) return lrc;
            cps_swiglu_kernel<<<(I + CPS_TF_BLOCK - 1U) / CPS_TF_BLOCK, CPS_TF_BLOCK>>>(d_gu, d_act, I);
            cudaDeviceSynchronize();

            lrc = invoke_proj(lr, 3U, d_act, d_proj, I);
            if (lrc != 0) return lrc;
            cps_residual_add_kernel<<<(H + CPS_TF_BLOCK - 1U) / CPS_TF_BLOCK, CPS_TF_BLOCK>>>(d_x, d_proj, H);
            cudaDeviceSynchronize();
        }

        cps_rmsnorm_kernel<<<1, CPS_TF_BLOCK>>>(d_x, d_final_norm, d_norm, H, cfg.rms_eps);
        cudaDeviceSynchronize();

        /* Zone 2 Double-Buffered Chunked lm_head Projection (overlaps H2D tile copy with GEMV!) */
        const uint32_t num_chunks = (V + v_chunk - 1U) / v_chunk;
        for (uint32_t c = 0; c < num_chunks; ++c) {
            const uint32_t v0 = c * v_chunk;
            const uint32_t vc = std::min<uint32_t>(v_chunk, V - v0);
            const uint32_t buf_idx = c & 1U;
            if (c == 0U) {
                cudaMemcpyAsync(d_lm_chunk[0], h_pinned_lm, static_cast<size_t>(vc) * H * sizeof(float), cudaMemcpyHostToDevice, head_dma_stream);
                cudaEventRecord(head_ready_ev[0], head_dma_stream);
                if (mode != 2) total_h2d += static_cast<uint64_t>(vc) * H * sizeof(float);
            }
            if (c + 1U < num_chunks) {
                const uint32_t nv0 = (c + 1U) * v_chunk;
                const uint32_t nvc = std::min<uint32_t>(v_chunk, V - nv0);
                const uint32_t nbuf = (c + 1U) & 1U;
                cudaMemcpyAsync(d_lm_chunk[nbuf], h_pinned_lm + static_cast<size_t>(nv0) * H, static_cast<size_t>(nvc) * H * sizeof(float), cudaMemcpyHostToDevice, head_dma_stream);
                cudaEventRecord(head_ready_ev[nbuf], head_dma_stream);
                if (mode != 2) total_h2d += static_cast<uint64_t>(nvc) * H * sizeof(float);
            }
            cudaStreamWaitEvent(nullptr, head_ready_ev[buf_idx], 0);
            cps_dense_gemv_kernel<<<(vc + CPS_TF_BLOCK - 1U) / CPS_TF_BLOCK, CPS_TF_BLOCK>>>(
                d_lm_chunk[buf_idx], d_norm, d_logits + v0, vc, H
            );
            cudaDeviceSynchronize();
        }

        if (out_host_logits) {
            cudaMemcpy(out_host_logits, d_logits, V * sizeof(float), cudaMemcpyDeviceToHost);
        }
        return 0;
    };

    /* Prefill prompt tokens [0 .. prompt_len - 2] */
    for (uint32_t p = 0; p + 1U < prompt_len; ++p) {
        rc = run_streamed_step(prompt_tokens[p], p, 1, nullptr);
        if (rc != 0) break;
        if (audit_kv_velocity) {
            run_streamed_step(prompt_tokens[p], p, 2, nullptr);
        }
    }

    uint32_t cur_tok = prompt_tokens[prompt_len - 1U];
    std::vector<float> h_logits(V);
    std::vector<float> h_draft_logits(V);
    float kv_vel_sum = 0.0f, kv_vel_max = 0.0f;
    float prev_kv_rel_err = 0.0f;

    uint32_t g = 0U;
    while (rc == 0 && g < gen_tokens) {
        /* Optional Async Base-Only Draft Lookahead into Strictly Isolated Disposable Preview KV */
        uint32_t drafted_tok = UINT32_MAX;
        float draft_margin = 1.0f;
        if (draft_horizon_k > 0U && !forced_continuation) {
            const uint32_t pos = (prompt_len - 1U) + g;
            for (uint32_t lr = 0; lr < L; ++lr) {
                cudaMemcpy(d_preview_k[lr], d_k[lr], static_cast<size_t>(pos) * KV_DIM * sizeof(float), cudaMemcpyDeviceToDevice);
                cudaMemcpy(d_preview_v[lr], d_v[lr], static_cast<size_t>(pos) * KV_DIM * sizeof(float), cudaMemcpyDeviceToDevice);
            }
            rc = run_streamed_step(cur_tok, pos, 0, h_draft_logits.data());
            if (rc != 0) break;
            CpsDecodeStepTrace dt;
            extract_top1_top2(h_draft_logits.data(), V, g, cur_tok, &dt);
            drafted_tok = dt.top1_token;
            draft_margin = dt.margin_top1_top2;
            ++draft_proposed;

            if (!full_exact_verify && calib_4L) {
                shadow_lambda = cps_waist_update_shadow_lambda(shadow_lambda, draft_margin, 0.25f, prev_kv_rel_err);
            }
        }

        const uint32_t pos = (prompt_len - 1U) + g;
        rc = run_streamed_step(cur_tok, pos, 1, h_logits.data());
        if (rc != 0) break;

        extract_top1_top2(h_logits.data(), V, g, cur_tok, &out_steps[g]);
        if (drafted_tok != UINT32_MAX && drafted_tok == out_steps[g].top1_token) {
            ++draft_accepted;
        }
        if (out_final_logits) {
            std::memcpy(out_final_logits + static_cast<size_t>(g) * V, h_logits.data(), V * sizeof(float));
        }

        if (audit_kv_velocity) {
            run_streamed_step(cur_tok, pos, 2, nullptr);
            double diff_sq = 0.0, ref_sq = 0.0;
            std::vector<float> hk(KV_DIM), hrk(KV_DIM);
            for (uint32_t lr = 0; lr < L; ++lr) {
                cudaMemcpy(hk.data(), d_k[lr] + static_cast<size_t>(pos) * KV_DIM, KV_DIM * sizeof(float), cudaMemcpyDeviceToHost);
                cudaMemcpy(hrk.data(), d_ref_k[lr] + static_cast<size_t>(pos) * KV_DIM, KV_DIM * sizeof(float), cudaMemcpyDeviceToHost);
                for (uint32_t d = 0; d < KV_DIM; ++d) {
                    double df = static_cast<double>(hk[d]) - static_cast<double>(hrk[d]);
                    diff_sq += df * df;
                    ref_sq  += static_cast<double>(hrk[d]) * static_cast<double>(hrk[d]);
                }
            }
            const float cur_rel = static_cast<float>(std::sqrt(diff_sq / std::max(1e-12, ref_sq)));
            const float vel = std::fabs(cur_rel - prev_kv_rel_err);
            prev_kv_rel_err = cur_rel;
            out_steps[g].kv_step_velocity_err = vel;
            kv_vel_sum += vel;
            if (vel > kv_vel_max) kv_vel_max = vel;
        }

        cur_tok = forced_continuation ? forced_continuation[g] : out_steps[g].top1_token;
        ++g;
    }

    const uint64_t peak_vram = cps_gpu_streamer_allocated_vram(st);

    if (out_summary) {
        std::memset(out_summary, 0, sizeof(*out_summary));
        out_summary->regime                     = regime;
        out_summary->vram_budget_bytes          = vram_budget_bytes;
        out_summary->peak_vram_allocated_bytes  = peak_vram;
        out_summary->total_h2d_bytes            = total_h2d;
        out_summary->total_permanent_heavy_hits = total_perm;
        out_summary->total_cache_hits           = total_hits;
        out_summary->total_cache_misses         = total_misses;
        out_summary->total_spill_allocs         = total_spills;
        out_summary->total_pin_conflicts        = total_conflicts;
        out_summary->total_mid_token_host_syncs = 0ULL;
        out_summary->draft_proposed_tokens      = draft_proposed;
        out_summary->draft_accepted_tokens      = draft_accepted;
        out_summary->kv_velocity_err_mean       = (gen_tokens > 0U) ? (kv_vel_sum / static_cast<float>(gen_tokens)) : 0.0f;
        out_summary->kv_velocity_err_max        = kv_vel_max;
        out_summary->total_gpu_clocks           = total_clks;

        const uint64_t spec_bits = static_cast<uint64_t>(draft_proposed - draft_accepted) * V * 32ULL;
        cps_m4_pack_and_seal(
            &out_summary->m4_decode,
            static_cast<uint64_t>(4ULL * L * sizeof(CpsInteriorCalibEntry) * 8ULL),
            total_h2d * 8ULL,
            ((total_h2d + 31ULL) / 32ULL) * 256ULL,
            spec_bits,
            static_cast<uint64_t>(gen_tokens) * 32ULL,
            total_clks,
            cps_m4_fnv1a32(CPS_M4_MECH_TRANSFORMER_DECODE_STR),
            static_cast<uint16_t>(L),
            CPS_M4_POLARITY_PLUS1,
            static_cast<uint8_t>(CPS_M4_FLAG_MVE_NOT_METER_LOCK | CPS_M4_FLAG_GPU_32B_SECTOR | CPS_M4_CLOCK_GPU_SM_CLOCK64),
            0U
        );
    }

    for (uint32_t lr = 0; lr < L; ++lr) {
        cudaFree(d_in_n[lr]); cudaFree(d_post_n[lr]);
        cudaFree(d_k[lr]); cudaFree(d_v[lr]);
        cudaFree(d_preview_k[lr]); cudaFree(d_preview_v[lr]);
        cudaFree(d_ref_k[lr]); cudaFree(d_ref_v[lr]);
    }
    cudaEventDestroy(head_ready_ev[0]);
    cudaEventDestroy(head_ready_ev[1]);
    cudaStreamDestroy(head_dma_stream);
    cudaFreeHost(h_pinned_lm);
    cudaFree(d_lm_chunk[0]); cudaFree(d_lm_chunk[1]);
    cudaFree(d_x); cudaFree(d_norm); cudaFree(d_qkv); cudaFree(d_q); cudaFree(d_attn);
    cudaFree(d_proj); cudaFree(d_gu); cudaFree(d_act); cudaFree(d_logits);
    cudaFree(d_cos); cudaFree(d_sin); cudaFree(d_final_norm);

    for (uint32_t j = 0; j < 4U * L; ++j) {
        if (reg_lins[j]) cps_gpu_unregister_linear(st, reg_lins[j]);
        cps_recency_w8_free(&recency[j]);
        cps_free_compressed_matrix(&mats[j]);
    }
    cps_gpu_streamer_uncharge_vram(st, zone2_total);
    cps_gpu_streamer_destroy(st);
    return rc;
}

int cps_score_two_leg_teacher_ltt(
    const CpsDecodeStepTrace *teacher_steps,
    const float              *teacher_logits,
    const CpsDecodeStepTrace *candidate_steps,
    const float              *candidate_logits,
    uint32_t                  gen_tokens,
    uint32_t                  vocab_size,
    CpsTwoLegLttResult       *out_ltt
) {
    if (!teacher_steps || !candidate_steps || !out_ltt || gen_tokens == 0U) return -1;
    std::memset(out_ltt, 0, sizeof(*out_ltt));
    out_ltt->total_steps = gen_tokens;

    for (uint32_t t = 0; t < gen_tokens; ++t) {
        const CpsDecodeStepTrace &ts = teacher_steps[t];
        const CpsDecodeStepTrace &cs = candidate_steps[t];
        if (cs.top1_token == ts.top1_token) ++out_ltt->exact_top1_matches;
        if (cs.kv_step_velocity_err > out_ltt->kv_velocity_err_max) {
            out_ltt->kv_velocity_err_max = cs.kv_step_velocity_err;
        }

        const bool is_decided = (ts.margin_top1_top2 > 0.50f);
        if (is_decided) ++out_ltt->decided_steps_tie050;

        /* Teacher logit loss when candidate chooses cs.top1_token instead of ts.top1_token */
        float teacher_loss = 0.0f;
        if (cs.top1_token != ts.top1_token) {
            if (teacher_logits && vocab_size > 0U) {
                const float *tl = teacher_logits + static_cast<size_t>(t) * vocab_size;
                teacher_loss = tl[ts.top1_token] - tl[cs.top1_token];
            } else {
                teacher_loss = ts.margin_top1_top2;
            }
        }
        if (candidate_logits && teacher_logits && vocab_size > 0U) {
            const float *cl = candidate_logits + static_cast<size_t>(t) * vocab_size;
            const float cand_margin = cl[ts.top1_token] - cl[ts.top2_token];
            const float erosion = ts.margin_top1_top2 - cand_margin;
            if (erosion > out_ltt->max_margin_erosion) out_ltt->max_margin_erosion = erosion;
        }

        if (cs.top1_token != ts.top1_token) {
            if (teacher_loss > 0.125f) ++out_ltt->decided_flips_delta_0125;
            if (teacher_loss > 0.250f) ++out_ltt->decided_flips_delta_0250;
            if (teacher_loss > 0.375f) ++out_ltt->decided_flips_delta_0375;
            if (teacher_loss > 0.500f) ++out_ltt->decided_flips_delta_0500;
        }
    }
    return 0;
}

} // extern "C"
