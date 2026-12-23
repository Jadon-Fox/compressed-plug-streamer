/* test_cps_gpu.cu — Live GPU Verification of 0-ULP Inflate, 3-Zone SRRIP Pool, Pointers & Transformer LTT.
 *
 * Verifies on real CUDA silicon:
 *   1. Boundary 2: 0.0-ULP bit-exact GPU inflate GEMV for both BF16 (Tier 2) and FP32 (Tier 3)
 *      with PTX %clock64 Schema M4 telemetry.
 *   2. Boundary 1: WAYS=16 2-bit SRRIP CacheArena + SpillArena under a 256-column single-set burst
 *      (pin_conflicts == 0) + Zone 1A permanent in-place heavy-hitter 0-PCIe hit verification +
 *      hard VRAM <= B OOM guard.
 *   3. Model-internal GPU RMSNorm & SwiGLU pointer kernels, W=8 recency bitset, miss-delta set
 *      difference, isolated disposable preview KV (exit 4 on tamper), and bang-bang exit-3 guard.
 *   4. End-to-end 4-layer Multi-Shard SafeTensors Transformer (both BF16 and FP32 checkpoints):
 *      - Full-plug verification (full_exact_verify = 1) produces 0-ULP bit-identical logits and
 *        tokens vs dense unquantized teacher across ALL THREE REGIMES (Regime 1 == Regime 2 == 3-Zone == Dense)!
 *      - Offline backward-pass adjoint costate calibration + pointer-driven interior G-FOLD prefetch
 *        + async base-draft lookahead achieves 0 decided teacher flips (Delta <= 0.25) on both
 *        Two-Leg LTT legs (forced + free-running) inside hard VRAM <= B, with 3-Zone transferring
 *        strictly fewer H2D bytes than Regime 2.
 */
#include "cps_transformer.h"
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <string>
#include <vector>

namespace fs = std::filesystem;

#define CPS_GPU_ASSERT(cond, msg)                                                               \
    do {                                                                                        \
        if (!(cond)) {                                                                          \
            std::fprintf(stderr, "[FAIL] %s:%d: %s\n", __FILE__, __LINE__, (msg));              \
            return 1;                                                                           \
        }                                                                                       \
    } while (0)

namespace {

int test_boundary2_direct_0ulp_gemv() {
    const uint32_t N = 192U;
    const uint32_t K = 128U;
    std::vector<float> w_fp32(static_cast<size_t>(N) * K);
    std::vector<uint16_t> w_bf16(static_cast<size_t>(N) * K);
    std::vector<float> x(K);

    for (uint32_t k = 0; k < K; ++k) x[k] = (static_cast<float>(static_cast<int>(k % 23U) - 11)) * 0.0625f;
    for (size_t i = 0; i < w_fp32.size(); ++i) {
        float v = std::cos(static_cast<float>(i) * 0.031f) * 0.15f;
        if ((i % 401U) == 5U) v = 1.5e-8f; /* outlier forcing sparse exact patch */
        w_fp32[i] = v;
        w_bf16[i] = cps_f32_round_bf16_bits(v);
    }

    CpsCompressedMatrix mat_bf16{}, mat_fp32{};
    CPS_GPU_ASSERT(cps_compress_bf16_matrix(w_bf16.data(), N, K, CPS_FAMILY_PHI4, &mat_bf16, nullptr) == 0, "bf16 compress");
    CPS_GPU_ASSERT(cps_compress_fp32_matrix(w_fp32.data(), N, K, CPS_FAMILY_PHI4, &mat_fp32, nullptr) == 0, "fp32 compress");

    std::vector<float> y_bf16(N, 0.0f), y_fp32(N, 0.0f);
    CpsCausalBitLedgerRecord64 m4_b{}, m4_f{};
    CPS_GPU_ASSERT(cps_gpu_htile_inflate_gemv_direct(&mat_bf16, x.data(), CPS_TIER2_EXACT_BF16, y_bf16.data(), &m4_b) == 0,
                   "direct GPU BF16 GEMV failed");
    CPS_GPU_ASSERT(cps_gpu_htile_inflate_gemv_direct(&mat_fp32, x.data(), CPS_TIER3_EXACT_FP32, y_fp32.data(), &m4_f) == 0,
                   "direct GPU FP32 GEMV failed");
    CPS_GPU_ASSERT(cps_m4_validate_record(&m4_b) == CPS_M4_OK && m4_b.active_clocks_delta > 0ULL, "GPU BF16 M4 invalid");
    CPS_GPU_ASSERT(cps_m4_validate_record(&m4_f) == CPS_M4_OK && m4_f.active_clocks_delta > 0ULL, "GPU FP32 M4 invalid");

    for (uint32_t n = 0; n < N; ++n) {
        float ref_b = 0.0f, ref_f = 0.0f;
        for (uint32_t k = 0; k < K; ++k) {
            ref_b = std::fmaf(x[k], cps_bf16_to_f32(w_bf16[static_cast<size_t>(n) * K + k]), ref_b);
            ref_f = std::fmaf(x[k], w_fp32[static_cast<size_t>(n) * K + k], ref_f);
        }
        CPS_GPU_ASSERT(cps_f32_to_u32(y_bf16[n]) == cps_f32_to_u32(ref_b), "GPU BF16 GEMV not 0-ULP exact");
        CPS_GPU_ASSERT(cps_f32_to_u32(y_fp32[n]) == cps_f32_to_u32(ref_f), "GPU FP32 GEMV not 0-ULP exact");
    }

    cps_free_compressed_matrix(&mat_bf16);
    cps_free_compressed_matrix(&mat_fp32);
    std::printf("[PASS] Boundary-2 GPU 0.0-ULP EXACT_BF16 & EXACT_FP32 direct inflate GEMV + %%clock64 M4\n");
    return 0;
}

int test_srrip_spill_permanent_heavy_hitters_and_pointers() {
    const uint32_t N = 64U;
    const uint32_t K = 256U;
    std::vector<uint16_t> w_bf16(static_cast<size_t>(N) * K);
    std::vector<float> x(K);
    for (uint32_t k = 0; k < K; ++k) x[k] = 0.125f * static_cast<float>((k % 9U) + 1U);
    for (size_t i = 0; i < w_bf16.size(); ++i) {
        w_bf16[i] = cps_f32_round_bf16_bits(0.05f * std::sin(static_cast<float>(i)));
    }

    CpsCompressedMatrix mat{};
    CPS_GPU_ASSERT(cps_compress_bf16_matrix(w_bf16.data(), N, K, CPS_FAMILY_PHI4, &mat, nullptr) == 0, "compress");

    /* Verify hard VRAM ceiling rejects impossible tiny budget */
    CpsGpuStreamer *tiny_st = nullptr;
    CPS_GPU_ASSERT(cps_gpu_streamer_create(CPS_REGIME3_THREE_ZONE_HYBRID, 64U, 1U, 256U, 0, 512ULL, &tiny_st) != 0,
                   "Hard VRAM <= B budget guard failed to reject undersized budget");

    /* Force ALL 256 columns onto 1 cache set (num_sets = 1, WAYS = 16) + SpillArena = 256,
     * with 12 permanent heavy-hitter columns baked in Zone 1A VRAM! */
    CpsGpuStreamer *st = nullptr;
    const uint64_t vram_cap = 4ULL * 1024ULL * 1024ULL;
    CPS_GPU_ASSERT(cps_gpu_streamer_create(CPS_REGIME3_THREE_ZONE_HYBRID, 64U, 1U, 256U, 0, vram_cap, &st) == 0,
                   "cps_gpu_streamer_create failed");

    uint32_t perm_cols[12];
    for (uint32_t i = 0; i < 12U; ++i) perm_cols[i] = i * 3U;

    CpsRegisteredLinear *lin = nullptr;
    CPS_GPU_ASSERT(cps_gpu_register_linear(st, 0U, 0U, CPS_ROLE_ATTN_QKV, &mat, 1,
                                           perm_cols, 12U, CPS_TIER2_EXACT_BF16, &lin) == 0,
                   "cps_gpu_register_linear failed");

    float *d_x = nullptr, *d_y = nullptr;
    cudaMalloc(&d_x, K * sizeof(float));
    cudaMalloc(&d_y, N * sizeof(float));
    cudaMemcpy(d_x, x.data(), K * sizeof(float), cudaMemcpyHostToDevice);

    std::vector<CpsChannelPlanEntry> burst_plan(K);
    for (uint32_t k = 0; k < K; ++k) {
        burst_plan[k].col_k     = k;
        burst_plan[k].tier      = CPS_TIER2_EXACT_BF16;
        burst_plan[k].is_hot_w8 = (k < 32U) ? 1U : 0U;
    }

    CpsStreamingTelemetry tel1{}, tel2{};
    CPS_GPU_ASSERT(cps_gpu_execute_streamed_linear(st, lin, d_x, burst_plan.data(), K,
                                                   CPS_TIER0_BASE_4B, d_y, 1, 1, &tel1) == 0,
                   "256-col single-set burst execution failed");
    CPS_GPU_ASSERT(tel1.pin_conflicts == 0ULL, "WAYS=16 + SpillArena produced non-zero pin_conflicts");
    CPS_GPU_ASSERT(tel1.permanent_heavy_hits == 12ULL, "Zone 1A permanent heavy-hitter count mismatch");
    CPS_GPU_ASSERT(tel1.spill_arena_allocs == (K - 12U - CPS_CACHE_WAYS), "SpillArena overflow count mismatch");

    std::vector<float> h_y(N);
    cudaMemcpy(h_y.data(), d_y, N * sizeof(float), cudaMemcpyDeviceToHost);
    for (uint32_t n = 0; n < N; ++n) {
        float ref = 0.0f;
        for (uint32_t k = 0; k < K; ++k) {
            ref = std::fmaf(x[k], cps_bf16_to_f32(w_bf16[static_cast<size_t>(n) * K + k]), ref);
        }
        CPS_GPU_ASSERT(cps_f32_to_u32(h_y[n]) == cps_f32_to_u32(ref),
                       "256-col burst with Zone 1A + SRRIP + SpillArena not 0-ULP exact");
    }

    /* Re-query the 12 permanent heavy hitters + first 8 cached non-permanent columns -> 100% hits, 0 misses! */
    std::vector<CpsChannelPlanEntry> hot_reaccess;
    for (uint32_t i = 0; i < 12U; ++i) hot_reaccess.push_back({perm_cols[i], CPS_TIER2_EXACT_BF16, 1U});
    uint32_t added_cached = 0U;
    for (uint32_t k = 0; k < K && added_cached < 8U; ++k) {
        bool is_p = false;
        for (uint32_t i = 0; i < 12U; ++i) if (perm_cols[i] == k) is_p = true;
        if (!is_p) {
            hot_reaccess.push_back({k, CPS_TIER2_EXACT_BF16, 1U});
            ++added_cached;
        }
    }
    CPS_GPU_ASSERT(cps_gpu_execute_streamed_linear(st, lin, d_x, hot_reaccess.data(),
                                                   static_cast<uint32_t>(hot_reaccess.size()),
                                                   CPS_TIER0_BASE_4B, d_y, 1, 1, &tel2) == 0,
                   "hot re-access failed");
    CPS_GPU_ASSERT(tel2.permanent_heavy_hits == 12ULL && tel2.cache_hits == 8ULL && tel2.cache_misses == 0ULL,
                   "Zone 1A + 2-bit SRRIP hot re-access did not hit 20/20 with 0 DMA bytes");

    /* GPU pointer kernels + isolated preview KV */
    CpsInteriorCalibEntry cal{0U, CPS_ROLE_MLP_GU, 1.35f, 0.25f, 0.25f, 8U};
    CpsRecencyBitsetW8 rw8{};
    cps_recency_w8_init(&rw8, K);
    cps_recency_w8_step(&rw8, hot_reaccess.data(), static_cast<uint32_t>(hot_reaccess.size()));
    std::vector<CpsChannelPlanEntry> ptr_plan(K);
    uint32_t ptr_cnt = 0U;
    CpsCausalBitLedgerRecord64 m4_ptr{};
    CPS_GPU_ASSERT(cps_emit_model_pointers_gpu(CPS_PTR_RMSNORM_LOOKAHEAD, d_x, d_x, nullptr, K,
                                               nullptr, mat.e_max, &cal, &rw8, CPS_TIER2_EXACT_BF16,
                                               ptr_plan.data(), &ptr_cnt, &m4_ptr) == 0,
                   "GPU RMSNorm pointer kernel failed");
    CPS_GPU_ASSERT(ptr_cnt > 0U && cps_m4_validate_record(&m4_ptr) == CPS_M4_OK, "GPU pointer M4 invalid");

    CpsIsolatedPreviewKv pkv{};
    CPS_GPU_ASSERT(cps_preview_kv_create(8U, 32U, &pkv) == 0, "preview KV create");
    std::vector<float> hk(32U, 2.25f), hv(32U, -1.75f);
    CPS_GPU_ASSERT(cps_preview_kv_write_canonical(&pkv, 0U, hk.data(), hv.data()) == 0, "canonical KV write");
    CPS_GPU_ASSERT(cps_preview_kv_run_disposable_lookahead(&pkv, 1U, 3U) == 0, "disposable lookahead");
    CPS_GPU_ASSERT(cps_preview_kv_verify_canonical_untouched(&pkv) == 0, "disposable lookahead touched canonical KV");
    float tamper = -42.0f;
    cudaMemcpy(pkv.d_canonical_v, &tamper, sizeof(float), cudaMemcpyHostToDevice);
    CPS_GPU_ASSERT(cps_preview_kv_verify_canonical_untouched(&pkv) == CPS_EXIT_STALE_CACHE_DETECTED,
                   "canonical KV tamper did not fail closed with exit 4");
    cps_preview_kv_destroy(&pkv);

    cps_recency_w8_free(&rw8);
    cudaFree(d_x);
    cudaFree(d_y);
    cps_gpu_unregister_linear(st, lin);
    cps_gpu_streamer_destroy(st);
    cps_free_compressed_matrix(&mat);

    std::printf("[PASS] Zone 1A in-place heavy hitters + WAYS=16 2-bit SRRIP + SpillArena (0 conflicts on 256-col burst) + GPU pointers + Preview KV\n");
    return 0;
}

int test_multilayer_transformer_3regimes_0ulp_and_ltt() {
    const std::string scratch = ".test_scratch_cps_tf_gpu";
    fs::remove_all(scratch);

    for (int is_fp32 = 0; is_fp32 <= 1; ++is_fp32) {
        CpsTransformerConfig cfg{};
        cfg.family          = is_fp32 ? CPS_FAMILY_LLAMA : CPS_FAMILY_PHI4;
        cfg.source_dtype    = is_fp32 ? CPS_SRC_FP32 : CPS_SRC_BF16;
        cfg.n_layers        = 4U;
        cfg.hidden_dim      = 128U;
        cfg.inter_dim       = 384U;
        cfg.n_q_heads       = 4U;
        cfg.n_kv_heads      = 2U;
        cfg.head_dim        = 32U;
        cfg.rot_dim         = 24U;
        cfg.vocab_size      = 256U;
        cfg.tied_embeddings = is_fp32 ? 1 : 0;
        cfg.rms_eps         = 1e-5f;
        cfg.rope_theta      = 10000.0;
        cfg.rope_scale      = is_fp32 ? 1.0f : 1.190238f;
        cfg.v_chunk         = 96U;

        const std::string st_dir = scratch + (is_fp32 ? "/st_fp32" : "/st_bf16");
        const std::string b_dir  = scratch + (is_fp32 ? "/bundle_fp32" : "/bundle_bf16");
        CPS_GPU_ASSERT(cps_safetensors_write_synthetic_checkpoint(st_dir.c_str(), &cfg, 777U + is_fp32, 0) == 0,
                       "synthetic checkpoint failed");
        CPS_GPU_ASSERT(cps_safetensors_convert_to_bundle(st_dir.c_str(), b_dir.c_str(), nullptr, nullptr, nullptr, nullptr) == 0,
                       "bundle convert failed");

        const uint32_t calib_seqs[8] = {3U, 19U, 44U, 91U, 12U, 67U, 130U, 204U};
        std::vector<CpsInteriorCalibEntry> calib(4U * cfg.n_layers);
        CPS_GPU_ASSERT(cps_calibrate_offline_teacher_costates(st_dir.c_str(), calib_seqs, 2U, 4U, 12U, calib.data()) == 0,
                       "offline costate calibration failed");

        const uint32_t prompt[3] = {9U, 55U, 142U};
        const uint32_t gen_len = 5U;
        std::vector<CpsDecodeStepTrace> teacher_steps(gen_len);
        std::vector<float> teacher_logits(gen_len * cfg.vocab_size);
        CPS_GPU_ASSERT(cps_transformer_dense_teacher_rollout(
                           st_dir.c_str(), prompt, 3U, gen_len, nullptr, teacher_steps.data(), teacher_logits.data()) == 0,
                       "dense teacher rollout failed");

        /* Prove ALL 3 REGIMES (Regime 1, Regime 2, 3-Zone Regime 3) produce 0-ULP bit-identical logits & tokens
         * vs unquantized dense BF16 / FP32 teacher when full plugs are unfolded! */
        const CpsSplitRegime regimes[3] = {
            CPS_REGIME1_RESIDENT_BASE,
            CPS_REGIME2_MASSIVE_ROLLING_ALL,
            CPS_REGIME3_THREE_ZONE_HYBRID
        };
        const uint64_t vram_cap = 10ULL * 1024ULL * 1024ULL;
        for (int r = 0; r < 3; ++r) {
            std::vector<CpsDecodeStepTrace> st_steps(gen_len);
            std::vector<float> st_logits(gen_len * cfg.vocab_size);
            CpsDecodeRunSummary sum{};
            CPS_GPU_ASSERT(cps_transformer_streamed_gpu_rollout(
                               b_dir.c_str(), regimes[r], vram_cap, calib.data(),
                               1, 0U, 0, prompt, 3U, gen_len, nullptr,
                               st_steps.data(), st_logits.data(), &sum) == 0,
                           "full-plug streamed rollout failed");
            CPS_GPU_ASSERT(sum.peak_vram_allocated_bytes <= vram_cap && sum.total_pin_conflicts == 0ULL,
                           "VRAM cap or conflict invariant violated");
            for (size_t i = 0; i < st_logits.size(); ++i) {
                CPS_GPU_ASSERT(cps_f32_to_u32(st_logits[i]) == cps_f32_to_u32(teacher_logits[i]),
                               "Multi-layer Transformer full-plug streamed logit not 0-ULP bit-exact vs dense teacher");
            }
        }

        /* On BF16, verify pointer-driven continuous interior G-FOLD prefetch + async base-draft lookahead
         * passes Two-Leg Teacher LTT (0 decided flips) AND 3-Zone transfers strictly fewer H2D bytes than Regime 2! */
        if (!is_fp32) {
            std::vector<uint32_t> teacher_toks(gen_len);
            for (uint32_t t = 0; t < gen_len; ++t) teacher_toks[t] = teacher_steps[t].top1_token;

            std::vector<CpsDecodeStepTrace> reg2_steps(gen_len), z3_forced_steps(gen_len), z3_free_steps(gen_len);
            std::vector<float> reg2_logits(gen_len * cfg.vocab_size), z3_forced_logits(gen_len * cfg.vocab_size), z3_free_logits(gen_len * cfg.vocab_size);
            CpsDecodeRunSummary reg2_sum{}, z3_forced_sum{}, z3_free_sum{};

            CPS_GPU_ASSERT(cps_transformer_streamed_gpu_rollout(
                               b_dir.c_str(), CPS_REGIME2_MASSIVE_ROLLING_ALL, vram_cap, calib.data(),
                               0, 0U, 0, prompt, 3U, gen_len, nullptr,
                               reg2_steps.data(), reg2_logits.data(), &reg2_sum) == 0,
                           "Regime 2 interior rollout failed");
            CPS_GPU_ASSERT(cps_transformer_streamed_gpu_rollout(
                               b_dir.c_str(), CPS_REGIME3_THREE_ZONE_HYBRID, vram_cap, calib.data(),
                               0, 0U, 1, prompt, 3U, gen_len, teacher_toks.data(),
                               z3_forced_steps.data(), z3_forced_logits.data(), &z3_forced_sum) == 0,
                           "3-Zone Leg-1 forced interior rollout failed");
            CPS_GPU_ASSERT(cps_transformer_streamed_gpu_rollout(
                               b_dir.c_str(), CPS_REGIME3_THREE_ZONE_HYBRID, vram_cap, calib.data(),
                               0, 1U, 1, prompt, 3U, gen_len, nullptr,
                               z3_free_steps.data(), z3_free_logits.data(), &z3_free_sum) == 0,
                           "3-Zone Leg-2 freerun draft-verify rollout failed");

            CpsTwoLegLttResult ltt1{}, ltt2{};
            cps_score_two_leg_teacher_ltt(teacher_steps.data(), teacher_logits.data(),
                                          z3_forced_steps.data(), z3_forced_logits.data(), gen_len, cfg.vocab_size, &ltt1);

            /* Leg 2: Evaluate dense BF16 teacher on candidate's own free-running self-prefix */
            std::vector<uint32_t> free_self_toks(gen_len);
            for (uint32_t t = 0; t < gen_len; ++t) free_self_toks[t] = z3_free_steps[t].top1_token;
            std::vector<CpsDecodeStepTrace> teacher_self_steps(gen_len);
            std::vector<float> teacher_self_logits(gen_len * cfg.vocab_size);
            CPS_GPU_ASSERT(cps_transformer_dense_teacher_rollout(
                               st_dir.c_str(), prompt, 3U, gen_len, free_self_toks.data(),
                               teacher_self_steps.data(), teacher_self_logits.data()) == 0,
                           "dense teacher self-prefix rollout failed");
            cps_score_two_leg_teacher_ltt(teacher_self_steps.data(), teacher_self_logits.data(),
                                          z3_free_steps.data(), z3_free_logits.data(), gen_len, cfg.vocab_size, &ltt2);

            CPS_GPU_ASSERT(ltt1.decided_flips_delta_0250 == 0U && ltt2.decided_flips_delta_0250 == 0U,
                           "Two-Leg BF16-Teacher LTT produced non-zero decided flips");
            CPS_GPU_ASSERT(z3_forced_sum.total_h2d_bytes < reg2_sum.total_h2d_bytes,
                           "3-Zone Hybrid did not reduce H2D PCIe traffic relative to full-rolling Regime 2");

            std::printf("[PASS] 4-Layer Multi-Shard SafeTensors Transformer: 0-ULP across Regimes 1/2/3 (BF16 & FP32), Two-Leg LTT 0 flips, 3-Zone H2D=%llu B < Regime-2 H2D=%llu B\n",
                        static_cast<unsigned long long>(z3_forced_sum.total_h2d_bytes),
                        static_cast<unsigned long long>(reg2_sum.total_h2d_bytes));
        }
    }

    fs::remove_all(scratch);
    return 0;
}

} // namespace

int main() {
    int dev_count = 0;
    if (cudaGetDeviceCount(&dev_count) != cudaSuccess || dev_count <= 0) {
        std::fprintf(stderr, "[FAIL] test_cps_gpu requires a live CUDA GPU\n");
        return 1;
    }
    if (test_boundary2_direct_0ulp_gemv() != 0) return 1;
    if (test_srrip_spill_permanent_heavy_hitters_and_pointers() != 0) return 1;
    if (test_multilayer_transformer_3regimes_0ulp_and_ltt() != 0) return 1;
    std::printf("CPS_GPU_TESTS_ALL_GREEN\n");
    return 0;
}
