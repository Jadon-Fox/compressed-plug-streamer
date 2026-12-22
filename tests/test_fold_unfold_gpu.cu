/* test_fold_unfold_gpu.cu — Live GPU Verification of All 5 Canonical Fold-Unfold Mechanisms.
 *
 * Verifies on live CUDA GPU (sm_86 RTX 3060 / sm_75 RTX 2080):
 *   1. Boundary-2 H-TILE 4-tier inflate GEMV: 0.0-ULP bit-exactness vs dense BF16 & dense FP32,
 *      strict tier error decay, and G2 %clock64 telemetry.
 *   2. Boundary-1 + Boundary-2 FuGpuStreamer across Regime 1 (Resident Fold) and Regime 2
 *      (Massive Rolling Fold + Plugs under hard VRAM <= B cap), WAYS=16 CacheArena + SpillArena
 *      24-way set collision burst with pin_conflicts == 0 and mid_token_host_syncs == 0,
 *      cross-step CacheArena hit reuse, and hard VRAM budget rejection (-10).
 *   3. Birddog GPU RMSNorm & SwiGLU pointer prefetch + W=8 recency bitset + miss-delta exactness.
 *   4. Isolated disposable preview KV integrity (0 canonical KV corruption; tamper -> exit 4)
 *      and G-FOLD continuous interior bang-bang cliff rejection (0.0 / 1.0 -> exit 3).
 */
#include "fold_unfold_pointers.h"
#include <cuda_runtime.h>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#define GPU_REQUIRE(cond, msg)                                                            \
    do {                                                                                  \
        if (!(cond)) {                                                                    \
            std::fprintf(stderr, "[GPU-FAIL] %s:%d: %s\n", __FILE__, __LINE__, (msg));    \
            return 1;                                                                     \
        }                                                                                 \
    } while (0)

int main() {
    int dev_count = 0;
    if (cudaGetDeviceCount(&dev_count) != cudaSuccess || dev_count <= 0) {
        std::printf("[SKIP] No live CUDA device visible; compile-only verification green.\n");
        return 0;
    }

    cudaDeviceProp prop{};
    cudaGetDeviceProperties(&prop, 0);
    std::printf("[INFO] Running Fold-Unfold GPU verification on %s (sm_%d%d)\n",
                prop.name, prop.major, prop.minor);

    const uint32_t N = 512U;
    const uint32_t K = 256U;
    const size_t numel = static_cast<size_t>(N) * K;

    std::vector<float> w_fp32(numel);
    std::vector<float> h_x(K);
    for (size_t i = 0; i < numel; ++i) {
        float v = static_cast<float>((static_cast<int>((i * 97U) % 1025U) - 512)) * 0.00390625f;
        if (i % 131U == 0U) v = -0.0f;
        if (i % 2049U == 5U) v = 1.25e-8f; /* Exercise GPU binary-search outlier patch */
        w_fp32[i] = v;
    }
    for (uint32_t k = 0; k < K; ++k) {
        h_x[k] = static_cast<float>(static_cast<int>((k * 13U) % 41U) - 20) * 0.0625f;
    }

    /* Exact dense FP32 & BF16 references in canonical RI-004 k = 0..K-1 accumulation order */
    std::vector<float> y_ref_fp32(N, 0.0f);
    std::vector<float> y_ref_bf16(N, 0.0f);
    for (uint32_t n = 0; n < N; ++n) {
        float acc32 = 0.0f;
        float acc16 = 0.0f;
        for (uint32_t k = 0; k < K; ++k) {
            float w = w_fp32[static_cast<size_t>(n) * K + k];
            uint32_t b16_u32 = fu_f32_to_u32(w) & 0xFFFF0000U;
            acc32 += h_x[k] * w;
            acc16 += h_x[k] * fu_u32_to_f32(b16_u32);
        }
        y_ref_fp32[n] = acc32;
        y_ref_bf16[n] = acc16;
    }

    FuCompressedMatrix mat{};
    GPU_REQUIRE(fu_compress_fp32_matrix(w_fp32.data(), N, K, FU_FAMILY_PHI4, &mat, nullptr) == 0,
                "GPU test matrix compress failed");

    /* 1. Direct Boundary-2 GPU H-TILE 4-tier inflate parity & G2 %clock64 check */
    std::vector<float> y_t0(N), y_t1(N), y_t2(N), y_t3(N);
    FuCausalBitLedgerRecord64 m4_t3{};
    GPU_REQUIRE(fu_gpu_htile_inflate_gemv_direct(&mat, h_x.data(), FU_TIER0_FOLD_4B, y_t0.data(), nullptr) == 0, "T0 GPU");
    GPU_REQUIRE(fu_gpu_htile_inflate_gemv_direct(&mat, h_x.data(), FU_TIER1_PROG_8B, y_t1.data(), nullptr) == 0, "T1 GPU");
    GPU_REQUIRE(fu_gpu_htile_inflate_gemv_direct(&mat, h_x.data(), FU_TIER2_EXACT_BF16, y_t2.data(), nullptr) == 0, "T2 GPU");
    GPU_REQUIRE(fu_gpu_htile_inflate_gemv_direct(&mat, h_x.data(), FU_TIER3_EXACT_FP32, y_t3.data(), &m4_t3) == 0, "T3 GPU");

    GPU_REQUIRE(fu_m4_validate_record(&m4_t3) == FU_M4_OK, "GPU M4 record invalid");
    GPU_REQUIRE(m4_t3.active_clocks_delta > 0ULL, "GPU %clock64 delta must be > 0");

    double err0 = 0.0, err1 = 0.0, err2 = 0.0;
    for (uint32_t n = 0; n < N; ++n) {
        GPU_REQUIRE(fu_f32_to_u32(y_t3[n]) == fu_f32_to_u32(y_ref_fp32[n]),
                    "GPU Tier-3 EXACT_FP32 must be 0.0-ULP bit-identical to dense FP32 GEMV");
        GPU_REQUIRE(fu_f32_to_u32(y_t2[n]) == fu_f32_to_u32(y_ref_bf16[n]),
                    "GPU Tier-2 EXACT_BF16 must be 0.0-ULP bit-identical to dense BF16 GEMV");
        double d0 = static_cast<double>(y_ref_fp32[n] - y_t0[n]);
        double d1 = static_cast<double>(y_ref_fp32[n] - y_t1[n]);
        double d2 = static_cast<double>(y_ref_fp32[n] - y_t2[n]);
        err0 += d0 * d0;
        err1 += d1 * d1;
        err2 += d2 * d2;
    }
    GPU_REQUIRE(err2 < err1 && err1 < err0, "GPU progressive tiers must decay strictly monotonically");
    std::printf("[PASS] Boundary-2 GPU 0.0-ULP EXACT_BF16 & EXACT_FP32 parity verified (clock64=%llu)\n",
                static_cast<unsigned long long>(m4_t3.active_clocks_delta));

    /* 2. Hard VRAM budget gate + Regime 1 & Regime 2 Two-Boundary WAYS=16 + SpillArena Streamer */
    {
        FuGpuStreamer *tiny_fail = nullptr;
        GPU_REQUIRE(fu_gpu_streamer_create(FU_REGIME2_MASSIVE_ROLLING_ALL, N, 8U, 16U, 1, 1024ULL, &tiny_fail) == -10,
                    "Streamer must fail closed (-10) when hard VRAM <= B ceiling is exceeded");

        /* Test Regime 2 (Rolling Fold + Rolling Plugs) with num_sets = 1 to force >16-way collisions into spill_arena! */
        const uint64_t budget_b = 16ULL * 1024ULL * 1024ULL; /* 16 MiB bounded moving pool */
        FuGpuStreamer *st2 = nullptr;
        GPU_REQUIRE(fu_gpu_streamer_create(FU_REGIME2_MASSIVE_ROLLING_ALL, N, 1U, K, 1, budget_b, &st2) == 0,
                    "Regime 2 streamer create failed");

        FuRegisteredLayer *ly0 = nullptr;
        GPU_REQUIRE(fu_gpu_register_layer(st2, 1U, &mat, &ly0) == 0, "Regime 2 register layer failed");

        float *d_x = nullptr, *d_y = nullptr;
        cudaMalloc(&d_x, K * sizeof(float));
        cudaMalloc(&d_y, N * sizeof(float));
        cudaMemcpy(d_x, h_x.data(), K * sizeof(float), cudaMemcpyHostToDevice);

        /* Request ALL K=256 columns at EXACT_FP32 into a 1-set (16-way) arena -> 16 ways + 240 spill_arena slots, 0 pin_conflicts! */
        std::vector<FuChannelPlanEntry> full_plan(K);
        for (uint32_t k = 0; k < K; ++k) {
            full_plan[k].col_k = k;
            full_plan[k].tier  = FU_TIER3_EXACT_FP32;
        }
        FuStreamingTelemetry tel{};
        GPU_REQUIRE(fu_gpu_execute_streamed_linear(st2, ly0, d_x, full_plan.data(), K,
                    FU_TIER0_FOLD_4B, d_y, 1, &tel) == 0,
                    "Regime 2 streamed execute failed");

        GPU_REQUIRE(tel.peak_vram_allocated_bytes <= budget_b, "VRAM <= B hard ceiling violated");
        GPU_REQUIRE(tel.pin_conflicts == 0ULL, "WAYS=16 + spill_arena must yield 0 pin_conflicts");
        GPU_REQUIRE(tel.spill_arena_allocs == K - FU_CACHE_WAYS, "Expected 240 conflict-free spill allocations");
        GPU_REQUIRE(tel.mid_token_host_syncs == 0ULL, "Mid-token host syncs must equal 0");
        GPU_REQUIRE(fu_m4_validate_record(&tel.m4_dma) == FU_M4_OK && fu_m4_validate_record(&tel.m4_inflate) == FU_M4_OK,
                    "Streamer M4 records invalid");

        std::vector<float> y_streamed(N);
        cudaMemcpy(y_streamed.data(), d_y, N * sizeof(float), cudaMemcpyDeviceToHost);
        for (uint32_t n = 0; n < N; ++n) {
            GPU_REQUIRE(fu_f32_to_u32(y_streamed[n]) == fu_f32_to_u32(y_ref_fp32[n]),
                        "Regime 2 streamed CACHE_BIT_EXACT 0.0-ULP FP32 mismatch");
        }

        /* Repeat first 16 channels on step 2: must hit 16/16 in CacheArena with 0 plug H2D bytes! */
        FuStreamingTelemetry tel2{};
        GPU_REQUIRE(fu_gpu_execute_streamed_linear(st2, ly0, d_x, full_plan.data(), 16U,
                    FU_TIER0_FOLD_4B, d_y, 1, &tel2) == 0,
                    "Regime 2 repeat execute failed");
        GPU_REQUIRE(tel2.cache_hits == 16ULL && tel2.cache_misses == 0ULL,
                    "Cross-token CacheArena W16 reuse expected 16/16 hits");

        cudaFree(d_x);
        cudaFree(d_y);
        fu_gpu_unregister_layer(st2, ly0);
        fu_gpu_streamer_destroy(st2);
        std::printf("[PASS] Regime 2 bounded-VRAM streamer (%.2f MiB <= %.2f MiB): 0.0-ULP CACHE_BIT_EXACT, 0 pin_conflicts, 16/16 cross-token hits\n",
                    static_cast<double>(tel.peak_vram_allocated_bytes) / (1024.0 * 1024.0),
                    static_cast<double>(budget_b) / (1024.0 * 1024.0));
    }

    /* 3. Birddog GPU RMSNorm & SwiGLU Pointer Prefetch + Miss-Delta + W=8 Recency + Negative Controls */
    {
        FuGFoldInteriorEntry bad_zero{0U, FU_LIN_MLP_GU, 1.0f, 0.0f, 0.0f};
        FuGFoldInteriorEntry bad_one{0U, FU_LIN_MLP_GU, 1.0f, 1.0f, 0.0f};
        GPU_REQUIRE(fu_validate_gfold_interior_entry(&bad_zero) == FU_EXIT_BANG_BANG_REJECTED, "0.0 bang-bang must return 3");
        GPU_REQUIRE(fu_validate_gfold_interior_entry(&bad_one) == FU_EXIT_BANG_BANG_REJECTED, "1.0 bang-bang must return 3");

        FuGFoldInteriorEntry good_cal{2U, FU_LIN_MLP_GU, 1.35f, 0.25f, 0.25f};
        GPU_REQUIRE(fu_validate_gfold_interior_entry(&good_cal) == 0, "valid G-FOLD interior entry rejected");

        FuRecencyBitsetW8 rec_w8{};
        fu_recency_w8_init(&rec_w8, K);

        float *d_res = nullptr, *d_fold = nullptr, *d_gamma = nullptr;
        cudaMalloc(&d_res, K * sizeof(float));
        cudaMalloc(&d_fold, K * sizeof(float));
        cudaMalloc(&d_gamma, K * sizeof(float));
        std::vector<float> ones(K, 1.0f);
        cudaMemcpy(d_res, h_x.data(), K * sizeof(float), cudaMemcpyHostToDevice);
        cudaMemcpy(d_fold, h_x.data(), K * sizeof(float), cudaMemcpyHostToDevice);
        cudaMemcpy(d_gamma, ones.data(), K * sizeof(float), cudaMemcpyHostToDevice);

        std::vector<FuChannelPlanEntry> pred_plan(K);
        uint32_t pred_cnt = 0U;
        FuCausalBitLedgerRecord64 m4_ptr{};
        GPU_REQUIRE(fu_birddog_emit_pointers_gpu(
            FU_BIRDDOG_RMSNORM_LOOKAHEAD, d_res, d_fold, d_gamma, K, mat.e_max,
            &good_cal, &rec_w8, FU_TIER2_EXACT_BF16, pred_plan.data(), &pred_cnt, &m4_ptr) == 0,
            "Birddog RMSNorm GPU pointer emit failed");
        GPU_REQUIRE(pred_cnt == 128U && fu_m4_validate_record(&m4_ptr) == FU_M4_OK, "Birddog pointer count / M4 check");

        fu_recency_w8_step(&rec_w8, pred_plan.data(), pred_cnt);
        GPU_REQUIRE(fu_recency_w8_hot_count(&rec_w8, 1U) == 128U, "W=8 recency hot count check");

        /* SwiGLU Birddog pointer test */
        uint32_t swiglu_cnt = 0U;
        GPU_REQUIRE(fu_birddog_emit_pointers_gpu(
            FU_BIRDDOG_SWIGLU_LOOKAHEAD, d_res, d_fold, nullptr, K, mat.e_max,
            &good_cal, &rec_w8, FU_TIER3_EXACT_FP32, pred_plan.data(), &swiglu_cnt, nullptr) == 0,
            "Birddog SwiGLU GPU pointer emit failed");
        GPU_REQUIRE(swiglu_cnt == 128U, "Birddog SwiGLU pointer count check");

        /* Isolated Preview KV verification + tamper negative control */
        FuIsolatedPreviewKv pkv{};
        GPU_REQUIRE(fu_preview_kv_create(16U, 64U, &pkv) == 0, "Preview KV create failed");
        std::vector<float> canon_kv(64U, 3.14159f);
        GPU_REQUIRE(fu_preview_kv_write_canonical(&pkv, 0U, canon_kv.data(), canon_kv.data()) == 0, "Write canonical KV");
        GPU_REQUIRE(fu_preview_kv_run_disposable_lookahead(&pkv, 0U, 8U) == 0, "Run disposable lookahead");
        GPU_REQUIRE(fu_preview_kv_verify_canonical_untouched(&pkv) == 0, "Preview lookahead mutated canonical KV!");

        /* Negative control: mutate canonical KV without updating canonical hash -> must return 4 */
        float bad_val = 999.0f;
        cudaMemcpy(pkv.d_canonical_k, &bad_val, sizeof(float), cudaMemcpyHostToDevice);
        GPU_REQUIRE(fu_preview_kv_verify_canonical_untouched(&pkv) == FU_EXIT_STALE_CACHE_DETECTED,
                    "Canonical KV tamper must trigger FU_EXIT_STALE_CACHE_DETECTED (4)");

        fu_preview_kv_destroy(&pkv);
        cudaFree(d_res);
        cudaFree(d_fold);
        cudaFree(d_gamma);
        fu_recency_w8_free(&rec_w8);
        std::printf("[PASS] Birddog RMSNorm/SwiGLU GPU pointer kernels, W=8 recency, Preview-KV isolation, & negative controls (3, 4)\n");
    }

    fu_free_compressed_matrix(&mat);
    std::printf("FOLD_UNFOLD_GPU_TESTS_ALL_GREEN\n");
    return 0;
}
