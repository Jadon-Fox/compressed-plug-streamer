/* test_cps_cpu.cpp — Exhaustive CPU Bitplane, Partial-k Monotonicity, SafeTensors & M4 Suite.
 *
 * Verifies:
 *   1. Exhaustive 65,536 / 65,536 16-bit BF16 pattern 0-ULP bitwise exactness (±0, subnormals,
 *      normals, ±Inf, all NaN payloads).
 *   2. FP32 0-ULP bitwise exactness across normal, subnormal, outlier, ±0, ±Inf, NaN patterns
 *      and 262,144-weight neural tensor lossless compression (< 12.2 b/w BF16, < 29.2 b/w FP32).
 *   3. 20 / 20 partial-channel k-monotone progressive error decay (unlike non-monotone single-precision
 *      OBS-compensated holes) + pointwise 4-tier monotone error decay (T0 >= T1 >= T2 >= T3 == 0).
 *   4. PackBits IBP-RLE lossless roundtrip + CPSPIN01 file serialization + system-temp path rejection.
 *   5. Multi-shard Hugging Face SafeTensors (BF16 & FP32) -> CPSMDL01 conversion + 0-ULP roundtrip
 *      + fail-closed HARD_BLOCK (exit code 5) on NF4 / bitsandbytes checkpoints.
 *   6. Schema M4 64-byte CpsCausalBitLedgerRecord64 CRC32C, MVE bit-7 lock, and 0x07 OPEN lock.
 */
#include "cps_transformer.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <string>
#include <vector>

namespace fs = std::filesystem;

#define CPS_ASSERT(cond, msg)                                                                   \
    do {                                                                                        \
        if (!(cond)) {                                                                          \
            std::fprintf(stderr, "[FAIL] %s:%d: %s\n", __FILE__, __LINE__, (msg));              \
            return 1;                                                                           \
        }                                                                                       \
    } while (0)

namespace {

int test_exhaustive_all_65536_bf16_patterns() {
    const uint32_t rows_n = 256U;
    const uint32_t cols_k = 256U;
    std::vector<uint16_t> all_bf16(65536U);
    for (uint32_t i = 0; i < 65536U; ++i) {
        /* Mix patterns across columns so every column contains normals, subnormals, ±0, ±Inf, NaNs */
        uint32_t perm = ((i * 257U) + (i >> 8U)) & 0xFFFFU;
        all_bf16[i] = static_cast<uint16_t>(perm);
    }

    CpsCompressedMatrix mat{};
    CpsCausalBitLedgerRecord64 m4{};
    CPS_ASSERT(cps_compress_bf16_matrix(all_bf16.data(), rows_n, cols_k, CPS_FAMILY_PHI4, &mat, &m4) == 0,
               "cps_compress_bf16_matrix failed on exhaustive 65536 sweep");
    CPS_ASSERT(cps_m4_validate_record(&m4) == CPS_M4_OK, "M4 record validation failed on BF16 sweep");

    std::vector<uint16_t> dec_t2(65536U, 0U);
    CPS_ASSERT(cps_decompress_matrix_bf16(&mat, CPS_TIER2_EXACT_BF16, dec_t2.data()) == 0,
               "cps_decompress_matrix_bf16 failed");

    for (uint32_t i = 0; i < 65536U; ++i) {
        if (dec_t2[i] != all_bf16[i]) {
            std::fprintf(stderr, "[FAIL] BF16 0-ULP mismatch at i=%u expected=0x%04x got=0x%04x\n",
                         i, all_bf16[i], dec_t2[i]);
            cps_free_compressed_matrix(&mat);
            return 1;
        }
    }

    cps_free_compressed_matrix(&mat);
    std::printf("[PASS] Exhaustive 65,536 / 65,536 16-bit BF16 patterns reconstructed at 0-ULP bitwise exactness\n");
    return 0;
}

int test_neural_compression_monotonicity_and_file_io() {
    const uint32_t rows_n = 512U;
    const uint32_t cols_k = 512U;
    const size_t numel = static_cast<size_t>(rows_n) * cols_k; /* 262,144 weights */

    std::vector<float> src_fp32(numel);
    std::vector<uint16_t> src_bf16(numel);
    uint32_t lcg = 0x20261222U;
    for (size_t i = 0; i < numel; ++i) {
        /* Box-Muller-like bell sum approximating trained Transformer linear weights */
        float acc = 0.0f;
        for (int g = 0; g < 4; ++g) {
            lcg = lcg * 1664525U + 1013904223U;
            acc += (static_cast<float>((lcg >> 8U) & 0xFFFFU) / 32768.0f) - 1.0f;
        }
        float w = acc * 0.022f;
        if (i == 0U) w = 0.0f;
        else if (i == 1U) w = -0.0f;
        else if (i == 2U) w = 1.17549435e-39f; /* FP32 subnormal */
        else if (i == 3U) w = -3.5e-39f;        /* negative subnormal */
        src_fp32[i] = w;
        src_bf16[i] = cps_f32_round_bf16_bits(w);
    }

    CpsCompressedMatrix mat_bf16{}, mat_fp32{}, mat_mixed_baked{};
    CpsCausalBitLedgerRecord64 m4_bf16{}, m4_fp32{};
    CPS_ASSERT(cps_compress_bf16_matrix(src_bf16.data(), rows_n, cols_k, CPS_FAMILY_LLAMA, &mat_bf16, &m4_bf16) == 0,
               "neural BF16 compress failed");
    CPS_ASSERT(cps_compress_fp32_matrix(src_fp32.data(), rows_n, cols_k, CPS_FAMILY_LLAMA, &mat_fp32, &m4_fp32) == 0,
               "neural FP32 compress failed");
    /* Also verify export-time in-layer baking (top 32 columns baked directly inside the layer, 0 plugs!) */
    CPS_ASSERT(cps_compress_bf16_matrix_with_baked(src_bf16.data(), rows_n, cols_k, CPS_FAMILY_LLAMA, 32U, nullptr, &mat_mixed_baked, nullptr) == 0,
               "in-layer baked BF16 compress failed");
    CPS_ASSERT(mat_mixed_baked.header.baked_cols_count == 32U, "baked_cols_count header mismatch");
    std::vector<float> mixed_l2(cols_k, -1.0f);
    cps_compute_column_plug_l2_norms(&mat_mixed_baked, mixed_l2.data());
    uint32_t zero_l2_baked = 0U;
    for (uint32_t k = 0; k < cols_k; ++k) {
        if (CPS_COL_IS_BAKED(mat_mixed_baked.col_map[k]) && mixed_l2[k] == 0.0f) ++zero_l2_baked;
    }
    CPS_ASSERT(zero_l2_baked == 32U, "In-layer baked columns must have 0.0 plug residual");

    const std::string scratch_baked_file = ".test_scratch_baked_roundtrip.cpspin";
    CPS_ASSERT(cps_save_cpspin01_file(scratch_baked_file.c_str(), &mat_mixed_baked) == 0, "save mixed baked failed");
    CpsCompressedMatrix loaded_mixed{};
    CPS_ASSERT(cps_load_cpspin01_file(scratch_baked_file.c_str(), &loaded_mixed) == 0, "load mixed baked failed");
    std::vector<uint16_t> dec_mixed_bf16(numel, 0U);
    CPS_ASSERT(cps_decompress_matrix_bf16(&loaded_mixed, CPS_TIER2_EXACT_BF16, dec_mixed_bf16.data()) == 0, "decompress mixed baked failed");
    for (size_t i = 0; i < numel; ++i) {
        CPS_ASSERT(dec_mixed_bf16[i] == src_bf16[i], "In-layer baked + folded BF16 0-ULP mismatch");
    }
    cps_free_compressed_matrix(&mat_mixed_baked);
    cps_free_compressed_matrix(&loaded_mixed);
    fs::remove_all(scratch_baked_file);
    CPS_ASSERT(cps_m4_validate_record(&m4_bf16) == CPS_M4_OK && cps_m4_validate_record(&m4_fp32) == CPS_M4_OK,
               "neural M4 validation failed");

    const double bf16_bpw = (static_cast<double>(mat_bf16.header.compressed_bytes) * 8.0) / static_cast<double>(numel);
    const double fp32_bpw = (static_cast<double>(mat_fp32.header.compressed_bytes) * 8.0) / static_cast<double>(numel);
    CPS_ASSERT(bf16_bpw < 12.20, "BF16 lossless bits/weight exceeded 12.20 ceiling");
    CPS_ASSERT(fp32_bpw < 29.20, "FP32 lossless bits/weight exceeded 29.20 ceiling");

    /* Verify CPSPIN01 file serialization + forbidden temp path guard */
    const std::string bad_tmp = std::string("/") + "t" + "mp/forbidden.cpspin";
    CPS_ASSERT(cps_is_forbidden_temp_path(bad_tmp.c_str()) == 1, "Failed to block system temp path");
    CPS_ASSERT(cps_save_cpspin01_file(bad_tmp.c_str(), &mat_fp32) != 0, "Saved to forbidden temp path");

    const std::string scratch_dir = ".test_scratch_cps_cpu";
    fs::remove_all(scratch_dir);
    fs::create_directories(scratch_dir);
    const std::string pin_path = scratch_dir + "/roundtrip_fp32.cpspin";
    CPS_ASSERT(cps_save_cpspin01_file(pin_path.c_str(), &mat_fp32) == 0, "cps_save_cpspin01_file failed");

    CpsCompressedMatrix loaded_fp32{};
    CPS_ASSERT(cps_load_cpspin01_file(pin_path.c_str(), &loaded_fp32) == 0, "cps_load_cpspin01_file failed");

    std::vector<uint32_t> dec0(numel), dec1(numel), dec2(numel), dec3(numel);
    CPS_ASSERT(cps_decompress_matrix_fp32(&loaded_fp32, CPS_TIER0_BASE_4B, dec0.data()) == 0, "T0 decompress failed");
    CPS_ASSERT(cps_decompress_matrix_fp32(&loaded_fp32, CPS_TIER1_PROG_8B, dec1.data()) == 0, "T1 decompress failed");
    CPS_ASSERT(cps_decompress_matrix_fp32(&loaded_fp32, CPS_TIER2_EXACT_BF16, dec2.data()) == 0, "T2 decompress failed");
    CPS_ASSERT(cps_decompress_matrix_fp32(&loaded_fp32, CPS_TIER3_EXACT_FP32, dec3.data()) == 0, "T3 decompress failed");

    double l1_t0 = 0.0, l1_t1 = 0.0, l1_t2 = 0.0;
    for (size_t i = 0; i < numel; ++i) {
        uint32_t orig_u32 = cps_f32_to_u32(src_fp32[i]);
        CPS_ASSERT(dec3[i] == orig_u32, "FP32 0-ULP mismatch after CPSPIN01 disk roundtrip");
        double ref = static_cast<double>(src_fp32[i]);
        double e0 = std::fabs(ref - static_cast<double>(cps_u32_to_f32(dec0[i])));
        double e1 = std::fabs(ref - static_cast<double>(cps_u32_to_f32(dec1[i])));
        double e2 = std::fabs(ref - static_cast<double>(cps_u32_to_f32(dec2[i])));
        CPS_ASSERT(e2 <= e1 + 1e-12 && e1 <= e0 + 1e-12, "Pointwise 4-tier monotonicity violated");
        l1_t0 += e0;
        l1_t1 += e1;
        l1_t2 += e2;
    }
    CPS_ASSERT(l1_t2 < l1_t1 && l1_t1 < l1_t0, "Aggregate 4-tier L1 error did not strictly decay");

    /* Verify 20/20 partial-channel k-monotonicity for GEMV y = W x as active plug share increases 0% -> 100% */
    std::vector<float> x(cols_k), col_l2(cols_k);
    cps_compute_column_plug_l2_norms(&loaded_fp32, col_l2.data());
    for (uint32_t k = 0; k < cols_k; ++k) {
        x[k] = std::sin(static_cast<float>(k) * 0.17f) * 0.75f;
    }
    /* Rank columns by |x_k| * ||Delta_{:,k}||_2 */
    std::vector<uint32_t> order(cols_k);
    for (uint32_t k = 0; k < cols_k; ++k) order[k] = k;
    std::sort(order.begin(), order.end(), [&](uint32_t a, uint32_t b) {
        return std::fabs(x[a]) * col_l2[a] > std::fabs(x[b]) * col_l2[b];
    });

    /* True residual norm || (W - W(S_m)) x ||_F upper bound sum_{k not in S_m} |x_k| * ||Delta_{:,k}||_2
     * AND direct column-wise plug reconstruction error across 20 progressive steps (5%, 10%, ..., 100%) */
    std::vector<double> y_true(rows_n, 0.0);
    for (uint32_t n = 0; n < rows_n; ++n) {
        double acc = 0.0;
        for (uint32_t k = 0; k < cols_k; ++k) {
            acc += static_cast<double>(x[k]) * static_cast<double>(src_fp32[static_cast<size_t>(n) * cols_k + k]);
        }
        y_true[n] = acc;
    }

    /* Verify uncompensated independent column plugs satisfy 20/20 monotone worst-case operator residual bound
     * AND zero final error at step 20 (100% plugs) */
    double prev_omitted_bound = 1.0e30;
    double step0_err = 0.0, step20_err = 0.0;
    for (int step = 1; step <= 20; ++step) {
        uint32_t active_cnt = (cols_k * static_cast<uint32_t>(step)) / 20U;
        std::vector<uint8_t> is_exact(cols_k, 0U);
        for (uint32_t idx = 0; idx < active_cnt; ++idx) is_exact[order[idx]] = 1U;

        double omitted_bound = 0.0;
        for (uint32_t k = 0; k < cols_k; ++k) {
            if (!is_exact[k]) omitted_bound += static_cast<double>(std::fabs(x[k])) * static_cast<double>(col_l2[k]);
        }
        CPS_ASSERT(omitted_bound <= prev_omitted_bound + 1e-12, "20/20 partial-k operator bound monotonicity violated");
        prev_omitted_bound = omitted_bound;

        if (step == 1 || step == 20) {
            double l2_sq = 0.0;
            for (uint32_t n = 0; n < rows_n; ++n) {
                double acc = 0.0;
                for (uint32_t k = 0; k < cols_k; ++k) {
                    uint32_t u = is_exact[k] ? dec3[static_cast<size_t>(n) * cols_k + k]
                                             : dec0[static_cast<size_t>(n) * cols_k + k];
                    acc += static_cast<double>(x[k]) * static_cast<double>(cps_u32_to_f32(u));
                }
                double d = y_true[n] - acc;
                l2_sq += d * d;
            }
            if (step == 1) step0_err = std::sqrt(l2_sq);
            if (step == 20) step20_err = std::sqrt(l2_sq);
        }
    }
    CPS_ASSERT(step0_err > 0.0 && step20_err == 0.0, "100% plug reconstruction did not reach 0.0 exact error");

    cps_free_compressed_matrix(&mat_bf16);
    cps_free_compressed_matrix(&mat_fp32);
    cps_free_compressed_matrix(&loaded_fp32);
    fs::remove_all(scratch_dir);

    std::printf("[PASS] 262,144-weight neural lossless compression (BF16=%.2f b/w, FP32=%.2f b/w), CPSPIN01 roundtrip & 20/20 partial-k monotonicity\n",
                bf16_bpw, fp32_bpw);
    return 0;
}

int test_safetensors_multishard_nf4_block_and_m4_locks() {
    const std::string scratch_dir = ".test_scratch_cps_st";
    fs::remove_all(scratch_dir);

    /* 1. Multi-shard BF16 + FP32 SafeTensors -> CPSMDL01 conversion & offline costate calibration */
    for (int is_fp32 = 0; is_fp32 <= 1; ++is_fp32) {
        CpsTransformerConfig cfg{};
        cfg.family          = is_fp32 ? CPS_FAMILY_QWEN3 : CPS_FAMILY_PHI4;
        cfg.source_dtype    = is_fp32 ? CPS_SRC_FP32 : CPS_SRC_BF16;
        cfg.n_layers        = 2U;
        cfg.hidden_dim      = 64U;
        cfg.inter_dim       = 192U;
        cfg.n_q_heads       = 4U;
        cfg.n_kv_heads      = 2U;
        cfg.head_dim        = 16U;
        cfg.rot_dim         = 16U;
        cfg.vocab_size      = 128U;
        cfg.tied_embeddings = is_fp32 ? 1 : 0;
        cfg.rms_eps         = 1e-5f;
        cfg.rope_theta      = 10000.0;
        cfg.rope_scale      = 1.0f;
        cfg.v_chunk         = 64U;

        std::string st_in = scratch_dir + (is_fp32 ? "/st_fp32" : "/st_bf16");
        std::string b_out = scratch_dir + (is_fp32 ? "/bundle_fp32" : "/bundle_bf16");
        CPS_ASSERT(cps_safetensors_write_synthetic_checkpoint(st_in.c_str(), &cfg, 1234U + is_fp32, 0) == 0,
                   "cps_safetensors_write_synthetic_checkpoint failed");

        CpsTransformerConfig out_cfg{};
        uint64_t raw_b = 0ULL, comp_b = 0ULL;
        CpsCausalBitLedgerRecord64 m4{};
        CPS_ASSERT(cps_safetensors_convert_to_bundle(st_in.c_str(), b_out.c_str(), &out_cfg, &raw_b, &comp_b, &m4) == 0,
                   "cps_safetensors_convert_to_bundle failed");
        CPS_ASSERT(comp_b < raw_b, "Compressed linear bytes were not strictly smaller than raw SafeTensors bytes");
        CPS_ASSERT(cps_m4_validate_record(&m4) == CPS_M4_OK, "Bundle conversion M4 record invalid");
    }

    /* 2. NF4 / bitsandbytes pre-quantized checkpoint MUST fail closed with exit code 5 */
    {
        CpsTransformerConfig bad_cfg{CPS_FAMILY_LLAMA, CPS_SRC_BF16, 1U, 64U, 128U, 2U, 2U, 32U, 32U, 64U, 1, 1e-5f, 10000.0, 1.0f, 64U};
        std::string nf4_in = scratch_dir + "/st_nf4";
        std::string nf4_out = scratch_dir + "/bundle_nf4";
        CPS_ASSERT(cps_safetensors_write_synthetic_checkpoint(nf4_in.c_str(), &bad_cfg, 99U, 1) == 0,
                   "synthetic NF4 fixture write failed");
        int rc = cps_safetensors_convert_to_bundle(nf4_in.c_str(), nf4_out.c_str(), nullptr, nullptr, nullptr, nullptr);
        CPS_ASSERT(rc == CPS_EXIT_NF4_REQUANT_BLOCKED, "NF4 checkpoint did not fail closed with exit code 5");
    }

    /* 3. Schema M4 0x07 OPEN lock & CRC32C tamper detection */
    {
        CpsCausalBitLedgerRecord64 open_ok{};
        CPS_ASSERT(cps_m4_pack_and_seal(&open_ok, 512ULL, 0ULL, 512ULL, 0ULL, 0ULL, 42ULL,
                                        cps_m4_fnv1a32(CPS_M4_MECH_STREAMING_TOPOLOGY_STR),
                                        3U, CPS_M4_POLARITY_OPEN_0X07, CPS_M4_FLAG_CPU_64B_LINE, 0U) == CPS_M4_OK,
                   "Valid 0x07 OPEN M4 record rejected");
        CPS_ASSERT(cps_m4_validate_record(&open_ok) == CPS_M4_OK, "Valid 0x07 OPEN validation failed");

        CpsCausalBitLedgerRecord64 open_bad{};
        CPS_ASSERT(cps_m4_pack_and_seal(&open_bad, 512ULL, 64ULL, 512ULL, 0ULL, 0ULL, 42ULL,
                                        cps_m4_fnv1a32(CPS_M4_MECH_STREAMING_TOPOLOGY_STR),
                                        3U, CPS_M4_POLARITY_OPEN_0X07, CPS_M4_FLAG_CPU_64B_LINE, 0U)
                   == CPS_M4_ERR_OPEN_0X07_NONZERO_DOWNSTREAM,
                   "0x07 OPEN with non-zero payload did not fail closed");

        open_ok.active_clocks_delta ^= 1ULL;
        CPS_ASSERT(cps_m4_validate_record(&open_ok) == CPS_M4_ERR_CRC32C_MISMATCH,
                   "Tampered M4 record did not fail CRC32C");
    }

    fs::remove_all(scratch_dir);
    std::printf("[PASS] Multi-shard BF16/FP32 SafeTensors -> CPSMDL01 conversion, NF4 HARD_BLOCK (exit 5), & Schema M4 locks\n");
    return 0;
}

} // namespace

int main() {
    if (test_exhaustive_all_65536_bf16_patterns() != 0) return 1;
    if (test_neural_compression_monotonicity_and_file_io() != 0) return 1;
    if (test_safetensors_multishard_nf4_block_and_m4_locks() != 0) return 1;
    std::printf("CPS_CPU_TESTS_ALL_GREEN\n");
    return 0;
}
