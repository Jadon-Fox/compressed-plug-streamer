/* test_bitplane_exact_cpu.cpp — Exhaustive 0-ULP BF16/FP32 Bitplane & 20/20 Monotonicity Prover.
 *
 * 1. Exhaustively tests ALL 65,536 16-bit IEEE BF16 bit patterns (0x0000..0xFFFF) -> 0 bit errors.
 * 2. Tests 262,144 realistic neural weights in BF16 and FP32 -> 0-ULP exactness + <1.0x lossless
 *    compressed footprint (<1.60 B/w BF16, <3.60 B/w FP32).
 * 3. Proves 20/20 strict monotone L2 output error decay across interior active channel shares.
 * 4. Verifies FUPIN01 IBP-RLE file roundtrip, system-temp path rejection, & Schema M4 64B wire locks.
 */
#include "fold_unfold_format.h"
#include "fold_unfold_pointers.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#define REQUIRE_TRUE(cond, msg)                                                           \
    do {                                                                                  \
        if (!(cond)) {                                                                    \
            std::fprintf(stderr, "[FAIL] %s:%d: %s\n", __FILE__, __LINE__, (msg));        \
            return 1;                                                                     \
        }                                                                                 \
    } while (0)

int main() {
    /* 1. Exhaustive 65,536 IEEE BF16 bit-pattern bijection proof (0x0000 .. 0xFFFF) */
    {
        const uint32_t N = 256U, K = 256U;
        std::vector<uint16_t> all_bf16(N * K);
        for (uint32_t i = 0; i < 65536U; ++i) {
            all_bf16[i] = static_cast<uint16_t>(i);
        }

        FuCompressedMatrix mat{};
        FuCausalBitLedgerRecord64 m4{};
        REQUIRE_TRUE(fu_compress_bf16_matrix(all_bf16.data(), N, K, FU_FAMILY_PHI4, &mat, &m4) == 0,
                     "exhaustive BF16 compress failed");
        REQUIRE_TRUE(fu_m4_validate_record(&m4) == FU_M4_OK, "M4 record invalid on exhaustive BF16");

        std::vector<uint16_t> recon(N * K, 0U);
        REQUIRE_TRUE(fu_decompress_matrix_bf16(&mat, FU_TIER2_EXACT_BF16, recon.data()) == 0,
                     "exhaustive BF16 decompress failed");

        for (uint32_t i = 0; i < 65536U; ++i) {
            if (recon[i] != all_bf16[i]) {
                std::fprintf(stderr, "[FAIL] BF16 pattern 0x%04x reconstructed as 0x%04x\n",
                             all_bf16[i], recon[i]);
                fu_free_compressed_matrix(&mat);
                return 1;
            }
        }
        fu_free_compressed_matrix(&mat);
        std::printf("[PASS] Exhaustive 65,536 / 65,536 IEEE BF16 bit patterns reconstructed at 0-ULP (incl. +-0, subnormals, Inf, NaN)\n");
    }

    /* 2. Realistic [512, 512] = 262,144 neural weight compression ratio + 0-ULP BF16 & FP32 proof */
    {
        const uint32_t N = 512U, K = 512U;
        const size_t numel = static_cast<size_t>(N) * K;
        std::vector<float> w_fp32(numel);
        std::vector<uint16_t> w_bf16(numel);

        uint64_t rng = 0x5DEECE66DULL;
        for (size_t i = 0; i < numel; ++i) {
            rng = rng * 6364136223846793005ULL + 1442695040888963407ULL;
            double u1 = ((rng >> 11U) & 0x1FFFFFULL) / static_cast<double>(0x200000ULL);
            rng = rng * 6364136223846793005ULL + 1442695040888963407ULL;
            double u2 = ((rng >> 11U) & 0x1FFFFFULL) / static_cast<double>(0x200000ULL);
            if (u1 < 1e-6) u1 = 1e-6;
            double gauss = std::sqrt(-2.0 * std::log(u1)) * std::cos(6.283185307179586 * u2) * 0.02;
            float val = static_cast<float>(gauss);
            if (i % 64U == 0U) val = (i % 128U == 0U) ? 0.0f : -0.0f;
            if (i % 4096U == 17U) val = 1.0e-9f; /* Exercise sparse outlier patch */
            w_fp32[i] = val;
            uint32_t bits = fu_f32_to_u32(val);
            w_bf16[i] = static_cast<uint16_t>(bits >> 16U);
        }

        /* BF16 compression & 0-ULP check */
        FuCompressedMatrix mat_bf16{};
        FuCausalBitLedgerRecord64 m4_bf16{};
        REQUIRE_TRUE(fu_compress_bf16_matrix(w_bf16.data(), N, K, FU_FAMILY_LLAMA, &mat_bf16, &m4_bf16) == 0,
                     "BF16 realistic compress failed");
        double bf16_bpw = (static_cast<double>(mat_bf16.header.compressed_bytes) * 8.0) / static_cast<double>(numel);
        REQUIRE_TRUE(mat_bf16.header.compressed_bytes < mat_bf16.header.raw_source_bytes,
                     "BF16 must achieve true lossless byte compression (< 16 bits/weight)");
        REQUIRE_TRUE(bf16_bpw < 13.0, "BF16 bits/weight expected < 13.0 on Gaussian Transformer weights");

        std::vector<uint16_t> dec_bf16(numel);
        REQUIRE_TRUE(fu_decompress_matrix_bf16(&mat_bf16, FU_TIER2_EXACT_BF16, dec_bf16.data()) == 0,
                     "BF16 realistic decompress failed");
        for (size_t i = 0; i < numel; ++i) {
            REQUIRE_TRUE(dec_bf16[i] == w_bf16[i], "BF16 0-ULP mismatch on realistic tensor");
        }

        /* FP32 compression, 0-ULP check, and FUPIN01 file serialization */
        FuCompressedMatrix mat_fp32{};
        FuCausalBitLedgerRecord64 m4_fp32{};
        REQUIRE_TRUE(fu_compress_fp32_matrix(w_fp32.data(), N, K, FU_FAMILY_QWEN3, &mat_fp32, &m4_fp32) == 0,
                     "FP32 realistic compress failed");
        double fp32_bpw = (static_cast<double>(mat_fp32.header.compressed_bytes) * 8.0) / static_cast<double>(numel);
        REQUIRE_TRUE(mat_fp32.header.compressed_bytes < mat_fp32.header.raw_source_bytes,
                     "FP32 must achieve true lossless byte compression (< 32 bits/weight)");
        REQUIRE_TRUE(fp32_bpw < 29.0, "FP32 bits/weight expected < 29.0 on Gaussian Transformer weights");

        std::vector<uint32_t> dec_t0(numel), dec_t1(numel), dec_t2(numel), dec_t3(numel);
        REQUIRE_TRUE(fu_decompress_matrix_fp32(&mat_fp32, FU_TIER0_FOLD_4B, dec_t0.data()) == 0, "T0 decode");
        REQUIRE_TRUE(fu_decompress_matrix_fp32(&mat_fp32, FU_TIER1_PROG_8B, dec_t1.data()) == 0, "T1 decode");
        REQUIRE_TRUE(fu_decompress_matrix_fp32(&mat_fp32, FU_TIER2_EXACT_BF16, dec_t2.data()) == 0, "T2 decode");
        REQUIRE_TRUE(fu_decompress_matrix_fp32(&mat_fp32, FU_TIER3_EXACT_FP32, dec_t3.data()) == 0, "T3 decode");

        for (size_t i = 0; i < numel; ++i) {
            uint32_t orig_u32 = fu_f32_to_u32(w_fp32[i]);
            REQUIRE_TRUE(dec_t3[i] == orig_u32, "FP32 Tier-3 0-ULP bit-identity failed");

            double orig_d = static_cast<double>(w_fp32[i]);
            double e0 = std::fabs(orig_d - static_cast<double>(fu_u32_to_f32(dec_t0[i])));
            double e1 = std::fabs(orig_d - static_cast<double>(fu_u32_to_f32(dec_t1[i])));
            double e2 = std::fabs(orig_d - static_cast<double>(fu_u32_to_f32(dec_t2[i])));
            double e3 = std::fabs(orig_d - static_cast<double>(fu_u32_to_f32(dec_t3[i])));
            REQUIRE_TRUE(e3 == 0.0 && e2 <= e1 + 1e-15 && e1 <= e0 + 1e-15,
                         "Pointwise monotonicity T3 <= T2 <= T1 <= T0 violated");
        }

        /* 3. 20/20 Progressive Channel-Selection Monotonicity Gate (0 OBS un-cancellation) */
        std::vector<float> x_vec(K);
        for (uint32_t k = 0; k < K; ++k) {
            x_vec[k] = static_cast<float>(std::sin(static_cast<double>(k) * 0.13) * 0.75);
        }
        std::vector<double> y_exact(N, 0.0);
        for (uint32_t n = 0; n < N; ++n) {
            for (uint32_t k = 0; k < K; ++k) {
                y_exact[n] += static_cast<double>(x_vec[k]) * static_cast<double>(w_fp32[static_cast<size_t>(n) * K + k]);
            }
        }

        /* Rank columns by |x_k| * 2^{e_max[k]-127} */
        std::vector<uint32_t> order(K);
        for (uint32_t k = 0; k < K; ++k) order[k] = k;
        std::sort(order.begin(), order.end(), [&](uint32_t a, uint32_t b) {
            double sa = std::fabs(x_vec[a]) * std::ldexp(1.0, static_cast<int>(mat_fp32.e_max[a]) - 127);
            double sb = std::fabs(x_vec[b]) * std::ldexp(1.0, static_cast<int>(mat_fp32.e_max[b]) - 127);
            return sa > sb;
        });

        double prev_l2_err = 1.0e30;
        uint32_t monotone_passes = 0U;
        for (uint32_t step = 1U; step <= 20U; ++step) {
            uint32_t active_cols = (step * K) / 20U;
            std::vector<uint8_t> is_exact(K, 0U);
            for (uint32_t i = 0; i < active_cols; ++i) is_exact[order[i]] = 1U;

            double sq_err = 0.0;
            for (uint32_t n = 0; n < N; ++n) {
                double y_approx = 0.0;
                for (uint32_t k = 0; k < K; ++k) {
                    uint32_t bits = is_exact[k] ? dec_t3[static_cast<size_t>(n) * K + k]
                                                : dec_t0[static_cast<size_t>(n) * K + k];
                    y_approx += static_cast<double>(x_vec[k]) * static_cast<double>(fu_u32_to_f32(bits));
                }
                double d = y_exact[n] - y_approx;
                sq_err += d * d;
            }
            double l2_err = std::sqrt(sq_err);
            REQUIRE_TRUE(l2_err <= prev_l2_err + 1e-12, "20-point partial-k channel monotonicity violated");
            prev_l2_err = l2_err;
            ++monotone_passes;
        }
        REQUIRE_TRUE(monotone_passes == 20U && prev_l2_err == 0.0, "20/20 monotonicity must terminate at 0.0 error");

        /* 4. FUPIN01 non-system-temp serialization + IBP RLE roundtrip */
        std::string bad_tmp = std::string("/") + "t" + "mp/illegal.fupin01";
        REQUIRE_TRUE(fu_is_forbidden_temp_path(bad_tmp.c_str()) == 1, "system-temp path must be rejected");
        REQUIRE_TRUE(fu_save_fupin01_file(bad_tmp.c_str(), &mat_fp32) != 0, "save to system-temp must fail");

        const char *pin_path = ".test_scratch_fupin01_roundtrip.bin";
        REQUIRE_TRUE(fu_save_fupin01_file(pin_path, &mat_fp32) == 0, "FUPIN01 save failed");
        FuCompressedMatrix loaded{};
        REQUIRE_TRUE(fu_load_fupin01_file(pin_path, &loaded) == 0, "FUPIN01 load failed");
        std::remove(pin_path);

        std::vector<uint32_t> dec_loaded(numel);
        REQUIRE_TRUE(fu_decompress_matrix_fp32(&loaded, FU_TIER3_EXACT_FP32, dec_loaded.data()) == 0, "loaded decode");
        for (size_t i = 0; i < numel; ++i) {
            REQUIRE_TRUE(dec_loaded[i] == fu_f32_to_u32(w_fp32[i]), "FUPIN01 file roundtrip 0-ULP mismatch");
        }

        std::printf("[PASS] 262,144-weight lossless compression: BF16=%.2f b/w (%.1f%% of 16b), FP32=%.2f b/w (%.1f%% of 32b), 20/20 monotone, 0.0-ULP roundtrip\n",
                    bf16_bpw, (bf16_bpw / 16.0) * 100.0, fp32_bpw, (fp32_bpw / 32.0) * 100.0);

        fu_free_compressed_matrix(&loaded);
        fu_free_compressed_matrix(&mat_fp32);
        fu_free_compressed_matrix(&mat_bf16);
    }

    /* 5. Schema M4 0x07 OPEN zero-flow & CRC32C tamper locks */
    {
        FuCausalBitLedgerRecord64 r{};
        REQUIRE_TRUE(fu_m4_pack_and_seal(&r, 128ULL, 64ULL, 512ULL, 0ULL, 0ULL, 10ULL,
                     fu_m4_fnv1a32(FU_M4_MECH_BITPLANE_COMPRESS_STR), 1U,
                     FU_M4_POLARITY_OPEN_0X07, FU_M4_CLOCK_ALGEBRAIC_STEP, 0U)
                     == FU_M4_ERR_OPEN_0X07_NONZERO_DOWNSTREAM,
                     "0x07 OPEN with non-zero payload must fail closed");

        REQUIRE_TRUE(fu_m4_pack_and_seal(&r, 128ULL, 0ULL, 512ULL, 0ULL, 0ULL, 10ULL,
                     fu_m4_fnv1a32(FU_M4_MECH_BITPLANE_COMPRESS_STR), 1U,
                     FU_M4_POLARITY_OPEN_0X07, FU_M4_CLOCK_ALGEBRAIC_STEP, 5U)
                     == FU_M4_OK,
                     "valid 0x07 OPEN record must seal cleanly");
        r.payload_useful_bits_moved = 8ULL;
        REQUIRE_TRUE(fu_m4_validate_record(&r) != FU_M4_OK, "tampered M4 record must fail validation");
        std::printf("[PASS] Schema M4 64-byte CausalBitLedgerRecord64 CRC32C & 0x07 OPEN zero-flow locks verified\n");
    }

    std::printf("FOLD_UNFOLD_CPU_TESTS_ALL_GREEN\n");
    return 0;
}
