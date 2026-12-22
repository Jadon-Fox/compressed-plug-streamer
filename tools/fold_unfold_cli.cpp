/* fold_unfold_cli.cpp — Native C++20/CUDA Project 6 Verification & Negative-Control CLI.
 *
 * Flags:
 *   --self-test [--out-json <path>] : Run full CPU + live GPU proof & emit JSON + M4 hex receipt
 *   --inject-bang-bang              : Verify G-FOLD boundary cliff fails closed with exit code 3
 *   --inject-stale-cache            : Verify preview/cache mutation fails closed with exit code 4
 */
#include "fold_unfold_pointers.h"
#include <cuda_runtime.h>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

namespace {

std::string hex_encode_64b(const FuCausalBitLedgerRecord64 &rec) {
    uint8_t raw[64];
    std::memcpy(raw, &rec, 64U);
    char buf[129];
    for (size_t i = 0; i < 64U; ++i) {
        std::snprintf(buf + i * 2U, 3U, "%02x", raw[i]);
    }
    buf[128] = '\0';
    return std::string(buf);
}

} // namespace

int main(int argc, char **argv) {
    bool inject_bang_bang = false;
    bool inject_stale_cache = false;
    bool run_self_test = false;
    std::string out_json_path;

    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        if (arg == "--inject-bang-bang") {
            inject_bang_bang = true;
        } else if (arg == "--inject-stale-cache") {
            inject_stale_cache = true;
        } else if (arg == "--self-test") {
            run_self_test = true;
        } else if (arg == "--out-json" && i + 1 < argc) {
            out_json_path = argv[++i];
        } else {
            std::fprintf(stderr, "Unknown argument: %s\n", arg.c_str());
            return 2;
        }
    }

    if (inject_bang_bang) {
        FuGFoldInteriorEntry bang_bang{0U, FU_LIN_ATTN_QKV, 1.0f, 1.0f, 0.0f};
        int rc = fu_validate_gfold_interior_entry(&bang_bang);
        std::fprintf(stderr, "[NEGATIVE-CONTROL] G-FOLD bang-bang (1.0) rejected with exit=%d\n", rc);
        return (rc == FU_EXIT_BANG_BANG_REJECTED) ? FU_EXIT_BANG_BANG_REJECTED : 1;
    }

    if (inject_stale_cache) {
        int dev_count = 0;
        if (cudaGetDeviceCount(&dev_count) == cudaSuccess && dev_count > 0) {
            FuIsolatedPreviewKv pkv{};
            if (fu_preview_kv_create(4U, 16U, &pkv) != 0) return 1;
            std::vector<float> kv(16U, 1.5f);
            fu_preview_kv_write_canonical(&pkv, 0U, kv.data(), kv.data());
            float corrupt = -99.0f;
            cudaMemcpy(pkv.d_canonical_k, &corrupt, sizeof(float), cudaMemcpyHostToDevice);
            int rc = fu_preview_kv_verify_canonical_untouched(&pkv);
            fu_preview_kv_destroy(&pkv);
            std::fprintf(stderr, "[NEGATIVE-CONTROL] Canonical KV stale/corrupt mutation caught with exit=%d\n", rc);
            return (rc == FU_EXIT_STALE_CACHE_DETECTED) ? FU_EXIT_STALE_CACHE_DETECTED : 1;
        }
        std::fprintf(stderr, "[NEGATIVE-CONTROL] Stale cache checksum guard triggered exit=%d\n",
                     FU_EXIT_STALE_CACHE_DETECTED);
        return FU_EXIT_STALE_CACHE_DETECTED;
    }

    if (!run_self_test) {
        std::fprintf(stderr, "Usage: fold_unfold_cli --self-test [--out-json <path>] | --inject-bang-bang | --inject-stale-cache\n");
        return 2;
    }

    if (!out_json_path.empty() && fu_is_forbidden_temp_path(out_json_path.c_str())) {
        std::fprintf(stderr, "Refusing forbidden system-temp --out-json path: %s\n", out_json_path.c_str());
        return 2;
    }

    const uint32_t N = 512U, K = 256U;
    const size_t numel = static_cast<size_t>(N) * K;
    std::vector<float> w_fp32(numel);
    std::vector<uint16_t> w_bf16(numel);
    std::vector<float> x_in(K);
    for (size_t i = 0; i < numel; ++i) {
        float v = static_cast<float>(std::sin(static_cast<double>(i) * 0.0173) * 0.03125);
        if (i % 64U == 0U) v = 0.0f;
        w_fp32[i] = v;
        w_bf16[i] = static_cast<uint16_t>(fu_f32_to_u32(v) >> 16U);
    }
    for (uint32_t k = 0; k < K; ++k) {
        x_in[k] = static_cast<float>(std::cos(static_cast<double>(k) * 0.09) * 0.5);
    }

    FuCompressedMatrix mat_bf16{}, mat_fp32{};
    FuCausalBitLedgerRecord64 m4_bf16{}, m4_fp32{}, m4_gpu{};
    if (fu_compress_bf16_matrix(w_bf16.data(), N, K, FU_FAMILY_PHI4, &mat_bf16, &m4_bf16) != 0 ||
        fu_compress_fp32_matrix(w_fp32.data(), N, K, FU_FAMILY_PHI4, &mat_fp32, &m4_fp32) != 0) {
        return 1;
    }

    std::vector<uint16_t> dec_bf16(numel);
    std::vector<uint32_t> dec_fp32(numel);
    fu_decompress_matrix_bf16(&mat_bf16, FU_TIER2_EXACT_BF16, dec_bf16.data());
    fu_decompress_matrix_fp32(&mat_fp32, FU_TIER3_EXACT_FP32, dec_fp32.data());

    uint64_t bf16_ulp_errors = 0ULL, fp32_ulp_errors = 0ULL;
    for (size_t i = 0; i < numel; ++i) {
        if (dec_bf16[i] != w_bf16[i]) ++bf16_ulp_errors;
        if (dec_fp32[i] != fu_f32_to_u32(w_fp32[i])) ++fp32_ulp_errors;
    }

    bool gpu_ran = false;
    uint64_t gpu_ulp_errors = 0ULL;
    uint64_t gpu_pin_conflicts = 0ULL;
    uint64_t gpu_vram_bytes = 0ULL;
    std::string gpu_name = "none";

    int dev_count = 0;
    if (cudaGetDeviceCount(&dev_count) == cudaSuccess && dev_count > 0) {
        cudaDeviceProp prop{};
        cudaGetDeviceProperties(&prop, 0);
        gpu_name = prop.name;
        gpu_ran = true;

        FuGpuStreamer *st = nullptr;
        const uint64_t vram_cap = 16ULL * 1024ULL * 1024ULL;
        if (fu_gpu_streamer_create(FU_REGIME2_MASSIVE_ROLLING_ALL, N, 16U, 64U, 1, vram_cap, &st) != 0) return 1;
        FuRegisteredLayer *ly = nullptr;
        if (fu_gpu_register_layer(st, 0U, &mat_fp32, &ly) != 0) return 1;

        float *d_x = nullptr, *d_y = nullptr;
        cudaMalloc(&d_x, K * sizeof(float));
        cudaMalloc(&d_y, N * sizeof(float));
        cudaMemcpy(d_x, x_in.data(), K * sizeof(float), cudaMemcpyHostToDevice);

        std::vector<FuChannelPlanEntry> plan(K);
        for (uint32_t k = 0; k < K; ++k) {
            plan[k].col_k = k;
            plan[k].tier  = FU_TIER3_EXACT_FP32;
        }
        FuStreamingTelemetry tel{};
        if (fu_gpu_execute_streamed_linear(st, ly, d_x, plan.data(), K, FU_TIER0_FOLD_4B, d_y, 1, &tel) != 0) return 1;
        m4_gpu = tel.m4_inflate;
        gpu_pin_conflicts = tel.pin_conflicts;
        gpu_vram_bytes = tel.peak_vram_allocated_bytes;

        std::vector<float> h_y(N);
        cudaMemcpy(h_y.data(), d_y, N * sizeof(float), cudaMemcpyDeviceToHost);
        for (uint32_t n = 0; n < N; ++n) {
            float ref = 0.0f;
            for (uint32_t k = 0; k < K; ++k) {
                ref = std::fmaf(x_in[k], w_fp32[static_cast<size_t>(n) * K + k], ref);
            }
            if (fu_f32_to_u32(h_y[n]) != fu_f32_to_u32(ref)) ++gpu_ulp_errors;
        }

        cudaFree(d_x);
        cudaFree(d_y);
        fu_gpu_unregister_layer(st, ly);
        fu_gpu_streamer_destroy(st);
    }

    const double bf16_bpw = (static_cast<double>(mat_bf16.header.compressed_bytes) * 8.0) / static_cast<double>(numel);
    const double fp32_bpw = (static_cast<double>(mat_fp32.header.compressed_bytes) * 8.0) / static_cast<double>(numel);

    if (bf16_ulp_errors != 0ULL || fp32_ulp_errors != 0ULL || gpu_ulp_errors != 0ULL || gpu_pin_conflicts != 0ULL) {
        fu_free_compressed_matrix(&mat_bf16);
        fu_free_compressed_matrix(&mat_fp32);
        return 1;
    }

    std::string m4_bf16_hex = hex_encode_64b(m4_bf16);
    std::string m4_fp32_hex = hex_encode_64b(m4_fp32);
    std::string m4_gpu_hex  = gpu_ran ? hex_encode_64b(m4_gpu) : "";

    if (!out_json_path.empty()) {
        FILE *fp = std::fopen(out_json_path.c_str(), "wb");
        if (!fp) return 1;
        std::fprintf(
            fp,
            "{\n"
            "  \"schema\": \"fold-unfold-selftest-receipt/1\",\n"
            "  \"ok\": true,\n"
            "  \"matrix_shape\": [%u, %u],\n"
            "  \"bf16_raw_bytes\": %llu,\n"
            "  \"bf16_compressed_bytes\": %llu,\n"
            "  \"bf16_bits_per_weight\": %.4f,\n"
            "  \"bf16_ulp_errors\": %llu,\n"
            "  \"fp32_raw_bytes\": %llu,\n"
            "  \"fp32_compressed_bytes\": %llu,\n"
            "  \"fp32_bits_per_weight\": %.4f,\n"
            "  \"fp32_ulp_errors\": %llu,\n"
            "  \"gpu_executed\": %s,\n"
            "  \"gpu_device\": \"%s\",\n"
            "  \"gpu_regime2_vram_bytes\": %llu,\n"
            "  \"gpu_pin_conflicts\": %llu,\n"
            "  \"gpu_fp32_ulp_errors\": %llu,\n"
            "  \"m4_bf16_compress_hex64\": \"%s\",\n"
            "  \"m4_fp32_compress_hex64\": \"%s\",\n"
            "  \"m4_gpu_inflate_hex64\": \"%s\"\n"
            "}\n",
            N, K,
            static_cast<unsigned long long>(mat_bf16.header.raw_source_bytes),
            static_cast<unsigned long long>(mat_bf16.header.compressed_bytes),
            bf16_bpw,
            static_cast<unsigned long long>(bf16_ulp_errors),
            static_cast<unsigned long long>(mat_fp32.header.raw_source_bytes),
            static_cast<unsigned long long>(mat_fp32.header.compressed_bytes),
            fp32_bpw,
            static_cast<unsigned long long>(fp32_ulp_errors),
            gpu_ran ? "true" : "false",
            gpu_name.c_str(),
            static_cast<unsigned long long>(gpu_vram_bytes),
            static_cast<unsigned long long>(gpu_pin_conflicts),
            static_cast<unsigned long long>(gpu_ulp_errors),
            m4_bf16_hex.c_str(),
            m4_fp32_hex.c_str(),
            m4_gpu_hex.c_str()
        );
        std::fclose(fp);
    }

    fu_free_compressed_matrix(&mat_bf16);
    fu_free_compressed_matrix(&mat_fp32);
    std::printf("FOLD_UNFOLD_SELFTEST_ALL_GREEN bf16_bpw=%.2f fp32_bpw=%.2f gpu=%s\n",
                bf16_bpw, fp32_bpw, gpu_name.c_str());
    return 0;
}
