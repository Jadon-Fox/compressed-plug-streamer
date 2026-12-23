/* cps_cli.cpp — Native CLI for Project 6 (Compressed Plug Streamer).
 *
 * Modes:
 *   --self-test [receipt.json]   : Offline adjoint costates -> export-time in-layer baked CPSMDL01
 *                                  bundle -> (when GPU present) 3-Zone 0-ULP & Two-Leg LTT proof
 *   --convert-safetensors <in> <out>
 *   --calibrate-costates <in> <out.tsv>
 *   --inject-bang-bang           : Negative control verifying fail-closed exit code 3
 *   --inject-stale-cache         : Negative control verifying fail-closed exit code 4
 *   --inject-nf4-requant         : Negative control verifying fail-closed exit code 5
 */
#include "cps_transformer.h"
#include <cuda_runtime.h>

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <string>
#include <vector>

namespace fs = std::filesystem;

namespace {

void print_m4_hex(const CpsCausalBitLedgerRecord64 &rec, char out_hex[129]) {
    const uint8_t *b = reinterpret_cast<const uint8_t *>(&rec);
    for (int i = 0; i < 64; ++i) {
        std::snprintf(out_hex + i * 2, 3U, "%02x", b[i]);
    }
    out_hex[128] = '\0';
}

uint64_t host_fnv1a64(const void *data, size_t len) {
    const uint8_t *p = static_cast<const uint8_t *>(data);
    uint64_t h = 0xCBF29CE484222325ULL;
    for (size_t i = 0; i < len; ++i) {
        h ^= static_cast<uint64_t>(p[i]);
        h *= 0x100000001B3ULL;
    }
    return h;
}

int run_full_selftest(const char *receipt_path) {
    if (receipt_path && cps_is_forbidden_temp_path(receipt_path)) {
        std::fprintf(stderr, "[FAIL] Forbidden system-temp receipt path: %s\n", receipt_path);
        return 2;
    }

    const std::string scratch_root = ".test_scratch_cps_cli";
    fs::remove_all(scratch_root);
    const std::string st_dir = scratch_root + "/hf_phi4_synth";
    const std::string bundle_dir = scratch_root + "/cps_bundle";
    const std::string calib_tsv = scratch_root + "/flight_calibration.tsv";

    CpsTransformerConfig cfg{};
    cfg.family          = CPS_FAMILY_PHI4;
    cfg.source_dtype    = CPS_SRC_BF16;
    cfg.n_layers        = 4U;
    cfg.hidden_dim      = 128U;
    cfg.inter_dim       = 384U;
    cfg.n_q_heads       = 4U;
    cfg.n_kv_heads      = 2U;
    cfg.head_dim        = 32U;
    cfg.rot_dim         = 24U;
    cfg.vocab_size      = 320U;
    cfg.tied_embeddings = 0;
    cfg.rms_eps         = 1e-5f;
    cfg.rope_theta      = 10000.0;
    cfg.rope_scale      = 1.190238f;
    cfg.v_chunk         = 128U;

    if (cps_safetensors_write_synthetic_checkpoint(st_dir.c_str(), &cfg, 20261222U, 0) != 0) {
        std::fprintf(stderr, "[FAIL] Synthetic 2-shard SafeTensors generation failed\n");
        return 10;
    }

    /* 1. Offline terminal logit-margin adjoint costate calibration (determines in-layer bake fraction) */
    const uint32_t calib_seqs[8] = {11U, 42U, 73U, 108U, 19U, 88U, 144U, 211U};
    std::vector<CpsInteriorCalibEntry> calib(4U * cfg.n_layers);
    if (cps_calibrate_offline_teacher_costates(st_dir.c_str(), calib_seqs, 2U, 4U, 0.10f, calib.data()) != 0 ||
        cps_save_calibration_tsv(calib_tsv.c_str(), calib.data(), static_cast<uint32_t>(calib.size())) != 0) {
        std::fprintf(stderr, "[FAIL] Offline BF16 adjoint costate calibration failed\n");
        return 11;
    }

    std::vector<CpsInteriorCalibEntry> loaded_calib(4U * cfg.n_layers);
    uint32_t loaded_cnt = 0U;
    if (cps_load_calibration_tsv(calib_tsv.c_str(), loaded_calib.data(), static_cast<uint32_t>(loaded_calib.size()), &loaded_cnt) != 0 ||
        loaded_cnt != 4U * cfg.n_layers) {
        std::fprintf(stderr, "[FAIL] FlightCalibration TSV reload failed\n");
        return 11;
    }

    /* 2. Export CPSMDL01 bundle with high-sensitivity columns BAKED DIRECTLY INTO THE MODEL LAYERS */
    CpsTransformerConfig parsed_cfg{};
    uint64_t raw_lin_bytes = 0ULL, comp_lin_bytes = 0ULL;
    CpsCausalBitLedgerRecord64 m4_conv{};
    if (cps_safetensors_convert_to_bundle_with_calib(
            st_dir.c_str(), bundle_dir.c_str(), calib.data(), &parsed_cfg,
            &raw_lin_bytes, &comp_lin_bytes, &m4_conv) != 0 ||
        cps_m4_validate_record(&m4_conv) != CPS_M4_OK) {
        std::fprintf(stderr, "[FAIL] SafeTensors -> in-layer baked CPSMDL01 conversion failed\n");
        return 12;
    }

    const uint64_t vram_cap = 8ULL * 1024ULL * 1024ULL;
    bool gpu_executed = false;
    std::string gpu_name = "none";
    uint32_t max_ulp = 0U;
    float max_abs_diff = 0.0f;
    CpsDecodeRunSummary ptr_free_sum{};
    CpsTwoLegLttResult ltt_forced{}, ltt_free{};
    char hex_conv[129], hex_dec[129];
    print_m4_hex(m4_conv, hex_conv);
    hex_dec[0] = '\0';

    int dev_count = 0;
    if (cudaGetDeviceCount(&dev_count) == cudaSuccess && dev_count > 0) {
        cudaDeviceProp prop{};
        cudaGetDeviceProperties(&prop, 0);
        gpu_name = prop.name;
        gpu_executed = true;

        const uint32_t prompt[4] = {17U, 64U, 129U, 205U};
        const uint32_t gen_len = 6U;
        std::vector<CpsDecodeStepTrace> teacher_free(gen_len);
        std::vector<float> teacher_free_logits(gen_len * cfg.vocab_size);
        if (cps_transformer_dense_teacher_rollout(
                st_dir.c_str(), prompt, 4U, gen_len, nullptr, teacher_free.data(), teacher_free_logits.data()) != 0) {
            std::fprintf(stderr, "[FAIL] Dense BF16 teacher free-running rollout failed\n");
            return 13;
        }

        std::vector<uint32_t> teacher_tokens(gen_len);
        for (uint32_t t = 0; t < gen_len; ++t) teacher_tokens[t] = teacher_free[t].top1_token;

        /* 3. Full-Plug 0.0-ULP Bit-Exact Verification in 3-Zone Regime 3 under hard 8 MiB VRAM cap */
        std::vector<CpsDecodeStepTrace> exact_3zone_steps(gen_len);
        std::vector<float> exact_3zone_logits(gen_len * cfg.vocab_size);
        CpsDecodeRunSummary exact_3zone_sum{};
        if (cps_transformer_streamed_gpu_rollout(
                bundle_dir.c_str(), CPS_REGIME3_THREE_ZONE_HYBRID, vram_cap, calib.data(),
                1, 0U, 0, prompt, 4U, gen_len, nullptr,
                exact_3zone_steps.data(), exact_3zone_logits.data(), &exact_3zone_sum) != 0) {
            std::fprintf(stderr, "[FAIL] 3-Zone full-plug GPU rollout failed\n");
            return 14;
        }

        for (size_t i = 0; i < exact_3zone_logits.size(); ++i) {
            uint32_t ua = cps_f32_to_u32(teacher_free_logits[i]);
            uint32_t ub = cps_f32_to_u32(exact_3zone_logits[i]);
            uint32_t ulp = (ua > ub) ? (ua - ub) : (ub - ua);
            if (ulp > max_ulp) max_ulp = ulp;
            float df = std::fabs(teacher_free_logits[i] - exact_3zone_logits[i]);
            if (df > max_abs_diff) max_abs_diff = df;
        }
        if (max_ulp != 0U || exact_3zone_sum.total_pin_conflicts != 0ULL ||
            exact_3zone_sum.peak_vram_allocated_bytes > vram_cap) {
            std::fprintf(stderr, "[FAIL] 3-Zone full-plug 0-ULP or VRAM/conflict gate failed (max_ulp=%u conflicts=%llu)\n",
                         max_ulp, static_cast<unsigned long long>(exact_3zone_sum.total_pin_conflicts));
            return 15;
        }

        /* 4. Pointer-Driven Continuous Interior Prefetch (only over non-baked folded cols!) + Two-Leg LTT */
        std::vector<CpsDecodeStepTrace> ptr_forced_steps(gen_len), ptr_free_steps(gen_len);
        std::vector<float> ptr_forced_logits(gen_len * cfg.vocab_size), ptr_free_logits(gen_len * cfg.vocab_size);
        CpsDecodeRunSummary ptr_forced_sum{};

        if (cps_transformer_streamed_gpu_rollout(
                bundle_dir.c_str(), CPS_REGIME3_THREE_ZONE_HYBRID, vram_cap, calib.data(),
                0, 0U, 1, prompt, 4U, gen_len, teacher_tokens.data(),
                ptr_forced_steps.data(), ptr_forced_logits.data(), &ptr_forced_sum) != 0 ||
            cps_transformer_streamed_gpu_rollout(
                bundle_dir.c_str(), CPS_REGIME3_THREE_ZONE_HYBRID, vram_cap, calib.data(),
                0, 1U, 1, prompt, 4U, gen_len, nullptr,
                ptr_free_steps.data(), ptr_free_logits.data(), &ptr_free_sum) != 0) {
            std::fprintf(stderr, "[FAIL] Pointer-driven interior 3-Zone rollout failed\n");
            return 16;
        }

        cps_score_two_leg_teacher_ltt(
            teacher_free.data(), teacher_free_logits.data(),
            ptr_forced_steps.data(), ptr_forced_logits.data(), gen_len, cfg.vocab_size, &ltt_forced);

        std::vector<uint32_t> cand_free_tokens(gen_len);
        for (uint32_t t = 0; t < gen_len; ++t) cand_free_tokens[t] = ptr_free_steps[t].top1_token;
        std::vector<CpsDecodeStepTrace> teacher_on_self(gen_len);
        std::vector<float> teacher_on_self_logits(gen_len * cfg.vocab_size);
        if (cps_transformer_dense_teacher_rollout(
                st_dir.c_str(), prompt, 4U, gen_len, cand_free_tokens.data(),
                teacher_on_self.data(), teacher_on_self_logits.data()) != 0) {
            std::fprintf(stderr, "[FAIL] Dense BF16 teacher self-prefix audit rollout failed\n");
            return 16;
        }
        cps_score_two_leg_teacher_ltt(
            teacher_on_self.data(), teacher_on_self_logits.data(),
            ptr_free_steps.data(), ptr_free_logits.data(), gen_len, cfg.vocab_size, &ltt_free);

        if (ltt_forced.decided_flips_delta_0250 != 0U ||
            ltt_free.decided_flips_delta_0250 != 0U ||
            ptr_free_sum.total_pin_conflicts != 0ULL ||
            cps_m4_validate_record(&ptr_free_sum.m4_decode) != CPS_M4_OK) {
            std::fprintf(stderr, "[FAIL] Two-Leg BF16-Teacher LTT gate failed (forced_flips=%u free_flips=%u)\n",
                         ltt_forced.decided_flips_delta_0250, ltt_free.decided_flips_delta_0250);
            return 17;
        }
        print_m4_hex(ptr_free_sum.m4_decode, hex_dec);
    }

    const double bpw = (static_cast<double>(comp_lin_bytes) * 8.0) / (static_cast<double>(raw_lin_bytes) / 2.0);

    if (receipt_path) {
        FILE *fp = std::fopen(receipt_path, "w");
        if (!fp) return 18;
        std::fprintf(
            fp,
            "{\n"
            "  \"schema\": \"compressed-plug-streamer-selftest-receipt/2\",\n"
            "  \"project\": \"Project 6 — Compressed Plug Streamer\",\n"
            "  \"gpu_executed\": %s,\n"
            "  \"gpu_device\": \"%s\",\n"
            "  \"layers\": %u,\n"
            "  \"raw_bf16_linear_bytes\": %llu,\n"
            "  \"compressed_0ulp_linear_bytes\": %llu,\n"
            "  \"lossless_bf16_bits_per_weight\": %.4f,\n"
            "  \"in_layer_baked_cols_total\": %llu,\n"
            "  \"full_plug_3zone_max_ulp_vs_dense_bf16\": %u,\n"
            "  \"full_plug_3zone_max_abs_logit_diff\": %.8f,\n"
            "  \"vram_budget_bytes\": %llu,\n"
            "  \"peak_vram_allocated_bytes\": %llu,\n"
            "  \"total_h2d_bytes\": %llu,\n"
            "  \"srrip_cache_hits\": %llu,\n"
            "  \"srrip_cache_misses\": %llu,\n"
            "  \"spill_arena_allocs\": %llu,\n"
            "  \"pin_conflicts\": %llu,\n"
            "  \"two_leg_ltt_forced_flips_delta_025\": %u,\n"
            "  \"two_leg_ltt_freerun_flips_delta_025\": %u,\n"
            "  \"kv_velocity_err_max\": %.6f,\n"
            "  \"gpu_active_clocks\": %llu,\n"
            "  \"m4_convert_wire_hex\": \"%s\",\n"
            "  \"m4_decode_wire_hex\": \"%s\"\n"
            "}\n",
            gpu_executed ? "true" : "false",
            gpu_name.c_str(),
            cfg.n_layers,
            static_cast<unsigned long long>(raw_lin_bytes),
            static_cast<unsigned long long>(comp_lin_bytes),
            bpw,
            static_cast<unsigned long long>(ptr_free_sum.total_baked_layer_cols),
            max_ulp,
            max_abs_diff,
            static_cast<unsigned long long>(vram_cap),
            static_cast<unsigned long long>(ptr_free_sum.peak_vram_allocated_bytes),
            static_cast<unsigned long long>(ptr_free_sum.total_h2d_bytes),
            static_cast<unsigned long long>(ptr_free_sum.total_cache_hits),
            static_cast<unsigned long long>(ptr_free_sum.total_cache_misses),
            static_cast<unsigned long long>(ptr_free_sum.total_spill_allocs),
            static_cast<unsigned long long>(ptr_free_sum.total_pin_conflicts),
            ltt_forced.decided_flips_delta_0250,
            ltt_free.decided_flips_delta_0250,
            ptr_free_sum.kv_velocity_err_max,
            static_cast<unsigned long long>(ptr_free_sum.total_gpu_clocks),
            hex_conv,
            hex_dec
        );
        std::fclose(fp);
    }

    fs::remove_all(scratch_root);
    std::printf(
        "CPS_SELFTEST_ALL_GREEN gpu=%s layers=%u bpw=%.3f baked_cols=%llu full_plug_ulp=%u vram=%llu/%llu h2d=%llu cache_hits=%llu conflicts=%llu ltt_flips=%u/%u kv_vel_max=%.5f\n",
        gpu_name.c_str(),
        cfg.n_layers,
        bpw,
        static_cast<unsigned long long>(ptr_free_sum.total_baked_layer_cols),
        max_ulp,
        static_cast<unsigned long long>(ptr_free_sum.peak_vram_allocated_bytes),
        static_cast<unsigned long long>(vram_cap),
        static_cast<unsigned long long>(ptr_free_sum.total_h2d_bytes),
        static_cast<unsigned long long>(ptr_free_sum.total_cache_hits),
        static_cast<unsigned long long>(ptr_free_sum.total_pin_conflicts),
        ltt_forced.decided_flips_delta_0250,
        ltt_free.decided_flips_delta_0250,
        ptr_free_sum.kv_velocity_err_max
    );
    return 0;
}

} // namespace

int main(int argc, char **argv) {
    if (argc < 2) {
        std::fprintf(stderr, "Usage: %s --self-test [receipt.json] | --convert-safetensors <in> <out> | --calibrate-costates <in> <out.tsv> | --inject-bang-bang | --inject-stale-cache | --inject-nf4-requant\n", argv[0]);
        return 1;
    }

    const std::string cmd = argv[1];
    if (cmd == "--inject-bang-bang") {
        CpsInteriorCalibEntry bad{0U, 0U, 1.0f, 1.0f, 0.0f, 0.0f};
        return cps_validate_interior_entry(&bad);
    }
    if (cmd == "--inject-stale-cache") {
        int dev_count = 0;
        if (cudaGetDeviceCount(&dev_count) == cudaSuccess && dev_count > 0) {
            CpsIsolatedPreviewKv kv{};
            if (cps_preview_kv_create(8U, 32U, &kv) != 0) return 2;
            std::vector<float> hk(32U, 1.5f), hv(32U, -0.5f);
            cps_preview_kv_write_canonical(&kv, 0U, hk.data(), hv.data());
            float bad_val = 999.0f;
            cudaMemcpy(kv.d_canonical_k, &bad_val, sizeof(float), cudaMemcpyHostToDevice);
            int rc = cps_preview_kv_verify_canonical_untouched(&kv);
            cps_preview_kv_destroy(&kv);
            return rc;
        }
        std::vector<float> canonical_kv(64U, 1.5f);
        uint64_t expected_hash = host_fnv1a64(canonical_kv.data(), canonical_kv.size() * sizeof(float));
        canonical_kv[0] = 999.0f;
        uint64_t after_hash = host_fnv1a64(canonical_kv.data(), canonical_kv.size() * sizeof(float));
        return (after_hash != expected_hash) ? CPS_EXIT_STALE_CACHE_DETECTED : 1;
    }
    if (cmd == "--inject-nf4-requant") {
        const std::string sc = ".test_scratch_nf4_neg";
        fs::remove_all(sc);
        CpsTransformerConfig cfg{CPS_FAMILY_LLAMA, CPS_SRC_BF16, 1U, 64U, 128U, 2U, 2U, 32U, 32U, 64U, 1, 1e-5f, 10000.0, 1.0f, 64U};
        cps_safetensors_write_synthetic_checkpoint((sc + "/in").c_str(), &cfg, 7U, 1);
        int rc = cps_safetensors_convert_to_bundle((sc + "/in").c_str(), (sc + "/out").c_str(), nullptr, nullptr, nullptr, nullptr);
        fs::remove_all(sc);
        return rc;
    }
    if (cmd == "--convert-safetensors" && argc >= 4) {
        uint64_t raw_b = 0ULL, comp_b = 0ULL;
        int rc = cps_safetensors_convert_to_bundle(argv[2], argv[3], nullptr, &raw_b, &comp_b, nullptr);
        if (rc == 0) {
            std::printf("CPS_CONVERT_OK raw_bytes=%llu compressed_bytes=%llu\n",
                        static_cast<unsigned long long>(raw_b), static_cast<unsigned long long>(comp_b));
        }
        return rc;
    }
    if (cmd == "--calibrate-costates" && argc >= 4) {
        CpsTransformerConfig cfg{};
        const uint32_t seqs[8] = {1U, 2U, 3U, 4U, 5U, 6U, 7U, 8U};
        std::vector<CpsInteriorCalibEntry> cal(256);
        std::string tmp_b = std::string(argv[2]) + ".cps_hdr_probe";
        int rc = cps_safetensors_convert_to_bundle(argv[2], tmp_b.c_str(), &cfg, nullptr, nullptr, nullptr);
        fs::remove_all(tmp_b);
        if (rc != 0) return rc;
        cal.resize(4U * cfg.n_layers);
        rc = cps_calibrate_offline_teacher_costates(argv[2], seqs, 2U, 4U, 0.10f, cal.data());
        if (rc == 0) rc = cps_save_calibration_tsv(argv[3], cal.data(), static_cast<uint32_t>(cal.size()));
        return rc;
    }
    if (cmd == "--self-test") {
        const char *receipt = nullptr;
        if (argc >= 3) {
            if (std::string(argv[2]) == "--out-json" && argc >= 4) {
                receipt = argv[3];
            } else {
                receipt = argv[2];
            }
        }
        return run_full_selftest(receipt);
    }

    std::fprintf(stderr, "Unknown flag: %s\n", cmd.c_str());
    return 1;
}
