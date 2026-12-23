/* cps_safetensors.cpp — Pure C++20 Multi-Shard SafeTensors Parser, NF4 HARD_BLOCK & Bundle Converter.
 *
 * Zero Python on conversion/validation/runtime paths (Rule 05).
 * Parses Hugging Face config.json + single-shard (model.safetensors) or multi-shard
 * (model.safetensors.index.json + model-00001-of-NNNNN.safetensors) dense BF16 / F16 / F32
 * checkpoints across llama, phi4, qwen2/qwen3, and gemma4 text architectures, rejects
 * pre-quantized NF4 / bitsandbytes checkpoints fail-closed (exit code 5), and emits a
 * deterministic CPSMDL01 compressed model bundle directory.
 */
#include "cps_transformer.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <map>
#include <sstream>
#include <string>
#include <vector>

namespace fs = std::filesystem;

namespace {

struct StTensorMeta {
    std::string           shard_path;
    std::string           dtype;
    std::vector<uint64_t> shape;
    uint64_t              data_offset_begin;
    uint64_t              data_offset_end;
    uint64_t              header_data_base;
};

void skip_ws(const std::string &s, size_t &i) {
    while (i < s.size() && (s[i] == ' ' || s[i] == '\t' || s[i] == '\r' || s[i] == '\n')) {
        ++i;
    }
}

bool parse_json_str(const std::string &s, size_t &i, std::string &out) {
    skip_ws(s, i);
    if (i >= s.size() || s[i] != '"') return false;
    ++i;
    out.clear();
    while (i < s.size() && s[i] != '"') {
        if (s[i] == '\\' && i + 1U < s.size()) {
            ++i;
        }
        out.push_back(s[i++]);
    }
    if (i >= s.size() || s[i] != '"') return false;
    ++i;
    return true;
}

bool parse_json_u64(const std::string &s, size_t &i, uint64_t &out) {
    skip_ws(s, i);
    if (i >= s.size() || s[i] < '0' || s[i] > '9') return false;
    uint64_t v = 0ULL;
    while (i < s.size() && s[i] >= '0' && s[i] <= '9') {
        v = v * 10ULL + static_cast<uint64_t>(s[i] - '0');
        ++i;
    }
    out = v;
    return true;
}

void skip_json_val(const std::string &s, size_t &i) {
    skip_ws(s, i);
    if (i >= s.size()) return;
    if (s[i] == '"') {
        std::string dummy;
        parse_json_str(s, i, dummy);
        return;
    }
    int depth = 0;
    while (i < s.size()) {
        char c = s[i];
        if (c == '"') {
            std::string dummy;
            parse_json_str(s, i, dummy);
            if (depth == 0) return;
            continue;
        }
        if (c == '{' || c == '[') {
            ++depth;
        } else if (c == '}' || c == ']') {
            if (depth == 0) return;
            --depth;
            if (depth == 0) {
                ++i;
                return;
            }
        } else if (c == ',' && depth == 0) {
            return;
        }
        ++i;
    }
}

bool is_nf4_contaminated_name_or_dtype(const std::string &tname, const std::string &dtype) {
    if (tname.find(".absmax") != std::string::npos ||
        tname.find(".quant_state") != std::string::npos ||
        tname.find(".quant_map") != std::string::npos ||
        tname.find("bitsandbytes__nf4") != std::string::npos ||
        tname.find("nf4") != std::string::npos) {
        return true;
    }
    if ((dtype == "U8" || dtype == "I8") && tname.find(".weight") != std::string::npos) {
        return true;
    }
    return false;
}

int parse_safetensors_shard(const std::string &shard_path, std::map<std::string, StTensorMeta> &registry) {
    FILE *fp = std::fopen(shard_path.c_str(), "rb");
    if (!fp) return -2;
    uint8_t h8[8] = {0};
    if (std::fread(h8, 1U, 8U, fp) != 8U) {
        std::fclose(fp);
        return -3;
    }
    uint64_t hlen = 0ULL;
    for (int k = 0; k < 8; ++k) {
        hlen |= (static_cast<uint64_t>(h8[k]) << (8 * k));
    }
    if (hlen == 0ULL || hlen > (64ULL << 20U)) {
        std::fclose(fp);
        return -3;
    }
    std::string hdr(hlen, '\0');
    if (std::fread(hdr.data(), 1U, hlen, fp) != hlen) {
        std::fclose(fp);
        return -3;
    }
    std::fclose(fp);

    size_t i = 0U;
    skip_ws(hdr, i);
    if (i >= hdr.size() || hdr[i] != '{') return -4;
    ++i;
    while (i < hdr.size()) {
        skip_ws(hdr, i);
        if (i >= hdr.size() || hdr[i] == '}') break;
        std::string key;
        if (!parse_json_str(hdr, i, key)) return -4;
        skip_ws(hdr, i);
        if (i >= hdr.size() || hdr[i] != ':') return -4;
        ++i;
        if (key == "__metadata__") {
            size_t mstart = i;
            skip_json_val(hdr, i);
            std::string meta_sub = hdr.substr(mstart, i - mstart);
            if (meta_sub.find("nf4") != std::string::npos || meta_sub.find("NF4") != std::string::npos) {
                return CPS_EXIT_NF4_REQUANT_BLOCKED;
            }
        } else {
            StTensorMeta tm;
            tm.shard_path = shard_path;
            tm.data_offset_begin = 0ULL;
            tm.data_offset_end = 0ULL;
            tm.header_data_base = 8ULL + hlen;

            skip_ws(hdr, i);
            if (i >= hdr.size() || hdr[i] != '{') return -4;
            ++i;
            while (i < hdr.size()) {
                skip_ws(hdr, i);
                if (i >= hdr.size() || hdr[i] == '}') {
                    ++i;
                    break;
                }
                std::string fk;
                if (!parse_json_str(hdr, i, fk)) return -4;
                skip_ws(hdr, i);
                if (i >= hdr.size() || hdr[i] != ':') return -4;
                ++i;
                if (fk == "dtype") {
                    if (!parse_json_str(hdr, i, tm.dtype)) return -4;
                } else if (fk == "shape") {
                    skip_ws(hdr, i);
                    if (i >= hdr.size() || hdr[i] != '[') return -4;
                    ++i;
                    while (i < hdr.size()) {
                        skip_ws(hdr, i);
                        if (hdr[i] == ']') { ++i; break; }
                        uint64_t d = 0ULL;
                        if (!parse_json_u64(hdr, i, d)) return -4;
                        tm.shape.push_back(d);
                        skip_ws(hdr, i);
                        if (i < hdr.size() && hdr[i] == ',') ++i;
                    }
                } else if (fk == "data_offsets") {
                    skip_ws(hdr, i);
                    if (i >= hdr.size() || hdr[i] != '[') return -4;
                    ++i;
                    if (!parse_json_u64(hdr, i, tm.data_offset_begin)) return -4;
                    skip_ws(hdr, i);
                    if (i >= hdr.size() || hdr[i] != ',') return -4;
                    ++i;
                    if (!parse_json_u64(hdr, i, tm.data_offset_end)) return -4;
                    skip_ws(hdr, i);
                    if (i >= hdr.size() || hdr[i] != ']') return -4;
                    ++i;
                } else {
                    skip_json_val(hdr, i);
                }
                skip_ws(hdr, i);
                if (i < hdr.size() && hdr[i] == ',') ++i;
            }
            if (is_nf4_contaminated_name_or_dtype(key, tm.dtype)) {
                return CPS_EXIT_NF4_REQUANT_BLOCKED;
            }
            registry[key] = tm;
        }
        skip_ws(hdr, i);
        if (i < hdr.size() && hdr[i] == ',') ++i;
    }
    return 0;
}

int load_all_safetensors_shards(const std::string &dir, std::map<std::string, StTensorMeta> &registry) {
    registry.clear();
    const std::string idx_path = dir + "/model.safetensors.index.json";
    if (fs::exists(idx_path)) {
        std::ifstream ifs(idx_path);
        std::string txt((std::istreambuf_iterator<char>(ifs)), std::istreambuf_iterator<char>());
        if (txt.find("bitsandbytes") != std::string::npos || txt.find("\"nf4\"") != std::string::npos) {
            return CPS_EXIT_NF4_REQUANT_BLOCKED;
        }
        size_t pos = txt.find("\"weight_map\"");
        if (pos == std::string::npos) return -4;
        pos = txt.find('{', pos);
        if (pos == std::string::npos) return -4;
        ++pos;
        std::map<std::string, bool> loaded_files;
        while (pos < txt.size()) {
            skip_ws(txt, pos);
            if (pos >= txt.size() || txt[pos] == '}') break;
            std::string tname, fname;
            if (!parse_json_str(txt, pos, tname)) return -4;
            skip_ws(txt, pos);
            if (pos >= txt.size() || txt[pos] != ':') return -4;
            ++pos;
            if (!parse_json_str(txt, pos, fname)) return -4;
            if (!loaded_files[fname]) {
                int rc = parse_safetensors_shard(dir + "/" + fname, registry);
                if (rc != 0) return rc;
                loaded_files[fname] = true;
            }
            skip_ws(txt, pos);
            if (pos < txt.size() && txt[pos] == ',') ++pos;
        }
        return registry.empty() ? -4 : 0;
    }

    const std::string single = dir + "/model.safetensors";
    if (fs::exists(single)) {
        return parse_safetensors_shard(single, registry);
    }
    return -2;
}

float fp16_bits_to_f32(uint16_t h) {
    const uint32_t sign = static_cast<uint32_t>(h & 0x8000U) << 16U;
    uint32_t exp = (h >> 10U) & 0x1FU;
    uint32_t man = h & 0x03FFU;
    if (exp == 0U) {
        if (man == 0U) return cps_u32_to_f32(sign);
        while ((man & 0x0400U) == 0U) {
            man <<= 1U;
            --exp;
        }
        ++exp;
        man &= ~0x0400U;
        return cps_u32_to_f32(sign | ((exp + 112U) << 23U) | (man << 13U));
    }
    if (exp == 31U) {
        return cps_u32_to_f32(sign | 0x7F800000U | (man << 13U));
    }
    return cps_u32_to_f32(sign | ((exp + 112U) << 23U) | (man << 13U));
}

int read_st_tensor_as_f32(const StTensorMeta &tm, std::vector<float> &out_f32) {
    uint64_t numel = 1ULL;
    for (uint64_t d : tm.shape) numel *= d;
    const uint64_t nbytes = tm.data_offset_end - tm.data_offset_begin;
    FILE *fp = std::fopen(tm.shard_path.c_str(), "rb");
    if (!fp) return -2;
    if (std::fseek(fp, static_cast<long>(tm.header_data_base + tm.data_offset_begin), SEEK_SET) != 0) {
        std::fclose(fp);
        return -3;
    }
    std::vector<uint8_t> raw(nbytes);
    if (std::fread(raw.data(), 1U, nbytes, fp) != nbytes) {
        std::fclose(fp);
        return -3;
    }
    std::fclose(fp);

    out_f32.resize(numel);
    if (tm.dtype == "F32") {
        if (nbytes != numel * 4ULL) return -4;
        std::memcpy(out_f32.data(), raw.data(), nbytes);
    } else if (tm.dtype == "BF16") {
        if (nbytes != numel * 2ULL) return -4;
        const uint16_t *p16 = reinterpret_cast<const uint16_t *>(raw.data());
        for (size_t i = 0; i < numel; ++i) out_f32[i] = cps_bf16_to_f32(p16[i]);
    } else if (tm.dtype == "F16") {
        if (nbytes != numel * 2ULL) return -4;
        const uint16_t *p16 = reinterpret_cast<const uint16_t *>(raw.data());
        for (size_t i = 0; i < numel; ++i) out_f32[i] = fp16_bits_to_f32(p16[i]);
    } else {
        return CPS_EXIT_NF4_REQUANT_BLOCKED;
    }
    return 0;
}

int json_find_int(const std::string &txt, const char *key, int def_v) {
    std::string pat = std::string("\"") + key + "\"";
    size_t p = txt.find(pat);
    if (p == std::string::npos) return def_v;
    p = txt.find(':', p + pat.size());
    if (p == std::string::npos) return def_v;
    ++p;
    skip_ws(txt, p);
    return std::atoi(txt.c_str() + p);
}

double json_find_double(const std::string &txt, const char *key, double def_v) {
    std::string pat = std::string("\"") + key + "\"";
    size_t p = txt.find(pat);
    if (p == std::string::npos) return def_v;
    p = txt.find(':', p + pat.size());
    if (p == std::string::npos) return def_v;
    ++p;
    skip_ws(txt, p);
    return std::atof(txt.c_str() + p);
}

int json_find_bool(const std::string &txt, const char *key, int def_v) {
    std::string pat = std::string("\"") + key + "\"";
    size_t p = txt.find(pat);
    if (p == std::string::npos) return def_v;
    p = txt.find(':', p + pat.size());
    if (p == std::string::npos) return def_v;
    ++p;
    skip_ws(txt, p);
    if (txt.compare(p, 4U, "true") == 0) return 1;
    if (txt.compare(p, 5U, "false") == 0) return 0;
    return def_v;
}

int parse_transformer_config_json(
    const std::string &dir,
    const std::map<std::string, StTensorMeta> &reg,
    CpsTransformerConfig *cfg
) {
    std::ifstream ifs(dir + "/config.json");
    if (!ifs.good()) return -2;
    std::string txt((std::istreambuf_iterator<char>(ifs)), std::istreambuf_iterator<char>());
    if (txt.find("\"nf4\"") != std::string::npos || txt.find("bitsandbytes") != std::string::npos) {
        return CPS_EXIT_NF4_REQUANT_BLOCKED;
    }

    std::memset(cfg, 0, sizeof(*cfg));
    if (txt.find("phi") != std::string::npos || txt.find("Phi") != std::string::npos) cfg->family = CPS_FAMILY_PHI4;
    else if (txt.find("qwen") != std::string::npos || txt.find("Qwen") != std::string::npos) cfg->family = CPS_FAMILY_QWEN3;
    else if (txt.find("gemma") != std::string::npos || txt.find("Gemma") != std::string::npos) cfg->family = CPS_FAMILY_GEMMA4;
    else cfg->family = CPS_FAMILY_LLAMA;

    cfg->n_layers       = static_cast<uint32_t>(json_find_int(txt, "num_hidden_layers", 2));
    cfg->hidden_dim     = static_cast<uint32_t>(json_find_int(txt, "hidden_size", 128));
    cfg->inter_dim      = static_cast<uint32_t>(json_find_int(txt, "intermediate_size", 256));
    cfg->n_q_heads      = static_cast<uint32_t>(json_find_int(txt, "num_attention_heads", 4));
    cfg->n_kv_heads     = static_cast<uint32_t>(json_find_int(txt, "num_key_value_heads", static_cast<int>(cfg->n_q_heads)));
    cfg->head_dim       = static_cast<uint32_t>(json_find_int(txt, "head_dim", static_cast<int>(cfg->hidden_dim / cfg->n_q_heads)));
    double prf          = json_find_double(txt, "partial_rotary_factor", 1.0);
    cfg->rot_dim        = static_cast<uint32_t>(static_cast<double>(cfg->head_dim) * prf + 0.5);
    cfg->vocab_size     = static_cast<uint32_t>(json_find_int(txt, "vocab_size", 256));
    cfg->tied_embeddings= json_find_bool(txt, "tie_word_embeddings", 0);
    cfg->rms_eps        = static_cast<float>(json_find_double(txt, "rms_norm_eps", 1e-5));
    cfg->rope_theta     = json_find_double(txt, "rope_theta", 10000.0);
    cfg->rope_scale     = static_cast<float>(json_find_double(txt, "rope_scale", 1.0));
    if (txt.find("longrope") != std::string::npos && cfg->rope_scale == 1.0f) {
        double max_pos = json_find_double(txt, "max_position_embeddings", 131072.0);
        double orig_pos = json_find_double(txt, "original_max_position_embeddings", 4096.0);
        if (orig_pos > 1.0 && max_pos > orig_pos) {
            cfg->rope_scale = static_cast<float>(std::sqrt(1.0 + std::log(max_pos / orig_pos) / std::log(orig_pos)));
        }
    }
    cfg->v_chunk = (cfg->vocab_size > 128U) ? 128U : cfg->vocab_size;

    cfg->source_dtype = CPS_SRC_BF16;
    for (const auto &kv : reg) {
        if (kv.first.find("layers.0.") != std::string::npos && kv.second.dtype == "F32") {
            cfg->source_dtype = CPS_SRC_FP32;
            break;
        }
    }
    return 0;
}

bool write_raw_f32_file(const std::string &path, const std::vector<float> &vec) {
    FILE *fp = std::fopen(path.c_str(), "wb");
    if (!fp) return false;
    bool ok = (std::fwrite(vec.data(), sizeof(float), vec.size(), fp) == vec.size());
    std::fclose(fp);
    return ok;
}

struct PendingShardTensor {
    std::string           name;
    std::string           dtype;
    std::vector<uint64_t> shape;
    std::vector<uint8_t>  bytes;
};

int write_one_safetensors_shard(const std::string &path, const std::vector<PendingShardTensor> &tensors) {
    std::ostringstream hdr;
    hdr << "{";
    uint64_t off = 0ULL;
    for (size_t i = 0; i < tensors.size(); ++i) {
        if (i > 0U) hdr << ",";
        const auto &t = tensors[i];
        uint64_t end = off + t.bytes.size();
        hdr << "\"" << t.name << "\":{\"dtype\":\"" << t.dtype << "\",\"shape\":[";
        for (size_t d = 0; d < t.shape.size(); ++d) {
            if (d > 0U) hdr << ",";
            hdr << t.shape[d];
        }
        hdr << "],\"data_offsets\":[" << off << "," << end << "]}";
        off = end;
    }
    hdr << "}";
    std::string hstr = hdr.str();
    while ((hstr.size() % 8U) != 0U) hstr.push_back(' ');

    FILE *fp = std::fopen(path.c_str(), "wb");
    if (!fp) return -2;
    uint64_t hlen = hstr.size();
    uint8_t h8[8];
    for (int k = 0; k < 8; ++k) h8[k] = static_cast<uint8_t>((hlen >> (8 * k)) & 0xFFU);
    bool ok = (std::fwrite(h8, 1U, 8U, fp) == 8U) &&
              (std::fwrite(hstr.data(), 1U, hstr.size(), fp) == hstr.size());
    for (const auto &t : tensors) {
        ok = ok && (std::fwrite(t.bytes.data(), 1U, t.bytes.size(), fp) == t.bytes.size());
    }
    std::fclose(fp);
    return ok ? 0 : -3;
}

void make_synth_tensor_bytes(
    CpsSourceDtype dtype,
    uint64_t rows,
    uint64_t cols,
    uint32_t &lcg,
    float scale,
    bool norm_ones,
    std::string &out_dtype,
    std::vector<uint8_t> &out_bytes
) {
    const uint64_t n = rows * cols;
    if (dtype == CPS_SRC_FP32) {
        out_dtype = "F32";
        out_bytes.resize(n * 4ULL);
        float *dst = reinterpret_cast<float *>(out_bytes.data());
        for (uint64_t i = 0; i < n; ++i) {
            lcg = lcg * 1664525U + 1013904223U;
            float u = (static_cast<float>((lcg >> 8U) & 0xFFFFU) / 32768.0f) - 1.0f;
            dst[i] = norm_ones ? (0.85f + 0.30f * std::fabs(u)) : (u * scale);
        }
    } else {
        out_dtype = "BF16";
        out_bytes.resize(n * 2ULL);
        uint16_t *dst = reinterpret_cast<uint16_t *>(out_bytes.data());
        for (uint64_t i = 0; i < n; ++i) {
            lcg = lcg * 1664525U + 1013904223U;
            float u = (static_cast<float>((lcg >> 8U) & 0xFFFFU) / 32768.0f) - 1.0f;
            float val = norm_ones ? (0.85f + 0.30f * std::fabs(u)) : (u * scale);
            dst[i] = cps_f32_round_bf16_bits(val);
        }
    }
}

int find_or_concat_linear(
    const std::map<std::string, StTensorMeta> &reg,
    const std::string &prefix,
    CpsLinearRole role,
    std::vector<float> &out_f32,
    uint32_t &out_rows,
    uint32_t &out_cols
) {
    auto read_one = [&](const std::string &name, std::vector<float> &v, uint32_t &r, uint32_t &c) -> int {
        auto it = reg.find(name);
        if (it == reg.end()) return -404;
        if (it->second.shape.size() != 2U) return -4;
        r = static_cast<uint32_t>(it->second.shape[0]);
        c = static_cast<uint32_t>(it->second.shape[1]);
        return read_st_tensor_as_f32(it->second, v);
    };

    if (role == CPS_ROLE_ATTN_QKV) {
        int rc = read_one(prefix + "self_attn.qkv_proj.weight", out_f32, out_rows, out_cols);
        if (rc != -404) return rc;
        std::vector<float> q, k, v;
        uint32_t rq = 0, cq = 0, rk = 0, ck = 0, rv = 0, cv = 0;
        if (read_one(prefix + "self_attn.q_proj.weight", q, rq, cq) != 0 ||
            read_one(prefix + "self_attn.k_proj.weight", k, rk, ck) != 0 ||
            read_one(prefix + "self_attn.v_proj.weight", v, rv, cv) != 0 ||
            cq != ck || cq != cv) return -4;
        out_rows = rq + rk + rv;
        out_cols = cq;
        out_f32.clear();
        out_f32.insert(out_f32.end(), q.begin(), q.end());
        out_f32.insert(out_f32.end(), k.begin(), k.end());
        out_f32.insert(out_f32.end(), v.begin(), v.end());
        return 0;
    }
    if (role == CPS_ROLE_ATTN_O) {
        return read_one(prefix + "self_attn.o_proj.weight", out_f32, out_rows, out_cols);
    }
    if (role == CPS_ROLE_MLP_GU) {
        int rc = read_one(prefix + "mlp.gate_up_proj.weight", out_f32, out_rows, out_cols);
        if (rc != -404) return rc;
        std::vector<float> g, u;
        uint32_t rg = 0, cg = 0, ru = 0, cu = 0;
        if (read_one(prefix + "mlp.gate_proj.weight", g, rg, cg) != 0 ||
            read_one(prefix + "mlp.up_proj.weight", u, ru, cu) != 0 ||
            cg != cu) return -4;
        out_rows = rg + ru;
        out_cols = cg;
        out_f32.clear();
        out_f32.insert(out_f32.end(), g.begin(), g.end());
        out_f32.insert(out_f32.end(), u.begin(), u.end());
        return 0;
    }
    return read_one(prefix + "mlp.down_proj.weight", out_f32, out_rows, out_cols);
}

} // namespace

extern "C" {

int cps_safetensors_write_synthetic_checkpoint(
    const char                 *out_dir,
    const CpsTransformerConfig *cfg,
    uint32_t                    seed,
    int                         inject_nf4_contamination
) {
    if (!out_dir || !cfg || cps_is_forbidden_temp_path(out_dir)) return -1;
    fs::create_directories(out_dir);

    const char *arch_str = (cfg->family == CPS_FAMILY_PHI4) ? "Phi3ForCausalLM"
                         : (cfg->family == CPS_FAMILY_QWEN3) ? "Qwen3ForCausalLM"
                         : (cfg->family == CPS_FAMILY_GEMMA4) ? "Gemma4ForCausalLM"
                         : "LlamaForCausalLM";
    {
        std::ofstream ofs(std::string(out_dir) + "/config.json");
        ofs << "{\n"
            << "  \"architectures\": [\"" << arch_str << "\"],\n"
            << "  \"num_hidden_layers\": " << cfg->n_layers << ",\n"
            << "  \"hidden_size\": " << cfg->hidden_dim << ",\n"
            << "  \"intermediate_size\": " << cfg->inter_dim << ",\n"
            << "  \"num_attention_heads\": " << cfg->n_q_heads << ",\n"
            << "  \"num_key_value_heads\": " << cfg->n_kv_heads << ",\n"
            << "  \"head_dim\": " << cfg->head_dim << ",\n"
            << "  \"partial_rotary_factor\": " << (static_cast<double>(cfg->rot_dim) / static_cast<double>(cfg->head_dim)) << ",\n"
            << "  \"vocab_size\": " << cfg->vocab_size << ",\n"
            << "  \"tie_word_embeddings\": " << (cfg->tied_embeddings ? "true" : "false") << ",\n"
            << "  \"rms_norm_eps\": " << cfg->rms_eps << ",\n"
            << "  \"rope_theta\": " << cfg->rope_theta << ",\n"
            << "  \"rope_scale\": " << cfg->rope_scale << "\n"
            << "}\n";
    }

    uint32_t lcg = (seed != 0U) ? seed : 20261222U;
    std::vector<PendingShardTensor> shard1, shard2;
    const uint32_t qkv_rows = (cfg->n_q_heads + 2U * cfg->n_kv_heads) * cfg->head_dim;
    const float inv_h = 1.0f / std::sqrt(static_cast<float>(cfg->hidden_dim));
    const float inv_i = 1.0f / std::sqrt(static_cast<float>(cfg->inter_dim));

    auto add_tensor = [&](std::vector<PendingShardTensor> &sh, const std::string &name,
                          uint64_t r, uint64_t c, bool is_1d, float sc, bool norm_ones) {
        PendingShardTensor pt;
        pt.name = name;
        if (is_1d) pt.shape = {r};
        else pt.shape = {r, c};
        make_synth_tensor_bytes(cfg->source_dtype, r, is_1d ? 1ULL : c, lcg, sc, norm_ones, pt.dtype, pt.bytes);
        sh.push_back(std::move(pt));
    };

    add_tensor(shard1, "model.embed_tokens.weight", cfg->vocab_size, cfg->hidden_dim, false, 0.35f, false);
    if (inject_nf4_contamination) {
        PendingShardTensor bad;
        bad.name = "model.layers.0.self_attn.qkv_proj.weight.absmax";
        bad.dtype = "F32";
        bad.shape = {16};
        bad.bytes.resize(64, 0U);
        shard1.push_back(std::move(bad));
    }

    for (uint32_t lr = 0; lr < cfg->n_layers; ++lr) {
        auto &sh = (lr < (cfg->n_layers + 1U) / 2U) ? shard1 : shard2;
        std::string pfx = "model.layers." + std::to_string(lr) + ".";
        add_tensor(sh, pfx + "input_layernorm.weight", cfg->hidden_dim, 1, true, 1.0f, true);
        add_tensor(sh, pfx + "self_attn.qkv_proj.weight", qkv_rows, cfg->hidden_dim, false, inv_h, false);
        add_tensor(sh, pfx + "self_attn.o_proj.weight", cfg->hidden_dim, cfg->hidden_dim, false, inv_h, false);
        add_tensor(sh, pfx + "post_attention_layernorm.weight", cfg->hidden_dim, 1, true, 1.0f, true);
        add_tensor(sh, pfx + "mlp.gate_up_proj.weight", 2U * cfg->inter_dim, cfg->hidden_dim, false, inv_h, false);
        add_tensor(sh, pfx + "mlp.down_proj.weight", cfg->hidden_dim, cfg->inter_dim, false, inv_i, false);
    }

    add_tensor(shard2, "model.norm.weight", cfg->hidden_dim, 1, true, 1.0f, true);
    if (!cfg->tied_embeddings) {
        add_tensor(shard2, "lm_head.weight", cfg->vocab_size, cfg->hidden_dim, false, inv_h * 1.4f, false);
    }

    const std::string s1_name = "model-00001-of-00002.safetensors";
    const std::string s2_name = "model-00002-of-00002.safetensors";
    if (write_one_safetensors_shard(std::string(out_dir) + "/" + s1_name, shard1) != 0 ||
        write_one_safetensors_shard(std::string(out_dir) + "/" + s2_name, shard2) != 0) {
        return -3;
    }

    std::ofstream idx(std::string(out_dir) + "/model.safetensors.index.json");
    idx << "{\n  \"weight_map\": {\n";
    bool first = true;
    for (const auto &t : shard1) {
        if (!first) idx << ",\n";
        first = false;
        idx << "    \"" << t.name << "\": \"" << s1_name << "\"";
    }
    for (const auto &t : shard2) {
        if (!first) idx << ",\n";
        first = false;
        idx << "    \"" << t.name << "\": \"" << s2_name << "\"";
    }
    idx << "\n  }\n}\n";
    return 0;
}

int cps_safetensors_convert_to_bundle_with_calib(
    const char                  *safetensors_dir,
    const char                  *out_bundle_dir,
    const CpsInteriorCalibEntry *calib_4L,
    CpsTransformerConfig        *out_cfg,
    uint64_t                    *out_raw_linear_bytes,
    uint64_t                    *out_compressed_linear_bytes,
    CpsCausalBitLedgerRecord64  *out_m4
) {
    if (!safetensors_dir || !out_bundle_dir ||
        cps_is_forbidden_temp_path(safetensors_dir) ||
        cps_is_forbidden_temp_path(out_bundle_dir)) {
        return -1;
    }

    CpsM4BodyClock clk;
    cps_m4_body_clock_init(&clk);
    CpsM4ClockReading t0 = cps_m4_body_clock_read(&clk);

    std::map<std::string, StTensorMeta> reg;
    int rc = load_all_safetensors_shards(safetensors_dir, reg);
    if (rc != 0) {
        cps_m4_body_clock_close(&clk);
        return rc;
    }

    CpsTransformerConfig cfg;
    rc = parse_transformer_config_json(safetensors_dir, reg, &cfg);
    if (rc != 0) {
        cps_m4_body_clock_close(&clk);
        return rc;
    }

    fs::create_directories(out_bundle_dir);
    const std::string base_pfx = reg.count("model.language_model.layers.0.input_layernorm.weight")
        ? "model.language_model."
        : "model.";

    auto copy_uncompressed_tensor = [&](const std::string &st_name, const std::string &out_file) -> int {
        auto it = reg.find(st_name);
        if (it == reg.end()) return -4;
        std::vector<float> buf;
        int trc = read_st_tensor_as_f32(it->second, buf);
        if (trc != 0) return trc;
        return write_raw_f32_file(std::string(out_bundle_dir) + "/" + out_file, buf) ? 0 : -5;
    };

    rc = copy_uncompressed_tensor(base_pfx + "embed_tokens.weight", "embed_tokens.f32");
    if (rc != 0) { cps_m4_body_clock_close(&clk); return rc; }
    rc = copy_uncompressed_tensor(base_pfx + "norm.weight", "final_norm.f32");
    if (rc != 0) { cps_m4_body_clock_close(&clk); return rc; }
    if (!cfg.tied_embeddings && reg.count("lm_head.weight")) {
        rc = copy_uncompressed_tensor("lm_head.weight", "lm_head.f32");
        if (rc != 0) { cps_m4_body_clock_close(&clk); return rc; }
    } else {
        cfg.tied_embeddings = 1;
    }

    uint64_t total_raw = 0ULL;
    uint64_t total_comp = 0ULL;
    const char *role_names[4] = {"qkv", "o", "gu", "down"};

    for (uint32_t lr = 0; lr < cfg.n_layers; ++lr) {
        std::string lpfx = base_pfx + "layers." + std::to_string(lr) + ".";
        char nbuf[128];
        std::snprintf(nbuf, sizeof(nbuf), "layer_%03u_in_norm.f32", lr);
        if (copy_uncompressed_tensor(lpfx + "input_layernorm.weight", nbuf) != 0) {
            cps_m4_body_clock_close(&clk);
            return -5;
        }
        std::snprintf(nbuf, sizeof(nbuf), "layer_%03u_post_norm.f32", lr);
        if (copy_uncompressed_tensor(lpfx + "post_attention_layernorm.weight", nbuf) != 0) {
            cps_m4_body_clock_close(&clk);
            return -5;
        }

        for (int r = 0; r < 4; ++r) {
            std::vector<float> w_f32;
            uint32_t rows = 0, cols = 0;
            int lrc = find_or_concat_linear(reg, lpfx, static_cast<CpsLinearRole>(r), w_f32, rows, cols);
            if (lrc != 0) {
                cps_m4_body_clock_close(&clk);
                return lrc;
            }

            const uint32_t uid = lr * 4U + static_cast<uint32_t>(r);
            float bake_frac = 0.0625f; /* Default: leave top 1/16 (~6.25%) outlier cols baked directly in layer */
            if (calib_4L) {
                bake_frac = std::clamp(calib_4L[uid].baked_col_fraction, 0.0f, 1.0f);
            }
            const uint32_t bake_cols = static_cast<uint32_t>(std::floor(bake_frac * static_cast<float>(cols) + 0.5f));

            CpsCompressedMatrix mat;
            int crc = 0;
            if (cfg.source_dtype == CPS_SRC_FP32) {
                crc = cps_compress_fp32_matrix_with_baked(w_f32.data(), rows, cols, cfg.family, bake_cols, nullptr, &mat, nullptr);
            } else {
                std::vector<uint16_t> w_bf16(w_f32.size());
                for (size_t i = 0; i < w_f32.size(); ++i) {
                    w_bf16[i] = cps_f32_round_bf16_bits(w_f32[i]);
                }
                crc = cps_compress_bf16_matrix_with_baked(w_bf16.data(), rows, cols, cfg.family, bake_cols, nullptr, &mat, nullptr);
            }
            if (crc != 0) {
                cps_m4_body_clock_close(&clk);
                return crc;
            }

            total_raw += mat.header.raw_source_bytes;
            total_comp += mat.header.compressed_bytes;

            char pin_file[160];
            std::snprintf(pin_file, sizeof(pin_file), "%s/layer_%03u_%s.cpspin", out_bundle_dir, lr, role_names[r]);
            if (cps_save_cpspin01_file(pin_file, &mat) != 0) {
                cps_free_compressed_matrix(&mat);
                cps_m4_body_clock_close(&clk);
                return -6;
            }

            std::vector<float> col_l2(cols, 0.0f);
            cps_compute_column_plug_l2_norms(&mat, col_l2.data());
            char l2_file[160];
            std::snprintf(l2_file, sizeof(l2_file), "layer_%03u_%s.col_l2", lr, role_names[r]);
            write_raw_f32_file(std::string(out_bundle_dir) + "/" + l2_file, col_l2);

            cps_free_compressed_matrix(&mat);
        }
    }

    {
        std::ofstream cfg_out(std::string(out_bundle_dir) + "/cps_bundle.cfg");
        cfg_out << "magic CPSMDL01\n"
                << "family " << static_cast<uint32_t>(cfg.family) << "\n"
                << "source_dtype " << static_cast<uint32_t>(cfg.source_dtype) << "\n"
                << "n_layers " << cfg.n_layers << "\n"
                << "hidden_dim " << cfg.hidden_dim << "\n"
                << "inter_dim " << cfg.inter_dim << "\n"
                << "n_q_heads " << cfg.n_q_heads << "\n"
                << "n_kv_heads " << cfg.n_kv_heads << "\n"
                << "head_dim " << cfg.head_dim << "\n"
                << "rot_dim " << cfg.rot_dim << "\n"
                << "vocab_size " << cfg.vocab_size << "\n"
                << "tied_embeddings " << cfg.tied_embeddings << "\n"
                << "rms_eps " << cfg.rms_eps << "\n"
                << "rope_theta " << cfg.rope_theta << "\n"
                << "rope_scale " << cfg.rope_scale << "\n"
                << "v_chunk " << cfg.v_chunk << "\n"
                << "raw_linear_bytes " << total_raw << "\n"
                << "compressed_linear_bytes " << total_comp << "\n";
    }

    if (out_cfg) *out_cfg = cfg;
    if (out_raw_linear_bytes) *out_raw_linear_bytes = total_raw;
    if (out_compressed_linear_bytes) *out_compressed_linear_bytes = total_comp;

    CpsM4ClockReading t1 = cps_m4_body_clock_read(&clk);
    cps_m4_body_clock_close(&clk);

    if (out_m4) {
        const uint64_t ticks = (t1.ticks >= t0.ticks) ? (t1.ticks - t0.ticks) : 0ULL;
        uint8_t flags = static_cast<uint8_t>(
            CPS_M4_FLAG_MVE_NOT_METER_LOCK |
            CPS_M4_FLAG_CPU_64B_LINE |
            (t1.clock_mode & CPS_M4_CLOCK_MODE_MASK)
        );
        if (t0.tsc_aux != t1.tsc_aux) flags |= static_cast<uint8_t>(CPS_M4_FLAG_CORE_OR_NUMA_MIGRATED);
        cps_m4_pack_and_seal(
            out_m4,
            static_cast<uint64_t>(4ULL * cfg.n_layers * sizeof(CpsTensorHeader64) * 8ULL),
            total_raw * 8ULL,
            ((total_raw + 63ULL) / 64ULL) * 512ULL,
            0ULL,
            total_comp * 8ULL,
            ticks,
            cps_m4_fnv1a32(CPS_M4_MECH_BITPLANE_COMPRESS_STR),
            static_cast<uint16_t>(cfg.n_layers),
            CPS_M4_POLARITY_PLUS1,
            flags,
            0U
        );
    }
    return 0;
}

int cps_safetensors_convert_to_bundle(
    const char                 *safetensors_dir,
    const char                 *out_bundle_dir,
    CpsTransformerConfig       *out_cfg,
    uint64_t                   *out_raw_linear_bytes,
    uint64_t                   *out_compressed_linear_bytes,
    CpsCausalBitLedgerRecord64 *out_m4
) {
    return cps_safetensors_convert_to_bundle_with_calib(
        safetensors_dir, out_bundle_dir, nullptr, out_cfg,
        out_raw_linear_bytes, out_compressed_linear_bytes, out_m4
    );
}

} // extern "C"
