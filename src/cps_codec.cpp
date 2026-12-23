/* cps_codec.cpp — C++20 Octave-Anchored Reversible Bitplane Encoder/Decoder & IBP RLE.
 *
 * Implements 0-ULP bit-exact IEEE BF16 and IEEE FP32 reconstruction from 4-bit navigable base
 * + progressive bitplane plugs, column-major [K, N_pad] 32B-sector-aligned layout, lossless
 * IBP byte-plane RLE compression, per-column plug L2 delta norms, and non-system-temp CPSPIN01 I/O.
 */
#include "cps_format.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace {

void *alloc_aligned64(size_t nbytes) {
    if (nbytes == 0U) nbytes = 64U;
    size_t rounded = (nbytes + 63U) & ~size_t(63U);
    void *ptr = nullptr;
    if (posix_memalign(&ptr, 64U, rounded) != 0 || !ptr) {
        return nullptr;
    }
    std::memset(ptr, 0, rounded);
    return ptr;
}

/* Pack 8 3-bit mantissa remainders (4 bytes of lo4 nibbles in 0..7) into 3 bytes (3.0 bits/weight) */
void pack_lo4_to_lo3(const uint8_t *lo4_bytes, size_t total_nib_bytes, uint8_t *lo3_out) {
    const size_t groups8 = total_nib_bytes / 4U;
    for (size_t g = 0; g < groups8; ++g) {
        const uint8_t b0 = lo4_bytes[g * 4U + 0U];
        const uint8_t b1 = lo4_bytes[g * 4U + 1U];
        const uint8_t b2 = lo4_bytes[g * 4U + 2U];
        const uint8_t b3 = lo4_bytes[g * 4U + 3U];
        const uint32_t w24 =
            (static_cast<uint32_t>(b0 & 0x07U) <<  0U) |
            (static_cast<uint32_t>((b0 >> 4U) & 0x07U) <<  3U) |
            (static_cast<uint32_t>(b1 & 0x07U) <<  6U) |
            (static_cast<uint32_t>((b1 >> 4U) & 0x07U) <<  9U) |
            (static_cast<uint32_t>(b2 & 0x07U) << 12U) |
            (static_cast<uint32_t>((b2 >> 4U) & 0x07U) << 15U) |
            (static_cast<uint32_t>(b3 & 0x07U) << 18U) |
            (static_cast<uint32_t>((b3 >> 4U) & 0x07U) << 21U);
        lo3_out[g * 3U + 0U] = static_cast<uint8_t>(w24 & 0xFFU);
        lo3_out[g * 3U + 1U] = static_cast<uint8_t>((w24 >> 8U) & 0xFFU);
        lo3_out[g * 3U + 2U] = static_cast<uint8_t>((w24 >> 16U) & 0xFFU);
    }
}

void unpack_lo3_to_lo4(const uint8_t *lo3_in, size_t total_nib_bytes, uint8_t *lo4_out) {
    const size_t groups8 = total_nib_bytes / 4U;
    for (size_t g = 0; g < groups8; ++g) {
        const uint32_t w24 =
            static_cast<uint32_t>(lo3_in[g * 3U + 0U]) |
            (static_cast<uint32_t>(lo3_in[g * 3U + 1U]) << 8U) |
            (static_cast<uint32_t>(lo3_in[g * 3U + 2U]) << 16U);
        lo4_out[g * 4U + 0U] = static_cast<uint8_t>(((w24 >>  0U) & 0x07U) | (((w24 >>  3U) & 0x07U) << 4U));
        lo4_out[g * 4U + 1U] = static_cast<uint8_t>(((w24 >>  6U) & 0x07U) | (((w24 >>  9U) & 0x07U) << 4U));
        lo4_out[g * 4U + 2U] = static_cast<uint8_t>(((w24 >> 12U) & 0x07U) | (((w24 >> 15U) & 0x07U) << 4U));
        lo4_out[g * 4U + 3U] = static_cast<uint8_t>(((w24 >> 18U) & 0x07U) | (((w24 >> 21U) & 0x07U) << 4U));
    }
}

int compress_u32_core(
    const uint32_t             *u32_row_major,
    uint32_t                    rows_n,
    uint32_t                    cols_k,
    CpsSourceDtype              src_dtype,
    CpsModelFamily              family,
    CpsCompressedMatrix        *out_mat,
    CpsCausalBitLedgerRecord64 *out_m4
) {
    if (!u32_row_major || !out_mat || rows_n == 0U || cols_k == 0U) {
        return -1;
    }
    std::memset(out_mat, 0, sizeof(*out_mat));

    CpsM4BodyClock clk;
    cps_m4_body_clock_init(&clk);
    CpsM4ClockReading t0 = cps_m4_body_clock_read(&clk);

    const uint32_t n_pad = cps_pad_rows64(rows_n);
    const size_t col_nib_bytes = static_cast<size_t>(n_pad / 2U);
    const size_t total_nib_bytes = static_cast<size_t>(cols_k) * col_nib_bytes;
    const size_t total_tail_elems = static_cast<size_t>(cols_k) * static_cast<size_t>(n_pad);

    out_mat->e_max         = static_cast<uint8_t *>(alloc_aligned64(cols_k));
    out_mat->base4         = static_cast<uint8_t *>(alloc_aligned64(total_nib_bytes));
    out_mat->plug_hi4      = static_cast<uint8_t *>(alloc_aligned64(total_nib_bytes));
    out_mat->plug_lo4      = static_cast<uint8_t *>(alloc_aligned64(total_nib_bytes));
    out_mat->col_patch_ptr = static_cast<uint32_t *>(alloc_aligned64(sizeof(uint32_t) * (static_cast<size_t>(cols_k) + 1U)));

    if (!out_mat->e_max || !out_mat->base4 || !out_mat->plug_hi4 ||
        !out_mat->plug_lo4 || !out_mat->col_patch_ptr) {
        cps_free_compressed_matrix(out_mat);
        cps_m4_body_clock_close(&clk);
        return -2;
    }

    if (src_dtype == CPS_SRC_FP32) {
        out_mat->plug_fp32_tail16 = static_cast<uint16_t *>(alloc_aligned64(sizeof(uint16_t) * total_tail_elems));
        if (!out_mat->plug_fp32_tail16) {
            cps_free_compressed_matrix(out_mat);
            cps_m4_body_clock_close(&clk);
            return -2;
        }
    }

    std::vector<std::vector<CpsOutlierPatch8>> per_col_patches(cols_k);

    #pragma omp parallel for schedule(static) if(cols_k >= 64)
    for (uint32_t k = 0; k < cols_k; ++k) {
        uint8_t max_e = 0U;
        for (uint32_t n = 0; n < rows_n; ++n) {
            uint32_t u32 = u32_row_major[static_cast<size_t>(n) * cols_k + k];
            uint32_t exp = (u32 >> 23U) & 0xFFU;
            if (exp >= 1U && exp <= 254U) {
                if (static_cast<uint8_t>(exp) > max_e) {
                    max_e = static_cast<uint8_t>(exp);
                }
            }
        }
        if (max_e == 0U) max_e = 127U;
        if (max_e < 7U)  max_e = 7U;
        out_mat->e_max[k] = max_e;

        uint8_t *base_col = out_mat->base4 + static_cast<size_t>(k) * col_nib_bytes;
        uint8_t *hi_col   = out_mat->plug_hi4 + static_cast<size_t>(k) * col_nib_bytes;
        uint8_t *lo_col   = out_mat->plug_lo4 + static_cast<size_t>(k) * col_nib_bytes;
        uint16_t *tail_col = (src_dtype == CPS_SRC_FP32)
            ? (out_mat->plug_fp32_tail16 + static_cast<size_t>(k) * n_pad)
            : nullptr;

        auto &col_outliers = per_col_patches[k];

        for (uint32_t n = 0; n < rows_n; ++n) {
            const uint32_t u32  = u32_row_major[static_cast<size_t>(n) * cols_k + k];
            const uint16_t u16  = static_cast<uint16_t>(u32 >> 16U);
            const uint16_t lo16 = static_cast<uint16_t>(u32 & 0xFFFFU);
            const uint8_t  sign = static_cast<uint8_t>((u16 >> 15U) & 1U);
            const uint8_t  exp  = static_cast<uint8_t>((u16 >> 7U) & 0xFFU);
            const uint8_t  man7 = static_cast<uint8_t>(u16 & 0x7FU);

            if (tail_col) {
                tail_col[n] = lo16;
            }

            if ((u32 & 0x7FFFFFFFU) == 0U) {
                cps_set_nibble(base_col, n, static_cast<uint8_t>((sign << 3U) | 7U));
                cps_set_nibble(hi_col, n, 0U);
                cps_set_nibble(lo_col, n, 0U);
                continue;
            }

            if (exp >= 1U && exp <= max_e && static_cast<uint32_t>(max_e - exp) <= 6U) {
                const uint8_t delta_e = static_cast<uint8_t>(max_e - exp);
                const uint8_t b4  = static_cast<uint8_t>((sign << 3U) | delta_e);
                const uint8_t hi4 = static_cast<uint8_t>((man7 >> 3U) & 0x0FU);
                const uint8_t lo4 = static_cast<uint8_t>(man7 & 0x07U);
                cps_set_nibble(base_col, n, b4);
                cps_set_nibble(hi_col, n, hi4);
                cps_set_nibble(lo_col, n, lo4);
                continue;
            }

            cps_set_nibble(base_col, n, static_cast<uint8_t>((sign << 3U) | 7U));
            uint8_t hi4_ext = 15U;
            if (exp >= 1U && static_cast<uint32_t>(exp) < static_cast<uint32_t>(max_e - 6U)) {
                uint32_t ext = static_cast<uint32_t>(max_e - 6U) - static_cast<uint32_t>(exp);
                if (ext >= 1U && ext <= 14U) {
                    hi4_ext = static_cast<uint8_t>(ext);
                }
            }
            cps_set_nibble(hi_col, n, hi4_ext);
            cps_set_nibble(lo_col, n, 0U);

            CpsOutlierPatch8 p;
            p.row_idx       = n;
            p.exact_bf16    = u16;
            p.exact_fp32_lo = lo16;
            col_outliers.push_back(p);
        }
    }

    uint32_t total_outliers = 0U;
    out_mat->col_patch_ptr[0] = 0U;
    for (uint32_t k = 0; k < cols_k; ++k) {
        total_outliers += static_cast<uint32_t>(per_col_patches[k].size());
        out_mat->col_patch_ptr[k + 1U] = total_outliers;
    }

    if (total_outliers > 0U) {
        out_mat->patches = static_cast<CpsOutlierPatch8 *>(alloc_aligned64(sizeof(CpsOutlierPatch8) * total_outliers));
        if (!out_mat->patches) {
            cps_free_compressed_matrix(out_mat);
            cps_m4_body_clock_close(&clk);
            return -2;
        }
        for (uint32_t k = 0; k < cols_k; ++k) {
            uint32_t base = out_mat->col_patch_ptr[k];
            if (!per_col_patches[k].empty()) {
                std::memcpy(
                    out_mat->patches + base,
                    per_col_patches[k].data(),
                    per_col_patches[k].size() * sizeof(CpsOutlierPatch8)
                );
            }
        }
    }

    const size_t total_lo3_bytes = (total_nib_bytes / 4U) * 3U;
    const size_t raw_plug_planes_bytes = total_nib_bytes + total_lo3_bytes;
    std::vector<uint8_t> concat_plugs(raw_plug_planes_bytes);
    std::memcpy(concat_plugs.data(), out_mat->plug_hi4, total_nib_bytes);
    pack_lo4_to_lo3(out_mat->plug_lo4, total_nib_bytes, concat_plugs.data() + total_nib_bytes);

    const size_t rle_cap = raw_plug_planes_bytes * 2U + 64U;
    std::vector<uint8_t> rle_tmp(rle_cap);
    const size_t rle_len = cps_ibp_rle_compress(concat_plugs.data(), raw_plug_planes_bytes, rle_tmp.data(), rle_cap);

    uint32_t used_rle_bytes = 0U;
    if (rle_len > 0U && rle_len < raw_plug_planes_bytes) {
        out_mat->ibp_packed_plugs = static_cast<uint8_t *>(alloc_aligned64(rle_len));
        if (out_mat->ibp_packed_plugs) {
            std::memcpy(out_mat->ibp_packed_plugs, rle_tmp.data(), rle_len);
            used_rle_bytes = static_cast<uint32_t>(rle_len);
        }
    }

    const uint64_t logical_numel = static_cast<uint64_t>(rows_n) * static_cast<uint64_t>(cols_k);
    const uint64_t logical_base_bytes = (logical_numel + 1ULL) / 2ULL;
    const uint64_t logical_plug7_bytes = (logical_numel * 7ULL + 7ULL) / 8ULL;
    const uint64_t stored_plug_bytes = used_rle_bytes > 0U
        ? std::min<uint64_t>(static_cast<uint64_t>(used_rle_bytes), logical_plug7_bytes)
        : logical_plug7_bytes;
    const uint64_t tail_bytes = (src_dtype == CPS_SRC_FP32) ? (logical_numel * 2ULL) : 0ULL;
    const uint64_t bytes_per_patch = (src_dtype == CPS_SRC_BF16 && rows_n <= 65536U) ? 4ULL : sizeof(CpsOutlierPatch8);
    const uint64_t outlier_bytes = static_cast<uint64_t>(total_outliers) * bytes_per_patch;
    const uint64_t anchor_bytes = static_cast<uint64_t>(cols_k);

    const uint64_t raw_bytes = logical_numel * ((src_dtype == CPS_SRC_FP32) ? 4ULL : 2ULL);
    const uint64_t comp_bytes = anchor_bytes + logical_base_bytes + stored_plug_bytes + tail_bytes + outlier_bytes;

    uint32_t pcrc = cps_m4_crc32c(out_mat->e_max, cols_k);
    pcrc ^= cps_m4_crc32c(out_mat->base4, total_nib_bytes);
    pcrc ^= cps_m4_crc32c(out_mat->plug_hi4, total_nib_bytes);
    pcrc ^= cps_m4_crc32c(out_mat->plug_lo4, total_nib_bytes);
    if (out_mat->plug_fp32_tail16) {
        pcrc ^= cps_m4_crc32c(out_mat->plug_fp32_tail16, total_tail_elems * sizeof(uint16_t));
    }
    if (out_mat->patches && total_outliers > 0U) {
        pcrc ^= cps_m4_crc32c(out_mat->patches, total_outliers * sizeof(CpsOutlierPatch8));
    }

    std::memcpy(out_mat->header.magic, CPSPIN01_MAGIC, CPSPIN01_MAGIC_BYTES);
    out_mat->header.version          = CPSPIN01_VERSION;
    out_mat->header.source_dtype     = static_cast<uint32_t>(src_dtype);
    out_mat->header.rows_n           = rows_n;
    out_mat->header.cols_k           = cols_k;
    out_mat->header.rows_n_pad       = n_pad;
    out_mat->header.outlier_count    = total_outliers;
    out_mat->header.raw_source_bytes = raw_bytes;
    out_mat->header.compressed_bytes = comp_bytes;
    out_mat->header.ibp_rle_bytes    = used_rle_bytes;
    out_mat->header.model_family     = static_cast<uint32_t>(family);
    out_mat->header.payload_crc32c   = pcrc;
    out_mat->header.header_crc32c    = cps_m4_crc32c(&out_mat->header, 60U);

    CpsM4ClockReading t1 = cps_m4_body_clock_read(&clk);
    cps_m4_body_clock_close(&clk);

    if (out_m4) {
        uint8_t flags = static_cast<uint8_t>(
            CPS_M4_FLAG_MVE_NOT_METER_LOCK |
            CPS_M4_FLAG_CPU_64B_LINE |
            (t1.clock_mode & CPS_M4_CLOCK_MODE_MASK)
        );
        if (t0.tsc_aux != t1.tsc_aux) {
            flags |= static_cast<uint8_t>(CPS_M4_FLAG_CORE_OR_NUMA_MIGRATED);
        }
        const uint64_t ticks = (t1.ticks >= t0.ticks) ? (t1.ticks - t0.ticks) : 0ULL;
        const uint64_t overhead_bits = (sizeof(CpsTensorHeader64) + anchor_bytes + (static_cast<uint64_t>(cols_k) + 1ULL) * 4ULL) * 8ULL;
        const uint64_t payload_bits  = raw_bytes * 8ULL;
        const uint64_t line_bits     = ((raw_bytes + 63ULL) / 64ULL) * 512ULL;
        const uint64_t commit_bits   = comp_bytes * 8ULL;
        cps_m4_pack_and_seal(
            out_m4,
            overhead_bits,
            payload_bits,
            line_bits,
            0ULL,
            commit_bits,
            ticks,
            cps_m4_fnv1a32(CPS_M4_MECH_BITPLANE_COMPRESS_STR),
            0x0101U,
            CPS_M4_POLARITY_PLUS1,
            flags,
            0U
        );
    }
    return 0;
}

} // namespace

extern "C" {

int cps_compress_bf16_matrix(
    const uint16_t             *weights_row_major,
    uint32_t                    rows_n,
    uint32_t                    cols_k,
    CpsModelFamily              family,
    CpsCompressedMatrix        *out_mat,
    CpsCausalBitLedgerRecord64 *out_m4
) {
    if (!weights_row_major || rows_n == 0U || cols_k == 0U) return -1;
    const size_t numel = static_cast<size_t>(rows_n) * static_cast<size_t>(cols_k);
    std::vector<uint32_t> u32_buf(numel);
    for (size_t i = 0; i < numel; ++i) {
        u32_buf[i] = static_cast<uint32_t>(weights_row_major[i]) << 16U;
    }
    return compress_u32_core(u32_buf.data(), rows_n, cols_k, CPS_SRC_BF16, family, out_mat, out_m4);
}

int cps_compress_fp32_matrix(
    const float                *weights_row_major,
    uint32_t                    rows_n,
    uint32_t                    cols_k,
    CpsModelFamily              family,
    CpsCompressedMatrix        *out_mat,
    CpsCausalBitLedgerRecord64 *out_m4
) {
    if (!weights_row_major || rows_n == 0U || cols_k == 0U) return -1;
    const size_t numel = static_cast<size_t>(rows_n) * static_cast<size_t>(cols_k);
    std::vector<uint32_t> u32_buf(numel);
    std::memcpy(u32_buf.data(), weights_row_major, numel * sizeof(uint32_t));
    return compress_u32_core(u32_buf.data(), rows_n, cols_k, CPS_SRC_FP32, family, out_mat, out_m4);
}

int cps_decompress_matrix_fp32(
    const CpsCompressedMatrix *mat,
    CpsPlugTier                tier,
    uint32_t                  *out_u32_row_major
) {
    if (!mat || !out_u32_row_major || !mat->e_max || !mat->base4) return -1;
    const uint32_t rows_n = mat->header.rows_n;
    const uint32_t cols_k = mat->header.cols_k;
    const uint32_t n_pad  = mat->header.rows_n_pad;
    const size_t col_nib_bytes = static_cast<size_t>(n_pad / 2U);

    #pragma omp parallel for schedule(static) if(cols_k >= 64)
    for (uint32_t k = 0; k < cols_k; ++k) {
        const uint8_t  e_anchor = mat->e_max[k];
        const uint8_t *base_col = mat->base4 + static_cast<size_t>(k) * col_nib_bytes;
        const uint8_t *hi_col   = mat->plug_hi4 + static_cast<size_t>(k) * col_nib_bytes;
        const uint8_t *lo_col   = mat->plug_lo4 + static_cast<size_t>(k) * col_nib_bytes;
        const uint16_t *tail_col = mat->plug_fp32_tail16
            ? (mat->plug_fp32_tail16 + static_cast<size_t>(k) * n_pad)
            : nullptr;

        for (uint32_t n = 0; n < rows_n; ++n) {
            const uint8_t  b4  = cps_get_nibble(base_col, n);
            const uint8_t  hi4 = (tier >= CPS_TIER1_PROG_8B)    ? cps_get_nibble(hi_col, n) : 0U;
            const uint8_t  lo4 = (tier >= CPS_TIER2_EXACT_BF16) ? cps_get_nibble(lo_col, n) : 0U;
            const uint16_t t16 = (tier >= CPS_TIER3_EXACT_FP32 && tail_col) ? tail_col[n] : 0U;
            out_u32_row_major[static_cast<size_t>(n) * cols_k + k] =
                cps_inflate_inline_u32(e_anchor, b4, hi4, lo4, t16, static_cast<int>(tier));
        }

        if (tier >= CPS_TIER2_EXACT_BF16 && mat->col_patch_ptr && mat->patches) {
            const uint32_t p_begin = mat->col_patch_ptr[k];
            const uint32_t p_end   = mat->col_patch_ptr[k + 1U];
            for (uint32_t p = p_begin; p < p_end; ++p) {
                const CpsOutlierPatch8 &patch = mat->patches[p];
                if (patch.row_idx < rows_n) {
                    uint32_t exact = static_cast<uint32_t>(patch.exact_bf16) << 16U;
                    if (tier >= CPS_TIER3_EXACT_FP32) {
                        exact |= static_cast<uint32_t>(patch.exact_fp32_lo);
                    }
                    out_u32_row_major[static_cast<size_t>(patch.row_idx) * cols_k + k] = exact;
                }
            }
        }
    }
    return 0;
}

int cps_decompress_matrix_bf16(
    const CpsCompressedMatrix *mat,
    CpsPlugTier                tier,
    uint16_t                  *out_bf16_row_major
) {
    if (!mat || !out_bf16_row_major) return -1;
    const size_t numel = static_cast<size_t>(mat->header.rows_n) * static_cast<size_t>(mat->header.cols_k);
    std::vector<uint32_t> tmp(numel);
    CpsPlugTier eff_tier = (tier > CPS_TIER2_EXACT_BF16) ? CPS_TIER2_EXACT_BF16 : tier;
    int rc = cps_decompress_matrix_fp32(mat, eff_tier, tmp.data());
    if (rc != 0) return rc;
    for (size_t i = 0; i < numel; ++i) {
        out_bf16_row_major[i] = static_cast<uint16_t>(tmp[i] >> 16U);
    }
    return 0;
}

void cps_compute_column_plug_l2_norms(
    const CpsCompressedMatrix *mat,
    float                     *out_col_l2
) {
    if (!mat || !out_col_l2) return;
    const uint32_t rows_n = mat->header.rows_n;
    const uint32_t cols_k = mat->header.cols_k;
    const size_t numel = static_cast<size_t>(rows_n) * static_cast<size_t>(cols_k);
    std::vector<uint32_t> u_base(numel);
    std::vector<uint32_t> u_exact(numel);
    CpsPlugTier top_t = (mat->header.source_dtype == CPS_SRC_FP32) ? CPS_TIER3_EXACT_FP32 : CPS_TIER2_EXACT_BF16;
    cps_decompress_matrix_fp32(mat, CPS_TIER0_BASE_4B, u_base.data());
    cps_decompress_matrix_fp32(mat, top_t, u_exact.data());

    for (uint32_t k = 0; k < cols_k; ++k) {
        double sq = 0.0;
        for (uint32_t n = 0; n < rows_n; ++n) {
            float wb = cps_u32_to_f32(u_base[static_cast<size_t>(n) * cols_k + k]);
            float we = cps_u32_to_f32(u_exact[static_cast<size_t>(n) * cols_k + k]);
            if (std::isfinite(wb) && std::isfinite(we)) {
                double d = static_cast<double>(we) - static_cast<double>(wb);
                sq += d * d;
            }
        }
        out_col_l2[k] = static_cast<float>(std::sqrt(sq));
    }
}

size_t cps_ibp_rle_compress(const uint8_t *src, size_t src_len, uint8_t *dst, size_t dst_cap) {
    if (!src || !dst || src_len == 0U) return 0U;
    size_t in_pos = 0U;
    size_t out_pos = 0U;

    while (in_pos < src_len) {
        size_t run = 1U;
        while (in_pos + run < src_len && run < 130U && src[in_pos + run] == src[in_pos]) {
            ++run;
        }
        if (run >= 3U) {
            if (out_pos + 2U > dst_cap) return 0U;
            dst[out_pos++] = static_cast<uint8_t>(0x80U + (run - 3U));
            dst[out_pos++] = src[in_pos];
            in_pos += run;
            continue;
        }

        size_t lit_start = in_pos;
        size_t lit_len = 0U;
        while (in_pos < src_len && lit_len < 128U) {
            size_t look_run = 1U;
            while (in_pos + look_run < src_len && look_run < 3U && src[in_pos + look_run] == src[in_pos]) {
                ++look_run;
            }
            if (look_run >= 3U) break;
            ++in_pos;
            ++lit_len;
        }
        if (out_pos + 1U + lit_len > dst_cap) return 0U;
        dst[out_pos++] = static_cast<uint8_t>(lit_len - 1U);
        std::memcpy(dst + out_pos, src + lit_start, lit_len);
        out_pos += lit_len;
    }
    return out_pos;
}

int cps_ibp_rle_decompress(const uint8_t *src, size_t src_len, uint8_t *dst, size_t expected_len) {
    if (!src || !dst) return -1;
    size_t in_pos = 0U;
    size_t out_pos = 0U;
    while (in_pos < src_len) {
        uint8_t tok = src[in_pos++];
        if (tok < 0x80U) {
            size_t lit_len = static_cast<size_t>(tok) + 1U;
            if (in_pos + lit_len > src_len || out_pos + lit_len > expected_len) return -2;
            std::memcpy(dst + out_pos, src + in_pos, lit_len);
            in_pos += lit_len;
            out_pos += lit_len;
        } else {
            if (in_pos >= src_len) return -3;
            size_t run_len = static_cast<size_t>(tok - 0x80U) + 3U;
            if (out_pos + run_len > expected_len) return -4;
            uint8_t val = src[in_pos++];
            std::memset(dst + out_pos, val, run_len);
            out_pos += run_len;
        }
    }
    return (out_pos == expected_len) ? 0 : -5;
}

int cps_is_forbidden_temp_path(const char *path) {
    if (!path || path[0] == '\0') return 1;
    if (path[0] == '/') {
        if (path[1] == 't' && path[2] == 'm' && path[3] == 'p' &&
            (path[4] == '\0' || path[4] == '/')) {
            return 1;
        }
        if (path[1] == 'v' && path[2] == 'a' && path[3] == 'r' && path[4] == '/' &&
            path[5] == 't' && path[6] == 'm' && path[7] == 'p' &&
            (path[8] == '\0' || path[8] == '/')) {
            return 1;
        }
    }
    return 0;
}

int cps_save_cpspin01_file(const char *path, const CpsCompressedMatrix *mat) {
    if (!path || !mat || cps_is_forbidden_temp_path(path)) return -1;
    FILE *fp = std::fopen(path, "wb");
    if (!fp) return -2;

    const uint32_t cols_k = mat->header.cols_k;
    const uint32_t n_pad  = mat->header.rows_n_pad;
    const size_t total_nib_bytes = static_cast<size_t>(cols_k) * static_cast<size_t>(n_pad / 2U);
    const size_t total_tail_elems = static_cast<size_t>(cols_k) * static_cast<size_t>(n_pad);

    bool ok = (std::fwrite(&mat->header, sizeof(CpsTensorHeader64), 1U, fp) == 1U);
    ok = ok && (std::fwrite(mat->e_max, 1U, cols_k, fp) == cols_k);
    ok = ok && (std::fwrite(mat->base4, 1U, total_nib_bytes, fp) == total_nib_bytes);

    const size_t total_lo3_bytes = (total_nib_bytes / 4U) * 3U;
    if (mat->header.ibp_rle_bytes > 0U && mat->ibp_packed_plugs) {
        ok = ok && (std::fwrite(mat->ibp_packed_plugs, 1U, mat->header.ibp_rle_bytes, fp) == mat->header.ibp_rle_bytes);
    } else {
        std::vector<uint8_t> lo3_buf(total_lo3_bytes);
        pack_lo4_to_lo3(mat->plug_lo4, total_nib_bytes, lo3_buf.data());
        ok = ok && (std::fwrite(mat->plug_hi4, 1U, total_nib_bytes, fp) == total_nib_bytes);
        ok = ok && (std::fwrite(lo3_buf.data(), 1U, total_lo3_bytes, fp) == total_lo3_bytes);
    }

    if (mat->header.source_dtype == CPS_SRC_FP32 && mat->plug_fp32_tail16) {
        ok = ok && (std::fwrite(mat->plug_fp32_tail16, sizeof(uint16_t), total_tail_elems, fp) == total_tail_elems);
    }

    ok = ok && (std::fwrite(mat->col_patch_ptr, sizeof(uint32_t), static_cast<size_t>(cols_k) + 1U, fp) == static_cast<size_t>(cols_k) + 1U);
    if (mat->header.outlier_count > 0U && mat->patches) {
        ok = ok && (std::fwrite(mat->patches, sizeof(CpsOutlierPatch8), mat->header.outlier_count, fp) == mat->header.outlier_count);
    }

    std::fclose(fp);
    return ok ? 0 : -3;
}

int cps_load_cpspin01_file(const char *path, CpsCompressedMatrix *out_mat) {
    if (!path || !out_mat || cps_is_forbidden_temp_path(path)) return -1;
    std::memset(out_mat, 0, sizeof(*out_mat));
    FILE *fp = std::fopen(path, "rb");
    if (!fp) return -2;

    if (std::fread(&out_mat->header, sizeof(CpsTensorHeader64), 1U, fp) != 1U) {
        std::fclose(fp);
        return -3;
    }
    if (std::memcmp(out_mat->header.magic, CPSPIN01_MAGIC, CPSPIN01_MAGIC_BYTES) != 0 ||
        out_mat->header.version != CPSPIN01_VERSION ||
        cps_m4_crc32c(&out_mat->header, 60U) != out_mat->header.header_crc32c) {
        std::fclose(fp);
        return -4;
    }

    const uint32_t cols_k = out_mat->header.cols_k;
    const uint32_t n_pad  = out_mat->header.rows_n_pad;
    const size_t total_nib_bytes = static_cast<size_t>(cols_k) * static_cast<size_t>(n_pad / 2U);
    const size_t total_tail_elems = static_cast<size_t>(cols_k) * static_cast<size_t>(n_pad);

    out_mat->e_max         = static_cast<uint8_t *>(alloc_aligned64(cols_k));
    out_mat->base4         = static_cast<uint8_t *>(alloc_aligned64(total_nib_bytes));
    out_mat->plug_hi4      = static_cast<uint8_t *>(alloc_aligned64(total_nib_bytes));
    out_mat->plug_lo4      = static_cast<uint8_t *>(alloc_aligned64(total_nib_bytes));
    out_mat->col_patch_ptr = static_cast<uint32_t *>(alloc_aligned64(sizeof(uint32_t) * (static_cast<size_t>(cols_k) + 1U)));

    bool ok = out_mat->e_max && out_mat->base4 && out_mat->plug_hi4 && out_mat->plug_lo4 && out_mat->col_patch_ptr;
    ok = ok && (std::fread(out_mat->e_max, 1U, cols_k, fp) == cols_k);
    ok = ok && (std::fread(out_mat->base4, 1U, total_nib_bytes, fp) == total_nib_bytes);

    const size_t total_lo3_bytes = (total_nib_bytes / 4U) * 3U;
    if (ok && out_mat->header.ibp_rle_bytes > 0U) {
        out_mat->ibp_packed_plugs = static_cast<uint8_t *>(alloc_aligned64(out_mat->header.ibp_rle_bytes));
        ok = out_mat->ibp_packed_plugs != nullptr &&
             (std::fread(out_mat->ibp_packed_plugs, 1U, out_mat->header.ibp_rle_bytes, fp) == out_mat->header.ibp_rle_bytes);
        if (ok) {
            std::vector<uint8_t> unp(total_nib_bytes + total_lo3_bytes);
            if (cps_ibp_rle_decompress(out_mat->ibp_packed_plugs, out_mat->header.ibp_rle_bytes, unp.data(), unp.size()) != 0) {
                ok = false;
            } else {
                std::memcpy(out_mat->plug_hi4, unp.data(), total_nib_bytes);
                unpack_lo3_to_lo4(unp.data() + total_nib_bytes, total_nib_bytes, out_mat->plug_lo4);
            }
        }
    } else if (ok) {
        std::vector<uint8_t> lo3_buf(total_lo3_bytes);
        ok = (std::fread(out_mat->plug_hi4, 1U, total_nib_bytes, fp) == total_nib_bytes) &&
             (std::fread(lo3_buf.data(), 1U, total_lo3_bytes, fp) == total_lo3_bytes);
        if (ok) {
            unpack_lo3_to_lo4(lo3_buf.data(), total_nib_bytes, out_mat->plug_lo4);
        }
    }

    if (ok && out_mat->header.source_dtype == CPS_SRC_FP32) {
        out_mat->plug_fp32_tail16 = static_cast<uint16_t *>(alloc_aligned64(sizeof(uint16_t) * total_tail_elems));
        ok = out_mat->plug_fp32_tail16 != nullptr &&
             (std::fread(out_mat->plug_fp32_tail16, sizeof(uint16_t), total_tail_elems, fp) == total_tail_elems);
    }

    if (ok) {
        ok = (std::fread(out_mat->col_patch_ptr, sizeof(uint32_t), static_cast<size_t>(cols_k) + 1U, fp) == static_cast<size_t>(cols_k) + 1U);
    }
    if (ok && out_mat->header.outlier_count > 0U) {
        out_mat->patches = static_cast<CpsOutlierPatch8 *>(alloc_aligned64(sizeof(CpsOutlierPatch8) * out_mat->header.outlier_count));
        ok = out_mat->patches != nullptr &&
             (std::fread(out_mat->patches, sizeof(CpsOutlierPatch8), out_mat->header.outlier_count, fp) == out_mat->header.outlier_count);
    }
    std::fclose(fp);

    if (!ok) {
        cps_free_compressed_matrix(out_mat);
        return -5;
    }

    uint32_t pcrc = cps_m4_crc32c(out_mat->e_max, cols_k);
    pcrc ^= cps_m4_crc32c(out_mat->base4, total_nib_bytes);
    pcrc ^= cps_m4_crc32c(out_mat->plug_hi4, total_nib_bytes);
    pcrc ^= cps_m4_crc32c(out_mat->plug_lo4, total_nib_bytes);
    if (out_mat->plug_fp32_tail16) {
        pcrc ^= cps_m4_crc32c(out_mat->plug_fp32_tail16, total_tail_elems * sizeof(uint16_t));
    }
    if (out_mat->patches && out_mat->header.outlier_count > 0U) {
        pcrc ^= cps_m4_crc32c(out_mat->patches, out_mat->header.outlier_count * sizeof(CpsOutlierPatch8));
    }
    if (pcrc != out_mat->header.payload_crc32c) {
        cps_free_compressed_matrix(out_mat);
        return -6;
    }
    return 0;
}

void cps_free_compressed_matrix(CpsCompressedMatrix *mat) {
    if (!mat) return;
    std::free(mat->e_max);
    std::free(mat->base4);
    std::free(mat->plug_hi4);
    std::free(mat->plug_lo4);
    std::free(mat->plug_fp32_tail16);
    std::free(mat->col_patch_ptr);
    std::free(mat->patches);
    std::free(mat->ibp_packed_plugs);
    std::memset(mat, 0, sizeof(*mat));
}

} // extern "C"
