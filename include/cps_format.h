/* cps_format.h — Octave-Anchored Reversible Bitplane Compressed-Model & Plug ABI (CPSPIN01).
 *
 * Project 6 (Compressed Plug Streamer): Compresses dense IEEE BF16 (1+8+7) and IEEE FP32 (1+8+23)
 * model weights into a directly navigable 4-bit base + progressive RAM bitplane plugs that
 * reconstruct 0-ULP bit-exact IEEE BF16 and 0-ULP bit-exact IEEE FP32 without any lossy
 * quantization lookup table or floating-point block absmax scale.
 *
 * Pre-quantized NF4 / bitsandbytes / 4-bit inputs fail closed with CPS_EXIT_NF4_REQUANT_BLOCKED (5).
 *
 * Layout ([K, N_pad] Column-Major by Input Channel k, N_pad = (N + 63) & ~63):
 *   - Every column's 4-bit plane (N_pad / 2 bytes) is an exact multiple of 32 bytes (1 GDDR6 sector).
 *   - Host-to-VRAM DMA for active channel k is a single contiguous byte span per plane.
 *   - GPU warp loads across 32 consecutive output rows n..n+31 read >= 16 B/warp contiguously.
 *
 * Four Pointwise-Monotone Compute/Reconstruction Tiers:
 *   - CPS_TIER0_BASE_4B    (0.5 B/w): Directly navigable IEEE float (sign + 7 hot octaves around e_max[k]).
 *   - CPS_TIER1_PROG_8B    (1.0 B/w): Exact sign + 21-octave IEEE exponent + top 4 mantissa bits.
 *   - CPS_TIER2_EXACT_BF16 (~1.40-1.51 B/w): 0-ULP bit-exact IEEE BF16 across ALL 65,536 16-bit patterns.
 *   - CPS_TIER3_EXACT_FP32 (~3.40-3.51 B/w): 0-ULP bit-exact IEEE FP32 across ALL 2^32 32-bit patterns.
 */
#ifndef CPS_FORMAT_H
#define CPS_FORMAT_H

#include <stddef.h>
#include <stdint.h>
#include <string.h>
#include "cps_causal_ledger.h"

#ifdef __cplusplus
extern "C" {
#endif

#define CPSPIN01_MAGIC               "CPSPIN01"
#define CPSPIN01_MAGIC_BYTES         8U
#define CPSPIN01_VERSION             1U
#define CPS_ROW_PAD_MULTIPLE         64U   /* 64 nibbles = 32 B (1 GDDR6 sector) */

#define CPS_EXIT_BANG_BANG_REJECTED  3
#define CPS_EXIT_STALE_CACHE_DETECTED 4
#define CPS_EXIT_NF4_REQUANT_BLOCKED 5

typedef enum CpsPlugTier {
    CPS_TIER0_BASE_4B    = 0, /* 4b/w navigable base only */
    CPS_TIER1_PROG_8B    = 1, /* 8b/w base4 + plug_hi4 */
    CPS_TIER2_EXACT_BF16 = 2, /* base4 + plug_hi4 + plug_lo3 + sparse patch -> 0-ULP BF16 */
    CPS_TIER3_EXACT_FP32 = 3  /* Tier 2 + plug_fp32_tail16 -> 0-ULP FP32 */
} CpsPlugTier;

typedef enum CpsSourceDtype {
    CPS_SRC_BF16 = 0,
    CPS_SRC_FP32 = 1
} CpsSourceDtype;

typedef enum CpsModelFamily {
    CPS_FAMILY_GENERIC = 0,
    CPS_FAMILY_LLAMA   = 1,
    CPS_FAMILY_PHI4    = 2,
    CPS_FAMILY_QWEN3   = 3,
    CPS_FAMILY_GEMMA4  = 4
} CpsModelFamily;

/* 8-byte exact outlier/special IEEE patch for out-of-window (<0.6%) elements in column k */
typedef struct CpsOutlierPatch8 {
    uint32_t row_idx;       /* Output row n in [0, N) */
    uint16_t exact_bf16;    /* Exact IEEE BF16 upper 16 bits [31:16] */
    uint16_t exact_fp32_lo; /* Exact IEEE FP32 lower 16 bits [15:0]  */
} CpsOutlierPatch8;

CPS_M4_STATIC_ASSERT(sizeof(CpsOutlierPatch8) == 8, "CpsOutlierPatch8 must be 8 bytes");

/* 64-byte aligned CPSPIN01 binary tensor slab header */
typedef struct CpsTensorHeader64 {
    char     magic[8];          /* "CPSPIN01" */
    uint32_t version;           /* 1 */
    uint32_t source_dtype;      /* CpsSourceDtype (0 = BF16, 1 = FP32) */
    uint32_t rows_n;            /* Logical output rows N */
    uint32_t cols_k;            /* Logical input channels K */
    uint32_t rows_n_pad;        /* Padded rows N_pad = (N + 63) & ~63 */
    uint32_t outlier_count;     /* Total CpsOutlierPatch8 records across all K columns */
    uint64_t raw_source_bytes;  /* Uncompressed BF16 (2*N*K) or FP32 (4*N*K) byte size */
    uint64_t compressed_bytes;  /* Stored base + plug + patch (+ optional IBP RLE) byte size */
    uint32_t ibp_rle_bytes;     /* Lossless IBP byte-plane RLE packed plug size (0 if raw slabs) */
    uint32_t model_family;      /* CpsModelFamily invariant tag */
    uint32_t payload_crc32c;    /* Castagnoli CRC32C over encoded payload */
    uint32_t header_crc32c;     /* Castagnoli CRC32C over bytes [0..60) */
} CpsTensorHeader64;

CPS_M4_STATIC_ASSERT(sizeof(CpsTensorHeader64) == 64, "CpsTensorHeader64 must be 64 bytes");

/* In-memory column-major [K, N_pad] compressed matrix view */
typedef struct CpsCompressedMatrix {
    CpsTensorHeader64 header;
    uint8_t          *e_max;            /* [K] per-column biased exponent anchor in [7, 254] */
    uint8_t          *base4;            /* [K * (N_pad / 2)] packed lo_then_hi 4-bit navigable base */
    uint8_t          *plug_hi4;         /* [K * (N_pad / 2)] packed lo_then_hi 4-bit Plane 1 */
    uint8_t          *plug_lo4;         /* [K * (N_pad / 2)] packed lo_then_hi 4-bit Plane 2 (3-bit lo3 on disk) */
    uint16_t         *plug_fp32_tail16; /* [K * N_pad] 16-bit Plane 3 (NULL when source_dtype == BF16) */
    uint32_t         *col_patch_ptr;    /* [K + 1] CSR offsets into patches[] */
    CpsOutlierPatch8 *patches;          /* [outlier_count] sorted by (k, row_idx) */
    uint8_t          *ibp_packed_plugs; /* [ibp_rle_bytes] lossless RLE-packed plug stream for RAM/disk */
} CpsCompressedMatrix;

/* Pure bitwise IEEE helpers (shared across Host C/C++ and CUDA Device kernels) */
CPS_HOST_DEV static inline uint32_t cps_pad_rows64(uint32_t rows_n) {
    return (rows_n + (CPS_ROW_PAD_MULTIPLE - 1U)) & ~(CPS_ROW_PAD_MULTIPLE - 1U);
}

CPS_HOST_DEV static inline float cps_u32_to_f32(uint32_t u) {
    float f = 0.0f;
    memcpy(&f, &u, sizeof(float));
    return f;
}

CPS_HOST_DEV static inline uint32_t cps_f32_to_u32(float f) {
    uint32_t u = 0U;
    memcpy(&u, &f, sizeof(uint32_t));
    return u;
}

CPS_HOST_DEV static inline float cps_bf16_to_f32(uint16_t b) {
    return cps_u32_to_f32(((uint32_t)b) << 16U);
}

CPS_HOST_DEV static inline uint16_t cps_f32_round_bf16_bits(float f) {
    uint32_t u = cps_f32_to_u32(f);
    if ((u & 0x7FFFFFFFU) > 0x7F800000U) {
        return (uint16_t)((u >> 16U) | 0x0040U); /* preserve quiet NaN */
    }
    uint32_t lsb = (u >> 16U) & 1U;
    u += 0x7FFFU + lsb;
    return (uint16_t)(u >> 16U);
}

CPS_HOST_DEV static inline float cps_bf16_round_f32(float f) {
    return cps_bf16_to_f32(cps_f32_round_bf16_bits(f));
}

CPS_HOST_DEV static inline uint8_t cps_get_nibble(const uint8_t *packed_col, uint32_t row_n) {
    uint8_t byte_val = packed_col[row_n >> 1U];
    return (row_n & 1U) ? (uint8_t)((byte_val >> 4U) & 0x0FU) : (uint8_t)(byte_val & 0x0FU);
}

CPS_HOST_DEV static inline void cps_set_nibble(uint8_t *packed_col, uint32_t row_n, uint8_t nib) {
    uint8_t mask_nib = (uint8_t)(nib & 0x0FU);
    uint32_t idx = row_n >> 1U;
    if (row_n & 1U) {
        packed_col[idx] = (uint8_t)((packed_col[idx] & 0x0FU) | (mask_nib << 4U));
    } else {
        packed_col[idx] = (uint8_t)((packed_col[idx] & 0xF0U) | mask_nib);
    }
}

/* Core branch-minimal inline bitwise element decoder (before sparse outlier patch pass):
 * Reconstructs exact IEEE uint32_t bits for Tier 0, Tier 1, Tier 2, or Tier 3.
 * Pointwise monotone across all 4 tiers and exact additive decomposition W = F + d1 + d2 + d3. */
CPS_HOST_DEV static inline uint32_t cps_inflate_inline_u32(
    uint8_t  e_anchor,
    uint8_t  base4,
    uint8_t  hi4,
    uint8_t  lo4,
    uint16_t fp32_tail16,
    int      tier
) {
    uint32_t sign = ((uint32_t)(base4 >> 3U) & 1U) << 31U;
    uint8_t  code3 = (uint8_t)(base4 & 0x07U);

    if (code3 < 7U) {
        uint32_t exp = (uint32_t)(e_anchor - code3);
        uint32_t man7 = 0U;
        uint32_t lo16 = 0U;
        if (tier >= (int)CPS_TIER1_PROG_8B) {
            man7 = ((uint32_t)(hi4 & 0x0FU)) << 3U;
        }
        if (tier >= (int)CPS_TIER2_EXACT_BF16) {
            man7 |= (uint32_t)(lo4 & 0x07U);
        }
        if (tier >= (int)CPS_TIER3_EXACT_FP32) {
            lo16 = (uint32_t)fp32_tail16;
        }
        return sign | (exp << 23U) | (man7 << 16U) | lo16;
    }

    if (tier >= (int)CPS_TIER1_PROG_8B && hi4 >= 1U && hi4 <= 14U) {
        uint32_t sub = 6U + (uint32_t)hi4;
        if ((uint32_t)e_anchor > sub) {
            uint32_t exp_ext = (uint32_t)e_anchor - sub;
            return sign | (exp_ext << 23U);
        }
    }
    return sign;
}

/* Host C++20 Codec API */
int cps_compress_bf16_matrix(
    const uint16_t             *weights_row_major,
    uint32_t                    rows_n,
    uint32_t                    cols_k,
    CpsModelFamily              family,
    CpsCompressedMatrix        *out_mat,
    CpsCausalBitLedgerRecord64 *out_m4
);

int cps_compress_fp32_matrix(
    const float                *weights_row_major,
    uint32_t                    rows_n,
    uint32_t                    cols_k,
    CpsModelFamily              family,
    CpsCompressedMatrix        *out_mat,
    CpsCausalBitLedgerRecord64 *out_m4
);

int cps_decompress_matrix_fp32(
    const CpsCompressedMatrix *mat,
    CpsPlugTier                tier,
    uint32_t                  *out_u32_row_major
);

int cps_decompress_matrix_bf16(
    const CpsCompressedMatrix *mat,
    CpsPlugTier                tier,
    uint16_t                  *out_bf16_row_major
);

/* Compute per-column exact L2 plug delta norm ||W[:,k] - W_base4[:,k]||_2 */
void cps_compute_column_plug_l2_norms(
    const CpsCompressedMatrix *mat,
    float                     *out_col_l2 /* [K] */
);

/* Lossless Invariant Byte-Plane RLE (IBP) packer/unpacker for system-RAM & disk transit */
size_t cps_ibp_rle_compress(const uint8_t *src, size_t src_len, uint8_t *dst, size_t dst_cap);
int    cps_ibp_rle_decompress(const uint8_t *src, size_t src_len, uint8_t *dst, size_t expected_len);

/* Safe non-system-temp CPSPIN01 file serialization */
int  cps_is_forbidden_temp_path(const char *path);
int  cps_save_cpspin01_file(const char *path, const CpsCompressedMatrix *mat);
int  cps_load_cpspin01_file(const char *path, CpsCompressedMatrix *out_mat);
void cps_free_compressed_matrix(CpsCompressedMatrix *mat);

#ifdef __cplusplus
}
#endif

#endif /* CPS_FORMAT_H */
