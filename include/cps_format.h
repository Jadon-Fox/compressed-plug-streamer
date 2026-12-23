/* cps_format.h — Octave-Anchored Reversible Bitplane & In-Layer Baked Model/Plug ABI (CPSPIN01).
 *
 * Project 6 (Compressed Plug Streamer): Compresses dense IEEE BF16 (1+8+7) and IEEE FP32 (1+8+23)
 * model weights into layers that combine:
 *   1. In-Layer Baked Native Columns ([baked_cols_count, N_pad] in native BF16 or FP32):
 *      High-sensitivity / outlier-heavy columns (or entire layers) stay baked directly inside the
 *      layer at export time — zero plugs, zero patches, zero cache ways, zero runtime heavy-hitter
 *      tracking or descriptor bandwidth.
 *   2. Folded + Progressive Bitplane Plug Columns ([cols_fold, N_pad], cols_fold = K - baked_cols_count):
 *      Directly navigable 4-bit base + progressive RAM bitplane plugs reconstructing 0-ULP bit-exact
 *      IEEE BF16 and 0-ULP bit-exact IEEE FP32 without any lossy quantization lookup table.
 *
 * Pre-quantized NF4 / bitsandbytes / 4-bit inputs fail closed with CPS_EXIT_NF4_REQUANT_BLOCKED (5).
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
#define CPSPIN01_VERSION             2U
#define CPS_ROW_PAD_MULTIPLE         64U   /* 64 nibbles = 32 B (1 GDDR6 sector) */

#define CPS_COL_BAKED_FLAG           0x80000000U
#define CPS_COL_INDEX_MASK           0x7FFFFFFFU
#define CPS_COL_IS_BAKED(map_word)   (((map_word) & CPS_COL_BAKED_FLAG) != 0U)
#define CPS_COL_SLOT_INDEX(map_word) ((map_word) & CPS_COL_INDEX_MASK)

#define CPS_EXIT_BANG_BANG_REJECTED   3
#define CPS_EXIT_STALE_CACHE_DETECTED 4
#define CPS_EXIT_NF4_REQUANT_BLOCKED  5

typedef enum CpsPlugTier {
    CPS_TIER0_BASE_4B    = 0, /* 4b/w navigable base (baked columns already native BF16/FP32!) */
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

/* 8-byte exact outlier/special IEEE patch for out-of-window (<0.6%) elements in folded column f */
typedef struct CpsOutlierPatch8 {
    uint32_t row_idx;       /* Output row n in [0, N) */
    uint16_t exact_bf16;    /* Exact IEEE BF16 upper 16 bits [31:16] */
    uint16_t exact_fp32_lo; /* Exact IEEE FP32 lower 16 bits [15:0]  */
} CpsOutlierPatch8;

CPS_M4_STATIC_ASSERT(sizeof(CpsOutlierPatch8) == 8, "CpsOutlierPatch8 must be 8 bytes");

/* 64-byte aligned CPSPIN01 binary tensor slab header */
typedef struct CpsTensorHeader64 {
    char     magic[8];          /* "CPSPIN01" */
    uint32_t version;           /* 2 */
    uint16_t source_dtype;      /* CpsSourceDtype (0 = BF16, 1 = FP32) */
    uint16_t model_family;      /* CpsModelFamily invariant tag */
    uint32_t rows_n;            /* Logical output rows N */
    uint32_t cols_k;            /* Logical input channels K = baked_cols_count + cols_fold */
    uint32_t rows_n_pad;        /* Padded rows N_pad = (N + 63) & ~63 */
    uint32_t baked_cols_count;  /* Columns left baked directly in-layer at native BF16/FP32 */
    uint64_t raw_source_bytes;  /* Uncompressed BF16 (2*N*K) or FP32 (4*N*K) byte size */
    uint64_t compressed_bytes;  /* Stored baked + base4 + plug + patch (+ IBP RLE) byte size */
    uint32_t outlier_count;     /* Total CpsOutlierPatch8 records across folded columns ONLY */
    uint32_t ibp_rle_bytes;     /* Lossless IBP byte-plane RLE packed plug size (0 if raw slabs) */
    uint32_t payload_crc32c;    /* Castagnoli CRC32C over encoded payload */
    uint32_t header_crc32c;     /* Castagnoli CRC32C over bytes [0..60) */
} CpsTensorHeader64;

CPS_M4_STATIC_ASSERT(sizeof(CpsTensorHeader64) == 64, "CpsTensorHeader64 must be 64 bytes");

/* In-memory mixed [baked_cols_count, N_pad] + [cols_fold, N_pad] layer matrix view */
typedef struct CpsCompressedMatrix {
    CpsTensorHeader64 header;
    uint32_t         *col_map;          /* [K] bit31=1 -> baked slot b; bit31=0 -> folded slot f */
    uint16_t         *baked_bf16;       /* [K_baked * N_pad] native BF16 in-layer weights (NULL if K_baked==0 or FP32) */
    uint32_t         *baked_fp32;       /* [K_baked * N_pad] native FP32 u32 bits in-layer (NULL if K_baked==0 or BF16) */
    uint8_t          *e_max;            /* [K_fold] per-folded-column biased exponent anchor in [7, 254] */
    uint8_t          *base4;            /* [K_fold * (N_pad / 2)] packed lo_then_hi 4-bit navigable base */
    uint8_t          *plug_hi4;         /* [K_fold * (N_pad / 2)] packed lo_then_hi 4-bit Plane 1 */
    uint8_t          *plug_lo4;         /* [K_fold * (N_pad / 2)] packed lo_then_hi 4-bit Plane 2 (3-bit lo3 on disk) */
    uint16_t         *plug_fp32_tail16; /* [K_fold * N_pad] 16-bit Plane 3 (NULL when source_dtype == BF16) */
    uint32_t         *col_patch_ptr;    /* [K_fold + 1] CSR offsets into patches[] */
    CpsOutlierPatch8 *patches;          /* [outlier_count] sorted by (f, row_idx) */
    uint8_t          *ibp_packed_plugs; /* [ibp_rle_bytes] lossless RLE-packed plug stream for RAM/disk */
} CpsCompressedMatrix;

/* Pure bitwise IEEE helpers (shared across Host C/C++ and CUDA Device kernels) */
CPS_HOST_DEV static inline uint32_t cps_pad_rows64(uint32_t rows_n) {
    return (rows_n + (CPS_ROW_PAD_MULTIPLE - 1U)) & ~(CPS_ROW_PAD_MULTIPLE - 1U);
}

CPS_HOST_DEV static inline uint32_t cps_folded_cols_count(const CpsTensorHeader64 *hdr) {
    return (hdr && hdr->cols_k >= hdr->baked_cols_count) ? (hdr->cols_k - hdr->baked_cols_count) : 0U;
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
        return (uint16_t)((u >> 16U) | 0x0040U);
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

/* Compact 4-byte (32-bit) plug-slot word for folded column f in [0, K_fold):
 * Zero entries for baked columns, and 0 bytes transferred when running base/draft without active plugs. */
CPS_HOST_DEV static inline uint32_t cps_pack_plug_word32(
    uint8_t  tier,
    uint8_t  is_spill,
    uint32_t slot_idx,
    uint16_t patch_count
) {
    return ((uint32_t)(tier & 0x03U)) |
           (((uint32_t)(is_spill & 0x01U)) << 2U) |
           (((uint32_t)(slot_idx & 0x1FFFFU)) << 3U) |
           (((uint32_t)(patch_count & 0x0FFFU)) << 20U);
}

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

/* Compress BF16/FP32 matrix while baking `bake_cols_budget` highest-delta/outlier columns
 * (or explicit `explicit_baked_mask[K]`) directly into the layer at native BF16/FP32. */
int cps_compress_bf16_matrix_with_baked(
    const uint16_t             *weights_row_major,
    uint32_t                    rows_n,
    uint32_t                    cols_k,
    CpsModelFamily              family,
    uint32_t                    bake_cols_budget,
    const uint8_t              *explicit_baked_mask, /* Optional [K]: 1 = bake column directly in layer */
    CpsCompressedMatrix        *out_mat,
    CpsCausalBitLedgerRecord64 *out_m4
);

int cps_compress_fp32_matrix_with_baked(
    const float                *weights_row_major,
    uint32_t                    rows_n,
    uint32_t                    cols_k,
    CpsModelFamily              family,
    uint32_t                    bake_cols_budget,
    const uint8_t              *explicit_baked_mask,
    CpsCompressedMatrix        *out_mat,
    CpsCausalBitLedgerRecord64 *out_m4
);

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

/* Compute per-column exact L2 plug delta norm ||W[:,k] - W_layer_base[:,k]||_2
 * (0.0f for every baked in-layer column so baked columns never trigger runtime pointer prefetch). */
void cps_compute_column_plug_l2_norms(
    const CpsCompressedMatrix *mat,
    float                     *out_col_l2 /* [K] */
);

size_t cps_ibp_rle_compress(const uint8_t *src, size_t src_len, uint8_t *dst, size_t dst_cap);
int    cps_ibp_rle_decompress(const uint8_t *src, size_t src_len, uint8_t *dst, size_t expected_len);

int  cps_is_forbidden_temp_path(const char *path);
int  cps_save_cpspin01_file(const char *path, const CpsCompressedMatrix *mat);
int  cps_load_cpspin01_file(const char *path, CpsCompressedMatrix *out_mat);
void cps_free_compressed_matrix(CpsCompressedMatrix *mat);

#ifdef __cplusplus
}
#endif

#endif /* CPS_FORMAT_H */
