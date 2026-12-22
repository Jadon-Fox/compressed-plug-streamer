/* fold_unfold_format.h — Octave-Anchored Reversible Bitplane Fold-Unfold Codec ABI (FUPIN01).
 *
 * Project 6 (Fold-Unfold): Compresses dense IEEE BF16 (1+8+7) and IEEE FP32 (1+8+23) model
 * weights into a directly navigable 4-bit GPU fold + progressive RAM bitplane plugs that
 * reconstruct 0-ULP bit-exact IEEE BF16 and 0-ULP bit-exact IEEE FP32 without any lossy
 * quantization lookup table or floating-point block absmax scale.
 *
 * Layout ([K, N_pad] Column-Major by Input Channel k, N_pad = (N + 63) & ~63):
 *   - Every column's 4-bit plane (N_pad / 2 bytes) is an exact multiple of 32 bytes (1 GDDR6 sector).
 *   - Host-to-VRAM DMA for active channel k is a single contiguous byte span per plane.
 *   - GPU warp loads across 32 consecutive output rows n..n+31 read >= 16 B/warp contiguously.
 *
 * Four Pointwise-Monotone Compute/Decompression Tiers:
 *   - FU_TIER0_FOLD_4B    (0.5 B/w): Directly navigable IEEE float (sign + 7 hot octaves around e_max[k]).
 *   - FU_TIER1_PROG_8B    (1.0 B/w): Exact sign + 21-octave IEEE exponent + top 4 mantissa bits.
 *   - FU_TIER2_EXACT_BF16 (~1.51 B/w): 0-ULP bit-exact IEEE BF16 across ALL 65,536 16-bit patterns.
 *   - FU_TIER3_EXACT_FP32 (~3.51 B/w): 0-ULP bit-exact IEEE FP32 across ALL 2^32 32-bit patterns.
 */
#ifndef FOLD_UNFOLD_FORMAT_H
#define FOLD_UNFOLD_FORMAT_H

#include <stddef.h>
#include <stdint.h>
#include <string.h>
#include "fold_unfold_causal_ledger.h"

#ifdef __cplusplus
extern "C" {
#endif

#define FUPIN01_MAGIC          "FUPIN01\0"
#define FUPIN01_MAGIC_BYTES    8U
#define FUPIN01_VERSION        1U
#define FU_ROW_PAD_MULTIPLE    64U  /* 64 nibbles = 32 B (1 GDDR6 sector) */

typedef enum FuUnfoldTier {
    FU_TIER0_FOLD_4B    = 0, /* 4b/w navigable fold only */
    FU_TIER1_PROG_8B    = 1, /* 8b/w fold4 + plug_hi4 */
    FU_TIER2_EXACT_BF16 = 2, /* 12b/w fold4 + plug_hi4 + plug_lo4 + sparse patch -> 0-ULP BF16 */
    FU_TIER3_EXACT_FP32 = 3  /* 28b/w Tier 2 + plug_fp32_tail16 -> 0-ULP FP32 */
} FuUnfoldTier;

typedef enum FuSourceDtype {
    FU_SRC_BF16 = 0,
    FU_SRC_FP32 = 1
} FuSourceDtype;

typedef enum FuModelFamily {
    FU_FAMILY_GENERIC = 0,
    FU_FAMILY_LLAMA   = 1,
    FU_FAMILY_PHI4    = 2,
    FU_FAMILY_QWEN3   = 3,
    FU_FAMILY_GEMMA4  = 4
} FuModelFamily;

/* 8-byte exact outlier/special IEEE patch for out-of-window (<0.6%) elements in column k */
typedef struct FuOutlierPatch8 {
    uint32_t row_idx;       /* Output row n in [0, N) */
    uint16_t exact_bf16;    /* Exact IEEE BF16 upper 16 bits [31:16] */
    uint16_t exact_fp32_lo; /* Exact IEEE FP32 lower 16 bits [15:0]  */
} FuOutlierPatch8;

FU_M4_STATIC_ASSERT(sizeof(FuOutlierPatch8) == 8, "FuOutlierPatch8 must be 8 bytes");

/* 64-byte aligned FUPIN01 binary tensor slab header */
typedef struct FuTensorHeader64 {
    char     magic[8];          /* "FUPIN01\0" */
    uint32_t version;           /* 1 */
    uint32_t source_dtype;      /* FuSourceDtype (0 = BF16, 1 = FP32) */
    uint32_t rows_n;            /* Logical output rows N */
    uint32_t cols_k;            /* Logical input channels K */
    uint32_t rows_n_pad;        /* Padded rows N_pad = (N + 63) & ~63 */
    uint32_t outlier_count;     /* Total FuOutlierPatch8 records across all K columns */
    uint64_t raw_source_bytes;  /* Uncompressed BF16 (2*N*K) or FP32 (4*N*K) byte size */
    uint64_t compressed_bytes;  /* Stored fold + plug + patch (+ optional IBP RLE) byte size */
    uint32_t ibp_rle_bytes;     /* Lossless IBP byte-plane RLE packed plug size (0 if raw slabs) */
    uint32_t model_family;      /* FuModelFamily invariant tag */
    uint32_t payload_crc32c;    /* Castagnoli CRC32C over encoded payload */
    uint32_t header_crc32c;     /* Castagnoli CRC32C over bytes [0..60) */
} FuTensorHeader64;

FU_M4_STATIC_ASSERT(sizeof(FuTensorHeader64) == 64, "FuTensorHeader64 must be 64 bytes");

/* In-memory column-major [K, N_pad] compressed matrix view */
typedef struct FuCompressedMatrix {
    FuTensorHeader64 header;
    uint8_t         *e_max;             /* [K] per-column biased exponent anchor in [7, 254] */
    uint8_t         *fold4;             /* [K * (N_pad / 2)] packed lo_then_hi 4-bit navigable fold */
    uint8_t         *plug_hi4;          /* [K * (N_pad / 2)] packed lo_then_hi 4-bit Plane 1 */
    uint8_t         *plug_lo4;          /* [K * (N_pad / 2)] packed lo_then_hi 4-bit Plane 2 */
    uint16_t        *plug_fp32_tail16;  /* [K * N_pad] 16-bit Plane 3 (NULL when source_dtype == BF16) */
    uint32_t        *col_patch_ptr;     /* [K + 1] CSR offsets into patches[] */
    FuOutlierPatch8 *patches;           /* [outlier_count] sorted by (k, row_idx) */
    uint8_t         *ibp_packed_plugs;  /* [ibp_rle_bytes] lossless RLE-packed plug stream for RAM/disk */
} FuCompressedMatrix;

/* Pure bitwise IEEE helpers (shared across Host C/C++ and CUDA Device kernels) */
FU_HOST_DEV static inline uint32_t fu_pad_rows64(uint32_t rows_n) {
    return (rows_n + (FU_ROW_PAD_MULTIPLE - 1U)) & ~(FU_ROW_PAD_MULTIPLE - 1U);
}

FU_HOST_DEV static inline float fu_u32_to_f32(uint32_t u) {
    float f = 0.0f;
    memcpy(&f, &u, sizeof(float));
    return f;
}

FU_HOST_DEV static inline uint32_t fu_f32_to_u32(float f) {
    uint32_t u = 0U;
    memcpy(&u, &f, sizeof(uint32_t));
    return u;
}

FU_HOST_DEV static inline float fu_bf16_to_f32(uint16_t b) {
    return fu_u32_to_f32(((uint32_t)b) << 16U);
}

FU_HOST_DEV static inline uint8_t fu_get_nibble(const uint8_t *packed_col, uint32_t row_n) {
    uint8_t byte_val = packed_col[row_n >> 1U];
    return (row_n & 1U) ? (uint8_t)((byte_val >> 4U) & 0x0FU) : (uint8_t)(byte_val & 0x0FU);
}

FU_HOST_DEV static inline void fu_set_nibble(uint8_t *packed_col, uint32_t row_n, uint8_t nib) {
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
FU_HOST_DEV static inline uint32_t fu_inflate_inline_u32(
    uint8_t  e_anchor,
    uint8_t  fold4,
    uint8_t  hi4,
    uint8_t  lo4,
    uint16_t fp32_tail16,
    int      tier
) {
    uint32_t sign = ((uint32_t)(fold4 >> 3U) & 1U) << 31U;
    uint8_t  code3 = (uint8_t)(fold4 & 0x07U);

    if (code3 < 7U) {
        uint32_t exp = (uint32_t)(e_anchor - code3);
        uint32_t man7 = 0U;
        uint32_t lo16 = 0U;
        if (tier >= (int)FU_TIER1_PROG_8B) {
            man7 = ((uint32_t)(hi4 & 0x0FU)) << 3U;
        }
        if (tier >= (int)FU_TIER2_EXACT_BF16) {
            man7 |= (uint32_t)(lo4 & 0x07U);
        }
        if (tier >= (int)FU_TIER3_EXACT_FP32) {
            lo16 = (uint32_t)fp32_tail16;
        }
        return sign | (exp << 23U) | (man7 << 16U) | lo16;
    }

    /* code3 == 7: either exact +-0.0f (hi4 == 0 && lo4 == 0), extended 14-octave Tier-1 normal
     * (1 <= hi4 <= 14 when e_anchor >= 6 + hi4), or patched exact value in Tier 2 / Tier 3. */
    if (tier >= (int)FU_TIER1_PROG_8B && hi4 >= 1U && hi4 <= 14U) {
        uint32_t sub = 6U + (uint32_t)hi4;
        if ((uint32_t)e_anchor > sub) {
            uint32_t exp_ext = (uint32_t)e_anchor - sub;
            return sign | (exp_ext << 23U);
        }
    }
    return sign; /* +-0.0f (overwritten at Tier 2 / Tier 3 if an outlier patch exists for (k, n)) */
}

/* Host C++20 Codec API */
int fu_compress_bf16_matrix(
    const uint16_t            *weights_row_major, /* [N, K] row-major IEEE BF16 */
    uint32_t                   rows_n,
    uint32_t                   cols_k,
    FuModelFamily              family,
    FuCompressedMatrix        *out_mat,
    FuCausalBitLedgerRecord64 *out_m4
);

int fu_compress_fp32_matrix(
    const float               *weights_row_major, /* [N, K] row-major IEEE FP32 */
    uint32_t                   rows_n,
    uint32_t                   cols_k,
    FuModelFamily              family,
    FuCompressedMatrix        *out_mat,
    FuCausalBitLedgerRecord64 *out_m4
);

int fu_decompress_matrix_fp32(
    const FuCompressedMatrix *mat,
    FuUnfoldTier              tier,
    uint32_t                 *out_u32_row_major /* [N, K] raw IEEE FP32 bits */
);

int fu_decompress_matrix_bf16(
    const FuCompressedMatrix *mat,
    FuUnfoldTier              tier,
    uint16_t                 *out_bf16_row_major /* [N, K] raw IEEE BF16 bits */
);

/* Lossless Invariant Byte-Plane RLE (IBP) packer/unpacker for system-RAM & disk transit */
size_t fu_ibp_rle_compress(const uint8_t *src, size_t src_len, uint8_t *dst, size_t dst_cap);
int    fu_ibp_rle_decompress(const uint8_t *src, size_t src_len, uint8_t *dst, size_t expected_len);

/* Safe non-system-temp FUPIN01 file serialization */
int  fu_is_forbidden_temp_path(const char *path);
int  fu_save_fupin01_file(const char *path, const FuCompressedMatrix *mat);
int  fu_load_fupin01_file(const char *path, FuCompressedMatrix *out_mat);
void fu_free_compressed_matrix(FuCompressedMatrix *mat);

#ifdef __cplusplus
}
#endif

#endif /* FOLD_UNFOLD_FORMAT_H */
