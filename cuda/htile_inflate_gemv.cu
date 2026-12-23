/* htile_inflate_gemv.cu — Boundary-2 GPU In-Layer Baked + 4-Tier Bitplane Inflate GEMV.
 *
 * Targets both Ampere sm_86 (Ms-2080 RTX 3060) and Turing sm_75 (dl380-gen10 RTX 2080).
 * - In-layer baked columns (bit 31 of col_map[k] == 1) execute natively from the layer's baked
 *   BF16/FP32 slab in 1 coalesced read -> __fmaf_rn (0 plugs, 0 patches, 0 descriptors, 0 cache).
 * - Folded columns (bit 31 == 0) read a compact 4-byte uint32_t plug-slot word (or NULL on draft
 *   for 0 descriptor H2D bytes!).
 * - RI-004 deterministic column-invariant accumulation k = 0..K-1 into persistent FP32 registers.
 * - G2_WARP_LEADER_GATE_SHMEM PTX %clock64 telemetry (lane 0 only, <= 38 regs, 0 spills).
 */
#include "cps_topology.h"
#include <cuda_runtime.h>

#define CPS_HTILE_BLOCK_THREADS 256
#define CPS_HTILE_WARPS_PER_BLK (CPS_HTILE_BLOCK_THREADS / 32)
#define CPS_MAX_PATCHES_PER_SLOT 64U

struct CpsArenaDevicePtrs {
    const uint8_t          *d_cache_hi4;
    const uint8_t          *d_cache_lo4;
    const uint16_t         *d_cache_tail16;
    const CpsOutlierPatch8 *d_cache_patches;
    const uint8_t          *d_spill_hi4;
    const uint8_t          *d_spill_lo4;
    const uint16_t         *d_spill_tail16;
    const CpsOutlierPatch8 *d_spill_patches;
    uint32_t                slot_col_nib;
    uint32_t                slot_rows_n_pad;
};

__global__ __launch_bounds__(CPS_HTILE_BLOCK_THREADS)
void cps_htile_direct_gemv_kernel(
    const uint32_t         * __restrict__ d_col_map,
    const uint16_t         * __restrict__ d_baked_bf16,
    const uint32_t         * __restrict__ d_baked_fp32,
    const uint8_t          * __restrict__ d_e_max,
    const uint8_t          * __restrict__ d_base4,
    const uint8_t          * __restrict__ d_hi4,
    const uint8_t          * __restrict__ d_lo4,
    const uint16_t         * __restrict__ d_tail16,
    const uint32_t         * __restrict__ d_col_patch_ptr,
    const CpsOutlierPatch8 * __restrict__ d_patches,
    const float            * __restrict__ d_x,
    float                  * __restrict__ d_y,
    uint64_t               * __restrict__ d_block_clocks,
    uint32_t                rows_n,
    uint32_t                cols_k,
    uint32_t                rows_n_pad,
    int                     is_fp32_source,
    int                     tier
) {
    __shared__ uint64_t s_warp_clocks[CPS_HTILE_WARPS_PER_BLK];
    const uint32_t tid = threadIdx.x;
    const uint32_t lane = tid & 31U;
    const uint32_t warp_id = tid >> 5U;

    uint64_t clk_start = 0ULL;
    if (lane == 0U) {
        clk_start = static_cast<uint64_t>(clock64());
    }

    const uint32_t row_n = blockIdx.x * CPS_HTILE_BLOCK_THREADS + tid;
    const uint32_t col_nib_bytes = rows_n_pad >> 1U;
    float acc = 0.0f;

    if (row_n < rows_n) {
        const uint32_t byte_off = row_n >> 1U;
        const uint32_t nib_shift = (row_n & 1U) << 2U;

        #pragma unroll 1
        for (uint32_t k = 0; k < cols_k; ++k) {
            const float xk = d_x[k];
            const uint32_t cmap = d_col_map[k];
            uint32_t w_u32 = 0U;

            if (CPS_COL_IS_BAKED(cmap)) {
                const size_t b_off = static_cast<size_t>(CPS_COL_SLOT_INDEX(cmap)) * rows_n_pad + row_n;
                w_u32 = is_fp32_source ? d_baked_fp32[b_off]
                                       : (static_cast<uint32_t>(d_baked_bf16[b_off]) << 16U);
            } else {
                const uint32_t f = cmap;
                const size_t base_nib = static_cast<size_t>(f) * col_nib_bytes + byte_off;
                const uint8_t b4 = (d_base4[base_nib] >> nib_shift) & 0x0FU;
                const uint8_t h4 = (tier >= (int)CPS_TIER1_PROG_8B && d_hi4)
                    ? ((d_hi4[base_nib] >> nib_shift) & 0x0FU) : 0U;
                const uint8_t l4 = (tier >= (int)CPS_TIER2_EXACT_BF16 && d_lo4)
                    ? ((d_lo4[base_nib] >> nib_shift) & 0x0FU) : 0U;
                const uint16_t t16 = (tier >= (int)CPS_TIER3_EXACT_FP32 && d_tail16)
                    ? d_tail16[static_cast<size_t>(f) * rows_n_pad + row_n] : 0U;

                w_u32 = cps_inflate_inline_u32(d_e_max[f], b4, h4, l4, t16, tier);

                if (tier >= (int)CPS_TIER2_EXACT_BF16 && (b4 & 0x07U) == 7U && h4 != 0U &&
                    d_col_patch_ptr && d_patches) {
                    const uint32_t pb = d_col_patch_ptr[f];
                    const uint32_t pe = d_col_patch_ptr[f + 1U];
                    uint32_t lo = pb, hi = pe;
                    while (lo < hi) {
                        uint32_t mid = lo + ((hi - lo) >> 1U);
                        uint32_t r = d_patches[mid].row_idx;
                        if (r < row_n) lo = mid + 1U;
                        else hi = mid;
                    }
                    if (lo < pe && d_patches[lo].row_idx == row_n) {
                        w_u32 = static_cast<uint32_t>(d_patches[lo].exact_bf16) << 16U;
                        if (tier >= (int)CPS_TIER3_EXACT_FP32) {
                            w_u32 |= static_cast<uint32_t>(d_patches[lo].exact_fp32_lo);
                        }
                    }
                }
            }

            acc = __fmaf_rn(xk, __uint_as_float(w_u32), acc);
        }
        d_y[row_n] = acc;
    }

    if (lane == 0U) {
        uint64_t clk_end = static_cast<uint64_t>(clock64());
        s_warp_clocks[warp_id] = (clk_end >= clk_start) ? (clk_end - clk_start) : 0ULL;
    }
    __syncthreads();
    if (tid == 0U && d_block_clocks) {
        uint64_t max_clk = 0ULL;
        for (uint32_t w = 0; w < CPS_HTILE_WARPS_PER_BLK; ++w) {
            if (s_warp_clocks[w] > max_clk) max_clk = s_warp_clocks[w];
        }
        d_block_clocks[blockIdx.x] = max_clk;
    }
}

__global__ __launch_bounds__(CPS_HTILE_BLOCK_THREADS)
void cps_streamed_htile_gemv_kernel(
    const uint32_t     * __restrict__ d_col_map,
    const uint16_t     * __restrict__ d_baked_bf16,
    const uint32_t     * __restrict__ d_baked_fp32,
    const uint8_t      * __restrict__ d_e_max,
    const uint8_t      * __restrict__ d_base4_slab,
    const uint32_t     * __restrict__ d_fold_plug_words, /* [cols_fold] 4B words, or NULL on draft */
    CpsArenaDevicePtrs                arenas,
    const float        * __restrict__ d_x,
    float              * __restrict__ d_y_accum,
    uint64_t           * __restrict__ d_block_clocks,
    uint32_t                          rows_n,
    uint32_t                          cols_k,
    uint32_t                          rows_n_pad,
    int                               is_fp32_source,
    int                               zero_accum_first
) {
    __shared__ uint64_t s_warp_clocks[CPS_HTILE_WARPS_PER_BLK];
    const uint32_t tid = threadIdx.x;
    const uint32_t lane = tid & 31U;
    const uint32_t warp_id = tid >> 5U;

    uint64_t clk_start = 0ULL;
    if (lane == 0U) {
        clk_start = static_cast<uint64_t>(clock64());
    }

    const uint32_t row_n = blockIdx.x * CPS_HTILE_BLOCK_THREADS + tid;
    const uint32_t col_nib_bytes = rows_n_pad >> 1U;
    float acc = 0.0f;

    if (row_n < rows_n) {
        if (!zero_accum_first) {
            acc = d_y_accum[row_n];
        }
        const uint32_t byte_off = row_n >> 1U;
        const uint32_t nib_shift = (row_n & 1U) << 2U;

        #pragma unroll 1
        for (uint32_t k = 0; k < cols_k; ++k) {
            const float xk = d_x[k];
            const uint32_t cmap = d_col_map[k];
            uint32_t w_u32 = 0U;

            if (CPS_COL_IS_BAKED(cmap)) {
                /* Direct in-layer native BF16/FP32 load — 0 plugs, 0 descriptors, 0 cache ways! */
                const size_t b_off = static_cast<size_t>(CPS_COL_SLOT_INDEX(cmap)) * rows_n_pad + row_n;
                w_u32 = is_fp32_source ? d_baked_fp32[b_off]
                                       : (static_cast<uint32_t>(d_baked_bf16[b_off]) << 16U);
            } else {
                const uint32_t f = cmap;
                const uint32_t pword = d_fold_plug_words ? d_fold_plug_words[f] : 0U;
                const int tier = static_cast<int>(pword & 0x03U);
                const uint8_t b4 = (d_base4_slab[static_cast<size_t>(f) * col_nib_bytes + byte_off] >> nib_shift) & 0x0FU;

                uint8_t  h4  = 0U;
                uint8_t  l4  = 0U;
                uint16_t t16 = 0U;
                const CpsOutlierPatch8 *patches_col = nullptr;
                uint32_t pcnt = 0U;

                if (tier >= (int)CPS_TIER1_PROG_8B) {
                    const uint32_t is_spill = (pword >> 2U) & 0x01U;
                    const size_t slot = static_cast<size_t>((pword >> 3U) & 0x1FFFFU);
                    const size_t slot_nib_off = slot * arenas.slot_col_nib + byte_off;
                    const uint8_t *hi_base = is_spill ? arenas.d_spill_hi4 : arenas.d_cache_hi4;
                    h4 = (hi_base[slot_nib_off] >> nib_shift) & 0x0FU;

                    if (tier >= (int)CPS_TIER2_EXACT_BF16) {
                        const uint8_t *lo_base = is_spill ? arenas.d_spill_lo4 : arenas.d_cache_lo4;
                        l4 = (lo_base[slot_nib_off] >> nib_shift) & 0x0FU;
                        pcnt = (pword >> 20U) & 0x0FFFU;
                        const CpsOutlierPatch8 *p_base = is_spill ? arenas.d_spill_patches : arenas.d_cache_patches;
                        patches_col = p_base + slot * CPS_MAX_PATCHES_PER_SLOT;
                    }
                    if (tier >= (int)CPS_TIER3_EXACT_FP32) {
                        const uint16_t *t_base = is_spill ? arenas.d_spill_tail16 : arenas.d_cache_tail16;
                        if (t_base) t16 = t_base[slot * arenas.slot_rows_n_pad + row_n];
                    }
                }

                w_u32 = cps_inflate_inline_u32(d_e_max[f], b4, h4, l4, t16, tier);

                if (tier >= (int)CPS_TIER2_EXACT_BF16 && (b4 & 0x07U) == 7U && h4 != 0U &&
                    patches_col && pcnt > 0U) {
                    uint32_t lo = 0U, hi = pcnt;
                    while (lo < hi) {
                        uint32_t mid = lo + ((hi - lo) >> 1U);
                        uint32_t r = patches_col[mid].row_idx;
                        if (r < row_n) lo = mid + 1U;
                        else hi = mid;
                    }
                    if (lo < pcnt && patches_col[lo].row_idx == row_n) {
                        w_u32 = static_cast<uint32_t>(patches_col[lo].exact_bf16) << 16U;
                        if (tier >= (int)CPS_TIER3_EXACT_FP32) {
                            w_u32 |= static_cast<uint32_t>(patches_col[lo].exact_fp32_lo);
                        }
                    }
                }
            }

            acc = __fmaf_rn(xk, __uint_as_float(w_u32), acc);
        }
        d_y_accum[row_n] = acc;
    }

    if (lane == 0U) {
        uint64_t clk_end = static_cast<uint64_t>(clock64());
        s_warp_clocks[warp_id] = (clk_end >= clk_start) ? (clk_end - clk_start) : 0ULL;
    }
    __syncthreads();
    if (tid == 0U && d_block_clocks) {
        uint64_t max_clk = 0ULL;
        for (uint32_t w = 0; w < CPS_HTILE_WARPS_PER_BLK; ++w) {
            if (s_warp_clocks[w] > max_clk) max_clk = s_warp_clocks[w];
        }
        d_block_clocks[blockIdx.x] = max_clk;
    }
}

int cps_launch_streamed_htile_kernel(
    cudaStream_t       stream,
    const uint32_t    *d_col_map,
    const uint16_t    *d_baked_bf16,
    const uint32_t    *d_baked_fp32,
    const uint8_t     *d_e_max,
    const uint8_t     *d_base4_slab,
    const uint32_t    *d_fold_plug_words,
    CpsArenaDevicePtrs arenas,
    const float       *d_x,
    float             *d_y_accum,
    uint64_t          *d_block_clocks,
    uint32_t           rows_n,
    uint32_t           cols_k,
    uint32_t           rows_n_pad,
    int                is_fp32_source,
    int                zero_accum_first
) {
    const uint32_t grid = (rows_n + CPS_HTILE_BLOCK_THREADS - 1U) / CPS_HTILE_BLOCK_THREADS;
    cps_streamed_htile_gemv_kernel<<<grid, CPS_HTILE_BLOCK_THREADS, 0, stream>>>(
        d_col_map,
        d_baked_bf16,
        d_baked_fp32,
        d_e_max,
        d_base4_slab,
        d_fold_plug_words,
        arenas,
        d_x,
        d_y_accum,
        d_block_clocks,
        rows_n,
        cols_k,
        rows_n_pad,
        is_fp32_source,
        zero_accum_first
    );
    return (cudaGetLastError() == cudaSuccess) ? 0 : -1;
}

extern "C" int cps_gpu_htile_inflate_gemv_direct(
    const CpsCompressedMatrix  *mat,
    const float                *h_x,
    CpsPlugTier                 uniform_tier,
    float                      *h_y_out,
    CpsCausalBitLedgerRecord64 *out_m4
) {
    if (!mat || !h_x || !h_y_out || !mat->col_map) return -1;
    const uint32_t rows_n    = mat->header.rows_n;
    const uint32_t cols_k    = mat->header.cols_k;
    const uint32_t baked_cnt = mat->header.baked_cols_count;
    const uint32_t fold_cnt  = cps_folded_cols_count(&mat->header);
    const uint32_t n_pad     = mat->header.rows_n_pad;
    const int is_fp32        = (mat->header.source_dtype == CPS_SRC_FP32) ? 1 : 0;
    const size_t total_nib   = static_cast<size_t>(fold_cnt) * static_cast<size_t>(n_pad / 2U);
    const size_t total_tail  = static_cast<size_t>(fold_cnt) * static_cast<size_t>(n_pad);
    const size_t baked_elems = static_cast<size_t>(baked_cnt) * static_cast<size_t>(n_pad);
    const uint32_t grid      = (rows_n + CPS_HTILE_BLOCK_THREADS - 1U) / CPS_HTILE_BLOCK_THREADS;

    uint32_t *d_cmap = nullptr, *d_baked_u32 = nullptr, *d_pptr = nullptr;
    uint16_t *d_baked_u16 = nullptr, *d_t16 = nullptr;
    uint8_t *d_emax = nullptr, *d_b4 = nullptr, *d_h4 = nullptr, *d_l4 = nullptr;
    CpsOutlierPatch8 *d_patches = nullptr;
    float *d_x = nullptr, *d_y = nullptr;
    uint64_t *d_clks = nullptr;

    if (cudaMalloc(&d_cmap, cols_k * sizeof(uint32_t)) != cudaSuccess ||
        cudaMalloc(&d_x, cols_k * sizeof(float)) != cudaSuccess ||
        cudaMalloc(&d_y, rows_n * sizeof(float)) != cudaSuccess ||
        cudaMalloc(&d_clks, grid * sizeof(uint64_t)) != cudaSuccess) {
        cudaFree(d_cmap); cudaFree(d_x); cudaFree(d_y); cudaFree(d_clks);
        return -2;
    }
    cudaMemcpy(d_cmap, mat->col_map, cols_k * sizeof(uint32_t), cudaMemcpyHostToDevice);
    cudaMemcpy(d_x, h_x, cols_k * sizeof(float), cudaMemcpyHostToDevice);

    if (baked_cnt > 0U) {
        if (is_fp32 && mat->baked_fp32) {
            cudaMalloc(&d_baked_u32, baked_elems * sizeof(uint32_t));
            cudaMemcpy(d_baked_u32, mat->baked_fp32, baked_elems * sizeof(uint32_t), cudaMemcpyHostToDevice);
        } else if (!is_fp32 && mat->baked_bf16) {
            cudaMalloc(&d_baked_u16, baked_elems * sizeof(uint16_t));
            cudaMemcpy(d_baked_u16, mat->baked_bf16, baked_elems * sizeof(uint16_t), cudaMemcpyHostToDevice);
        }
    }

    if (fold_cnt > 0U) {
        cudaMalloc(&d_emax, fold_cnt);
        cudaMalloc(&d_b4, total_nib);
        cudaMemcpy(d_emax, mat->e_max, fold_cnt, cudaMemcpyHostToDevice);
        cudaMemcpy(d_b4, mat->base4, total_nib, cudaMemcpyHostToDevice);

        if (uniform_tier >= CPS_TIER1_PROG_8B) {
            cudaMalloc(&d_h4, total_nib);
            cudaMemcpy(d_h4, mat->plug_hi4, total_nib, cudaMemcpyHostToDevice);
        }
        if (uniform_tier >= CPS_TIER2_EXACT_BF16) {
            cudaMalloc(&d_l4, total_nib);
            cudaMemcpy(d_l4, mat->plug_lo4, total_nib, cudaMemcpyHostToDevice);
            cudaMalloc(&d_pptr, (static_cast<size_t>(fold_cnt) + 1U) * sizeof(uint32_t));
            cudaMemcpy(d_pptr, mat->col_patch_ptr, (static_cast<size_t>(fold_cnt) + 1U) * sizeof(uint32_t), cudaMemcpyHostToDevice);
            if (mat->header.outlier_count > 0U && mat->patches) {
                cudaMalloc(&d_patches, mat->header.outlier_count * sizeof(CpsOutlierPatch8));
                cudaMemcpy(d_patches, mat->patches, mat->header.outlier_count * sizeof(CpsOutlierPatch8), cudaMemcpyHostToDevice);
            }
        }
        if (uniform_tier >= CPS_TIER3_EXACT_FP32 && mat->plug_fp32_tail16) {
            cudaMalloc(&d_t16, total_tail * sizeof(uint16_t));
            cudaMemcpy(d_t16, mat->plug_fp32_tail16, total_tail * sizeof(uint16_t), cudaMemcpyHostToDevice);
        }
    }

    cps_htile_direct_gemv_kernel<<<grid, CPS_HTILE_BLOCK_THREADS>>>(
        d_cmap, d_baked_u16, d_baked_u32, d_emax, d_b4, d_h4, d_l4, d_t16, d_pptr, d_patches,
        d_x, d_y, d_clks, rows_n, cols_k, n_pad, is_fp32, static_cast<int>(uniform_tier)
    );
    cudaError_t err = cudaDeviceSynchronize();
    if (err != cudaSuccess) {
        cudaFree(d_cmap); cudaFree(d_baked_u16); cudaFree(d_baked_u32);
        cudaFree(d_emax); cudaFree(d_b4); cudaFree(d_h4); cudaFree(d_l4);
        cudaFree(d_t16); cudaFree(d_pptr); cudaFree(d_patches);
        cudaFree(d_x); cudaFree(d_y); cudaFree(d_clks);
        return -3;
    }

    cudaMemcpy(h_y_out, d_y, rows_n * sizeof(float), cudaMemcpyDeviceToHost);

    uint64_t max_clks = 0ULL;
    uint64_t *h_clks = new uint64_t[grid];
    cudaMemcpy(h_clks, d_clks, grid * sizeof(uint64_t), cudaMemcpyDeviceToHost);
    for (uint32_t g = 0; g < grid; ++g) {
        if (h_clks[g] > max_clks) max_clks = h_clks[g];
    }
    delete[] h_clks;

    if (out_m4) {
        const uint64_t planes = (uniform_tier == CPS_TIER0_BASE_4B) ? 1ULL
                              : (uniform_tier == CPS_TIER1_PROG_8B) ? 2ULL
                              : (uniform_tier == CPS_TIER2_EXACT_BF16) ? 3ULL : 7ULL;
        const uint64_t baked_elem_b = is_fp32 ? 4ULL : 2ULL;
        const uint64_t sector_bytes = static_cast<uint64_t>(fold_cnt) * static_cast<uint64_t>(n_pad / 2U) * planes +
                                      static_cast<uint64_t>(baked_cnt) * static_cast<uint64_t>(n_pad) * baked_elem_b;
        const uint64_t payload_bits = static_cast<uint64_t>(rows_n) * static_cast<uint64_t>(fold_cnt) * 4ULL * planes +
                                      static_cast<uint64_t>(rows_n) * static_cast<uint64_t>(baked_cnt) * baked_elem_b * 8ULL;
        cps_m4_pack_and_seal(
            out_m4,
            static_cast<uint64_t>(cols_k) * 8ULL,
            payload_bits,
            ((sector_bytes + 31ULL) / 32ULL) * 256ULL,
            0ULL,
            static_cast<uint64_t>(rows_n) * 32ULL,
            max_clks,
            cps_m4_fnv1a32(CPS_M4_MECH_HTILE_INFLATE_STR),
            0x0201U,
            CPS_M4_POLARITY_PLUS1,
            static_cast<uint8_t>(CPS_M4_FLAG_MVE_NOT_METER_LOCK | CPS_M4_FLAG_GPU_32B_SECTOR | CPS_M4_CLOCK_GPU_SM_CLOCK64),
            0U
        );
    }

    cudaFree(d_cmap); cudaFree(d_baked_u16); cudaFree(d_baked_u32);
    cudaFree(d_emax); cudaFree(d_b4); cudaFree(d_h4); cudaFree(d_l4);
    cudaFree(d_t16); cudaFree(d_pptr); cudaFree(d_patches);
    cudaFree(d_x); cudaFree(d_y); cudaFree(d_clks);
    return 0;
}
