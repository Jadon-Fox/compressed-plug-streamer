/* htile_unfold_inflate.cu — Boundary-2 GPU 4-Tier Bitplane Inflate & Persistent-Accumulator GEMV.
 *
 * Targets both Ampere sm_86 (Ms-2080 RTX 3060) and Turing sm_75 (dl380-gen10 RTX 2080).
 * - Coalesced [K, N_pad] column-major warp loads (>= 16 B/warp, 32 B GDDR6 sector aligned).
 * - RI-004 deterministic column-invariant accumulation k = 0..K-1 into persistent FP32 registers.
 * - G2_WARP_LEADER_GATE_SHMEM PTX %clock64 telemetry (lane 0 only, <= 38 sm_86 regs, 0 spills,
 *   zero wall-clock calls).
 */
#include "fold_unfold_topology.h"
#include <cuda_runtime.h>

#define FU_HTILE_BLOCK_THREADS 256
#define FU_HTILE_WARPS_PER_BLK (FU_HTILE_BLOCK_THREADS / 32)

/* Device descriptor per input channel k (64 bytes = 2 GDDR6 sectors / 1 CPU cacheline) */
struct alignas(64) FuDeviceColDesc64 {
    const uint8_t         *hi4_col;     /* NULL if tier < T1 */
    const uint8_t         *lo4_col;     /* NULL if tier < T2 */
    const uint16_t        *tail16_col;  /* NULL if tier < T3 */
    const FuOutlierPatch8 *patches_col; /* NULL if tier < T2 or patch_count == 0 */
    uint16_t               patch_count;
    uint8_t                tier;
    uint8_t                e_anchor;
    uint32_t               pad_u32;
    uint64_t               pad_u64[3];
};

static_assert(sizeof(FuDeviceColDesc64) == 64, "FuDeviceColDesc64 must be 64 bytes");

/* Uniform-tier direct Boundary-2 H-TILE inflate + GEMV kernel with G2 %clock64 epilogue */
__global__ __launch_bounds__(FU_HTILE_BLOCK_THREADS, 4)
void fu_htile_direct_gemv_kernel(
    const uint8_t         * __restrict__ d_e_max,
    const uint8_t         * __restrict__ d_fold4,
    const uint8_t         * __restrict__ d_hi4,
    const uint8_t         * __restrict__ d_lo4,
    const uint16_t        * __restrict__ d_tail16,
    const uint32_t        * __restrict__ d_col_patch_ptr,
    const FuOutlierPatch8 * __restrict__ d_patches,
    const float           * __restrict__ d_x,
    float                 * __restrict__ d_y,
    uint64_t              * __restrict__ d_block_clocks,
    uint32_t               rows_n,
    uint32_t               cols_k,
    uint32_t               rows_n_pad,
    int                    tier
) {
    __shared__ uint64_t s_warp_clocks[FU_HTILE_WARPS_PER_BLK];
    const uint32_t tid = threadIdx.x;
    const uint32_t lane = tid & 31U;
    const uint32_t warp_id = tid >> 5U;

    uint64_t clk_start = 0ULL;
    if (lane == 0U) {
        clk_start = static_cast<uint64_t>(clock64());
    }

    const uint32_t row_n = blockIdx.x * FU_HTILE_BLOCK_THREADS + tid;
    const uint32_t col_nib_bytes = rows_n_pad >> 1U;
    float acc = 0.0f;

    if (row_n < rows_n) {
        const uint32_t byte_off = row_n >> 1U;
        const uint32_t nib_shift = (row_n & 1U) << 2U;

        for (uint32_t k = 0; k < cols_k; ++k) {
            const float xk = d_x[k];
            const size_t base_nib = static_cast<size_t>(k) * col_nib_bytes + byte_off;
            const uint8_t f4 = (d_fold4[base_nib] >> nib_shift) & 0x0FU;
            const uint8_t h4 = (tier >= (int)FU_TIER1_PROG_8B && d_hi4)
                ? ((d_hi4[base_nib] >> nib_shift) & 0x0FU) : 0U;
            const uint8_t l4 = (tier >= (int)FU_TIER2_EXACT_BF16 && d_lo4)
                ? ((d_lo4[base_nib] >> nib_shift) & 0x0FU) : 0U;
            const uint16_t t16 = (tier >= (int)FU_TIER3_EXACT_FP32 && d_tail16)
                ? d_tail16[static_cast<size_t>(k) * rows_n_pad + row_n] : 0U;

            uint32_t w_u32 = fu_inflate_inline_u32(d_e_max[k], f4, h4, l4, t16, tier);

            /* Apply exact outlier patch only when code3 == 7 and non-zero marker (hi4 in 1..15) is set */
            if (tier >= (int)FU_TIER2_EXACT_BF16 && (f4 & 0x07U) == 7U && h4 != 0U &&
                d_col_patch_ptr && d_patches) {
                const uint32_t pb = d_col_patch_ptr[k];
                const uint32_t pe = d_col_patch_ptr[k + 1U];
                /* Binary search sorted row_idx in [pb, pe) */
                uint32_t lo = pb, hi = pe;
                while (lo < hi) {
                    uint32_t mid = lo + ((hi - lo) >> 1U);
                    uint32_t r = d_patches[mid].row_idx;
                    if (r < row_n) lo = mid + 1U;
                    else hi = mid;
                }
                if (lo < pe && d_patches[lo].row_idx == row_n) {
                    w_u32 = static_cast<uint32_t>(d_patches[lo].exact_bf16) << 16U;
                    if (tier >= (int)FU_TIER3_EXACT_FP32) {
                        w_u32 |= static_cast<uint32_t>(d_patches[lo].exact_fp32_lo);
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
        for (uint32_t w = 0; w < FU_HTILE_WARPS_PER_BLK; ++w) {
            if (s_warp_clocks[w] > max_clk) max_clk = s_warp_clocks[w];
        }
        d_block_clocks[blockIdx.x] = max_clk;
    }
}

/* Streamed per-channel heterogeneous-tier persistent-accumulator kernel (used by FuGpuStreamer) */
__global__ __launch_bounds__(FU_HTILE_BLOCK_THREADS, 4)
void fu_streamed_htile_gemv_kernel(
    const uint8_t            * __restrict__ d_fold4_base,
    const FuDeviceColDesc64  * __restrict__ d_col_descs,
    const float              * __restrict__ d_x,
    float                    * __restrict__ d_y_accum,
    uint64_t                 * __restrict__ d_block_clocks,
    uint32_t                  rows_n,
    uint32_t                  cols_k,
    uint32_t                  rows_n_pad,
    int                       zero_accum_first
) {
    __shared__ uint64_t s_warp_clocks[FU_HTILE_WARPS_PER_BLK];
    const uint32_t tid = threadIdx.x;
    const uint32_t lane = tid & 31U;
    const uint32_t warp_id = tid >> 5U;

    uint64_t clk_start = 0ULL;
    if (lane == 0U) {
        clk_start = static_cast<uint64_t>(clock64());
    }

    const uint32_t row_n = blockIdx.x * FU_HTILE_BLOCK_THREADS + tid;
    const uint32_t col_nib_bytes = rows_n_pad >> 1U;
    float acc = 0.0f;

    if (row_n < rows_n) {
        if (!zero_accum_first) {
            acc = d_y_accum[row_n];
        }
        const uint32_t byte_off = row_n >> 1U;
        const uint32_t nib_shift = (row_n & 1U) << 2U;

        for (uint32_t k = 0; k < cols_k; ++k) {
            const FuDeviceColDesc64 desc = d_col_descs[k];
            const int tier = static_cast<int>(desc.tier);
            const float xk = d_x[k];
            const uint8_t *fold_col = d_fold4_base + static_cast<size_t>(k) * col_nib_bytes;
            const uint8_t f4 = (fold_col[byte_off] >> nib_shift) & 0x0FU;
            const uint8_t h4 = (tier >= (int)FU_TIER1_PROG_8B && desc.hi4_col)
                ? ((desc.hi4_col[byte_off] >> nib_shift) & 0x0FU) : 0U;
            const uint8_t l4 = (tier >= (int)FU_TIER2_EXACT_BF16 && desc.lo4_col)
                ? ((desc.lo4_col[byte_off] >> nib_shift) & 0x0FU) : 0U;
            const uint16_t t16 = (tier >= (int)FU_TIER3_EXACT_FP32 && desc.tail16_col)
                ? desc.tail16_col[row_n] : 0U;

            uint32_t w_u32 = fu_inflate_inline_u32(desc.e_anchor, f4, h4, l4, t16, tier);

            if (tier >= (int)FU_TIER2_EXACT_BF16 && (f4 & 0x07U) == 7U && h4 != 0U &&
                desc.patches_col && desc.patch_count > 0U) {
                uint32_t lo = 0U, hi = desc.patch_count;
                while (lo < hi) {
                    uint32_t mid = lo + ((hi - lo) >> 1U);
                    uint32_t r = desc.patches_col[mid].row_idx;
                    if (r < row_n) lo = mid + 1U;
                    else hi = mid;
                }
                if (lo < desc.patch_count && desc.patches_col[lo].row_idx == row_n) {
                    w_u32 = static_cast<uint32_t>(desc.patches_col[lo].exact_bf16) << 16U;
                    if (tier >= (int)FU_TIER3_EXACT_FP32) {
                        w_u32 |= static_cast<uint32_t>(desc.patches_col[lo].exact_fp32_lo);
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
        for (uint32_t w = 0; w < FU_HTILE_WARPS_PER_BLK; ++w) {
            if (s_warp_clocks[w] > max_clk) max_clk = s_warp_clocks[w];
        }
        d_block_clocks[blockIdx.x] = max_clk;
    }
}

/* Export kernel launch helper for streaming_topology.cu */
int fu_launch_streamed_htile_kernel(
    cudaStream_t             stream,
    const uint8_t           *d_fold4_base,
    const FuDeviceColDesc64 *d_col_descs,
    const float             *d_x,
    float                   *d_y_accum,
    uint64_t                *d_block_clocks,
    uint32_t                 rows_n,
    uint32_t                 cols_k,
    uint32_t                 rows_n_pad,
    int                      zero_accum_first
) {
    const uint32_t grid = (rows_n + FU_HTILE_BLOCK_THREADS - 1U) / FU_HTILE_BLOCK_THREADS;
    fu_streamed_htile_gemv_kernel<<<grid, FU_HTILE_BLOCK_THREADS, 0, stream>>>(
        d_fold4_base,
        d_col_descs,
        d_x,
        d_y_accum,
        d_block_clocks,
        rows_n,
        cols_k,
        rows_n_pad,
        zero_accum_first
    );
    return (cudaGetLastError() == cudaSuccess) ? 0 : -1;
}

extern "C" int fu_gpu_htile_inflate_gemv_direct(
    const FuCompressedMatrix  *mat,
    const float               *h_x,
    FuUnfoldTier               uniform_tier,
    float                     *h_y_out,
    FuCausalBitLedgerRecord64 *out_m4
) {
    if (!mat || !h_x || !h_y_out) return -1;
    const uint32_t rows_n = mat->header.rows_n;
    const uint32_t cols_k = mat->header.cols_k;
    const uint32_t n_pad  = mat->header.rows_n_pad;
    const size_t total_nib = static_cast<size_t>(cols_k) * static_cast<size_t>(n_pad / 2U);
    const size_t total_tail = static_cast<size_t>(cols_k) * static_cast<size_t>(n_pad);
    const uint32_t grid = (rows_n + FU_HTILE_BLOCK_THREADS - 1U) / FU_HTILE_BLOCK_THREADS;

    uint8_t *d_emax = nullptr, *d_f4 = nullptr, *d_h4 = nullptr, *d_l4 = nullptr;
    uint16_t *d_t16 = nullptr;
    uint32_t *d_pptr = nullptr;
    FuOutlierPatch8 *d_patches = nullptr;
    float *d_x = nullptr, *d_y = nullptr;
    uint64_t *d_clks = nullptr;

    if (cudaMalloc(&d_emax, cols_k) != cudaSuccess ||
        cudaMalloc(&d_f4, total_nib) != cudaSuccess ||
        cudaMalloc(&d_x, cols_k * sizeof(float)) != cudaSuccess ||
        cudaMalloc(&d_y, rows_n * sizeof(float)) != cudaSuccess ||
        cudaMalloc(&d_clks, grid * sizeof(uint64_t)) != cudaSuccess) {
        cudaFree(d_emax); cudaFree(d_f4); cudaFree(d_x); cudaFree(d_y); cudaFree(d_clks);
        return -2;
    }

    cudaMemcpy(d_emax, mat->e_max, cols_k, cudaMemcpyHostToDevice);
    cudaMemcpy(d_f4, mat->fold4, total_nib, cudaMemcpyHostToDevice);
    cudaMemcpy(d_x, h_x, cols_k * sizeof(float), cudaMemcpyHostToDevice);

    if (uniform_tier >= FU_TIER1_PROG_8B) {
        cudaMalloc(&d_h4, total_nib);
        cudaMemcpy(d_h4, mat->plug_hi4, total_nib, cudaMemcpyHostToDevice);
    }
    if (uniform_tier >= FU_TIER2_EXACT_BF16) {
        cudaMalloc(&d_l4, total_nib);
        cudaMemcpy(d_l4, mat->plug_lo4, total_nib, cudaMemcpyHostToDevice);
        cudaMalloc(&d_pptr, (static_cast<size_t>(cols_k) + 1U) * sizeof(uint32_t));
        cudaMemcpy(d_pptr, mat->col_patch_ptr, (static_cast<size_t>(cols_k) + 1U) * sizeof(uint32_t), cudaMemcpyHostToDevice);
        if (mat->header.outlier_count > 0U && mat->patches) {
            cudaMalloc(&d_patches, mat->header.outlier_count * sizeof(FuOutlierPatch8));
            cudaMemcpy(d_patches, mat->patches, mat->header.outlier_count * sizeof(FuOutlierPatch8), cudaMemcpyHostToDevice);
        }
    }
    if (uniform_tier >= FU_TIER3_EXACT_FP32 && mat->plug_fp32_tail16) {
        cudaMalloc(&d_t16, total_tail * sizeof(uint16_t));
        cudaMemcpy(d_t16, mat->plug_fp32_tail16, total_tail * sizeof(uint16_t), cudaMemcpyHostToDevice);
    }

    fu_htile_direct_gemv_kernel<<<grid, FU_HTILE_BLOCK_THREADS>>>(
        d_emax, d_f4, d_h4, d_l4, d_t16, d_pptr, d_patches,
        d_x, d_y, d_clks, rows_n, cols_k, n_pad, static_cast<int>(uniform_tier)
    );
    cudaError_t err = cudaDeviceSynchronize();
    if (err != cudaSuccess) {
        cudaFree(d_emax); cudaFree(d_f4); cudaFree(d_h4); cudaFree(d_l4);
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
        const uint64_t planes = (uniform_tier == FU_TIER0_FOLD_4B) ? 1ULL
                              : (uniform_tier == FU_TIER1_PROG_8B) ? 2ULL
                              : (uniform_tier == FU_TIER2_EXACT_BF16) ? 3ULL : 7ULL;
        const uint64_t sector_bytes = static_cast<uint64_t>(cols_k) * static_cast<uint64_t>(n_pad / 2U) * planes;
        const uint64_t payload_bits = static_cast<uint64_t>(rows_n) * static_cast<uint64_t>(cols_k) * 4ULL * planes;
        fu_m4_pack_and_seal(
            out_m4,
            static_cast<uint64_t>(cols_k) * 8ULL,
            payload_bits,
            ((sector_bytes + 31ULL) / 32ULL) * 256ULL,
            0ULL,
            static_cast<uint64_t>(rows_n) * 32ULL,
            max_clks,
            fu_m4_fnv1a32(FU_M4_MECH_HTILE_INFLATE_STR),
            0x0201U,
            FU_M4_POLARITY_PLUS1,
            static_cast<uint8_t>(FU_M4_FLAG_MVE_NOT_METER_LOCK | FU_M4_FLAG_GPU_32B_SECTOR | FU_M4_CLOCK_GPU_SM_CLOCK64),
            0U
        );
    }

    cudaFree(d_emax); cudaFree(d_f4); cudaFree(d_h4); cudaFree(d_l4);
    cudaFree(d_t16); cudaFree(d_pptr); cudaFree(d_patches);
    cudaFree(d_x); cudaFree(d_y); cudaFree(d_clks);
    return 0;
}
