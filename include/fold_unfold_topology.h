/* fold_unfold_topology.h — Two-Boundary RAM-to-VRAM Streaming Topology & 3-Zone Pool ABI.
 *
 * Boundary 1 (Pinned Host DDR4 -> Bounded Moving GPU VRAM Working Set <= B):
 *   - Regime 1 (RESIDENT_FOLD): Navigable 4-bit fold stays in VRAM; progressive plugs stream
 *     from pinned system RAM into the WAYS=16 set-associative CacheArena + conflict-free
 *     linear spill_arena via 0-SM Copy-Engine cudaMemcpyAsync (cudaEventDisableTiming).
 *   - Regime 2 (MASSIVE_SPLIT_ROLLING_FOLD): For models whose 4-bit fold exceeds VRAM
 *     (e.g. 14B-70B+ on 8 GB sm_75 / 12 GB sm_86), BOTH fold slabs and progressive plugs live
 *     in pinned host DDR4 and double-buffer through a bounded rolling fold ring + plug arena
 *     under a strict hard VRAM <= B ceiling.
 *   - 3-Zone Partitioning:
 *     * Zone 1A: Resident early layers + attention qkv/o folds.
 *     * Zone 1B: WAYS=16 set-associative CacheArena + conflict-free linear spill_arena
 *                (guarantees pin_conflicts == 0 and 0 mid-token host syncs).
 *     * Zone 2 : Canonical KV + isolated disposable preview KV + chunked head.
 *     * Zone 3 : Double-buffered rolling MLP fold ring + async H2D DMA staging.
 *
 * Boundary 2 (GPU VRAM -> Shared Memory / Warp Registers / Tensor Cores):
 *   - [K, N_pad] warp-coalesced >= 16 B/warp (32 B GDDR6 sector) inflate into persistent
 *     FP32 accumulators A_{k+1} = A_k + X_k(F_k + Delta_k), releasing plug slots immediately
 *     before nonlinear deadlines (RMSNorm, softmax, SwiGLU).
 */
#ifndef FOLD_UNFOLD_TOPOLOGY_H
#define FOLD_UNFOLD_TOPOLOGY_H

#include <stddef.h>
#include <stdint.h>
#include "fold_unfold_format.h"

#ifdef __cplusplus
extern "C" {
#endif

#define FU_CACHE_WAYS           16U
#define FU_DEFAULT_CACHE_SETS   32U
#define FU_ROLLING_FOLD_SLOTS   2U   /* Double-buffered Zone 3 rolling fold ring */

typedef enum FuSplitRegime {
    FU_REGIME1_RESIDENT_FOLD       = 1, /* Fold resident in VRAM; plugs streamed from DDR4 */
    FU_REGIME2_MASSIVE_ROLLING_ALL = 2  /* Both fold & plugs in DDR4; rolling ring VRAM <= B */
} FuSplitRegime;

typedef struct FuChannelPlanEntry {
    uint32_t     col_k;      /* Input channel index k in [0, K) */
    FuUnfoldTier tier;       /* Selected progressive bitplane tier (T0..T3) */
} FuChannelPlanEntry;

typedef struct FuStreamingTelemetry {
    uint64_t vram_budget_bytes;          /* Enforced hard ceiling B */
    uint64_t peak_vram_allocated_bytes;  /* Measured device bytes allocated (must be <= B) */
    uint64_t h2d_fresh_bytes_transferred;/* Fresh pinned-RAM -> VRAM DMA bytes */
    uint64_t cache_hits;                 /* Channels served directly from WAYS=16 CacheArena */
    uint64_t cache_misses;               /* Channels transferred via 0-SM async DMA */
    uint64_t spill_arena_allocs;         /* Conflict-overflow channels routed cleanly to spill_arena */
    uint64_t pin_conflicts;              /* Must equal 0 (eliminated by WAYS=16 + spill_arena) */
    uint64_t mid_token_host_syncs;       /* Must equal 0 (only final boundary event sync) */
    uint64_t gpu_active_clocks;          /* Summed PTX %clock64 warp-leader ticks */
    FuCausalBitLedgerRecord64 m4_dma;    /* Sealed Schema M4 record for Boundary-1 H2D DMA */
    FuCausalBitLedgerRecord64 m4_inflate;/* Sealed Schema M4 record for Boundary-2 GPU inflate */
} FuStreamingTelemetry;

typedef struct FuGpuStreamer FuGpuStreamer;

/* Create/destroy bounded-VRAM GPU streamer enforcing vram_budget_bytes <= B */
int fu_gpu_streamer_create(
    FuSplitRegime   regime,
    uint32_t        max_rows_n_pad,
    uint32_t        num_sets,
    uint32_t        spill_capacity_cols,
    int             enable_fp32_tail,
    uint64_t        vram_budget_bytes,
    FuGpuStreamer **out_streamer
);

void fu_gpu_streamer_destroy(FuGpuStreamer *st);

/* Register a compressed matrix into pinned host DDR4 (and VRAM fold if Regime 1) */
typedef struct FuRegisteredLayer FuRegisteredLayer;

int fu_gpu_register_layer(
    FuGpuStreamer            *st,
    uint16_t                  layer_id,
    const FuCompressedMatrix *mat,
    FuRegisteredLayer       **out_layer
);

void fu_gpu_unregister_layer(FuGpuStreamer *st, FuRegisteredLayer *layer);

/* Execute one decoupled async prefetch + persistent-accumulator unfold GEMV/GEMM cycle:
 *   y[n] = sum_{k=0}^{K-1} x[k] * W_reconstructed(tier(k))[n, k]
 * Plug buffers are evicted/unpinned immediately before returning to the nonlinear deadline. */
int fu_gpu_execute_streamed_linear(
    FuGpuStreamer             *st,
    FuRegisteredLayer         *layer,
    const float               *d_x_in,          /* [K] device input activation */
    const FuChannelPlanEntry  *channel_plan,    /* [plan_count] pointed channels & plane tiers */
    uint32_t                   plan_count,
    FuUnfoldTier               background_tier, /* Tier for unpointed channels (typically FOLD_4B) */
    float                     *d_y_accum,       /* [N] persistent FP32 output accumulator */
    int                        zero_accum_first,
    FuStreamingTelemetry      *out_telemetry
);

/* Direct stateless GPU 4-tier inflate + GEMV kernel entrypoint (Boundary 2 verification) */
int fu_gpu_htile_inflate_gemv_direct(
    const FuCompressedMatrix  *mat,
    const float               *h_x,             /* [K] host input vector */
    FuUnfoldTier               uniform_tier,
    float                     *h_y_out,         /* [N] host FP32 output */
    FuCausalBitLedgerRecord64 *out_m4
);

#ifdef __cplusplus
}
#endif

#endif /* FOLD_UNFOLD_TOPOLOGY_H */
