/* cps_topology.h — Two-Boundary RAM-to-VRAM Streaming Topology, 3-Zone Solver & 2-Bit SRRIP Pool.
 *
 * Boundary 1 (NUMA-Pinned Host DDR4 -> Bounded Moving GPU VRAM Working Set <= B):
 *   - CPS_REGIME1_RESIDENT_BASE: Navigable 4-bit base stays in VRAM; progressive plugs stream
 *     from pinned system RAM into the WAYS=16 2-bit SRRIP CacheArena + conflict-free linear
 *     SpillArena via 0-SM Copy-Engine cudaMemcpyAsync (cudaEventDisableTiming).
 *   - CPS_REGIME2_MASSIVE_ROLLING_ALL: For models whose 4-bit base exceeds VRAM
 *     (e.g., 14B-70B+ on 8 GB sm_75 / 12 GB sm_86), BOTH base slabs and progressive plugs live
 *     in pinned host DDR4 and double-buffer through a bounded rolling ring + plug arena under
 *     a strict hard VRAM <= B ceiling.
 *   - CPS_REGIME3_THREE_ZONE_HYBRID (Solves Wave 3B Rubs 1-4):
 *     * Zone 1A: High-costate early layers' base + ALL layers' attention (qkv/o) base +
 *                permanent heavy-hitter columns baked directly in VRAM at full BF16/FP32
 *                (0 PCIe bytes/tok, 0 cache ways consumed).
 *     * Zone 1B: WAYS=16 2-bit SRRIP CacheArena + conflict-free linear SpillArena for moving
 *                topic heavy hitters (pin_conflicts == 0, 0 B 16-byte fallback).
 *     * Zone 2 : Canonical KV + isolated disposable preview KV + double-buffered chunked lm_head
 *                (diagnostic ref_kv disabled by default unless --audit-kv-velocity is set).
 *     * Zone 3 : Double-buffered rolling MLP ring (gate_up + down) + async Copy-Engine DMA
 *                (0 mid-token host cudaStreamSynchronize stalls).
 *
 * Boundary 2 (GPU VRAM -> Shared Memory / Warp Registers):
 *   - [K, N_pad] warp-coalesced >= 16 B/warp (32 B GDDR6 sector) __fmaf_rn inflate into
 *     persistent FP32 accumulators A_{k+1} = A_k + X_k(F_k + Delta_k), releasing plug slots
 *     immediately before nonlinear deadlines (RMSNorm, softmax, SwiGLU).
 */
#ifndef CPS_TOPOLOGY_H
#define CPS_TOPOLOGY_H

#include <stddef.h>
#include <stdint.h>
#include "cps_format.h"

#ifdef __cplusplus
extern "C" {
#endif

#define CPS_CACHE_WAYS           16U
#define CPS_DEFAULT_CACHE_SETS   32U
#define CPS_ROLLING_BASE_SLOTS   2U

typedef enum CpsSplitRegime {
    CPS_REGIME1_RESIDENT_BASE       = 1, /* All 4-bit bases resident in VRAM; plugs stream from DDR4 */
    CPS_REGIME2_MASSIVE_ROLLING_ALL = 2, /* Both bases & plugs in DDR4; rolling ring VRAM <= B */
    CPS_REGIME3_THREE_ZONE_HYBRID   = 3  /* Zone 1A early+attn+permanent heavy hitters + Zone 3 MLP ring */
} CpsSplitRegime;

typedef enum CpsLinearRole {
    CPS_ROLE_ATTN_QKV = 0,
    CPS_ROLE_ATTN_O   = 1,
    CPS_ROLE_MLP_GU   = 2,
    CPS_ROLE_MLP_DOWN = 3
} CpsLinearRole;

typedef struct CpsChannelPlanEntry {
    uint32_t    col_k;      /* Input channel index k in [0, K) */
    CpsPlugTier tier;       /* Selected progressive bitplane tier (T0..T3) */
    uint8_t     is_hot_w8;  /* 1 if active in W=8 recency bitset -> 2-bit SRRIP rrpv = 1 (vs 2) */
} CpsChannelPlanEntry;

/* Static 3-Zone VRAM budget partition solved at startup under VRAM <= B */
typedef struct CpsThreeZonePlan {
    uint64_t vram_budget_bytes;
    uint32_t total_layers;
    uint32_t zone1a_full_resident_layers;  /* Early layers [0 .. L_res) fully resident in Zone 1A */
    uint32_t zone1a_all_attn_resident;     /* 1 if all-layer qkv+o bases stay resident in Zone 1A */
    uint32_t zone1a_hot_cols_per_linear;   /* Permanent heavy-hitter columns baked directly in VRAM */
    uint64_t zone1a_bytes;
    uint64_t zone1b_arena_bytes;
    uint64_t zone2_state_and_head_bytes;
    uint64_t zone3_mlp_ring_bytes;
    uint64_t total_planned_vram_bytes;
} CpsThreeZonePlan;

typedef struct CpsStreamingTelemetry {
    uint64_t vram_budget_bytes;           /* Enforced hard ceiling B */
    uint64_t peak_vram_allocated_bytes;   /* Measured device bytes allocated (must be <= B) */
    uint64_t h2d_fresh_bytes_transferred; /* Fresh pinned-RAM -> VRAM DMA bytes */
    uint64_t permanent_heavy_hits;        /* Channels served in-place from Zone 1A (0 PCIe, 0 cache ways) */
    uint64_t cache_hits;                  /* Channels served from Zone 1B WAYS=16 2-bit SRRIP CacheArena */
    uint64_t cache_misses;                /* Channels transferred via 0-SM async DMA */
    uint64_t spill_arena_allocs;          /* Conflict-overflow channels routed cleanly to SpillArena */
    uint64_t pin_conflicts;               /* Must equal 0 (eliminated by WAYS=16 + SpillArena) */
    uint64_t mid_token_host_syncs;        /* Must equal 0 (only final boundary event sync) */
    uint64_t gpu_active_clocks;           /* Summed PTX %clock64 warp-leader ticks */
    CpsCausalBitLedgerRecord64 m4_dma;    /* Sealed Schema M4 record for Boundary-1 H2D DMA */
    CpsCausalBitLedgerRecord64 m4_inflate;/* Sealed Schema M4 record for Boundary-2 GPU inflate */
} CpsStreamingTelemetry;

typedef struct CpsGpuStreamer CpsGpuStreamer;
typedef struct CpsRegisteredLinear CpsRegisteredLinear;

/* Solve optimal 3-Zone VRAM partition given model layer geometry, costates, and hard VRAM <= B */
int cps_solve_3zone_residency(
    uint32_t          total_layers,
    uint64_t          attn_base_bytes_per_layer,
    uint64_t          mlp_base_bytes_per_layer,
    uint64_t          plug_col_bytes_avg,
    uint64_t          zone1b_arena_bytes,
    uint64_t          zone2_state_and_head_bytes,
    uint64_t          vram_budget_bytes,
    CpsThreeZonePlan *out_plan
);

/* Create/destroy bounded-VRAM GPU streamer enforcing vram_budget_bytes <= B */
int cps_gpu_streamer_create(
    CpsSplitRegime   regime,
    uint32_t         max_rows_n_pad,
    uint32_t         num_sets,
    uint32_t         spill_capacity_cols,
    int              enable_fp32_tail,
    uint64_t         vram_budget_bytes,
    CpsGpuStreamer **out_streamer
);

void cps_gpu_streamer_destroy(CpsGpuStreamer *st);
uint64_t cps_gpu_streamer_allocated_vram(const CpsGpuStreamer *st);

/* Reserve additional attributable VRAM (e.g. KV cache, norms, chunked lm_head) against budget B */
int  cps_gpu_streamer_charge_vram(CpsGpuStreamer *st, size_t nbytes);
void cps_gpu_streamer_uncharge_vram(CpsGpuStreamer *st, size_t nbytes);

/* Register a compressed linear projection into pinned host DDR4 + Zone 1A residency & permanent heavy hitters */
int cps_gpu_register_linear(
    CpsGpuStreamer            *st,
    uint16_t                   linear_uid,
    uint16_t                   layer_idx,
    CpsLinearRole              role,
    const CpsCompressedMatrix *mat,
    int                        keep_base_resident,     /* 1 in Regime 1, or Zone 1A in Regime 3 */
    const uint32_t            *permanent_heavy_cols,   /* Optional [permanent_heavy_count] in-place VRAM cols */
    uint32_t                   permanent_heavy_count,
    CpsPlugTier                permanent_heavy_tier,
    CpsRegisteredLinear      **out_linear
);

void cps_gpu_unregister_linear(CpsGpuStreamer *st, CpsRegisteredLinear *lin);

/* Execute one decoupled async prefetch + persistent-accumulator unfold GEMV cycle:
 *   y[n] = sum_{k=0}^{K-1} x[k] * W_reconstructed(tier(k))[n, k]
 * Plug buffers are unpinned immediately before returning to the nonlinear deadline.
 * If sync_telemetry == 0, queues purely asynchronously with 0 CPU waits (mid-layer pipeline). */
int cps_gpu_execute_streamed_linear(
    CpsGpuStreamer            *st,
    CpsRegisteredLinear       *lin,
    const float               *d_x_in,
    const CpsChannelPlanEntry *channel_plan,
    uint32_t                   plan_count,
    CpsPlugTier                background_tier,
    float                     *d_y_accum,
    int                        zero_accum_first,
    int                        sync_telemetry,
    CpsStreamingTelemetry     *out_telemetry
);

/* Direct stateless GPU 4-tier inflate + GEMV kernel entrypoint (Boundary 2 verification) */
int cps_gpu_htile_inflate_gemv_direct(
    const CpsCompressedMatrix  *mat,
    const float                *h_x,
    CpsPlugTier                 uniform_tier,
    float                      *h_y_out,
    CpsCausalBitLedgerRecord64 *out_m4
);

#ifdef __cplusplus
}
#endif

#endif /* CPS_TOPOLOGY_H */
