/* cps_topology.h — Two-Boundary RAM-to-VRAM Streaming Topology, 3-Zone Layer Residency & 2-Bit SRRIP Pool.
 *
 * Zero runtime heavy-hitter sidecars or 64B descriptor waste:
 *   - Weights that belong at full precision are left BAKED DIRECTLY INTO THE MODEL LAYERS (CPSPIN01)
 *     at export/compression time (0 plugs, 0 cache ways, 0 runtime tracking, 0 descriptor traffic).
 *   - Boundary 1 (NUMA-Pinned Host DDR4 -> Bounded Moving GPU VRAM Working Set <= B):
 *     * CPS_REGIME1_RESIDENT_BASE: All layer bases (in-layer baked BF16/FP32 + 4-bit folded cols)
 *       stay in VRAM; dynamic conditional plugs stream into the WAYS=16 2-bit SRRIP CacheArena +
 *       conflict-free SpillArena via 0-SM Copy-Engine cudaMemcpyAsync (cudaEventDisableTiming).
 *     * CPS_REGIME2_MASSIVE_ROLLING_ALL: Both layer bases and conditional plugs live in pinned host
 *       DDR4 and double-buffer through a bounded rolling ring + plug arena inside hard VRAM <= B.
 *     * CPS_REGIME3_THREE_ZONE_HYBRID:
 *         - Zone 1A: High-costate early layers' base + ALL layers' attention (qkv/o) base (with
 *                    their baked native BF16/FP32 weights already inside those layers) stay resident.
 *         - Zone 1B: WAYS=16 2-bit SRRIP CacheArena + conflict-free SpillArena strictly for dynamic
 *                    conditional plugs on folded columns (pin_conflicts == 0, compact 4B plug words,
 *                    0 B descriptor H2D on base/draft passes).
 *         - Zone 2 : Canonical KV + isolated disposable preview KV + double-buffered chunked lm_head.
 *         - Zone 3 : Double-buffered rolling MLP layer ring + async Copy-Engine DMA.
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
    CPS_REGIME1_RESIDENT_BASE       = 1,
    CPS_REGIME2_MASSIVE_ROLLING_ALL = 2,
    CPS_REGIME3_THREE_ZONE_HYBRID   = 3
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

typedef struct CpsThreeZonePlan {
    uint64_t vram_budget_bytes;
    uint32_t total_layers;
    uint32_t zone1a_full_resident_layers;  /* Early layers [0 .. L_res) resident in Zone 1A */
    uint32_t zone1a_all_attn_resident;     /* 1 if all-layer qkv+o bases stay resident in Zone 1A */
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
    uint64_t baked_cols_in_layer;         /* Columns natively baked inside the layer itself (0 plugs/runtime overhead) */
    uint64_t cache_hits;                  /* Folded channels served from Zone 1B WAYS=16 2-bit SRRIP CacheArena */
    uint64_t cache_misses;                /* Folded channels transferred via 0-SM async DMA */
    uint64_t spill_arena_allocs;          /* Conflict-overflow channels routed cleanly to SpillArena */
    uint64_t pin_conflicts;               /* Must equal 0 (eliminated by WAYS=16 + SpillArena) */
    uint64_t mid_token_host_syncs;        /* Must equal 0 */
    uint64_t gpu_active_clocks;           /* Summed PTX %clock64 warp-leader ticks */
    CpsCausalBitLedgerRecord64 m4_dma;    /* Sealed Schema M4 record for Boundary-1 H2D DMA */
    CpsCausalBitLedgerRecord64 m4_inflate;/* Sealed Schema M4 record for Boundary-2 GPU inflate */
} CpsStreamingTelemetry;

typedef struct CpsGpuStreamer CpsGpuStreamer;
typedef struct CpsRegisteredLinear CpsRegisteredLinear;

int cps_solve_3zone_residency(
    uint32_t          total_layers,
    uint64_t          attn_base_bytes_per_layer,
    uint64_t          mlp_base_bytes_per_layer,
    uint64_t          zone1b_arena_bytes,
    uint64_t          zone2_state_and_head_bytes,
    uint64_t          vram_budget_bytes,
    CpsThreeZonePlan *out_plan
);

int cps_gpu_streamer_create(
    CpsSplitRegime   regime,
    uint32_t         max_rows_n_pad,
    uint32_t         num_sets,
    uint32_t         spill_capacity_cols,
    int              enable_fp32_tail,
    uint64_t         vram_budget_bytes,
    CpsGpuStreamer **out_streamer
);

void     cps_gpu_streamer_destroy(CpsGpuStreamer *st);
uint64_t cps_gpu_streamer_allocated_vram(const CpsGpuStreamer *st);

int  cps_gpu_streamer_charge_vram(CpsGpuStreamer *st, size_t nbytes);
void cps_gpu_streamer_uncharge_vram(CpsGpuStreamer *st, size_t nbytes);

/* Register a compressed linear projection (whose baked columns are already inside `mat`) */
int cps_gpu_register_linear(
    CpsGpuStreamer            *st,
    uint16_t                   linear_uid,
    uint16_t                   layer_idx,
    CpsLinearRole              role,
    const CpsCompressedMatrix *mat,
    int                        keep_base_resident,
    CpsRegisteredLinear      **out_linear
);

void cps_gpu_unregister_linear(CpsGpuStreamer *st, CpsRegisteredLinear *lin);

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
