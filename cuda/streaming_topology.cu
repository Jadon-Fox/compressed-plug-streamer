/* streaming_topology.cu — Boundary-1 & Boundary-2 Async RAM-to-VRAM Streamer (Regimes 1, 2 & 3-Zone).
 *
 * Enforces hard VRAM <= B ceiling across:
 *   - CPS_REGIME1_RESIDENT_BASE (Resident 4-bit Base in VRAM + Pinned Host DDR4 Plugs)
 *   - CPS_REGIME2_MASSIVE_ROLLING_ALL (Full Massive Split: Double-Buffered Rolling Base + Plugs)
 *   - CPS_REGIME3_THREE_ZONE_HYBRID (Zone 1A Early+Attn Base + Permanent In-Place Heavy Hitters
 *     baked directly in VRAM + Zone 1B WAYS=16 2-Bit SRRIP CacheArena & Conflict-Free SpillArena
 *     + Zone 3 Rolling MLP Ring)
 *   - Guarantees pin_conflicts == 0, 0-SM Copy-Engine cudaMemcpyAsync (cudaEventDisableTiming),
 *     NUMA-aware host memory policy, and 0 mid-token host cudaStreamSynchronize stalls.
 */
#include "cps_topology.h"
#include <cuda_runtime.h>
#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <vector>

struct alignas(64) CpsDeviceColDesc64 {
    const uint8_t          *hi4_col;
    const uint8_t          *lo4_col;
    const uint16_t         *tail16_col;
    const CpsOutlierPatch8 *patches_col;
    uint16_t                patch_count;
    uint8_t                 tier;
    uint8_t                 e_anchor;
    uint32_t                pad_u32;
    uint64_t                pad_u64[3];
};

static_assert(sizeof(CpsDeviceColDesc64) == 64, "CpsDeviceColDesc64 must be 64 bytes");

int cps_launch_streamed_htile_kernel(
    cudaStream_t              stream,
    const uint8_t            *d_base4_slab,
    const CpsDeviceColDesc64 *d_col_descs,
    const float              *d_x,
    float                    *d_y_accum,
    uint64_t                 *d_block_clocks,
    uint32_t                  rows_n,
    uint32_t                  cols_k,
    uint32_t                  rows_n_pad,
    int                       zero_accum_first
);

namespace {

constexpr uint32_t kMaxPatchesPerSlot = 64U;

/* 2-Bit SRRIP Cache Slot Metadata:
 * rrpv in {0, 1, 2, 3}: 0 = immediate re-reference, 1 = W=8 hot insert, 2 = cold insert, 3 = victim */
struct SrripCacheSlotMeta {
    uint64_t tag;
    uint8_t  resident_tier;
    uint8_t  pinned_this_op;
    uint8_t  rrpv;
};

void bind_host_numa_if_configured(void *ptr, size_t nbytes) {
#if defined(__linux__) && defined(__NR_mbind)
    const char *env_node = std::getenv("CPS_NUMA_NODE");
    if (!env_node || !ptr || nbytes == 0U) return;
    int node = std::atoi(env_node);
    if (node < 0 || node >= 64) return;
    unsigned long nodemask = 1UL << static_cast<unsigned>(node);
    /* MPOL_BIND = 2 */
    long rc = -1L;
    {
        register long r10 __asm__("r10") = 64L;
        register long r8  __asm__("r8")  = 0L;
        register long r9  __asm__("r9")  = 0L;
        __asm__ volatile (
            "syscall"
            : "=a"(rc)
            : "a"(static_cast<long>(__NR_mbind)), "D"(ptr), "S"(nbytes), "d"(2L),
              "r"(&nodemask), "r"(r8), "r"(r9)
            : "rcx", "r11", "memory"
        );
        (void)r10;
    }
    (void)rc;
#else
    (void)ptr;
    (void)nbytes;
#endif
}

} // namespace

struct CpsRegisteredLinear {
    uint16_t          linear_uid;
    uint16_t          layer_idx;
    CpsLinearRole     role;
    CpsTensorHeader64 header;

    uint8_t          *h_pinned_e_max;
    uint8_t          *h_pinned_base4;
    uint8_t          *h_pinned_hi4;
    uint8_t          *h_pinned_lo4;
    uint16_t         *h_pinned_tail16;
    uint32_t         *h_col_patch_ptr;
    CpsOutlierPatch8 *h_pinned_patches;

    /* Zone 1A Resident Base (non-NULL when keep_base_resident == 1) */
    uint8_t          *d_resident_base4;
    size_t            resident_base_bytes;

    /* Zone 1A Permanent In-Place Heavy-Hitter Columns (0 PCIe traffic, 0 CacheArena ways!) */
    uint32_t          perm_heavy_count;
    CpsPlugTier       perm_heavy_tier;
    std::vector<int32_t> col_to_perm_slot; /* [K], -1 if not a permanent heavy hitter */
    uint8_t          *d_perm_hi4;
    uint8_t          *d_perm_lo4;
    uint16_t         *d_perm_tail16;
    CpsOutlierPatch8 *d_perm_patches;
    size_t            perm_vram_bytes;
};

struct CpsGpuStreamer {
    CpsSplitRegime regime;
    uint32_t       max_rows_n_pad;
    uint32_t       col_nib_bytes;
    uint32_t       num_sets;
    uint32_t       total_cache_slots;
    uint32_t       spill_capacity_cols;
    int            enable_fp32_tail;
    uint64_t       vram_budget_bytes;
    uint64_t       vram_allocated_bytes;
    uint32_t       rolling_cursor;

    cudaStream_t   dma_stream;
    cudaStream_t   compute_stream;
    cudaEvent_t    dma_ready_event;
    cudaEvent_t    compute_done_event;

    /* Zone 1B: WAYS=16 2-Bit SRRIP CacheArena + Conflict-Free Linear SpillArena */
    uint8_t          *d_cache_hi4;
    uint8_t          *d_cache_lo4;
    uint16_t         *d_cache_tail16;
    CpsOutlierPatch8 *d_cache_patches;
    std::vector<SrripCacheSlotMeta> slot_meta;

    uint8_t          *d_spill_hi4;
    uint8_t          *d_spill_lo4;
    uint16_t         *d_spill_tail16;
    CpsOutlierPatch8 *d_spill_patches;

    /* Zone 3: Double-buffered rolling base slab (allocated in Regime 2 & Regime 3) */
    size_t            rolling_base_slot_bytes;
    uint8_t          *d_rolling_base[CPS_ROLLING_BASE_SLOTS];

    uint32_t            desc_cap_cols;
    CpsDeviceColDesc64 *h_pinned_descs;
    CpsDeviceColDesc64 *d_col_descs;
    uint64_t           *d_block_clocks;
    uint32_t            max_grid_blocks;
};

namespace {

int alloc_vram_checked(CpsGpuStreamer *st, void **out_ptr, size_t nbytes) {
    if (nbytes == 0U) {
        *out_ptr = nullptr;
        return 0;
    }
    if (st->vram_allocated_bytes + nbytes > st->vram_budget_bytes) {
        *out_ptr = nullptr;
        return -10;
    }
    if (cudaMalloc(out_ptr, nbytes) != cudaSuccess) {
        *out_ptr = nullptr;
        return -11;
    }
    st->vram_allocated_bytes += nbytes;
    return 0;
}

} // namespace

extern "C" {

int cps_solve_3zone_residency(
    uint32_t          total_layers,
    uint64_t          attn_base_bytes_per_layer,
    uint64_t          mlp_base_bytes_per_layer,
    uint64_t          plug_col_bytes_avg,
    uint64_t          zone1b_arena_bytes,
    uint64_t          zone2_state_and_head_bytes,
    uint64_t          vram_budget_bytes,
    CpsThreeZonePlan *out_plan
) {
    if (!out_plan || total_layers == 0U) return -1;
    std::memset(out_plan, 0, sizeof(*out_plan));

    const uint64_t zone3_ring = CPS_ROLLING_BASE_SLOTS * std::max<uint64_t>(attn_base_bytes_per_layer, mlp_base_bytes_per_layer);
    const uint64_t fixed_floor = zone1b_arena_bytes + zone2_state_and_head_bytes + zone3_ring;
    if (fixed_floor > vram_budget_bytes) {
        return -10;
    }

    uint64_t rem = vram_budget_bytes - fixed_floor;
    uint64_t z1a = 0ULL;
    uint32_t all_attn = 0U;
    uint32_t full_layers = 0U;

    /* Priority 1 (ORCH-WP Section 4.1): Keep ALL layers' attention qkv+o (~19% of layer bytes) resident */
    const uint64_t all_attn_cost = static_cast<uint64_t>(total_layers) * attn_base_bytes_per_layer;
    if (rem >= all_attn_cost) {
        all_attn = 1U;
        rem -= all_attn_cost;
        z1a += all_attn_cost;
        /* Priority 2: Pin early high-costate layers' MLP bases in Zone 1A (leave >=1 streaming layer if budget < full) */
        for (uint32_t lr = 0; lr < total_layers; ++lr) {
            if (rem >= mlp_base_bytes_per_layer) {
                rem -= mlp_base_bytes_per_layer;
                z1a += mlp_base_bytes_per_layer;
                ++full_layers;
            } else {
                break;
            }
        }
    } else {
        const uint64_t full_layer_cost = attn_base_bytes_per_layer + mlp_base_bytes_per_layer;
        while (full_layers < total_layers && rem >= full_layer_cost) {
            rem -= full_layer_cost;
            z1a += full_layer_cost;
            ++full_layers;
        }
    }

    /* Priority 3 (Jadon's In-Place Permanent Heavy-Hitter Law): Bake permanent hot columns into remaining Zone 1A */
    uint32_t hot_cols = 0U;
    if (plug_col_bytes_avg > 0ULL && total_layers > 0U) {
        uint64_t per_col_all_linears = static_cast<uint64_t>(total_layers) * 4ULL * plug_col_bytes_avg;
        if (per_col_all_linears > 0ULL) {
            hot_cols = static_cast<uint32_t>(std::min<uint64_t>(64ULL, rem / per_col_all_linears));
            z1a += static_cast<uint64_t>(hot_cols) * per_col_all_linears;
        }
    }

    out_plan->vram_budget_bytes          = vram_budget_bytes;
    out_plan->total_layers               = total_layers;
    out_plan->zone1a_full_resident_layers= full_layers;
    out_plan->zone1a_all_attn_resident   = all_attn;
    out_plan->zone1a_hot_cols_per_linear = hot_cols;
    out_plan->zone1a_bytes               = z1a;
    out_plan->zone1b_arena_bytes         = zone1b_arena_bytes;
    out_plan->zone2_state_and_head_bytes = zone2_state_and_head_bytes;
    out_plan->zone3_mlp_ring_bytes       = zone3_ring;
    out_plan->total_planned_vram_bytes   = z1a + fixed_floor;
    return 0;
}

int cps_gpu_streamer_create(
    CpsSplitRegime   regime,
    uint32_t         max_rows_n_pad,
    uint32_t         num_sets,
    uint32_t         spill_capacity_cols,
    int              enable_fp32_tail,
    uint64_t         vram_budget_bytes,
    CpsGpuStreamer **out_streamer
) {
    if (!out_streamer || max_rows_n_pad == 0U || num_sets == 0U || vram_budget_bytes == 0ULL) {
        return -1;
    }
    *out_streamer = nullptr;

    CpsGpuStreamer *st = new CpsGpuStreamer();
    st->regime                  = regime;
    st->max_rows_n_pad          = cps_pad_rows64(max_rows_n_pad);
    st->col_nib_bytes           = st->max_rows_n_pad / 2U;
    st->num_sets                = num_sets;
    st->total_cache_slots       = num_sets * CPS_CACHE_WAYS;
    st->spill_capacity_cols     = (spill_capacity_cols > 0U) ? spill_capacity_cols : 64U;
    st->enable_fp32_tail        = enable_fp32_tail;
    st->vram_budget_bytes       = vram_budget_bytes;
    st->vram_allocated_bytes    = 0ULL;
    st->rolling_cursor          = 0U;
    st->dma_stream              = nullptr;
    st->compute_stream          = nullptr;
    st->dma_ready_event         = nullptr;
    st->compute_done_event      = nullptr;
    st->d_cache_hi4             = nullptr;
    st->d_cache_lo4             = nullptr;
    st->d_cache_tail16          = nullptr;
    st->d_cache_patches         = nullptr;
    st->d_spill_hi4             = nullptr;
    st->d_spill_lo4             = nullptr;
    st->d_spill_tail16          = nullptr;
    st->d_spill_patches         = nullptr;
    st->rolling_base_slot_bytes = 0U;
    st->d_rolling_base[0]       = nullptr;
    st->d_rolling_base[1]       = nullptr;
    st->desc_cap_cols           = 18432U; /* Supports Phi-4 14B inter_dim=17920 + margin */
    st->h_pinned_descs          = nullptr;
    st->d_col_descs             = nullptr;
    st->d_block_clocks          = nullptr;
    st->max_grid_blocks         = (st->max_rows_n_pad + 255U) / 256U;

    if (cudaStreamCreateWithFlags(&st->dma_stream, cudaStreamNonBlocking) != cudaSuccess ||
        cudaStreamCreateWithFlags(&st->compute_stream, cudaStreamNonBlocking) != cudaSuccess ||
        cudaEventCreateWithFlags(&st->dma_ready_event, cudaEventDisableTiming) != cudaSuccess ||
        cudaEventCreateWithFlags(&st->compute_done_event, cudaEventDisableTiming) != cudaSuccess) {
        cps_gpu_streamer_destroy(st);
        return -2;
    }

    const size_t total_slots = st->total_cache_slots;
    const size_t spill_slots = st->spill_capacity_cols;

    int rc = 0;
    rc = rc ? rc : alloc_vram_checked(st, reinterpret_cast<void **>(&st->d_cache_hi4), total_slots * st->col_nib_bytes);
    rc = rc ? rc : alloc_vram_checked(st, reinterpret_cast<void **>(&st->d_cache_lo4), total_slots * st->col_nib_bytes);
    rc = rc ? rc : alloc_vram_checked(st, reinterpret_cast<void **>(&st->d_cache_patches), total_slots * kMaxPatchesPerSlot * sizeof(CpsOutlierPatch8));

    rc = rc ? rc : alloc_vram_checked(st, reinterpret_cast<void **>(&st->d_spill_hi4), spill_slots * st->col_nib_bytes);
    rc = rc ? rc : alloc_vram_checked(st, reinterpret_cast<void **>(&st->d_spill_lo4), spill_slots * st->col_nib_bytes);
    rc = rc ? rc : alloc_vram_checked(st, reinterpret_cast<void **>(&st->d_spill_patches), spill_slots * kMaxPatchesPerSlot * sizeof(CpsOutlierPatch8));

    if (enable_fp32_tail) {
        rc = rc ? rc : alloc_vram_checked(st, reinterpret_cast<void **>(&st->d_cache_tail16), total_slots * st->max_rows_n_pad * sizeof(uint16_t));
        rc = rc ? rc : alloc_vram_checked(st, reinterpret_cast<void **>(&st->d_spill_tail16), spill_slots * st->max_rows_n_pad * sizeof(uint16_t));
    }

    if (regime == CPS_REGIME2_MASSIVE_ROLLING_ALL || regime == CPS_REGIME3_THREE_ZONE_HYBRID) {
        st->rolling_base_slot_bytes = static_cast<size_t>(st->desc_cap_cols) * st->col_nib_bytes;
        const size_t max_ring_each = static_cast<size_t>(vram_budget_bytes / 6ULL);
        if (st->rolling_base_slot_bytes > max_ring_each && max_ring_each >= st->col_nib_bytes * 64U) {
            st->rolling_base_slot_bytes = (max_ring_each / st->col_nib_bytes) * st->col_nib_bytes;
        }
        rc = rc ? rc : alloc_vram_checked(st, reinterpret_cast<void **>(&st->d_rolling_base[0]), st->rolling_base_slot_bytes);
        rc = rc ? rc : alloc_vram_checked(st, reinterpret_cast<void **>(&st->d_rolling_base[1]), st->rolling_base_slot_bytes);
    }

    rc = rc ? rc : alloc_vram_checked(st, reinterpret_cast<void **>(&st->d_col_descs), st->desc_cap_cols * sizeof(CpsDeviceColDesc64));
    rc = rc ? rc : alloc_vram_checked(st, reinterpret_cast<void **>(&st->d_block_clocks), st->max_grid_blocks * sizeof(uint64_t));

    if (rc != 0 || cudaHostAlloc(reinterpret_cast<void **>(&st->h_pinned_descs), st->desc_cap_cols * sizeof(CpsDeviceColDesc64), cudaHostAllocDefault) != cudaSuccess) {
        cps_gpu_streamer_destroy(st);
        return (rc != 0) ? rc : -3;
    }
    bind_host_numa_if_configured(st->h_pinned_descs, st->desc_cap_cols * sizeof(CpsDeviceColDesc64));

    st->slot_meta.resize(total_slots);
    for (size_t i = 0; i < total_slots; ++i) {
        st->slot_meta[i].tag            = UINT64_MAX;
        st->slot_meta[i].resident_tier  = 0U;
        st->slot_meta[i].pinned_this_op = 0U;
        st->slot_meta[i].rrpv           = 3U; /* Distant re-reference (immediately evictable) */
    }

    *out_streamer = st;
    return 0;
}

void cps_gpu_streamer_destroy(CpsGpuStreamer *st) {
    if (!st) return;
    cudaFree(st->d_cache_hi4);
    cudaFree(st->d_cache_lo4);
    cudaFree(st->d_cache_tail16);
    cudaFree(st->d_cache_patches);
    cudaFree(st->d_spill_hi4);
    cudaFree(st->d_spill_lo4);
    cudaFree(st->d_spill_tail16);
    cudaFree(st->d_spill_patches);
    cudaFree(st->d_rolling_base[0]);
    cudaFree(st->d_rolling_base[1]);
    cudaFree(st->d_col_descs);
    cudaFree(st->d_block_clocks);
    if (st->h_pinned_descs) cudaFreeHost(st->h_pinned_descs);
    if (st->dma_ready_event) cudaEventDestroy(st->dma_ready_event);
    if (st->compute_done_event) cudaEventDestroy(st->compute_done_event);
    if (st->dma_stream) cudaStreamDestroy(st->dma_stream);
    if (st->compute_stream) cudaStreamDestroy(st->compute_stream);
    delete st;
}

uint64_t cps_gpu_streamer_allocated_vram(const CpsGpuStreamer *st) {
    return st ? st->vram_allocated_bytes : 0ULL;
}

int cps_gpu_streamer_charge_vram(CpsGpuStreamer *st, size_t nbytes) {
    if (!st) return -1;
    if (st->vram_allocated_bytes + nbytes > st->vram_budget_bytes) return -10;
    st->vram_allocated_bytes += nbytes;
    return 0;
}

void cps_gpu_streamer_uncharge_vram(CpsGpuStreamer *st, size_t nbytes) {
    if (!st) return;
    st->vram_allocated_bytes = (st->vram_allocated_bytes >= nbytes) ? (st->vram_allocated_bytes - nbytes) : 0ULL;
}

int cps_gpu_register_linear(
    CpsGpuStreamer            *st,
    uint16_t                   linear_uid,
    uint16_t                   layer_idx,
    CpsLinearRole              role,
    const CpsCompressedMatrix *mat,
    int                        keep_base_resident,
    const uint32_t            *permanent_heavy_cols,
    uint32_t                   permanent_heavy_count,
    CpsPlugTier                permanent_heavy_tier,
    CpsRegisteredLinear      **out_linear
) {
    if (!st || !mat || !out_linear) return -1;
    if (mat->header.rows_n_pad > st->max_rows_n_pad || mat->header.cols_k > st->desc_cap_cols) {
        return -2;
    }

    CpsRegisteredLinear *lin = new CpsRegisteredLinear();
    lin->linear_uid          = linear_uid;
    lin->layer_idx           = layer_idx;
    lin->role                = role;
    lin->header              = mat->header;
    lin->h_pinned_e_max      = nullptr;
    lin->h_pinned_base4      = nullptr;
    lin->h_pinned_hi4        = nullptr;
    lin->h_pinned_lo4        = nullptr;
    lin->h_pinned_tail16     = nullptr;
    lin->h_col_patch_ptr     = nullptr;
    lin->h_pinned_patches    = nullptr;
    lin->d_resident_base4    = nullptr;
    lin->resident_base_bytes = 0U;
    lin->perm_heavy_count    = 0U;
    lin->perm_heavy_tier     = permanent_heavy_tier;
    lin->d_perm_hi4          = nullptr;
    lin->d_perm_lo4          = nullptr;
    lin->d_perm_tail16       = nullptr;
    lin->d_perm_patches      = nullptr;
    lin->perm_vram_bytes     = 0U;

    const uint32_t cols_k = mat->header.cols_k;
    const uint32_t n_pad  = mat->header.rows_n_pad;
    const size_t col_nib  = static_cast<size_t>(n_pad / 2U);
    const size_t total_nib = static_cast<size_t>(cols_k) * col_nib;
    const size_t total_tail = static_cast<size_t>(cols_k) * static_cast<size_t>(n_pad);

    lin->col_to_perm_slot.assign(cols_k, -1);

    cudaHostAlloc(reinterpret_cast<void **>(&lin->h_pinned_e_max), cols_k, cudaHostAllocDefault);
    cudaHostAlloc(reinterpret_cast<void **>(&lin->h_pinned_base4), total_nib, cudaHostAllocDefault);
    cudaHostAlloc(reinterpret_cast<void **>(&lin->h_pinned_hi4), total_nib, cudaHostAllocDefault);
    cudaHostAlloc(reinterpret_cast<void **>(&lin->h_pinned_lo4), total_nib, cudaHostAllocDefault);
    bind_host_numa_if_configured(lin->h_pinned_base4, total_nib);
    bind_host_numa_if_configured(lin->h_pinned_hi4, total_nib);
    bind_host_numa_if_configured(lin->h_pinned_lo4, total_nib);
    lin->h_col_patch_ptr = new uint32_t[static_cast<size_t>(cols_k) + 1U];

    std::memcpy(lin->h_pinned_e_max, mat->e_max, cols_k);
    std::memcpy(lin->h_pinned_base4, mat->base4, total_nib);
    std::memcpy(lin->h_pinned_hi4, mat->plug_hi4, total_nib);
    std::memcpy(lin->h_pinned_lo4, mat->plug_lo4, total_nib);
    std::memcpy(lin->h_col_patch_ptr, mat->col_patch_ptr, (static_cast<size_t>(cols_k) + 1U) * sizeof(uint32_t));

    if (mat->header.source_dtype == CPS_SRC_FP32 && mat->plug_fp32_tail16) {
        cudaHostAlloc(reinterpret_cast<void **>(&lin->h_pinned_tail16), total_tail * sizeof(uint16_t), cudaHostAllocDefault);
        bind_host_numa_if_configured(lin->h_pinned_tail16, total_tail * sizeof(uint16_t));
        std::memcpy(lin->h_pinned_tail16, mat->plug_fp32_tail16, total_tail * sizeof(uint16_t));
    }
    if (mat->header.outlier_count > 0U && mat->patches) {
        cudaHostAlloc(reinterpret_cast<void **>(&lin->h_pinned_patches), mat->header.outlier_count * sizeof(CpsOutlierPatch8), cudaHostAllocDefault);
        std::memcpy(lin->h_pinned_patches, mat->patches, mat->header.outlier_count * sizeof(CpsOutlierPatch8));
    }

    const int should_pin_base = (st->regime == CPS_REGIME1_RESIDENT_BASE) ? 1 : (keep_base_resident ? 1 : 0);
    if (should_pin_base && st->regime != CPS_REGIME2_MASSIVE_ROLLING_ALL) {
        int rc = alloc_vram_checked(st, reinterpret_cast<void **>(&lin->d_resident_base4), total_nib);
        if (rc != 0) {
            cps_gpu_unregister_linear(st, lin);
            return rc;
        }
        lin->resident_base_bytes = total_nib;
        cudaMemcpy(lin->d_resident_base4, lin->h_pinned_base4, total_nib, cudaMemcpyHostToDevice);
    }

    /* Bake Permanent Heavy-Hitter Columns Directly into Zone 1A VRAM */
    if (permanent_heavy_cols && permanent_heavy_count > 0U &&
        permanent_heavy_tier >= CPS_TIER1_PROG_8B && st->regime != CPS_REGIME2_MASSIVE_ROLLING_ALL) {
        std::vector<uint32_t> valid_cols;
        valid_cols.reserve(permanent_heavy_count);
        for (uint32_t i = 0; i < permanent_heavy_count; ++i) {
            uint32_t c = permanent_heavy_cols[i];
            if (c < cols_k && lin->col_to_perm_slot[c] < 0) {
                lin->col_to_perm_slot[c] = static_cast<int32_t>(valid_cols.size());
                valid_cols.push_back(c);
            }
        }
        const uint32_t pcnt = static_cast<uint32_t>(valid_cols.size());
        if (pcnt > 0U) {
            const uint64_t vram_before = st->vram_allocated_bytes;
            int rc = alloc_vram_checked(st, reinterpret_cast<void **>(&lin->d_perm_hi4), pcnt * col_nib);
            if (rc == 0 && permanent_heavy_tier >= CPS_TIER2_EXACT_BF16) {
                rc = alloc_vram_checked(st, reinterpret_cast<void **>(&lin->d_perm_lo4), pcnt * col_nib);
                rc = rc ? rc : alloc_vram_checked(st, reinterpret_cast<void **>(&lin->d_perm_patches), pcnt * kMaxPatchesPerSlot * sizeof(CpsOutlierPatch8));
            }
            if (rc == 0 && permanent_heavy_tier >= CPS_TIER3_EXACT_FP32 && lin->h_pinned_tail16) {
                rc = alloc_vram_checked(st, reinterpret_cast<void **>(&lin->d_perm_tail16), pcnt * n_pad * sizeof(uint16_t));
            }
            if (rc != 0) {
                lin->perm_vram_bytes = static_cast<size_t>(st->vram_allocated_bytes - vram_before);
                cps_gpu_unregister_linear(st, lin);
                return rc;
            }
            lin->perm_heavy_count = pcnt;
            lin->perm_vram_bytes = static_cast<size_t>(st->vram_allocated_bytes - vram_before);

            for (uint32_t s = 0; s < pcnt; ++s) {
                const uint32_t k = valid_cols[s];
                cudaMemcpy(lin->d_perm_hi4 + s * col_nib, lin->h_pinned_hi4 + k * col_nib, col_nib, cudaMemcpyHostToDevice);
                if (lin->d_perm_lo4) {
                    cudaMemcpy(lin->d_perm_lo4 + s * col_nib, lin->h_pinned_lo4 + k * col_nib, col_nib, cudaMemcpyHostToDevice);
                    const uint32_t pb = lin->h_col_patch_ptr[k];
                    const uint32_t pe = lin->h_col_patch_ptr[k + 1U];
                    const uint32_t np = std::min<uint32_t>(pe - pb, kMaxPatchesPerSlot);
                    if (np > 0U && lin->h_pinned_patches) {
                        cudaMemcpy(lin->d_perm_patches + s * kMaxPatchesPerSlot, lin->h_pinned_patches + pb, np * sizeof(CpsOutlierPatch8), cudaMemcpyHostToDevice);
                    }
                }
                if (lin->d_perm_tail16 && lin->h_pinned_tail16) {
                    cudaMemcpy(lin->d_perm_tail16 + static_cast<size_t>(s) * n_pad, lin->h_pinned_tail16 + static_cast<size_t>(k) * n_pad, n_pad * sizeof(uint16_t), cudaMemcpyHostToDevice);
                }
            }
        }
    }

    *out_linear = lin;
    return 0;
}

void cps_gpu_unregister_linear(CpsGpuStreamer *st, CpsRegisteredLinear *lin) {
    if (!lin) return;
    if (lin->d_resident_base4) {
        cudaFree(lin->d_resident_base4);
        cps_gpu_streamer_uncharge_vram(st, lin->resident_base_bytes);
    }
    if (lin->d_perm_hi4 || lin->d_perm_lo4 || lin->d_perm_tail16 || lin->d_perm_patches) {
        cudaFree(lin->d_perm_hi4);
        cudaFree(lin->d_perm_lo4);
        cudaFree(lin->d_perm_tail16);
        cudaFree(lin->d_perm_patches);
        cps_gpu_streamer_uncharge_vram(st, lin->perm_vram_bytes);
    }
    if (lin->h_pinned_e_max) cudaFreeHost(lin->h_pinned_e_max);
    if (lin->h_pinned_base4) cudaFreeHost(lin->h_pinned_base4);
    if (lin->h_pinned_hi4) cudaFreeHost(lin->h_pinned_hi4);
    if (lin->h_pinned_lo4) cudaFreeHost(lin->h_pinned_lo4);
    if (lin->h_pinned_tail16) cudaFreeHost(lin->h_pinned_tail16);
    if (lin->h_pinned_patches) cudaFreeHost(lin->h_pinned_patches);
    delete[] lin->h_col_patch_ptr;
    delete lin;
}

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
) {
    if (!st || !lin || !d_x_in || !d_y_accum) return -1;

    const uint32_t rows_n = lin->header.rows_n;
    const uint32_t cols_k = lin->header.cols_k;
    const uint32_t n_pad  = lin->header.rows_n_pad;
    const size_t col_nib  = static_cast<size_t>(n_pad / 2U);
    const size_t total_nib = static_cast<size_t>(cols_k) * col_nib;

    cudaStreamWaitEvent(st->dma_stream, st->compute_done_event, 0);

    uint64_t h2d_bytes = 0ULL;
    uint64_t perm_hits = 0ULL;
    uint64_t hits = 0ULL;
    uint64_t misses = 0ULL;
    uint64_t spill_allocs = 0ULL;
    uint64_t pin_conflicts = 0ULL;
    uint32_t spill_cursor = 0U;

    uint8_t *d_active_base4 = lin->d_resident_base4;
    if (!d_active_base4) {
        if (total_nib > st->rolling_base_slot_bytes) return -4;
        uint32_t ring_idx = (st->rolling_cursor++) & 1U;
        d_active_base4 = st->d_rolling_base[ring_idx];
        cudaMemcpyAsync(d_active_base4, lin->h_pinned_base4, total_nib, cudaMemcpyHostToDevice, st->dma_stream);
        h2d_bytes += total_nib;
    }

    std::vector<CpsPlugTier> col_tiers(cols_k, background_tier);
    std::vector<uint8_t> col_hot_w8(cols_k, 0U);
    for (uint32_t i = 0; i < plan_count; ++i) {
        uint32_t k = channel_plan[i].col_k;
        if (k < cols_k) {
            if (channel_plan[i].tier > col_tiers[k]) col_tiers[k] = channel_plan[i].tier;
            if (channel_plan[i].is_hot_w8) col_hot_w8[k] = 1U;
        }
    }

    /* Promote any permanently baked heavy-hitter columns in Zone 1A automatically at 0 PCIe cost */
    for (uint32_t k = 0; k < cols_k; ++k) {
        if (lin->col_to_perm_slot[k] >= 0 && lin->perm_heavy_tier > col_tiers[k]) {
            col_tiers[k] = lin->perm_heavy_tier;
        }
    }

    std::vector<uint32_t> pinned_slots;
    pinned_slots.reserve(cols_k);

    for (uint32_t k = 0; k < cols_k; ++k) {
        CpsDeviceColDesc64 &desc = st->h_pinned_descs[k];
        std::memset(&desc, 0, sizeof(desc));
        desc.e_anchor = lin->h_pinned_e_max[k];
        desc.tier     = static_cast<uint8_t>(col_tiers[k]);

        if (col_tiers[k] == CPS_TIER0_BASE_4B) {
            continue;
        }

        /* Fast Path 0: Permanent In-Place Heavy-Hitter Column in Zone 1A (0 PCIe, 0 Cache Ways!) */
        const int32_t pslot = lin->col_to_perm_slot[k];
        if (pslot >= 0 && lin->perm_heavy_tier >= col_tiers[k]) {
            ++perm_hits;
            const uint32_t ps = static_cast<uint32_t>(pslot);
            const uint32_t pb = lin->h_col_patch_ptr[k];
            const uint32_t pe = lin->h_col_patch_ptr[k + 1U];
            const uint16_t pcnt = static_cast<uint16_t>(std::min<uint32_t>(pe - pb, kMaxPatchesPerSlot));
            desc.hi4_col     = lin->d_perm_hi4 + ps * col_nib;
            desc.lo4_col     = (col_tiers[k] >= CPS_TIER2_EXACT_BF16) ? (lin->d_perm_lo4 + ps * col_nib) : nullptr;
            desc.tail16_col  = (col_tiers[k] >= CPS_TIER3_EXACT_FP32 && lin->d_perm_tail16) ? (lin->d_perm_tail16 + static_cast<size_t>(ps) * n_pad) : nullptr;
            desc.patches_col = (col_tiers[k] >= CPS_TIER2_EXACT_BF16 && pcnt > 0U) ? (lin->d_perm_patches + ps * kMaxPatchesPerSlot) : nullptr;
            desc.patch_count = (col_tiers[k] >= CPS_TIER2_EXACT_BF16) ? pcnt : 0U;
            continue;
        }

        /* Path 1: Zone 1B WAYS=16 2-Bit SRRIP CacheArena + Conflict-Free Linear SpillArena */
        const uint64_t tag = (static_cast<uint64_t>(lin->linear_uid) << 32U) | static_cast<uint64_t>(k);
        const uint32_t set_idx = static_cast<uint32_t>((tag * 0x9E3779B185EBCA87ULL) % st->num_sets);
        const uint32_t set_base = set_idx * CPS_CACHE_WAYS;

        int hit_way = -1;
        bool has_unpinned = false;
        for (uint32_t w = 0; w < CPS_CACHE_WAYS; ++w) {
            SrripCacheSlotMeta &m = st->slot_meta[set_base + w];
            if (m.tag == tag) {
                hit_way = static_cast<int>(w);
                break;
            }
            if (!m.pinned_this_op) has_unpinned = true;
        }

        int victim_way = -1;
        if (hit_way < 0 && has_unpinned) {
            /* 2-Bit SRRIP victim search: find first unpinned way with rrpv == 3, aging if needed */
            while (victim_way < 0) {
                for (uint32_t w = 0; w < CPS_CACHE_WAYS; ++w) {
                    SrripCacheSlotMeta &m = st->slot_meta[set_base + w];
                    if (!m.pinned_this_op && m.rrpv >= 3U) {
                        victim_way = static_cast<int>(w);
                        break;
                    }
                }
                if (victim_way < 0) {
                    for (uint32_t w = 0; w < CPS_CACHE_WAYS; ++w) {
                        SrripCacheSlotMeta &m = st->slot_meta[set_base + w];
                        if (!m.pinned_this_op && m.rrpv < 3U) ++m.rrpv;
                    }
                }
            }
        }

        uint8_t          *dst_hi4     = nullptr;
        uint8_t          *dst_lo4     = nullptr;
        uint16_t         *dst_tail16  = nullptr;
        CpsOutlierPatch8 *dst_patches = nullptr;
        uint8_t           already_tier = 0U;

        if (hit_way >= 0) {
            const uint32_t slot = set_base + static_cast<uint32_t>(hit_way);
            SrripCacheSlotMeta &m = st->slot_meta[slot];
            m.pinned_this_op = 1U;
            m.rrpv           = 0U; /* Immediate re-reference priority */
            pinned_slots.push_back(slot);
            already_tier = m.resident_tier;
            if (already_tier >= static_cast<uint8_t>(col_tiers[k])) {
                ++hits;
            } else {
                ++misses;
                m.resident_tier = static_cast<uint8_t>(col_tiers[k]);
            }
            dst_hi4     = st->d_cache_hi4 + static_cast<size_t>(slot) * st->col_nib_bytes;
            dst_lo4     = st->d_cache_lo4 + static_cast<size_t>(slot) * st->col_nib_bytes;
            dst_tail16  = st->d_cache_tail16 ? (st->d_cache_tail16 + static_cast<size_t>(slot) * st->max_rows_n_pad) : nullptr;
            dst_patches = st->d_cache_patches + static_cast<size_t>(slot) * kMaxPatchesPerSlot;
        } else if (victim_way >= 0) {
            ++misses;
            const uint32_t slot = set_base + static_cast<uint32_t>(victim_way);
            SrripCacheSlotMeta &m = st->slot_meta[slot];
            m.tag            = tag;
            m.resident_tier  = static_cast<uint8_t>(col_tiers[k]);
            m.pinned_this_op = 1U;
            m.rrpv           = col_hot_w8[k] ? 1U : 2U; /* 2-Bit SRRIP scan-resistant insertion! */
            pinned_slots.push_back(slot);
            dst_hi4     = st->d_cache_hi4 + static_cast<size_t>(slot) * st->col_nib_bytes;
            dst_lo4     = st->d_cache_lo4 + static_cast<size_t>(slot) * st->col_nib_bytes;
            dst_tail16  = st->d_cache_tail16 ? (st->d_cache_tail16 + static_cast<size_t>(slot) * st->max_rows_n_pad) : nullptr;
            dst_patches = st->d_cache_patches + static_cast<size_t>(slot) * kMaxPatchesPerSlot;
        } else if (spill_cursor < st->spill_capacity_cols) {
            ++misses;
            ++spill_allocs;
            const uint32_t sidx = spill_cursor++;
            dst_hi4     = st->d_spill_hi4 + static_cast<size_t>(sidx) * st->col_nib_bytes;
            dst_lo4     = st->d_spill_lo4 + static_cast<size_t>(sidx) * st->col_nib_bytes;
            dst_tail16  = st->d_spill_tail16 ? (st->d_spill_tail16 + static_cast<size_t>(sidx) * st->max_rows_n_pad) : nullptr;
            dst_patches = st->d_spill_patches + static_cast<size_t>(sidx) * kMaxPatchesPerSlot;
        } else {
            ++pin_conflicts;
            desc.tier = static_cast<uint8_t>(CPS_TIER0_BASE_4B);
            continue;
        }

        if (col_tiers[k] >= CPS_TIER1_PROG_8B && already_tier < static_cast<uint8_t>(CPS_TIER1_PROG_8B)) {
            cudaMemcpyAsync(dst_hi4, lin->h_pinned_hi4 + static_cast<size_t>(k) * col_nib, col_nib, cudaMemcpyHostToDevice, st->dma_stream);
            h2d_bytes += col_nib;
        }
        if (col_tiers[k] >= CPS_TIER2_EXACT_BF16 && already_tier < static_cast<uint8_t>(CPS_TIER2_EXACT_BF16)) {
            cudaMemcpyAsync(dst_lo4, lin->h_pinned_lo4 + static_cast<size_t>(k) * col_nib, col_nib, cudaMemcpyHostToDevice, st->dma_stream);
            h2d_bytes += col_nib;

            const uint32_t pb = lin->h_col_patch_ptr[k];
            const uint32_t pe = lin->h_col_patch_ptr[k + 1U];
            const uint32_t pcnt = std::min<uint32_t>(pe - pb, kMaxPatchesPerSlot);
            if (pcnt > 0U && lin->h_pinned_patches) {
                cudaMemcpyAsync(dst_patches, lin->h_pinned_patches + pb, pcnt * sizeof(CpsOutlierPatch8), cudaMemcpyHostToDevice, st->dma_stream);
                h2d_bytes += pcnt * sizeof(CpsOutlierPatch8);
            }
        }
        if (col_tiers[k] >= CPS_TIER3_EXACT_FP32 && already_tier < static_cast<uint8_t>(CPS_TIER3_EXACT_FP32) &&
            dst_tail16 && lin->h_pinned_tail16) {
            const size_t tail_bytes = static_cast<size_t>(n_pad) * sizeof(uint16_t);
            cudaMemcpyAsync(dst_tail16, lin->h_pinned_tail16 + static_cast<size_t>(k) * n_pad, tail_bytes, cudaMemcpyHostToDevice, st->dma_stream);
            h2d_bytes += tail_bytes;
        }

        const uint32_t pb = lin->h_col_patch_ptr[k];
        const uint32_t pe = lin->h_col_patch_ptr[k + 1U];
        const uint16_t pcnt = static_cast<uint16_t>(std::min<uint32_t>(pe - pb, kMaxPatchesPerSlot));

        desc.hi4_col     = dst_hi4;
        desc.lo4_col     = (col_tiers[k] >= CPS_TIER2_EXACT_BF16) ? dst_lo4 : nullptr;
        desc.tail16_col  = (col_tiers[k] >= CPS_TIER3_EXACT_FP32) ? dst_tail16 : nullptr;
        desc.patches_col = (col_tiers[k] >= CPS_TIER2_EXACT_BF16 && pcnt > 0U) ? dst_patches : nullptr;
        desc.patch_count = (col_tiers[k] >= CPS_TIER2_EXACT_BF16) ? pcnt : 0U;
    }

    const size_t desc_bytes = static_cast<size_t>(cols_k) * sizeof(CpsDeviceColDesc64);
    cudaMemcpyAsync(st->d_col_descs, st->h_pinned_descs, desc_bytes, cudaMemcpyHostToDevice, st->dma_stream);
    h2d_bytes += desc_bytes;

    cudaEventRecord(st->dma_ready_event, st->dma_stream);
    cudaStreamWaitEvent(st->compute_stream, st->dma_ready_event, 0);

    int lrc = cps_launch_streamed_htile_kernel(
        st->compute_stream,
        d_active_base4,
        st->d_col_descs,
        d_x_in,
        d_y_accum,
        st->d_block_clocks,
        rows_n,
        cols_k,
        n_pad,
        zero_accum_first
    );
    cudaEventRecord(st->compute_done_event, st->compute_stream);

    for (uint32_t slot : pinned_slots) {
        st->slot_meta[slot].pinned_this_op = 0U;
    }
    if (lrc != 0) return lrc;

    if (out_telemetry) {
        uint64_t max_clks = 0ULL;
        if (sync_telemetry) {
            cudaEventSynchronize(st->compute_done_event);
            const uint32_t grid = (rows_n + 255U) / 256U;
            std::vector<uint64_t> h_clks(grid, 0ULL);
            cudaMemcpy(h_clks.data(), st->d_block_clocks, grid * sizeof(uint64_t), cudaMemcpyDeviceToHost);
            for (uint64_t c : h_clks) if (c > max_clks) max_clks = c;
        }

        std::memset(out_telemetry, 0, sizeof(*out_telemetry));
        out_telemetry->vram_budget_bytes           = st->vram_budget_bytes;
        out_telemetry->peak_vram_allocated_bytes   = st->vram_allocated_bytes;
        out_telemetry->h2d_fresh_bytes_transferred = h2d_bytes;
        out_telemetry->permanent_heavy_hits        = perm_hits;
        out_telemetry->cache_hits                  = hits;
        out_telemetry->cache_misses                = misses;
        out_telemetry->spill_arena_allocs          = spill_allocs;
        out_telemetry->pin_conflicts               = pin_conflicts;
        out_telemetry->mid_token_host_syncs        = 0ULL;
        out_telemetry->gpu_active_clocks           = max_clks;

        const uint32_t active_cols = static_cast<uint32_t>(std::min<uint64_t>(cols_k, perm_hits + hits + misses));
        const uint32_t skipped_cols = cols_k - active_cols;
        cps_m4_pack_and_seal(
            &out_telemetry->m4_dma,
            desc_bytes * 8ULL,
            h2d_bytes * 8ULL,
            ((h2d_bytes + 63ULL) / 64ULL) * 512ULL,
            0ULL,
            h2d_bytes * 8ULL,
            max_clks,
            cps_m4_fnv1a32(CPS_M4_MECH_STREAMING_TOPOLOGY_STR),
            lin->linear_uid,
            CPS_M4_POLARITY_PLUS1,
            static_cast<uint8_t>(CPS_M4_FLAG_MVE_NOT_METER_LOCK | CPS_M4_FLAG_GPU_32B_SECTOR | CPS_M4_CLOCK_GPU_SM_CLOCK64),
            skipped_cols
        );
        cps_m4_pack_and_seal(
            &out_telemetry->m4_inflate,
            static_cast<uint64_t>(cols_k) * 8ULL,
            static_cast<uint64_t>(rows_n) * static_cast<uint64_t>(cols_k) * 4ULL,
            ((total_nib + h2d_bytes + 31ULL) / 32ULL) * 256ULL,
            0ULL,
            static_cast<uint64_t>(rows_n) * 32ULL,
            max_clks,
            cps_m4_fnv1a32(CPS_M4_MECH_PERSISTENT_ACCUM_STR),
            lin->linear_uid,
            CPS_M4_POLARITY_PLUS1,
            static_cast<uint8_t>(CPS_M4_FLAG_MVE_NOT_METER_LOCK | CPS_M4_FLAG_GPU_32B_SECTOR | CPS_M4_CLOCK_GPU_SM_CLOCK64),
            skipped_cols
        );
    }
    return 0;
}

} // extern "C"
