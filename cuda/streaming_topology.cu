/* streaming_topology.cu — Boundary-1 & Boundary-2 Async RAM-to-VRAM Streamer (Regimes 1, 2 & 3-Zone).
 *
 * ZERO runtime heavy-hitter sidecars and ZERO 64B-per-column descriptor H2D waste:
 *   - Full-precision columns live BAKED DIRECTLY INSIDE EACH LAYER'S CONTIGUOUS BASE SLAB
 *     ([col_map | baked_bf16/fp32 | e_max | base4]).
 *   - Zone 1B's WAYS=16 2-Bit SRRIP CacheArena + Conflict-Free SpillArena serves ONLY dynamic
 *     conditional plugs on folded columns via compact 4-byte uint32_t plug-slot words (and 0 B
 *     descriptor H2D transfer whenever active_plugs == 0, e.g. base/draft passes).
 */
#include "cps_topology.h"
#include <cuda_runtime.h>
#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <vector>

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
);

namespace {

constexpr uint32_t kMaxPatchesPerSlot = 64U;

size_t round_up64(size_t x) {
    return (x + 63U) & ~size_t(63U);
}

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

    /* Single contiguous pinned Layer Base Slab: [col_map | baked_bf16/fp32 | e_max | base4] */
    uint8_t          *h_pinned_layer_base;
    size_t            layer_base_bytes;
    size_t            off_col_map;
    size_t            off_baked;
    size_t            off_e_max;
    size_t            off_base4;

    /* Host copy of col_map[K] for O(1) skipping of baked columns during dynamic plug planning */
    std::vector<uint32_t> h_col_map;

    /* Pinned dynamic conditional plugs ONLY for the K_fold folded columns (0 bytes for baked cols!) */
    uint8_t          *h_pinned_hi4;
    uint8_t          *h_pinned_lo4;
    uint16_t         *h_pinned_tail16;
    uint32_t         *h_col_patch_ptr;
    CpsOutlierPatch8 *h_pinned_patches;

    /* Zone 1A Resident Layer Base Slab (NULL when layer rolls through Zone 3) */
    uint8_t          *d_resident_layer_base;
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

    /* Zone 3: Double-buffered rolling contiguous layer base slab */
    size_t            rolling_base_slot_bytes;
    uint8_t          *d_rolling_base[CPS_ROLLING_BASE_SLOTS];

    /* Compact 4-byte (uint32_t) plug-slot words for K_fold folded columns (16x smaller than 64B!) */
    uint32_t          desc_cap_cols;
    uint32_t         *h_pinned_plug_words;
    uint32_t         *d_fold_plug_words;
    uint64_t         *d_block_clocks;
    uint32_t          max_grid_blocks;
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

    const uint64_t all_attn_cost = static_cast<uint64_t>(total_layers) * attn_base_bytes_per_layer;
    if (rem >= all_attn_cost) {
        all_attn = 1U;
        rem -= all_attn_cost;
        z1a += all_attn_cost;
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

    out_plan->vram_budget_bytes           = vram_budget_bytes;
    out_plan->total_layers                = total_layers;
    out_plan->zone1a_full_resident_layers = full_layers;
    out_plan->zone1a_all_attn_resident    = all_attn;
    out_plan->zone1a_bytes                = z1a;
    out_plan->zone1b_arena_bytes          = zone1b_arena_bytes;
    out_plan->zone2_state_and_head_bytes  = zone2_state_and_head_bytes;
    out_plan->zone3_mlp_ring_bytes        = zone3_ring;
    out_plan->total_planned_vram_bytes    = z1a + fixed_floor;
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
    st->desc_cap_cols           = 18432U;
    st->h_pinned_plug_words     = nullptr;
    st->d_fold_plug_words       = nullptr;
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
        const size_t elem_b = enable_fp32_tail ? 4ULL : 2ULL;
        st->rolling_base_slot_bytes = static_cast<size_t>(st->desc_cap_cols) * (st->col_nib_bytes + 8U) +
                                      (static_cast<size_t>(st->desc_cap_cols / 4U) * st->max_rows_n_pad * elem_b);
        const size_t max_ring_each = static_cast<size_t>(vram_budget_bytes / 5ULL);
        if (st->rolling_base_slot_bytes > max_ring_each && max_ring_each >= st->col_nib_bytes * 64U) {
            st->rolling_base_slot_bytes = round_up64(max_ring_each);
        }
        rc = rc ? rc : alloc_vram_checked(st, reinterpret_cast<void **>(&st->d_rolling_base[0]), st->rolling_base_slot_bytes);
        rc = rc ? rc : alloc_vram_checked(st, reinterpret_cast<void **>(&st->d_rolling_base[1]), st->rolling_base_slot_bytes);
    }

    rc = rc ? rc : alloc_vram_checked(st, reinterpret_cast<void **>(&st->d_fold_plug_words), st->desc_cap_cols * sizeof(uint32_t));
    rc = rc ? rc : alloc_vram_checked(st, reinterpret_cast<void **>(&st->d_block_clocks), st->max_grid_blocks * sizeof(uint64_t));

    if (rc != 0 || cudaHostAlloc(reinterpret_cast<void **>(&st->h_pinned_plug_words), st->desc_cap_cols * sizeof(uint32_t), cudaHostAllocDefault) != cudaSuccess) {
        cps_gpu_streamer_destroy(st);
        return (rc != 0) ? rc : -3;
    }
    bind_host_numa_if_configured(st->h_pinned_plug_words, st->desc_cap_cols * sizeof(uint32_t));

    st->slot_meta.resize(total_slots);
    for (size_t i = 0; i < total_slots; ++i) {
        st->slot_meta[i].tag            = UINT64_MAX;
        st->slot_meta[i].resident_tier  = 0U;
        st->slot_meta[i].pinned_this_op = 0U;
        st->slot_meta[i].rrpv           = 3U;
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
    cudaFree(st->d_fold_plug_words);
    cudaFree(st->d_block_clocks);
    if (st->h_pinned_plug_words) cudaFreeHost(st->h_pinned_plug_words);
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
    CpsRegisteredLinear      **out_linear
) {
    if (!st || !mat || !out_linear || !mat->col_map) return -1;
    if (mat->header.rows_n_pad > st->max_rows_n_pad || mat->header.cols_k > st->desc_cap_cols) {
        return -2;
    }

    CpsRegisteredLinear *lin   = new CpsRegisteredLinear();
    lin->linear_uid            = linear_uid;
    lin->layer_idx             = layer_idx;
    lin->role                  = role;
    lin->header                = mat->header;
    lin->h_pinned_layer_base   = nullptr;
    lin->layer_base_bytes      = 0U;
    lin->off_col_map           = 0U;
    lin->off_baked             = 0U;
    lin->off_e_max             = 0U;
    lin->off_base4             = 0U;
    lin->h_pinned_hi4          = nullptr;
    lin->h_pinned_lo4          = nullptr;
    lin->h_pinned_tail16       = nullptr;
    lin->h_col_patch_ptr       = nullptr;
    lin->h_pinned_patches      = nullptr;
    lin->d_resident_layer_base = nullptr;

    const uint32_t cols_k     = mat->header.cols_k;
    const uint32_t baked_cnt  = mat->header.baked_cols_count;
    const uint32_t fold_cnt   = cps_folded_cols_count(&mat->header);
    const uint32_t n_pad      = mat->header.rows_n_pad;
    const size_t col_nib      = static_cast<size_t>(n_pad / 2U);
    const size_t total_nib    = static_cast<size_t>(fold_cnt) * col_nib;
    const size_t total_tail   = static_cast<size_t>(fold_cnt) * static_cast<size_t>(n_pad);
    const size_t baked_elem_b = (mat->header.source_dtype == CPS_SRC_FP32) ? sizeof(uint32_t) : sizeof(uint16_t);
    const size_t baked_bytes  = static_cast<size_t>(baked_cnt) * static_cast<size_t>(n_pad) * baked_elem_b;

    lin->h_col_map.assign(mat->col_map, mat->col_map + cols_k);

    lin->off_col_map      = 0U;
    lin->off_baked        = round_up64(lin->off_col_map + cols_k * sizeof(uint32_t));
    lin->off_e_max        = round_up64(lin->off_baked + baked_bytes);
    lin->off_base4        = round_up64(lin->off_e_max + fold_cnt);
    lin->layer_base_bytes = round_up64(lin->off_base4 + total_nib);

    if (cudaHostAlloc(reinterpret_cast<void **>(&lin->h_pinned_layer_base), lin->layer_base_bytes, cudaHostAllocDefault) != cudaSuccess) {
        cps_gpu_unregister_linear(st, lin);
        return -3;
    }
    bind_host_numa_if_configured(lin->h_pinned_layer_base, lin->layer_base_bytes);
    std::memset(lin->h_pinned_layer_base, 0, lin->layer_base_bytes);

    std::memcpy(lin->h_pinned_layer_base + lin->off_col_map, mat->col_map, cols_k * sizeof(uint32_t));
    if (baked_cnt > 0U) {
        const void *src_baked = (mat->header.source_dtype == CPS_SRC_FP32)
            ? static_cast<const void *>(mat->baked_fp32)
            : static_cast<const void *>(mat->baked_bf16);
        std::memcpy(lin->h_pinned_layer_base + lin->off_baked, src_baked, baked_bytes);
    }
    if (fold_cnt > 0U) {
        std::memcpy(lin->h_pinned_layer_base + lin->off_e_max, mat->e_max, fold_cnt);
        std::memcpy(lin->h_pinned_layer_base + lin->off_base4, mat->base4, total_nib);

        cudaHostAlloc(reinterpret_cast<void **>(&lin->h_pinned_hi4), total_nib, cudaHostAllocDefault);
        cudaHostAlloc(reinterpret_cast<void **>(&lin->h_pinned_lo4), total_nib, cudaHostAllocDefault);
        bind_host_numa_if_configured(lin->h_pinned_hi4, total_nib);
        bind_host_numa_if_configured(lin->h_pinned_lo4, total_nib);
        std::memcpy(lin->h_pinned_hi4, mat->plug_hi4, total_nib);
        std::memcpy(lin->h_pinned_lo4, mat->plug_lo4, total_nib);

        if (mat->header.source_dtype == CPS_SRC_FP32 && mat->plug_fp32_tail16) {
            cudaHostAlloc(reinterpret_cast<void **>(&lin->h_pinned_tail16), total_tail * sizeof(uint16_t), cudaHostAllocDefault);
            bind_host_numa_if_configured(lin->h_pinned_tail16, total_tail * sizeof(uint16_t));
            std::memcpy(lin->h_pinned_tail16, mat->plug_fp32_tail16, total_tail * sizeof(uint16_t));
        }
    }

    lin->h_col_patch_ptr = new uint32_t[static_cast<size_t>(fold_cnt) + 1U];
    std::memcpy(lin->h_col_patch_ptr, mat->col_patch_ptr, (static_cast<size_t>(fold_cnt) + 1U) * sizeof(uint32_t));
    if (mat->header.outlier_count > 0U && mat->patches) {
        cudaHostAlloc(reinterpret_cast<void **>(&lin->h_pinned_patches), mat->header.outlier_count * sizeof(CpsOutlierPatch8), cudaHostAllocDefault);
        std::memcpy(lin->h_pinned_patches, mat->patches, mat->header.outlier_count * sizeof(CpsOutlierPatch8));
    }

    const int should_pin_base = (st->regime == CPS_REGIME1_RESIDENT_BASE) ? 1 : (keep_base_resident ? 1 : 0);
    if (should_pin_base && st->regime != CPS_REGIME2_MASSIVE_ROLLING_ALL) {
        int rc = alloc_vram_checked(st, reinterpret_cast<void **>(&lin->d_resident_layer_base), lin->layer_base_bytes);
        if (rc != 0) {
            cps_gpu_unregister_linear(st, lin);
            return rc;
        }
        cudaMemcpy(lin->d_resident_layer_base, lin->h_pinned_layer_base, lin->layer_base_bytes, cudaMemcpyHostToDevice);
    }

    *out_linear = lin;
    return 0;
}

void cps_gpu_unregister_linear(CpsGpuStreamer *st, CpsRegisteredLinear *lin) {
    if (!lin) return;
    if (lin->d_resident_layer_base) {
        cudaFree(lin->d_resident_layer_base);
        cps_gpu_streamer_uncharge_vram(st, lin->layer_base_bytes);
    }
    if (lin->h_pinned_layer_base) cudaFreeHost(lin->h_pinned_layer_base);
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

    const uint32_t rows_n    = lin->header.rows_n;
    const uint32_t cols_k    = lin->header.cols_k;
    const uint32_t baked_cnt = lin->header.baked_cols_count;
    const uint32_t fold_cnt  = cps_folded_cols_count(&lin->header);
    const uint32_t n_pad     = lin->header.rows_n_pad;
    const int is_fp32        = (lin->header.source_dtype == CPS_SRC_FP32) ? 1 : 0;
    const size_t col_nib     = static_cast<size_t>(n_pad / 2U);

    cudaStreamWaitEvent(st->dma_stream, st->compute_done_event, 0);

    uint64_t h2d_bytes     = 0ULL;
    uint64_t hits          = 0ULL;
    uint64_t misses        = 0ULL;
    uint64_t spill_allocs  = 0ULL;
    uint64_t pin_conflicts = 0ULL;
    uint32_t spill_cursor  = 0U;

    uint8_t *d_layer_base = lin->d_resident_layer_base;
    if (!d_layer_base) {
        if (lin->layer_base_bytes > st->rolling_base_slot_bytes) return -4;
        uint32_t ring_idx = (st->rolling_cursor++) & 1U;
        d_layer_base = st->d_rolling_base[ring_idx];
        cudaMemcpyAsync(d_layer_base, lin->h_pinned_layer_base, lin->layer_base_bytes, cudaMemcpyHostToDevice, st->dma_stream);
        h2d_bytes += lin->layer_base_bytes;
    }

    const uint32_t *d_col_map    = reinterpret_cast<const uint32_t *>(d_layer_base + lin->off_col_map);
    const uint16_t *d_baked_bf16 = (!is_fp32 && baked_cnt > 0U) ? reinterpret_cast<const uint16_t *>(d_layer_base + lin->off_baked) : nullptr;
    const uint32_t *d_baked_fp32 = (is_fp32 && baked_cnt > 0U)  ? reinterpret_cast<const uint32_t *>(d_layer_base + lin->off_baked) : nullptr;
    const uint8_t  *d_e_max      = (fold_cnt > 0U) ? (d_layer_base + lin->off_e_max) : nullptr;
    const uint8_t  *d_base4      = (fold_cnt > 0U) ? (d_layer_base + lin->off_base4) : nullptr;

    /* Fast path: when no dynamic plugs are active (base/draft pass, or 100%-baked layer),
     * transfer ZERO descriptor bytes and launch directly! */
    const bool any_plugs_requested = (fold_cnt > 0U) && (background_tier > CPS_TIER0_BASE_4B || (channel_plan && plan_count > 0U));
    const uint32_t *d_active_plug_words = nullptr;
    std::vector<uint32_t> pinned_slots;

    if (any_plugs_requested) {
        std::vector<CpsPlugTier> fold_tiers(fold_cnt, background_tier);
        std::vector<uint8_t> fold_hot_w8(fold_cnt, 0U);
        uint32_t non_base_fold_count = (background_tier > CPS_TIER0_BASE_4B) ? fold_cnt : 0U;

        if (channel_plan) {
            for (uint32_t i = 0; i < plan_count; ++i) {
                const uint32_t k = channel_plan[i].col_k;
                if (k >= cols_k) continue;
                const uint32_t cmap = lin->h_col_map[k];
                if (CPS_COL_IS_BAKED(cmap)) continue; /* Already baked inside layer — 0 runtime work! */
                const uint32_t f = cmap;
                if (channel_plan[i].tier > fold_tiers[f]) {
                    if (fold_tiers[f] == CPS_TIER0_BASE_4B) ++non_base_fold_count;
                    fold_tiers[f] = channel_plan[i].tier;
                }
                if (channel_plan[i].is_hot_w8) fold_hot_w8[f] = 1U;
            }
        }

        if (non_base_fold_count > 0U) {
            pinned_slots.reserve(non_base_fold_count);
            for (uint32_t f = 0; f < fold_cnt; ++f) {
                const CpsPlugTier req_t = fold_tiers[f];
                if (req_t == CPS_TIER0_BASE_4B) {
                    st->h_pinned_plug_words[f] = 0U;
                    continue;
                }

                const uint64_t tag = (static_cast<uint64_t>(lin->linear_uid) << 32U) | static_cast<uint64_t>(f);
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

                uint8_t          *dst_hi4      = nullptr;
                uint8_t          *dst_lo4      = nullptr;
                uint16_t         *dst_tail16   = nullptr;
                CpsOutlierPatch8 *dst_patches  = nullptr;
                uint8_t           already_tier = 0U;
                uint8_t           is_spill     = 0U;
                uint32_t          chosen_slot  = 0U;

                if (hit_way >= 0) {
                    chosen_slot = set_base + static_cast<uint32_t>(hit_way);
                    SrripCacheSlotMeta &m = st->slot_meta[chosen_slot];
                    m.pinned_this_op = 1U;
                    m.rrpv           = 0U;
                    pinned_slots.push_back(chosen_slot);
                    already_tier = m.resident_tier;
                    if (already_tier >= static_cast<uint8_t>(req_t)) {
                        ++hits;
                    } else {
                        ++misses;
                        m.resident_tier = static_cast<uint8_t>(req_t);
                    }
                    dst_hi4     = st->d_cache_hi4 + static_cast<size_t>(chosen_slot) * st->col_nib_bytes;
                    dst_lo4     = st->d_cache_lo4 + static_cast<size_t>(chosen_slot) * st->col_nib_bytes;
                    dst_tail16  = st->d_cache_tail16 ? (st->d_cache_tail16 + static_cast<size_t>(chosen_slot) * st->max_rows_n_pad) : nullptr;
                    dst_patches = st->d_cache_patches + static_cast<size_t>(chosen_slot) * kMaxPatchesPerSlot;
                } else if (victim_way >= 0) {
                    ++misses;
                    chosen_slot = set_base + static_cast<uint32_t>(victim_way);
                    SrripCacheSlotMeta &m = st->slot_meta[chosen_slot];
                    m.tag            = tag;
                    m.resident_tier  = static_cast<uint8_t>(req_t);
                    m.pinned_this_op = 1U;
                    m.rrpv           = fold_hot_w8[f] ? 1U : 2U;
                    pinned_slots.push_back(chosen_slot);
                    dst_hi4     = st->d_cache_hi4 + static_cast<size_t>(chosen_slot) * st->col_nib_bytes;
                    dst_lo4     = st->d_cache_lo4 + static_cast<size_t>(chosen_slot) * st->col_nib_bytes;
                    dst_tail16  = st->d_cache_tail16 ? (st->d_cache_tail16 + static_cast<size_t>(chosen_slot) * st->max_rows_n_pad) : nullptr;
                    dst_patches = st->d_cache_patches + static_cast<size_t>(chosen_slot) * kMaxPatchesPerSlot;
                } else if (spill_cursor < st->spill_capacity_cols) {
                    ++misses;
                    ++spill_allocs;
                    is_spill    = 1U;
                    chosen_slot = spill_cursor++;
                    dst_hi4     = st->d_spill_hi4 + static_cast<size_t>(chosen_slot) * st->col_nib_bytes;
                    dst_lo4     = st->d_spill_lo4 + static_cast<size_t>(chosen_slot) * st->col_nib_bytes;
                    dst_tail16  = st->d_spill_tail16 ? (st->d_spill_tail16 + static_cast<size_t>(chosen_slot) * st->max_rows_n_pad) : nullptr;
                    dst_patches = st->d_spill_patches + static_cast<size_t>(chosen_slot) * kMaxPatchesPerSlot;
                } else {
                    ++pin_conflicts;
                    st->h_pinned_plug_words[f] = 0U;
                    continue;
                }

                if (req_t >= CPS_TIER1_PROG_8B && already_tier < static_cast<uint8_t>(CPS_TIER1_PROG_8B)) {
                    cudaMemcpyAsync(dst_hi4, lin->h_pinned_hi4 + static_cast<size_t>(f) * col_nib, col_nib, cudaMemcpyHostToDevice, st->dma_stream);
                    h2d_bytes += col_nib;
                }
                const uint32_t pb = lin->h_col_patch_ptr[f];
                const uint32_t pe = lin->h_col_patch_ptr[f + 1U];
                const uint32_t pcnt = std::min<uint32_t>(pe - pb, kMaxPatchesPerSlot);

                if (req_t >= CPS_TIER2_EXACT_BF16 && already_tier < static_cast<uint8_t>(CPS_TIER2_EXACT_BF16)) {
                    cudaMemcpyAsync(dst_lo4, lin->h_pinned_lo4 + static_cast<size_t>(f) * col_nib, col_nib, cudaMemcpyHostToDevice, st->dma_stream);
                    h2d_bytes += col_nib;
                    if (pcnt > 0U && lin->h_pinned_patches) {
                        cudaMemcpyAsync(dst_patches, lin->h_pinned_patches + pb, pcnt * sizeof(CpsOutlierPatch8), cudaMemcpyHostToDevice, st->dma_stream);
                        h2d_bytes += pcnt * sizeof(CpsOutlierPatch8);
                    }
                }
                if (req_t >= CPS_TIER3_EXACT_FP32 && already_tier < static_cast<uint8_t>(CPS_TIER3_EXACT_FP32) &&
                    dst_tail16 && lin->h_pinned_tail16) {
                    const size_t tail_bytes = static_cast<size_t>(n_pad) * sizeof(uint16_t);
                    cudaMemcpyAsync(dst_tail16, lin->h_pinned_tail16 + static_cast<size_t>(f) * n_pad, tail_bytes, cudaMemcpyHostToDevice, st->dma_stream);
                    h2d_bytes += tail_bytes;
                }

                st->h_pinned_plug_words[f] = cps_pack_plug_word32(
                    static_cast<uint8_t>(req_t),
                    is_spill,
                    chosen_slot,
                    (req_t >= CPS_TIER2_EXACT_BF16) ? static_cast<uint16_t>(pcnt) : 0U
                );
            }

            const size_t pword_bytes = static_cast<size_t>(fold_cnt) * sizeof(uint32_t);
            cudaMemcpyAsync(st->d_fold_plug_words, st->h_pinned_plug_words, pword_bytes, cudaMemcpyHostToDevice, st->dma_stream);
            h2d_bytes += pword_bytes;
            d_active_plug_words = st->d_fold_plug_words;
        }
    }

    cudaEventRecord(st->dma_ready_event, st->dma_stream);
    cudaStreamWaitEvent(st->compute_stream, st->dma_ready_event, 0);

    CpsArenaDevicePtrs arenas{
        st->d_cache_hi4, st->d_cache_lo4, st->d_cache_tail16, st->d_cache_patches,
        st->d_spill_hi4, st->d_spill_lo4, st->d_spill_tail16, st->d_spill_patches,
        st->col_nib_bytes, st->max_rows_n_pad
    };

    int lrc = cps_launch_streamed_htile_kernel(
        st->compute_stream,
        d_col_map,
        d_baked_bf16,
        d_baked_fp32,
        d_e_max,
        d_base4,
        d_active_plug_words,
        arenas,
        d_x_in,
        d_y_accum,
        st->d_block_clocks,
        rows_n,
        cols_k,
        n_pad,
        is_fp32,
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
        out_telemetry->baked_cols_in_layer         = baked_cnt;
        out_telemetry->cache_hits                  = hits;
        out_telemetry->cache_misses                = misses;
        out_telemetry->spill_arena_allocs          = spill_allocs;
        out_telemetry->pin_conflicts               = pin_conflicts;
        out_telemetry->mid_token_host_syncs        = 0ULL;
        out_telemetry->gpu_active_clocks           = max_clks;

        const uint64_t dma_sectors = ((h2d_bytes + 31ULL) / 32ULL) * 256ULL;
        cps_m4_pack_and_seal(
            &out_telemetry->m4_dma,
            static_cast<uint64_t>(d_active_plug_words ? (fold_cnt * sizeof(uint32_t) * 8ULL) : 64ULL),
            h2d_bytes * 8ULL,
            dma_sectors,
            0ULL,
            h2d_bytes * 8ULL,
            max_clks,
            cps_m4_fnv1a32(CPS_M4_MECH_STREAMING_TOPOLOGY_STR),
            lin->layer_idx,
            CPS_M4_POLARITY_PLUS1,
            static_cast<uint8_t>(CPS_M4_FLAG_MVE_NOT_METER_LOCK | CPS_M4_FLAG_GPU_32B_SECTOR | CPS_M4_CLOCK_GPU_SM_CLOCK64),
            static_cast<uint32_t>(hits)
        );

        const uint64_t baked_elem_b = is_fp32 ? 4ULL : 2ULL;
        const uint64_t compute_payload_bits = static_cast<uint64_t>(rows_n) * static_cast<uint64_t>(fold_cnt) * 4ULL +
                                              static_cast<uint64_t>(rows_n) * static_cast<uint64_t>(baked_cnt) * baked_elem_b * 8ULL +
                                              h2d_bytes * 8ULL;
        cps_m4_pack_and_seal(
            &out_telemetry->m4_inflate,
            64ULL * 8ULL,
            compute_payload_bits,
            ((compute_payload_bits + 255ULL) / 256ULL) * 256ULL,
            0ULL,
            static_cast<uint64_t>(rows_n) * 32ULL,
            max_clks,
            cps_m4_fnv1a32(CPS_M4_MECH_PERSISTENT_ACCUM_STR),
            lin->layer_idx,
            CPS_M4_POLARITY_PLUS1,
            static_cast<uint8_t>(CPS_M4_FLAG_MVE_NOT_METER_LOCK | CPS_M4_FLAG_GPU_32B_SECTOR | CPS_M4_CLOCK_GPU_SM_CLOCK64),
            0U
        );
    }

    return 0;
}

} // extern "C"
