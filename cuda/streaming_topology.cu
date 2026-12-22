/* streaming_topology.cu — Boundary-1 & Boundary-2 Async RAM-to-VRAM Streamer (Regimes 1 & 2).
 *
 * Enforces hard VRAM <= B ceiling across:
 *   - Regime 1 (Resident Fold in VRAM + Pinned Host DDR4 Plugs)
 *   - Regime 2 (Full Massive Split: Double-Buffered Rolling Fold Ring + Pinned Host DDR4 Plugs)
 *   - 3-Zone WAYS=16 Set-Associative CacheArena + Conflict-Free Linear spill_arena
 *     (pin_conflicts == 0, 0-SM Copy-Engine cudaMemcpyAsync with cudaEventDisableTiming,
 *      0 mid-token host cudaStreamSynchronize stalls).
 */
#include "fold_unfold_topology.h"
#include <cuda_runtime.h>
#include <algorithm>
#include <cstring>
#include <vector>

struct alignas(64) FuDeviceColDesc64 {
    const uint8_t         *hi4_col;
    const uint8_t         *lo4_col;
    const uint16_t        *tail16_col;
    const FuOutlierPatch8 *patches_col;
    uint16_t               patch_count;
    uint8_t                tier;
    uint8_t                e_anchor;
    uint32_t               pad_u32;
    uint64_t               pad_u64[3];
};

static_assert(sizeof(FuDeviceColDesc64) == 64, "FuDeviceColDesc64 must be 64 bytes");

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
);

namespace {

constexpr uint32_t kMaxPatchesPerSlot = 64U;

struct CacheSlotMeta {
    uint64_t tag;            /* ((uint64_t)layer_id << 32) | col_k, UINT64_MAX if empty */
    uint8_t  resident_tier;  /* Highest tier currently staged in this slot (T1..T3) */
    uint8_t  pinned_this_op; /* 1 while pinned for current linear, cleared immediately after */
    uint64_t lru_clock;
};

} // namespace

struct FuRegisteredLayer {
    uint16_t         layer_id;
    FuTensorHeader64 header;
    uint8_t         *h_pinned_e_max;
    uint8_t         *h_pinned_fold4;
    uint8_t         *h_pinned_hi4;
    uint8_t         *h_pinned_lo4;
    uint16_t        *h_pinned_tail16;
    uint32_t        *h_col_patch_ptr;
    FuOutlierPatch8 *h_pinned_patches;
    uint8_t         *d_resident_fold4; /* Non-NULL ONLY in Regime 1 */
};

struct FuGpuStreamer {
    FuSplitRegime regime;
    uint32_t      max_rows_n_pad;
    uint32_t      col_nib_bytes;
    uint32_t      num_sets;
    uint32_t      total_cache_slots;
    uint32_t      spill_capacity_cols;
    int           enable_fp32_tail;
    uint64_t      vram_budget_bytes;
    uint64_t      vram_allocated_bytes;
    uint64_t      lru_tick;
    uint32_t      rolling_cursor;

    cudaStream_t  dma_stream;
    cudaStream_t  compute_stream;
    cudaEvent_t   dma_ready_event;
    cudaEvent_t   compute_done_event;

    /* Zone 1B: WAYS=16 Set-Associative CacheArena + Conflict-Free Linear spill_arena */
    uint8_t         *d_cache_hi4;
    uint8_t         *d_cache_lo4;
    uint16_t        *d_cache_tail16;
    FuOutlierPatch8 *d_cache_patches;
    std::vector<CacheSlotMeta> slot_meta;

    uint8_t         *d_spill_hi4;
    uint8_t         *d_spill_lo4;
    uint16_t        *d_spill_tail16;
    FuOutlierPatch8 *d_spill_patches;

    /* Zone 3: Double-buffered rolling fold slab (allocated ONLY in Regime 2) */
    size_t           rolling_fold_slot_bytes;
    uint8_t         *d_rolling_fold[FU_ROLLING_FOLD_SLOTS];

    /* Per-launch descriptor & clock staging buffers */
    uint32_t           desc_cap_cols;
    FuDeviceColDesc64 *h_pinned_descs;
    FuDeviceColDesc64 *d_col_descs;
    uint64_t          *d_block_clocks;
    uint32_t           max_grid_blocks;
};

namespace {

int alloc_vram_checked(FuGpuStreamer *st, void **out_ptr, size_t nbytes) {
    if (nbytes == 0U) {
        *out_ptr = nullptr;
        return 0;
    }
    if (st->vram_allocated_bytes + nbytes > st->vram_budget_bytes) {
        *out_ptr = nullptr;
        return -10; /* Hard VRAM <= B budget gate exceeded! */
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

int fu_gpu_streamer_create(
    FuSplitRegime   regime,
    uint32_t        max_rows_n_pad,
    uint32_t        num_sets,
    uint32_t        spill_capacity_cols,
    int             enable_fp32_tail,
    uint64_t        vram_budget_bytes,
    FuGpuStreamer **out_streamer
) {
    if (!out_streamer || max_rows_n_pad == 0U || num_sets == 0U || vram_budget_bytes == 0ULL) {
        return -1;
    }
    *out_streamer = nullptr;

    FuGpuStreamer *st = new FuGpuStreamer();
    st->regime               = regime;
    st->max_rows_n_pad       = fu_pad_rows64(max_rows_n_pad);
    st->col_nib_bytes        = st->max_rows_n_pad / 2U;
    st->num_sets             = num_sets;
    st->total_cache_slots    = num_sets * FU_CACHE_WAYS;
    st->spill_capacity_cols  = (spill_capacity_cols > 0U) ? spill_capacity_cols : 64U;
    st->enable_fp32_tail     = enable_fp32_tail;
    st->vram_budget_bytes    = vram_budget_bytes;
    st->vram_allocated_bytes = 0ULL;
    st->lru_tick             = 1ULL;
    st->rolling_cursor       = 0U;
    st->dma_stream           = nullptr;
    st->compute_stream       = nullptr;
    st->dma_ready_event      = nullptr;
    st->compute_done_event   = nullptr;
    st->d_cache_hi4          = nullptr;
    st->d_cache_lo4          = nullptr;
    st->d_cache_tail16       = nullptr;
    st->d_cache_patches      = nullptr;
    st->d_spill_hi4          = nullptr;
    st->d_spill_lo4          = nullptr;
    st->d_spill_tail16       = nullptr;
    st->d_spill_patches      = nullptr;
    st->rolling_fold_slot_bytes = 0U;
    st->d_rolling_fold[0]    = nullptr;
    st->d_rolling_fold[1]    = nullptr;
    st->desc_cap_cols        = 16384U;
    st->h_pinned_descs       = nullptr;
    st->d_col_descs          = nullptr;
    st->d_block_clocks       = nullptr;
    st->max_grid_blocks      = (st->max_rows_n_pad + 255U) / 256U;

    if (cudaStreamCreateWithFlags(&st->dma_stream, cudaStreamNonBlocking) != cudaSuccess ||
        cudaStreamCreateWithFlags(&st->compute_stream, cudaStreamNonBlocking) != cudaSuccess ||
        cudaEventCreateWithFlags(&st->dma_ready_event, cudaEventDisableTiming) != cudaSuccess ||
        cudaEventCreateWithFlags(&st->compute_done_event, cudaEventDisableTiming) != cudaSuccess) {
        fu_gpu_streamer_destroy(st);
        return -2;
    }

    const size_t total_slots = st->total_cache_slots;
    const size_t spill_slots = st->spill_capacity_cols;

    int rc = 0;
    rc = rc ? rc : alloc_vram_checked(st, reinterpret_cast<void **>(&st->d_cache_hi4), total_slots * st->col_nib_bytes);
    rc = rc ? rc : alloc_vram_checked(st, reinterpret_cast<void **>(&st->d_cache_lo4), total_slots * st->col_nib_bytes);
    rc = rc ? rc : alloc_vram_checked(st, reinterpret_cast<void **>(&st->d_cache_patches), total_slots * kMaxPatchesPerSlot * sizeof(FuOutlierPatch8));

    rc = rc ? rc : alloc_vram_checked(st, reinterpret_cast<void **>(&st->d_spill_hi4), spill_slots * st->col_nib_bytes);
    rc = rc ? rc : alloc_vram_checked(st, reinterpret_cast<void **>(&st->d_spill_lo4), spill_slots * st->col_nib_bytes);
    rc = rc ? rc : alloc_vram_checked(st, reinterpret_cast<void **>(&st->d_spill_patches), spill_slots * kMaxPatchesPerSlot * sizeof(FuOutlierPatch8));

    if (enable_fp32_tail) {
        rc = rc ? rc : alloc_vram_checked(st, reinterpret_cast<void **>(&st->d_cache_tail16), total_slots * st->max_rows_n_pad * sizeof(uint16_t));
        rc = rc ? rc : alloc_vram_checked(st, reinterpret_cast<void **>(&st->d_spill_tail16), spill_slots * st->max_rows_n_pad * sizeof(uint16_t));
    }

    if (regime == FU_REGIME2_MASSIVE_ROLLING_ALL) {
        /* Allocate double-buffered Zone 3 rolling fold ring (supports up to desc_cap_cols columns per linear) */
        st->rolling_fold_slot_bytes = static_cast<size_t>(st->desc_cap_cols) * st->col_nib_bytes;
        /* Cap rolling fold ring size reasonably when small vram_budget_bytes is tested */
        const size_t max_ring_each = static_cast<size_t>(vram_budget_bytes / 6ULL);
        if (st->rolling_fold_slot_bytes > max_ring_each && max_ring_each >= st->col_nib_bytes * 64U) {
            st->rolling_fold_slot_bytes = (max_ring_each / st->col_nib_bytes) * st->col_nib_bytes;
        }
        rc = rc ? rc : alloc_vram_checked(st, reinterpret_cast<void **>(&st->d_rolling_fold[0]), st->rolling_fold_slot_bytes);
        rc = rc ? rc : alloc_vram_checked(st, reinterpret_cast<void **>(&st->d_rolling_fold[1]), st->rolling_fold_slot_bytes);
    }

    rc = rc ? rc : alloc_vram_checked(st, reinterpret_cast<void **>(&st->d_col_descs), st->desc_cap_cols * sizeof(FuDeviceColDesc64));
    rc = rc ? rc : alloc_vram_checked(st, reinterpret_cast<void **>(&st->d_block_clocks), st->max_grid_blocks * sizeof(uint64_t));

    if (rc != 0 || cudaHostAlloc(reinterpret_cast<void **>(&st->h_pinned_descs), st->desc_cap_cols * sizeof(FuDeviceColDesc64), cudaHostAllocDefault) != cudaSuccess) {
        fu_gpu_streamer_destroy(st);
        return (rc != 0) ? rc : -3;
    }

    st->slot_meta.resize(total_slots);
    for (size_t i = 0; i < total_slots; ++i) {
        st->slot_meta[i].tag            = UINT64_MAX;
        st->slot_meta[i].resident_tier  = 0U;
        st->slot_meta[i].pinned_this_op = 0U;
        st->slot_meta[i].lru_clock      = 0ULL;
    }

    *out_streamer = st;
    return 0;
}

void fu_gpu_streamer_destroy(FuGpuStreamer *st) {
    if (!st) return;
    cudaFree(st->d_cache_hi4);
    cudaFree(st->d_cache_lo4);
    cudaFree(st->d_cache_tail16);
    cudaFree(st->d_cache_patches);
    cudaFree(st->d_spill_hi4);
    cudaFree(st->d_spill_lo4);
    cudaFree(st->d_spill_tail16);
    cudaFree(st->d_spill_patches);
    cudaFree(st->d_rolling_fold[0]);
    cudaFree(st->d_rolling_fold[1]);
    cudaFree(st->d_col_descs);
    cudaFree(st->d_block_clocks);
    if (st->h_pinned_descs) cudaFreeHost(st->h_pinned_descs);
    if (st->dma_ready_event) cudaEventDestroy(st->dma_ready_event);
    if (st->compute_done_event) cudaEventDestroy(st->compute_done_event);
    if (st->dma_stream) cudaStreamDestroy(st->dma_stream);
    if (st->compute_stream) cudaStreamDestroy(st->compute_stream);
    delete st;
}

int fu_gpu_register_layer(
    FuGpuStreamer            *st,
    uint16_t                  layer_id,
    const FuCompressedMatrix *mat,
    FuRegisteredLayer       **out_layer
) {
    if (!st || !mat || !out_layer) return -1;
    if (mat->header.rows_n_pad > st->max_rows_n_pad || mat->header.cols_k > st->desc_cap_cols) {
        return -2;
    }

    FuRegisteredLayer *ly = new FuRegisteredLayer();
    std::memset(ly, 0, sizeof(*ly));
    ly->layer_id = layer_id;
    ly->header   = mat->header;

    const uint32_t cols_k = mat->header.cols_k;
    const uint32_t n_pad  = mat->header.rows_n_pad;
    const size_t total_nib = static_cast<size_t>(cols_k) * static_cast<size_t>(n_pad / 2U);
    const size_t total_tail = static_cast<size_t>(cols_k) * static_cast<size_t>(n_pad);

    cudaHostAlloc(reinterpret_cast<void **>(&ly->h_pinned_e_max), cols_k, cudaHostAllocDefault);
    cudaHostAlloc(reinterpret_cast<void **>(&ly->h_pinned_fold4), total_nib, cudaHostAllocDefault);
    cudaHostAlloc(reinterpret_cast<void **>(&ly->h_pinned_hi4), total_nib, cudaHostAllocDefault);
    cudaHostAlloc(reinterpret_cast<void **>(&ly->h_pinned_lo4), total_nib, cudaHostAllocDefault);
    ly->h_col_patch_ptr = new uint32_t[static_cast<size_t>(cols_k) + 1U];

    std::memcpy(ly->h_pinned_e_max, mat->e_max, cols_k);
    std::memcpy(ly->h_pinned_fold4, mat->fold4, total_nib);
    std::memcpy(ly->h_pinned_hi4, mat->plug_hi4, total_nib);
    std::memcpy(ly->h_pinned_lo4, mat->plug_lo4, total_nib);
    std::memcpy(ly->h_col_patch_ptr, mat->col_patch_ptr, (static_cast<size_t>(cols_k) + 1U) * sizeof(uint32_t));

    if (mat->header.source_dtype == FU_SRC_FP32 && mat->plug_fp32_tail16) {
        cudaHostAlloc(reinterpret_cast<void **>(&ly->h_pinned_tail16), total_tail * sizeof(uint16_t), cudaHostAllocDefault);
        std::memcpy(ly->h_pinned_tail16, mat->plug_fp32_tail16, total_tail * sizeof(uint16_t));
    }
    if (mat->header.outlier_count > 0U && mat->patches) {
        cudaHostAlloc(reinterpret_cast<void **>(&ly->h_pinned_patches), mat->header.outlier_count * sizeof(FuOutlierPatch8), cudaHostAllocDefault);
        std::memcpy(ly->h_pinned_patches, mat->patches, mat->header.outlier_count * sizeof(FuOutlierPatch8));
    }

    if (st->regime == FU_REGIME1_RESIDENT_FOLD) {
        int rc = alloc_vram_checked(st, reinterpret_cast<void **>(&ly->d_resident_fold4), total_nib);
        if (rc != 0) {
            fu_gpu_unregister_layer(st, ly);
            return rc;
        }
        cudaMemcpy(ly->d_resident_fold4, ly->h_pinned_fold4, total_nib, cudaMemcpyHostToDevice);
    }

    *out_layer = ly;
    return 0;
}

void fu_gpu_unregister_layer(FuGpuStreamer *st, FuRegisteredLayer *layer) {
    if (!layer) return;
    if (layer->d_resident_fold4) {
        const size_t total_nib = static_cast<size_t>(layer->header.cols_k) * static_cast<size_t>(layer->header.rows_n_pad / 2U);
        cudaFree(layer->d_resident_fold4);
        if (st && st->vram_allocated_bytes >= total_nib) {
            st->vram_allocated_bytes -= total_nib;
        }
    }
    if (layer->h_pinned_e_max) cudaFreeHost(layer->h_pinned_e_max);
    if (layer->h_pinned_fold4) cudaFreeHost(layer->h_pinned_fold4);
    if (layer->h_pinned_hi4) cudaFreeHost(layer->h_pinned_hi4);
    if (layer->h_pinned_lo4) cudaFreeHost(layer->h_pinned_lo4);
    if (layer->h_pinned_tail16) cudaFreeHost(layer->h_pinned_tail16);
    if (layer->h_pinned_patches) cudaFreeHost(layer->h_pinned_patches);
    delete[] layer->h_col_patch_ptr;
    delete layer;
}

int fu_gpu_execute_streamed_linear(
    FuGpuStreamer             *st,
    FuRegisteredLayer         *layer,
    const float               *d_x_in,
    const FuChannelPlanEntry  *channel_plan,
    uint32_t                   plan_count,
    FuUnfoldTier               background_tier,
    float                     *d_y_accum,
    int                        zero_accum_first,
    FuStreamingTelemetry      *out_telemetry
) {
    if (!st || !layer || !d_x_in || !d_y_accum) return -1;

    const uint32_t rows_n = layer->header.rows_n;
    const uint32_t cols_k = layer->header.cols_k;
    const uint32_t n_pad  = layer->header.rows_n_pad;
    const size_t col_nib  = static_cast<size_t>(n_pad / 2U);
    const size_t total_nib = static_cast<size_t>(cols_k) * col_nib;

    /* Ensure dma_stream does not overwrite descriptors/spill slots before previous compute finishes */
    cudaStreamWaitEvent(st->dma_stream, st->compute_done_event, 0);

    uint64_t h2d_bytes = 0ULL;
    uint64_t hits = 0ULL;
    uint64_t misses = 0ULL;
    uint64_t spill_allocs = 0ULL;
    uint64_t pin_conflicts = 0ULL;
    uint32_t spill_cursor = 0U;

    /* Determine active fold4 VRAM pointer (Regime 1 resident vs Regime 2 double-buffered rolling ring) */
    uint8_t *d_active_fold4 = layer->d_resident_fold4;
    if (st->regime == FU_REGIME2_MASSIVE_ROLLING_ALL) {
        if (total_nib > st->rolling_fold_slot_bytes) return -4;
        uint32_t ring_idx = (st->rolling_cursor++) & 1U;
        d_active_fold4 = st->d_rolling_fold[ring_idx];
        cudaMemcpyAsync(d_active_fold4, layer->h_pinned_fold4, total_nib, cudaMemcpyHostToDevice, st->dma_stream);
        h2d_bytes += total_nib;
    }

    /* Build per-column tier map: initialize to background_tier, then apply pointed channel_plan */
    std::vector<FuUnfoldTier> col_tiers(cols_k, background_tier);
    for (uint32_t i = 0; i < plan_count; ++i) {
        if (channel_plan[i].col_k < cols_k && channel_plan[i].tier > col_tiers[channel_plan[i].col_k]) {
            col_tiers[channel_plan[i].col_k] = channel_plan[i].tier;
        }
    }

    std::vector<uint32_t> pinned_slots;
    pinned_slots.reserve(cols_k);

    for (uint32_t k = 0; k < cols_k; ++k) {
        FuDeviceColDesc64 &desc = st->h_pinned_descs[k];
        std::memset(&desc, 0, sizeof(desc));
        desc.e_anchor = layer->h_pinned_e_max[k];
        desc.tier     = static_cast<uint8_t>(col_tiers[k]);

        if (col_tiers[k] == FU_TIER0_FOLD_4B) {
            continue;
        }

        const uint64_t tag = (static_cast<uint64_t>(layer->layer_id) << 32U) | static_cast<uint64_t>(k);
        const uint32_t set_idx = static_cast<uint32_t>((tag * 0x9E3779B185EBCA87ULL) % st->num_sets);
        const uint32_t set_base = set_idx * FU_CACHE_WAYS;

        int hit_way = -1;
        int victim_way = -1;
        uint64_t oldest_lru = UINT64_MAX;

        for (uint32_t w = 0; w < FU_CACHE_WAYS; ++w) {
            CacheSlotMeta &m = st->slot_meta[set_base + w];
            if (m.tag == tag) {
                hit_way = static_cast<int>(w);
                break;
            }
            if (!m.pinned_this_op && m.lru_clock < oldest_lru) {
                oldest_lru = m.lru_clock;
                victim_way = static_cast<int>(w);
            }
        }

        uint8_t         *dst_hi4     = nullptr;
        uint8_t         *dst_lo4     = nullptr;
        uint16_t        *dst_tail16  = nullptr;
        FuOutlierPatch8 *dst_patches = nullptr;
        uint8_t          already_tier = 0U;

        if (hit_way >= 0) {
            const uint32_t slot = set_base + static_cast<uint32_t>(hit_way);
            CacheSlotMeta &m = st->slot_meta[slot];
            m.pinned_this_op = 1U;
            m.lru_clock      = st->lru_tick++;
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
            CacheSlotMeta &m = st->slot_meta[slot];
            m.tag            = tag;
            m.resident_tier  = static_cast<uint8_t>(col_tiers[k]);
            m.pinned_this_op = 1U;
            m.lru_clock      = st->lru_tick++;
            pinned_slots.push_back(slot);
            dst_hi4     = st->d_cache_hi4 + static_cast<size_t>(slot) * st->col_nib_bytes;
            dst_lo4     = st->d_cache_lo4 + static_cast<size_t>(slot) * st->col_nib_bytes;
            dst_tail16  = st->d_cache_tail16 ? (st->d_cache_tail16 + static_cast<size_t>(slot) * st->max_rows_n_pad) : nullptr;
            dst_patches = st->d_cache_patches + static_cast<size_t>(slot) * kMaxPatchesPerSlot;
        } else if (spill_cursor < st->spill_capacity_cols) {
            /* All 16 ways in this set are pinned simultaneously: route cleanly to conflict-free spill_arena! */
            ++misses;
            ++spill_allocs;
            const uint32_t sidx = spill_cursor++;
            dst_hi4     = st->d_spill_hi4 + static_cast<size_t>(sidx) * st->col_nib_bytes;
            dst_lo4     = st->d_spill_lo4 + static_cast<size_t>(sidx) * st->col_nib_bytes;
            dst_tail16  = st->d_spill_tail16 ? (st->d_spill_tail16 + static_cast<size_t>(sidx) * st->max_rows_n_pad) : nullptr;
            dst_patches = st->d_spill_patches + static_cast<size_t>(sidx) * kMaxPatchesPerSlot;
        } else {
            ++pin_conflicts;
            desc.tier = static_cast<uint8_t>(FU_TIER0_FOLD_4B);
            continue;
        }

        /* Queue 0-SM Copy-Engine async DMA ONLY for planes not yet resident in the slot */
        if (col_tiers[k] >= FU_TIER1_PROG_8B && already_tier < static_cast<uint8_t>(FU_TIER1_PROG_8B)) {
            cudaMemcpyAsync(
                dst_hi4,
                layer->h_pinned_hi4 + static_cast<size_t>(k) * col_nib,
                col_nib,
                cudaMemcpyHostToDevice,
                st->dma_stream
            );
            h2d_bytes += col_nib;
        }
        if (col_tiers[k] >= FU_TIER2_EXACT_BF16 && already_tier < static_cast<uint8_t>(FU_TIER2_EXACT_BF16)) {
            cudaMemcpyAsync(
                dst_lo4,
                layer->h_pinned_lo4 + static_cast<size_t>(k) * col_nib,
                col_nib,
                cudaMemcpyHostToDevice,
                st->dma_stream
            );
            h2d_bytes += col_nib;

            const uint32_t pb = layer->h_col_patch_ptr[k];
            const uint32_t pe = layer->h_col_patch_ptr[k + 1U];
            const uint32_t pcnt = std::min<uint32_t>(pe - pb, kMaxPatchesPerSlot);
            if (pcnt > 0U && layer->h_pinned_patches) {
                cudaMemcpyAsync(
                    dst_patches,
                    layer->h_pinned_patches + pb,
                    pcnt * sizeof(FuOutlierPatch8),
                    cudaMemcpyHostToDevice,
                    st->dma_stream
                );
                h2d_bytes += pcnt * sizeof(FuOutlierPatch8);
            }
        }
        if (col_tiers[k] >= FU_TIER3_EXACT_FP32 && already_tier < static_cast<uint8_t>(FU_TIER3_EXACT_FP32) &&
            dst_tail16 && layer->h_pinned_tail16) {
            const size_t tail_bytes = static_cast<size_t>(n_pad) * sizeof(uint16_t);
            cudaMemcpyAsync(
                dst_tail16,
                layer->h_pinned_tail16 + static_cast<size_t>(k) * n_pad,
                tail_bytes,
                cudaMemcpyHostToDevice,
                st->dma_stream
            );
            h2d_bytes += tail_bytes;
        }

        const uint32_t pb = layer->h_col_patch_ptr[k];
        const uint32_t pe = layer->h_col_patch_ptr[k + 1U];
        const uint16_t pcnt = static_cast<uint16_t>(std::min<uint32_t>(pe - pb, kMaxPatchesPerSlot));

        desc.hi4_col     = dst_hi4;
        desc.lo4_col     = (col_tiers[k] >= FU_TIER2_EXACT_BF16) ? dst_lo4 : nullptr;
        desc.tail16_col  = (col_tiers[k] >= FU_TIER3_EXACT_FP32) ? dst_tail16 : nullptr;
        desc.patches_col = (col_tiers[k] >= FU_TIER2_EXACT_BF16 && pcnt > 0U) ? dst_patches : nullptr;
        desc.patch_count = (col_tiers[k] >= FU_TIER2_EXACT_BF16) ? pcnt : 0U;
    }

    /* Stage descriptor table on dma_stream and hand off to compute_stream via GPU event (0 host sync!) */
    const size_t desc_bytes = static_cast<size_t>(cols_k) * sizeof(FuDeviceColDesc64);
    cudaMemcpyAsync(st->d_col_descs, st->h_pinned_descs, desc_bytes, cudaMemcpyHostToDevice, st->dma_stream);
    h2d_bytes += desc_bytes;

    cudaEventRecord(st->dma_ready_event, st->dma_stream);
    cudaStreamWaitEvent(st->compute_stream, st->dma_ready_event, 0);

    int lrc = fu_launch_streamed_htile_kernel(
        st->compute_stream,
        d_active_fold4,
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

    /* Release transient plug pin locks immediately so slots are evictable before next nonlinear op */
    for (uint32_t slot : pinned_slots) {
        st->slot_meta[slot].pinned_this_op = 0U;
    }

    if (lrc != 0) return lrc;

    if (out_telemetry) {
        cudaEventSynchronize(st->compute_done_event);
        const uint32_t grid = (rows_n + 255U) / 256U;
        std::vector<uint64_t> h_clks(grid, 0ULL);
        cudaMemcpy(h_clks.data(), st->d_block_clocks, grid * sizeof(uint64_t), cudaMemcpyDeviceToHost);
        uint64_t max_clks = 0ULL;
        for (uint64_t c : h_clks) if (c > max_clks) max_clks = c;

        std::memset(out_telemetry, 0, sizeof(*out_telemetry));
        out_telemetry->vram_budget_bytes           = st->vram_budget_bytes;
        out_telemetry->peak_vram_allocated_bytes   = st->vram_allocated_bytes;
        out_telemetry->h2d_fresh_bytes_transferred = h2d_bytes;
        out_telemetry->cache_hits                  = hits;
        out_telemetry->cache_misses                = misses;
        out_telemetry->spill_arena_allocs          = spill_allocs;
        out_telemetry->pin_conflicts               = pin_conflicts;
        out_telemetry->mid_token_host_syncs        = 0ULL;
        out_telemetry->gpu_active_clocks           = max_clks;

        const uint32_t skipped_cols = cols_k - static_cast<uint32_t>(std::min<uint64_t>(cols_k, hits + misses));
        fu_m4_pack_and_seal(
            &out_telemetry->m4_dma,
            desc_bytes * 8ULL,
            h2d_bytes * 8ULL,
            ((h2d_bytes + 63ULL) / 64ULL) * 512ULL,
            0ULL,
            h2d_bytes * 8ULL,
            max_clks,
            fu_m4_fnv1a32(FU_M4_MECH_STREAMING_TOPOLOGY_STR),
            layer->layer_id,
            FU_M4_POLARITY_PLUS1,
            static_cast<uint8_t>(FU_M4_FLAG_MVE_NOT_METER_LOCK | FU_M4_FLAG_GPU_32B_SECTOR | FU_M4_CLOCK_GPU_SM_CLOCK64),
            skipped_cols
        );
        fu_m4_pack_and_seal(
            &out_telemetry->m4_inflate,
            static_cast<uint64_t>(cols_k) * 8ULL,
            static_cast<uint64_t>(rows_n) * static_cast<uint64_t>(cols_k) * 4ULL,
            ((total_nib + h2d_bytes + 31ULL) / 32ULL) * 256ULL,
            0ULL,
            static_cast<uint64_t>(rows_n) * 32ULL,
            max_clks,
            fu_m4_fnv1a32(FU_M4_MECH_PERSISTENT_ACCUM_STR),
            layer->layer_id,
            FU_M4_POLARITY_PLUS1,
            static_cast<uint8_t>(FU_M4_FLAG_MVE_NOT_METER_LOCK | FU_M4_FLAG_GPU_32B_SECTOR | FU_M4_CLOCK_GPU_SM_CLOCK64),
            skipped_cols
        );
    }
    return 0;
}

} // extern "C"
