/* cps_causal_ledger.h — Standalone Schema M4 64B Causal Bit Ledger (C11 / C++20 / CUDA).
 *
 * Project 6 (Compressed Plug Streamer) native hardware bit-movement & body-clock ledger.
 * Zero external database, custody-brick, or quantization-codebook imports.
 *
 * Wire contract: "schema-m4-causal-bit-ledger-64b/1" (64 bytes, little-endian, 64B-aligned):
 *   [0..8)   overhead_structural_bits     (M4.1: constitutive metadata/header/anchor bits)
 *   [8..16)  payload_useful_bits_moved    (M4.2: active logical base/plug payload bits moved)
 *   [16..24) physical_line_or_sector_bits (M4.3: unique 64B CPU lines*512 or 32B GPU sectors*256)
 *   [24..32) speculative_or_pruned_bits   (M4.4: transient lookahead/discarded bits)
 *   [32..40) committed_bits_generated     (M4.5: settled BF16/FP32 output bits committed)
 *   [40..48) active_clocks_delta          (RDPMC core cycles, RDTSCP TSC ticks, or GPU PTX %clock64)
 *   [48..52) mechanism_id_hash32          (FNV-1a 32-bit over "compressed-plug-streamer--<mech>")
 *   [52..54) stage_gate_id                (layer index or phase gate ordinal)
 *   [54]     route_polarity_code          (+1, 0, -1, or 0x07 OPEN)
 *   [55]     clock_and_plane_flags        (bit 7 = 0x80 CPS_M4_FLAG_MVE_NOT_METER_LOCK mandatory 1)
 *   [56..60) atms_pruned_branch_count     (counterfactual skipped channels/planes, never added to M4.4)
 *   [60..64) record_crc32c                (Castagnoli CRC32C 0x82F63B78 over bytes [0..60))
 */
#ifndef CPS_CAUSAL_LEDGER_H
#define CPS_CAUSAL_LEDGER_H

#include <stddef.h>
#include <stdint.h>
#include <string.h>

#if defined(__x86_64__) && defined(__SSE4_2__) && !defined(__CUDA_ARCH__) && !defined(__CUDACC__)
#include <nmmintrin.h>
#endif

#if defined(__linux__) && !defined(__CUDA_ARCH__)
#include <errno.h>
#include <linux/perf_event.h>
#include <stdlib.h>
#include <sys/mman.h>
#include <sys/syscall.h>
#include <unistd.h>
#endif

#ifdef __cplusplus
extern "C" {
#define CPS_M4_ALIGN64 alignas(64)
#define CPS_M4_STATIC_ASSERT(cond, msg) static_assert(cond, msg)
#else
#define CPS_M4_ALIGN64 _Alignas(64)
#define CPS_M4_STATIC_ASSERT(cond, msg) _Static_assert(cond, msg)
#endif

#if defined(__CUDACC__)
#define CPS_HOST_DEV __host__ __device__
#else
#define CPS_HOST_DEV
#endif

#define CPS_M4_SCHEMA_ID            "schema-m4-causal-bit-ledger-64b/1"
#define CPS_M4_RECORD_BYTES         64U
#define CPS_M4_CRC_PAYLOAD_BYTES    60U
#define CPS_M4_FNV1A32_OFFSET_BASIS 0x811C9DC5U
#define CPS_M4_FNV1A32_PRIME        0x01000193U
#define CPS_M4_CRC32C_POLY          0x82F63B78U

enum {
    CPS_M4_CLOCK_ALGEBRAIC_STEP           = 0x00U,
    CPS_M4_CLOCK_X86_RDPMC_CORE_CYCLES    = 0x01U,
    CPS_M4_CLOCK_X86_INVARIANT_TSC_RDTSCP = 0x02U,
    CPS_M4_CLOCK_GPU_SM_CLOCK64           = 0x03U,
    CPS_M4_CLOCK_MODE_MASK                = 0x03U,

    CPS_M4_FLAG_CPU_64B_LINE              = 0x04U,
    CPS_M4_FLAG_GPU_32B_SECTOR            = 0x08U,
    CPS_M4_FLAG_COW_ZERO_BASE_COPY        = 0x10U,
    CPS_M4_FLAG_CORE_OR_NUMA_MIGRATED     = 0x20U,
    CPS_M4_FLAG_SINGLE_LFENCE_FORENSIC    = 0x40U,
    CPS_M4_FLAG_MVE_NOT_METER_LOCK        = 0x80U
};

enum {
    CPS_M4_POLARITY_MINUS1    = -1,
    CPS_M4_POLARITY_ZERO      =  0,
    CPS_M4_POLARITY_PLUS1     =  1,
    CPS_M4_POLARITY_OPEN_0X07 =  0x07
};

enum {
    CPS_M4_OK                               =  0,
    CPS_M4_ERR_NULL                         = -1,
    CPS_M4_ERR_MVE_LOCK_CLEARED             = -2,
    CPS_M4_ERR_INVALID_POLARITY             = -3,
    CPS_M4_ERR_OPEN_0X07_NONZERO_DOWNSTREAM = -4,
    CPS_M4_ERR_CRC32C_MISMATCH              = -5
};

#define CPS_M4_MECH_BITPLANE_COMPRESS_STR  "compressed-plug-streamer--bitplane-compress"
#define CPS_M4_MECH_HTILE_INFLATE_STR      "compressed-plug-streamer--htile-bf16-fp32-inflate"
#define CPS_M4_MECH_STREAMING_TOPOLOGY_STR "compressed-plug-streamer--ram-vram-topology"
#define CPS_M4_MECH_POINTER_PREFETCH_STR   "compressed-plug-streamer--model-pointer-prefetch"
#define CPS_M4_MECH_PERSISTENT_ACCUM_STR   "compressed-plug-streamer--persistent-accum-verify"
#define CPS_M4_MECH_TRANSFORMER_DECODE_STR "compressed-plug-streamer--transformer-decode"

typedef struct CpsCausalBitLedgerRecord64 {
    CPS_M4_ALIGN64 uint64_t overhead_structural_bits;
    uint64_t payload_useful_bits_moved;
    uint64_t physical_line_or_sector_bits;
    uint64_t speculative_or_pruned_bits;
    uint64_t committed_bits_generated;
    uint64_t active_clocks_delta;
    uint32_t mechanism_id_hash32;
    uint16_t stage_gate_id;
    int8_t   route_polarity_code;
    uint8_t  clock_and_plane_flags;
    uint32_t atms_pruned_branch_count;
    uint32_t record_crc32c;
} CpsCausalBitLedgerRecord64;

CPS_M4_STATIC_ASSERT(sizeof(CpsCausalBitLedgerRecord64) == 64, "CpsCausalBitLedgerRecord64 must be 64 bytes");
CPS_M4_STATIC_ASSERT(offsetof(CpsCausalBitLedgerRecord64, overhead_structural_bits) == 0, "M4.1 offset");
CPS_M4_STATIC_ASSERT(offsetof(CpsCausalBitLedgerRecord64, payload_useful_bits_moved) == 8, "M4.2 offset");
CPS_M4_STATIC_ASSERT(offsetof(CpsCausalBitLedgerRecord64, physical_line_or_sector_bits) == 16, "M4.3 offset");
CPS_M4_STATIC_ASSERT(offsetof(CpsCausalBitLedgerRecord64, speculative_or_pruned_bits) == 24, "M4.4 offset");
CPS_M4_STATIC_ASSERT(offsetof(CpsCausalBitLedgerRecord64, committed_bits_generated) == 32, "M4.5 offset");
CPS_M4_STATIC_ASSERT(offsetof(CpsCausalBitLedgerRecord64, active_clocks_delta) == 40, "clocks offset");
CPS_M4_STATIC_ASSERT(offsetof(CpsCausalBitLedgerRecord64, mechanism_id_hash32) == 48, "hash offset");
CPS_M4_STATIC_ASSERT(offsetof(CpsCausalBitLedgerRecord64, stage_gate_id) == 52, "gate offset");
CPS_M4_STATIC_ASSERT(offsetof(CpsCausalBitLedgerRecord64, route_polarity_code) == 54, "polarity offset");
CPS_M4_STATIC_ASSERT(offsetof(CpsCausalBitLedgerRecord64, clock_and_plane_flags) == 55, "flags offset");
CPS_M4_STATIC_ASSERT(offsetof(CpsCausalBitLedgerRecord64, atms_pruned_branch_count) == 56, "pruned offset");
CPS_M4_STATIC_ASSERT(offsetof(CpsCausalBitLedgerRecord64, record_crc32c) == 60, "crc32c offset");

CPS_HOST_DEV static inline uint32_t cps_m4_fnv1a32(const char *s) {
    if (!s) return CPS_M4_FNV1A32_OFFSET_BASIS;
    uint32_t h = CPS_M4_FNV1A32_OFFSET_BASIS;
    for (const unsigned char *p = (const unsigned char *)s; *p; ++p) {
        h ^= (uint32_t)(*p);
        h *= CPS_M4_FNV1A32_PRIME;
    }
    return h;
}

CPS_HOST_DEV static inline uint32_t cps_m4_crc32c_sw(const void *data, size_t len) {
    const uint8_t *p = (const uint8_t *)data;
    uint32_t crc = 0xFFFFFFFFU;
    for (size_t i = 0; i < len; ++i) {
        crc ^= (uint32_t)p[i];
        for (int b = 0; b < 8; ++b) {
            uint32_t mask = 0U - (crc & 1U);
            crc = (crc >> 1U) ^ (CPS_M4_CRC32C_POLY & mask);
        }
    }
    return ~crc;
}

CPS_HOST_DEV static inline uint32_t cps_m4_crc32c(const void *data, size_t len) {
#if defined(__x86_64__) && defined(__SSE4_2__) && !defined(__CUDA_ARCH__) && !defined(__CUDACC__)
    const uint8_t *p = (const uint8_t *)data;
    uint64_t crc64 = 0xFFFFFFFFULL;
    size_t off = 0;
    while (off + 8U <= len) {
        uint64_t v = 0;
        memcpy(&v, p + off, sizeof(v));
        crc64 = _mm_crc32_u64(crc64, v);
        off += 8U;
    }
    uint32_t crc32 = (uint32_t)crc64;
    if (off + 4U <= len) {
        uint32_t v4 = 0;
        memcpy(&v4, p + off, sizeof(v4));
        crc32 = _mm_crc32_u32(crc32, v4);
        off += 4U;
    }
    while (off < len) {
        crc32 = _mm_crc32_u8(crc32, p[off]);
        off += 1U;
    }
    return ~crc32;
#else
    return cps_m4_crc32c_sw(data, len);
#endif
}

CPS_HOST_DEV static inline int cps_m4_polarity_valid(int8_t pol) {
    return (pol == CPS_M4_POLARITY_MINUS1 ||
            pol == CPS_M4_POLARITY_ZERO   ||
            pol == CPS_M4_POLARITY_PLUS1  ||
            pol == CPS_M4_POLARITY_OPEN_0X07) ? 1 : 0;
}

CPS_HOST_DEV static inline int cps_m4_validate_record(const CpsCausalBitLedgerRecord64 *r) {
    if (!r) return CPS_M4_ERR_NULL;
    if ((r->clock_and_plane_flags & CPS_M4_FLAG_MVE_NOT_METER_LOCK) == 0U) {
        return CPS_M4_ERR_MVE_LOCK_CLEARED;
    }
    if (!cps_m4_polarity_valid(r->route_polarity_code)) {
        return CPS_M4_ERR_INVALID_POLARITY;
    }
    if (r->route_polarity_code == CPS_M4_POLARITY_OPEN_0X07) {
        if (r->payload_useful_bits_moved != 0ULL ||
            r->speculative_or_pruned_bits != 0ULL ||
            r->committed_bits_generated != 0ULL) {
            return CPS_M4_ERR_OPEN_0X07_NONZERO_DOWNSTREAM;
        }
    }
    if (cps_m4_crc32c((const void *)r, CPS_M4_CRC_PAYLOAD_BYTES) != r->record_crc32c) {
        return CPS_M4_ERR_CRC32C_MISMATCH;
    }
    return CPS_M4_OK;
}

CPS_HOST_DEV static inline int cps_m4_seal_record(CpsCausalBitLedgerRecord64 *r) {
    if (!r) return CPS_M4_ERR_NULL;
    r->clock_and_plane_flags |= (uint8_t)CPS_M4_FLAG_MVE_NOT_METER_LOCK;
    if (!cps_m4_polarity_valid(r->route_polarity_code)) {
        return CPS_M4_ERR_INVALID_POLARITY;
    }
    if (r->route_polarity_code == CPS_M4_POLARITY_OPEN_0X07) {
        if (r->payload_useful_bits_moved != 0ULL ||
            r->speculative_or_pruned_bits != 0ULL ||
            r->committed_bits_generated != 0ULL) {
            return CPS_M4_ERR_OPEN_0X07_NONZERO_DOWNSTREAM;
        }
    }
    r->record_crc32c = cps_m4_crc32c((const void *)r, CPS_M4_CRC_PAYLOAD_BYTES);
    return CPS_M4_OK;
}

CPS_HOST_DEV static inline int cps_m4_pack_and_seal(
    CpsCausalBitLedgerRecord64 *r,
    uint64_t overhead_structural_bits,
    uint64_t payload_useful_bits_moved,
    uint64_t physical_line_or_sector_bits,
    uint64_t speculative_or_pruned_bits,
    uint64_t committed_bits_generated,
    uint64_t active_clocks_delta,
    uint32_t mechanism_id_hash32,
    uint16_t stage_gate_id,
    int8_t   route_polarity_code,
    uint8_t  clock_and_plane_flags,
    uint32_t atms_pruned_branch_count
) {
    if (!r) return CPS_M4_ERR_NULL;
    memset(r, 0, sizeof(*r));
    r->overhead_structural_bits     = overhead_structural_bits;
    r->payload_useful_bits_moved    = payload_useful_bits_moved;
    r->physical_line_or_sector_bits = physical_line_or_sector_bits;
    r->speculative_or_pruned_bits   = speculative_or_pruned_bits;
    r->committed_bits_generated     = committed_bits_generated;
    r->active_clocks_delta          = active_clocks_delta;
    r->mechanism_id_hash32          = mechanism_id_hash32;
    r->stage_gate_id                = stage_gate_id;
    r->route_polarity_code          = route_polarity_code;
    r->clock_and_plane_flags        = (uint8_t)(clock_and_plane_flags | CPS_M4_FLAG_MVE_NOT_METER_LOCK);
    r->atms_pruned_branch_count     = atms_pruned_branch_count;
    return cps_m4_seal_record(r);
}

typedef struct CpsM4BodyClock {
    int    perf_fd;
    void  *mmap_base;
    size_t mmap_len;
} CpsM4BodyClock;

typedef struct CpsM4ClockReading {
    uint64_t ticks;
    uint32_t tsc_aux;
    uint8_t  clock_mode;
} CpsM4ClockReading;

static inline int cps_m4_cpu_is_hypervisor_guest(void) {
#if defined(__x86_64__) && !defined(__CUDA_ARCH__)
    uint32_t eax = 1U, ebx = 0U, ecx = 0U, edx = 0U;
    __asm__ volatile ("cpuid" : "+a"(eax), "=b"(ebx), "=c"(ecx), "=d"(edx));
    return ((ecx >> 31U) & 1U) ? 1 : 0;
#else
    return 0;
#endif
}

static inline void cps_m4_body_clock_init(CpsM4BodyClock *clk) {
    if (!clk) return;
    clk->perf_fd = -1;
    clk->mmap_base = NULL;
    clk->mmap_len = 0;
#if defined(__linux__) && defined(__x86_64__) && !defined(__CUDA_ARCH__) && defined(__NR_perf_event_open)
    if (cps_m4_cpu_is_hypervisor_guest()) {
        const char *allow_vm = getenv("CPS_M4_ALLOW_VM_RDPMC");
        if (!allow_vm || allow_vm[0] != '1') return;
    }
    struct perf_event_attr attr;
    memset(&attr, 0, sizeof(attr));
    attr.type = PERF_TYPE_HARDWARE;
    attr.size = sizeof(attr);
    attr.config = PERF_COUNT_HW_CPU_CYCLES;
    attr.disabled = 0;
    attr.exclude_kernel = 1;
    attr.exclude_hv = 1;
    long fd = -1L;
    {
        register long r10 __asm__("r10") = -1L;
        register long r8  __asm__("r8")  = 0L;
        __asm__ volatile (
            "syscall"
            : "=a"(fd)
            : "a"((long)__NR_perf_event_open), "D"(&attr), "S"(0L), "d"(-1L), "r"(r10), "r"(r8)
            : "rcx", "r11", "memory"
        );
    }
    if (fd >= 0) {
        long psize = sysconf(_SC_PAGESIZE);
        if (psize <= 0) psize = 4096L;
        void *mp = mmap(NULL, (size_t)psize, PROT_READ, MAP_SHARED, (int)fd, 0);
        if (mp != MAP_FAILED) {
            const struct perf_event_mmap_page *pc = (const struct perf_event_mmap_page *)mp;
            if (pc->cap_user_rdpmc && pc->index > 0U) {
                clk->perf_fd = (int)fd;
                clk->mmap_base = mp;
                clk->mmap_len = (size_t)psize;
                return;
            }
            munmap(mp, (size_t)psize);
        }
        close((int)fd);
    }
#endif
}

static inline void cps_m4_body_clock_close(CpsM4BodyClock *clk) {
    if (!clk) return;
#if defined(__linux__) && !defined(__CUDA_ARCH__)
    if (clk->mmap_base && clk->mmap_len > 0U) munmap(clk->mmap_base, clk->mmap_len);
    if (clk->perf_fd >= 0) close(clk->perf_fd);
#endif
    clk->perf_fd = -1;
    clk->mmap_base = NULL;
    clk->mmap_len = 0;
}

static inline CpsM4ClockReading cps_m4_body_clock_read(const CpsM4BodyClock *clk) {
    CpsM4ClockReading out;
    out.ticks = 0ULL;
    out.tsc_aux = 0U;
    out.clock_mode = CPS_M4_CLOCK_ALGEBRAIC_STEP;
#if defined(__x86_64__) && !defined(__CUDA_ARCH__)
    uint32_t lo = 0U, hi = 0U, aux = 0U;
    __asm__ volatile ("rdtscp" : "=a"(lo), "=d"(hi), "=c"(aux) :: "memory");
    uint64_t tsc = ((uint64_t)hi << 32U) | (uint64_t)lo;
    out.tsc_aux = aux;
#if defined(__linux__)
    if (clk && clk->mmap_base) {
        const struct perf_event_mmap_page *pc = (const struct perf_event_mmap_page *)clk->mmap_base;
        uint32_t seq = 0U, idx = 0U, width = 0U;
        int64_t offset = 0;
        uint64_t pmc = 0ULL;
        int cap_ok = 0;
        do {
            seq = __atomic_load_n(&pc->lock, __ATOMIC_ACQUIRE);
            if ((seq & 1U) != 0U) continue;
            cap_ok = (pc->cap_user_rdpmc && pc->index > 0U) ? 1 : 0;
            if (cap_ok) {
                idx = pc->index - 1U;
                offset = pc->offset;
                width = pc->pmc_width;
                uint32_t plo = 0U, phi = 0U;
                __asm__ volatile ("rdpmc" : "=a"(plo), "=d"(phi) : "c"(idx));
                pmc = ((uint64_t)phi << 32U) | (uint64_t)plo;
            }
        } while (__atomic_load_n(&pc->lock, __ATOMIC_ACQUIRE) != seq);
        if (cap_ok && width > 0U && width < 64U) {
            uint32_t shift = 64U - width;
            int64_t signed_pmc = ((int64_t)(pmc << shift)) >> shift;
            out.ticks = (uint64_t)(offset + signed_pmc);
            out.clock_mode = CPS_M4_CLOCK_X86_RDPMC_CORE_CYCLES;
            return out;
        }
    }
#else
    (void)clk;
#endif
    out.ticks = tsc;
    out.clock_mode = CPS_M4_CLOCK_X86_INVARIANT_TSC_RDTSCP;
#else
    (void)clk;
#endif
    return out;
}

#ifdef __cplusplus
}
#endif

#endif /* CPS_CAUSAL_LEDGER_H */
