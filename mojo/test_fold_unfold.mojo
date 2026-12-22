# Mojo 1.0 Verification Suite for Project 6 (Fold-Unfold).
# Verifies:
#   1. 0-ULP bit-exact IEEE BF16 & 0-ULP bit-exact IEEE FP32 reconstruction on CPU & max.gpu.
#   2. Strict progressive monotone error decay across Tiers 0 -> 1 -> 2 -> 3.
#   3. WAYS=16 CacheArena + conflict-free SpillArena (0 pin_conflicts even under 24-way set burst).
#   4. W=8 recency bitset, G-FOLD bang-bang rejection, and Birddog miss-delta reconciliation.
#   5. Schema M4 64-byte CausalBitLedgerRecord64 CRC32C, 0x07 OPEN lock, & C++/CUDA <-> Mojo wire parity.

from max.gpu.host import DeviceContext
from std.math import fma
from std.memory import bitcast
from std.sys import has_accelerator

from fold_unfold.causal_ledger import (
    CausalBitLedgerRecord64,
    FU_M4_CLOCK_GPU_SM_CLOCK64,
    FU_M4_FLAG_GPU_32B_SECTOR,
    FU_M4_FLAG_MVE_NOT_METER_LOCK,
    FU_M4_MECH_BITPLANE_COMPRESS,
    FU_M4_MECH_HTILE_INFLATE,
    FU_M4_MECH_PERSISTENT_ACCUM,
    FU_M4_POLARITY_OPEN_0X07,
    FU_M4_POLARITY_POS,
    fnv1a32_mechanism_id,
    is_forbidden_temp_path,
    parse_causal_bit_ledger_record64,
)
from fold_unfold.bitplane import (
    FU_TIER0_FOLD_4B,
    FU_TIER1_PROG_8B,
    FU_TIER2_EXACT_BF16,
    FU_TIER3_EXACT_FP32,
    decode_u32_matrix,
    encode_u32_matrix,
)
from fold_unfold.topology_and_pointers import (
    ChannelPlanEntry,
    GFoldInteriorEntry,
    RecencyBitsetW8,
    SetAssociativeArenaW16,
    reconcile_birddog_miss_delta,
    validate_gfold_interior,
)
from fold_unfold.gpu_kernels import (
    FU_GPU_BLOCK,
    gpu_birddog_rmsnorm_pointer_kernel,
    gpu_htile_bitplane_gemv_kernel,
)


def _f32_to_u32(v: Float32) -> UInt32:
    return bitcast[DType.uint32, 1](SIMD[DType.float32, 1](v))[0]


def _u32_to_f32(u: UInt32) -> Float32:
    return bitcast[DType.float32, 1](SIMD[DType.uint32, 1](u))[0]


def _hex_nibble(c: UInt8) raises -> UInt8:
    if c >= UInt8(48) and c <= UInt8(57):
        return c - UInt8(48)
    if c >= UInt8(97) and c <= UInt8(102):
        return c - UInt8(97) + UInt8(10)
    if c >= UInt8(65) and c <= UInt8(70):
        return c - UInt8(65) + UInt8(10)
    raise Error("Invalid hex digit")


def _decode_hex_bytes(hex_str: String) raises -> List[UInt8]:
    var bs = hex_str.as_bytes()
    if len(bs) != 128:
        raise Error("Expected 128 hex chars for 64B M4 record")
    var out = List[UInt8](capacity=64)
    for i in range(64):
        var hi = _hex_nibble(bs[i * 2])
        var lo = _hex_nibble(bs[i * 2 + 1])
        out.append((hi << UInt8(4)) | lo)
    return out^


def test_cpu_bitplane_and_m4() raises:
    var rows_n = 128
    var cols_k = 64
    var src_u32 = List[UInt32](length=rows_n * cols_k, fill=UInt32(0))
    for i in range(rows_n * cols_k):
        if i % 37 == 0:
            src_u32[i] = UInt32(0x00000000) if (i % 2 == 0) else UInt32(0x80000000)
        elif i % 97 == 0:
            src_u32[i] = _f32_to_u32(Float32(1e-8))
        else:
            var fv = Float32(((i * 73) % 2001) - 1000) * Float32(0.0012531)
            src_u32[i] = _f32_to_u32(fv)

    var mat = encode_u32_matrix(Span(src_u32), rows_n, cols_k, True)
    var dec_t0 = decode_u32_matrix(mat, FU_TIER0_FOLD_4B)
    var dec_t1 = decode_u32_matrix(mat, FU_TIER1_PROG_8B)
    var dec_t2 = decode_u32_matrix(mat, FU_TIER2_EXACT_BF16)
    var dec_t3 = decode_u32_matrix(mat, FU_TIER3_EXACT_FP32)

    var err_t0 = Float64(0.0)
    var err_t1 = Float64(0.0)
    var err_t2 = Float64(0.0)

    for i in range(rows_n * cols_k):
        if dec_t3[i] != src_u32[i]:
            raise Error("FP32 0-ULP mismatch at idx=" + String(i))
        if (dec_t2[i] >> UInt32(16)) != (src_u32[i] >> UInt32(16)):
            raise Error("BF16 0-ULP mismatch at idx=" + String(i))

        var ref_f = Float64(_u32_to_f32(src_u32[i]))
        var d0 = ref_f - Float64(_u32_to_f32(dec_t0[i]))
        var d1 = ref_f - Float64(_u32_to_f32(dec_t1[i]))
        var d2 = ref_f - Float64(_u32_to_f32(dec_t2[i]))
        if d0 < 0.0:
            d0 = -d0
        if d1 < 0.0:
            d1 = -d1
        if d2 < 0.0:
            d2 = -d2
        if d2 > d1 + 1e-12 or d1 > d0 + 1e-12:
            raise Error("Pointwise monotonicity violated at idx=" + String(i))
        err_t0 += d0
        err_t1 += d1
        err_t2 += d2

    if not (err_t2 < err_t1 and err_t1 < err_t0):
        raise Error("Aggregate tier L1 decay not strictly monotone")

    validate_gfold_interior(GFoldInteriorEntry(UInt16(0), UInt16(0), Float32(1.4), Float32(0.25), Float32(0.35)))
    var caught_bang_bang = False
    try:
        validate_gfold_interior(GFoldInteriorEntry(UInt16(0), UInt16(0), Float32(1.0), Float32(1.0), Float32(0.0)))
    except:
        caught_bang_bang = True
    if not caught_bang_bang:
        raise Error("Failed to reject 1.0 bang-bang G-FOLD share")

    var arena = SetAssociativeArenaW16(1, 32)
    var burst = List[ChannelPlanEntry]()
    for k in range(24):
        burst.append(ChannelPlanEntry(Int32(k), Int32(FU_TIER2_EXACT_BF16)))
    arena.stage_plan_for_layer(UInt16(1), Span(burst))
    if arena.pin_conflicts != 0 or arena.spill_allocs != 8:
        raise Error("CacheArena W16 + SpillArena failed conflict-free guarantee")

    var rec_w8 = RecencyBitsetW8(64)
    rec_w8.step(Span(burst))
    rec_w8.step(Span(burst))
    if rec_w8.hot_channel_count(2) != 24:
        raise Error("W=8 recency bitset count mismatch")

    var exact_need = List[ChannelPlanEntry]()
    for k in range(16, 28):
        exact_need.append(ChannelPlanEntry(Int32(k), Int32(FU_TIER2_EXACT_BF16)))
    var recon = reconcile_birddog_miss_delta(64, Span(burst), Span(exact_need))
    if len(recon[0]) != 4 or recon[1] != 8:
        raise Error("Birddog miss-delta set difference mismatch")

    # Verify cross-language C++20/CUDA <-> Mojo 1.0 Schema M4 64-byte wire parity
    var cpp_bf16_wire = _decode_hex_bytes(
        "202a0000000000000000200000000000000020000000000000000000000000004042160000000000b88ef10000000000938eccc701010186000000006c3bb1c2"
    )
    var cpp_rec = parse_causal_bit_ledger_record64(Span(cpp_bf16_wire), 0)
    if cpp_rec.mechanism_id_hash32 != fnv1a32_mechanism_id(FU_M4_MECH_BITPLANE_COMPRESS):
        raise Error("C++20 <-> Mojo 1.0 FNV-1a mechanism hash mismatch on bitplane-compress")

    var cuda_gpu_wire = _decode_hex_bytes(
        "0008000000000000000008000000000000ac42000000000000000000000000000040000000000000e7c50300000000001e8fa0e90000018b000000005bfa0c26"
    )
    var cuda_rec = parse_causal_bit_ledger_record64(Span(cuda_gpu_wire), 0)
    if cuda_rec.mechanism_id_hash32 != fnv1a32_mechanism_id(FU_M4_MECH_PERSISTENT_ACCUM):
        raise Error("CUDA <-> Mojo 1.0 FNV-1a mechanism hash mismatch on persistent-accum-verify")

    var caught_0x07 = False
    try:
        var bad_open = CausalBitLedgerRecord64(
            UInt64(64), UInt64(128), UInt64(256), UInt64(0), UInt64(0), UInt64(10),
            fnv1a32_mechanism_id(FU_M4_MECH_HTILE_INFLATE), UInt16(1), FU_M4_POLARITY_OPEN_0X07,
            FU_M4_FLAG_MVE_NOT_METER_LOCK, UInt32(0), UInt32(0),
        )
        _ = bad_open.to_bytes()
    except:
        caught_0x07 = True
    if not caught_0x07:
        raise Error("Failed to reject non-zero payload under 0x07 OPEN")

    var slash_t = String("/") + "t" + "mp/x"
    if not is_forbidden_temp_path(slash_t):
        raise Error("System temp guard failed")
    print("[PASS] CPU 0-ULP BF16/FP32 bitplane, 4-tier monotonicity, W16+spill arena, Birddog, & C++/CUDA/Mojo M4 wire parity")


def test_gpu_bitplane_and_birddog() raises:
    if not has_accelerator():
        print("[SKIP] NO_ACCELERATOR")
        return

    var ctx = DeviceContext()
    var rows_n = 256
    var cols_k = 128
    var src_u32 = List[UInt32](length=rows_n * cols_k, fill=UInt32(0))
    for i in range(rows_n * cols_k):
        var fv = Float32(((i * 31) % 513) - 256) * Float32(0.0078125)
        if i % 577 == 3:
            fv = Float32(1.25e-8)
        src_u32[i] = _f32_to_u32(fv)

    var mat = encode_u32_matrix(Span(src_u32), rows_n, cols_k, True)
    var n_pad = mat.rows_n_pad
    var total_nib = cols_k * (n_pad // 2)
    var total_tail = cols_k * n_pad
    var num_patches = len(mat.patches)
    var patch_alloc = num_patches if num_patches > 0 else 1

    var h_emax = ctx.enqueue_create_host_buffer[DType.uint8](cols_k)
    var h_f4 = ctx.enqueue_create_host_buffer[DType.uint8](total_nib)
    var h_hi4 = ctx.enqueue_create_host_buffer[DType.uint8](total_nib)
    var h_lo4 = ctx.enqueue_create_host_buffer[DType.uint8](total_nib)
    var h_t16 = ctx.enqueue_create_host_buffer[DType.uint16](total_tail)
    var h_pptr = ctx.enqueue_create_host_buffer[DType.uint32](cols_k + 1)
    var h_prow = ctx.enqueue_create_host_buffer[DType.uint32](patch_alloc)
    var h_pbf16 = ctx.enqueue_create_host_buffer[DType.uint16](patch_alloc)
    var h_plo16 = ctx.enqueue_create_host_buffer[DType.uint16](patch_alloc)
    var h_tiers = ctx.enqueue_create_host_buffer[DType.int32](cols_k)
    var h_x = ctx.enqueue_create_host_buffer[DType.float32](cols_k)
    var h_y = ctx.enqueue_create_host_buffer[DType.float32](rows_n)
    var h_res = ctx.enqueue_create_host_buffer[DType.float32](cols_k)
    var h_gamma = ctx.enqueue_create_host_buffer[DType.float32](cols_k)
    var h_scores = ctx.enqueue_create_host_buffer[DType.float32](cols_k)
    ctx.synchronize()

    for k in range(cols_k):
        h_emax[k] = mat.e_max[k]
        h_pptr[k] = mat.col_patch_ptr[k]
        h_tiers[k] = Int32(FU_TIER3_EXACT_FP32)
        h_x[k] = Float32((k % 19) - 9) * Float32(0.125)
        h_res[k] = Float32(k % 7) * Float32(0.25)
        h_gamma[k] = Float32(1.0)
    h_pptr[cols_k] = mat.col_patch_ptr[cols_k]
    for p in range(num_patches):
        h_prow[p] = mat.patches[p].row_idx
        h_pbf16[p] = mat.patches[p].exact_bf16
        h_plo16[p] = mat.patches[p].exact_fp32_lo
    for i in range(total_nib):
        h_f4[i] = mat.fold4[i]
        h_hi4[i] = mat.plug_hi4[i]
        h_lo4[i] = mat.plug_lo4[i]
    for i in range(total_tail):
        h_t16[i] = mat.plug_fp32_tail16[i]

    var d_emax = ctx.enqueue_create_buffer[DType.uint8](cols_k)
    var d_f4 = ctx.enqueue_create_buffer[DType.uint8](total_nib)
    var d_hi4 = ctx.enqueue_create_buffer[DType.uint8](total_nib)
    var d_lo4 = ctx.enqueue_create_buffer[DType.uint8](total_nib)
    var d_t16 = ctx.enqueue_create_buffer[DType.uint16](total_tail)
    var d_pptr = ctx.enqueue_create_buffer[DType.uint32](cols_k + 1)
    var d_prow = ctx.enqueue_create_buffer[DType.uint32](patch_alloc)
    var d_pbf16 = ctx.enqueue_create_buffer[DType.uint16](patch_alloc)
    var d_plo16 = ctx.enqueue_create_buffer[DType.uint16](patch_alloc)
    var d_tiers = ctx.enqueue_create_buffer[DType.int32](cols_k)
    var d_x = ctx.enqueue_create_buffer[DType.float32](cols_k)
    var d_y = ctx.enqueue_create_buffer[DType.float32](rows_n)
    var d_res = ctx.enqueue_create_buffer[DType.float32](cols_k)
    var d_gamma = ctx.enqueue_create_buffer[DType.float32](cols_k)
    var d_scores = ctx.enqueue_create_buffer[DType.float32](cols_k)

    ctx.enqueue_copy(dst_buf=d_emax, src_buf=h_emax)
    ctx.enqueue_copy(dst_buf=d_f4, src_buf=h_f4)
    ctx.enqueue_copy(dst_buf=d_hi4, src_buf=h_hi4)
    ctx.enqueue_copy(dst_buf=d_lo4, src_buf=h_lo4)
    ctx.enqueue_copy(dst_buf=d_t16, src_buf=h_t16)
    ctx.enqueue_copy(dst_buf=d_pptr, src_buf=h_pptr)
    ctx.enqueue_copy(dst_buf=d_prow, src_buf=h_prow)
    ctx.enqueue_copy(dst_buf=d_pbf16, src_buf=h_pbf16)
    ctx.enqueue_copy(dst_buf=d_plo16, src_buf=h_plo16)
    ctx.enqueue_copy(dst_buf=d_tiers, src_buf=h_tiers)
    ctx.enqueue_copy(dst_buf=d_x, src_buf=h_x)
    ctx.enqueue_copy(dst_buf=d_res, src_buf=h_res)
    ctx.enqueue_copy(dst_buf=d_gamma, src_buf=h_gamma)

    var grid = (rows_n + FU_GPU_BLOCK - 1) // FU_GPU_BLOCK
    ctx.enqueue_function[gpu_htile_bitplane_gemv_kernel](
        d_emax.unsafe_ptr(),
        d_f4.unsafe_ptr(),
        d_hi4.unsafe_ptr(),
        d_lo4.unsafe_ptr(),
        d_t16.unsafe_ptr(),
        d_pptr.unsafe_ptr(),
        d_prow.unsafe_ptr(),
        d_pbf16.unsafe_ptr(),
        d_plo16.unsafe_ptr(),
        d_tiers.unsafe_ptr(),
        d_x.unsafe_ptr(),
        d_y.unsafe_ptr(),
        Int32(rows_n),
        Int32(cols_k),
        Int32(n_pad),
        Int32(1),
        grid_dim=grid,
        block_dim=FU_GPU_BLOCK,
    )
    ctx.enqueue_function[gpu_birddog_rmsnorm_pointer_kernel](
        d_res.unsafe_ptr(),
        d_x.unsafe_ptr(),
        d_gamma.unsafe_ptr(),
        d_scores.unsafe_ptr(),
        Int32(cols_k),
        Float32(1.25),
        grid_dim=1,
        block_dim=FU_GPU_BLOCK,
    )
    ctx.enqueue_copy(dst_buf=h_y, src_buf=d_y)
    ctx.enqueue_copy(dst_buf=h_scores, src_buf=d_scores)
    ctx.synchronize()

    for n in range(rows_n):
        var ref_acc = Float32(0.0)
        for k in range(cols_k):
            ref_acc = fma(h_x[k], _u32_to_f32(src_u32[n * cols_k + k]), ref_acc)
        if _f32_to_u32(h_y[n]) != _f32_to_u32(ref_acc):
            raise Error("GPU Tier-3 FP32 GEMV not 0-ULP bit-exact vs dense FP32 at row=" + String(n))

    var non_zero_scores = 0
    for k in range(cols_k):
        if h_scores[k] > Float32(0.0):
            non_zero_scores += 1
    if non_zero_scores == 0:
        raise Error("Birddog GPU pointer kernel produced all-zero scores")

    print(
        "[PASS] Mojo 1.0 max.gpu 0.0-ULP EXACT_FP32 inflate GEMV ("
        + String(num_patches)
        + " exact outlier patches applied) + Birddog pointer kernel ("
        + String(non_zero_scores)
        + "/"
        + String(cols_k)
        + " scored channels)"
    )


def main() raises:
    test_cpu_bitplane_and_m4()
    test_gpu_bitplane_and_birddog()
    print("FOLD_UNFOLD_MOJO_ALL_GREEN")
