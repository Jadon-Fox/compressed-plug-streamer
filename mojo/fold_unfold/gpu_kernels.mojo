# Mojo 1.0 max.gpu Kernels for Project 6 (Fold-Unfold):
# 1. GPU 4-Tier Reversible Bitplane Inflate + Sparse Outlier Patch + Persistent-Accumulator GEMV
# 2. GPU Birddog Folded RMSNorm Channel-Pointer Scoring Kernel
# Uses explicit `unsafe_offset=` indexing for zero Mojo 1.0 deprecation warnings.

from max.gpu.host import DeviceContext
from max.gpu.memory import AddressSpace
from max.gpu.sync import barrier
from std.gpu import thread_idx, block_idx, block_dim
from std.math import fma, rsqrt
from std.memory import bitcast, stack_allocation

comptime FU_GPU_BLOCK = 256


def _device_u32_bits_to_f32(u: UInt32) -> Float32:
    return bitcast[DType.float32, 1](SIMD[DType.uint32, 1](u))[0]


def _device_inflate_inline_u32(
    e_anchor: UInt8,
    fold4: UInt8,
    hi4: UInt8,
    lo4: UInt8,
    tail16: UInt16,
    tier: Int32,
) -> UInt32:
    var sign = (UInt32(fold4 >> UInt8(3)) & UInt32(1)) << UInt32(31)
    var code3 = fold4 & UInt8(0x07)
    if code3 < UInt8(7):
        var exp = UInt32(e_anchor - code3)
        var man7 = UInt32(0)
        var lo16 = UInt32(0)
        if tier >= Int32(1):
            man7 = (UInt32(hi4 & UInt8(0x0F))) << UInt32(3)
        if tier >= Int32(2):
            man7 |= UInt32(lo4 & UInt8(0x07))
        if tier >= Int32(3):
            lo16 = UInt32(tail16)
        return sign | (exp << UInt32(23)) | (man7 << UInt32(16)) | lo16

    if tier >= Int32(1) and hi4 >= UInt8(1) and hi4 <= UInt8(14):
        var sub = UInt32(6) + UInt32(hi4)
        if UInt32(e_anchor) > sub:
            var exp_ext = UInt32(e_anchor) - sub
            return sign | (exp_ext << UInt32(23))
    return sign


def gpu_htile_bitplane_gemv_kernel(
    e_max: Pointer[UInt8, MutAnyOrigin],
    fold4: Pointer[UInt8, MutAnyOrigin],
    plug_hi4: Pointer[UInt8, MutAnyOrigin],
    plug_lo4: Pointer[UInt8, MutAnyOrigin],
    plug_tail16: Pointer[UInt16, MutAnyOrigin],
    col_patch_ptr: Pointer[UInt32, MutAnyOrigin],
    patch_row_idx: Pointer[UInt32, MutAnyOrigin],
    patch_bf16: Pointer[UInt16, MutAnyOrigin],
    patch_fp32_lo: Pointer[UInt16, MutAnyOrigin],
    col_tiers: Pointer[Int32, MutAnyOrigin],
    x_in: Pointer[Float32, MutAnyOrigin],
    y_accum: Pointer[Float32, MutAnyOrigin],
    rows_n: Int32,
    cols_k: Int32,
    rows_n_pad: Int32,
    zero_accum: Int32,
):
    var row_n = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    var Nn = Int(rows_n)
    var Kk = Int(cols_k)
    var Npad = Int(rows_n_pad)
    if row_n >= Nn:
        return

    var col_nib = Npad >> 1
    var byte_off = row_n >> 1
    var nib_shift = UInt8((row_n & 1) << 2)
    var row_u32 = UInt32(row_n)

    var acc = Float32(0.0) if zero_accum != Int32(0) else y_accum[unsafe_offset=row_n]

    for k in range(Kk):
        var tier = col_tiers[unsafe_offset=k]
        var base = k * col_nib + byte_off
        var f4 = (fold4[unsafe_offset=base] >> nib_shift) & UInt8(0x0F)
        var h4 = ((plug_hi4[unsafe_offset=base] >> nib_shift) & UInt8(0x0F)) if tier >= Int32(1) else UInt8(0)
        var l4 = ((plug_lo4[unsafe_offset=base] >> nib_shift) & UInt8(0x0F)) if tier >= Int32(2) else UInt8(0)
        var t16 = plug_tail16[unsafe_offset = k * Npad + row_n] if tier >= Int32(3) else UInt16(0)
        var w_u32 = _device_inflate_inline_u32(e_max[unsafe_offset=k], f4, h4, l4, t16, tier)

        if tier >= Int32(2) and (f4 & UInt8(0x07)) == UInt8(7) and h4 != UInt8(0):
            var lo = Int(col_patch_ptr[unsafe_offset=k])
            var hi = Int(col_patch_ptr[unsafe_offset = k + 1])
            while lo < hi:
                var mid = lo + ((hi - lo) >> 1)
                var r = patch_row_idx[unsafe_offset=mid]
                if r < row_u32:
                    lo = mid + 1
                else:
                    hi = mid
            if lo < Int(col_patch_ptr[unsafe_offset = k + 1]) and patch_row_idx[unsafe_offset=lo] == row_u32:
                w_u32 = UInt32(patch_bf16[unsafe_offset=lo]) << UInt32(16)
                if tier >= Int32(3):
                    w_u32 |= UInt32(patch_fp32_lo[unsafe_offset=lo])

        var w = _device_u32_bits_to_f32(w_u32)
        acc = fma(x_in[unsafe_offset=k], w, acc)

    y_accum[unsafe_offset=row_n] = acc


def gpu_birddog_rmsnorm_pointer_kernel(
    residual: Pointer[Float32, MutAnyOrigin],
    fold_out: Pointer[Float32, MutAnyOrigin],
    gamma: Pointer[Float32, MutAnyOrigin],
    abs_scores: Pointer[Float32, MutAnyOrigin],
    dim: Int32,
    costate_g: Float32,
):
    var tid = Int(thread_idx.x)
    var bdim = Int(block_dim.x)
    var Dd = Int(dim)
    var s = stack_allocation[FU_GPU_BLOCK, Float32, address_space = AddressSpace.SHARED]()

    var local_sq = Float32(0.0)
    var i = tid
    while i < Dd:
        var h = residual[unsafe_offset=i] + fold_out[unsafe_offset=i]
        local_sq = local_sq + h * h
        i += bdim
    s[unsafe_offset=tid] = local_sq
    barrier()

    var off = bdim // 2
    while off > 0:
        if tid < off:
            s[unsafe_offset=tid] = s[unsafe_offset=tid] + s[unsafe_offset = tid + off]
        barrier()
        off = off // 2

    var inv_rms = rsqrt(s[unsafe_offset=0] / Float32(Dd) + Float32(1e-5))
    i = tid
    while i < Dd:
        var v = (residual[unsafe_offset=i] + fold_out[unsafe_offset=i]) * inv_rms * gamma[unsafe_offset=i]
        if v < Float32(0.0):
            v = -v
        abs_scores[unsafe_offset=i] = costate_g * v
        i += bdim
