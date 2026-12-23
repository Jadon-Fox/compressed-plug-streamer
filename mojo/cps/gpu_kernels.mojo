# Mojo 1.0 max.gpu Kernels for Project 6 (Compressed Plug Streamer):
#   1. GPU 4-Tier Reversible Bitplane Inflate + Sparse Outlier Patch + Persistent-Accumulator GEMV
#   2. GPU Folded RMSNorm Channel-Pointer Scoring Kernel
#   3. GPU RoPE / LongRoPE Rotation Kernel
#   4. GPU Causal GQA Online-Softmax Attention Kernel
#   5. GPU SwiGLU Activation Kernel
# Uses explicit `unsafe_offset=` indexing for zero Mojo 1.0 deprecation warnings.

from max.gpu.host import DeviceContext
from max.gpu.memory import AddressSpace
from max.gpu.sync import barrier
from std.gpu import thread_idx, block_idx, block_dim
from std.math import exp, fma, rsqrt
from std.memory import bitcast, stack_allocation

comptime CPS_GPU_BLOCK = 256
comptime CPS_ATTN_THREADS = 64
comptime CPS_MAX_HEAD_DIM = 128


def _device_u32_bits_to_f32(u: UInt32) -> Float32:
    return bitcast[DType.float32, 1](SIMD[DType.uint32, 1](u))[0]


def _device_inflate_inline_u32(
    e_anchor: UInt8,
    base4: UInt8,
    hi4: UInt8,
    lo4: UInt8,
    tail16: UInt16,
    tier: Int32,
) -> UInt32:
    var sign = (UInt32(base4 >> UInt8(3)) & UInt32(1)) << UInt32(31)
    var code3 = base4 & UInt8(0x07)
    if code3 < UInt8(7):
        var exp_b = UInt32(e_anchor - code3)
        var man7 = UInt32(0)
        var lo16 = UInt32(0)
        if tier >= Int32(1):
            man7 = (UInt32(hi4 & UInt8(0x0F))) << UInt32(3)
        if tier >= Int32(2):
            man7 |= UInt32(lo4 & UInt8(0x07))
        if tier >= Int32(3):
            lo16 = UInt32(tail16)
        return sign | (exp_b << UInt32(23)) | (man7 << UInt32(16)) | lo16

    if tier >= Int32(1) and hi4 >= UInt8(1) and hi4 <= UInt8(14):
        var sub = UInt32(6) + UInt32(hi4)
        if UInt32(e_anchor) > sub:
            var exp_ext = UInt32(e_anchor) - sub
            return sign | (exp_ext << UInt32(23))
    return sign


def gpu_htile_bitplane_gemv_kernel(
    e_max: Pointer[UInt8, MutAnyOrigin],
    base4: Pointer[UInt8, MutAnyOrigin],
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
        var b4 = (base4[unsafe_offset=base] >> nib_shift) & UInt8(0x0F)
        var h4 = ((plug_hi4[unsafe_offset=base] >> nib_shift) & UInt8(0x0F)) if tier >= Int32(1) else UInt8(0)
        var l4 = ((plug_lo4[unsafe_offset=base] >> nib_shift) & UInt8(0x0F)) if tier >= Int32(2) else UInt8(0)
        var t16 = plug_tail16[unsafe_offset = k * Npad + row_n] if tier >= Int32(3) else UInt16(0)
        var w_u32 = _device_inflate_inline_u32(e_max[unsafe_offset=k], b4, h4, l4, t16, tier)

        if tier >= Int32(2) and (b4 & UInt8(0x07)) == UInt8(7) and h4 != UInt8(0):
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


def gpu_pointer_rmsnorm_kernel(
    residual: Pointer[Float32, MutAnyOrigin],
    base_out: Pointer[Float32, MutAnyOrigin],
    gamma: Pointer[Float32, MutAnyOrigin],
    norm_out: Pointer[Float32, MutAnyOrigin],
    abs_scores: Pointer[Float32, MutAnyOrigin],
    dim: Int32,
    costate_g: Float32,
):
    var tid = Int(thread_idx.x)
    var bdim = Int(block_dim.x)
    var Dd = Int(dim)
    var s = stack_allocation[CPS_GPU_BLOCK, Float32, address_space = AddressSpace.SHARED]()

    var local_sq = Float32(0.0)
    var i = tid
    while i < Dd:
        var h = residual[unsafe_offset=i] + base_out[unsafe_offset=i]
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
        var v = (residual[unsafe_offset=i] + base_out[unsafe_offset=i]) * inv_rms * gamma[unsafe_offset=i]
        norm_out[unsafe_offset=i] = v
        var av = -v if v < Float32(0.0) else v
        abs_scores[unsafe_offset=i] = costate_g * av
        i += bdim


def gpu_rope_inplace_kernel(
    vec: Pointer[Float32, MutAnyOrigin],
    cos_pos: Pointer[Float32, MutAnyOrigin],
    sin_pos: Pointer[Float32, MutAnyOrigin],
    n_heads: Int32,
    head_dim: Int32,
    rot_dim: Int32,
):
    var idx = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    var nh = Int(n_heads)
    var hd = Int(head_dim)
    var rd = Int(rot_dim)
    var half = rd // 2
    var total_pairs = nh * half
    if idx >= total_pairs:
        return
    var h = idx // half
    var i = idx % half
    var base = h * hd
    var x0 = vec[unsafe_offset = base + i]
    var x1 = vec[unsafe_offset = base + i + half]
    var cs = cos_pos[unsafe_offset=i]
    var sn = sin_pos[unsafe_offset=i]
    vec[unsafe_offset = base + i] = x0 * cs - x1 * sn
    vec[unsafe_offset = base + i + half] = x1 * cs + x0 * sn


def gpu_gqa_causal_attention_kernel(
    q: Pointer[Float32, MutAnyOrigin],
    k_cache: Pointer[Float32, MutAnyOrigin],
    v_cache: Pointer[Float32, MutAnyOrigin],
    attn_out: Pointer[Float32, MutAnyOrigin],
    n_q_heads: Int32,
    n_kv_heads: Int32,
    head_dim: Int32,
    seq_len: Int32,
    inv_sqrt_hd: Float32,
):
    var hq = Int(block_idx.x)
    var nq = Int(n_q_heads)
    if hq >= nq:
        return
    var nkv = Int(n_kv_heads)
    var hd = Int(head_dim)
    var sl = Int(seq_len)
    var gqa = nq // nkv
    var hkv = hq // gqa
    var tid = Int(thread_idx.x)

    var s_acc = stack_allocation[CPS_MAX_HEAD_DIM, Float32, address_space = AddressSpace.SHARED]()
    var s_red = stack_allocation[CPS_ATTN_THREADS, Float32, address_space = AddressSpace.SHARED]()
    var s_stat = stack_allocation[2, Float32, address_space = AddressSpace.SHARED]()

    if tid < hd:
        s_acc[unsafe_offset=tid] = Float32(0.0)
    if tid == 0:
        s_stat[unsafe_offset=0] = Float32(-1.0e30)  # m_prev
        s_stat[unsafe_offset=1] = Float32(0.0)      # d_prev
    barrier()

    var kv_dim = nkv * hd
    for t in range(sl):
        var part = Float32(0.0)
        var d = tid
        while d < hd:
            var qv = q[unsafe_offset = hq * hd + d]
            var kv = k_cache[unsafe_offset = t * kv_dim + hkv * hd + d]
            part = fma(qv, kv, part)
            d += CPS_ATTN_THREADS
        s_red[unsafe_offset=tid] = part
        barrier()

        var st = CPS_ATTN_THREADS // 2
        while st > 0:
            if tid < st:
                s_red[unsafe_offset=tid] = s_red[unsafe_offset=tid] + s_red[unsafe_offset = tid + st]
            barrier()
            st = st // 2

        var score = s_red[unsafe_offset=0] * inv_sqrt_hd
        var m_prev = s_stat[unsafe_offset=0]
        var m_new = score if score > m_prev else m_prev
        var alpha = exp(m_prev - m_new)
        var beta = exp(score - m_new)

        d = tid
        while d < hd:
            var vv = v_cache[unsafe_offset = t * kv_dim + hkv * hd + d]
            s_acc[unsafe_offset=d] = s_acc[unsafe_offset=d] * alpha + beta * vv
            d += CPS_ATTN_THREADS
        if tid == 0:
            s_stat[unsafe_offset=0] = m_new
            s_stat[unsafe_offset=1] = s_stat[unsafe_offset=1] * alpha + beta
        barrier()

    var inv_d = Float32(1.0) / s_stat[unsafe_offset=1]
    var d2 = tid
    while d2 < hd:
        attn_out[unsafe_offset = hq * hd + d2] = s_acc[unsafe_offset=d2] * inv_d
        d2 += CPS_ATTN_THREADS


def gpu_swiglu_kernel(
    gate_up: Pointer[Float32, MutAnyOrigin],
    out_act: Pointer[Float32, MutAnyOrigin],
    inter_dim: Int32,
):
    var idx = Int(block_idx.x) * Int(block_dim.x) + Int(thread_idx.x)
    var Ii = Int(inter_dim)
    if idx >= Ii:
        return
    var g = gate_up[unsafe_offset=idx]
    var u = gate_up[unsafe_offset = Ii + idx]
    var silu = g / (Float32(1.0) + exp(-g))
    out_act[unsafe_offset=idx] = silu * u
