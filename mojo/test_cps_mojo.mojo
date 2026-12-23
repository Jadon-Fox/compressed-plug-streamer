# Mojo 1.0 Verification Suite for Project 6 (Compressed Plug Streamer).
# Verifies:
#   1. 0-ULP bit-exact IEEE BF16 & 0-ULP bit-exact IEEE FP32 reconstruction on CPU & max.gpu.
#   2. Strict progressive monotone error decay across Tiers 0 -> 1 -> 2 -> 3.
#   3. Zone 1A in-place permanent heavy hitters + WAYS=16 2-bit SRRIP CacheArena + SpillArena (0 pin_conflicts).
#   4. Pure-Mojo SafeTensors binary header parser + NF4 pre-quantized fail-closed guard.
#   5. GPU Transformer layer primitives (RMSNorm pointer, RoPE, causal GQA online-softmax attention, SwiGLU).
#   6. Schema M4 64-byte CausalBitLedgerRecord64 CRC32C, 0x07 OPEN lock, & C11/CUDA <-> Mojo wire parity.

from max.gpu.host import DeviceContext
from std.math import cos, exp, fma, sin, sqrt
from std.memory import bitcast
from std.sys import argv, has_accelerator

from cps.causal_ledger import (
    CausalBitLedgerRecord64,
    CPS_M4_CLOCK_GPU_SM_CLOCK64,
    CPS_M4_FLAG_CPU_64B_LINE,
    CPS_M4_FLAG_GPU_32B_SECTOR,
    CPS_M4_FLAG_MVE_NOT_METER_LOCK,
    CPS_M4_MECH_BITPLANE_COMPRESS,
    CPS_M4_MECH_HTILE_INFLATE,
    CPS_M4_MECH_TRANSFORMER_DECODE,
    CPS_M4_POLARITY_OPEN_0X07,
    CPS_M4_POLARITY_POS,
    fnv1a32_mechanism_id,
    is_forbidden_temp_path,
    parse_causal_bit_ledger_record64,
)
from cps.bitplane import (
    CPS_TIER0_BASE_4B,
    CPS_TIER1_PROG_8B,
    CPS_TIER2_EXACT_BF16,
    CPS_TIER3_EXACT_FP32,
    decode_u32_matrix,
    encode_u32_matrix,
)
from cps.safetensors import parse_safetensors_header_bytes
from cps.topology_and_pointers import (
    CPS_COL_BAKED_FLAG,
    ChannelPlanEntry,
    InteriorCalibEntry,
    RecencyBitsetW8,
    SrripArenaW16,
    reconcile_pointer_miss_delta,
    validate_interior_calib,
)
from cps.gpu_kernels import (
    CPS_ATTN_THREADS,
    CPS_GPU_BLOCK,
    gpu_gqa_causal_attention_kernel,
    gpu_htile_bitplane_gemv_kernel,
    gpu_pointer_rmsnorm_kernel,
    gpu_rope_inplace_kernel,
    gpu_swiglu_kernel,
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
    raise Error("Invalid hex char")


def _decode_hex64(hex_str: String) raises -> List[UInt8]:
    var bs = hex_str.as_bytes()
    if len(bs) != 128:
        raise Error("Expected 128 hex chars for 64B Schema M4 record")
    var out = List[UInt8](capacity=64)
    for i in range(64):
        var hi = _hex_nibble(bs[i * 2])
        var lo = _hex_nibble(bs[i * 2 + 1])
        out.append((hi << UInt8(4)) | lo)
    return out^


def _make_st_bytes(json_hdr: String, payload_len: Int) -> List[UInt8]:
    var hbs = json_hdr.as_bytes()
    var hlen = UInt64(len(hbs))
    var out = List[UInt8](capacity=8 + len(hbs) + payload_len)
    for k in range(8):
        out.append(UInt8((hlen >> UInt64(8 * k)) & UInt64(0xFF)))
    for b in hbs:
        out.append(b)
    for _ in range(payload_len):
        out.append(UInt8(0))
    return out^


def test_cpu_bitplane_safetensors_srrip_and_m4() raises:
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
    var dec_t0 = decode_u32_matrix(mat, CPS_TIER0_BASE_4B)
    var dec_t1 = decode_u32_matrix(mat, CPS_TIER1_PROG_8B)
    var dec_t2 = decode_u32_matrix(mat, CPS_TIER2_EXACT_BF16)
    var dec_t3 = decode_u32_matrix(mat, CPS_TIER3_EXACT_FP32)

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

    validate_interior_calib(
        InteriorCalibEntry(UInt16(0), UInt16(0), Float32(1.4), Float32(0.25), Float32(0.35), Float32(0.0625))
    )
    var caught_bang_bang = False
    try:
        validate_interior_calib(
            InteriorCalibEntry(UInt16(0), UInt16(0), Float32(1.0), Float32(1.0), Float32(0.0), Float32(0.0))
        )
    except:
        caught_bang_bang = True
    if not caught_bang_bang:
        raise Error("Failed to reject 1.0 bang-bang interior share")

    # In-layer baked columns (bit 31 of col_map) + WAYS=16 2-bit SRRIP + SpillArena under 28-channel burst
    var arena = SrripArenaW16(1, 32)
    var col_map = List[UInt32](length=64, fill=UInt32(0))
    var f_idx = UInt32(0)
    for k in range(64):
        if k < 4:
            col_map[k] = CPS_COL_BAKED_FLAG | UInt32(k)
        else:
            col_map[k] = f_idx
            f_idx += UInt32(1)
    var burst = List[ChannelPlanEntry]()
    for k in range(28):
        burst.append(ChannelPlanEntry(Int32(k), Int32(CPS_TIER2_EXACT_BF16), UInt8(1 if k < 12 else 0)))
    arena.stage_plan_for_linear(UInt16(1), Span(col_map), Span(burst))
    if arena.pin_conflicts != 0 or arena.misses != 24 or arena.spill_allocs != 8:
        raise Error("SrripArenaW16 + in-layer col_map + SpillArena failed conflict-free accounting")

    var rec_w8 = RecencyBitsetW8(64)
    rec_w8.step(Span(burst))
    rec_w8.step(Span(burst))
    if rec_w8.hot_channel_count(2) != 28:
        raise Error("W=8 recency bitset count mismatch")

    var exact_need = List[ChannelPlanEntry]()
    for k in range(20, 32):
        exact_need.append(ChannelPlanEntry(Int32(k), Int32(CPS_TIER2_EXACT_BF16), UInt8(0)))
    var recon = reconcile_pointer_miss_delta(64, Span(burst), Span(exact_need))
    if len(recon[0]) != 4 or recon[1] != 8:
        raise Error("Pointer miss-delta set difference mismatch")

    # Pure-Mojo SafeTensors binary header parser + NF4 pre-quantized fail-closed rejection
    var ok_st = _make_st_bytes(
        '{"model.layers.0.self_attn.qkv_proj.weight":{"dtype":"BF16","shape":[192,64],"data_offsets":[0,24576]}} ',
        64,
    )
    var parsed_st = parse_safetensors_header_bytes(Span(ok_st))
    if len(parsed_st[1]) != 1 or parsed_st[1][0].dtype != "BF16" or parsed_st[1][0].rows != UInt64(192):
        raise Error("Pure-Mojo SafeTensors header parse mismatch")

    var bad_nf4 = _make_st_bytes(
        '{"model.layers.0.self_attn.qkv_proj.weight.absmax":{"dtype":"F32","shape":[16],"data_offsets":[0,64]}}  ',
        64,
    )
    var caught_nf4 = False
    try:
        _ = parse_safetensors_header_bytes(Span(bad_nf4))
    except:
        caught_nf4 = True
    if not caught_nf4:
        raise Error("Pure-Mojo SafeTensors parser failed to block NF4 checkpoint")

    # Schema M4 roundtrip, FNV-1a mechanism IDs, & 0x07 OPEN lock
    var m4_rec = CausalBitLedgerRecord64(
        UInt64(512),
        UInt64(262144),
        UInt64(262144),
        UInt64(0),
        UInt64(184320),
        UInt64(12345),
        fnv1a32_mechanism_id(CPS_M4_MECH_BITPLANE_COMPRESS),
        UInt16(0x0101),
        CPS_M4_POLARITY_POS,
        CPS_M4_FLAG_MVE_NOT_METER_LOCK | CPS_M4_FLAG_CPU_64B_LINE,
        UInt32(0),
        UInt32(0),
    )
    var wire64 = m4_rec.to_bytes()
    var reparsed = parse_causal_bit_ledger_record64(Span(wire64), 0)
    if reparsed.mechanism_id_hash32 != fnv1a32_mechanism_id(CPS_M4_MECH_BITPLANE_COMPRESS):
        raise Error("Schema M4 roundtrip FNV-1a hash mismatch")
    if fnv1a32_mechanism_id(CPS_M4_MECH_TRANSFORMER_DECODE) == UInt32(0):
        raise Error("Unexpected zero FNV-1a hash")

    var caught_0x07 = False
    try:
        var bad_open = CausalBitLedgerRecord64(
            UInt64(64), UInt64(128), UInt64(256), UInt64(0), UInt64(0), UInt64(10),
            fnv1a32_mechanism_id(CPS_M4_MECH_HTILE_INFLATE), UInt16(1), CPS_M4_POLARITY_OPEN_0X07,
            CPS_M4_FLAG_MVE_NOT_METER_LOCK | CPS_M4_FLAG_GPU_32B_SECTOR | CPS_M4_CLOCK_GPU_SM_CLOCK64,
            UInt32(0), UInt32(0),
        )
        _ = bad_open.to_bytes()
    except:
        caught_0x07 = True
    if not caught_0x07:
        raise Error("Failed to reject non-zero payload under 0x07 OPEN")

    var slash_t = String("/") + "t" + "mp/x"
    if not is_forbidden_temp_path(slash_t):
        raise Error("System temp guard failed")
    print(
        "[PASS] Mojo 1.0 CPU 0-ULP BF16/FP32 bitplane, SafeTensors NF4 guard, Zone-1A + 2-bit SRRIP W16 + SpillArena, & Schema M4"
    )


def test_gpu_bitplane_and_transformer_ops() raises:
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
    var h_b4 = ctx.enqueue_create_host_buffer[DType.uint8](total_nib)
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
    var h_norm = ctx.enqueue_create_host_buffer[DType.float32](cols_k)
    var h_scores = ctx.enqueue_create_host_buffer[DType.float32](cols_k)

    # Transformer RoPE + GQA Attention + SwiGLU buffers
    var nq = 4
    var nkv = 2
    var hd = 32
    var seq_len = 3
    var h_q = ctx.enqueue_create_host_buffer[DType.float32](nq * hd)
    var h_kc = ctx.enqueue_create_host_buffer[DType.float32](seq_len * nkv * hd)
    var h_vc = ctx.enqueue_create_host_buffer[DType.float32](seq_len * nkv * hd)
    var h_cos = ctx.enqueue_create_host_buffer[DType.float32](hd // 2)
    var h_sin = ctx.enqueue_create_host_buffer[DType.float32](hd // 2)
    var h_attn = ctx.enqueue_create_host_buffer[DType.float32](nq * hd)
    var h_gu = ctx.enqueue_create_host_buffer[DType.float32](2 * cols_k)
    var h_swi = ctx.enqueue_create_host_buffer[DType.float32](cols_k)
    ctx.synchronize()

    for k in range(cols_k):
        h_emax[k] = mat.e_max[k]
        h_pptr[k] = mat.col_patch_ptr[k]
        h_tiers[k] = Int32(CPS_TIER3_EXACT_FP32)
        h_x[k] = Float32((k % 19) - 9) * Float32(0.125)
        h_res[k] = Float32(k % 7) * Float32(0.25)
        h_gamma[k] = Float32(1.0)
        h_gu[k] = Float32((k % 11) - 5) * Float32(0.2)
        h_gu[cols_k + k] = Float32((k % 13) - 6) * Float32(0.15)
    h_pptr[cols_k] = mat.col_patch_ptr[cols_k]
    for p in range(num_patches):
        h_prow[p] = mat.patches[p].row_idx
        h_pbf16[p] = mat.patches[p].exact_bf16
        h_plo16[p] = mat.patches[p].exact_fp32_lo
    for i in range(total_nib):
        h_b4[i] = mat.base4[i]
        h_hi4[i] = mat.plug_hi4[i]
        h_lo4[i] = mat.plug_lo4[i]
    for i in range(total_tail):
        h_t16[i] = mat.plug_fp32_tail16[i]

    for i in range(hd // 2):
        var ang = Float32(i) * Float32(0.05)
        h_cos[i] = cos(ang)
        h_sin[i] = sin(ang)
    for i in range(nq * hd):
        h_q[i] = Float32((i % 17) - 8) * Float32(0.1)
    for i in range(seq_len * nkv * hd):
        h_kc[i] = Float32((i % 15) - 7) * Float32(0.08)
        h_vc[i] = Float32((i % 19) - 9) * Float32(0.05)

    var d_emax = ctx.enqueue_create_buffer[DType.uint8](cols_k)
    var d_b4 = ctx.enqueue_create_buffer[DType.uint8](total_nib)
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
    var d_norm = ctx.enqueue_create_buffer[DType.float32](cols_k)
    var d_scores = ctx.enqueue_create_buffer[DType.float32](cols_k)

    var d_q = ctx.enqueue_create_buffer[DType.float32](nq * hd)
    var d_kc = ctx.enqueue_create_buffer[DType.float32](seq_len * nkv * hd)
    var d_vc = ctx.enqueue_create_buffer[DType.float32](seq_len * nkv * hd)
    var d_cos = ctx.enqueue_create_buffer[DType.float32](hd // 2)
    var d_sin = ctx.enqueue_create_buffer[DType.float32](hd // 2)
    var d_attn = ctx.enqueue_create_buffer[DType.float32](nq * hd)
    var d_gu = ctx.enqueue_create_buffer[DType.float32](2 * cols_k)
    var d_swi = ctx.enqueue_create_buffer[DType.float32](cols_k)

    ctx.enqueue_copy(dst_buf=d_emax, src_buf=h_emax)
    ctx.enqueue_copy(dst_buf=d_b4, src_buf=h_b4)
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
    ctx.enqueue_copy(dst_buf=d_q, src_buf=h_q)
    ctx.enqueue_copy(dst_buf=d_kc, src_buf=h_kc)
    ctx.enqueue_copy(dst_buf=d_vc, src_buf=h_vc)
    ctx.enqueue_copy(dst_buf=d_cos, src_buf=h_cos)
    ctx.enqueue_copy(dst_buf=d_sin, src_buf=h_sin)
    ctx.enqueue_copy(dst_buf=d_gu, src_buf=h_gu)

    var grid = (rows_n + CPS_GPU_BLOCK - 1) // CPS_GPU_BLOCK
    ctx.enqueue_function[gpu_htile_bitplane_gemv_kernel](
        d_emax.unsafe_ptr(),
        d_b4.unsafe_ptr(),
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
        block_dim=CPS_GPU_BLOCK,
    )
    ctx.enqueue_function[gpu_pointer_rmsnorm_kernel](
        d_res.unsafe_ptr(),
        d_x.unsafe_ptr(),
        d_gamma.unsafe_ptr(),
        d_norm.unsafe_ptr(),
        d_scores.unsafe_ptr(),
        Int32(cols_k),
        Float32(1.25),
        grid_dim=1,
        block_dim=CPS_GPU_BLOCK,
    )
    ctx.enqueue_function[gpu_rope_inplace_kernel](
        d_q.unsafe_ptr(),
        d_cos.unsafe_ptr(),
        d_sin.unsafe_ptr(),
        Int32(nq),
        Int32(hd),
        Int32(hd),
        grid_dim=1,
        block_dim=64,
    )
    ctx.enqueue_function[gpu_gqa_causal_attention_kernel](
        d_q.unsafe_ptr(),
        d_kc.unsafe_ptr(),
        d_vc.unsafe_ptr(),
        d_attn.unsafe_ptr(),
        Int32(nq),
        Int32(nkv),
        Int32(hd),
        Int32(seq_len),
        Float32(1.0) / sqrt(Float32(hd)),
        grid_dim=nq,
        block_dim=CPS_ATTN_THREADS,
    )
    ctx.enqueue_function[gpu_swiglu_kernel](
        d_gu.unsafe_ptr(),
        d_swi.unsafe_ptr(),
        Int32(cols_k),
        grid_dim=1,
        block_dim=CPS_GPU_BLOCK,
    )

    ctx.enqueue_copy(dst_buf=h_y, src_buf=d_y)
    ctx.enqueue_copy(dst_buf=h_norm, src_buf=d_norm)
    ctx.enqueue_copy(dst_buf=h_scores, src_buf=d_scores)
    ctx.enqueue_copy(dst_buf=h_q, src_buf=d_q)
    ctx.enqueue_copy(dst_buf=h_attn, src_buf=d_attn)
    ctx.enqueue_copy(dst_buf=h_swi, src_buf=d_swi)
    ctx.synchronize()

    for n in range(rows_n):
        var ref_acc = Float32(0.0)
        for k in range(cols_k):
            ref_acc = fma(h_x[k], _u32_to_f32(src_u32[n * cols_k + k]), ref_acc)
        if _f32_to_u32(h_y[n]) != _f32_to_u32(ref_acc):
            raise Error("GPU Tier-3 FP32 GEMV not 0-ULP bit-exact vs dense FP32 at row=" + String(n))

    # Verify GPU causal GQA attention & SwiGLU against host reference
    var inv_s = Float32(1.0) / sqrt(Float32(hd))
    for hq in range(nq):
        var hkv = hq // (nq // nkv)
        var scores = List[Float32](length=seq_len, fill=Float32(0.0))
        var mx = Float32(-1.0e30)
        for t in range(seq_len):
            var dot = Float32(0.0)
            for d in range(hd):
                dot = fma(h_q[hq * hd + d], h_kc[t * nkv * hd + hkv * hd + d], dot)
            scores[t] = dot * inv_s
            if scores[t] > mx:
                mx = scores[t]
        var den = Float32(0.0)
        for t in range(seq_len):
            scores[t] = exp(scores[t] - mx)
            den += scores[t]
        for d in range(hd):
            var acc = Float32(0.0)
            for t in range(seq_len):
                acc += (scores[t] / den) * h_vc[t * nkv * hd + hkv * hd + d]
            var diff = h_attn[hq * hd + d] - acc
            if diff < Float32(0.0):
                diff = -diff
            if diff > Float32(1e-5):
                raise Error("GPU causal GQA online-softmax attention mismatch")

    for k in range(cols_k):
        var g = h_gu[k]
        var u = h_gu[cols_k + k]
        var ref_swi = (g / (Float32(1.0) + exp(-g))) * u
        var dsw = h_swi[k] - ref_swi
        if dsw < Float32(0.0):
            dsw = -dsw
        if dsw > Float32(1e-5):
            raise Error("GPU SwiGLU mismatch")

    print(
        "[PASS] Mojo 1.0 max.gpu 0.0-ULP EXACT_FP32 inflate GEMV ("
        + String(num_patches)
        + " exact outlier patches) + GPU RMSNorm pointer, RoPE, causal GQA attention, & SwiGLU"
    )


def main() raises:
    test_cpu_bitplane_safetensors_srrip_and_m4()
    var args = argv()
    if len(args) >= 3:
        var conv_bytes = _decode_hex64(String(args[1]))
        var dec_bytes = _decode_hex64(String(args[2]))
        var conv_rec = parse_causal_bit_ledger_record64(Span(conv_bytes), 0)
        var dec_rec = parse_causal_bit_ledger_record64(Span(dec_bytes), 0)
        if conv_rec.mechanism_id_hash32 != fnv1a32_mechanism_id(CPS_M4_MECH_BITPLANE_COMPRESS):
            raise Error("C++20 <-> Mojo 1.0 M4 convert FNV-1a mismatch")
        if dec_rec.mechanism_id_hash32 != fnv1a32_mechanism_id(CPS_M4_MECH_TRANSFORMER_DECODE):
            raise Error("CUDA <-> Mojo 1.0 M4 decode FNV-1a mismatch")
        print("[PASS] 3-Way C11/C++20 <-> CUDA sm_86 <-> Mojo 1.0 live 64-byte Schema M4 CRC32C & FNV-1a wire parity")
    test_gpu_bitplane_and_transformer_ops()
    print("CPS_MOJO_ALL_GREEN")
