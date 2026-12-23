# Mojo 1.0 Octave-Anchored Reversible Bitplane Compressed-Model & Plug Codec (CPSPIN01).
# Reconstructs 0-ULP bit-exact IEEE BF16 and 0-ULP bit-exact IEEE FP32 from 4-bit navigable base
# + progressive bitplane plugs with pointwise monotone error decay across Tiers 0..3.

comptime CPS_TIER0_BASE_4B = 0
comptime CPS_TIER1_PROG_8B = 1
comptime CPS_TIER2_EXACT_BF16 = 2
comptime CPS_TIER3_EXACT_FP32 = 3


@fieldwise_init
struct OutlierPatch8(Copyable, ImplicitlyCopyable, Movable, TrivialRegisterPassable):
    var row_idx: UInt32
    var exact_bf16: UInt16
    var exact_fp32_lo: UInt16


struct CompressedBitplaneMatrix(Movable):
    var rows_n: Int
    var cols_k: Int
    var rows_n_pad: Int
    var is_fp32_source: Bool
    var e_max: List[UInt8]
    var base4: List[UInt8]
    var plug_hi4: List[UInt8]
    var plug_lo4: List[UInt8]
    var plug_fp32_tail16: List[UInt16]
    var col_patch_ptr: List[UInt32]
    var patches: List[OutlierPatch8]

    def __init__(
        out self,
        rows_n: Int,
        cols_k: Int,
        is_fp32_source: Bool,
    ):
        self.rows_n = rows_n
        self.cols_k = cols_k
        self.rows_n_pad = (rows_n + 63) & (~63)
        self.is_fp32_source = is_fp32_source
        var col_nib = self.rows_n_pad // 2
        var total_nib = cols_k * col_nib
        self.e_max = List[UInt8](length=cols_k, fill=UInt8(127))
        self.base4 = List[UInt8](length=total_nib, fill=UInt8(0))
        self.plug_hi4 = List[UInt8](length=total_nib, fill=UInt8(0))
        self.plug_lo4 = List[UInt8](length=total_nib, fill=UInt8(0))
        var tail_len = cols_k * self.rows_n_pad if is_fp32_source else 0
        self.plug_fp32_tail16 = List[UInt16](length=tail_len, fill=UInt16(0))
        self.col_patch_ptr = List[UInt32](length=cols_k + 1, fill=UInt32(0))
        self.patches = List[OutlierPatch8]()


def get_nibble(buf: Span[UInt8, _], col_byte_base: Int, row_n: Int) -> UInt8:
    var b = buf[col_byte_base + (row_n >> 1)]
    if (row_n & 1) != 0:
        return (b >> UInt8(4)) & UInt8(0x0F)
    return b & UInt8(0x0F)


def set_nibble(mut buf: List[UInt8], col_byte_base: Int, row_n: Int, nib: UInt8):
    var idx = col_byte_base + (row_n >> 1)
    var m = nib & UInt8(0x0F)
    if (row_n & 1) != 0:
        buf[idx] = (buf[idx] & UInt8(0x0F)) | (m << UInt8(4))
    else:
        buf[idx] = (buf[idx] & UInt8(0xF0)) | m


def inflate_inline_u32(
    e_anchor: UInt8,
    base4: UInt8,
    hi4: UInt8,
    lo4: UInt8,
    tail16: UInt16,
    tier: Int,
) -> UInt32:
    var sign = (UInt32(base4 >> UInt8(3)) & UInt32(1)) << UInt32(31)
    var code3 = base4 & UInt8(0x07)
    if code3 < UInt8(7):
        var exp = UInt32(e_anchor - code3)
        var man7 = UInt32(0)
        var lo16 = UInt32(0)
        if tier >= CPS_TIER1_PROG_8B:
            man7 = (UInt32(hi4 & UInt8(0x0F))) << UInt32(3)
        if tier >= CPS_TIER2_EXACT_BF16:
            man7 |= UInt32(lo4 & UInt8(0x07))
        if tier >= CPS_TIER3_EXACT_FP32:
            lo16 = UInt32(tail16)
        return sign | (exp << UInt32(23)) | (man7 << UInt32(16)) | lo16

    if tier >= CPS_TIER1_PROG_8B and hi4 >= UInt8(1) and hi4 <= UInt8(14):
        var sub = UInt32(6) + UInt32(hi4)
        if UInt32(e_anchor) > sub:
            var exp_ext = UInt32(e_anchor) - sub
            return sign | (exp_ext << UInt32(23))
    return sign


def encode_u32_matrix(
    u32_row_major: Span[UInt32, _],
    rows_n: Int,
    cols_k: Int,
    is_fp32_source: Bool,
) -> CompressedBitplaneMatrix:
    var mat = CompressedBitplaneMatrix(rows_n, cols_k, is_fp32_source)
    var col_nib = mat.rows_n_pad // 2

    for k in range(cols_k):
        var max_e = UInt8(0)
        for n in range(rows_n):
            var u32 = u32_row_major[n * cols_k + k]
            var exp = UInt8((u32 >> UInt32(23)) & UInt32(0xFF))
            if exp >= UInt8(1) and exp <= UInt8(254) and exp > max_e:
                max_e = exp
        if max_e == UInt8(0):
            max_e = UInt8(127)
        if max_e < UInt8(7):
            max_e = UInt8(7)
        mat.e_max[k] = max_e

        var base = k * col_nib
        mat.col_patch_ptr[k] = UInt32(len(mat.patches))

        for n in range(rows_n):
            var u32 = u32_row_major[n * cols_k + k]
            var u16 = UInt16((u32 >> UInt32(16)) & UInt32(0xFFFF))
            var lo16 = UInt16(u32 & UInt32(0xFFFF))
            var sign = UInt8((u16 >> UInt16(15)) & UInt16(1))
            var exp = UInt8((u16 >> UInt16(7)) & UInt16(0xFF))
            var man7 = UInt8(u16 & UInt16(0x7F))

            if is_fp32_source:
                mat.plug_fp32_tail16[k * mat.rows_n_pad + n] = lo16

            if (u32 & UInt32(0x7FFFFFFF)) == UInt32(0):
                set_nibble(mat.base4, base, n, (sign << UInt8(3)) | UInt8(7))
                set_nibble(mat.plug_hi4, base, n, UInt8(0))
                set_nibble(mat.plug_lo4, base, n, UInt8(0))
                continue

            if exp >= UInt8(1) and exp <= max_e and (max_e - exp) <= UInt8(6):
                var delta_e = max_e - exp
                set_nibble(mat.base4, base, n, (sign << UInt8(3)) | delta_e)
                set_nibble(mat.plug_hi4, base, n, (man7 >> UInt8(3)) & UInt8(0x0F))
                set_nibble(mat.plug_lo4, base, n, man7 & UInt8(0x07))
                continue

            set_nibble(mat.base4, base, n, (sign << UInt8(3)) | UInt8(7))
            var hi4_ext = UInt8(15)
            if exp >= UInt8(1) and exp < (max_e - UInt8(6)):
                var ext = Int(max_e - UInt8(6)) - Int(exp)
                if ext >= 1 and ext <= 14:
                    hi4_ext = UInt8(ext)
            set_nibble(mat.plug_hi4, base, n, hi4_ext)
            set_nibble(mat.plug_lo4, base, n, UInt8(1))
            mat.patches.append(OutlierPatch8(UInt32(n), u16, lo16))

    mat.col_patch_ptr[cols_k] = UInt32(len(mat.patches))
    return mat^


def decode_u32_matrix(mat: CompressedBitplaneMatrix, tier: Int) -> List[UInt32]:
    var rows_n = mat.rows_n
    var cols_k = mat.cols_k
    var col_nib = mat.rows_n_pad // 2
    var out = List[UInt32](length=rows_n * cols_k, fill=UInt32(0))

    for k in range(cols_k):
        var e_anchor = mat.e_max[k]
        var base = k * col_nib
        for n in range(rows_n):
            var b4 = get_nibble(Span(mat.base4), base, n)
            var h4 = get_nibble(Span(mat.plug_hi4), base, n) if tier >= CPS_TIER1_PROG_8B else UInt8(0)
            var l4 = get_nibble(Span(mat.plug_lo4), base, n) if tier >= CPS_TIER2_EXACT_BF16 else UInt8(0)
            var t16 = (
                mat.plug_fp32_tail16[k * mat.rows_n_pad + n]
                if (tier >= CPS_TIER3_EXACT_FP32 and mat.is_fp32_source)
                else UInt16(0)
            )
            out[n * cols_k + k] = inflate_inline_u32(e_anchor, b4, h4, l4, t16, tier)

        if tier >= CPS_TIER2_EXACT_BF16:
            var pb = Int(mat.col_patch_ptr[k])
            var pe = Int(mat.col_patch_ptr[k + 1])
            for p in range(pb, pe):
                var patch = mat.patches[p]
                var r = Int(patch.row_idx)
                if r < rows_n:
                    var exact = UInt32(patch.exact_bf16) << UInt32(16)
                    if tier >= CPS_TIER3_EXACT_FP32:
                        exact |= UInt32(patch.exact_fp32_lo)
                    out[r * cols_k + k] = exact
    return out^
