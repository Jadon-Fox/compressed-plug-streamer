# Mojo 1.0 Standalone Schema M4 64-Byte CausalBitLedgerRecord64 for Project 6 (Compressed Plug Streamer).
# Zero external custody-brick or quantization-codebook symbols.

comptime CPS_M4_RECORD_BYTES = 64
comptime CPS_M4_CRC_COVERED_BYTES = 60
comptime CPS_M4_SCHEMA_STR = "schema-m4-causal-bit-ledger-64b/1"

comptime CPS_M4_MECH_BITPLANE_COMPRESS = "compressed-plug-streamer--bitplane-compress"
comptime CPS_M4_MECH_HTILE_INFLATE = "compressed-plug-streamer--htile-bf16-fp32-inflate"
comptime CPS_M4_MECH_STREAMING_TOPOLOGY = "compressed-plug-streamer--ram-vram-topology"
comptime CPS_M4_MECH_POINTER_PREFETCH = "compressed-plug-streamer--model-pointer-prefetch"
comptime CPS_M4_MECH_PERSISTENT_ACCUM = "compressed-plug-streamer--persistent-accum-verify"
comptime CPS_M4_MECH_TRANSFORMER_DECODE = "compressed-plug-streamer--transformer-decode"

comptime CPS_M4_FNV1A32_OFFSET_BASIS = UInt32(0x811C9DC5)
comptime CPS_M4_FNV1A32_PRIME = UInt32(0x01000193)

comptime CPS_M4_CLOCK_ALGEBRAIC_STEP = UInt8(0x00)
comptime CPS_M4_CLOCK_X86_RDPMC_CORE = UInt8(0x01)
comptime CPS_M4_CLOCK_X86_RDTSCP_TSC = UInt8(0x02)
comptime CPS_M4_CLOCK_GPU_SM_CLOCK64 = UInt8(0x03)

comptime CPS_M4_FLAG_CPU_64B_LINE = UInt8(0x04)
comptime CPS_M4_FLAG_GPU_32B_SECTOR = UInt8(0x08)
comptime CPS_M4_FLAG_COW_ZERO_BASE_COPY = UInt8(0x10)
comptime CPS_M4_FLAG_CORE_NUMA_MIGRATED = UInt8(0x20)
comptime CPS_M4_FLAG_SINGLE_LFENCE = UInt8(0x40)
comptime CPS_M4_FLAG_MVE_NOT_METER_LOCK = UInt8(0x80)

comptime CPS_M4_POLARITY_NEG = Int8(-1)
comptime CPS_M4_POLARITY_ZERO = Int8(0)
comptime CPS_M4_POLARITY_POS = Int8(1)
comptime CPS_M4_POLARITY_OPEN_0X07 = Int8(0x07)


def compute_castagnoli_crc32c(data: Span[UInt8, _], start: Int, length: Int) -> UInt32:
    var crc = UInt32(0xFFFFFFFF)
    for i in range(start, start + length):
        crc ^= UInt32(data[i])
        for _ in range(8):
            if (crc & UInt32(1)) != UInt32(0):
                crc = (crc >> UInt32(1)) ^ UInt32(0x82F63B78)
            else:
                crc = crc >> UInt32(1)
    return crc ^ UInt32(0xFFFFFFFF)


def fnv1a32_mechanism_id(name: String) -> UInt32:
    var h = CPS_M4_FNV1A32_OFFSET_BASIS
    for b in name.as_bytes():
        h = (h ^ UInt32(b)) * CPS_M4_FNV1A32_PRIME
    return h


def _read_u16_le(data: Span[UInt8, _], off: Int) -> UInt16:
    return UInt16(data[off]) | (UInt16(data[off + 1]) << UInt16(8))


def _read_u32_le(data: Span[UInt8, _], off: Int) -> UInt32:
    return (
        UInt32(data[off])
        | (UInt32(data[off + 1]) << UInt32(8))
        | (UInt32(data[off + 2]) << UInt32(16))
        | (UInt32(data[off + 3]) << UInt32(24))
    )


def _read_u64_le(data: Span[UInt8, _], off: Int) -> UInt64:
    return UInt64(_read_u32_le(data, off)) | (UInt64(_read_u32_le(data, off + 4)) << UInt64(32))


def _read_i8(b: UInt8) -> Int8:
    if b >= UInt8(128):
        return Int8(Int(b) - 256)
    return Int8(Int(b))


def _i8_to_u8(v: Int8) -> UInt8:
    var iv = Int(v)
    if iv < 0:
        return UInt8(iv + 256)
    return UInt8(iv)


def _append_u16_le(mut out: List[UInt8], v: UInt16):
    out.append(UInt8(v & UInt16(0xFF)))
    out.append(UInt8((v >> UInt16(8)) & UInt16(0xFF)))


def _append_u32_le(mut out: List[UInt8], v: UInt32):
    out.append(UInt8(v & UInt32(0xFF)))
    out.append(UInt8((v >> UInt32(8)) & UInt32(0xFF)))
    out.append(UInt8((v >> UInt32(16)) & UInt32(0xFF)))
    out.append(UInt8((v >> UInt32(24)) & UInt32(255)))


def _append_u64_le(mut out: List[UInt8], v: UInt64):
    _append_u32_le(out, UInt32(v & UInt64(0xFFFFFFFF)))
    _append_u32_le(out, UInt32((v >> UInt64(32)) & UInt64(0xFFFFFFFF)))


def is_forbidden_temp_path(path: String) -> Bool:
    var bs = path.as_bytes()
    var n = len(bs)
    if n == 0:
        return True
    if bs[0] != UInt8(47):  # '/'
        return False
    if n >= 4 and bs[1] == UInt8(116) and bs[2] == UInt8(109) and bs[3] == UInt8(112):
        if n == 4 or bs[4] == UInt8(47):
            return True
    if (
        n >= 8
        and bs[1] == UInt8(118)
        and bs[2] == UInt8(97)
        and bs[3] == UInt8(114)
        and bs[4] == UInt8(47)
        and bs[5] == UInt8(116)
        and bs[6] == UInt8(109)
        and bs[7] == UInt8(112)
    ):
        if n == 8 or bs[8] == UInt8(47):
            return True
    return False


def _is_valid_m4_polarity(pol: Int8) -> Bool:
    return (
        pol == CPS_M4_POLARITY_NEG
        or pol == CPS_M4_POLARITY_ZERO
        or pol == CPS_M4_POLARITY_POS
        or pol == CPS_M4_POLARITY_OPEN_0X07
    )


def validate_m4_record(rec: CausalBitLedgerRecord64) raises:
    if not rec.mve_not_meter_locked():
        raise Error("CPS_M4_ERR_MVE_LOCK_MISSING: bit 7 MVE_NOT_METER_LOCK must equal 1")
    if not _is_valid_m4_polarity(rec.route_polarity_code):
        raise Error("CPS_M4_ERR_INVALID_POLARITY: invalid route_polarity_code")
    if rec.route_polarity_code == CPS_M4_POLARITY_OPEN_0X07 and (
        rec.payload_useful_bits_moved != UInt64(0)
        or rec.speculative_or_pruned_bits != UInt64(0)
        or rec.committed_bits_generated != UInt64(0)
    ):
        raise Error("CPS_M4_ERR_OPEN_0X07_NONZERO_FLOW: 0x07 OPEN requires M4.2 == M4.4 == M4.5 == 0")


@fieldwise_init
struct CausalBitLedgerRecord64(Copyable, ImplicitlyCopyable, Movable, TrivialRegisterPassable):
    var overhead_structural_bits: UInt64
    var payload_useful_bits_moved: UInt64
    var physical_line_or_sector_bits: UInt64
    var speculative_or_pruned_bits: UInt64
    var committed_bits_generated: UInt64
    var active_clocks_delta: UInt64
    var mechanism_id_hash32: UInt32
    var stage_gate_id: UInt16
    var route_polarity_code: Int8
    var clock_and_plane_flags: UInt8
    var atms_pruned_branch_count: UInt32
    var record_crc32c: UInt32

    def mve_not_meter_locked(self) -> Bool:
        return (self.clock_and_plane_flags & CPS_M4_FLAG_MVE_NOT_METER_LOCK) != UInt8(0)

    def to_bytes(self) raises -> List[UInt8]:
        validate_m4_record(self)
        var out = List[UInt8](capacity=64)
        _append_u64_le(out, self.overhead_structural_bits)
        _append_u64_le(out, self.payload_useful_bits_moved)
        _append_u64_le(out, self.physical_line_or_sector_bits)
        _append_u64_le(out, self.speculative_or_pruned_bits)
        _append_u64_le(out, self.committed_bits_generated)
        _append_u64_le(out, self.active_clocks_delta)
        _append_u32_le(out, self.mechanism_id_hash32)
        _append_u16_le(out, self.stage_gate_id)
        out.append(_i8_to_u8(self.route_polarity_code))
        out.append(self.clock_and_plane_flags)
        _append_u32_le(out, self.atms_pruned_branch_count)
        var crc = compute_castagnoli_crc32c(Span(out), 0, CPS_M4_CRC_COVERED_BYTES)
        _append_u32_le(out, crc)
        return out^


def parse_causal_bit_ledger_record64(raw: Span[UInt8, _], offset: Int = 0) raises -> CausalBitLedgerRecord64:
    if len(raw) - offset < CPS_M4_RECORD_BYTES:
        raise Error("CPS_M4_ERR_TRUNCATED: requires 64 bytes")
    var expected_crc = _read_u32_le(raw, offset + 60)
    var got_crc = compute_castagnoli_crc32c(raw, offset, CPS_M4_CRC_COVERED_BYTES)
    if got_crc != expected_crc:
        raise Error("CPS_M4_ERR_CRC32C_MISMATCH: CausalBitLedgerRecord64 CRC32C mismatch")

    var rec = CausalBitLedgerRecord64(
        _read_u64_le(raw, offset + 0),
        _read_u64_le(raw, offset + 8),
        _read_u64_le(raw, offset + 16),
        _read_u64_le(raw, offset + 24),
        _read_u64_le(raw, offset + 32),
        _read_u64_le(raw, offset + 40),
        _read_u32_le(raw, offset + 48),
        _read_u16_le(raw, offset + 52),
        _read_i8(raw[offset + 54]),
        raw[offset + 55],
        _read_u32_le(raw, offset + 56),
        expected_crc,
    )
    validate_m4_record(rec)
    return rec
