# Pure Mojo 1.0 SafeTensors Binary Header Parser & Pre-Quantized NF4 Fail-Closed Guard.
# Zero Python on model ingestion paths (Rule 04 & Rule 05).


@fieldwise_init
struct SafeTensorEntry(Copyable, Movable):
    var name: String
    var dtype: String
    var rows: UInt64
    var cols: UInt64
    var data_begin: UInt64
    var data_end: UInt64


def _skip_ws(bs: Span[UInt8, _], mut idx: Int):
    var n = len(bs)
    while idx < n and (
        bs[idx] == UInt8(32) or bs[idx] == UInt8(9) or bs[idx] == UInt8(10) or bs[idx] == UInt8(13)
    ):
        idx += 1


def _parse_str(bs: Span[UInt8, _], mut idx: Int) raises -> String:
    _skip_ws(bs, idx)
    var n = len(bs)
    if idx >= n or bs[idx] != UInt8(34):  # '"'
        raise Error("CPS_ST_PARSE_ERR: expected quote")
    idx += 1
    var start = idx
    while idx < n and bs[idx] != UInt8(34):
        if bs[idx] == UInt8(92) and idx + 1 < n:  # '\\'
            idx += 2
        else:
            idx += 1
    if idx >= n:
        raise Error("CPS_ST_PARSE_ERR: unterminated string")
    var out = String(StringSlice(unsafe_from_utf8=bs[start:idx]))
    idx += 1
    return out^


def _parse_u64(bs: Span[UInt8, _], mut idx: Int) raises -> UInt64:
    _skip_ws(bs, idx)
    var n = len(bs)
    if idx >= n or bs[idx] < UInt8(48) or bs[idx] > UInt8(57):
        raise Error("CPS_ST_PARSE_ERR: expected integer")
    var v = UInt64(0)
    while idx < n and bs[idx] >= UInt8(48) and bs[idx] <= UInt8(57):
        v = v * UInt64(10) + UInt64(bs[idx] - UInt8(48))
        idx += 1
    return v


def _is_nf4_contaminated(name: String, dtype: String) -> Bool:
    if (
        ".absmax" in name
        or ".quant_state" in name
        or "bitsandbytes" in name
        or "nf4" in name
        or "NF4" in name
    ):
        return True
    if (dtype == "U8" or dtype == "I8") and ".weight" in name:
        return True
    return False


def parse_safetensors_header_bytes(raw: Span[UInt8, _]) raises -> Tuple[UInt64, List[SafeTensorEntry]]:
    if len(raw) < 10:
        raise Error("CPS_ST_PARSE_ERR: buffer < 10 bytes")
    var hlen = UInt64(0)
    for k in range(8):
        hlen |= UInt64(raw[k]) << UInt64(8 * k)
    if UInt64(len(raw)) < UInt64(8) + hlen:
        raise Error("CPS_ST_PARSE_ERR: truncated SafeTensors header")

    var hbs = raw[8 : 8 + Int(hlen)]
    var idx = 0
    _skip_ws(hbs, idx)
    if idx >= len(hbs) or hbs[idx] != UInt8(123):  # '{'
        raise Error("CPS_ST_PARSE_ERR: expected '{'")
    idx += 1

    var entries = List[SafeTensorEntry]()
    while idx < len(hbs):
        _skip_ws(hbs, idx)
        if idx >= len(hbs) or hbs[idx] == UInt8(125):  # '}'
            break
        var key = _parse_str(hbs, idx)
        _skip_ws(hbs, idx)
        if idx >= len(hbs) or hbs[idx] != UInt8(58):  # ':'
            raise Error("CPS_ST_PARSE_ERR: expected ':'")
        idx += 1
        _skip_ws(hbs, idx)

        if key == "__metadata__":
            if hbs[idx] != UInt8(123):
                raise Error("CPS_ST_PARSE_ERR: expected metadata object")
            var depth = 1
            var mstart = idx
            idx += 1
            while idx < len(hbs) and depth > 0:
                if hbs[idx] == UInt8(123):
                    depth += 1
                elif hbs[idx] == UInt8(125):
                    depth -= 1
                idx += 1
            var meta_str = String(StringSlice(unsafe_from_utf8=hbs[mstart:idx]))
            if "nf4" in meta_str or "NF4" in meta_str or "bitsandbytes" in meta_str:
                raise Error("NF4_REQUANT_BLOCKED_EXIT_5: pre-quantized metadata blocked")
        else:
            if hbs[idx] != UInt8(123):
                raise Error("CPS_ST_PARSE_ERR: expected tensor object")
            idx += 1
            var dtype = String("")
            var r = UInt64(1)
            var c = UInt64(1)
            var db = UInt64(0)
            var de = UInt64(0)

            while idx < len(hbs):
                _skip_ws(hbs, idx)
                if hbs[idx] == UInt8(125):
                    idx += 1
                    break
                var fk = _parse_str(hbs, idx)
                _skip_ws(hbs, idx)
                idx += 1  # ':'
                if fk == "dtype":
                    dtype = _parse_str(hbs, idx)
                elif fk == "shape":
                    _skip_ws(hbs, idx)
                    idx += 1  # '['
                    var dims = List[UInt64]()
                    while idx < len(hbs):
                        _skip_ws(hbs, idx)
                        if hbs[idx] == UInt8(93):  # ']'
                            idx += 1
                            break
                        dims.append(_parse_u64(hbs, idx))
                        _skip_ws(hbs, idx)
                        if idx < len(hbs) and hbs[idx] == UInt8(44):
                            idx += 1
                    if len(dims) >= 1:
                        r = dims[0]
                    if len(dims) >= 2:
                        c = dims[1]
                elif fk == "data_offsets":
                    _skip_ws(hbs, idx)
                    idx += 1  # '['
                    db = _parse_u64(hbs, idx)
                    _skip_ws(hbs, idx)
                    idx += 1  # ','
                    de = _parse_u64(hbs, idx)
                    _skip_ws(hbs, idx)
                    idx += 1  # ']'
                _skip_ws(hbs, idx)
                if idx < len(hbs) and hbs[idx] == UInt8(44):
                    idx += 1

            if _is_nf4_contaminated(key, dtype):
                raise Error("NF4_REQUANT_BLOCKED_EXIT_5: pre-quantized tensor " + key + " blocked")
            entries.append(SafeTensorEntry(key, dtype, r, c, db, de))

        _skip_ws(hbs, idx)
        if idx < len(hbs) and hbs[idx] == UInt8(44):
            idx += 1

    return (UInt64(8) + hlen, entries^)
