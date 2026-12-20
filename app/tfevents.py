"""Pure-Python streaming TFRecord + TensorBoard Event scalar reader.

Implements EventAccumulator-equivalent scalar extraction without requiring
TensorFlow. Supports:
- TF1 / PyTorch SummaryWriter (`simple_value`, field 2)
- TF2 `tf.summary.scalar` (`tensor` 0-D numeric TensorProto, field 8)
- CRC32C record validation
- Incremental byte-offset reading for growing files
- Graceful skipping of incomplete/truncated trailing records (retried on next poll)
"""

from __future__ import annotations

import math
import struct
from dataclasses import dataclass
from pathlib import Path
from typing import BinaryIO

# Precomputed CRC32C (Castagnoli) lookup table
_CRC32C_POLY = 0x82F63B78
_CRC32C_TABLE: tuple[int, ...] = tuple(
    (
        lambda c: [
            c := ((c >> 1) ^ _CRC32C_POLY) if (c & 1) else (c >> 1)
            for _ in range(8)
        ][-1]
    )(i)
    for i in range(256)
)


def crc32c(data: bytes | memoryview) -> int:
    """Compute CRC32C (Castagnoli) checksum."""
    crc = 0xFFFFFFFF
    table = _CRC32C_TABLE
    for b in data:
        crc = table[(crc ^ b) & 0xFF] ^ (crc >> 8)
    return crc ^ 0xFFFFFFFF


def mask_crc32c(crc: int) -> int:
    """Apply TensorFlow's TFRecord CRC32C mask."""
    return (((crc >> 15) | ((crc << 17) & 0xFFFFFFFF)) + 0xA282EAD8) & 0xFFFFFFFF


def masked_crc32c(data: bytes | memoryview) -> int:
    """Compute masked CRC32C for TFRecord header/payload verification."""
    return mask_crc32c(crc32c(data))


@dataclass(slots=True, frozen=True)
class ScalarRecord:
    """Single scalar observation extracted from an event file."""

    tag: str
    step: int
    value: float
    wall_time: float
    seq_index: int


# Protobuf wire-type constants
_WIRE_VARINT = 0
_WIRE_FIXED64 = 1
_WIRE_LEN = 2
_WIRE_FIXED32 = 5

# TensorFlow DataType enum values for numeric scalars
_DT_FLOAT = 1
_DT_DOUBLE = 2
_DT_INT32 = 3
_DT_UINT8 = 4
_DT_INT16 = 5
_DT_INT8 = 6
_DT_INT64 = 9
_DT_UINT16 = 17
_DT_HALF = 19
_DT_UINT32 = 22
_DT_UINT64 = 23

_NUMERIC_DTYPES = frozenset(
    {
        _DT_FLOAT,
        _DT_DOUBLE,
        _DT_INT32,
        _DT_UINT8,
        _DT_INT16,
        _DT_INT8,
        _DT_INT64,
        _DT_UINT16,
        _DT_HALF,
        _DT_UINT32,
        _DT_UINT64,
    }
)


def _read_varint(buf: memoryview, pos: int, end: int) -> tuple[int, int]:
    result = 0
    shift = 0
    while pos < end:
        b = buf[pos]
        pos += 1
        result |= (b & 0x7F) << shift
        if not (b & 0x80):
            return result, pos
        shift += 7
        if shift > 70:
            raise ValueError("Malformed varint")
    raise ValueError("Truncated varint")


def _to_signed_int64(val: int) -> int:
    if val >= (1 << 63):
        return val - (1 << 64)
    return val


def _skip_field(buf: memoryview, pos: int, end: int, wire_type: int) -> int:
    if wire_type == _WIRE_VARINT:
        _, pos = _read_varint(buf, pos, end)
        return pos
    if wire_type == _WIRE_FIXED64:
        if pos + 8 > end:
            raise ValueError("Truncated fixed64")
        return pos + 8
    if wire_type == _WIRE_LEN:
        length, pos = _read_varint(buf, pos, end)
        if pos + length > end:
            raise ValueError("Truncated length-delimited field")
        return pos + length
    if wire_type == _WIRE_FIXED32:
        if pos + 4 > end:
            raise ValueError("Truncated fixed32")
        return pos + 4
    raise ValueError(f"Unsupported wire type: {wire_type}")


def _parse_tensor_shape_is_scalar(buf: memoryview, pos: int, end: int) -> bool:
    """Return True if TensorShapeProto represents a 0-D or 1-element scalar."""
    total_elems = 1
    while pos < end:
        key, pos = _read_varint(buf, pos, end)
        field_num = key >> 3
        wire_type = key & 0x07
        if field_num == 2 and wire_type == _WIRE_LEN:
            # Dim message: field 1 = size (int64)
            length, pos = _read_varint(buf, pos, end)
            dim_end = pos + length
            if dim_end > end:
                return False
            dim_size = 0
            p = pos
            while p < dim_end:
                dk, p = _read_varint(buf, p, dim_end)
                df = dk >> 3
                dw = dk & 0x07
                if df == 1 and dw == _WIRE_VARINT:
                    raw_size, p = _read_varint(buf, p, dim_end)
                    dim_size = _to_signed_int64(raw_size)
                else:
                    p = _skip_field(buf, p, dim_end, dw)
            total_elems *= max(dim_size, 0)
            pos = dim_end
        else:
            pos = _skip_field(buf, pos, end, wire_type)
    return total_elems == 1


def _parse_scalar_tensor(buf: memoryview, pos: int, end: int) -> float | None:
    """Parse a TensorProto and return a float if it is a 0-D/1-element numeric scalar."""
    dtype = 0
    is_scalar_shape = True
    tensor_content: memoryview | None = None
    float_val: float | None = None
    double_val: float | None = None
    int_val: int | None = None
    int64_val: int | None = None

    while pos < end:
        key, pos = _read_varint(buf, pos, end)
        field_num = key >> 3
        wire_type = key & 0x07

        if field_num == 1 and wire_type == _WIRE_VARINT:
            dtype, pos = _read_varint(buf, pos, end)
        elif field_num == 2 and wire_type == _WIRE_LEN:
            length, pos = _read_varint(buf, pos, end)
            shape_end = pos + length
            if shape_end > end:
                return None
            is_scalar_shape = _parse_tensor_shape_is_scalar(buf, pos, shape_end)
            pos = shape_end
        elif field_num == 4 and wire_type == _WIRE_LEN:
            length, pos = _read_varint(buf, pos, end)
            if pos + length > end:
                return None
            tensor_content = buf[pos : pos + length]
            pos += length
        elif field_num == 5:
            if wire_type == _WIRE_FIXED32 and pos + 4 <= end:
                (float_val,) = struct.unpack_from("<f", buf, pos)
                pos += 4
            elif wire_type == _WIRE_LEN:
                length, pos = _read_varint(buf, pos, end)
                if length == 4 and pos + 4 <= end:
                    (float_val,) = struct.unpack_from("<f", buf, pos)
                pos += length
            else:
                pos = _skip_field(buf, pos, end, wire_type)
        elif field_num == 6:
            if wire_type == _WIRE_FIXED64 and pos + 8 <= end:
                (double_val,) = struct.unpack_from("<d", buf, pos)
                pos += 8
            elif wire_type == _WIRE_LEN:
                length, pos = _read_varint(buf, pos, end)
                if length == 8 and pos + 8 <= end:
                    (double_val,) = struct.unpack_from("<d", buf, pos)
                pos += length
            else:
                pos = _skip_field(buf, pos, end, wire_type)
        elif field_num == 7:
            if wire_type == _WIRE_VARINT:
                raw, pos = _read_varint(buf, pos, end)
                int_val = _to_signed_int64(raw)
            elif wire_type == _WIRE_LEN:
                length, pos = _read_varint(buf, pos, end)
                p_end = pos + length
                if pos < p_end <= end:
                    raw, _ = _read_varint(buf, pos, p_end)
                    int_val = _to_signed_int64(raw)
                pos = p_end
            else:
                pos = _skip_field(buf, pos, end, wire_type)
        elif field_num == 10:
            if wire_type == _WIRE_VARINT:
                raw, pos = _read_varint(buf, pos, end)
                int64_val = _to_signed_int64(raw)
            elif wire_type == _WIRE_LEN:
                length, pos = _read_varint(buf, pos, end)
                p_end = pos + length
                if pos < p_end <= end:
                    raw, _ = _read_varint(buf, pos, p_end)
                    int64_val = _to_signed_int64(raw)
                pos = p_end
            else:
                pos = _skip_field(buf, pos, end, wire_type)
        else:
            pos = _skip_field(buf, pos, end, wire_type)

    if not is_scalar_shape or dtype not in _NUMERIC_DTYPES:
        return None

    if tensor_content is not None:
        n = len(tensor_content)
        if dtype == _DT_FLOAT and n == 4:
            return float(struct.unpack("<f", tensor_content)[0])
        if dtype == _DT_DOUBLE and n == 8:
            return float(struct.unpack("<d", tensor_content)[0])
        if dtype == _DT_INT32 and n == 4:
            return float(struct.unpack("<i", tensor_content)[0])
        if dtype == _DT_INT64 and n == 8:
            return float(struct.unpack("<q", tensor_content)[0])
        if dtype == _DT_HALF and n == 2:
            return float(struct.unpack("<e", tensor_content)[0])
        if dtype == _DT_UINT8 and n == 1:
            return float(struct.unpack("<B", tensor_content)[0])
        if dtype == _DT_INT8 and n == 1:
            return float(struct.unpack("<b", tensor_content)[0])
        if dtype == _DT_INT16 and n == 2:
            return float(struct.unpack("<h", tensor_content)[0])
        if dtype == _DT_UINT16 and n == 2:
            return float(struct.unpack("<H", tensor_content)[0])
        if dtype == _DT_UINT32 and n == 4:
            return float(struct.unpack("<I", tensor_content)[0])
        if dtype == _DT_UINT64 and n == 8:
            return float(struct.unpack("<Q", tensor_content)[0])
        return None

    if float_val is not None:
        return float(float_val)
    if double_val is not None:
        return float(double_val)
    if int_val is not None:
        return float(int_val)
    if int64_val is not None:
        return float(int64_val)
    return None


def _parse_summary_value(buf: memoryview, pos: int, end: int) -> tuple[str, float] | None:
    """Parse a Summary.Value message, returning (tag, scalar_value) or None."""
    tag: str | None = None
    simple_value: float | None = None
    tensor_value: float | None = None
    has_non_scalar = False

    while pos < end:
        key, pos = _read_varint(buf, pos, end)
        field_num = key >> 3
        wire_type = key & 0x07

        if field_num == 1 and wire_type == _WIRE_LEN:
            length, pos = _read_varint(buf, pos, end)
            if pos + length > end:
                return None
            tag = bytes(buf[pos : pos + length]).decode("utf-8", errors="replace")
            pos += length
        elif field_num == 2 and wire_type == _WIRE_FIXED32:
            if pos + 4 > end:
                return None
            (simple_value,) = struct.unpack_from("<f", buf, pos)
            pos += 4
        elif field_num == 8 and wire_type == _WIRE_LEN:
            length, pos = _read_varint(buf, pos, end)
            t_end = pos + length
            if t_end > end:
                return None
            tensor_value = _parse_scalar_tensor(buf, pos, t_end)
            pos = t_end
        elif field_num in (4, 5, 6):
            # image (4), histo (5), audio (6) -> explicitly out of scope
            has_non_scalar = True
            pos = _skip_field(buf, pos, end, wire_type)
        else:
            pos = _skip_field(buf, pos, end, wire_type)

    if tag is None or has_non_scalar:
        return None

    val = simple_value if simple_value is not None else tensor_value
    if val is None or not math.isfinite(val):
        return None
    return tag, float(val)


def parse_event_scalars(
    payload: bytes,
    start_seq_index: int,
) -> list[ScalarRecord]:
    """Parse a serialized Event protobuf payload and extract all scalar records."""
    buf = memoryview(payload)
    pos = 0
    end = len(buf)
    wall_time = 0.0
    step = 0
    summary_slices: list[tuple[int, int]] = []

    try:
        while pos < end:
            key, pos = _read_varint(buf, pos, end)
            field_num = key >> 3
            wire_type = key & 0x07

            if field_num == 1 and wire_type == _WIRE_FIXED64:
                if pos + 8 > end:
                    return []
                (wall_time,) = struct.unpack_from("<d", buf, pos)
                pos += 8
            elif field_num == 2 and wire_type == _WIRE_VARINT:
                raw_step, pos = _read_varint(buf, pos, end)
                step = _to_signed_int64(raw_step)
            elif field_num == 5 and wire_type == _WIRE_LEN:
                length, pos = _read_varint(buf, pos, end)
                s_end = pos + length
                if s_end > end:
                    return []
                summary_slices.append((pos, s_end))
                pos = s_end
            else:
                pos = _skip_field(buf, pos, end, wire_type)
    except ValueError:
        return []

    if not summary_slices or not math.isfinite(wall_time):
        return []

    records: list[ScalarRecord] = []
    seq = start_seq_index
    for s_start, s_end in summary_slices:
        p = s_start
        try:
            while p < s_end:
                key, p = _read_varint(buf, p, s_end)
                field_num = key >> 3
                wire_type = key & 0x07
                if field_num == 1 and wire_type == _WIRE_LEN:
                    length, p = _read_varint(buf, p, s_end)
                    v_end = p + length
                    if v_end > s_end:
                        break
                    parsed = _parse_summary_value(buf, p, v_end)
                    if parsed is not None:
                        tag, value = parsed
                        records.append(
                            ScalarRecord(
                                tag=tag,
                                step=step,
                                value=value,
                                wall_time=wall_time,
                                seq_index=seq,
                            )
                        )
                        seq += 1
                    p = v_end
                else:
                    p = _skip_field(buf, p, s_end, wire_type)
        except ValueError:
            continue

    return records


def read_event_file_incremental(
    file_path: Path,
    offset: int = 0,
    start_seq_index: int = 0,
    verify_crc: bool = True,
) -> tuple[list[ScalarRecord], int, int]:
    """Read complete TFRecord scalar events starting at `offset`.

    Returns:
        (records, new_offset, next_seq_index)

    Incomplete trailing records (e.g., mid-write by an active training process)
    are silently skipped and `new_offset` stops at the last complete record so
    the next poll can retry once the write finishes.
    """
    records: list[ScalarRecord] = []
    seq = start_seq_index
    current_offset = offset

    try:
        with file_path.open("rb") as fh:
            records, current_offset, seq = _read_stream(
                fh, offset, start_seq_index, verify_crc
            )
    except OSError:
        # File may be temporarily unavailable or rotated; keep previous offset.
        return [], offset, start_seq_index

    return records, current_offset, seq


def _read_stream(
    fh: BinaryIO,
    offset: int,
    start_seq_index: int,
    verify_crc: bool,
) -> tuple[list[ScalarRecord], int, int]:
    fh.seek(offset)
    records: list[ScalarRecord] = []
    seq = start_seq_index
    current_offset = offset

    while True:
        header = fh.read(12)
        if len(header) < 12:
            # EOF or incomplete header at tail -> retry on next poll
            break

        length, length_crc = struct.unpack("<QI", header)
        if verify_crc and masked_crc32c(header[:8]) != length_crc:
            # Corrupted or mid-write header -> stop safely at current_offset
            break

        # Guard against unreasonable corrupt lengths (> 512 MB single record)
        if length > 512 * 1024 * 1024:
            break

        payload = fh.read(length)
        if len(payload) < length:
            # Incomplete payload at tail -> retry on next poll
            break

        footer = fh.read(4)
        if len(footer) < 4:
            # Incomplete footer at tail -> retry on next poll
            break

        (payload_crc,) = struct.unpack("<I", footer)
        if verify_crc and masked_crc32c(payload) != payload_crc:
            # Incomplete/corrupted payload at tail -> retry on next poll
            break

        current_offset += 12 + length + 4
        extracted = parse_event_scalars(payload, seq)
        if extracted:
            records.extend(extracted)
            seq += len(extracted)

    return records, current_offset, seq
