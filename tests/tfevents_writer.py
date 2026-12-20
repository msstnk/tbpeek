"""Minimal real TFRecord + TensorBoard Event protobuf writer for tests."""

from __future__ import annotations

import struct
from pathlib import Path

from app.tfevents import masked_crc32c


def _encode_varint(val: int) -> bytes:
    if val < 0:
        val += 1 << 64
    out = bytearray()
    while True:
        b = val & 0x7F
        val >>= 7
        if val:
            out.append(b | 0x80)
        else:
            out.append(b)
            break
    return bytes(out)


def _encode_key(field_num: int, wire_type: int) -> bytes:
    return _encode_varint((field_num << 3) | wire_type)


def _encode_len_delim(field_num: int, payload: bytes) -> bytes:
    return _encode_key(field_num, 2) + _encode_varint(len(payload)) + payload


def encode_tfrecord(payload: bytes) -> bytes:
    length_bytes = struct.pack("<Q", len(payload))
    length_crc = struct.pack("<I", masked_crc32c(length_bytes))
    payload_crc = struct.pack("<I", masked_crc32c(payload))
    return length_bytes + length_crc + payload + payload_crc


def encode_scalar_event(
    tag: str,
    step: int,
    value: float,
    wall_time: float,
    *,
    as_tf2_tensor: bool = False,
) -> bytes:
    """Build a valid serialized Event protobuf containing one scalar Summary.Value."""
    val_msg = bytearray()
    val_msg.extend(_encode_len_delim(1, tag.encode("utf-8")))
    if as_tf2_tensor:
        # TensorProto: field 1 dtype=1 (DT_FLOAT), field 4 tensor_content=<f
        tensor_msg = bytearray()
        tensor_msg.extend(_encode_key(1, 0) + _encode_varint(1))
        tensor_msg.extend(_encode_len_delim(4, struct.pack("<f", value)))
        val_msg.extend(_encode_len_delim(8, bytes(tensor_msg)))
    else:
        val_msg.extend(_encode_key(2, 5) + struct.pack("<f", value))

    summary_msg = _encode_len_delim(1, bytes(val_msg))

    event_msg = bytearray()
    event_msg.extend(_encode_key(1, 1) + struct.pack("<d", wall_time))
    event_msg.extend(_encode_key(2, 0) + _encode_varint(step))
    event_msg.extend(_encode_len_delim(5, summary_msg))
    return bytes(event_msg)


def encode_histogram_event(tag: str, step: int, wall_time: float) -> bytes:
    """Build an Event protobuf containing a non-scalar histogram summary (field 5)."""
    val_msg = bytearray()
    val_msg.extend(_encode_len_delim(1, tag.encode("utf-8")))
    val_msg.extend(_encode_len_delim(5, b"\x00\x01\x02"))  # dummy HistogramProto
    summary_msg = _encode_len_delim(1, bytes(val_msg))

    event_msg = bytearray()
    event_msg.extend(_encode_key(1, 1) + struct.pack("<d", wall_time))
    event_msg.extend(_encode_key(2, 0) + _encode_varint(step))
    event_msg.extend(_encode_len_delim(5, summary_msg))
    return bytes(event_msg)


def write_scalar_records(
    file_path: Path,
    records: list[tuple[str, int, float, float]],
    *,
    mode: str = "wb",
    as_tf2_tensor: bool = False,
) -> None:
    file_path.parent.mkdir(parents=True, exist_ok=True)
    with file_path.open(mode) as fh:
        for tag, step, val, wt in records:
            payload = encode_scalar_event(
                tag, step, val, wt, as_tf2_tensor=as_tf2_tensor
            )
            fh.write(encode_tfrecord(payload))
