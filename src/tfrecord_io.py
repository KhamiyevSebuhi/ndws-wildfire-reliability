"""Minimal TFRecord reader/writer for tf.train.Example, without TensorFlow.

TFRecord file layout, repeated for each record:
    uint64 length | uint32 masked_crc(length) | bytes data[length] | uint32 masked_crc(data)
`data` is a serialized tf.train.Example protobuf:
    Example  { Features features = 1; }
    Features { map<string, Feature> feature = 1; }
    Feature  { oneof { BytesList bytes_list = 1; FloatList float_list = 2; Int64List int64_list = 3; } }
    FloatList { repeated float value = 1 [packed]; }
    Int64List { repeated int64 value = 1 [packed]; }

We only need FloatList / Int64List features, which is all NDWS contains.
CRCs are not verified (files come from a trusted source; a broken record
fails the shape check in prepare_data instead).
"""

import gzip
import struct

import numpy as np


def _open(path):
    with open(path, "rb") as f:
        magic = f.read(2)
    return gzip.open(path, "rb") if magic == b"\x1f\x8b" else open(path, "rb")


def iter_records(path):
    """Yield the raw bytes of every record in a TFRecord file."""
    with _open(path) as f:
        while True:
            header = f.read(12)
            if not header:
                return
            if len(header) < 12:
                raise ValueError(f"{path}: truncated record header")
            (length,) = struct.unpack("<Q", header[:8])
            data = f.read(length)
            if len(data) < length:
                raise ValueError(f"{path}: truncated record body")
            f.read(4)  # data crc
            yield data


def count_records(path):
    return sum(1 for _ in iter_records(path))


# ---------------------------------------------------------------- protobuf --

def _varint(buf, pos):
    result, shift = 0, 0
    while True:
        b = buf[pos]
        pos += 1
        result |= (b & 0x7F) << shift
        if not b & 0x80:
            return result, pos
        shift += 7


def _fields(buf):
    """Yield (field_number, wire_type, value) for a protobuf message.
    value is bytes for wire type 2, int for 0, raw 4/8 bytes for 5/1."""
    pos, n = 0, len(buf)
    while pos < n:
        key, pos = _varint(buf, pos)
        field, wire = key >> 3, key & 7
        if wire == 0:
            val, pos = _varint(buf, pos)
        elif wire == 1:
            val, pos = buf[pos:pos + 8], pos + 8
        elif wire == 2:
            ln, pos = _varint(buf, pos)
            val, pos = buf[pos:pos + ln], pos + ln
        elif wire == 5:
            val, pos = buf[pos:pos + 4], pos + 4
        else:
            raise ValueError(f"unsupported protobuf wire type {wire}")
        yield field, wire, val


def _parse_float_list(buf):
    packed, single = [], []
    for field, wire, val in _fields(buf):
        if field != 1:
            continue
        if wire == 2:
            packed.append(np.frombuffer(val, dtype="<f4"))
        elif wire == 5:
            single.append(struct.unpack("<f", val)[0])
    parts = packed + ([np.array(single, dtype=np.float32)] if single else [])
    return np.concatenate(parts).astype(np.float32) if parts else np.zeros(0, np.float32)


def _parse_int64_list(buf):
    values = []
    for field, wire, val in _fields(buf):
        if field != 1:
            continue
        if wire == 2:
            pos = 0
            while pos < len(val):
                v, pos = _varint(val, pos)
                values.append(v - (1 << 64) if v >= 1 << 63 else v)
        elif wire == 0:
            values.append(val - (1 << 64) if val >= 1 << 63 else val)
    return np.array(values, dtype=np.int64)


def parse_example(data):
    """Parse a serialized tf.train.Example into {name: np.ndarray}."""
    out = {}
    for f1, _, features in _fields(data):
        if f1 != 1:
            continue
        for f2, _, entry in _fields(features):
            if f2 != 1:
                continue
            key, feature = None, b""
            for f3, _, val in _fields(entry):
                if f3 == 1:
                    key = bytes(val).decode("utf-8")
                elif f3 == 2:
                    feature = val
            for kind, _, payload in _fields(feature):
                if kind == 2:
                    out[key] = _parse_float_list(payload)
                elif kind == 3:
                    out[key] = _parse_int64_list(payload)
                # bytes_list (kind 1) is not used by NDWS
    return out


def iter_examples(path):
    for rec in iter_records(path):
        yield parse_example(rec)


# ------------------------------------------------------------ writer (tests) --

def _enc_varint(v):
    out = bytearray()
    while True:
        b = v & 0x7F
        v >>= 7
        if v:
            out.append(b | 0x80)
        else:
            out.append(b)
            return bytes(out)


def _enc_len(field, payload):
    return _enc_varint((field << 3) | 2) + _enc_varint(len(payload)) + payload


def serialize_example(features):
    """Serialize {name: float array} as tf.train.Example (packed FloatList)."""
    entries = b""
    for key, arr in features.items():
        floats = np.asarray(arr, dtype="<f4").ravel().tobytes()
        feature = _enc_len(2, _enc_len(1, floats))
        entry = _enc_len(1, key.encode("utf-8")) + _enc_len(2, feature)
        entries += _enc_len(1, entry)
    return _enc_len(1, entries)


def write_examples(path, examples):
    """Write a TFRecord file (CRC fields are zero; our reader ignores them)."""
    with open(path, "wb") as f:
        for ex in examples:
            data = serialize_example(ex)
            f.write(struct.pack("<Q", len(data)) + b"\0\0\0\0" + data + b"\0\0\0\0")
