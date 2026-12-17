"""Leitor minimo de TFRecord com ``tf.train.Example`` (so ``float_list``/``int64_list``).

Evita depender de TensorFlow/protobuf. Formato de cada registro:
``uint64 len | uint32 crc(len) | bytes[len] | uint32 crc(data)`` (CRC ignorado).
"""

from __future__ import annotations

import struct
from collections.abc import Iterator
from pathlib import Path

import numpy as np


def _varint(buf: bytes, i: int) -> tuple[int, int]:
    shift = 0
    out = 0
    while True:
        b = buf[i]
        i += 1
        out |= (b & 0x7F) << shift
        if not b & 0x80:
            return out, i
        shift += 7


def _fields(buf: bytes) -> Iterator[tuple[int, int, object]]:
    """Itera (campo, tipo, valor) de uma mensagem protobuf."""
    i, n = 0, len(buf)
    while i < n:
        key, i = _varint(buf, i)
        fno, wt = key >> 3, key & 7
        if wt == 0:
            v, i = _varint(buf, i)
        elif wt == 1:
            v = buf[i : i + 8]
            i += 8
        elif wt == 2:
            ln, i = _varint(buf, i)
            v = buf[i : i + ln]
            i += ln
        elif wt == 5:
            v = buf[i : i + 4]
            i += 4
        else:
            raise ValueError(f"wire type {wt} nao suportado")
        yield fno, wt, v


def _feature(buf: bytes) -> np.ndarray:
    for fno, _, v in _fields(buf):
        if fno == 2:  # FloatList
            vals = []
            for f2, _, v2 in _fields(v):
                if f2 == 1:
                    vals.append(np.frombuffer(v2, dtype="<f4"))  # packed ou fixed32
            return np.concatenate(vals) if vals else np.zeros(0, np.float32)
        if fno == 3:  # Int64List
            vals = []
            for f2, wt2, v2 in _fields(v):
                if f2 == 1 and wt2 == 0:
                    vals.append(v2)
                elif f2 == 1 and wt2 == 2:
                    j = 0
                    while j < len(v2):
                        x, j = _varint(v2, j)
                        vals.append(x)
            return np.asarray(vals, dtype=np.int64)
    return np.zeros(0, np.float32)


def parse_example(buf: bytes) -> dict[str, np.ndarray]:
    out: dict[str, np.ndarray] = {}
    for fno, _, features in _fields(buf):
        if fno != 1:
            continue
        for f2, _, entry in _fields(features):
            if f2 != 1:
                continue
            key = None
            val = None
            for f3, _, v3 in _fields(entry):
                if f3 == 1:
                    key = bytes(v3).decode()
                elif f3 == 2:
                    val = _feature(v3)
            if key is not None and val is not None:
                out[key] = val
    return out


def read_tfrecord(path: str | Path) -> Iterator[dict[str, np.ndarray]]:
    data = Path(path).read_bytes()
    i, n = 0, len(data)
    while i < n:
        (ln,) = struct.unpack_from("<Q", data, i)
        i += 12
        yield parse_example(data[i : i + ln])
        i += ln + 4
