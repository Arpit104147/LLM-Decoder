"""GGUF compatibility for large vocabularies and newer GGML blocks.

Keep the upstream reader's version, alignment and scalar checks. Avoid making a
memory map object per vocabulary item and support the Q2_0 type on gguf 0.19.
Block definitions follow ggml-org/llama.cpp's ggml-common.h and ggml-quants.c.
"""
from array import array
from enum import IntEnum
import math
import struct

import numpy as np
from gguf import GGMLQuantizationType as QT, GGUFValueType as VT
from gguf.constants import GGML_QUANT_SIZES
from gguf.gguf_reader import GGUFReader as _Reader, ReaderField, ReaderTensor
from gguf.quants import IQ4_NL, NVFP4, dequantize as _dequantize


class _AddedType(IntEnum):
    Q2_0 = 42


Q2_0 = getattr(QT, "Q2_0", _AddedType.Q2_0)
# gguf's writer derives the tensor shape from the byte shape via this registry.
# Adding only a missing size also supports callers using GGUFWriter directly.
GGML_QUANT_SIZES.setdefault(Q2_0, (64, 18))


def quant_type(name):
    return Q2_0 if name == "Q2_0" else QT[name]


class _ArrayParts:
    """ReaderField.parts sequence backed by a single view and optional string offsets."""

    def __init__(self, header, values, offsets=None):
        self.header, self.values, self.offsets = header, values, offsets

    def __len__(self):
        count = len(self.values) if self.offsets is None else len(self.offsets) - 1
        return len(self.header) + count

    def __getitem__(self, i):
        if i < 0:
            i += len(self)
        if not 0 <= i < len(self):
            raise IndexError(i)
        if i < len(self.header):
            return self.header[i]
        i -= len(self.header)
        if self.offsets is None:
            return self.values[i:i + 1]
        return self.values[self.offsets[i] + 8:self.offsets[i + 1]]


class GGUFReader(_Reader):
    """Read standard and split-model parts without loading the tensor data."""

    def _build_fields(self, offs, count):
        # gguf 0.19 represents each token with two small numpy memmaps. For
        # large vocabularies store only byte offsets and expose parts on demand.
        for _ in range(count):
            length, key = self._get_str(offs)
            pos = offs + 8 + key.nbytes
            kind = self._get(pos, np.uint32)
            if kind[0] != VT.ARRAY:
                offs = super()._build_fields(offs, 1)
                continue
            sub, size = self._get(pos + 4, np.uint32), self._get(pos + 8, np.uint64)
            ty, n = VT(sub[0]), int(size[0])
            if n < 1024 or ty == VT.ARRAY:
                offs = super()._build_fields(offs, 1)
                continue
            name = bytes(key).decode("utf-8")
            header = [length, key, kind, sub, size]
            pos += 16
            if ty == VT.STRING:
                buf = memoryview(self.data)
                read_len = struct.Struct(">Q" if self.endianess.name == "BIG" else "<Q").unpack_from
                offsets = array("Q", [pos])
                for _ in range(n):
                    if pos + 8 > len(buf):
                        raise ValueError(f"Truncated string array in GGUF metadata {name!r}")
                    pos += 8 + read_len(buf, pos)[0]
                    if pos > len(buf):
                        raise ValueError(f"Truncated string in GGUF metadata {name!r}")
                    offsets.append(pos)
                parts = _ArrayParts(header, buf, offsets)
            else:
                values = self._get(pos, self.gguf_scalar_to_np[ty], n)
                if len(values) != n:
                    raise ValueError(f"Truncated numeric array in GGUF metadata {name!r}")
                parts = _ArrayParts(header, values)
                pos += values.nbytes
            self._push_field(ReaderField(offs, name, parts, range(len(header), len(parts)), [VT.ARRAY, ty]),
                             skip_sum=True)
            offs = pos
        return offs

    def _build_tensors(self, start_offs, fields):
        # Let gguf handle all standard tensors. Preserve original ordering and
        # the duplicate-name check even if a file mixes standard and new types.
        known, extra, seen = [], {}, set()
        for field in fields:
            if field.name in seen:
                raise ValueError(f"Duplicate GGUF tensor {field.name!r}")
            seen.add(field.name)
            _, _, _, dims, raw, relative = field.parts
            code = int(raw[0])
            if code != Q2_0 or hasattr(QT, "Q2_0"):
                if code not in GGML_QUANT_SIZES:
                    raise ValueError(f"{field.name}: unsupported GGML tensor type {code}. "
                                     "Update the gguf package before opening this model.")
                known.append(field)
                continue
            shape = tuple(reversed(dims.tolist()))
            if not shape or shape[-1] % 64:
                raise ValueError(f"{field.name}: Q2_0 rows must be a multiple of 64 weights")
            count = math.prod(shape)
            nbytes = count // 64 * 18
            offset = int(start_offs) + int(relative[0])
            if offset + nbytes > self.data.nbytes:
                raise ValueError(f"{field.name}: truncated Q2_0 data")
            data = self._get(offset, np.uint8, nbytes).reshape(*shape[:-1], shape[-1] // 64 * 18)
            extra[field.name] = ReaderTensor(field.name, Q2_0, dims, count, nbytes, offset, data, field)
        super()._build_tensors(start_offs, known)
        if extra:
            extra.update((t.name, t) for t in self.tensors)
            self.tensors = [extra[f.name] for f in fields]


def binary_codes(payload, qt):
    """Unpack row-major Q1_0 signs or Q2_0 codes to signed multipliers."""
    if qt == QT.Q1_0:
        return np.unpackbits(payload, axis=-1, bitorder="little").astype(np.int8) * 2 - 1
    shifts = np.array([0, 2, 4, 6], dtype=np.uint8)
    codes = (payload[..., None] >> shifts) & 3
    return codes.reshape(*payload.shape[:-1], -1).astype(np.int8) - 1


def dequantize(data, qt):
    if qt in (QT.Q1_0, Q2_0):
        blocks = data.reshape(-1, 18)
        scales = blocks[:, :2].view("<f2").astype(np.float32)
        return (binary_codes(blocks[:, 2:], qt) * scales).reshape(*data.shape[:-1], -1)
    try:
        return _dequantize(data, qt)
    except NotImplementedError as ex:
        raise ValueError(f"Can't decode {qt.name} tensor blocks with this version of gguf") from ex


def _pack_codes(codes):
    half = codes.shape[-1] // 2
    return codes[..., :half] | (codes[..., half:] << 4)


def _closest(x, centers):
    return np.searchsorted((centers[:-1] + centers[1:]) * 0.5, x).astype(np.uint8)


def encode_blocks(values, qt):
    """Encode touched blocks only. Untouched bytes bypass this function."""
    if not np.isfinite(values).all():
        raise ValueError(f"Cannot store a non-finite value as {qt.name}")
    n = len(values)
    if qt == QT.NVFP4:
        x = values.reshape(n, 4, 16)
        # UE4M3 scales multiply the doubled E2M1 codebook used by GGML.
        table = NVFP4.ue4m3_to_fp32(np.arange(127, dtype=np.uint8))
        scale = _closest(np.abs(x).max(axis=2) / 12, table)
        d = table[scale, None]
        codes = _closest(np.abs(x) / np.where(d > 0, d, 1), np.asarray(NVFP4.kvalues[:8]))
        codes |= (x < 0).astype(np.uint8) << 3
        return np.concatenate([scale, _pack_codes(codes).reshape(n, 32)], axis=1)
    if qt == QT.Q1_0:
        d = np.abs(values).mean(axis=1, keepdims=True)
        packed = np.packbits(values >= 0, axis=1, bitorder="little")
    else:
        peaks = np.take_along_axis(values, np.abs(values).argmax(axis=1, keepdims=True), axis=1)
        if qt == Q2_0:
            d = peaks / 2
            # Fit the scale to the selected levels to reduce rounding error.
            for _ in range(3):
                levels = np.clip(np.rint(values / np.where(d != 0, d, 1)), -1, 2)
                d = (values * levels).sum(1, keepdims=True) / np.maximum((levels ** 2).sum(1, keepdims=True), 1)
            codes = (levels + 1).astype(np.uint8).reshape(n, 16, 4)
            packed = np.bitwise_or.reduce(codes << np.array([0, 2, 4, 6], np.uint8), axis=-1)
        elif qt == QT.IQ4_NL:
            d = peaks / -127
            codes = _closest(values / np.where(d != 0, d, 1), np.asarray(IQ4_NL.kvalues))
            packed = _pack_codes(codes)
        else:
            raise ValueError(f"Unsupported block encoder {qt.name}")
    if not np.isfinite(d).all() or (np.abs(d) > np.finfo(np.float16).max).any():
        raise ValueError(f"Scale overflows {qt.name}. Use exact F32 export instead.")
    return np.concatenate([d.astype("<f2").view(np.uint8), packed], axis=1)
