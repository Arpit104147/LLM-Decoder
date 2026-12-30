"""GGUF compatibility for large vocabularies and newer GGML blocks.

Keep the upstream reader's version, alignment and scalar checks. Avoid making a
memory map object per vocabulary item and support the Q2_0 type on gguf 0.19.
Block definitions follow ggml-org/llama.cpp's ggml-common.h and ggml-quants.c.
"""
from array import array
from bisect import bisect_right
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
    F8_E4M3 = 43
    PTQ1_0 = 143


class _OpaqueType(int):
    @property
    def name(self):
        return f"GGML_TYPE_{int(self)}"


Q2_0 = getattr(QT, "Q2_0", _AddedType.Q2_0)
F8_E4M3 = getattr(QT, "F8_E4M3", _AddedType.F8_E4M3)
PTQ1_0 = getattr(QT, "PTQ1_0", _AddedType.PTQ1_0)
_NEW_TYPES = {Q2_0: (64, 18), F8_E4M3: (1, 1), PTQ1_0: (128, 28)}
# gguf's writer derives the tensor shape from the byte shape via this registry.
for _qt, _size in _NEW_TYPES.items():
    GGML_QUANT_SIZES.setdefault(_qt, _size)


def quant_type(name):
    return next((q for q in _NEW_TYPES if q.name == name), None) or QT[name]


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

    def __init__(self, path, mode="r", *, allow_opaque=False):
        self.allow_opaque = allow_opaque
        super().__init__(path, mode)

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
        ends = sorted({int(start_offs) + int(f.parts[-1][0]) for f in fields} | {self.data.nbytes})
        for field in fields:
            if field.name in seen:
                raise ValueError(f"Duplicate GGUF tensor {field.name!r}")
            seen.add(field.name)
            _, _, _, dims, raw, relative = field.parts
            code = int(raw[0])
            qt = next((q for q in _NEW_TYPES if q == code and not hasattr(QT, q.name)), None)
            if qt is None:
                if code not in GGML_QUANT_SIZES:
                    if not self.allow_opaque:
                        raise ValueError(f"{field.name}: unsupported GGML tensor type {code}. "
                                         "Study can inventory the tensor and export the original file bytes.")
                    offset = int(start_offs) + int(relative[0])
                    if offset >= self.data.nbytes or not len(dims) or any(int(n) <= 0 for n in dims):
                        raise ValueError(f"{field.name}: invalid tensor bounds or dimensions")
                    length = ends[bisect_right(ends, offset)] - offset
                    data = self._get(offset, np.uint8, length)
                    extra[field.name] = ReaderTensor(field.name, _OpaqueType(code), dims, math.prod(dims.tolist()),
                                                     length, offset, data, field)
                    continue
                known.append(field)
                continue
            shape = tuple(reversed(dims.tolist()))
            block, size = _NEW_TYPES[qt]
            if not shape or shape[-1] % block:
                raise ValueError(f"{field.name}: {qt.name} rows must be a multiple of {block} weights")
            count = math.prod(shape)
            nbytes = count // block * size
            offset = int(start_offs) + int(relative[0])
            if offset + nbytes > self.data.nbytes:
                raise ValueError(f"{field.name}: truncated {qt.name} data")
            data = self._get(offset, np.uint8, nbytes).reshape(*shape[:-1], shape[-1] // block * size)
            extra[field.name] = ReaderTensor(field.name, qt, dims, count, nbytes, offset, data, field)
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
    if qt == F8_E4M3:
        codes = data & 127
        values = _f8_values(codes)
        return np.where(data & 128, -values, values)
    if qt == PTQ1_0:
        blocks = data.reshape(-1, 28)
        scale = np.ascontiguousarray(blocks[:, 26:]).view("<f2").astype(np.float32)
        parts = [_unpack_trits(blocks[:, start:stop], digits) for start, stop, digits in
                 ((0, 16, 5), (16, 24, 5), (24, 26, 4))]
        return ((np.concatenate(parts, axis=1) - 1) * scale).reshape(*data.shape[:-1], -1)
    try:
        return _dequantize(data, qt)
    except NotImplementedError as ex:
        raise ValueError(f"Can't decode {qt.name} tensor blocks with this version of gguf") from ex


def _pack_codes(codes):
    half = codes.shape[-1] // 2
    return codes[..., :half] | (codes[..., half:] << 4)


def _closest(x, centers):
    return np.searchsorted((centers[:-1] + centers[1:]) * 0.5, x).astype(np.uint8)


def _f8_values(codes):
    """OCP E4M3, including subnormals and the reserved NaN code."""
    exponent = (codes >> 3).astype(np.int16)
    fraction = (codes & 7).astype(np.float32)
    value = np.where(exponent == 0, np.ldexp(fraction, -9),
                     np.ldexp(1 + fraction / 8, exponent - 7))
    return np.where(codes == 127, np.float32(np.nan), value)


def _unpack_trits(data, digits):
    power = (3 ** np.arange(digits, dtype=np.uint16))[:, None]
    wrapped = (data[:, None, :].astype(np.uint16) * power) & 255
    return ((wrapped * 3) >> 8).reshape(len(data), -1).astype(np.float32)


def encode_blocks(values, qt):
    """Encode touched blocks only. Untouched bytes bypass this function."""
    if not np.isfinite(values).all():
        raise ValueError(f"Cannot store a non-finite value as {qt.name}")
    n = len(values)
    if qt == F8_E4M3:
        table = _f8_values(np.arange(127, dtype=np.uint8))
        a = np.abs(values)
        hi = np.clip(np.searchsorted(table, a), 0, len(table) - 1)
        lo = np.maximum(hi - 1, 0)
        left, right = a - table[lo], table[hi] - a
        use_hi = (right < left) | ((right == left) & ((hi & 1) == 0))
        return np.where(use_hi, hi, lo).astype(np.uint8) | (np.signbit(values).astype(np.uint8) << 7)
    if qt == PTQ1_0:
        peak = np.max(np.abs(values), axis=1, keepdims=True)
        norm = np.divide(values, peak, out=np.zeros_like(values), where=peak != 0)
        trits = (np.sign(norm) * np.floor(np.abs(norm) + 0.5) + 1).astype(np.uint16)
        parts = []
        for start, count, digits in ((0, 16, 5), (80, 8, 5), (120, 2, 4)):
            group = trits[:, start:start + count * digits].reshape(n, digits, count)
            power = (3 ** np.arange(4, 4 - digits, -1, dtype=np.uint16))[None, :, None]
            packed = np.sum(group * power, axis=1).astype(np.uint16)
            parts.append(((packed * 256 + 242) // 243).astype(np.uint8))
        return np.concatenate([*parts, peak.astype("<f2").view(np.uint8)], axis=1)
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
