"""Linear algebra backends of the graph engine (:mod:`wsbuilder.graph`).

The graph engine spends almost all its time in matrix-vector products. This
module gives it one interface with three implementations, all written in
this repository and using only the standard library:

* ``python``: ``sum(map(operator.mul, row, x))`` per row, the reference.
* ``native``: ``_accel_kernels.c`` (shipped with the package) compiled on
  demand with the system C compiler (``$CC``, the compiler Python was built
  with, ``cc``, ``gcc`` or ``clang``) and called through :mod:`ctypes`. The
  matrices keep their file dtype (F32, F64, F16, BF16, the ggml blocks Q8_0,
  Q4_0, Q4_1, Q5_0, Q5_1 or the K-quants Q2_K to Q6_K) and products
  accumulate in double. A matrix is one contiguous buffer, or, for a GGUF
  file run directly, the bytes of the memory-mapped file used where they are
  (no copy; a fused matrix has one part per tensor). One ctypes call
  (which releases the GIL) runs a product on a thread pool written in C: the calling thread
  and the workers take small blocks of rows from an atomic counter, so fast
  and slow cores share the work as they can, and the results do not depend
  on the number of threads. A batch of
  vectors (``matmul``: the prompt of a graph model) decodes each row once
  for all of them, with the same additions as one product per vector.
  Attention runs in C too, on the same pool. On x86-64 CPUs with AVX2 and
  F16C, built with GCC or Clang, the products use AVX2 kernels with the
  same operations in the same order, so the results are bit-identical to the
  scalar kernels;
  ``simd="none"`` (or ``$WSBUILDER_ACCEL_SIMD=none``) forces the scalar code.
  ``fast=True`` (or ``$WSBUILDER_ACCEL_FAST=1``; off by default) multiplies
  the block-quantized matrices like llama.cpp: each input vector is
  quantized to int8 per block (32 values, or 256 for the K-quants) and the
  products are integer sums scaled by the block scales. Faster, but no
  longer bit-identical to the reference (about 1e-3 relative error per
  product); still the same doubles whatever the threads or SIMD level.
  F32/F16/BF16/F64 matrices stay exact.
* ``process``: no compiler needed. Large matrices live in
  :mod:`multiprocessing.shared_memory` and a pool of processes computes row
  ranges with the Python reference loop, so the results are the same as
  ``python``; small matrices stay local because the IPC would cost more.

:func:`create_backend` picks one: ``auto`` (the default, also read from
``$WSBUILDER_ACCEL``) tries ``native`` and falls back to ``python``;
``process`` runs only when asked for, since its workers re-import the main
script like any ``spawn``/``forkserver`` :mod:`multiprocessing` code.

The compiled library is cached in ``$WSBUILDER_CACHE/accel`` (default
``~/.cache/wsbuilder/accel``): a directory created with mode 0700 and refused
when it is not owned by the user or is writable by others. Its file name
is a SHA-256 of the C source, the platform, the Python version and the
compiler command; a sidecar records the SHA-256 of the library built, and a
library whose sidecar or bytes do not match is rebuilt, never loaded. A
file lock in the directory serialises the check, the build and the load
between processes; builds are moved into place atomically. Libraries of
older versions stay in the directory until it is deleted.
"""

import array
import bisect
import ctypes
import hashlib
import json
import math
import multiprocessing
import operator
import os
import platform
import random
import shlex
import shutil
import stat
import struct
import subprocess
import sys
import sysconfig
import threading
import weakref
from concurrent.futures import ProcessPoolExecutor
from concurrent.futures.process import BrokenProcessPool
from importlib import resources
from itertools import chain
from multiprocessing import shared_memory

from .logs import get_log

try:
    import fcntl
except ImportError:  # not POSIX: the native backend is unavailable
    fcntl = None
from .weights import DEQUANTIZED_TYPES, _convert

__all__ = [
    "ACCEL_BACKENDS",
    "VECTOR_OPS",
    "AccelBackend",
    "AccelError",
    "NativeAccel",
    "ProcessAccel",
    "PythonAccel",
    "SIMD_LEVELS",
    "create_backend",
    "describe",
]

ACCEL_BACKENDS = ("auto", "native", "process", "python")
ENV_ACCEL = "WSBUILDER_ACCEL"
ENV_SIMD = "WSBUILDER_ACCEL_SIMD"
#: ``1``/``true``/``yes``/``on`` turns on the fast mode of the native backend
#: when ``fast`` is not given; ``0``/``false``/``no``/``off`` or unset leaves it off.
ENV_FAST = "WSBUILDER_ACCEL_FAST"
#: SIMD kernels of the native backend: ``auto`` (the best the CPU runs),
#: ``avx2`` (an error without it) or ``none`` (scalar C).
SIMD_LEVELS = ("auto", "avx2", "none")
ENV_CACHE = "WSBUILDER_CACHE"
KERNEL_SOURCE = "_accel_kernels.c"
#: Compiler flags. No -march=native (the cache may be copied to another CPU),
#: no -ffast-math and no fused multiply-add (-ffp-contract=off): the results
#: must not depend on the CPU or the compiler's defaults.
CFLAGS = ("-O3", "-ffp-contract=off", "-fPIC", "-shared", "-pthread")
COMPILE_TIMEOUT_SECONDS = 120
#: Multiply-adds per block of rows (or attention items) of the native thread
#: pool: the threads take blocks from a shared counter, so faster cores take
#: more; a product of fewer than two blocks runs in the calling thread alone.
NATIVE_CHUNK_MACS = 1 << 14
#: Nanoseconds an idle native worker spins before it sleeps: back-to-back
#: products skip the wake-up, longer pauses do not burn CPU.
NATIVE_SPIN_NS = 20_000
#: Matrices with fewer multiply-adds stay in the parent process.
PROCESS_MIN_MACS = 1 << 18
MAX_THREADS = 32
_ABI_VERSION = 9
#: ``array`` typecode of a C pointer (the KV head addresses passed to C).
_POINTER_TYPECODE = next(code for code in "QLI" if array.array(code).itemsize
                         == ctypes.sizeof(ctypes.c_void_p))
_SIMD_CODES = {"none": 0, "avx2": 1}
_DTYPE_CODES = {"F32": 0, "F64": 1, "F16": 2, "BF16": 3, "Q8_0": 4, "Q4_0": 5, "Q4_1": 6,
                "Q5_0": 7, "Q5_1": 8, "Q2_K": 9, "Q3_K": 10, "Q4_K": 11, "Q5_K": 12,
                "Q6_K": 13}
_MAX_SIDECAR_BYTES = 4096
_LITTLE = sys.byteorder == "little"
_mul = operator.mul
_add = operator.add


class AccelError(RuntimeError):
    """A backend that cannot run here (no compiler, failed build, unsafe cache)."""


def _softmax(scores):
    peak = max(scores)
    exps = [math.exp(score - peak) for score in scores]
    total = sum(exps)
    return [value / total for value in exps]


# -- element-wise ops: the Python references -------------------------------
#
# The graph engine runs these when the backend has no faster version; a
# backend's version (``NativeAccel``: C) must return the same doubles, bit for
# bit. They are the exact Python code of the ops, so the reference *is* what
# the engine computes without acceleration.


def ref_rms_norm(x, weight, eps):
    """``x / rms(x) * weight`` (the ``rms_norm`` op)."""
    inverse = 1.0 / math.sqrt(sum(map(_mul, x, x)) / len(x) + eps)
    return [value * inverse * scale for value, scale in zip(x, weight)]


def ref_head_rms_norm(x, weight, eps, head_dim):
    """:func:`ref_rms_norm` of each ``head_dim`` slice of ``x``."""
    result = []
    for start in range(0, len(x), head_dim):
        result += ref_rms_norm(x[start:start + head_dim], weight, eps)
    return result


def ref_silu_value(value):
    return value / (1.0 + math.exp(-value)) if value > -700.0 else 0.0


def ref_silu(x):
    return list(map(ref_silu_value, x))


def ref_swiglu(a, b):
    """``silu(a) * b``: the ``silu`` op followed by ``mul``."""
    return list(map(_mul, map(ref_silu_value, a), b))


def ref_add(a, b):
    return list(map(_add, a, b))


def ref_mul(a, b):
    return list(map(_mul, a, b))


def ref_scale(x, factor):
    return [value * factor for value in x]


def ref_rope(x, cos, sin, head_dim, half, interleaved):
    """Rotary embedding of each ``head_dim`` slice of ``x``.

    Pairs ``(i, i + half)`` (``neox``) or ``(2i, 2i + 1)`` (``interleaved``)
    turn by the angles of ``cos``/``sin`` (``half`` values each).
    """
    if interleaved:
        pairs = [(2 * index, 2 * index + 1) for index in range(half)]
    else:
        pairs = [(index, index + half) for index in range(half)]
    x = list(x)
    for start in range(0, len(x), head_dim):
        for (first, second), c, s in zip(pairs, cos, sin):
            a = x[start + first]
            b = x[start + second]
            x[start + first] = a * c - b * s
            x[start + second] = b * c + a * s
    return x


def ref_argmax(x):
    """The first index of the largest value."""
    return max(range(len(x)), key=x.__getitem__)


#: Element-wise ops a backend may implement (methods of the same name and
#: signature as the ``ref_*`` functions); the graph engine uses the
#: reference for any op the backend lacks.
VECTOR_OPS = ("rms_norm", "head_rms_norm", "silu", "swiglu", "add", "mul", "scale", "rope",
              "argmax")
REFERENCE_OPS = {name: globals()[f"ref_{name}"] for name in VECTOR_OPS}


def _available_cpus():
    try:
        return len(os.sched_getaffinity(0)) or 1
    except (AttributeError, OSError):
        return os.cpu_count() or 1


def _native_threads(value):
    """By default the CPUs this process may use (its affinity mask), at most
    ``MAX_THREADS``: the blocks go to whichever thread is free, so slow or
    busy cores take less work instead of holding up the product."""
    if value is None:
        return max(1, min(MAX_THREADS, _available_cpus()))
    return _thread_count(value)


def _thread_count(value):
    if value is None:
        return max(1, min(MAX_THREADS, os.cpu_count() or 1))
    if type(value) is not int or value < 1:
        raise ValueError("threads must be a positive integer")
    return value


def _row_ranges(rows, parts):
    parts = max(1, min(parts, rows))
    step, extra = divmod(rows, parts)
    start = 0
    for index in range(parts):
        end = start + step + (1 if index < extra else 0)
        yield start, end
        start = end


def _check_attention(q, keys, values, heads, kv_heads, head_dim, start):
    """Check the shapes of an attention call; returns the cached length."""
    for name, value in (("heads", heads), ("kv_heads", kv_heads), ("head_dim", head_dim)):
        if type(value) is not int or value < 1:
            raise ValueError(f"{name} must be a positive integer")
    if heads % kv_heads:
        raise ValueError("heads must be a multiple of kv_heads")
    if len(q) != heads * head_dim:
        raise ValueError(f"the query has {len(q)} values, expected {heads * head_dim}")
    if len(keys) != kv_heads or len(values) != kv_heads:
        raise ValueError(f"the cache must have {kv_heads} key and value rows")
    length = len(keys[0]) // head_dim
    for rows in (*keys, *values):
        if len(rows) != length * head_dim:
            raise ValueError("every KV head must hold the same positions of head_dim values")
    if type(start) is not int or not 0 <= start < length:
        raise ValueError(f"start must be in [0, {length})")
    return length


def _check_batch(qs, keys, values, head_dim, starts, lengths):
    """Check the positions of an :meth:`AccelBackend.attend_batch` call; returns
    the positions held by the cache."""
    if type(head_dim) is not int or head_dim < 1:
        raise ValueError("head_dim must be a positive integer")
    if not keys or len(keys) != len(values):
        raise ValueError("the cache must have as many key rows as value rows")
    held = len(keys[0]) // head_dim
    for rows in (*keys, *values):
        if len(rows) != held * head_dim:
            raise ValueError("every KV head must hold the same positions of head_dim values")
    if not len(qs) == len(starts) == len(lengths):
        raise ValueError("give one start and one length per query")
    for start, length in zip(starts, lengths):
        if type(start) is not int or type(length) is not int or not 0 <= start < length <= held:
            raise ValueError(f"each query must attend positions within [0, {held})")
    return held


def _rows_of(source):
    """The rows of ``source``: a tensor (``row_arrays()``) or an iterable of rows."""
    rows = getattr(source, "row_arrays", None)
    return rows() if callable(rows) else iter(source)


def _doubles(values):
    """``values`` as an ``array("d")``, without a copy when it already is one."""
    if isinstance(values, array.array) and values.typecode == "d":
        return values
    return array.array("d", values)


def _exact_row(row):
    """``row`` as an array that keeps its values exactly."""
    if isinstance(row, array.array) and row.typecode in "fd":
        return row
    return array.array("d", row)


# -- matrices --------------------------------------------------------------


class _RowsMatrix:
    """A matrix as a list of ``array`` rows (python backend, small process matrices)."""

    __slots__ = ("rows", "cols", "row_list")

    def __init__(self, rows, cols, source):
        self.rows = rows
        self.cols = cols
        self.row_list = []
        for row in _rows_of(source):
            row = _exact_row(row)
            if len(row) != cols:
                raise ValueError(f"a matrix row has {len(row)} values, expected {cols}")
            self.row_list.append(row)
        if len(self.row_list) != rows:
            raise ValueError(f"the matrix has {len(self.row_list)} rows, expected {rows}")

    def row(self, index):
        return list(self.row_list[index])


class _PyBuffer(ctypes.Structure):
    """``Py_buffer`` (its layout is part of the stable ABI since Python 3.11)."""

    _fields_ = [("buf", ctypes.c_void_p), ("obj", ctypes.c_void_p),
                ("len", ctypes.c_ssize_t), ("itemsize", ctypes.c_ssize_t),
                ("readonly", ctypes.c_int), ("ndim", ctypes.c_int),
                ("format", ctypes.c_char_p), ("shape", ctypes.c_void_p),
                ("strides", ctypes.c_void_p), ("suboffsets", ctypes.c_void_p),
                ("internal", ctypes.c_void_p)]


def _buffer_functions():
    """``PyObject_GetBuffer`` and ``PyBuffer_Release``, or ``None`` (not CPython).

    Own prototypes, so the shared ``ctypes.pythonapi`` functions keep theirs.
    """
    api = getattr(ctypes, "pythonapi", None)
    if api is None:
        return None
    try:
        get = ctypes.PYFUNCTYPE(ctypes.c_int, ctypes.py_object, ctypes.POINTER(_PyBuffer),
                                ctypes.c_int)(("PyObject_GetBuffer", api))
        release = ctypes.PYFUNCTYPE(None, ctypes.POINTER(_PyBuffer))(("PyBuffer_Release", api))
        probe = array.array("B", b"probe")
        with memoryview(probe) as view, view[1:].toreadonly() as part:
            if _buffer_address(part, (get, release)) != probe.buffer_info()[0] + 1:
                return None
    except (AttributeError, OSError, TypeError, ValueError, BufferError):
        return None
    return get, release


def _buffer_address(view, functions):
    """The address of the bytes of ``view``, a contiguous buffer (read-only too).

    The address stays valid while ``view`` is alive and not released: a view
    of a memory map keeps the map from being closed (``BufferError``).
    """
    get, release = functions
    info = _PyBuffer()
    get(view, ctypes.byref(info), 0)  # PyBUF_SIMPLE: contiguous bytes, read-only allowed
    try:
        return info.buf or 0
    finally:
        release(ctypes.byref(info))


_BUFFER_FUNCTIONS = []  # filled on first use: [functions or None]


def _zero_copy_functions():
    if not _BUFFER_FUNCTIONS:
        _BUFFER_FUNCTIONS.append(_buffer_functions())
    return _BUFFER_FUNCTIONS[0]


def _release_views(views):
    for view in views:
        if isinstance(view, memoryview):
            view.release()


class _NativeMatrix:
    """The matrix for the C kernels, in parts of whole rows (usually one).

    A tensor whose bytes are in a memory-mapped file (``raw_views()``: a
    GGUF file run directly) is used where it is, without a copy: the parts
    are read-only views of the map, which keep it mapped while the matrix
    lives (``mapped_bytes`` counts them), and a matrix stacked from several
    tensors (a fused product) has one part per tensor. Other sources are
    copied into one buffer: the raw file bytes, or float32/float64 values.
    """

    __slots__ = ("rows", "cols", "dtype", "code", "row_bytes", "buffers", "part_ends",
                 "parts", "parts_address", "ends_address", "part_count", "address",
                 "mapped_bytes")

    def __init__(self, rows, cols, source):
        self.rows = rows
        self.cols = cols
        self.mapped_bytes = 0
        dtype = getattr(source, "dtype", None)
        if (_LITTLE and dtype in _DTYPE_CODES and getattr(source, "encoding", None) in ("base64", "raw")
                and callable(getattr(source, "raw_chunks", None))):
            row_bytes = self._raw_row_bytes(dtype)
            views = None
            functions = _zero_copy_functions()
            if functions is not None and callable(getattr(source, "raw_views", None)):
                views = source.raw_views()
            if views is not None:
                self._from_views(views, dtype, row_bytes, functions)
            else:
                self._from_raw(source, dtype, row_bytes)
            self.dtype = dtype
            self.code = _DTYPE_CODES[dtype]
            self.row_bytes = row_bytes
        else:
            self._from_rows(source)
        addresses = [buffer.buffer_info()[0] if isinstance(buffer, array.array)
                     else _buffer_address(buffer, _zero_copy_functions())
                     for buffer in self.buffers]
        self.parts = array.array(_POINTER_TYPECODE, addresses)
        self.part_ends = array.array("q", self.part_ends)
        self.parts_address = self.parts.buffer_info()[0]
        self.ends_address = self.part_ends.buffer_info()[0]
        self.part_count = len(self.parts)
        self.address = addresses[0]

    def _raw_row_bytes(self, dtype):
        if dtype in DEQUANTIZED_TYPES:
            block, block_bytes = DEQUANTIZED_TYPES[dtype]
            if self.cols % block:
                raise ValueError(f"{dtype} rows must hold a multiple of {block} values")
            return self.cols // block * block_bytes
        return self.cols * (8 if dtype == "F64" else 4 if dtype == "F32" else 2)

    def _from_views(self, views, dtype, row_bytes, functions):
        """The parts straight from read-only views of whole rows (no copy, except
        an F32/F64 part that is not aligned for its values: the kernels read
        those as floats or doubles)."""
        views = list(views)
        align = 8 if dtype == "F64" else 4 if dtype == "F32" else 1
        buffers, ends, rows = [], [], 0
        try:
            for index, view in enumerate(views):
                size = view.nbytes
                if not size or size % row_bytes:
                    raise ValueError(f"a part of the tensor has {size} bytes, not whole rows "
                                     f"of {row_bytes}")
                if _buffer_address(view, functions) % align:
                    copy = array.array("B", view)
                    view.release()
                    views[index] = view = copy
                else:
                    self.mapped_bytes += size
                rows += size // row_bytes
                buffers.append(view)
                ends.append(rows)
            if rows != self.rows:
                raise ValueError(f"the tensor has {rows} rows of bytes, expected {self.rows}")
        except BaseException:
            _release_views(views)
            raise
        self.buffers = buffers
        self.part_ends = ends

    def _from_raw(self, tensor, dtype, row_bytes):
        total = row_bytes * self.rows
        buffer = array.array("B", [0]) * max(1, total)
        view = memoryview(buffer)
        position = 0
        try:
            for chunk in tensor.raw_chunks():
                end = position + len(chunk)
                if end > total:
                    raise ValueError("the tensor has more bytes than its shape")
                view[position:end] = chunk
                position = end
        finally:
            view.release()
        if position != total:
            raise ValueError("the tensor has fewer bytes than its shape")
        self.buffers = [buffer]
        self.part_ends = [self.rows]

    def _from_rows(self, source):
        iterator = _rows_of(source)
        first = next(iterator, None)
        if first is None:
            raise ValueError("the matrix has no rows")
        first = _exact_row(first)
        typecode = first.typecode
        buffer = array.array(typecode, [0.0]) * max(1, self.rows * self.cols)
        view = memoryview(buffer)
        count = 0
        try:
            for index, row in enumerate(chain([first], iterator)):
                if index >= self.rows:
                    raise ValueError(f"the matrix has more than {self.rows} rows")
                if not (isinstance(row, array.array) and row.typecode == typecode):
                    row = array.array(typecode, row)
                if len(row) != self.cols:
                    raise ValueError(f"a matrix row has {len(row)} values, expected {self.cols}")
                view[index * self.cols:(index + 1) * self.cols] = row
                count += 1
        finally:
            view.release()
        if count != self.rows:
            raise ValueError(f"the matrix has {count} rows, expected {self.rows}")
        self.dtype = "F64" if typecode == "d" else "F32"
        self.code = _DTYPE_CODES[self.dtype]
        self.buffers = [buffer]
        self.part_ends = [self.rows]
        self.row_bytes = self.cols * buffer.itemsize

    @property
    def nbytes(self):
        """Bytes of the matrix (its parts together)."""
        return self.rows * self.row_bytes

    def row(self, index):
        if not 0 <= index < self.rows:
            raise IndexError(f"row {index} is out of range")
        part = bisect.bisect_right(self.part_ends, index)
        buffer = self.buffers[part]
        index -= self.part_ends[part - 1] if part else 0
        if isinstance(buffer, array.array) and buffer.typecode != "B":
            return buffer[index * self.cols:(index + 1) * self.cols].tolist()
        start = index * self.row_bytes
        with memoryview(buffer)[start:start + self.row_bytes] as view:
            return _convert(self.dtype, view, self.cols).tolist()


class _SharedMatrix:
    """A matrix in a shared memory segment, float32 or float64, row-major."""

    __slots__ = ("rows", "cols", "typecode", "segment", "name")

    def __init__(self, rows, cols, source, segment_factory):
        self.rows = rows
        self.cols = cols
        iterator = _rows_of(source)
        first = next(iterator, None)
        if first is None:
            raise ValueError("the matrix has no rows")
        first = _exact_row(first)
        self.typecode = first.typecode
        itemsize = array.array(self.typecode).itemsize
        self.segment = segment_factory(rows * cols * itemsize)
        self.name = self.segment.name
        count = 0
        with self.segment.buf[:rows * cols * itemsize] as raw, raw.cast(self.typecode) as view:
            for index, row in enumerate(chain([first], iterator)):
                if index >= rows:
                    raise ValueError(f"the matrix has more than {rows} rows")
                if not (isinstance(row, array.array) and row.typecode == self.typecode):
                    row = array.array(self.typecode, row)
                if len(row) != cols:
                    raise ValueError(f"a matrix row has {len(row)} values, expected {cols}")
                view[index * cols:(index + 1) * cols] = row
                count += 1
        if count != rows:
            raise ValueError(f"the matrix has {count} rows, expected {rows}")

    def row(self, index):
        if not 0 <= index < self.rows:
            raise IndexError(f"row {index} is out of range")
        itemsize = array.array(self.typecode).itemsize
        start = index * self.cols * itemsize
        with self.segment.buf[start:start + self.cols * itemsize] as raw:
            with raw.cast(self.typecode) as view:
                return view.tolist()


# -- backends --------------------------------------------------------------


class AccelBackend:
    """The operations the graph engine needs; :class:`PythonAccel` is the reference.

    ``prepare_matrix(rows, cols, source)`` stores a matrix once (``source``
    is a :class:`~wsbuilder.ndjson_model.ModelTensor` or an iterable of
    rows) and returns an object with ``rows``, ``cols`` and ``row(index)``;
    ``matvec(matrix, x, bias)`` multiplies it by the vector ``x`` and
    ``matmul(matrix, xs, bias)`` by each vector of ``xs``;
    ``attend(...)`` runs the attention of one token over a KV cache.
    ``matvec``, ``matmul`` (each item) and ``attend`` return a sequence of
    floats: a ``list`` (``python``, ``process``) or an ``array("d")``
    (``native``), with the same values; compare with ``list(...)``.

    A backend may also offer the element-wise ops of :data:`VECTOR_OPS` as
    methods; each must return the doubles of its ``ref_*`` function.
    """

    name = "base"
    #: True when products may use the fast, inexact int8 mode (native only).
    fast = False

    def prepare_matrix(self, rows, cols, source):
        raise NotImplementedError

    def prepare_vector(self, values):
        """A bias vector in the form :meth:`matvec` takes."""
        return [float(value) for value in values]

    def matvec(self, matrix, x, bias=None):
        raise NotImplementedError

    def matmul(self, matrix, xs, bias=None):
        """``[matvec(matrix, x, bias) for x in xs]``: one result sequence per vector.

        Backends may read each matrix row once for the whole batch; the
        results must stay those of :meth:`matvec`, bit for bit.
        """
        return [self.matvec(matrix, x, bias) for x in xs]

    def attend(self, q, keys, values, heads, kv_heads, head_dim, start, scale, softcap):
        """Attention of one query (``heads`` x ``head_dim`` floats) over the cache.

        ``keys[h]``/``values[h]`` are ``array("d")`` with one ``head_dim`` row per
        position of KV head ``h``; positions ``start`` and later are attended.
        Returns ``heads x head_dim`` floats.
        """
        _check_attention(q, keys, values, heads, kv_heads, head_dim, start)
        group = heads // kv_heads
        result = []
        for head in range(heads):
            query = q[head * head_dim:(head + 1) * head_dim]
            key_rows = keys[head // group]
            value_rows = values[head // group]
            length = len(key_rows) // head_dim
            scores = [sum(map(_mul, query, key_rows[index * head_dim:(index + 1) * head_dim]))
                      * scale for index in range(start, length)]
            if softcap is not None:
                scores = [math.tanh(score / softcap) * softcap for score in scores]
            weights = _softmax(scores)
            base = start * head_dim
            result += [sum(map(_mul, weights, value_rows[base + column::head_dim]))
                       for column in range(head_dim)]
        return result

    def attend_batch(self, qs, keys, values, heads, kv_heads, head_dim, starts, lengths, scale,
                     softcap):
        """:meth:`attend` of each query of ``qs`` (a prompt batch), in one call.

        Query ``j`` attends the cached positions ``starts[j]`` to
        ``lengths[j] - 1`` (its own position): the cache may already hold
        the positions of the later queries. Returns one result per query,
        the same doubles as :meth:`attend` over a cache of ``lengths[j]``
        positions; this default calls it once per query.
        """
        held = _check_batch(qs, keys, values, head_dim, starts, lengths)
        results = []
        for q, start, length in zip(qs, starts, lengths):
            if length == held:
                visible_keys, visible_values = keys, values
            else:
                size = length * head_dim
                visible_keys = [rows[:size] for rows in keys]
                visible_values = [rows[:size] for rows in values]
            results.append(self.attend(q, visible_keys, visible_values, heads, kv_heads,
                                       head_dim, start, scale, softcap))
        return results

    def append_kv(self, keys, values, ks, vs, kv_heads, head_dim):
        """Append the keys ``ks`` and values ``vs`` of some tokens (``kv_heads x
        head_dim`` floats each) to the cache rows ``keys[h]``/``values[h]``."""
        for vector in (*ks, *vs):  # all checked first: a refused call appends nothing
            if len(vector) != kv_heads * head_dim:
                raise ValueError(f"a key or value has {len(vector)} values, expected "
                                 f"{kv_heads * head_dim}")
        if len(ks) != len(vs):
            raise ValueError("give one key and one value per token")
        for rows, vectors in ((keys, ks), (values, vs)):
            for vector in vectors:
                for head in range(kv_heads):
                    rows[head].extend(vector[head * head_dim:(head + 1) * head_dim])

    def describe(self):
        return {"name": self.name, "fast": self.fast}

    def close(self):
        """Free pools and buffers (idempotent)."""

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


class PythonAccel(AccelBackend):
    """Pure Python: ``sum(map(operator.mul, row, x))`` for each ``array`` row."""

    name = "python"

    def prepare_matrix(self, rows, cols, source):
        return _RowsMatrix(rows, cols, source)

    def matvec(self, matrix, x, bias=None):
        result = [sum(map(_mul, row, x)) for row in matrix.row_list]
        return result if bias is None else list(map(_add, result, bias))


_NATIVE_BACKENDS = weakref.WeakSet()


def _reset_native_backends_after_fork():
    for backend in list(_NATIVE_BACKENDS):
        backend._after_fork_in_child()


if hasattr(os, "register_at_fork"):
    os.register_at_fork(after_in_child=_reset_native_backends_after_fork)


class NativeAccel(AccelBackend):
    """C kernels compiled on demand (see the module docstring).

    ``threads`` (default: the CPUs the process may use, at most 32) is the
    size of a thread pool in C: each product (``matvec``, ``matmul``, the
    attention) is split in blocks of about ``chunk_macs`` multiply-adds that
    the calling thread and the pool's workers take as they free up, and
    products of fewer than two blocks run in the calling thread. Idle workers
    spin ``spin_ns`` nanoseconds, then sleep. The results do not depend on
    the threads. One product runs on the pool at a time: concurrent calls
    from other threads compute in their own thread. :meth:`close` waits for
    the products in progress and stops the pool (so does collecting the
    backend); a child process after ``fork()`` starts a pool of its own.
    ``compiler`` overrides ``$CC``; ``cache_dir`` the cache directory.
    ``simd`` (default ``$WSBUILDER_ACCEL_SIMD`` or ``auto``) picks the kernels, one of
    :data:`SIMD_LEVELS`; all give the same results. Raises :class:`AccelError`
    when the library cannot be built or loaded, or ``avx2`` is not available
    (so :func:`create_backend` with ``auto`` then falls back to ``python``:
    leave ``simd`` at ``auto`` to get the scalar kernels on such CPUs).

    Vectors stay ``array("d")`` from one kernel to the next (inputs of that
    type are not copied; results are of that type). The element-wise ops of
    :data:`VECTOR_OPS` run in C too: each is checked against its Python
    reference when the backend starts and any that does not give the same
    doubles stays in Python (``vector_ops`` lists those in C;
    ``vector_ops=False`` keeps them all in Python).

    ``fast`` (default ``$WSBUILDER_ACCEL_FAST``, else false) turns on the
    int8 mode of the module docstring for the block-quantized matrices; the
    attribute tells whether it is on. Off, every product is exact.
    """

    name = "native"

    def __init__(self, *, threads=None, cache_dir=None, compiler=None,
                 chunk_macs=NATIVE_CHUNK_MACS, simd=None, vector_ops=True,
                 spin_ns=NATIVE_SPIN_NS, fast=None):
        self.fast = _requested_fast(fast)
        self.threads = _native_threads(threads)
        self.chunk_macs = max(1, int(chunk_macs))
        self.spin_ns = max(0, int(spin_ns))
        requested = _requested_simd(simd)
        library, self.library_path, self.compiled = load_native_library(
            cache_dir=cache_dir, compiler=compiler)
        self.simd = _simd_level(library, requested)
        self._simd_code = _SIMD_CODES[self.simd]
        self._library = library
        self._matvec = library.wsb_pool_matvec
        self._matmul = library.wsb_pool_matmul
        self._matmul_q8 = library.wsb_pool_matmul_q8
        self._attend = library.wsb_attend
        self._attend_heads = library.wsb_pool_attend_heads
        self._kv_scatter = library.wsb_kv_scatter
        self._rms = library.wsb_rms_norm
        self._silu = library.wsb_silu
        self._elementwise = library.wsb_elementwise
        self._rope = library.wsb_rope
        self._argmax = library.wsb_argmax
        self._sum = library.wsb_sum
        # sum() of floats is compensated (Neumaier) since CPython 3.12.
        self.compensated = int(sys.version_info >= (3, 12))
        self._new_call_state()
        self._closed = False
        self._start_pool()
        _NATIVE_BACKENDS.add(self)
        self.vector_ops = ()
        if vector_ops:
            self.vector_ops = self._enable_vector_ops()

    # -- the thread pool -------------------------------------------------

    def _start_pool(self):
        """A pool of ``threads`` (fewer if the system refuses threads)."""
        library = self._library
        handle = library.wsb_pool_create(self.threads, self.spin_ns) if self.threads > 1 else None
        self._pool = handle or None
        self._pid = os.getpid()
        self.pool_threads = library.wsb_pool_threads(self._pool)
        # Frees the pool if the backend is collected without close(). Not at
        # exit: daemon threads may still multiply then, and the system ends
        # the workers (they never run Python code).
        self._finalizer = weakref.finalize(self, library.wsb_pool_destroy, self._pool)
        self._finalizer.atexit = False

    def _new_call_state(self):
        # Reentrant: a signal handler may call close() while its thread is
        # inside _enter() or _exit().
        self._pool_lock = threading.RLock()
        self._idle = threading.Condition(self._pool_lock)
        self._calls = 0  # calls using the pool, all threads
        self._local = threading.local()  # .calls: those of this thread

    def _after_fork_in_child(self):
        """The child of fork(): only the forking thread exists, so no call
        is in progress and the locks may have been copied held. The parent's
        pool is left alone (the C side runs alone meanwhile); the next call
        starts a pool of the child's own."""
        self._new_call_state()

    def _enter(self):
        """Register a call that uses the pool; returns the pool handle."""
        with self._pool_lock:
            if self._closed:
                raise ValueError("the backend is closed")
            if self._pid != os.getpid():
                # A forked child: the parent's workers are not here.
                self._finalizer.detach()
                self._start_pool()
            # This thread's count first and last (see _exit): a close() from
            # a signal handler in between then never waits for this call.
            self._local.calls = getattr(self._local, "calls", 0) + 1
            self._calls += 1
            return self._pool

    def _exit(self):
        with self._pool_lock:
            self._calls -= 1
            self._local.calls -= 1
            if self._calls:
                return
            self._idle.notify_all()
            last_of_closed = self._closed
            if last_of_closed:
                self._pool = None
        if last_of_closed:  # close() was called from inside a call: stop the pool now
            self._finalizer()

    # -- element-wise ops ------------------------------------------------

    def _enable_vector_ops(self):
        """Bind each C op that matches its reference on the self-check vectors."""
        enabled = []
        for name in VECTOR_OPS:
            function = getattr(self, f"_c_{name}")
            try:
                matches = _self_check(name, function)
            except (AccelError, ValueError, OverflowError, ZeroDivisionError):
                matches = False
            if matches:
                setattr(self, name, function)
                enabled.append(name)
            else:
                get_log().warning("accel.vector_op", f"the native {name} op does not match "
                                  "Python here; using the Python version", op=name)
        return tuple(enabled)

    @staticmethod
    def _check_same_size(a, b, what):
        if len(a) != len(b):
            raise ValueError(f"{what} have {len(a)} and {len(b)} values")

    def _c_rms_norm(self, x, weight, eps):
        return self._c_head_rms_norm(x, weight, eps, len(x))

    def _c_head_rms_norm(self, x, weight, eps, head_dim):
        x, weight = _doubles(x), _doubles(weight)
        size = len(x)
        if head_dim < 1 or size % head_dim or len(weight) != head_dim or not size:
            raise ValueError("rms_norm needs head_dim weights per slice of x")
        out = array.array("d", bytes(8 * size))
        if self._rms(x.buffer_info()[0], weight.buffer_info()[0], out.buffer_info()[0],
                     head_dim, size // head_dim, float(eps), self.compensated):
            raise AccelError("the native rms_norm kernel refused its arguments")
        return out

    def _c_silu(self, x):
        x = _doubles(x)
        out = array.array("d", bytes(8 * len(x)))
        if self._silu(x.buffer_info()[0], None, out.buffer_info()[0], len(x)):
            raise AccelError("the native silu kernel refused its arguments")
        return out

    def _c_swiglu(self, a, b):
        self._check_same_size(a, b, "silu(a) * b: a and b")
        a, b = _doubles(a), _doubles(b)
        out = array.array("d", bytes(8 * len(a)))
        if self._silu(a.buffer_info()[0], b.buffer_info()[0], out.buffer_info()[0], len(a)):
            raise AccelError("the native silu kernel refused its arguments")
        return out

    def _binary_op(self, code, a, b, factor=0.0):
        a = _doubles(a)
        b_address = None
        if b is not None:
            self._check_same_size(a, b, "the operands")
            b = _doubles(b)
            b_address = b.buffer_info()[0]
        out = array.array("d", bytes(8 * len(a)))
        if self._elementwise(code, a.buffer_info()[0], b_address, float(factor),
                             out.buffer_info()[0], len(a)):
            raise AccelError("the native element-wise kernel refused its arguments")
        return out

    def _c_add(self, a, b):
        return self._binary_op(0, a, b)

    def _c_mul(self, a, b):
        return self._binary_op(1, a, b)

    def _c_scale(self, x, factor):
        return self._binary_op(2, x, None, factor)

    def _c_rope(self, x, cos, sin, head_dim, half, interleaved):
        x, cos, sin = _doubles(x), _doubles(cos), _doubles(sin)
        size = len(x)
        if (head_dim < 1 or size % head_dim or half < 0 or 2 * half > head_dim
                or len(cos) < half or len(sin) < half):
            raise ValueError("rope needs whole heads and half angles per head")
        out = array.array("d", bytes(8 * size))
        if self._rope(x.buffer_info()[0], out.buffer_info()[0], size, head_dim, half,
                      int(bool(interleaved)), cos.buffer_info()[0], sin.buffer_info()[0]):
            raise AccelError("the native rope kernel refused its arguments")
        return out

    def _c_argmax(self, x):
        x = _doubles(x)
        if not x:
            raise ValueError("argmax of an empty vector")
        return self._argmax(x.buffer_info()[0], len(x))

    def python_sum(self, values):
        """``sum(values)`` computed by the C kernel (the rule of this Python)."""
        values = _doubles(values)
        return self._sum(values.buffer_info()[0], len(values), self.compensated)

    def prepare_matrix(self, rows, cols, source):
        return _NativeMatrix(rows, cols, source)

    def prepare_vector(self, values):
        return array.array("d", values)

    def matvec(self, matrix, x, bias=None):
        pool = self._enter()
        try:
            return self._matvec_on(pool, matrix, x, bias)
        finally:
            self._exit()

    def _matvec_on(self, pool, matrix, x, bias):
        rows, cols = matrix.rows, matrix.cols
        if len(x) != cols:
            raise ValueError(f"the vector has {len(x)} values, expected {cols}")
        if bias is not None and len(bias) != rows:
            raise ValueError(f"the bias has {len(bias)} values, expected {rows}")
        if bias is not None and not (isinstance(bias, array.array) and bias.typecode == "d"):
            bias = array.array("d", bias)
        xs = _doubles(x)
        out = array.array("d", bytes(8 * rows))
        if self.fast and matrix.dtype in DEQUANTIZED_TYPES:
            self._fast_product(pool, matrix, xs, 1, bias, out)
        elif self._matvec(pool, self._simd_code, matrix.code, matrix.parts_address,
                          matrix.ends_address, matrix.part_count, xs.buffer_info()[0],
                          None if bias is None else bias.buffer_info()[0],
                          out.buffer_info()[0], rows, cols, self.chunk_macs):
            raise AccelError("the native matvec kernel refused its arguments")
        return out

    def matmul(self, matrix, xs, bias=None):
        pool = self._enter()
        try:
            return self._matmul_on(pool, matrix, xs, bias)
        finally:
            self._exit()

    def _matmul_on(self, pool, matrix, xs, bias):
        rows, cols = matrix.rows, matrix.cols
        xs = list(xs)
        for x in xs:
            if len(x) != cols:
                raise ValueError(f"the vector has {len(x)} values, expected {cols}")
        if bias is not None and len(bias) != rows:
            raise ValueError(f"the bias has {len(bias)} values, expected {rows}")
        if not xs:
            return []
        if bias is not None and not (isinstance(bias, array.array) and bias.typecode == "d"):
            bias = array.array("d", bias)
        count = len(xs)
        packed = array.array("d")
        for x in xs:
            packed.extend(_doubles(x))
        out = array.array("d", bytes(8 * rows * count))
        if self.fast and matrix.dtype in DEQUANTIZED_TYPES:
            self._fast_product(pool, matrix, packed, count, bias, out)
        elif self._matmul(pool, self._simd_code, matrix.code, matrix.parts_address,
                          matrix.ends_address, matrix.part_count, packed.buffer_info()[0], count,
                          None if bias is None else bias.buffer_info()[0], out.buffer_info()[0],
                          rows, cols, self.chunk_macs):
            raise AccelError("the native matmul kernel refused its arguments")
        return [out[index * rows:(index + 1) * rows] for index in range(count)]

    def _fast_product(self, pool, matrix, packed, count, bias, out):
        """The int8 product of ``count`` vectors (``packed``) into ``out``."""
        code = self._matmul_q8(pool, self._simd_code, matrix.code, matrix.parts_address,
                               matrix.ends_address, matrix.part_count, packed.buffer_info()[0],
                               count,
                               None if bias is None else bias.buffer_info()[0],
                               out.buffer_info()[0], matrix.rows, matrix.cols, self.chunk_macs)
        if code == -2:
            raise MemoryError("the native fast product could not allocate its buffers")
        if code:
            raise AccelError("the native fast product refused its arguments")

    def attend(self, q, keys, values, heads, kv_heads, head_dim, start, scale, softcap):
        length = _check_attention(q, keys, values, heads, kv_heads, head_dim, start)
        return self._attention([q], keys, values, heads, kv_heads, head_dim, [start],
                               [length], scale, softcap)[0]

    def attend_batch(self, qs, keys, values, heads, kv_heads, head_dim, starts, lengths, scale,
                     softcap):
        qs = list(qs)
        _check_batch(qs, keys, values, head_dim, starts, lengths)
        for q in qs:
            _check_attention(q, keys, values, heads, kv_heads, head_dim, 0)
        return self._attention(qs, keys, values, heads, kv_heads, head_dim, starts, lengths,
                               scale, softcap)

    @staticmethod
    def _addresses(rows):
        for row in rows:
            if not (isinstance(row, array.array) and row.typecode == "d"):
                raise ValueError("the KV cache must hold array('d') rows")
        return array.array(_POINTER_TYPECODE, [row.buffer_info()[0] for row in rows])

    def _attention(self, qs, keys, values, heads, kv_heads, head_dim, starts, lengths, scale,
                   softcap):
        """All the (query, KV head) pairs in one C call, on the pool when the
        work is large; the shapes are checked by the caller."""
        count = len(qs)
        width = heads * head_dim
        if count == 1:
            packed = _doubles(qs[0])
        else:
            packed = array.array("d")
            for q in qs:
                packed.extend(_doubles(q))
        out = array.array("d", bytes(8 * count * width))
        key_addresses, value_addresses = self._addresses(keys), self._addresses(values)
        first = array.array("q", starts)
        ends = array.array("q", lengths)
        cap = 0.0 if softcap is None else float(softcap)
        pool = self._enter()
        try:
            code = self._attend_heads(pool, packed.buffer_info()[0],
                                      key_addresses.buffer_info()[0],
                                      value_addresses.buffer_info()[0], out.buffer_info()[0],
                                      count, heads, kv_heads, head_dim, first.buffer_info()[0],
                                      ends.buffer_info()[0], float(scale), cap, self.chunk_macs)
        finally:
            self._exit()
        if code:
            raise AccelError("the native attention kernel refused its arguments")
        if count == 1:
            return [out]
        return [out[index * width:(index + 1) * width] for index in range(count)]

    def append_kv(self, keys, values, ks, vs, kv_heads, head_dim):
        count = len(ks)
        width = kv_heads * head_dim
        if len(vs) != count or len(keys) != kv_heads or len(values) != kv_heads:
            raise ValueError("give one key and one value per token, and kv_heads cache rows")
        held = len(keys[0]) // head_dim
        for rows in (*keys, *values):
            if not (isinstance(rows, array.array) and rows.typecode == "d"):
                raise ValueError("the KV cache must hold array('d') rows")
            if len(rows) != held * head_dim:
                raise ValueError("every KV head must hold the same positions of head_dim values")
        packed = []
        for vectors in (ks, vs):
            rows = array.array("d")
            for vector in vectors:
                if len(vector) != width:
                    raise ValueError(f"a key or value has {len(vector)} values, expected "
                                     f"{width}")
                rows.extend(_doubles(vector))
            packed.append(rows)
        if not count:
            return
        room = array.array("d", bytes(8 * count * head_dim))
        for rows in (*keys, *values):
            rows.extend(room)  # may move the buffer: addresses are taken afterwards
        for rows, cache in zip(packed, (keys, values)):
            addresses = self._addresses(cache)  # kept alive during the call
            if self._kv_scatter(rows.buffer_info()[0], addresses.buffer_info()[0], count,
                                kv_heads, head_dim, held):
                raise AccelError("the native KV kernel refused its arguments")

    def describe(self):
        return {"name": self.name, "threads": self.threads, "pool_threads": self.pool_threads,
                "simd": self.simd, "fast": self.fast, "library": self.library_path,
                "compiled_now": self.compiled, "vector_ops": list(self.vector_ops)}

    def close(self):
        """Waits for the products in progress, then stops the pool (idempotent).

        Called from a thread that is itself inside a call (a signal handler,
        say), it does not wait: the last call to finish stops the pool."""
        with self._pool_lock:
            self._closed = True
            if getattr(self._local, "calls", 0):
                return
            while self._calls:
                self._idle.wait()
            self._pool = None  # a call that got past the closed check runs alone
        self._finalizer()


# -- self-check of the element-wise ops -------------------------------------


def _check_values(seed):
    """Vectors for the self-check: ordinary, huge, tiny and mixed values."""
    rng = random.Random(seed)
    plain = [rng.uniform(-4.0, 4.0) for _ in range(61)]
    wide = [rng.choice((-1.0, 1.0)) * 10.0 ** rng.uniform(-300, 300) for _ in range(37)]
    mixed = [rng.choice((1e16, -1e16, 1.0, -1.0, 3e-5, 0.1, -0.0, 0.0)) for _ in range(29)]
    cancel = [1e300, 1.0, -1e300, 1e-300, 2.0 ** 60, -(2.0 ** 60), 0.5]
    return [plain, wide, mixed, cancel, plain + wide + mixed]


def _same_doubles(actual, expected):
    """Equal as doubles: the same bits, any NaN matching any NaN."""
    if len(actual) != len(expected):
        return False
    for a, b in zip(actual, expected):
        if math.isnan(a) or math.isnan(b):
            if not (math.isnan(a) and math.isnan(b)):
                return False
        elif struct.pack("<d", a) != struct.pack("<d", b):
            return False
    return True


_SPECIALS = [math.inf, -math.inf, math.nan, -0.0, 0.0, -700.0, -699.9999999999999, -745.2,
             -1e308, 1e308, 5e-324, -5e-324, 709.8, 1e-320]


def _self_check(name, function):
    """Does ``function`` (a backend's op) give the doubles of its reference?"""
    reference = REFERENCE_OPS[name]
    rng = random.Random(7)
    vectors = _check_values(11)
    if name in ("silu", "swiglu", "add", "mul", "scale", "argmax"):
        vectors.append(_SPECIALS + vectors[0][:5])
    for x in vectors:
        if name in ("rms_norm", "head_rms_norm"):
            size = len(x) - len(x) % 4 if name == "head_rms_norm" else len(x)
            x = x[:size]
            weight_size = 4 if name == "head_rms_norm" else size
            weight = [rng.uniform(-2.0, 2.0) for _ in range(weight_size)]
            for eps in (1e-6, 1e-5, 2.0 ** -20):
                args = (x, weight, eps) + ((4,) if name == "head_rms_norm" else ())
                if not _same_doubles(function(*args), reference(*args)):
                    return False
        elif name in ("swiglu", "add", "mul"):
            other = [rng.uniform(-3.0, 3.0) for _ in x]
            for args in ((x, other), (other, x), (x, x)):
                if not _same_doubles(function(*args), reference(*args)):
                    return False
        elif name == "scale":
            for factor in (0.125, -3.7, 1e-300, 1e300):
                if not _same_doubles(function(x, factor), reference(x, factor)):
                    return False
        elif name == "rope":
            size = len(x) - len(x) % 8
            angles = [rng.uniform(-10.0, 10.0) for _ in range(3)]
            cos, sin = [math.cos(a) for a in angles], [math.sin(a) for a in angles]
            for interleaved in (False, True):
                args = (x[:size], cos, sin, 8, 3, interleaved)
                if not _same_doubles(function(*args), reference(*args)):
                    return False
        elif name == "argmax":
            if function(x) != reference(x):
                return False
        elif not _same_doubles(function(x), reference(x)):
            return False
    return True


# -- process backend -------------------------------------------------------

_WORKER_SEGMENTS = {}


def _open_segment(name):
    """Attach a segment without registering it with the resource tracker
    (the parent owns and unlinks it)."""
    if sys.version_info >= (3, 13):
        return shared_memory.SharedMemory(name=name, track=False)
    from multiprocessing import resource_tracker

    register = resource_tracker.register
    resource_tracker.register = lambda *_args, **_kwargs: None
    try:
        return shared_memory.SharedMemory(name=name)
    finally:
        resource_tracker.register = register


def _worker_segment(name):
    segment = _WORKER_SEGMENTS.get(name)
    if segment is None:
        segment = _WORKER_SEGMENTS[name] = _open_segment(name)
    return segment


def _shared_rows(matrix_segment, typecode, cols, x_segment, out_segment, start, end):
    """Rows ``[start, end)`` of a shared matrix times the shared vector, into ``out``."""
    with x_segment.buf[:cols * 8] as raw, raw.cast("d") as view:
        x = view.tolist()
    itemsize = array.array(typecode).itemsize
    results = array.array("d")
    with matrix_segment.buf[start * cols * itemsize:end * cols * itemsize] as raw:
        with raw.cast(typecode) as rows:
            for index in range(end - start):
                results.append(sum(map(_mul, rows[index * cols:(index + 1) * cols], x)))
    with out_segment.buf[start * 8:end * 8] as raw, raw.cast("d") as view:
        view[:] = results
    return end - start


def _process_rows(matrix_name, typecode, cols, x_name, out_name, start, end):
    """Worker process entry point (see :func:`_shared_rows`)."""
    return _shared_rows(_worker_segment(matrix_name), typecode, cols, _worker_segment(x_name),
                        _worker_segment(out_name), start, end)


def _free_segments(segments):
    """Close and unlink every segment, even if one fails; re-raise the first error."""
    error = None
    for segment in segments:
        try:
            segment.close()
        except BufferError as exc:  # a view is still alive; unlink anyway
            error = error or exc
        try:
            segment.unlink()
        except FileNotFoundError:
            pass
        except OSError as exc:
            error = error or exc
    if error is not None:
        raise error


def _release_process_state(state):
    pool, state["pool"] = state["pool"], None
    if pool is not None:
        pool.shutdown(wait=True, cancel_futures=True)
    segments = list(state["segments"])
    state["segments"].clear()
    _free_segments(segments)


def _default_start_method():
    methods = multiprocessing.get_all_start_methods()
    # Forking a process that runs threads can deadlock; forkserver and spawn do not.
    return "forkserver" if "forkserver" in methods else "spawn"


class ProcessAccel(AccelBackend):
    """A pool of processes over shared memory, for machines without a compiler.

    Matrices with at least ``min_macs`` multiply-adds go to shared memory
    and are split by rows over ``workers`` processes (default: the CPU
    count, at most 32) started with ``start_method`` (default
    ``forkserver``, else ``spawn``); the vector and the result travel
    through shared memory too. Smaller matrices run locally. Results equal
    the python backend's. :meth:`close` stops the pool and unlinks every
    segment (also done at exit).

    Like any :mod:`multiprocessing` code started with ``spawn`` or
    ``forkserver``, the main script must keep its work under
    ``if __name__ == "__main__":``; if the workers cannot start, the backend
    logs a warning and computes in the parent process.
    """

    name = "process"

    def __init__(self, *, workers=None, start_method=None, min_macs=PROCESS_MIN_MACS):
        self.workers = _thread_count(workers)
        self.min_macs = int(min_macs)
        self._context = multiprocessing.get_context(start_method or _default_start_method())
        self.start_method = self._context.get_start_method()
        self._pool = None
        self._broken = False
        self._segments = []
        self._x = None
        self._out = None
        self._lock = threading.Lock()
        self._closed = False
        # Frees the pool and the segments if the backend is collected unclosed.
        self._state = {"pool": None, "segments": self._segments}
        # weakref.finalize also runs at interpreter exit.
        self._finalizer = weakref.finalize(self, _release_process_state, self._state)

    @property
    def segment_names(self):
        """Names of the shared memory segments this backend owns now."""
        return [segment.name for segment in self._state["segments"]]

    def _new_segment(self, size):
        if self._closed:
            raise ValueError("the backend is closed")
        segment = shared_memory.SharedMemory(create=True, size=max(1, size))
        self._segments.append(segment)
        return segment

    def prepare_matrix(self, rows, cols, source):
        if self.workers < 2 or rows < 2 or rows * cols < self.min_macs:
            return _RowsMatrix(rows, cols, source)
        created = []

        def segment_factory(size):
            created.append(self._new_segment(size))
            return created[-1]

        with self._lock:
            try:
                return _SharedMatrix(rows, cols, source, segment_factory)
            except BaseException:
                for segment in created:
                    self._segments.remove(segment)
                _free_segments(created)
                raise

    def _io_segment(self, current, size):
        if current is not None and current.size >= size:
            return current
        if current is not None:
            # Workers keep the old segment mapped: restart them so it is freed.
            if self._pool is not None:
                self._pool.shutdown(wait=True)
                self._pool = self._state["pool"] = None
            self._segments.remove(current)
            _free_segments([current])
        return self._new_segment(size)

    def matvec(self, matrix, x, bias=None):
        if len(x) != matrix.cols:
            raise ValueError(f"the vector has {len(x)} values, expected {matrix.cols}")
        if isinstance(matrix, _RowsMatrix):
            result = [sum(map(_mul, row, x)) for row in matrix.row_list]
        else:
            result = self._shared_matvec(matrix, x)
        return result if bias is None else list(map(_add, result, bias))

    def _shared_matvec(self, matrix, x):
        rows, cols = matrix.rows, matrix.cols
        with self._lock:
            if self._closed:
                raise ValueError("the backend is closed")
            self._x = self._io_segment(self._x, cols * 8)
            self._out = self._io_segment(self._out, rows * 8)
            with self._x.buf[:cols * 8] as raw, raw.cast("d") as view:
                view[:] = array.array("d", x)
            if not self._broken:
                self._pool_rows(matrix, rows, cols)
            if self._broken:
                _shared_rows(matrix.segment, matrix.typecode, cols, self._x, self._out, 0, rows)
            with self._out.buf[:rows * 8] as raw, raw.cast("d") as view:
                return view.tolist()

    def _pool_rows(self, matrix, rows, cols):
        try:
            if self._pool is None:
                self._pool = ProcessPoolExecutor(self.workers, mp_context=self._context)
                self._state["pool"] = self._pool
            futures = [self._pool.submit(_process_rows, matrix.name, matrix.typecode, cols,
                                         self._x.name, self._out.name, start, end)
                       for start, end in _row_ranges(rows, self.workers)]
            done = sum(future.result() for future in futures)
        except (BrokenProcessPool, OSError, RuntimeError) as exc:
            get_log().warning("accel.process_unavailable",
                              f"worker processes failed ({exc!r}); computing in this process")
            self._broken = True
            pool, self._pool = self._pool, None
            self._state["pool"] = None
            if pool is not None:
                pool.shutdown(wait=True, cancel_futures=True)
            return
        if done != rows:
            raise AccelError("the worker processes skipped rows")

    def describe(self):
        return {"name": self.name, "fast": False, "workers": self.workers,
                "start_method": self.start_method, "shared_segments": len(self._segments)}

    def close(self):
        with self._lock:
            if self._closed:
                return
            self._closed = True
            self._pool = self._x = self._out = None
        self._finalizer()


# -- the compiled library --------------------------------------------------

_LIBRARIES = {}
_LIBRARY_LOCK = threading.Lock()


def _kernel_source():
    return resources.files(__package__).joinpath(KERNEL_SOURCE).read_bytes()


def _cache_path(path=None):
    if path is None:
        root = os.environ.get(ENV_CACHE)
        if root:
            path = os.path.join(root, "accel")
        else:
            path = os.path.join(os.path.expanduser("~"), ".cache", "wsbuilder", "accel")
    return os.path.abspath(os.fspath(path))


def _check_ancestors(path):
    """Refuse a cache under a directory another user could rename things in."""
    _check_tree(os.path.dirname(path))


def _check_tree(current):
    """Check ``current`` and every directory above it (see :func:`_check_ancestors`)."""
    uid = os.getuid() if hasattr(os, "getuid") else None
    while True:
        info = os.stat(current)
        if uid is not None and info.st_uid not in (0, uid):
            raise AccelError(f"the kernel cache is under {current}, owned by another user")
        if info.st_mode & 0o022 and not info.st_mode & stat.S_ISVTX:
            raise AccelError(f"the kernel cache is under {current}, writable by other users; "
                             f"set {ENV_CACHE} to a private directory")
        parent = os.path.dirname(current)
        if parent == current:
            return
        current = parent


def _make_private_dirs(path):
    """Create ``path`` and its missing parents with mode 0700 (``os.makedirs``
    would give the parents the umask's mode, often group-writable)."""
    missing = []
    current = path
    while not os.path.lexists(current):
        missing.append(current)
        parent = os.path.dirname(current)
        if parent == current:
            break
        current = parent
    for directory in reversed(missing):
        try:
            os.mkdir(directory, 0o700)
        except FileExistsError:
            pass


def cache_directory(path=None):
    """The private directory for compiled kernels, created (mode 0700) if needed.

    Returns its real path. Raises :class:`AccelError` when it is a symlink,
    not a directory, owned by another user or writable by group or others,
    or when a directory above it is owned by another user (other than root)
    or writable by others without the sticky bit.
    """
    path = _cache_path(path)
    try:
        # Check the closest existing directory first: nothing is created under
        # a parent that would be refused.
        existing = path
        while not os.path.lexists(existing) and os.path.dirname(existing) != existing:
            existing = os.path.dirname(existing)
        _check_tree(os.path.realpath(existing if existing != path else os.path.dirname(path)))
        _make_private_dirs(path)
        info = os.lstat(path)
        if stat.S_ISLNK(info.st_mode) or not stat.S_ISDIR(info.st_mode):
            raise AccelError(f"the kernel cache {path} is not a plain directory")
        path = os.path.realpath(path)
        info = os.lstat(path)
        _check_ancestors(path)
    except OSError as exc:
        raise AccelError(f"cannot use the kernel cache {path}: {exc}") from exc
    if hasattr(os, "getuid") and info.st_uid != os.getuid():
        raise AccelError(f"the kernel cache {path} belongs to another user")
    if info.st_mode & 0o022:
        raise AccelError(f"the kernel cache {path} is writable by other users")
    return path


def find_compiler(compiler=None):
    """The C compiler command as a list, or ``None``.

    ``compiler`` (a string or list), else ``$CC`` (used as given, even if it
    does not exist), else the compiler Python was built with, ``cc``, ``gcc``
    or ``clang``.
    """
    if compiler is None:
        compiler = os.environ.get("CC") or None
    if compiler is not None:
        candidates = [compiler]
    else:
        candidates = [sysconfig.get_config_var("CC"), "cc", "gcc", "clang"]
    for candidate in candidates:
        if not candidate:
            continue
        args = shlex.split(candidate) if isinstance(candidate, str) else list(candidate)
        if not args:
            continue
        executable = shutil.which(args[0])
        if executable is not None:
            return [executable, *args[1:]]
    return None


def _library_key(source, command):
    digest = hashlib.sha256()
    try:
        info = os.stat(command[0])
        compiler_id = f"{info.st_size}:{info.st_mtime_ns}"
    except OSError:
        compiler_id = ""
    for part in (source, sysconfig.get_platform(), platform.machine(),
                 sys.implementation.cache_tag or "", "\0".join(command), compiler_id,
                 " ".join(CFLAGS), str(_ABI_VERSION)):
        data = part if isinstance(part, bytes) else str(part).encode("utf-8", "surrogateescape")
        digest.update(len(data).to_bytes(8, "little"))
        digest.update(data)
    return digest.hexdigest()


def _file_sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _private_file(path):
    try:
        info = os.lstat(path)
    except OSError:
        return False
    if not stat.S_ISREG(info.st_mode) or info.st_mode & 0o022:
        return False
    return not hasattr(os, "getuid") or info.st_uid == os.getuid()


def _verified(path, sidecar, key):
    """True when ``path`` is the library this module built for ``key``."""
    if not (_private_file(path) and _private_file(sidecar)):
        return False
    try:
        with open(sidecar, "rb") as handle:
            record = json.loads(handle.read(_MAX_SIDECAR_BYTES + 1))
        return (isinstance(record, dict) and record.get("key") == key
                and record.get("sha256") == _file_sha256(path))
    except (OSError, ValueError):
        return False


def _compile(command, source, directory, path, sidecar, key):
    """Build the library into ``path`` (called with the directory lock held)."""
    # Fixed names under the lock: the source path ends up in the binary.
    stem = os.path.join(directory, f".build-{key[:40]}")
    c_path, so_path, json_path = stem + ".c", stem + ".so", stem + ".json"
    try:
        with open(c_path, "wb") as stream:
            stream.write(source)
        args = [*command, *CFLAGS, "-o", so_path, c_path, "-lm"]
        try:
            result = subprocess.run(args, stdin=subprocess.DEVNULL, capture_output=True,
                                    timeout=COMPILE_TIMEOUT_SECONDS, check=False)
        except (OSError, subprocess.TimeoutExpired) as exc:
            raise AccelError(f"cannot run the C compiler {command[0]}: {exc}") from exc
        if result.returncode != 0:
            detail = result.stderr.decode("utf-8", "replace").strip()[-2000:]
            raise AccelError(f"the C compiler failed ({result.returncode}): {detail}")
        if not os.path.isfile(so_path):
            raise AccelError("the C compiler did not write the library")
        os.chmod(so_path, 0o700)
        digest = _file_sha256(so_path)
        with open(json_path, "w", encoding="utf-8") as stream:
            json.dump({"key": key, "sha256": digest}, stream)
        os.chmod(json_path, 0o600)
        os.replace(so_path, path)
        os.replace(json_path, sidecar)
    finally:
        for temporary in (c_path, so_path, json_path):
            try:
                os.unlink(temporary)
            except FileNotFoundError:
                pass


def _open_library(path):
    try:
        library = ctypes.CDLL(path)
    except OSError as exc:
        raise AccelError(f"cannot load the native kernels {path}: {exc}") from exc
    library.wsb_abi_version.restype = ctypes.c_int
    library.wsb_abi_version.argtypes = []
    if library.wsb_abi_version() != _ABI_VERSION:
        raise AccelError(f"{path} is not the expected kernel version")
    library.wsb_init.restype = None
    library.wsb_init.argtypes = []
    library.wsb_init()
    library.wsb_simd_level.restype = ctypes.c_int
    library.wsb_simd_level.argtypes = []
    pointer, int64 = ctypes.c_void_p, ctypes.c_int64
    library.wsb_pool_create.restype = pointer
    library.wsb_pool_create.argtypes = [ctypes.c_int, int64]
    library.wsb_pool_threads.restype = ctypes.c_int
    library.wsb_pool_threads.argtypes = [pointer]
    library.wsb_pool_destroy.restype = None
    library.wsb_pool_destroy.argtypes = [pointer]
    library.wsb_pool_matvec.restype = ctypes.c_int
    # (handle, simd, dtype, parts, part_ends, part_count, x...): see check_parts in the C.
    library.wsb_pool_matvec.argtypes = [pointer, ctypes.c_int, ctypes.c_int, pointer, pointer,
                                        int64, pointer, pointer, pointer, int64, int64, int64]
    library.wsb_pool_matmul.restype = ctypes.c_int
    library.wsb_pool_matmul.argtypes = [pointer, ctypes.c_int, ctypes.c_int, pointer, pointer,
                                        int64, pointer, int64, pointer, pointer, int64, int64,
                                        int64]
    library.wsb_pool_matmul_q8.restype = ctypes.c_int
    library.wsb_pool_matmul_q8.argtypes = [pointer, ctypes.c_int, ctypes.c_int, pointer, pointer,
                                           int64, pointer, int64, pointer, pointer, int64, int64,
                                           int64]
    library.wsb_pool_attend_heads.restype = ctypes.c_int
    library.wsb_pool_attend_heads.argtypes = [pointer, pointer, pointer, pointer, pointer, int64,
                                              int64, int64, int64, pointer, pointer,
                                              ctypes.c_double, ctypes.c_double, int64]
    library.wsb_matvec.restype = ctypes.c_int
    library.wsb_matvec.argtypes = [ctypes.c_int, ctypes.c_int, pointer, pointer, pointer,
                                   pointer, int64, int64, int64, int64]
    library.wsb_matmul.restype = ctypes.c_int
    library.wsb_matmul.argtypes = [ctypes.c_int, ctypes.c_int, pointer, pointer, int64, pointer,
                                   pointer, int64, int64, int64, int64]
    library.wsb_attend.restype = ctypes.c_int
    library.wsb_attend.argtypes = [pointer, pointer, pointer, pointer, pointer, int64, int64,
                                   int64, int64, ctypes.c_double, ctypes.c_double]
    library.wsb_attend_heads.restype = ctypes.c_int
    library.wsb_attend_heads.argtypes = [pointer, pointer, pointer, pointer, int64, int64, int64,
                                         int64, pointer, pointer, ctypes.c_double,
                                         ctypes.c_double, int64, int64]
    library.wsb_kv_scatter.restype = ctypes.c_int
    library.wsb_kv_scatter.argtypes = [pointer, pointer, int64, int64, int64, int64]
    double, flag = ctypes.c_double, ctypes.c_int
    library.wsb_sum.restype = double
    library.wsb_sum.argtypes = [pointer, int64, flag]
    library.wsb_rms_norm.restype = ctypes.c_int
    library.wsb_rms_norm.argtypes = [pointer, pointer, pointer, int64, int64, double, flag]
    library.wsb_silu.restype = ctypes.c_int
    library.wsb_silu.argtypes = [pointer, pointer, pointer, int64]
    library.wsb_elementwise.restype = ctypes.c_int
    library.wsb_elementwise.argtypes = [flag, pointer, pointer, double, pointer, int64]
    library.wsb_rope.restype = ctypes.c_int
    library.wsb_rope.argtypes = [pointer, pointer, int64, int64, int64, flag, pointer, pointer]
    library.wsb_argmax.restype = int64
    library.wsb_argmax.argtypes = [pointer, int64]
    return library


def load_native_library(*, cache_dir=None, compiler=None):
    """Build (once) and load the C kernels; returns ``(library, path, compiled_now)``.

    Raises :class:`AccelError` when there is no compiler, the build fails,
    the cache directory is unsafe or the library does not load.
    """
    if os.name != "posix" or fcntl is None:
        raise AccelError("the native backend needs a POSIX system with a C compiler")
    command = find_compiler(compiler)
    if command is None:
        raise AccelError("no C compiler found; set CC or install cc, gcc or clang")
    source = _kernel_source()
    key = _library_key(source, command)
    directory = cache_directory(cache_dir)
    with _LIBRARY_LOCK:
        loaded = _LIBRARIES.get((directory, key))
        if loaded is not None:
            return loaded[0], loaded[1], False
        path = os.path.join(directory, f"wsbaccel-{key[:40]}.so")
        sidecar = path + ".json"
        compiled = False
        # The file lock keeps other processes from building or replacing the
        # library between the check and the load.
        lock = os.open(os.path.join(directory, ".lock"),
                       os.O_RDWR | os.O_CREAT | getattr(os, "O_NOFOLLOW", 0), 0o600)
        try:
            fcntl.flock(lock, fcntl.LOCK_EX)
            if not _verified(path, sidecar, key):
                _compile(command, source, directory, path, sidecar, key)
                compiled = True
                if not _verified(path, sidecar, key):
                    raise AccelError(f"the library built in {directory} does not verify")
            library = _open_library(path)
        finally:
            os.close(lock)  # releases the lock
        _LIBRARIES[(directory, key)] = (library, path)
        return library, path, compiled


def _requested_simd(simd):
    if simd is None:
        simd = os.environ.get(ENV_SIMD) or "auto"
    if not isinstance(simd, str) or simd.strip().lower() not in SIMD_LEVELS:
        raise ValueError(f"simd must be one of {', '.join(SIMD_LEVELS)}, not {simd!r}")
    return simd.strip().lower()


_TRUE = ("1", "true", "yes", "on")
_FALSE = ("", "0", "false", "no", "off")


def _requested_fast(fast):
    """``fast`` as a bool; ``None`` reads ``$WSBUILDER_ACCEL_FAST`` (default off)."""
    if fast is None:
        value = os.environ.get(ENV_FAST, "").strip().lower()
        if value in _TRUE:
            return True
        if value in _FALSE:
            return False
        raise ValueError(f"{ENV_FAST} must be one of 1, true, yes, on, 0, false, no, off, "
                         f"not {value!r}")
    if not isinstance(fast, bool):
        raise ValueError(f"fast must be True, False or None, not {fast!r}")
    return fast


def _simd_level(library, requested):
    """The SIMD level name to run: ``requested`` resolved against the CPU."""
    supported = "avx2" if library.wsb_simd_level() >= _SIMD_CODES["avx2"] else "none"
    if requested == "auto":
        return supported
    if requested == "avx2" and supported != "avx2":
        raise AccelError("the AVX2 kernels need an x86-64 CPU with AVX2 and F16C and GCC 5+ "
                         "or Clang")
    return requested


# -- selection -------------------------------------------------------------


def _requested(name):
    if name is None:
        name = os.environ.get(ENV_ACCEL) or "auto"
    if not isinstance(name, str) or name.strip().lower() not in ACCEL_BACKENDS:
        raise ValueError(f"accel must be one of {', '.join(ACCEL_BACKENDS)}, not {name!r}")
    return name.strip().lower()


def create_backend(name=None, *, threads=None, cache_dir=None, compiler=None,
                   start_method=None, fast=None):
    """A backend by name: ``auto`` (default, or ``$WSBUILDER_ACCEL``), ``native``,
    ``process`` or ``python``.

    ``auto`` falls back from ``native`` to ``python`` and logs a warning with
    :func:`wsbuilder.logs.get_log`; ``process`` is used only when asked
    for, because its workers re-import the main script (see
    :class:`ProcessAccel`). An explicit ``native`` that cannot build raises
    :class:`AccelError`. ``threads`` sets the native threads or the worker
    processes.

    ``fast=True`` asks for the inexact int8 mode of the native backend (see
    the module docstring); ``python`` and ``process`` refuse it with
    :class:`ValueError` and ``auto`` falling back to ``python`` runs exact
    (the backend's ``fast`` attribute is then false). ``None`` (the
    default) reads ``$WSBUILDER_ACCEL_FAST``, which only the native backend
    follows.
    """
    name = _requested(name)
    if fast is not None:
        fast = _requested_fast(fast)
        if fast and name in ("python", "process"):
            raise ValueError(f"fast=True needs the native backend, not {name!r}")
    if name == "python":
        return PythonAccel()
    if name == "process":
        return ProcessAccel(workers=threads, start_method=start_method)
    if name == "native":
        return NativeAccel(threads=threads, cache_dir=cache_dir, compiler=compiler, fast=fast)
    try:
        return NativeAccel(threads=threads, cache_dir=cache_dir, compiler=compiler, fast=fast)
    except AccelError as exc:
        get_log().warning("accel.fallback", f"native kernels unavailable ({exc}); using the "
                          "python backend (WSBUILDER_ACCEL=process runs worker processes)")
    return PythonAccel()


def describe(cache_dir=None, compiler=None):
    """What :func:`create_backend` would work with, without compiling or creating files."""
    command = find_compiler(compiler)
    directory = _cache_path(cache_dir)
    cached = None
    if command is not None:
        path = os.path.join(directory,
                            f"wsbaccel-{_library_key(_kernel_source(), command)[:40]}.so")
        cached = path if os.path.exists(path) else None
    return {"requested": os.environ.get(ENV_ACCEL) or "auto", "backends": ACCEL_BACKENDS,
            "simd": os.environ.get(ENV_SIMD) or "auto",
            "fast": os.environ.get(ENV_FAST) or "0",
            "cpu_count": os.cpu_count() or 1, "compiler": command, "cache_dir": directory,
            "cached_library": cached}
