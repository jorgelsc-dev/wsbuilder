import array
import gc
import json
import math
import operator
import os
import random
import signal
import stat
import struct
import sys
import tempfile
import threading
import tomllib
import unittest
import warnings
from concurrent.futures.process import BrokenProcessPool
from multiprocessing import shared_memory
from pathlib import Path
from unittest import mock

from test_graph import (
    QWEN2,
    QWEN3,
    TOKENS,
    graph_logits,
    prefilled,
    random_weights,
    stepped,
    tokenizer_metadata,
    write_gguf,
)
from test_graph_gguf import base_cfg, make_weights, write_mixed_gguf, write_model_gguf
from test_quants import HALF_OFFSETS, RUNTIME_TYPES, random_blocks
from wsbuilder import (
    ByteLanguageModel,
    GraphModel,
    LanguageModel,
    ModelReader,
    ModelStore,
    ModelWriter,
    accel,
    convert_to_graph,
)
from wsbuilder.graph import _StackedTensor
from wsbuilder.weights import DEQUANTIZED_TYPES

ROOT = Path(__file__).resolve().parents[1]
HAS_COMPILER = os.name == "posix" and accel.find_compiler() is not None
MISSING_CC = "/nonexistent/wsbuilder-test-cc"
_saved_cache = None
_cache_dir = None


def setUpModule():
    # Compiled kernels go to a private temporary cache, never to ~/.cache.
    global _saved_cache, _cache_dir
    _cache_dir = tempfile.TemporaryDirectory()
    _saved_cache = os.environ.get(accel.ENV_CACHE)
    os.environ[accel.ENV_CACHE] = _cache_dir.name


def tearDownModule():
    if _saved_cache is None:
        os.environ.pop(accel.ENV_CACHE, None)
    else:
        os.environ[accel.ENV_CACHE] = _saved_cache
    accel._LIBRARIES.clear()
    _cache_dir.cleanup()


def random_rows(rows, cols, seed, typecode="f"):
    rng = random.Random(seed)
    return [array.array(typecode, [rng.uniform(-1.0, 1.0) for _ in range(cols)])
            for _ in range(rows)]


def random_vector(size, seed):
    rng = random.Random(seed)
    return [rng.uniform(-2.0, 2.0) for _ in range(size)]


def reference_attention(q, keys, values, heads, kv_heads, head_dim, start, scale, softcap):
    """The attention of graph.py before the backends, on lists of array rows."""
    group = heads // kv_heads
    result = []
    for head in range(heads):
        query = q[head * head_dim:(head + 1) * head_dim]
        kv = head // group
        scores = [sum(map(operator.mul, query, key)) * scale for key in keys[kv][start:]]
        if softcap is not None:
            scores = [math.tanh(score / softcap) * softcap for score in scores]
        peak = max(scores)
        exps = [math.exp(score - peak) for score in scores]
        total = sum(exps)
        weights = [value / total for value in exps]
        result += [sum(map(operator.mul, weights, column))
                   for column in zip(*values[kv][start:])]
    return result


def kv_cache(kv_heads, head_dim, length, seed):
    rng = random.Random(seed)
    rows = [[[rng.uniform(-1, 1) for _ in range(head_dim)] for _ in range(length)]
            for _ in range(kv_heads)]
    flat = [array.array("d", [value for row in head for value in row]) for head in rows]
    return rows, flat


class _Close(unittest.TestCase):
    def assertVectorClose(self, actual, expected, rows=None, x=None, relative=1e-12):
        """Equal up to the rounding of a different summation order."""
        self.assertEqual(len(actual), len(expected))
        for index, (a, b) in enumerate(zip(actual, expected)):
            scale = abs(b)
            if rows is not None:
                scale = max(scale, sum(abs(w * v) for w, v in zip(rows[index], x)))
            self.assertLessEqual(abs(a - b), relative * scale + 1e-300, f"index {index}")


# -- the python reference -----------------------------------------------------


class TestPythonBackend(_Close):
    def test_matvec_is_the_reference_loop(self):
        backend = accel.PythonAccel()
        rows = random_rows(9, 13, 1)
        x = random_vector(13, 2)
        bias = random_vector(9, 3)
        matrix = backend.prepare_matrix(9, 13, rows)
        expected = [sum(map(operator.mul, row, x)) for row in rows]
        self.assertEqual(backend.matvec(matrix, x), expected)
        self.assertEqual(backend.matvec(matrix, x, backend.prepare_vector(bias)),
                         [value + extra for value, extra in zip(expected, bias)])
        self.assertEqual(matrix.row(4), list(rows[4]))

    def test_matmul_is_matvec_per_vector(self):
        backend = accel.PythonAccel()
        rows = random_rows(9, 13, 1)
        matrix = backend.prepare_matrix(9, 13, rows)
        bias = backend.prepare_vector(random_vector(9, 3))
        xs = [random_vector(13, seed) for seed in range(5)]
        self.assertEqual(backend.matmul(matrix, xs), [backend.matvec(matrix, x) for x in xs])
        self.assertEqual(backend.matmul(matrix, xs, bias),
                         [backend.matvec(matrix, x, bias) for x in xs])
        self.assertEqual(backend.matmul(matrix, []), [])

    def test_attention_is_the_reference(self):
        backend = accel.PythonAccel()
        q = random_vector(4 * 8, 5)
        rows, flat = kv_cache(2, 8, 6, 6)
        for start, softcap in ((0, None), (3, None), (2, 3.0)):
            key_rows = [[array.array("d", row) for row in head] for head in rows]
            expected = reference_attention(q, key_rows, key_rows, 4, 2, 8, start, 0.3, softcap)
            self.assertEqual(backend.attend(q, flat, flat, 4, 2, 8, start, 0.3, softcap),
                             expected)

    def test_bad_shapes(self):
        backend = accel.PythonAccel()
        with self.assertRaises(ValueError):
            backend.prepare_matrix(2, 3, [[1.0, 2.0, 3.0]])
        with self.assertRaises(ValueError):
            backend.prepare_matrix(1, 3, [[1.0, 2.0]])


# -- every backend against the reference -------------------------------------


class _BackendCases:
    """Shared checks (a mixin); subclasses set ``make_backend``."""

    exact = False

    def make_backend(self):
        raise NotImplementedError

    def setUp(self):
        self.backend = self.make_backend()
        self.addCleanup(self.backend.close)
        self.reference = accel.PythonAccel()

    def check(self, rows_count, cols, seed, *, bias=False, typecode="f"):
        rows = random_rows(rows_count, cols, seed, typecode)
        x = random_vector(cols, seed + 1)
        extra = random_vector(rows_count, seed + 2) if bias else None
        expected = self.reference.matvec(self.reference.prepare_matrix(rows_count, cols, rows), x,
                                         extra)
        matrix = self.backend.prepare_matrix(rows_count, cols, rows)
        actual = self.backend.matvec(matrix, x, None if extra is None
                                     else self.backend.prepare_vector(extra))
        if self.exact:
            self.assertEqual(actual, expected)
        else:
            self.assertVectorClose(actual, expected, rows, x)
        self.assertEqual(matrix.row(rows_count - 1), list(rows[-1]))
        return matrix

    def test_matvec_shapes(self):
        for seed, (rows_count, cols) in enumerate(((1, 1), (1, 9), (9, 1), (13, 37), (37, 64),
                                                   (101, 33))):
            with self.subTest(shape=(rows_count, cols)):
                self.check(rows_count, cols, 10 * seed)

    def test_bias_and_float64_rows(self):
        self.check(23, 17, 70, bias=True)
        self.check(23, 17, 80, bias=True, typecode="d")

    def test_wrong_vector_size(self):
        matrix = self.backend.prepare_matrix(3, 4, random_rows(3, 4, 1))
        with self.assertRaises(ValueError):
            self.backend.matvec(matrix, [1.0, 2.0])
        with self.assertRaises(ValueError):
            self.backend.matmul(matrix, [[1.0] * 4, [1.0, 2.0]])

    def assertMatmulIsMatvec(self, matrix, count, seed, bias=None):
        """matmul of ``count`` vectors equals the backend's own matvec, bit for bit."""
        xs = [random_vector(matrix.cols, seed + index) for index in range(count)]
        expected = [self.backend.matvec(matrix, x, bias) for x in xs]
        self.assertEqual(self.backend.matmul(matrix, xs, bias), expected)
        self.assertEqual(self.backend.matmul(matrix, iter(xs), bias), expected)
        # Vectors may be arrays, as matvec accepts them.
        floats = [array.array("f", x) for x in xs]
        self.assertEqual(self.backend.matmul(matrix, floats, bias),
                         [self.backend.matvec(matrix, x, bias) for x in floats])
        self.assertEqual(self.backend.matmul(matrix, [array.array("d", x) for x in xs], bias),
                         expected)

    def test_matmul_equals_matvec(self):
        # Counts below, at and above the native kernel's group of four vectors.
        for seed, (rows_count, cols, typecode) in enumerate(((1, 1, "f"), (9, 1, "f"),
                                                             (13, 37, "f"), (37, 64, "f"),
                                                             (23, 17, "d"))):
            rows = random_rows(rows_count, cols, seed, typecode)
            matrix = self.backend.prepare_matrix(rows_count, cols, rows)
            bias = self.backend.prepare_vector(random_vector(rows_count, seed + 50))
            for count in (1, 3, 4, 5, 9):
                with self.subTest(shape=(rows_count, cols, typecode), count=count):
                    self.assertMatmulIsMatvec(matrix, count, 10 * seed)
                    self.assertMatmulIsMatvec(matrix, count, 10 * seed, bias)
        self.assertEqual(self.backend.matmul(matrix, []), [])

    def test_attention(self):
        q = random_vector(6 * 16, 9)
        _rows, keys = kv_cache(3, 16, 11, 10)
        _rows, values = kv_cache(3, 16, 11, 11)
        for start, softcap in ((0, None), (7, None), (10, None), (3, 2.5)):
            expected = self.reference.attend(q, keys, values, 6, 3, 16, start, 0.25, softcap)
            actual = self.backend.attend(q, keys, values, 6, 3, 16, start, 0.25, softcap)
            if self.exact:
                self.assertEqual(actual, expected)
            else:
                self.assertVectorClose(actual, expected, relative=1e-12)

    def test_attend_batch_equals_attend_per_query(self):
        """Query j over a cache cut at lengths[j]: the backend's attend, bit for bit."""
        for heads, kv_heads, head_dim, softcap in ((6, 3, 16, None), (4, 1, 8, 2.5),
                                                   (2, 2, 4, None), (8, 2, 8, 0.7)):
            length = 13
            _rows, keys = kv_cache(kv_heads, head_dim, length, heads)
            _rows, values = kv_cache(kv_heads, head_dim, length, heads + 1)
            positions = [0, 1, 4, 7, 8, 12]
            for window in (None, 3, 1):
                with self.subTest(heads=heads, kv_heads=kv_heads, window=window):
                    qs = [random_vector(heads * head_dim, 20 + p) for p in positions]
                    starts = [0 if window is None else max(0, p + 1 - window)
                              for p in positions]
                    lengths = [p + 1 for p in positions]
                    expected = [self.backend.attend(
                        q, [rows[:n * head_dim] for rows in keys],
                        [rows[:n * head_dim] for rows in values], heads, kv_heads, head_dim,
                        start, 0.3, softcap) for q, start, n in zip(qs, starts, lengths)]
                    actual = self.backend.attend_batch(qs, keys, values, heads, kv_heads,
                                                       head_dim, starts, lengths, 0.3, softcap)
                    self.assertEqual([list(row) for row in actual],
                                     [list(row) for row in expected])

    def test_attend_batch_checks_the_positions(self):
        q = random_vector(4 * 8, 1)
        _rows, keys = kv_cache(2, 8, 5, 2)
        for starts, lengths in (([0], [6]), ([2], [2]), ([-1], [3]), ([0, 0], [3]),
                                ([0], [0]), ([True], [3])):
            with self.subTest(starts=starts, lengths=lengths), self.assertRaises(ValueError):
                self.backend.attend_batch([q] * len(starts), keys, keys, 4, 2, 8, starts,
                                          lengths, 0.5, None)
        with self.assertRaises(ValueError):
            self.backend.attend_batch([q[:-1]], keys, keys, 4, 2, 8, [0], [5], 0.5, None)

    def test_append_kv_equals_slicing_per_head(self):
        kv_heads, head_dim = 3, 4
        tokens = [random_vector(kv_heads * head_dim, seed) for seed in range(5)]
        expected = [array.array("d", random_vector(2 * head_dim, 90 + h)) for h in range(3)]
        for vectors in (tokens, [array.array("d", t) for t in tokens]):
            keys = [array.array("d", rows) for rows in expected]
            values = [array.array("d", rows) for rows in expected]
            self.backend.append_kv(keys, values, vectors, vectors[::-1], kv_heads, head_dim)
            for head in range(kv_heads):
                part = slice(head * head_dim, (head + 1) * head_dim)
                self.assertEqual(list(keys[head]), list(expected[head]) + [
                    value for token in tokens for value in token[part]])
                self.assertEqual(list(values[head]), list(expected[head]) + [
                    value for token in tokens[::-1] for value in token[part]])
            self.backend.append_kv(keys, values, [], [], kv_heads, head_dim)
            self.assertEqual(len(keys[0]), 7 * head_dim)
        with self.assertRaises(ValueError):
            self.backend.append_kv(keys, values, [tokens[0][:-1]], [tokens[0]], kv_heads,
                                   head_dim)
        self.assertEqual(len(keys[0]), 7 * head_dim)  # a refused call appends nothing

    def test_attention_shapes_are_checked(self):
        q = random_vector(4 * 8, 1)
        _rows, keys = kv_cache(2, 8, 5, 2)
        bad_calls = [
            (q[:-1], keys, keys, 4, 2, 8, 0),      # short query
            (q, keys, keys, 4, 3, 8, 0),           # heads not a multiple of kv_heads
            (q, keys, keys, 4, 0, 8, 0),           # no kv heads
            (q, keys[:1], keys[:1], 4, 2, 8, 0),   # missing KV head
            (q, keys, keys, 4, 2, 8, -1),          # negative start
            (q, keys, keys, 4, 2, 8, 5),           # nothing to attend
            (q, [keys[0], keys[1][:-1]], keys, 4, 2, 8, 0),  # ragged cache
        ]
        for args in bad_calls:
            with self.subTest(args=args[3:]), self.assertRaises(ValueError):
                self.backend.attend(*args, 0.5, None)

    def test_close_while_another_thread_multiplies(self):
        rows = random_rows(64, 64, 3)
        matrix = self.backend.prepare_matrix(64, 64, rows)
        x = random_vector(64, 4)
        started = threading.Event()
        outcome = []

        def work():
            try:
                while True:
                    self.backend.matvec(matrix, x)
                    started.set()
            except ValueError as exc:  # closed: a clean error, no hang
                outcome.append(exc)
            except BaseException as exc:  # noqa: BLE001 - reported below
                outcome.append(exc)
            finally:
                started.set()

        thread = threading.Thread(target=work)
        thread.start()
        self.assertTrue(started.wait(30))
        self.backend.close()
        thread.join(30)
        self.assertFalse(thread.is_alive())
        self.assertEqual(len(outcome), 1)
        self.assertIsInstance(outcome[0], ValueError)


@unittest.skipUnless(HAS_COMPILER, "no C compiler")
class TestNativeBackend(_BackendCases, _Close):
    def make_backend(self):
        # Five threads and one range per row: the ranges do not divide evenly.
        return accel.NativeAccel(threads=5, chunk_macs=1)

    def test_threaded_matvec_after_close_raises(self):
        matrix = self.backend.prepare_matrix(8, 8, random_rows(8, 8, 1))
        self.backend.close()
        with self.assertRaises(ValueError):
            self.backend.matvec(matrix, random_vector(8, 2))

    def test_single_range_products_after_close_raise(self):
        # Products that run in the calling thread must still honor close(),
        # both because there is one thread and because the work is small.
        for threads, chunk_macs in ((1, 1), (4, 10**9)):
            with self.subTest(threads=threads, chunk_macs=chunk_macs):
                backend = accel.NativeAccel(threads=threads, chunk_macs=chunk_macs)
                matrix = backend.prepare_matrix(2, 3, random_rows(2, 3, 1))
                x = random_vector(3, 2)
                backend.close()
                with self.assertRaisesRegex(ValueError, "backend is closed"):
                    backend.matvec(matrix, x)
                with self.assertRaisesRegex(ValueError, "backend is closed"):
                    backend.matmul(matrix, [x])
                with self.assertRaisesRegex(ValueError, "backend is closed"):
                    backend.matmul(matrix, [])

    def test_close_waits_for_products_in_progress(self):
        # close() must not stop the pool (and free it) under a running product.
        matrix = self.backend.prepare_matrix(8, 8, random_rows(8, 8, 1))
        _rows, keys = kv_cache(2, 8, 5, 2)
        q = random_vector(4 * 8, 3)
        for name in ("_matvec", "_matmul", "_attend_heads"):
            with self.subTest(kernel=name):
                backend = accel.NativeAccel(threads=3, chunk_macs=1)
                self.addCleanup(backend.close)
                kernel = getattr(backend, name)
                entered, release, closed = threading.Event(), threading.Event(), threading.Event()
                results, released = [], []

                def slow(*args, kernel=kernel, entered=entered, release=release,
                         released=released):
                    entered.set()
                    released.append(release.wait(30))
                    return kernel(*args)

                def call(backend=backend, name=name, results=results):
                    if name == "_matvec":
                        results.append(backend.matvec(matrix, random_vector(8, 2)))
                    elif name == "_matmul":
                        results.append(backend.matmul(matrix, [random_vector(8, 2)] * 3))
                    else:
                        results.append(backend.attend(q, keys, keys, 4, 2, 8, 0, 0.5, None))

                def close(backend=backend, closed=closed):
                    backend.close()
                    closed.set()

                with mock.patch.object(backend, name, slow):
                    caller = threading.Thread(target=call)
                    caller.start()
                    self.assertTrue(entered.wait(30))
                    closer = threading.Thread(target=close)
                    closer.start()
                    self.assertFalse(closed.wait(0.2))  # still waiting for the product
                    release.set()
                    caller.join(30)
                    closer.join(30)
                self.assertTrue(closed.is_set())
                self.assertEqual(released, [True])
                self.assertEqual(len(results), 1)
                self.assertFalse(backend._finalizer.alive)
                with self.assertRaises(ValueError):
                    backend.matvec(matrix, random_vector(8, 2))
                with self.assertRaises(ValueError):
                    backend.attend(q, keys, keys, 4, 2, 8, 0, 0.5, None)
                backend.close()  # idempotent

    def test_close_from_inside_a_call_does_not_wait_for_itself(self):
        # A signal handler may close the backend while its own thread is in a
        # product: close() returns at once and the call stops the pool after.
        matrix = self.backend.prepare_matrix(8, 8, random_rows(8, 8, 1))
        x = random_vector(8, 2)
        expected = list(self.backend.matvec(matrix, x))
        backend = accel.NativeAccel(threads=3, chunk_macs=1)
        self.addCleanup(backend.close)
        kernel = backend._matvec
        results, alive = [], []

        def closing(*args):
            backend.close()
            alive.append(backend._finalizer.alive)  # not stopped under the call
            return kernel(*args)

        def call():
            with mock.patch.object(backend, "_matvec", closing):
                results.append(list(backend.matvec(matrix, x)))

        caller = threading.Thread(target=call)
        caller.start()
        caller.join(30)
        self.assertFalse(caller.is_alive())  # no deadlock
        self.assertEqual(results, [expected])
        self.assertEqual(alive, [True])
        self.assertFalse(backend._finalizer.alive)  # stopped by the call's exit
        with self.assertRaises(ValueError):
            backend.matvec(matrix, x)
        backend.close()

    def test_matmul_errors(self):
        matrix = self.backend.prepare_matrix(8, 8, random_rows(8, 8, 1))
        with self.assertRaises(ValueError):
            self.backend.matmul(matrix, [random_vector(8, 1)], [1.0])  # short bias
        self.backend.close()
        with self.assertRaises(ValueError):
            self.backend.matmul(matrix, [random_vector(8, 2)] * 3)

    def test_single_thread(self):
        self.backend.close()
        self.backend = accel.NativeAccel(threads=1)
        self.check(37, 64, 3, bias=True)
        self.assertEqual(self.backend.describe()["threads"], 1)
        matrix = self.backend.prepare_matrix(37, 64, random_rows(37, 64, 4))
        self.assertMatmulIsMatvec(matrix, 6, 5, self.backend.prepare_vector(random_vector(37, 6)))

    def test_matmul_of_every_dtype_equals_matvec(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        rng = random.Random(6)
        writer = ModelWriter(architecture="test")
        shapes = {}
        # Plain types with a width that is not a multiple of 8 (the kernels' tail).
        for dtype in ("F32", "F16", "BF16", "F64"):
            values = [rng.uniform(-1, 1) for _ in range(11 * 37)]
            writer.add_tensor(dtype, values, shape=[11, 37], dtype=dtype, encoding="base64")
            shapes[dtype] = (11, 37)
        writer.add_tensor("json", [rng.uniform(-1, 1) for _ in range(11 * 37)], shape=[11, 37],
                          dtype="F32")
        shapes["json"] = (11, 37)
        for dtype in RUNTIME_TYPES:
            block = DEQUANTIZED_TYPES[dtype][0]
            cols = 2 * block if block == 256 else 96
            writer.add_tensor_bytes(dtype, random_blocks(dtype, 7 * cols // block, rng),
                                    shape=[7, cols], dtype=dtype)
            shapes[dtype] = (7, cols)
        path = writer.write(os.path.join(directory.name, "w.ndjson"))
        single = accel.NativeAccel(threads=1)
        self.addCleanup(single.close)
        with ModelReader(path) as reader:
            for name, (rows_count, cols) in shapes.items():
                tensor = reader.tensor(name)
                for backend in (self.backend, single):  # rows split over threads, or not
                    matrix = backend.prepare_matrix(rows_count, cols, tensor)
                    if name != "json":
                        self.assertEqual(matrix.dtype, name)  # the file's own bytes
                    bias = backend.prepare_vector(random_vector(rows_count, 3))
                    for count in (1, 3, 4, 9):
                        xs = [random_vector(cols, 10 + index) for index in range(count)]
                        with self.subTest(dtype=name, threads=backend.threads, count=count):
                            self.assertEqual(backend.matmul(matrix, xs),
                                             [backend.matvec(matrix, x) for x in xs])
                            self.assertEqual(backend.matmul(matrix, xs, bias),
                                             [backend.matvec(matrix, x, bias) for x in xs])

    def test_tensor_dtypes_keep_their_bytes(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        rng = random.Random(4)
        rows_count, cols = 7, 64
        writer = ModelWriter(architecture="test")
        values = [rng.uniform(-1, 1) for _ in range(rows_count * cols)]
        writer.add_tensor("f32", values, shape=[rows_count, cols], dtype="F32",
                          encoding="base64")
        writer.add_tensor("f16", values, shape=[rows_count, cols], dtype="F16",
                          encoding="base64")
        writer.add_tensor("bf16", values, shape=[rows_count, cols], dtype="BF16",
                          encoding="base64")
        writer.add_tensor("f64", values, shape=[rows_count, cols], dtype="F64",
                          encoding="base64")
        writer.add_tensor("json", values, shape=[rows_count, cols], dtype="F32")
        blocks = rows_count * cols // 32
        q8 = b"".join(struct.pack("<e", rng.uniform(0.001, 0.05))
                      + bytes(rng.randrange(256) for _ in range(32)) for _ in range(blocks))
        q4 = b"".join(struct.pack("<e", rng.uniform(0.001, 0.05))
                      + bytes(rng.randrange(256) for _ in range(16)) for _ in range(blocks))
        writer.add_tensor_bytes("q8", q8, shape=[rows_count, cols], dtype="Q8_0")
        writer.add_tensor_bytes("q4", q4, shape=[rows_count, cols], dtype="Q4_0")
        path = writer.write(os.path.join(directory.name, "w.ndjson"))
        x = random_vector(cols, 5)
        with ModelReader(path) as reader:
            for name in ("f32", "f16", "bf16", "f64", "json", "q8", "q4"):
                with self.subTest(dtype=name):
                    tensor = reader.tensor(name)
                    rows = list(tensor.row_arrays())
                    matrix = self.backend.prepare_matrix(rows_count, cols, tensor)
                    if name in ("q8", "q4", "f16", "bf16"):
                        self.assertEqual(matrix.nbytes, len(tensor.raw()))
                        self.assertEqual(matrix.part_count, 1)
                    expected = self.reference.matvec(
                        self.reference.prepare_matrix(rows_count, cols, rows), x)
                    self.assertVectorClose(self.backend.matvec(matrix, x), expected, rows, x)
                    self.assertEqual(matrix.row(3), rows[3].tolist())


class TestProcessBackend(_BackendCases, _Close):
    exact = True  # the workers run the reference loop on the same values

    def make_backend(self):
        return accel.ProcessAccel(workers=3, min_macs=0)

    def test_small_matrices_stay_local(self):
        backend = accel.ProcessAccel(workers=3)
        self.addCleanup(backend.close)
        backend.prepare_matrix(4, 4, random_rows(4, 4, 1))
        self.assertEqual(backend.segment_names, [])

    def test_close_unlinks_every_segment(self):
        self.check(31, 40, 1)
        self.check(64, 50, 2)  # larger: the vector and result segments grow
        names = self.backend.segment_names
        self.assertGreaterEqual(len(names), 4)
        self.backend.close()
        self.backend.close()
        self.assertEqual(self.backend.segment_names, [])
        for name in names:
            with self.assertRaises(FileNotFoundError):
                shared_memory.SharedMemory(name=name)
        with self.assertRaises(ValueError):
            self.backend.prepare_matrix(8, 8, random_rows(8, 8, 1))

    def test_failed_prepare_unlinks_its_segment(self):
        rows = random_rows(9, 21, 1) + [array.array("f", [1.0])]  # ragged last row
        created = []
        real = accel.shared_memory.SharedMemory

        def tracking(*args, **kwargs):
            created.append(real(*args, **kwargs))
            return created[-1]

        with mock.patch.object(accel.shared_memory, "SharedMemory", side_effect=tracking):
            with self.assertRaises(ValueError):
                self.backend.prepare_matrix(10, 21, rows)
        self.assertEqual(len(created), 1)
        self.assertEqual(self.backend.segment_names, [])
        with self.assertRaises(FileNotFoundError):
            real(name=created[0].name)

    def test_collected_backend_frees_its_segments(self):
        backend = accel.ProcessAccel(workers=2, min_macs=0)
        matrix = backend.prepare_matrix(9, 21, random_rows(9, 21, 2))
        backend.matvec(matrix, random_vector(21, 3))
        names = backend.segment_names
        del backend, matrix
        gc.collect()
        for name in names:
            with self.assertRaises(FileNotFoundError):
                shared_memory.SharedMemory(name=name)

    def test_spawn_start_method(self):
        backend = accel.ProcessAccel(workers=2, start_method="spawn", min_macs=0)
        self.addCleanup(backend.close)
        self.assertEqual(backend.start_method, "spawn")
        rows = random_rows(9, 21, 6)
        x = random_vector(21, 7)
        expected = [sum(map(operator.mul, row, x)) for row in rows]
        self.assertEqual(backend.matvec(backend.prepare_matrix(9, 21, rows), x), expected)

    def test_broken_pool_computes_locally(self):
        rows = random_rows(9, 21, 8)
        x = random_vector(21, 9)
        expected = [sum(map(operator.mul, row, x)) for row in rows]
        matrix = self.backend.prepare_matrix(9, 21, rows)
        log = mock.Mock()
        with mock.patch.object(accel, "ProcessPoolExecutor",
                               side_effect=BrokenProcessPool("no workers")), \
                mock.patch.object(accel, "get_log", return_value=log):
            self.assertEqual(self.backend.matvec(matrix, x), expected)
            self.assertEqual(self.backend.matvec(matrix, x), expected)
        log.warning.assert_called_once()
        self.assertEqual(log.warning.call_args.args[0], "accel.process_unavailable")


# -- graph models on each backend --------------------------------------------


class TestGraphModels(_Close):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.directory = directory.name
        weights = random_weights(QWEN3)
        plain = write_gguf(os.path.join(self.directory, "f32.gguf"), QWEN3, weights)
        self.f32 = convert_to_graph(plain, os.path.join(self.directory, "f32"))
        self.f16 = convert_to_graph(plain, os.path.join(self.directory, "f16"), dtype="F16")
        gguf = write_gguf(os.path.join(self.directory, "m.gguf"), QWEN3, weights,
                          q8_tensor="blk.0.ffn_down.weight")
        self.q8 = convert_to_graph(gguf, os.path.join(self.directory, "q8"))

    def load(self, path, accel_option, **options):
        model = GraphModel.load(path, accel=accel_option, **options)
        self.addCleanup(model.close)
        return model

    def compare(self, accel_option, *, exact=False):
        for path in (self.f32, self.f16, self.q8):
            with self.subTest(model=os.path.basename(path)):
                reference = self.load(path, "python")
                model = self.load(path, accel_option)
                expected = graph_logits(reference, TOKENS)
                actual = graph_logits(model, TOKENS)
                for row, ref in zip(actual, expected):
                    if exact:
                        self.assertEqual(row, ref)
                    else:
                        # Relative to the largest logit: summation order only.
                        scale = max(1.0, max(abs(value) for value in ref))
                        worst = max(abs(a - b) for a, b in zip(row, ref))
                        self.assertLessEqual(worst, 1e-9 * scale)
                prompt = TOKENS[:4]
                self.assertEqual(model.generate(prompt, max_tokens=5, temperature=0),
                                 reference.generate(prompt, max_tokens=5, temperature=0))
                self.assertEqual(self._greedy(model, prompt), self._greedy(reference, prompt))

    @staticmethod
    def _greedy(model, prompt, count=6):
        cache = model.new_cache()
        logits = None
        for position, token in enumerate(prompt):
            logits = model.forward(token, position, cache)
        out = []
        for _ in range(count):
            token = max(range(len(logits)), key=logits.__getitem__)
            out.append(token)
            logits = model.forward(token, cache.length, cache)
        return out

    @unittest.skipUnless(HAS_COMPILER, "no C compiler")
    def test_native_vector_ops_give_the_same_doubles(self):
        fast = accel.NativeAccel(threads=3)
        plain = accel.NativeAccel(threads=3, vector_ops=False)
        self.addCleanup(fast.close)
        self.addCleanup(plain.close)
        self.assertTrue(fast.vector_ops)
        for path in (self.f32, self.f16, self.q8):
            with self.subTest(model=os.path.basename(path)):
                model, reference = self.load(path, fast), self.load(path, plain)
                self.assertEqual(graph_logits(model, TOKENS), graph_logits(reference, TOKENS))
                cache, other = model.new_cache(), reference.new_cache()
                model._prefill(TOKENS[:-1], cache)
                reference._prefill(TOKENS[:-1], other)
                self.assertEqual(model.forward(TOKENS[-1], cache.length, cache),
                                 reference.forward(TOKENS[-1], other.length, other))
                self.assertEqual(cache.slots, other.slots)
                for options in ({"temperature": 0}, {"temperature": 0.9, "seed": 4}):
                    self.assertEqual(model.generate(TOKENS[:4], max_tokens=6, **options),
                                     reference.generate(TOKENS[:4], max_tokens=6, **options))

    def edit_spec(self, change):
        with open(self.f32) as handle:
            spec = json.load(handle)
        change(spec["graph"]["blocks"]["ops"])
        with open(self.f32, "w") as handle:
            json.dump(spec, handle)

    @unittest.skipUnless(HAS_COMPILER, "no C compiler")
    def test_silu_then_mul_runs_as_one_op_when_it_can(self):
        fast = accel.NativeAccel(threads=1)
        plain = accel.NativeAccel(threads=1, vector_ops=False)
        self.addCleanup(fast.close)
        self.addCleanup(plain.close)

        def check(fused):
            with open(self.f32) as handle:
                spec_ops = len(json.load(handle)["graph"]["blocks"]["ops"])
            # Without the linear fusion, so that only silu/mul change the count.
            model = self.load(self.f32, fast, fuse=False)
            reference = self.load(self.f32, plain, fuse=False)
            self.assertEqual(len(model._blocks[0]), spec_ops - fused)
            self.assertEqual(len(reference._blocks[0]), spec_ops)
            self.assertEqual(graph_logits(model, TOKENS), graph_logits(reference, TOKENS))

        check(1)  # silu g -> g, mul g u -> g: g is written again

        def rename(ops):  # mul writes h; nothing else reads g
            index = next(i for i, op in enumerate(ops) if op["op"] == "mul")
            ops[index]["out"] = "h2"
            ops[index + 1]["in"] = ["h2"]
        self.edit_spec(rename)
        check(1)

        def read_later(ops):  # a later op reads g: both ops run
            index = next(i for i, op in enumerate(ops) if op["op"] == "mul")
            ops.insert(index + 2, {"op": "scale", "in": ["g"], "out": "unused", "value": 2.0})
        self.edit_spec(read_later)
        check(0)

        def with_layers(ops):  # 'layers' on either op: no fusion
            index = next(i for i, op in enumerate(ops) if op["op"] == "mul")
            del ops[index + 2]
            ops[index]["layers"] = [0, 1]
        self.edit_spec(with_layers)
        check(0)

        def square(ops):  # mul g g is not silu(a) * b
            index = next(i for i, op in enumerate(ops) if op["op"] == "mul")
            del ops[index]["layers"]
            ops[index]["in"] = ["g", "g"]
        self.edit_spec(square)
        check(0)

    def test_python_backend_keeps_the_python_ops(self):
        model = self.load(self.f32, "python")
        self.assertIsInstance(model.forward(TOKENS[0], 0, model.new_cache()), list)
        self.assertIs(model._argmax, accel.ref_argmax)

    @unittest.skipUnless(HAS_COMPILER, "no C compiler")
    def test_forward_returns_a_list_with_every_backend(self):
        model = self.load(self.f32, "native")
        cache = model.new_cache()
        self.assertIsInstance(model._step(TOKENS[0], 0, model.new_cache(), True), array.array)
        self.assertIsInstance(model.forward(TOKENS[0], 0, cache), list)

    def batched_equals_stepped(self, model, tokens):
        expected_cache = model.new_cache()
        expected = [model.forward(token, position, expected_cache)
                    for position, token in enumerate(tokens)]
        for batch in (1, 3, 5, 32):
            for offset in (0, 4):
                with self.subTest(batch=batch, offset=offset), \
                        mock.patch("wsbuilder.graph.PREFILL_BATCH", batch):
                    cache = model.new_cache()
                    for position, token in enumerate(tokens[:offset]):
                        model.forward(token, position, cache)
                    model._prefill(tokens[offset:-1], cache)
                    logits = model.forward(tokens[-1], cache.length, cache)
                    self.assertEqual(logits, expected[-1])
                    self.assertEqual(cache.slots, expected_cache.slots)

    def test_batched_attention_equals_stepping(self):
        tokens = TOKENS + TOKENS[::-1]  # 18 tokens: batches that do not divide them
        backends = [accel.PythonAccel()]
        if HAS_COMPILER:
            backends += [accel.NativeAccel(threads=3, chunk_macs=1), accel.NativeAccel(threads=1)]
        for backend in backends:
            self.addCleanup(backend.close)
        for window, softcap in ((None, None), (3, 2.0)):
            def change(ops, window=window, softcap=softcap):
                for op in ops:
                    if op["op"] == "attention":
                        op.pop("sliding_window", None)
                        op.pop("logit_softcap", None)
                        if window is not None:
                            op.update(sliding_window=window, logit_softcap=softcap)
            self.edit_spec(change)
            for backend in backends:
                with self.subTest(backend=backend.name, threads=getattr(backend, "threads", 1),
                                  window=window):
                    model = self.load(self.f32, backend)
                    attention = [run for run in model._blocks[0] if hasattr(run, "batch")]
                    # q/k/v, o, gate/up and down (fused) + attention
                    self.assertEqual(len(attention), 5)
                    self.batched_equals_stepped(model, tokens)

    @unittest.skipUnless(HAS_COMPILER, "no C compiler")
    def test_native_attention_is_the_per_head_kernel(self):
        """One call for every head gives the doubles of one wsb_attend per KV head."""
        backend = accel.NativeAccel(threads=4, chunk_macs=1)
        self.addCleanup(backend.close)
        heads, kv_heads, head_dim, length = 8, 2, 16, 40
        _rows, keys = kv_cache(kv_heads, head_dim, length, 1)
        _rows, values = kv_cache(kv_heads, head_dim, length, 2)
        q = array.array("d", random_vector(heads * head_dim, 3))
        for start, softcap in ((0, None), (25, None), (39, 3.0)):
            group = heads // kv_heads
            expected = array.array("d", bytes(8 * heads * head_dim))
            scores = array.array("d", bytes(8 * length))
            stride = group * head_dim * 8
            for kv in range(kv_heads):
                self.assertEqual(backend._attend(
                    q.buffer_info()[0] + kv * stride, keys[kv].buffer_info()[0],
                    values[kv].buffer_info()[0], expected.buffer_info()[0] + kv * stride,
                    scores.buffer_info()[0], group, head_dim, start, length, 0.25,
                    0.0 if softcap is None else softcap), 0)
            self.assertEqual(backend.attend(q, keys, values, heads, kv_heads, head_dim, start,
                                            0.25, softcap), expected)

    def test_python_backend_name(self):
        model = self.load(self.f32, "python")
        self.assertEqual(model.accel_name, "python")

    @unittest.skipUnless(HAS_COMPILER, "no C compiler")
    def test_native_logits_and_greedy_generation(self):
        backend = accel.NativeAccel(threads=3, chunk_macs=1)
        self.addCleanup(backend.close)
        self.compare(backend)
        self.assertEqual(self.load(self.f32, "native").accel_name, "native")

    def test_process_logits_are_exact(self):
        backend = accel.ProcessAccel(workers=2, min_macs=0)
        self.addCleanup(backend.close)
        self.compare(backend, exact=True)
        self.assertTrue(backend.segment_names)

    def test_close_frees_an_owned_backend_only(self):
        model = GraphModel.load(self.f32, accel="process")
        backend = model.accel
        model.close()
        model.close()
        self.assertTrue(backend._closed)
        with self.assertRaises(ValueError):
            model.forward(1, 0, model.new_cache())
        shared = accel.PythonAccel()
        shared.close = mock.Mock()
        GraphModel.load(self.f32, accel=shared).close()
        shared.close.assert_not_called()

    def test_environment_selects_the_backend(self):
        with mock.patch.dict(os.environ, {accel.ENV_ACCEL: "python"}):
            self.assertEqual(self.load(self.f32, None).accel_name, "python")
        with self.assertRaises(ValueError):
            GraphModel.load(self.f32, accel="gpu")


# -- element-wise ops in C ------------------------------------------------------


SPECIAL_VALUES = [math.inf, -math.inf, math.nan, -0.0, 0.0, -700.0, -700.0000000000001,
                  -699.9999999999999, -745.2, -1e308, 1e308, 5e-324, -5e-324, 709.8, 710.0,
                  -1e-320, 37.5, -37.5]


def mixed_vector(size, seed):
    """Ordinary, huge, tiny and opposite values that make sums cancel."""
    rng = random.Random(seed)
    values = []
    for _ in range(size):
        kind = rng.randrange(4)
        if kind == 0:
            values.append(rng.uniform(-3.0, 3.0))
        elif kind == 1:
            values.append(rng.choice((-1.0, 1.0)) * 10.0 ** rng.uniform(-150, 150))
        elif kind == 2:
            values.append(rng.choice((1e16, -1e16, 2.0 ** 53, -(2.0 ** 53), 1.0, -0.0)))
        else:
            values.append(rng.uniform(-1e-3, 1e-3))
    return values


@unittest.skipUnless(HAS_COMPILER, "no C compiler")
class TestVectorOps(unittest.TestCase):
    def setUp(self):
        self.backend = accel.NativeAccel(threads=2)
        self.addCleanup(self.backend.close)

    def assertSameDoubles(self, actual, expected):
        self.assertIsInstance(actual, array.array)
        self.assertEqual(len(actual), len(expected))
        for index, (a, b) in enumerate(zip(actual, expected)):
            if math.isnan(b):
                self.assertTrue(math.isnan(a), f"index {index}: {a} is not NaN")
            else:
                self.assertEqual(struct.pack("<d", a), struct.pack("<d", b),
                                 f"index {index}: {a!r} != {b!r}")

    def vectors(self):
        yield from (mixed_vector(size, seed) for seed, size in enumerate((1, 2, 7, 64, 1001)))
        yield [random.Random(5).uniform(-1, 1) for _ in range(512)]

    def test_every_op_is_enabled_and_bound(self):
        self.assertEqual(self.backend.vector_ops, accel.VECTOR_OPS)
        self.assertEqual(self.backend.describe()["vector_ops"], list(accel.VECTOR_OPS))
        for name in accel.VECTOR_OPS:
            self.assertIsNotNone(getattr(self.backend, name, None), name)
        self.assertFalse(hasattr(accel.PythonAccel(), "rms_norm"))
        plain = accel.NativeAccel(vector_ops=False)
        self.addCleanup(plain.close)
        self.assertEqual(plain.vector_ops, ())
        self.assertIsNone(getattr(plain, "silu", None))

    def test_sum_follows_this_python(self):
        self.assertEqual(self.backend.compensated, int(sys.version_info >= (3, 12)))
        cases = list(self.vectors()) + [
            [1e100, 1.0, -1e100], [0.1] * 10, [-0.0], [-0.0, -0.0], [1.0, -0.0],
            [math.inf, 1.0], [math.inf, -math.inf], [1e308, 1e308, -1e308],
            [2.0 ** 53, 1.0, 1.0, -(2.0 ** 53)], [math.nan, 1.0], SPECIAL_VALUES]
        for values in cases:
            expected = sum(values)
            actual = self.backend.python_sum(values)
            if math.isnan(expected):
                self.assertTrue(math.isnan(actual), values)
            else:
                self.assertEqual(struct.pack("<d", actual), struct.pack("<d", expected), values)

    def test_norms(self):
        rng = random.Random(3)
        for x in self.vectors():
            for eps in (1e-6, 1e-5, 2.0 ** -20):
                weight = [rng.uniform(-2, 2) for _ in x]
                self.assertSameDoubles(self.backend.rms_norm(x, weight, eps),
                                       accel.ref_rms_norm(x, weight, eps))
                head_dim = 8 if len(x) % 8 == 0 else len(x)
                weight = weight[:head_dim]
                self.assertSameDoubles(self.backend.head_rms_norm(x, weight, eps, head_dim),
                                       accel.ref_head_rms_norm(x, weight, eps, head_dim))
        for bad in ([], [1.0, 2.0, 3.0]):
            with self.assertRaises(ValueError):
                self.backend.head_rms_norm(bad, [1.0, 1.0], 1e-6, 2)
        # Squares that overflow or vanish, and non-finite inputs.
        for x in ([1e200, 1.0, -1e200], [1e-200, -1e-200], [math.inf, 1.0], [math.nan, 2.0]):
            self.assertSameDoubles(self.backend.rms_norm(x, [0.5] * len(x), 1e-6),
                                   accel.ref_rms_norm(x, [0.5] * len(x), 1e-6))

    def test_silu_swiglu_and_elementwise(self):
        rng = random.Random(4)
        for x in [*self.vectors(), SPECIAL_VALUES]:
            other = [rng.uniform(-3, 3) for _ in x]
            self.assertSameDoubles(self.backend.silu(x), accel.ref_silu(x))
            for a, b in ((x, other), (other, x), (x, x), (SPECIAL_VALUES, SPECIAL_VALUES[::-1])):
                b = b[:len(a)]
                a = a[:len(b)]
                self.assertSameDoubles(self.backend.swiglu(a, b), accel.ref_swiglu(a, b))
                self.assertSameDoubles(self.backend.add(a, b), accel.ref_add(a, b))
                self.assertSameDoubles(self.backend.mul(a, b), accel.ref_mul(a, b))
            for factor in (0.125, -3.0, 1e300, -0.0):
                self.assertSameDoubles(self.backend.scale(x, factor), accel.ref_scale(x, factor))
        with self.assertRaises(ValueError):
            self.backend.add([1.0], [1.0, 2.0])
        self.assertEqual(len(self.backend.silu([])), 0)

    def test_rope(self):
        rng = random.Random(6)
        for head_dim, half, heads in ((8, 4, 3), (8, 2, 2), (16, 3, 1), (2, 1, 5), (4, 0, 2)):
            x = mixed_vector(head_dim * heads, head_dim)
            angles = [rng.uniform(-50, 50) for _ in range(half)]
            cos = array.array("d", [math.cos(a) * 1.1 for a in angles])
            sin = array.array("d", [math.sin(a) * 1.1 for a in angles])
            for interleaved in (False, True):
                args = (x, cos, sin, head_dim, half, interleaved)
                self.assertSameDoubles(self.backend.rope(*args), accel.ref_rope(*args))
        with self.assertRaises(ValueError):
            self.backend.rope([1.0] * 6, [1.0], [0.0], 4, 1, False)

    def test_argmax(self):
        for x in [*self.vectors(), SPECIAL_VALUES, [math.nan, 1.0, 2.0], [1.0, math.nan, 0.5],
                  [2.0, 2.0, 1.0], [-math.inf, -math.inf], [-0.0, 0.0], [0.0, -0.0]]:
            self.assertEqual(self.backend.argmax(x), accel.ref_argmax(x), x)
        with self.assertRaises(ValueError):
            self.backend.argmax([])

    def test_vectors_stay_arrays_without_copies(self):
        matrix = self.backend.prepare_matrix(6, 4, random_rows(6, 4, 1))
        x = array.array("d", random_vector(4, 2))
        self.assertIs(accel._doubles(x), x)  # an array("d") goes to C as it is
        self.assertIsNot(accel._doubles(array.array("f", x)), x)
        out = self.backend.matvec(matrix, x)
        self.assertIsInstance(out, array.array)
        self.assertEqual(out.typecode, "d")
        self.assertEqual(out, self.backend.matvec(matrix, list(x)))
        batch = self.backend.matmul(matrix, [x, x])
        self.assertEqual(batch, [out, out])
        q = array.array("d", random_vector(8, 3))
        _rows, flat = kv_cache(1, 4, 3, 4)
        attended = self.backend.attend(q, flat, flat, 2, 1, 4, 0, 0.5, None)
        self.assertIsInstance(attended, array.array)

    def test_self_check_turns_off_an_op_that_does_not_match(self):
        real = accel.NativeAccel._c_silu

        def wrong(backend, x):
            out = real(backend, x)
            if len(out) > 1:
                out[1] += 1e-12  # one ulp-sized slip is enough
            return out

        log = mock.Mock()
        with mock.patch.object(accel.NativeAccel, "_c_silu", wrong), \
                mock.patch.object(accel, "get_log", return_value=log):
            backend = accel.NativeAccel(threads=1)
        self.addCleanup(backend.close)
        self.assertNotIn("silu", backend.vector_ops)
        self.assertIn("swiglu", backend.vector_ops)
        self.assertIsNone(getattr(backend, "silu", None))
        log.warning.assert_called_once()
        self.assertEqual(log.warning.call_args.kwargs["op"], "silu")
        # A failing check (an exception) turns the op off too.
        with mock.patch.object(accel, "_self_check", side_effect=lambda name, f: (
                name != "rope" or (_ for _ in ()).throw(accel.AccelError("x")))), \
                mock.patch.object(accel, "get_log", return_value=mock.Mock()):
            other = accel.NativeAccel(threads=1)
        self.addCleanup(other.close)
        self.assertEqual(other.vector_ops, tuple(op for op in accel.VECTOR_OPS if op != "rope"))


# -- selection and the compiled library ---------------------------------------


class TestSelection(unittest.TestCase):
    def test_names(self):
        self.assertIsInstance(accel.create_backend("python"), accel.PythonAccel)
        with mock.patch.dict(os.environ, {accel.ENV_ACCEL: " Python "}):
            self.assertIsInstance(accel.create_backend(), accel.PythonAccel)
        for bad in ("gpu", "", 3):
            with self.assertRaises(ValueError):
                accel.create_backend(bad)

    def test_auto_without_compiler_falls_back_to_python_with_a_warning(self):
        # Never to process: its workers would re-import the user's main script.
        log = mock.Mock()
        with mock.patch.dict(os.environ, {"CC": MISSING_CC}), \
                mock.patch.object(accel, "get_log", return_value=log):
            self.assertIsInstance(accel.create_backend("auto", threads=4), accel.PythonAccel)
        log.warning.assert_called_once()
        self.assertEqual(log.warning.call_args.args[0], "accel.fallback")
        self.assertIn("no C compiler", log.warning.call_args.args[1])
        process = accel.create_backend("process", threads=2)
        self.addCleanup(process.close)
        self.assertIsInstance(process, accel.ProcessAccel)

    def test_explicit_native_without_compiler_raises(self):
        with mock.patch.dict(os.environ, {"CC": MISSING_CC}):
            self.assertIsNone(accel.find_compiler())
            with self.assertRaises(accel.AccelError):
                accel.create_backend("native")

    def test_describe_creates_nothing(self):
        with tempfile.TemporaryDirectory() as root:
            target = os.path.join(root, "cache")
            info = accel.describe(cache_dir=target)
            self.assertEqual(info["cache_dir"], target)
            self.assertIn("native", info["backends"])
            self.assertFalse(os.path.exists(target))


@unittest.skipUnless(HAS_COMPILER, "no C compiler")
class TestNativeCache(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = directory.name
        self.cache = os.path.join(self.root, "accel")
        self.addCleanup(accel._LIBRARIES.clear)

    def load(self):
        accel._LIBRARIES.clear()  # what a new process would do
        return accel.load_native_library(cache_dir=self.cache)

    @staticmethod
    def replace_file(path, data):
        # A new file, as another program would write it: rewriting the loaded
        # library in place would corrupt the mapping of this process.
        with open(path + ".new", "wb") as handle:
            handle.write(data)
        os.replace(path + ".new", path)

    def test_built_once_then_reused(self):
        self.cache = os.path.join(self.root, "new", "parents", "accel")
        old_umask = os.umask(0o002)  # group-writable defaults must not leak in
        try:
            _library, path, compiled = self.load()
        finally:
            os.umask(old_umask)
        self.assertTrue(compiled)
        for directory in (self.cache, os.path.dirname(self.cache),
                          os.path.join(self.root, "new")):
            self.assertEqual(stat.S_IMODE(os.stat(directory).st_mode), 0o700)
        self.assertTrue(os.path.basename(path).startswith("wsbaccel-"))
        with mock.patch.object(accel.subprocess, "run") as run:
            _library, again, compiled = self.load()
        run.assert_not_called()
        self.assertFalse(compiled)
        self.assertEqual(again, path)
        self.assertEqual([name for name in os.listdir(self.cache) if name.startswith(".build-")],
                         [])

    def test_other_source_gets_another_library(self):
        _library, path, _compiled = self.load()
        source = accel._kernel_source() + b"\n/* another version */\n"
        with mock.patch.object(accel, "_kernel_source", return_value=source):
            _library, other, compiled = self.load()
        self.assertTrue(compiled)
        self.assertNotEqual(other, path)

    def test_foreign_file_with_the_expected_name_is_rebuilt(self):
        _library, path, _compiled = self.load()
        for sidecar in (None, {"key": "x", "sha256": "0" * 64}):
            with self.subTest(sidecar=sidecar):
                self.replace_file(path, b"not a library")
                if sidecar is None:
                    os.unlink(path + ".json")
                else:
                    self.replace_file(path + ".json", json.dumps(sidecar).encode())
                _library, rebuilt, compiled = self.load()
                self.assertTrue(compiled)
                self.assertEqual(rebuilt, path)
                with open(rebuilt, "rb") as handle:
                    self.assertNotEqual(handle.read(), b"not a library")

    def test_tampered_library_with_its_old_sidecar_is_rebuilt(self):
        _library, path, _compiled = self.load()
        with open(path, "rb") as handle:
            data = handle.read()
        self.replace_file(path, data + b"\0")
        self.assertTrue(self.load()[2])

    def test_unsafe_directories_are_refused(self):
        os.makedirs(self.cache, mode=0o700)
        os.chmod(self.cache, 0o777)
        self.addCleanup(os.chmod, self.cache, 0o700)
        with self.assertRaises(accel.AccelError):
            self.load()
        link = os.path.join(self.root, "link")
        os.chmod(self.cache, 0o700)
        os.symlink(self.cache, link)
        with self.assertRaises(accel.AccelError):
            accel.load_native_library(cache_dir=link)

    def test_parents_writable_by_others_are_refused(self):
        shared = os.path.join(self.root, "shared")
        os.mkdir(shared)
        os.chmod(shared, 0o777)
        self.addCleanup(os.chmod, shared, 0o700)
        with self.assertRaises(accel.AccelError) as caught:
            accel.cache_directory(os.path.join(shared, "accel", "deeper"))
        self.assertIn("writable by other users", str(caught.exception))
        self.assertEqual(os.listdir(shared), [])  # refused before creating anything
        os.chmod(shared, 0o1777)  # sticky, like /tmp: others cannot rename our entries
        self.assertEqual(accel.cache_directory(os.path.join(shared, "accel")),
                         os.path.realpath(os.path.join(shared, "accel")))

    def test_compiler_errors_are_reported(self):
        failing = [sys.executable, "-c", "import sys; sys.stderr.write('boom'); sys.exit(3)"]
        accel._LIBRARIES.clear()
        with self.assertRaises(accel.AccelError) as caught:
            accel.load_native_library(cache_dir=self.cache, compiler=failing)
        self.assertIn("boom", str(caught.exception))
        self.assertEqual([name for name in os.listdir(self.cache) if name.startswith(".build-")],
                         [])


# -- packaging -----------------------------------------------------------------


class TestPackaging(unittest.TestCase):
    def test_kernel_source_ships_as_data_and_the_wheel_stays_pure(self):
        with (ROOT / "pyproject.toml").open("rb") as handle:
            config = tomllib.load(handle)
        setuptools = config["tool"]["setuptools"]
        self.assertNotIn("ext-modules", setuptools)
        self.assertNotIn("ext_modules", setuptools)
        self.assertIn(accel.KERNEL_SOURCE, setuptools["package-data"]["wsbuilder"])
        self.assertNotIn("ext_modules", (ROOT / "pyproject.toml").read_text())
        self.assertFalse((ROOT / "setup.py").exists())
        self.assertIn(f"include src/wsbuilder/{accel.KERNEL_SOURCE}",
                      (ROOT / "MANIFEST.in").read_text())
        self.assertTrue(accel._kernel_source().startswith(b"/*"))



# -- SIMD kernels -------------------------------------------------------------


class _RawTensor:
    """A tensor in its file layout, as the native backend reads it."""

    encoding = "raw"

    def __init__(self, dtype, data):
        self.dtype = dtype
        self.data = data

    def raw_chunks(self):
        yield self.data


def raw_values(dtype, count, rng):
    """``count`` random weights of a plain dtype, as file bytes."""
    values = [rng.uniform(-2.0, 2.0) for _ in range(count)]
    if dtype == "BF16":  # the high half of each float32
        return b"".join(struct.pack("<f", value)[2:] for value in values)
    code = {"F32": "f", "F64": "d", "F16": "e"}[dtype]
    return struct.pack(f"<{count}{code}", *values)


def ordered_dot(weights, x, dtype):
    """The native kernels' sum: eight partial sums (value j in sum j % 8,
    the tail of a row in sum 0), Q4_0 in its block order, then a fixed tree."""
    acc = [0.0] * 8
    if dtype == "Q4_0":
        for block in range(0, len(weights), 32):
            for k in range(16):
                j = block + k
                acc[k & 7] += weights[j] * x[j]
                acc[k & 7] += weights[j + 16] * x[j + 16]
    else:
        whole = len(weights) - len(weights) % 8
        for j in range(whole):
            acc[j & 7] += weights[j] * x[j]
        for j in range(whole, len(weights)):
            acc[0] += weights[j] * x[j]
    return ((acc[0] + acc[1]) + (acc[2] + acc[3])) + ((acc[4] + acc[5]) + (acc[6] + acc[7]))


def simd_cases():
    """(dtype, rows, cols, bytes) for every dtype of the runtime and several shapes."""
    rng = random.Random(41)
    cases = []
    for dtype in ("F32", "F64", "F16", "BF16"):
        for rows, cols in ((1, 1), (3, 7), (2, 8), (4, 13), (5, 69)):
            cases.append((dtype, rows, cols, raw_values(dtype, rows * cols, rng)))
    for dtype in RUNTIME_TYPES:
        block = accel.DEQUANTIZED_TYPES[dtype][0]
        for rows, blocks in ((1, 1), (5, 3)):
            data = random_blocks(dtype, rows * blocks, rng)
            cases.append((dtype, rows, blocks * block, data))
    return cases


@unittest.skipUnless(HAS_COMPILER, "no C compiler")
class TestNativeSimd(unittest.TestCase):
    """Every SIMD level gives the scalar kernels' results, bit for bit."""

    @classmethod
    def setUpClass(cls):
        cls.cases = simd_cases()

    def backend(self, simd, **options):
        try:
            backend = accel.NativeAccel(simd=simd, **options)
        except accel.AccelError as exc:
            self.skipTest(f"no {simd} kernels: {exc}")
        self.addCleanup(backend.close)
        return backend

    def check_exact(self, backend):
        rng = random.Random(7)
        for dtype, rows, cols, data in self.cases:
            with self.subTest(dtype=dtype, rows=rows, cols=cols):
                matrix = backend.prepare_matrix(rows, cols, _RawTensor(dtype, data))
                self.assertEqual(matrix.dtype, dtype)
                weights = accel._convert(dtype, memoryview(data), rows * cols).tolist()
                xs = [[rng.uniform(-1.0, 1.0) for _ in range(cols)] for _ in range(9)]
                bias = [rng.uniform(-1.0, 1.0) for _ in range(rows)]
                expected = [[ordered_dot(weights[r * cols:(r + 1) * cols], x, dtype)
                             for r in range(rows)] for x in xs]
                with_bias = [[value + b for value, b in zip(row, bias)] for row in expected]
                for x, plain, biased in zip(xs, expected, with_bias):
                    self.assertEqual(list(backend.matvec(matrix, x)), plain)
                    self.assertEqual(list(backend.matvec(matrix, x, bias)), biased)
                for count in (1, 3, 4, 6, 9):  # whole groups of 4 and the rest
                    self.assertEqual([list(row) for row in backend.matmul(matrix, xs[:count], bias)],
                                     with_bias[:count])
                self.assertEqual([list(row) for row in backend.matmul(matrix, xs)], expected)

    def test_scalar_kernels_are_exact(self):
        backend = self.backend("none", threads=1)
        self.assertEqual(backend.describe()["simd"], "none")
        self.check_exact(backend)

    def test_avx2_kernels_are_exact(self):
        backend = self.backend("avx2", threads=1)
        self.assertEqual(backend.describe()["simd"], "avx2")
        self.check_exact(backend)

    def test_avx2_threaded_rows_are_exact(self):
        backend = self.backend("avx2", threads=3, chunk_macs=1)
        self.check_exact(backend)

    def test_levels_agree_on_larger_matrices(self):
        scalar = self.backend("none", threads=1)
        auto = self.backend("auto", threads=1)
        if auto.simd == "none":
            self.skipTest("the CPU has no SIMD kernels")
        rng = random.Random(5)
        rows, cols = 7, 1024
        for dtype in ("F32", "F64", "F16", "BF16") + RUNTIME_TYPES:
            with self.subTest(dtype=dtype):
                if dtype in accel.DEQUANTIZED_TYPES:
                    count = rows * cols // accel.DEQUANTIZED_TYPES[dtype][0]
                    data = random_blocks(dtype, count, rng)
                else:
                    data = raw_values(dtype, rows * cols, rng)
                tensor = _RawTensor(dtype, data)
                a = scalar.prepare_matrix(rows, cols, tensor)
                b = auto.prepare_matrix(rows, cols, tensor)
                xs = [[rng.uniform(-1.0, 1.0) for _ in range(cols)] for _ in range(5)]
                self.assertEqual(scalar.matvec(a, xs[0]), auto.matvec(b, xs[0]))
                self.assertEqual(scalar.matmul(a, xs), auto.matmul(b, xs))

    def test_half_floats_special_values(self):
        # Subnormals, signed zeros, the largest values and infinities: the
        # AVX2 conversion (F16C, bit shifts) gives the scalar table's values.
        # One row per value, repeated over 8 + 1 columns (vector and tail).
        scalar = self.backend("none", threads=1)
        auto = self.backend("auto", threads=1)
        if auto.simd == "none":
            self.skipTest("the CPU has no SIMD kernels")
        cases = {
            "F16": (0x0001, 0x03FF, 0x8001, 0x83FF, 0x0000, 0x8000, 0x7BFF, 0xFBFF, 0x0400,
                    0x7C00, 0xFC00, 0x3C00, 0x3555, 0xC000, 0x0200, 0x8200, 0x1234),
            "BF16": (0x0001, 0x007F, 0x8001, 0x807F, 0x0000, 0x8000, 0x7F7F, 0xFF7F, 0x0080,
                     0x7F80, 0xFF80, 0x3F80, 0x3EAB, 0xC000, 0x0040, 0x8040, 0x1234),
        }
        cols = 9
        for dtype, halves in cases.items():
            rows = len(halves)
            data = struct.pack(f"<{rows * cols}H", *(h for h in halves for _ in range(cols)))
            weights = accel._convert(dtype, memoryview(data), rows * cols).tolist()
            a = scalar.prepare_matrix(rows, cols, _RawTensor(dtype, data))
            b = auto.prepare_matrix(rows, cols, _RawTensor(dtype, data))
            # One sign per vector: no inf - inf, so no NaN in the sums.
            for x in ([1.0] * cols, [-0.75, -2.0, -1e-300, -3.5, -0.5, -1.0, -1.0, -7.0, -1e300]):
                expected = [ordered_dot(weights[r * cols:(r + 1) * cols], x, dtype)
                            for r in range(rows)]
                bits = struct.pack(f"<{rows}d", *expected)
                for name, result in (("matvec", auto.matvec(b, x)),
                                     ("matmul", auto.matmul(b, [x] * 5)[4]),
                                     ("scalar", scalar.matvec(a, x))):
                    with self.subTest(dtype=dtype, x=x[0], result=name):
                        # Bit patterns: the signs of zeros and infinities too.
                        self.assertEqual(struct.pack(f"<{rows}d", *result), bits)

    def test_level_selection(self):
        backend = self.backend("none", threads=1)
        with mock.patch.dict(os.environ, {accel.ENV_SIMD: "NONE"}):
            self.assertEqual(self.backend(None, threads=1).simd, "none")
        with mock.patch.dict(os.environ, {accel.ENV_SIMD: "fast"}):
            with self.assertRaises(ValueError):
                accel.NativeAccel(threads=1)
        for bad in ("sse", 1):
            with self.assertRaises(ValueError):
                accel.NativeAccel(simd=bad)
        self.assertIn(self.backend("auto", threads=1).simd, ("none", "avx2"))
        self.assertIn("simd", accel.describe())
        self.assertIn("avx2", accel.SIMD_LEVELS)
        # A CPU without AVX2: auto falls back to scalar, avx2 is refused.
        no_simd = mock.Mock(wsb_simd_level=mock.Mock(return_value=0))
        self.assertEqual(accel._simd_level(no_simd, "auto"), "none")
        self.assertEqual(accel._simd_level(no_simd, "none"), "none")
        with self.assertRaises(accel.AccelError):
            accel._simd_level(no_simd, "avx2")
        # The kernels refuse a level the CPU does not run.
        matrix = backend.prepare_matrix(1, 8, [[1.0] * 8])
        x = array.array("d", [1.0] * 8)
        out = array.array("d", [0.0])
        kernel = backend._library.wsb_matvec
        self.assertEqual(kernel(99, matrix.code, matrix.address, x.buffer_info()[0], None,
                                out.buffer_info()[0], 1, 8, 0, 1), -1)
        self.assertEqual(kernel(0, matrix.code, matrix.address, x.buffer_info()[0], None,
                                out.buffer_info()[0], 1, 8, 0, 1), 0)
        self.assertEqual(out[0], 8.0)
        pooled = backend._library.wsb_pool_matvec
        self.assertEqual(pooled(None, 99, matrix.code, matrix.parts_address, matrix.ends_address,
                                matrix.part_count, x.buffer_info()[0], None,
                                out.buffer_info()[0], 1, 8, 1), -1)


K_QUANTS = ("Q2_K", "Q3_K", "Q4_K", "Q5_K", "Q6_K")


@unittest.skipUnless(HAS_COMPILER, "no C compiler")
class TestNativeKQuantKernels(unittest.TestCase):
    """The AVX2 K-quant kernels of big cores (256-bit, mode 1) and of small
    cores (128-bit, mode 2) both give the scalar results, bit for bit."""

    @classmethod
    def setUpClass(cls):
        rng = random.Random(29)
        cls.cases = []
        # Several blocks per row, odd row counts; scales across the whole
        # f16 range (d and dmin apart, so d * q - m rounds).
        for dtype in K_QUANTS:
            for rows, blocks, exponents in ((1, 1, (-20, 4)), (5, 3, (-20, 4)),
                                            (7, 2, (-24, 15))):
                data = random_blocks(dtype, rows * blocks, rng, exponents)
                cols = 256 * blocks
                weights = accel._convert(dtype, memoryview(data), rows * cols).tolist()
                xs = [[rng.uniform(-1.0, 1.0) for _ in range(cols)] for _ in range(5)]
                bias = [rng.uniform(-1.0, 1.0) for _ in range(rows)]
                expected = [[ordered_dot(weights[r * cols:(r + 1) * cols], x, dtype)
                             for r in range(rows)] for x in xs]
                cls.cases.append((dtype, rows, cols, data, xs, bias, expected))

    def backend(self, simd, **options):
        try:
            backend = accel.NativeAccel(simd=simd, **options)
        except accel.AccelError as exc:
            self.skipTest(f"no {simd} kernels: {exc}")
        self.addCleanup(backend.close)
        return backend

    def set_mode(self, library, mode):
        previous = library.wsb_set_block_kernels(mode)
        self.addCleanup(library.wsb_set_block_kernels, previous)

    def check(self, backend):
        for dtype, rows, cols, data, xs, bias, expected in self.cases:
            with self.subTest(dtype=dtype, rows=rows, cols=cols):
                matrix = backend.prepare_matrix(rows, cols, _RawTensor(dtype, data))
                with_bias = [[value + b for value, b in zip(row, bias)] for row in expected]
                for x, plain, biased in zip(xs, expected, with_bias):
                    self.assertEqual(list(backend.matvec(matrix, x)), plain)
                    self.assertEqual(list(backend.matvec(matrix, x, bias)), biased)
                self.assertEqual([list(row) for row in backend.matmul(matrix, xs, bias)],
                                 with_bias)

    def test_every_mode_is_exact(self):
        for mode in (0, 1, 2):
            for threads, chunk_macs in ((1, accel.NATIVE_CHUNK_MACS), (3, 1)):
                backend = self.backend("avx2", threads=threads, chunk_macs=chunk_macs)
                with self.subTest(mode=mode, threads=threads):
                    self.set_mode(backend._library, mode)
                    self.check(backend)

    def test_scalar_kernels_are_exact(self):
        self.check(self.backend("none", threads=1))

    def test_modes_agree_on_larger_rows(self):
        # Rows of 4096 values: the long sums of a real model's rows.
        backend = self.backend("avx2", threads=1)
        rng = random.Random(31)
        rows, cols = 6, 4096
        for dtype in K_QUANTS:
            with self.subTest(dtype=dtype):
                data = random_blocks(dtype, rows * cols // 256, rng)
                matrix = backend.prepare_matrix(rows, cols, _RawTensor(dtype, data))
                x = [rng.uniform(-1.0, 1.0) for _ in range(cols)]
                results = []
                for mode in (1, 2):
                    self.set_mode(backend._library, mode)
                    results.append(struct.pack(f"<{rows}d", *backend.matvec(matrix, x)))
                weights = accel._convert(dtype, memoryview(data), rows * cols).tolist()
                expected = [ordered_dot(weights[r * cols:(r + 1) * cols], x, dtype)
                            for r in range(rows)]
                self.assertEqual(results, [struct.pack(f"<{rows}d", *expected)] * 2)

    def test_mode_selection(self):
        library = accel.load_native_library()[0]
        self.set_mode(library, 0)
        self.assertEqual(library.wsb_set_block_kernels(2), 0)
        self.assertEqual(library.wsb_set_block_kernels(1), 2)
        for bad in (-1, 3):
            self.assertEqual(library.wsb_set_block_kernels(bad), -1)
        self.assertEqual(library.wsb_set_block_kernels(0), 1)



# -- the native thread pool ---------------------------------------------------


@unittest.skipUnless(HAS_COMPILER, "no C compiler")
class TestNativePool(unittest.TestCase):
    """The C pool: any number of threads gives the same results, bit for bit."""

    @classmethod
    def setUpClass(cls):
        rng = random.Random(23)
        cls.cases = []
        for dtype, rows, cols in (("Q8_0", 97, 64), ("Q4_K", 33, 256), ("F32", 61, 45),
                                  ("F16", 50, 19), ("Q6_K", 9, 512), ("Q4_0", 40, 64)):
            if dtype in accel.DEQUANTIZED_TYPES:
                data = random_blocks(dtype, rows * cols // accel.DEQUANTIZED_TYPES[dtype][0], rng)
            else:
                data = raw_values(dtype, rows * cols, rng)
            weights = accel._convert(dtype, memoryview(data), rows * cols).tolist()
            xs = [[rng.uniform(-1.0, 1.0) for _ in range(cols)] for _ in range(6)]
            bias = [rng.uniform(-1.0, 1.0) for _ in range(rows)]
            expected = [[ordered_dot(weights[r * cols:(r + 1) * cols], x, dtype) + bias[r]
                         for r in range(rows)] for x in xs]
            cls.cases.append((dtype, rows, cols, data, xs, bias, expected))
        # A prompt batch over a cache: causal lengths, a sliding window.
        cls.heads, cls.kv_heads, cls.head_dim, held = 8, 2, 16, 23
        _rows, cls.keys = kv_cache(cls.kv_heads, cls.head_dim, held, 1)
        _rows, cls.values = kv_cache(cls.kv_heads, cls.head_dim, held, 2)
        cls.qs = [random_vector(cls.heads * cls.head_dim, 10 + index) for index in range(9)]
        cls.lengths = [held - 8 + index for index in range(9)]
        cls.starts = [max(0, length - 6) if index % 3 == 0 else 0
                      for index, length in enumerate(cls.lengths)]

    def backend(self, **options):
        backend = accel.NativeAccel(**options)
        self.addCleanup(backend.close)
        return backend

    def attention(self, backend, softcap=None):
        return [list(out) for out in backend.attend_batch(
            self.qs, self.keys, self.values, self.heads, self.kv_heads, self.head_dim,
            self.starts, self.lengths, 0.25, softcap)]

    def check(self, backend, reference=None):
        for dtype, rows, cols, data, xs, bias, expected in self.cases:
            with self.subTest(dtype=dtype, threads=backend.threads, chunk=backend.chunk_macs):
                matrix = backend.prepare_matrix(rows, cols, _RawTensor(dtype, data))
                for x, want in zip(xs, expected):
                    self.assertEqual(list(backend.matvec(matrix, x, bias)), want)
                self.assertEqual([list(out) for out in backend.matmul(matrix, xs, bias)],
                                 expected)
                self.assertEqual([list(out) for out in backend.matmul(matrix, xs[:1], bias)],
                                 expected[:1])
        if reference is not None:
            for softcap in (None, 2.0):
                with self.subTest(attention=softcap, threads=backend.threads):
                    self.assertEqual(self.attention(backend, softcap), reference[softcap])

    def reference_attention(self):
        single = self.backend(threads=1)
        reference = {softcap: self.attention(single, softcap) for softcap in (None, 2.0)}
        # The same doubles as one attend() per query over its visible cache.
        for index, (q, start, length) in enumerate(zip(self.qs, self.starts, self.lengths)):
            size = length * self.head_dim
            one = single.attend(q, [rows[:size] for rows in self.keys],
                                [rows[:size] for rows in self.values], self.heads,
                                self.kv_heads, self.head_dim, start, 0.25, None)
            self.assertEqual(list(one), reference[None][index])
        return reference

    def test_any_thread_count_gives_the_same_results(self):
        reference = self.reference_attention()
        for threads in (1, 2, 3, 7, 12):
            for chunk_macs in (1, 700, accel.NATIVE_CHUNK_MACS):
                backend = self.backend(threads=threads, chunk_macs=chunk_macs)
                self.assertEqual(backend.describe()["pool_threads"], backend.pool_threads)
                self.assertLessEqual(backend.pool_threads, threads)
                self.check(backend, reference)

    def test_default_threads_follow_the_affinity_mask(self):
        for cpus, expected in ((12, 12), (1, 1), (3, 3), (200, accel.MAX_THREADS)):
            with mock.patch.object(accel.os, "sched_getaffinity", create=True,
                                   return_value=set(range(cpus))):
                self.assertEqual(accel._native_threads(None), expected)
        with mock.patch.object(accel.os, "sched_getaffinity", create=True,
                               side_effect=OSError("no affinity")), \
                mock.patch.object(accel.os, "cpu_count", return_value=5):
            self.assertEqual(accel._native_threads(None), 5)
        self.assertEqual(accel._native_threads(5), 5)
        with self.assertRaises(ValueError):
            accel._native_threads(0)

    def test_workers_that_sleep(self):
        # spin_ns=0: every product wakes sleeping workers (no lost wake-ups).
        reference = self.reference_attention()
        backend = self.backend(threads=4, chunk_macs=1, spin_ns=0)
        for _ in range(3):
            self.check(backend, reference)

    def test_concurrent_callers_share_one_backend(self):
        # One product at a time on the pool; the others run in their own
        # threads. No deadlock and the same results.
        reference = self.reference_attention()[None]
        backend = self.backend(threads=4, chunk_macs=1)
        dtype, rows, cols, data, xs, bias, expected = self.cases[0]
        matrix = backend.prepare_matrix(rows, cols, _RawTensor(dtype, data))
        errors = []
        barrier = threading.Barrier(5)

        def work(index):
            try:
                barrier.wait(30)
                for round_ in range(40):
                    kind = (index + round_) % 3
                    if kind == 0:
                        self.assertEqual([list(out) for out in backend.matmul(matrix, xs, bias)],
                                         expected)
                    elif kind == 1:
                        self.assertEqual(list(backend.matvec(matrix, xs[index], bias)),
                                         expected[index])
                    else:
                        self.assertEqual(self.attention(backend), reference)
            except BaseException as exc:  # noqa: BLE001 - reported below
                errors.append(exc)

        threads = [threading.Thread(target=work, args=(index,)) for index in range(5)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join(60)
        self.assertFalse(any(thread.is_alive() for thread in threads))
        self.assertEqual(errors, [])

    def test_without_a_pool(self):
        # The system refuses threads: the products run in the calling thread.
        reference = self.reference_attention()
        with mock.patch.object(accel.load_native_library()[0], "wsb_pool_create",
                               return_value=None):
            backend = self.backend(threads=6, chunk_macs=1)
        self.assertIsNone(backend._pool)
        self.assertEqual(backend.describe()["pool_threads"], 1)
        self.check(backend, reference)

    def test_bad_arguments_are_refused_before_any_work(self):
        backend = self.backend(threads=4, chunk_macs=1)
        dtype, rows, cols, data, xs, bias, expected = self.cases[0]
        matrix = backend.prepare_matrix(rows, cols, _RawTensor(dtype, data))
        x = array.array("d", xs[0])
        out = array.array("d", [7.0]) * rows
        library = backend._library
        pool = backend._pool
        parts = (matrix.parts_address, matrix.ends_address, matrix.part_count)
        self.assertEqual(library.wsb_pool_matvec(pool, 0, 99, *parts, x.buffer_info()[0],
                                                 None, out.buffer_info()[0], rows, cols, 1), -1)
        self.assertEqual(library.wsb_pool_matmul(pool, 0, matrix.code, *parts,
                                                 x.buffer_info()[0], -1, None,
                                                 out.buffer_info()[0], rows, cols, 1), -1)
        # Parts that do not cover the rows, a null or empty part are refused too.
        x_ = x.buffer_info()[0]
        out_ = out.buffer_info()[0]
        short = array.array("q", [rows - 1])
        null = array.array(accel._POINTER_TYPECODE, [0])
        ends = array.array("q", [0, rows])
        two = array.array(accel._POINTER_TYPECODE, [matrix.address, matrix.address])
        for bad in ((matrix.parts_address, short.buffer_info()[0], 1),
                    (null.buffer_info()[0], matrix.ends_address, 1),
                    (two.buffer_info()[0], ends.buffer_info()[0], 2),
                    (matrix.parts_address, matrix.ends_address, 0)):
            self.assertEqual(library.wsb_pool_matvec(pool, 0, matrix.code, *bad, x_, None, out_,
                                                     rows, cols, 1), -1)
            self.assertEqual(library.wsb_pool_matmul_q8(pool, 0, 4, *bad, x_, 1, None, out_,
                                                        rows, cols, 1), -1)
        self.assertEqual(set(out), {7.0})
        # Attention: a query that attends nothing refuses the whole call.
        width = self.heads * self.head_dim
        q = array.array("d", self.qs[0] + self.qs[1])
        result = array.array("d", [7.0]) * (2 * width)
        keys = backend._addresses(self.keys)
        values = backend._addresses(self.values)
        for starts, lengths in (([0, 5], [4, 5]), ([0, -1], [4, 5]), ([0, 0], [4, 0])):
            first, ends = array.array("q", starts), array.array("q", lengths)
            with self.subTest(starts=starts, lengths=lengths):
                self.assertEqual(library.wsb_pool_attend_heads(
                    pool, q.buffer_info()[0], keys.buffer_info()[0], values.buffer_info()[0],
                    result.buffer_info()[0], 2, self.heads, self.kv_heads, self.head_dim,
                    first.buffer_info()[0], ends.buffer_info()[0], 0.25, 0.0, 1), -1)
                self.assertEqual(set(result), {7.0})
        # The pool still works after the refused calls.
        self.assertEqual(list(backend.matvec(matrix, xs[0], bias)), expected[0])

    def test_collected_backend_stops_its_pool(self):
        backend = accel.NativeAccel(threads=3)
        finalizer = backend._finalizer
        self.assertTrue(finalizer.alive)
        del backend
        gc.collect()
        self.assertFalse(finalizer.alive)

    def test_close_is_idempotent(self):
        backend = self.backend(threads=3)
        backend.close()
        backend.close()
        self.assertFalse(backend._finalizer.alive)

    def test_pool_is_not_destroyed_at_exit(self):
        # Daemon threads may still multiply while the interpreter exits.
        backend = self.backend(threads=2)
        self.assertFalse(backend._finalizer.atexit)

    @unittest.skipUnless(hasattr(os, "fork"), "no fork()")
    def test_fork_during_a_product_in_another_thread(self):
        # The child inherits no running call (only the forking thread is
        # copied): its close() must not wait for the parent's products.
        backend = self.backend(threads=4, chunk_macs=1)
        dtype, rows, cols, data, xs, bias, expected = self.cases[0]
        matrix = backend.prepare_matrix(rows, cols, _RawTensor(dtype, data))
        running, stop = threading.Event(), threading.Event()

        def loop():
            while not stop.is_set():
                backend.matvec(matrix, xs[0], bias)
                running.set()

        thread = threading.Thread(target=loop)
        thread.start()
        self.addCleanup(thread.join, 30)
        self.addCleanup(stop.set)
        self.assertTrue(running.wait(30))
        for _ in range(5):
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", DeprecationWarning)
                pid = os.fork()
            if pid == 0:
                status = 1
                try:
                    signal.alarm(20)  # a hang ends the child instead of the suite
                    ok = list(backend.matvec(matrix, xs[1], bias)) == expected[1]
                    backend.close()
                    status = 0 if ok else 2
                finally:
                    os._exit(status)
            _, code = os.waitpid(pid, 0)
            self.assertEqual(os.waitstatus_to_exitcode(code), 0)
        self.assertEqual(list(backend.matvec(matrix, xs[2], bias)), expected[2])

    @unittest.skipUnless(hasattr(os, "fork"), "no fork()")
    def test_forked_child_uses_its_own_pool(self):
        reference = self.reference_attention()[None]
        backend = self.backend(threads=4, chunk_macs=1)
        dtype, rows, cols, data, xs, bias, expected = self.cases[0]
        matrix = backend.prepare_matrix(rows, cols, _RawTensor(dtype, data))
        self.assertEqual(list(backend.matvec(matrix, xs[0], bias)), expected[0])
        parent_pool = backend._pool
        read, write = os.pipe()
        with warnings.catch_warnings():
            # Python warns about fork() in a process with threads.
            warnings.simplefilter("ignore", DeprecationWarning)
            pid = os.fork()
        if pid == 0:  # the child: report and leave without cleanup
            status = 1
            try:
                signal.alarm(20)
                ok = (list(backend.matvec(matrix, xs[1], bias)) == expected[1]
                      and [list(out) for out in backend.matmul(matrix, xs, bias)] == expected
                      and self.attention(backend) == reference
                      and backend._pid == os.getpid()
                      and backend._pool != parent_pool)
                backend.close()
                status = 0 if ok else 2
            finally:
                os.write(write, bytes([status]))
                os._exit(status)
        os.close(write)
        try:
            reported = os.read(read, 1)
        finally:
            os.close(read)
            _, code = os.waitpid(pid, 0)
        self.assertEqual(reported, b"\x00")
        self.assertEqual(os.waitstatus_to_exitcode(code), 0)
        # The parent's pool still works.
        self.assertEqual([list(out) for out in backend.matmul(matrix, xs, bias)], expected)
        self.assertEqual(backend._pool, parent_pool)



class TestFusedLinear(_Close):
    """Consecutive linear ops on one input run as one stacked product."""

    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.directory = directory.name

    def convert(self, cfg, name, dtype=None):
        source = write_gguf(os.path.join(self.directory, f"{name}.gguf"), cfg,
                            random_weights(cfg))
        return convert_to_graph(source, os.path.join(self.directory, name), dtype=dtype)

    def backends(self):
        yield "python", "python"
        if HAS_COMPILER:
            native = accel.NativeAccel(threads=3)
            self.addCleanup(native.close)
            yield "native", native

    def pair(self, path, backend):
        models = []
        for fuse in (True, False):
            model = GraphModel.load(path, accel=backend, fuse=fuse)
            self.addCleanup(model.close)
            models.append(model)
        self.assertEqual(models[1].fused_linears, 0)
        return models

    def assert_same(self, fused, plain):
        """Same logits and cache, token by token (matvec) and in batches (matmul)."""
        self.assertEqual(graph_logits(fused, TOKENS), graph_logits(plain, TOKENS))
        for batch in (32, 3):
            with mock.patch("wsbuilder.graph.PREFILL_BATCH", batch):
                caches = []
                for model in (fused, plain):
                    cache = model.new_cache()
                    model._prefill(TOKENS[:-1], cache)
                    caches.append((model.forward(TOKENS[-1], cache.length, cache), cache))
            self.assertEqual(caches[0][0], caches[1][0])
            self.assertEqual(caches[0][1].slots, caches[1][1].slots)
        self.assertEqual(fused.generate(TOKENS[:4], max_tokens=5, temperature=0),
                         plain.generate(TOKENS[:4], max_tokens=5, temperature=0))

    def check(self, path, groups, merged):
        """``groups`` stacked products in all, ``merged`` ops fewer per block."""
        for label, backend in self.backends():
            with self.subTest(model=os.path.basename(os.path.dirname(path)), accel=label):
                fused, plain = self.pair(path, backend)
                self.assertEqual(fused.fused_linears, groups)
                self.assertEqual([len(plain_ops) - len(ops) for ops, plain_ops
                                  in zip(fused._blocks, plain._blocks)], merged)
                self.assert_same(fused, plain)

    def edit(self, path, change, part="blocks"):
        with open(path) as handle:
            spec = json.load(handle)
        change(spec["graph"][part]["ops"], spec)
        with open(path, "w") as handle:
            json.dump(spec, handle)

    def test_qkv_and_gate_up_fuse_with_gqa_sizes(self):
        # q has 32 rows, k and v 16 (GQA): q/k/v and gate/up merge per block.
        for dtype in (None, "F16"):
            path = self.convert(QWEN3, f"qwen3-{dtype}", dtype)
            self.check(path, 4, [3, 3])

    def test_biases_are_stacked_too(self):
        path = self.convert(QWEN2, "qwen2")
        with open(path) as handle:
            ops = json.load(handle)["graph"]["blocks"]["ops"]
        self.assertTrue(any(op.get("bias") for op in ops if op["op"] == "linear"))
        self.check(path, 4, [3, 3])

    def test_the_default_is_on_and_can_be_turned_off(self):
        path = self.convert(QWEN3, "qwen3")
        model = GraphModel.load(path, accel="python")
        self.addCleanup(model.close)
        self.assertEqual(model.fused_linears, 4)
        model = GraphModel.load(path, accel="python", fuse=False)
        self.addCleanup(model.close)
        self.assertEqual(model.fused_linears, 0)

    def test_process_backend_stacks_in_shared_memory(self):
        backend = accel.ProcessAccel(workers=2, min_macs=0)
        self.addCleanup(backend.close)
        path = self.convert(QWEN3, "qwen3")
        fused, plain = self.pair(path, backend)
        self.assertEqual(fused.fused_linears, 4)
        self.assert_same(fused, plain)
        reference = GraphModel.load(path, accel="python", fuse=False)
        self.addCleanup(reference.close)
        self.assertEqual(graph_logits(fused, TOKENS), graph_logits(reference, TOKENS))

    def test_a_bias_on_some_ops_only_is_not_merged(self):
        path = self.convert(QWEN2, "qwen2")

        def change(ops, _spec):
            del ops[2]["bias"]  # q and v keep a bias, k has none: no q/k/v group
        self.edit(path, change)
        self.check(path, 2, [1, 1])

    def test_a_part_with_the_wrong_size_is_refused(self):
        class Part:
            dtype, encoding = "F32", "raw"

            def __init__(self, name, rows, data):
                self.name, self.shape, self.data = name, (rows, 2), data

            def raw_chunks(self):
                yield self.data

            def row_arrays(self):
                values = array.array("f", self.data)
                for start in range(0, len(values) - 1, 2):
                    yield values[start:start + 2]

        row = struct.pack("<2f", 1.0, 2.0)
        # 3 + 1 rows of bytes for parts of 2 + 2 rows: the total alone would fit.
        stacked = _StackedTensor([Part("a", 2, row * 3), Part("b", 2, row)])
        backends = [accel.PythonAccel() if backend == "python" else backend
                    for _label, backend in self.backends()]
        for backend in backends:
            with self.subTest(accel=backend.name):
                with self.assertRaisesRegex(ValueError, "tensor '[ab]' has (3 rows|8 bytes)"):
                    backend.prepare_matrix(4, 2, stacked)
        good = _StackedTensor([Part("a", 2, row * 2), Part("b", 1, row)])
        for backend in backends:
            with self.subTest(accel=backend.name, parts="good"):
                self.assertEqual(backend.prepare_matrix(3, 2, good).row(2), [1.0, 2.0])

    def test_an_op_between_stops_the_group(self):
        path = self.convert(QWEN3, "qwen3")

        def change(ops, _spec):
            # Rewrite h between q and k: k and v read the new value.
            ops.insert(2, {"op": "scale", "in": ["h"], "out": "h", "value": 0.5})
        self.edit(path, change)
        self.check(path, 4, [2, 2])

    def test_a_linear_that_writes_its_input_ends_the_group(self):
        path = self.convert(QWEN3, "qwen3")

        def change(ops, _spec):
            # q, then v writing h (16 x 16), then k reading the new h.
            q, k, v = ops[1:4]
            v["out"] = "h"
            ops[1:4] = [q, v, k]
            for op in ops:
                if op["op"] == "attention":
                    op["in"] = ["q", "k", "h"]
        self.edit(path, change)
        self.check(path, 4, [2, 2])

    def test_different_layers_are_not_merged(self):
        path = self.convert(QWEN3, "qwen3")

        def change(ops, _spec):
            ops[3]["layers"] = [0, 1]  # v: every block, but not the same 'layers'
        self.edit(path, change)
        self.check(path, 4, [2, 2])

    def test_different_dtypes_are_not_merged(self):
        path = self.convert(QWEN3, "qwen3")
        mixed = os.path.join(os.path.dirname(path), "mixed.ndjson")
        with ModelReader(os.path.join(os.path.dirname(path), "weights.ndjson")) as reader:
            writer = ModelWriter(architecture=reader.architecture, name="mixed")
            for name in reader.names():
                tensor = reader.tensor(name)
                dtype = "F16" if name == "blk.0.attn_k.weight" else tensor.dtype
                writer.add_tensor(name, list(tensor.to_array()), shape=tensor.shape,
                                  dtype=dtype)
            writer.write(mixed)

        def change(_ops, spec):
            spec["weights"] = "mixed.ndjson"
        self.edit(path, change)
        # Block 0: q (F32), k (F16), v (F32) stay apart; block 1 merges q/k/v.
        self.check(path, 3, [1, 3])

    def test_shared_matrices_are_not_merged(self):
        path = self.convert(QWEN3, "qwen3")

        def change(ops, _spec):
            ops[3]["weight"] = "blk.{i}.attn_k.weight"  # k and v use one matrix
        self.edit(path, change)
        self.check(path, 2, [1, 1])

    def test_the_embedding_matrix_is_never_merged(self):
        path = self.convert(QWEN3, "qwen3")

        def change(ops, _spec):
            ops.insert(1, {"op": "linear", "in": ["x"], "out": "aux",
                           "weight": "token_embd.weight"})
        self.edit(path, change, part="head")
        for label, backend in self.backends():
            with self.subTest(accel=label):
                fused, plain = self.pair(path, backend)
                self.assertEqual(fused.fused_linears, 4)
                self.assertEqual(len(fused._head), len(plain._head))
                self.assert_same(fused, plain)


#: The largest |integer| of a weight of each block type (quant times sub-scale):
#: scales of about 0.08 / this give weights of a few hundredths.
_BLOCK_RANGE = {"Q8_0": 127, "Q4_0": 8, "Q4_1": 15, "Q5_0": 16, "Q5_1": 31, "Q2_K": 45,
                "Q3_K": 128, "Q4_K": 945, "Q5_K": 1953, "Q6_K": 4096}


def model_blocks(dtype, count, rng):
    """Random blocks of ``dtype`` whose weights have the size of a model's."""
    size = DEQUANTIZED_TYPES[dtype][1]
    data = bytearray(rng.randbytes(size * count))
    exponent = math.log2(0.08 / _BLOCK_RANGE[dtype])
    for start in range(0, len(data), size):
        for offset in HALF_OFFSETS[dtype]:
            scale = rng.choice((1, -1)) * 2.0 ** rng.uniform(exponent - 1, exponent + 1)
            data[start + offset:start + offset + 2] = struct.pack("<e", scale)
    return bytes(data)


def argmax(values):
    return max(range(len(values)), key=values.__getitem__)


@unittest.skipUnless(HAS_COMPILER, "no C compiler")
class TestFastMode(unittest.TestCase):
    """fast=True: int8 activations for the block types, close to the exact
    products, the same doubles in any thread or SIMD level, and only on demand."""

    def setUp(self):
        patcher = mock.patch.dict(os.environ)
        patcher.start()
        self.addCleanup(patcher.stop)
        os.environ.pop(accel.ENV_FAST, None)
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.directory = directory.name

    def native(self, **options):
        backend = accel.NativeAccel(**options)
        self.addCleanup(backend.close)
        return backend

    def load(self, path, **options):
        model = GraphModel.load(path, **options)
        self.addCleanup(model.close)
        return model

    def gguf(self, dtype, seed=5):
        """A two-block Qwen3 GGUF (hidden 256) whose matrices are ``dtype`` blocks."""
        cfg = base_cfg("qwen3", hidden=256, layers=2, heads=4, kv_heads=2, head_dim=64,
                       inter=256)
        weights = make_weights(cfg, 300)
        rng = random.Random(seed)
        block = DEQUANTIZED_TYPES[dtype][0]
        quantized = {name: (dtype, model_blocks(dtype, len(value) * len(value[0]) // block, rng))
                     for name, value in weights.items()
                     if isinstance(value[0], list) and name != "token_embd.weight"}
        return write_model_gguf(os.path.join(self.directory, f"{dtype}.gguf"), cfg, weights,
                                list(tokenizer_metadata()), quantized)

    def test_off_unless_asked_for(self):
        self.assertFalse(self.native().fast)
        self.assertFalse(self.native().describe()["fast"])
        self.assertFalse(accel.PythonAccel().fast)
        self.assertFalse(accel.PythonAccel().describe()["fast"])
        backend = accel.create_backend("native")
        self.addCleanup(backend.close)
        self.assertFalse(backend.fast)
        model = self.load(self.gguf("Q8_0"), accel="native")
        self.assertFalse(model.fast)
        self.assertFalse(model.accel.fast)
        self.assertEqual(accel.describe()["fast"], "0")
        self.assertTrue(self.native(fast=True).describe()["fast"])

    def test_environment(self):
        for value, expected in (("1", True), (" On ", True), ("yes", True), ("0", False),
                                ("off", False), ("", False)):
            with self.subTest(value=value):
                os.environ[accel.ENV_FAST] = value
                self.assertIs(self.native().fast, expected)
        os.environ[accel.ENV_FAST] = "1"
        self.assertFalse(self.native(fast=False).fast)  # an explicit value wins
        # Only the native backend follows the variable.
        self.assertFalse(accel.create_backend("python").fast)
        model = self.load(self.gguf("Q8_0"), accel="python")
        self.assertFalse(model.fast)
        os.environ[accel.ENV_FAST] = "maybe"
        with self.assertRaises(ValueError):
            accel.NativeAccel()

    def test_errors(self):
        for name in ("python", "process"):
            with self.subTest(accel=name), self.assertRaises(ValueError):
                accel.create_backend(name, fast=True)
        for bad in ("yes", 1):
            with self.subTest(fast=bad), self.assertRaises(ValueError):
                accel.NativeAccel(fast=bad)
        path = self.gguf("Q8_0")
        with self.assertRaises(ValueError):
            GraphModel.load(path, accel="python", fast=True)
        exact = self.native()
        with self.assertRaises(ValueError):  # a backend object keeps its own mode
            GraphModel.load(path, accel=exact, fast=True)
        self.assertFalse(self.load(path, accel=exact).fast)
        fast = self.native(fast=True)
        self.assertTrue(self.load(path, accel=fast).fast)
        self.assertTrue(self.load(path, accel=fast, fast=True).fast)
        with self.assertRaises(ValueError):
            GraphModel.load(path, accel=fast, fast=False)

    def test_auto_without_compiler_runs_exact(self):
        log = mock.Mock()
        with mock.patch.dict(os.environ, {"CC": MISSING_CC}), \
                mock.patch.object(accel, "get_log", return_value=log):
            backend = accel.create_backend("auto", fast=True)
        self.assertIsInstance(backend, accel.PythonAccel)
        self.assertFalse(backend.fast)
        log.warning.assert_called_once()

    def test_language_models_pass_the_option(self):
        path = self.gguf("Q4_K")
        model = LanguageModel.from_file(path, accel="native", fast=True)
        self.addCleanup(model.close)
        self.assertTrue(model.backend.model.fast)
        model = LanguageModel.from_graph(path, accel="native")
        self.addCleanup(model.close)
        self.assertFalse(model.backend.model.fast)
        store = ModelStore(os.path.join(self.directory, "store"))
        self.addCleanup(store.close)
        record = store.import_file(path)
        self.assertTrue(store.load(record.id, accel="native", fast=True).backend.model.fast)
        # A byte model has no matrices of blocks: fast=True is refused, not ignored.
        byte_model = store.add(ByteLanguageModel(context=2, embedding=2, hidden=(4,), seed=1))
        with self.assertRaises(ValueError):
            store.load(byte_model.id, fast=True)
        with self.assertRaises(ValueError):
            LanguageModel.from_file(byte_model.path, fast=True)

    def test_products_stay_close_and_plain_dtypes_exact(self):
        exact, fast = self.native(threads=1), self.native(threads=1, fast=True)
        rng = random.Random(3)
        for dtype in RUNTIME_TYPES:
            with self.subTest(dtype=dtype):
                block = DEQUANTIZED_TYPES[dtype][0]
                rows, cols = 24, 4 * block
                data = random_blocks(dtype, rows * cols // block, rng, exponents=(-8, -2))
                weights = accel._convert(dtype, memoryview(data), rows * cols).tolist()
                matrix = fast.prepare_matrix(rows, cols, _RawTensor(dtype, data))
                reference = exact.prepare_matrix(rows, cols, _RawTensor(dtype, data))
                for _ in range(3):
                    x = [rng.gauss(0.0, 1.0) for _ in range(cols)]
                    actual, expected = fast.matvec(matrix, x), exact.matvec(reference, x)
                    self.assertNotEqual(list(actual), list(expected))  # really another mode
                    for row in range(rows):
                        magnitude = sum(abs(w * v) for w, v in
                                        zip(weights[row * cols:(row + 1) * cols], x))
                        self.assertLessEqual(abs(actual[row] - expected[row]),
                                             0.01 * magnitude)
        for dtype in ("F32", "F64", "F16", "BF16"):
            with self.subTest(dtype=dtype):
                data = raw_values(dtype, 6 * 40, rng)
                x = [rng.uniform(-1.0, 1.0) for _ in range(40)]
                self.assertEqual(
                    list(fast.matvec(fast.prepare_matrix(6, 40, _RawTensor(dtype, data)), x)),
                    list(exact.matvec(exact.prepare_matrix(6, 40, _RawTensor(dtype, data)), x)))

    def test_same_doubles_in_any_thread_and_simd_level(self):
        backends = [self.native(threads=1, fast=True, simd="none"),
                    self.native(threads=4, fast=True, simd="none", chunk_macs=64)]
        try:
            backends.append(self.native(threads=1, fast=True, simd="avx2"))
            backends.append(self.native(threads=4, fast=True, simd="avx2", chunk_macs=64))
        except accel.AccelError:
            pass  # no AVX2 here: the scalar kernels only
        rng = random.Random(11)
        for dtype in RUNTIME_TYPES:
            with self.subTest(dtype=dtype):
                block = DEQUANTIZED_TYPES[dtype][0]
                rows, cols = 37, 3 * block
                data = random_blocks(dtype, rows * cols // block, rng)
                xs = [[rng.uniform(-3.0, 3.0) for _ in range(cols)] for _ in range(6)]
                xs[1][5] = 0.0
                xs[2] = [0.0] * cols  # a zero vector: zero scales
                bias = [rng.uniform(-1.0, 1.0) for _ in range(rows)]
                results = []
                for backend in backends:
                    matrix = backend.prepare_matrix(rows, cols, _RawTensor(dtype, data))
                    single = [list(backend.matvec(matrix, x, bias)) for x in xs]
                    batch = [list(row) for row in backend.matmul(matrix, xs, bias)]
                    self.assertEqual(batch, single)  # matmul = matvec per vector
                    results.append(single)
                for other in results[1:]:
                    self.assertEqual(other, results[0])
                self.assertEqual(results[0][2], bias)

    def test_non_finite_inputs_give_nan(self):
        backend = self.native(threads=1, fast=True)
        rng = random.Random(2)
        data = model_blocks("Q8_0", 4, rng)
        matrix = backend.prepare_matrix(2, 64, _RawTensor("Q8_0", data))
        for bad in (math.inf, math.nan):
            x = [0.5] * 64
            x[40] = bad
            self.assertTrue(all(math.isnan(value) for value in backend.matvec(matrix, x)))

    def test_graph_models_stay_close(self):
        tokens = [1, 5, 270, 265, 17, 279, 3, 99, 42, 7, 150, 201]
        for dtype in RUNTIME_TYPES:
            with self.subTest(dtype=dtype):
                path = self.gguf(dtype)
                exact = self.load(path, accel="native")
                fast = self.load(path, accel="native", fast=True)
                self.assertTrue(fast.fast)
                expected, actual = graph_logits(exact, tokens), graph_logits(fast, tokens)
                agree = 0
                for row, ref in zip(actual, expected):
                    worst = max(abs(a - b) for a, b in zip(row, ref))
                    self.assertLessEqual(worst, 0.1 * max(abs(value) for value in ref))
                    agree += argmax(row) == argmax(ref)
                self.assertGreaterEqual(agree, 2 * len(tokens) // 3)
                # The prompt batches give the doubles of token by token.
                logits, cache = stepped(fast, tokens)
                for batch in (3, 32):
                    batched, batched_cache = prefilled(fast, tokens, batch)
                    self.assertEqual(batched, logits)
                    self.assertEqual(batched_cache.slots, cache.slots)
                # The exact mode is untouched: the python backend's logits.
                if dtype == "Q8_0":
                    reference = self.load(path, accel="python")
                    for row, ref in zip(graph_logits(exact, tokens[:3]),
                                        graph_logits(reference, tokens[:3])):
                        scale = max(1.0, max(abs(value) for value in ref))
                        self.assertLessEqual(max(abs(a - b) for a, b in zip(row, ref)),
                                             1e-9 * scale)

    @unittest.skipUnless(os.environ.get("WSBUILDER_QWEN3_GGUF"), "set WSBUILDER_QWEN3_GGUF "
                         "to a Qwen3 .gguf file")
    def test_real_qwen3_greedy_text(self):
        path = os.environ["WSBUILDER_QWEN3_GGUF"]
        messages = [{"role": "user", "content": "Explain in one paragraph what a hash "
                     "table is."}]
        texts = []
        for fast in (False, True):
            model = self.load(path, accel="native", fast=fast, max_context=256)
            texts.append(model.chat(messages, max_tokens=32, temperature=0,
                                    enable_thinking=False))
        exact, fast = texts
        common = len(os.path.commonprefix([exact, fast]))
        self.assertGreaterEqual(common, len(exact) // 2, (exact, fast))


class _ViewTensor:
    """A raw tensor whose bytes are given in place (``raw_views``), like a mapped GGUF."""

    encoding = "raw"

    def __init__(self, dtype, data, rows, offset=0):
        self.dtype = dtype
        self.shape = (rows, 0)
        self.storage = bytearray(offset) + bytearray(data)
        self.offset = offset

    def raw_views(self):
        with memoryview(self.storage) as view:
            return [view[self.offset:].toreadonly()]

    def raw_chunks(self):
        yield bytes(self.storage[self.offset:])


@unittest.skipUnless(HAS_COMPILER, "no C compiler")
class TestZeroCopy(unittest.TestCase):
    """Matrices used in place (read-only views, several parts) give the doubles
    of copied ones, in every product, SIMD level and mode."""

    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.directory = temporary.name

    def backend(self, **options):
        try:
            backend = accel.NativeAccel(threads=4, chunk_macs=1, **options)
        except accel.AccelError as exc:
            self.skipTest(str(exc))
        self.addCleanup(backend.close)
        return backend

    def copied(self, backend, rows, cols, source):
        with mock.patch.object(accel, "_zero_copy_functions", return_value=None):
            return backend.prepare_matrix(rows, cols, source)

    def assert_same_products(self, backend, matrix, expected):
        cols = matrix.cols
        xs = [array.array("d", [math.sin(1.7 * index + shift) for index in range(cols)])
              for shift in range(5)]
        bias = [0.25 * row for row in range(matrix.rows)]
        self.assertEqual(backend.matvec(matrix, xs[0]), backend.matvec(expected, xs[0]))
        self.assertEqual(backend.matvec(matrix, xs[0], bias),
                         backend.matvec(expected, xs[0], bias))
        self.assertEqual(backend.matmul(matrix, xs, bias), backend.matmul(expected, xs, bias))
        for index in (0, matrix.rows // 2, matrix.rows - 1):
            self.assertEqual(matrix.row(index), expected.row(index))

    def test_stacked_gguf_tensors_keep_one_part_each(self):
        from wsbuilder.graph_convert import open_gguf

        path = write_mixed_gguf(os.path.join(self.directory, "m.gguf"), tied=False)
        _spec, _tokenizer, weights = open_gguf(path)
        self.addCleanup(weights.close)
        groups = [["blk.0.attn_q.weight", "blk.0.attn_k.weight", "blk.0.attn_v.weight"],
                  ["blk.0.ffn_gate.weight", "blk.0.ffn_up.weight"],
                  ["blk.1.attn_q.weight", "blk.1.attn_k.weight", "blk.1.attn_v.weight"],
                  ["blk.1.ffn_gate.weight", "blk.1.ffn_up.weight"], ["output.weight"]]
        for simd in ("none", "auto"):
            for fast in (False, True):
                backend = self.backend(simd=simd, fast=fast)
                for names in groups:
                    with self.subTest(simd=simd, fast=fast, names=names):
                        stacked = _StackedTensor([weights.tensor(name) for name in names])
                        matrix = backend.prepare_matrix(*stacked.shape, stacked)
                        expected = self.copied(backend, *stacked.shape, stacked)
                        self.assertEqual(matrix.part_count, len(names))
                        self.assertEqual(expected.part_count, 1)
                        self.assertEqual(matrix.mapped_bytes, matrix.nbytes)
                        self.assertEqual(expected.mapped_bytes, 0)
                        self.assert_same_products(backend, matrix, expected)

    def test_unaligned_floats_are_copied_and_blocks_are_not(self):
        backend = self.backend()
        rng = random.Random(3)
        rows, cols = 6, 256
        for dtype in ("F32", "F64", "F16", "BF16", "Q8_0", "Q4_K"):
            if dtype in DEQUANTIZED_TYPES:
                block, _ = DEQUANTIZED_TYPES[dtype]
                data = random_blocks(dtype, rows * cols // block, rng, (-12, -7))
            else:
                data = raw_values(dtype, rows * cols, rng)
            for offset in (0, 1, 2):
                with self.subTest(dtype=dtype, offset=offset):
                    tensor = _ViewTensor(dtype, data, rows, offset)
                    matrix = backend.prepare_matrix(rows, cols, tensor)
                    expected = backend.prepare_matrix(rows, cols, _RawTensor(dtype, data))
                    aligned = offset % {"F32": 4, "F64": 8}.get(dtype, 1) == 0
                    self.assertEqual(matrix.mapped_bytes, len(data) if aligned else 0)
                    self.assert_same_products(backend, matrix, expected)

    def test_parts_are_checked(self):
        backend = self.backend()
        data = raw_values("F32", 4 * 8, random.Random(1))
        with self.assertRaisesRegex(ValueError, "expected 5"):
            backend.prepare_matrix(5, 8, _ViewTensor("F32", data, 4))
        with self.assertRaisesRegex(ValueError, "whole rows"):
            backend.prepare_matrix(4, 8, _ViewTensor("F32", data[:-4], 4))
        # A part without views: the stack is copied in one buffer.
        raw = _RawTensor("F32", data)
        raw.shape = (4, 8)
        mixed = _StackedTensor([_ViewTensor("F32", data, 4), raw])
        self.assertIsNone(mixed.raw_views())
        matrix = backend.prepare_matrix(8, 8, mixed)
        self.assertEqual((matrix.part_count, matrix.mapped_bytes), (1, 0))
        both = _StackedTensor([_ViewTensor("F32", data, 4), _ViewTensor("F32", data, 4)])
        stacked = backend.prepare_matrix(8, 8, both)
        self.assertEqual((stacked.part_count, stacked.mapped_bytes), (2, 2 * len(data)))
        self.assert_same_products(backend, stacked, matrix)
        # Parts whose bytes do not fit their rows are refused by the stack.
        bad = _StackedTensor([_ViewTensor("F32", data, 3), _ViewTensor("F32", data, 4)])
        with self.assertRaisesRegex(ValueError, "do not fit"):
            bad.raw_views()


if __name__ == "__main__":
    unittest.main()
