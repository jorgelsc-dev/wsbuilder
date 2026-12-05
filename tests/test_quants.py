"""ggml block types: dequantization, NDJSON storage and the native kernels.

The references below are ggml's ``dequantize_row_*`` written one value at a
time, rounding every float operation to float32 like the C code; the
library's decoders must give the same values bit for bit.
"""

import os
import random
import struct
import tempfile
import unittest

from wsbuilder import GGUFReader, ModelReader, ModelWriter
from wsbuilder.accel import AccelError, NativeAccel, PythonAccel
from wsbuilder.weights import DEQUANTIZED_TYPES, GGML_TYPES, _convert

BLOCK_TYPES = ("Q4_0", "Q4_1", "Q5_0", "Q5_1", "Q8_0", "Q2_K", "Q3_K", "Q4_K", "Q5_K", "Q6_K",
               "Q8_K")
RUNTIME_TYPES = tuple(name for name in BLOCK_TYPES if name != "Q8_K")
TYPE_IDS = {name: type_id for type_id, (name, _, _) in GGML_TYPES.items()}


def f32(value):
    return struct.unpack("<f", struct.pack("<f", value))[0]


def f16(data, offset):
    return struct.unpack_from("<e", data, offset)[0]


def u32(data, offset):
    return struct.unpack_from("<I", data, offset)[0]


def i8(value):
    return value - 256 if value > 127 else value


# -- ggml references, one block at a time ------------------------------------


def ref_q4_0(b):
    d = f16(b, 0)
    return ([f32(((b[2 + j] & 15) - 8) * d) for j in range(16)]
            + [f32(((b[2 + j] >> 4) - 8) * d) for j in range(16)])


def ref_q4_1(b):
    d, m = f16(b, 0), f16(b, 2)
    return ([f32(f32((b[4 + j] & 15) * d) + m) for j in range(16)]
            + [f32(f32((b[4 + j] >> 4) * d) + m) for j in range(16)])


def ref_q5_0(b):
    d, qh = f16(b, 0), u32(b, 2)
    low, high = [], []
    for j in range(16):
        x0 = ((b[6 + j] & 15) | (((qh >> j) << 4) & 0x10)) - 16
        x1 = ((b[6 + j] >> 4) | ((qh >> (j + 12)) & 0x10)) - 16
        low.append(f32(x0 * d))
        high.append(f32(x1 * d))
    return low + high


def ref_q5_1(b):
    d, m, qh = f16(b, 0), f16(b, 2), u32(b, 4)
    low, high = [], []
    for j in range(16):
        x0 = (b[8 + j] & 15) | (((qh >> j) << 4) & 0x10)
        x1 = (b[8 + j] >> 4) | ((qh >> (j + 12)) & 0x10)
        low.append(f32(f32(x0 * d) + m))
        high.append(f32(f32(x1 * d) + m))
    return low + high


def ref_q8_0(b):
    d = f16(b, 0)
    return [f32(i8(b[2 + j]) * d) for j in range(32)]


def ref_q2_k(b):
    d, dmin = f16(b, 80), f16(b, 82)
    out, q, scale_index = [], 16, 0
    for _ in range(2):
        for shift in (0, 2, 4, 6):
            for half in (0, 16):
                sc = b[scale_index]
                scale_index += 1
                dl, ml = f32(d * (sc & 15)), f32(dmin * (sc >> 4))
                out += [f32(f32(dl * ((b[q + half + lane] >> shift) & 3)) - ml)
                        for lane in range(16)]
        q += 32
    return out


def ref_q3_k(b):
    d = f16(b, 108)
    aux = list(struct.unpack_from("<3I", b, 96)) + [0]
    tmp = aux[2]
    m1, m2 = 0x03030303, 0x0F0F0F0F
    aux[2] = ((aux[0] >> 4) & m2) | (((tmp >> 4) & m1) << 4)
    aux[3] = ((aux[1] >> 4) & m2) | (((tmp >> 6) & m1) << 4)
    aux[0] = (aux[0] & m2) | (((tmp >> 0) & m1) << 4)
    aux[1] = (aux[1] & m2) | (((tmp >> 2) & m1) << 4)
    scales = [i8(byte) for byte in struct.pack("<4I", *aux)]
    out, q, bit, scale_index = [], 32, 1, 0
    for _ in range(2):
        for shift in (0, 2, 4, 6):
            for half in (0, 16):
                dl = f32(d * (scales[scale_index] - 32))
                scale_index += 1
                for lane in range(16):
                    value = ((b[q + half + lane] >> shift) & 3) - (
                        0 if b[half + lane] & bit else 4)
                    out.append(f32(dl * value))
            bit <<= 1
        q += 32
    return out


def scale_min_k4(j, q):
    if j < 4:
        return q[j] & 63, q[j + 4] & 63
    return (q[j + 4] & 15) | ((q[j - 4] >> 6) << 4), (q[j + 4] >> 4) | ((q[j] >> 6) << 4)


def ref_q4_k(b):
    d, dmin = f16(b, 0), f16(b, 2)
    scales = b[4:16]
    out = []
    for chunk in range(4):
        q = b[16 + 32 * chunk:48 + 32 * chunk]
        for half, shift in ((0, 0), (1, 4)):
            sc, m = scale_min_k4(2 * chunk + half, scales)
            d1, m1 = f32(d * sc), f32(dmin * m)
            out += [f32(f32(d1 * ((byte >> shift) & 15)) - m1) for byte in q]
    return out


def ref_q5_k(b):
    d, dmin = f16(b, 0), f16(b, 2)
    scales, qh = b[4:16], b[16:48]
    out = []
    for chunk in range(4):
        q = b[48 + 32 * chunk:80 + 32 * chunk]
        for half, shift in ((0, 0), (1, 4)):
            sc, m = scale_min_k4(2 * chunk + half, scales)
            d1, m1 = f32(d * sc), f32(dmin * m)
            bit = 1 << (2 * chunk + half)
            out += [f32(f32(d1 * (((byte >> shift) & 15) + (16 if qh[lane] & bit else 0))) - m1)
                    for lane, byte in enumerate(q)]
    return out


def ref_q6_k(b):
    d = f16(b, 208)
    out = [0.0] * 256
    for n in range(2):
        ql, qh, sc = 64 * n, 128 + 32 * n, 192 + 8 * n
        for lane in range(32):
            group = lane // 16
            quants = (
                ((b[ql + lane] & 15) | (((b[qh + lane] >> 0) & 3) << 4)) - 32,
                ((b[ql + lane + 32] & 15) | (((b[qh + lane] >> 2) & 3) << 4)) - 32,
                ((b[ql + lane] >> 4) | (((b[qh + lane] >> 4) & 3) << 4)) - 32,
                ((b[ql + lane + 32] >> 4) | (((b[qh + lane] >> 6) & 3) << 4)) - 32,
            )
            for part, quant in enumerate(quants):
                scale = f32(d * i8(b[sc + group + 2 * part]))
                out[128 * n + 32 * part + lane] = f32(scale * quant)
    return out


def ref_q8_k(b):
    d = struct.unpack_from("<f", b, 0)[0]
    return [f32(d * i8(b[4 + j])) for j in range(256)]


REFERENCES = {"Q4_0": ref_q4_0, "Q4_1": ref_q4_1, "Q5_0": ref_q5_0, "Q5_1": ref_q5_1,
              "Q8_0": ref_q8_0, "Q2_K": ref_q2_k, "Q3_K": ref_q3_k, "Q4_K": ref_q4_k,
              "Q5_K": ref_q5_k, "Q6_K": ref_q6_k, "Q8_K": ref_q8_k}
#: Offsets of the f16 scales in each block (random bytes there could be NaN).
HALF_OFFSETS = {"Q4_0": (0,), "Q4_1": (0, 2), "Q5_0": (0,), "Q5_1": (0, 2), "Q8_0": (0,),
                "Q2_K": (80, 82), "Q3_K": (108,), "Q4_K": (0, 2), "Q5_K": (0, 2),
                "Q6_K": (208,)}


def random_blocks(name, count, rng, exponents=(-20, 4)):
    values, size = DEQUANTIZED_TYPES[name]
    data = bytearray()
    for _ in range(count):
        block = bytearray(rng.randrange(256) for _ in range(size))
        for offset in HALF_OFFSETS.get(name, ()):
            # Scales across the f16 range, subnormals included.
            scale = rng.choice((1, -1)) * 2.0 ** rng.uniform(*exponents)
            block[offset:offset + 2] = struct.pack("<e", scale)
        if name == "Q8_K":
            block[0:4] = struct.pack("<f", rng.uniform(-1, 1))
        data += block
    return bytes(data)


def reference(name, data):
    size = DEQUANTIZED_TYPES[name][1]
    out = []
    for start in range(0, len(data), size):
        out += REFERENCES[name](data[start:start + size])
    return out


class TestDequantization(unittest.TestCase):
    def test_every_type_matches_ggml_bit_for_bit(self):
        rng = random.Random(11)
        for name in BLOCK_TYPES:
            with self.subTest(name=name):
                data = random_blocks(name, 6, rng)
                count = 6 * DEQUANTIZED_TYPES[name][0]
                values = _convert(name, memoryview(data), count)
                self.assertEqual(values.typecode, "f")
                self.assertEqual(values.tolist(), reference(name, data))

    def test_known_q4_k_block(self):
        # d = 0.5, dmin = 0.25; group j has scale j + 1 and min j; nibbles 0..15.
        scales = bytes([1, 2, 3, 4, 0, 1, 2, 3]) + bytes([0x45, 0x56, 0x67, 0x78])
        data = struct.pack("<ee", 0.5, 0.25) + scales + bytes(
            (index % 16) | ((15 - index % 16) << 4) for index in range(128))
        values = _convert("Q4_K", memoryview(data), 256).tolist()
        self.assertEqual(values[:3], [0.0, 0.5, 1.0])  # 0.5 * 1 * q - 0.25 * 0
        self.assertEqual(values[32], 0.5 * 2 * 15 - 0.25 * 1)
        self.assertEqual(values, reference("Q4_K", data))

    def test_gguf_tensors_dequantize(self):
        from test_weights import gguf_bytes

        rng = random.Random(5)
        tensors, expected = [], {}
        for name in BLOCK_TYPES:
            values = DEQUANTIZED_TYPES[name][0]
            data = random_blocks(name, 2, rng)
            tensors.append((name.lower(), (values, 2), TYPE_IDS[name], data))  # ne[0] first
            expected[name.lower()] = reference(name, data)
        with tempfile.TemporaryDirectory() as directory:
            path = os.path.join(directory, "q.gguf")
            with open(path, "wb") as handle:
                handle.write(gguf_bytes([], tensors))
            with GGUFReader(path) as reader:
                for key, values in expected.items():
                    tensor = reader.tensor(key)
                    flat = [value for row in tensor.rows() for value in row]
                    self.assertEqual(flat, values, key)


class TestRuntimeTypes(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.directory = temporary.name
        self._saved = os.environ.get("WSBUILDER_CACHE")
        os.environ["WSBUILDER_CACHE"] = os.path.join(self.directory, "cache")
        self.addCleanup(self._restore)

    def _restore(self):
        if self._saved is None:
            os.environ.pop("WSBUILDER_CACHE", None)
        else:
            os.environ["WSBUILDER_CACHE"] = self._saved

    def write_model(self, tensors):
        writer = ModelWriter(architecture="test")
        for name, (dtype, shape, data) in tensors.items():
            writer.add_tensor_bytes(name, data, shape=shape, dtype=dtype)
        path = os.path.join(self.directory, "model.ndjson")
        writer.write(path)
        reader = ModelReader(path)
        self.addCleanup(reader.close)
        return reader

    def sample(self, rows=3):
        rng = random.Random(3)
        tensors = {}
        for name in RUNTIME_TYPES:
            block = DEQUANTIZED_TYPES[name][0]
            cols = 512 if block == 256 else 96
            data = random_blocks(name, rows * cols // block, rng)
            tensors[name] = (name, (rows, cols), data)
        return tensors

    def test_ndjson_round_trip_and_row_reads(self):
        tensors = self.sample()
        reader = self.write_model(tensors)
        for name, (_dtype, (rows, cols), data) in tensors.items():
            with self.subTest(name=name):
                tensor = reader.tensor(name)
                self.assertEqual((tensor.dtype, tensor.nbytes), (name, len(data)))
                self.assertEqual(tensor.raw(), data)
                expected = reference(name, data)
                self.assertEqual(tensor.to_array().tolist(), expected)
                self.assertEqual(tensor.row_array(2).tolist(), expected[2 * cols:])
                self.assertEqual(len(list(tensor.row_arrays())), rows)

    def test_block_size_is_checked(self):
        writer = ModelWriter()
        with self.assertRaises(ValueError):
            writer.add_tensor_bytes("w", b"\x00" * 144, shape=(2, 128), dtype="Q4_K")

    def test_native_kernels_use_the_exact_weights(self):
        try:
            native = NativeAccel(threads=2)
        except AccelError as exc:
            self.skipTest(f"no native backend: {exc}")
        self.addCleanup(native.close)
        python = PythonAccel()
        tensors = self.sample()
        reader = self.write_model(tensors)
        rng = random.Random(9)
        for name, (_dtype, (rows, cols), data) in tensors.items():
            with self.subTest(name=name):
                tensor = reader.tensor(name)
                matrix = native.prepare_matrix(rows, cols, tensor)
                self.assertEqual(matrix.dtype, name)  # kept as raw blocks
                expected = reference(name, data)
                # One-hot inputs pick single weights: they must be exact.
                for column in rng.sample(range(cols), 8):
                    x = [0.0] * cols
                    x[column] = 1.0
                    self.assertEqual(list(native.matvec(matrix, x)),
                                     [expected[row * cols + column] for row in range(rows)])
                x = [rng.uniform(-1, 1) for _ in range(cols)]
                fast = native.matvec(matrix, x, [0.5] * rows)
                slow = python.matvec(python.prepare_matrix(rows, cols, tensor), x, [0.5] * rows)
                for a, b in zip(fast, slow):
                    self.assertAlmostEqual(a, b, delta=1e-9 * max(1.0, abs(b)))
                self.assertEqual(matrix.row(1), expected[cols:2 * cols])


if __name__ == "__main__":
    unittest.main()
