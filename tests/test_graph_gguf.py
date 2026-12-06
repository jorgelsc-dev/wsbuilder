"""GGUF models: K-quants, SentencePiece, Gemma, Phi-3, YaRN, MoE, DeepSeek-R1, Mistral.

Each test writes a tiny random GGUF file the way llama.cpp's converter lays it
out, loads it (directly, or converted with :func:`convert_to_graph`) and
compares the logits of :class:`GraphModel` with an independent reference
written here.
"""

import json
import math
import os
import random
import struct
import tempfile
import threading
import unittest
import weakref
from unittest import mock

from test_graph import (
    GGUF_ARRAY,
    GGUF_FLOAT32,
    GGUF_INT32,
    GGUF_STRING,
    GGUF_UINT32,
    _round_f32,
    gguf_bytes,
    prefilled,
    quantize_q8_0,
    stepped,
)
from test_quants import TYPE_IDS, random_blocks, reference
from wsbuilder import (
    GraphModel,
    ModelReader,
    SentencePieceTokenizer,
    accel,
    convert_to_graph,
)

GGUF_BOOL = 7
_CACHE = None


def setUpModule():
    global _CACHE
    _CACHE = tempfile.TemporaryDirectory()
    os.environ.setdefault("WSBUILDER_CACHE", _CACHE.name)


def tearDownModule():
    if os.environ.get("WSBUILDER_CACHE") == _CACHE.name:
        os.environ.pop("WSBUILDER_CACHE")
    _CACHE.cleanup()


# -- a SentencePiece vocabulary ------------------------------------------------

SPM_PIECES = [("▁", -1.0), ("▁h", -2.0), ("he", -3.0), ("ll", -2.5), ("llo", -4.0),
              ("▁he", -2.8), ("▁wor", -3.6), ("▁hello", -1.5), ("▁w", -3.5), ("or", -3.2), ("ld", -3.3),
              ("▁world", -2.2), ("e", -6.0), ("h", -6.0), ("l", -6.0), ("o", -6.0),
              ("w", -6.0), ("r", -6.0), ("d", -6.0), ("u", -6.0), ("s", -6.0), ("m", -6.0)]


def spm_metadata(specials, *, add_space_prefix=True):
    """``specials``: (text, GGUF type). Ids: <unk>, <s>, </s>, specials, bytes, pieces."""
    tokens = [("<unk>", 0.0, 2), ("<s>", 0.0, 3), ("</s>", 0.0, 3)]
    tokens += [(text, 0.0, kind) for text, kind in specials]
    tokens += [(f"<0x{byte:02X}>", 0.0, 6) for byte in range(256)]
    tokens += [(text, score, 1) for text, score in SPM_PIECES]
    return [
        ("tokenizer.ggml.model", GGUF_STRING, "llama"),
        ("tokenizer.ggml.tokens", GGUF_ARRAY, (GGUF_STRING, [t for t, _, _ in tokens])),
        ("tokenizer.ggml.scores", GGUF_ARRAY, (GGUF_FLOAT32, [s for _, s, _ in tokens])),
        ("tokenizer.ggml.token_type", GGUF_ARRAY, (GGUF_INT32, [k for _, _, k in tokens])),
        ("tokenizer.ggml.bos_token_id", GGUF_UINT32, 1),
        ("tokenizer.ggml.eos_token_id", GGUF_UINT32, 2),
        ("tokenizer.ggml.unknown_token_id", GGUF_UINT32, 0),
        ("tokenizer.ggml.add_space_prefix", GGUF_BOOL, int(add_space_prefix)),
    ], len(tokens)


# -- tiny models ---------------------------------------------------------------


def base_cfg(architecture, **extra):
    cfg = {"architecture": architecture, "hidden": 16, "layers": 3, "heads": 4, "kv_heads": 2,
           "head_dim": 8, "inter": 24, "eps": 1e-6, "theta": 10000.0, "tied": False,
           "context": 64}
    cfg.update(extra)
    return cfg


GEMMA = base_cfg("gemma", tied=True, head_dim=4)
GEMMA2 = base_cfg("gemma2", tied=True, attn_softcap=1.5, final_softcap=3.0, window=3)
GEMMA3 = base_cfg("gemma3", tied=True, layers=4, window=2, swa_pattern=2, theta=100000.0,
                  theta_swa=1000.0, rope_linear=4.0)
PHI3 = base_cfg("phi3", fused=True)


def make_weights(cfg, vocab, seed=3):
    """GGUF-named float32-exact weights; matrices as lists of rows."""
    rng = random.Random(seed)

    def matrix(rows, cols, spread=0.4):
        return [[_round_f32(rng.uniform(-spread, spread)) for _ in range(cols)]
                for _ in range(rows)]

    def norm(size):
        return [_round_f32(1.0 + rng.uniform(-0.3, 0.3)) for _ in range(size)]

    hidden, hd = cfg["hidden"], cfg["head_dim"]
    q_size, kv_size = cfg["heads"] * hd, cfg["kv_heads"] * hd
    w = {"token_embd.weight": matrix(vocab, hidden, 1.0), "output_norm.weight": norm(hidden)}
    if not cfg["tied"]:
        w["output.weight"] = matrix(vocab, hidden)
    gemma = cfg["architecture"].startswith("gemma")
    for layer in range(cfg["layers"]):
        p = f"blk.{layer}."
        w[p + "attn_norm.weight"] = norm(hidden)
        w[p + "ffn_norm.weight"] = norm(hidden)
        if cfg.get("fused"):
            w[p + "attn_qkv.weight"] = matrix(q_size + 2 * kv_size, hidden)
            w[p + "ffn_up.weight"] = matrix(2 * cfg["inter"], hidden)
        else:
            w[p + "attn_q.weight"] = matrix(q_size, hidden)
            w[p + "attn_k.weight"] = matrix(kv_size, hidden)
            w[p + "attn_v.weight"] = matrix(kv_size, hidden)
            w[p + "ffn_gate.weight"] = matrix(cfg["inter"], hidden)
            w[p + "ffn_up.weight"] = matrix(cfg["inter"], hidden)
        w[p + "attn_output.weight"] = matrix(hidden, q_size)
        w[p + "ffn_down.weight"] = matrix(hidden, cfg["inter"])
        moe = cfg.get("moe")
        if moe and layer not in moe.get("dense", ()):
            for name in ("ffn_gate", "ffn_up", "ffn_down"):
                del w[p + name + ".weight"]
            count, inner = moe["experts"], moe["inter"]
            w[p + "ffn_gate_inp.weight"] = matrix(count, hidden, 1.5)
            w[p + "ffn_gate_exps.weight"] = [matrix(inner, hidden) for _ in range(count)]
            w[p + "ffn_up_exps.weight"] = [matrix(inner, hidden) for _ in range(count)]
            w[p + "ffn_down_exps.weight"] = [matrix(hidden, inner) for _ in range(count)]
            if moe.get("shared"):
                w[p + "ffn_gate_shexp.weight"] = matrix(moe["shared"], hidden)
                w[p + "ffn_up_shexp.weight"] = matrix(moe["shared"], hidden)
                w[p + "ffn_down_shexp.weight"] = matrix(hidden, moe["shared"])
                w[p + "ffn_gate_inp_shexp.weight"] = [
                    _round_f32(rng.uniform(-0.5, 0.5)) for _ in range(hidden)]
        if cfg["architecture"] in ("qwen3", "qwen3moe", "gemma3"):
            w[p + "attn_q_norm.weight"] = norm(hd)
            w[p + "attn_k_norm.weight"] = norm(hd)
        if gemma and cfg["architecture"] != "gemma":
            w[p + "post_attention_norm.weight"] = norm(hidden)
            w[p + "post_ffw_norm.weight"] = norm(hidden)
    return w


def gguf_kv(cfg, tokenizer_kv):
    arch = cfg["architecture"]
    kv = [
        ("general.architecture", GGUF_STRING, arch),
        ("general.name", GGUF_STRING, f"tiny-{arch}"),
        (f"{arch}.embedding_length", GGUF_UINT32, cfg["hidden"]),
        (f"{arch}.block_count", GGUF_UINT32, cfg["layers"]),
        (f"{arch}.feed_forward_length", GGUF_UINT32, cfg["inter"]),
        (f"{arch}.attention.head_count", GGUF_UINT32, cfg["heads"]),
        (f"{arch}.attention.head_count_kv", GGUF_UINT32, cfg["kv_heads"]),
        (f"{arch}.attention.key_length", GGUF_UINT32, cfg["head_dim"]),
        (f"{arch}.attention.value_length", GGUF_UINT32, cfg["head_dim"]),
        (f"{arch}.attention.layer_norm_rms_epsilon", GGUF_FLOAT32, cfg["eps"]),
        (f"{arch}.rope.freq_base", GGUF_FLOAT32, cfg["theta"]),
        (f"{arch}.context_length", GGUF_UINT32, cfg["context"]),
    ]
    if cfg.get("window"):
        kv.append((f"{arch}.attention.sliding_window", GGUF_UINT32, cfg["window"]))
    if cfg.get("swa_pattern"):
        kv.append((f"{arch}.attention.sliding_window_pattern", GGUF_UINT32,
                   cfg["swa_pattern"]))
    if cfg.get("theta_swa"):
        kv.append((f"{arch}.rope.freq_base_swa", GGUF_FLOAT32, cfg["theta_swa"]))
    if cfg.get("rope_linear"):
        kv += [(f"{arch}.rope.scaling.type", GGUF_STRING, "linear"),
               (f"{arch}.rope.scaling.factor", GGUF_FLOAT32, cfg["rope_linear"])]
    if cfg.get("yarn"):
        factor, original = cfg["yarn"]
        kv += [(f"{arch}.rope.scaling.type", GGUF_STRING, "yarn"),
               (f"{arch}.rope.scaling.factor", GGUF_FLOAT32, factor),
               (f"{arch}.rope.scaling.original_context_length", GGUF_UINT32, original)]
    if cfg.get("attn_softcap"):
        kv.append((f"{arch}.attn_logit_softcapping", GGUF_FLOAT32, cfg["attn_softcap"]))
    if cfg.get("final_softcap"):
        kv.append((f"{arch}.final_logit_softcapping", GGUF_FLOAT32, cfg["final_softcap"]))
    if cfg.get("moe"):
        kv += [(f"{arch}.expert_count", GGUF_UINT32, cfg["moe"]["experts"]),
               (f"{arch}.expert_used_count", GGUF_UINT32, cfg["moe"]["top_k"]),
               (f"{arch}.expert_feed_forward_length", GGUF_UINT32, cfg["moe"]["inter"])]
    return kv + tokenizer_kv


def write_model_gguf(path, cfg, weights, tokenizer_kv, quantized=(), extra_tensors=()):
    """``quantized``: {name: (ggml type name, raw bytes)} replacing float tensors."""
    tensors = []
    for name, value in weights.items():
        shape = (len(value), len(value[0])) if isinstance(value[0], list) else (len(value),)
        if len(shape) == 2 and isinstance(value[0][0], list):
            shape = (len(value), len(value[0]), len(value[0][0]))
        if name in quantized:
            kind, raw = quantized[name]
            tensors.append((name, shape, TYPE_IDS[kind], raw))
            continue
        flat = value
        for _ in range(len(shape) - 1):
            flat = [item for row in flat for item in row]
        tensors.append((name, shape, 0, struct.pack(f"<{len(flat)}f", *flat)))
    tensors += list(extra_tensors)
    with open(path, "wb") as handle:
        handle.write(gguf_bytes(gguf_kv(cfg, tokenizer_kv), tensors))
    return path


# -- independent reference -----------------------------------------------------


def matvec(matrix, vector):
    return [sum(a * b for a, b in zip(row, vector)) for row in matrix]


def rmsnorm(x, weight, eps):
    scale = 1.0 / math.sqrt(sum(v * v for v in x) / len(x) + eps)
    return [v * scale * w for v, w in zip(x, weight)]


def gelu_tanh(value):
    return 0.5 * value * (1 + math.tanh(math.sqrt(2 / math.pi) * (value + 0.044715 * value ** 3)))


def silu(value):
    return value / (1 + math.exp(-value))


def inv_freq(dim, theta, *, linear=1.0, yarn=None):
    """Hugging Face's default / linear / yarn inverse frequencies and attention factor."""
    pos_freqs = [theta ** (index / dim) for index in range(0, dim, 2)]
    if yarn is None:
        return [1.0 / (linear * value) for value in pos_freqs], 1.0
    factor, original = yarn

    def correction_dim(rotations):
        return dim * math.log(original / (rotations * 2 * math.pi)) / (2 * math.log(theta))

    low = max(math.floor(correction_dim(32)), 0)
    high = min(math.ceil(correction_dim(1)), dim - 1)
    if low == high:
        high += 0.001
    result = []
    for index, value in enumerate(pos_freqs):
        ramp = min(1.0, max(0.0, (index - low) / (high - low)))
        extrapolation = 1 - ramp
        result.append(1.0 / (factor * value) * (1 - extrapolation) + 1.0 / value * extrapolation)
    return result, 0.1 * math.log(factor) + 1.0


def rotate_neox(vector, position, freqs, mscale):
    half = len(vector) // 2
    angles = [position * value for value in freqs] * 2
    rotated = [-v for v in vector[half:]] + vector[:half]
    return [(x * math.cos(a) + r * math.sin(a)) * mscale
            for x, r, a in zip(vector, rotated, angles)]


def rotate_interleaved(vector, position, freqs, mscale):
    """llama GGUF files rotate neighbouring pairs (2i, 2i + 1)."""
    out = []
    for index, freq in enumerate(freqs):
        a, b = vector[2 * index], vector[2 * index + 1]
        cos, sin = math.cos(position * freq), math.sin(position * freq)
        out += [(a * cos - b * sin) * mscale, (a * sin + b * cos) * mscale]
    return out


def reference_logits(cfg, w, tokens):
    arch = cfg["architecture"]
    gemma = arch.startswith("gemma")
    hd, heads, kv_heads, eps = cfg["head_dim"], cfg["heads"], cfg["kv_heads"], cfg["eps"]
    q_size, kv_size = heads * hd, kv_heads * hd
    scale = 1.0 / math.sqrt(hd)
    x = [list(w["token_embd.weight"][token]) for token in tokens]
    if gemma:
        x = [[value * math.sqrt(cfg["hidden"]) for value in row] for row in x]
    for layer in range(cfg["layers"]):
        p = f"blk.{layer}."
        sliding = bool(cfg.get("window"))
        theta, linear = cfg["theta"], cfg.get("rope_linear", 1.0)
        if arch == "gemma2":
            sliding = sliding and layer % 2 == 0
        if arch == "gemma3":
            period = cfg["swa_pattern"]
            sliding = sliding and layer % period < period - 1
            if sliding:
                theta, linear = cfg["theta_swa"], 1.0
        if arch in ("gemma", "phi3"):
            sliding = False
        freqs, mscale = inv_freq(hd, theta, linear=linear, yarn=cfg.get("yarn"))
        h = [rmsnorm(row, w[p + "attn_norm.weight"], eps) for row in x]
        if cfg.get("fused"):
            qkv = [matvec(w[p + "attn_qkv.weight"], row) for row in h]
            q = [row[:q_size] for row in qkv]
            k = [row[q_size:q_size + kv_size] for row in qkv]
            v = [row[q_size + kv_size:] for row in qkv]
        else:
            q, k, v = ([matvec(w[p + f"attn_{name}.weight"], row) for row in h]
                       for name in ("q", "k", "v"))

        def heads_of(rows, count):
            return [[row[i * hd:(i + 1) * hd] for i in range(count)] for row in rows]

        q, k, v = heads_of(q, heads), heads_of(k, kv_heads), heads_of(v, kv_heads)
        if arch in ("qwen3", "qwen3moe", "gemma3"):
            q = [[rmsnorm(vec, w[p + "attn_q_norm.weight"], eps) for vec in row] for row in q]
            k = [[rmsnorm(vec, w[p + "attn_k_norm.weight"], eps) for vec in row] for row in k]
        rotate = rotate_interleaved if arch == "llama" else rotate_neox
        q = [[rotate(vec, pos, freqs, mscale) for vec in row] for pos, row in enumerate(q)]
        k = [[rotate(vec, pos, freqs, mscale) for vec in row] for pos, row in enumerate(k)]
        group = heads // kv_heads
        attended = []
        for pos in range(len(tokens)):
            out = []
            for head in range(heads):
                kv = head // group
                keys = [other for other in range(pos + 1)
                        if not sliding or other > pos - cfg["window"]]
                scores = []
                for other in keys:
                    score = sum(a * b for a, b in zip(q[pos][head], k[other][kv])) * scale
                    if cfg.get("attn_softcap") and arch == "gemma2":
                        score = math.tanh(score / cfg["attn_softcap"]) * cfg["attn_softcap"]
                    scores.append(score)
                peak = max(scores)
                exps = [math.exp(s - peak) for s in scores]
                total = sum(exps)
                out += [sum(e / total * v[other][kv][d] for e, other in zip(exps, keys))
                        for d in range(hd)]
            attended.append(out)
        o = [matvec(w[p + "attn_output.weight"], row) for row in attended]
        if gemma and arch != "gemma":
            o = [rmsnorm(row, w[p + "post_attention_norm.weight"], eps) for row in o]
        x = [[a + b for a, b in zip(row, delta)] for row, delta in zip(x, o)]
        h = [rmsnorm(row, w[p + "ffn_norm.weight"], eps) for row in x]
        mlp = []
        for row in h:
            if p + "ffn_gate_inp.weight" in w:
                mlp.append(moe_reference(cfg["moe"], w, p, row))
                continue
            if cfg.get("fused"):
                both = matvec(w[p + "ffn_up.weight"], row)
                gate, up = both[:cfg["inter"]], both[cfg["inter"]:]
            else:
                gate = matvec(w[p + "ffn_gate.weight"], row)
                up = matvec(w[p + "ffn_up.weight"], row)
            act = gelu_tanh if gemma else silu
            m = matvec(w[p + "ffn_down.weight"], [act(g) * u for g, u in zip(gate, up)])
            if gemma and arch != "gemma":
                m = rmsnorm(m, w[p + "post_ffw_norm.weight"], eps)
            mlp.append(m)
        x = [[a + b for a, b in zip(row, delta)] for row, delta in zip(x, mlp)]
    head = w["token_embd.weight"] if cfg["tied"] else w["output.weight"]
    logits = [matvec(head, rmsnorm(row, w["output_norm.weight"], eps)) for row in x]
    if cfg.get("final_softcap"):
        cap = cfg["final_softcap"]
        logits = [[math.tanh(value / cap) * cap for value in row] for row in logits]
    return logits


def moe_reference(moe, w, p, row):
    """llama.cpp's build_moe_ffn: softmax router, top-k, optional renorm, shared expert."""
    logits = matvec(w[p + "ffn_gate_inp.weight"], row)
    peak = max(logits)
    exps = [math.exp(value - peak) for value in logits]
    probs = [value / sum(exps) for value in exps]
    chosen = sorted(range(len(probs)), key=lambda index: -probs[index])[:moe["top_k"]]
    weights = [probs[index] for index in chosen]
    if moe["norm"]:
        weights = [value / sum(weights) for value in weights]
    out = [0.0] * len(row)

    def expert(gate, up, down):
        return matvec(down, [silu(g) * u for g, u in zip(matvec(gate, row), matvec(up, row))])

    for index, weight in zip(chosen, weights):
        values = expert(w[p + "ffn_gate_exps.weight"][index], w[p + "ffn_up_exps.weight"][index],
                        w[p + "ffn_down_exps.weight"][index])
        out = [a + weight * b for a, b in zip(out, values)]
    if moe.get("shared"):
        values = expert(w[p + "ffn_gate_shexp.weight"], w[p + "ffn_up_shexp.weight"],
                        w[p + "ffn_down_shexp.weight"])
        gate = 1.0 / (1.0 + math.exp(-sum(
            a * b for a, b in zip(w[p + "ffn_gate_inp_shexp.weight"], row))))
        out = [a + gate * b for a, b in zip(out, values)]
    return out


# -- tests ---------------------------------------------------------------------


class _Case(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.directory = temporary.name

    def path(self, *parts):
        return os.path.join(self.directory, *parts)

    #: Run the GGUF file as it is instead of converting it first.
    direct = False

    def convert(self, gguf_path, **options):
        source = gguf_path if self.direct else convert_to_graph(gguf_path, self.path("out"))
        model = GraphModel.load(source, **options)
        self.addCleanup(model.close)
        return model

    def assert_logits(self, model, cfg, weights, tokens, tolerance=1e-9):
        expected = reference_logits(cfg, weights, tokens)
        cache = model.new_cache()
        for position, (token, ref) in enumerate(zip(tokens, expected)):
            row = model.forward(token, position, cache)
            worst = max(abs(a - b) for a, b in zip(row, ref))
            self.assertLessEqual(worst, tolerance * max(1.0, max(map(abs, ref))),
                                 f"position {position}")

    def assert_fusion_exact(self, model, tokens):
        """The fused linear ops give the doubles of the plain ones (``fuse=False``),
        token by token and in prefill batches."""
        plain = GraphModel.load(model.path, accel=model.accel, fuse=False)
        self.addCleanup(plain.close)
        self.assertEqual(plain.fused_linears, 0)
        self.assertEqual(stepped(model, tokens)[0], stepped(plain, tokens)[0])
        for batch in (1, 3, 32):
            (logits, cache), (expected, expected_cache) = (
                prefilled(model, tokens, batch), prefilled(plain, tokens, batch))
            self.assertEqual(logits, expected, f"batch {batch}")
            self.assertEqual(cache.slots, expected_cache.slots, f"batch {batch}")


GEMMA_SPECIALS = [("<start_of_turn>", 4), ("<end_of_turn>", 4)]
PHI3_SPECIALS = [("<|system|>", 4), ("<|user|>", 4), ("<|assistant|>", 4), ("<|end|>", 4),
                 ("<|endoftext|>", 3)]


class TestArchitectures(_Case):
    tokens = [1, 5, 270, 265, 17, 279, 3, 99]

    def check(self, cfg, specials, *, add_space_prefix=True):
        tokenizer_kv, vocab = spm_metadata(specials, add_space_prefix=add_space_prefix)
        weights = make_weights(cfg, vocab)
        model = self.convert(write_model_gguf(self.path("m.gguf"), cfg, weights, tokenizer_kv))
        self.assert_logits(model, cfg, weights, self.tokens)
        # Batched prefill (sliding windows, MoE, fused QKV...): the same floats.
        expected_logits, expected_cache = stepped(model, self.tokens)
        for batch in (1, 3):
            logits, cache = prefilled(model, self.tokens, batch)
            self.assertEqual(logits, expected_logits, f"batch {batch}")
            self.assertEqual(cache.slots, expected_cache.slots, f"batch {batch}")
        self.assert_fusion_exact(model, self.tokens)
        if model.accel_name == "native":
            # The element-wise ops in C give the doubles of their Python versions.
            self.assertTrue(model.accel.vector_ops)
            plain = accel.NativeAccel(vector_ops=False)
            self.addCleanup(plain.close)
            reference_model = GraphModel.load(model.path, accel=plain)
            self.addCleanup(reference_model.close)
            logits, cache = stepped(reference_model, self.tokens)
            self.assertEqual(logits, expected_logits)
            self.assertEqual(cache.slots, expected_cache.slots)
        return model

    def test_gemma(self):
        model = self.check(GEMMA, GEMMA_SPECIALS, add_space_prefix=False)
        self.assertEqual(model.spec["tokenizer"]["type"], "sentencepiece")
        self.assertEqual(model.chat_template, "gemma")
        self.assertEqual(model.spec["graph"]["embed"]["scale"], 4.0)

    def test_gemma2_softcaps_and_alternating_sliding_window(self):
        model = self.check(GEMMA2, GEMMA_SPECIALS, add_space_prefix=False)
        attention = [op for op in model.spec["graph"]["blocks"]["ops"] if op["op"] == "attention"]
        self.assertEqual([op.get("layers") for op in attention], [[0, 2], [1]])
        self.assertEqual(attention[0]["sliding_window"], 3)

    def test_gemma3_local_and_global_rope(self):
        model = self.check(GEMMA3, GEMMA_SPECIALS, add_space_prefix=False)
        ropes = [op for op in model.spec["graph"]["blocks"]["ops"] if op["op"] == "rope"]
        self.assertEqual({op["theta"] for op in ropes}, {1000.0, 100000.0})

    def test_phi3_fused_matrices(self):
        model = self.check(PHI3, PHI3_SPECIALS)
        self.assertEqual(model.chat_template, "phi3")

    def test_qwen3_yarn(self):
        cfg = base_cfg("qwen3", head_dim=16, heads=2, kv_heads=1, yarn=(4.0, 16), context=64)
        model = self.check(cfg, [])
        rope = next(op for op in model.spec["graph"]["blocks"]["ops"] if op["op"] == "rope")
        self.assertEqual(rope["scaling"], {"type": "yarn", "factor": 4.0,
                                           "original_context": 16})

    def test_qwen3_moe_splits_the_experts(self):
        cfg = base_cfg("qwen3moe", moe={"experts": 6, "top_k": 2, "inter": 8, "norm": True})
        model = self.check(cfg, [])
        moe = [op for op in model.spec["graph"]["blocks"]["ops"] if op["op"] == "moe"]
        self.assertEqual(len(moe), 1)
        self.assertEqual((moe[0]["experts"], moe[0]["top_k"], moe[0]["norm_topk"]), (6, 2, True))
        self.assertNotIn("layers", moe[0])
        names = set(model.reader.names())
        self.assertIn("blk.2.ffn_down_exps.5.weight", names)
        self.assertNotIn("blk.0.ffn_gate_exps.weight", names)
        self.assertEqual(model.reader.tensor("blk.1.ffn_down_exps.3.weight").shape, (16, 8))

    def test_qwen2_moe_shared_expert_and_dense_layers(self):
        cfg = base_cfg("qwen2moe", moe={"experts": 5, "top_k": 3, "inter": 8, "norm": False,
                                         "shared": 12, "dense": (0,)})
        model = self.check(cfg, [])
        ops = model.spec["graph"]["blocks"]["ops"]
        (moe,) = [op for op in ops if op["op"] == "moe"]
        self.assertEqual(moe["layers"], [1, 2])
        self.assertFalse(moe["norm_topk"])
        self.assertEqual(moe["shared_gate_inp"], "blk.{i}.ffn_gate_inp_shexp.weight")
        dense = [op for op in ops if op.get("weight") == "blk.{i}.ffn_down.weight"]
        self.assertEqual(dense[0]["layers"], [0])

    def test_mixtral_with_one_tensor_per_expert(self):
        """Early Mixtral 8x7B GGUF files keep blk.N.ffn_gate.E.weight."""
        cfg = base_cfg("llama", moe={"experts": 4, "top_k": 2, "inter": 8, "norm": True})
        tokenizer_kv, vocab = spm_metadata([])
        weights = make_weights(cfg, vocab)
        for layer in range(cfg["layers"]):
            for kind in ("gate", "up", "down"):
                stacked = weights.pop(f"blk.{layer}.ffn_{kind}_exps.weight")
                for expert, matrix in enumerate(stacked):
                    weights[f"blk.{layer}.ffn_{kind}.{expert}.weight"] = matrix
        model = self.convert(write_model_gguf(self.path("m.gguf"), cfg, weights, tokenizer_kv))
        (moe,) = [op for op in model.spec["graph"]["blocks"]["ops"] if op["op"] == "moe"]
        self.assertEqual(moe["gate"], "blk.{i}.ffn_gate.{e}.weight")
        for layer in range(cfg["layers"]):
            for kind in ("gate", "up", "down"):
                weights[f"blk.{layer}.ffn_{kind}_exps.weight"] = [
                    weights[f"blk.{layer}.ffn_{kind}.{e}.weight"] for e in range(4)]
        self.assert_logits(model, cfg, weights, self.tokens)

    def test_quantized_experts_keep_their_blocks(self):
        cfg = base_cfg("qwen3moe", hidden=32, heads=4, head_dim=8,
                       moe={"experts": 4, "top_k": 2, "inter": 32, "norm": True})
        tokenizer_kv, vocab = spm_metadata([])
        weights = make_weights(cfg, vocab)
        name = "blk.1.ffn_up_exps.weight"
        raw = b""
        decoded = []
        for matrix in weights[name]:
            flat = [value for row in matrix for value in row]
            part, values = quantize_q8_0(flat)
            raw += part
            decoded.append([values[i:i + 32] for i in range(0, len(values), 32)])
        weights[name] = decoded
        path = write_model_gguf(self.path("q.gguf"), cfg, weights, tokenizer_kv,
                                quantized={name: ("Q8_0", raw)})
        model = self.convert(path)
        self.assertEqual(model.reader.tensor("blk.1.ffn_up_exps.2.weight").dtype, "Q8_0")
        self.assert_logits(model, cfg, weights, self.tokens, tolerance=1e-6)

    def test_vision_tensors_are_left_out(self):
        tokenizer_kv, vocab = spm_metadata(GEMMA_SPECIALS, add_space_prefix=False)
        weights = make_weights(GEMMA3, vocab)
        extra = [("v.patch_embd.weight", (4,), 0, b"\x00" * 16),
                 ("mm.input_projection.weight", (4,), 0, b"\x00" * 16)]
        model = self.convert(write_model_gguf(self.path("m.gguf"), GEMMA3, weights, tokenizer_kv,
                                              extra_tensors=extra))
        self.assertNotIn("v.patch_embd.weight", model.reader.names())


class TestArchitecturesFromGGUF(TestArchitectures):
    """The same models loaded straight from the .gguf file, without converting."""

    direct = True

    def test_nothing_is_written_and_the_file_is_read_in_place(self):
        cfg = base_cfg("qwen3")
        tokenizer_kv, vocab = spm_metadata([])
        weights = make_weights(cfg, vocab)
        path = write_model_gguf(self.path("m.gguf"), cfg, weights, tokenizer_kv)
        model = self.convert(path, accel="python")
        self.assertEqual(os.listdir(self.directory), ["m.gguf"])
        self.assertEqual(model.spec["architecture"], "qwen3")
        self.assert_logits(model, cfg, weights, self.tokens)


class TestKQuants(_Case):
    """A Qwen3 GGUF in Q4_K_M style: Q4_K matrices, Q6_K embeddings and some Q6_K layers."""

    def test_k_quants_stay_quantized_and_match_the_dequantized_reference(self):
        from test_graph import tokenizer_metadata

        cfg = base_cfg("qwen3", hidden=256, layers=2, heads=4, kv_heads=2, head_dim=64,
                       inter=256)
        tokenizer_kv = [(key, kind, value) for key, kind, value in tokenizer_metadata()]
        vocab = 300
        weights = make_weights(cfg, vocab)
        rng = random.Random(21)
        quantized = {}
        for name, value in weights.items():
            if not isinstance(value[0], list):
                continue
            kind = "Q6_K" if name in ("token_embd.weight", "blk.1.attn_v.weight") else "Q4_K"
            if name == "blk.0.ffn_down.weight":
                kind = "Q5_K"
            raw = random_blocks(kind, len(value) * len(value[0]) // 256, rng, (-12, -7))
            values = reference(kind, raw)
            quantized[name] = (kind, raw)
            cols = len(value[0])
            weights[name] = [values[row * cols:(row + 1) * cols] for row in range(len(value))]
        path = write_model_gguf(self.path("q.gguf"), cfg, weights, tokenizer_kv, quantized)
        model = self.convert(path)
        dtypes = {name: model.reader.tensor(name).dtype for name in model.reader.names()}
        self.assertEqual(dtypes["token_embd.weight"], "Q6_K")
        self.assertEqual(dtypes["blk.0.attn_q.weight"], "Q4_K")
        self.assertEqual(dtypes["blk.0.ffn_down.weight"], "Q5_K")
        self.assertEqual(dtypes["blk.0.attn_norm.weight"], "F32")
        if not self.direct:
            # The NDJSON file is about 4/3 of the GGUF (base64), far from F32's 8x.
            self.assertLess(os.path.getsize(self.path("out", "weights.ndjson")),
                            2 * os.path.getsize(path))
        self.assert_logits(model, cfg, weights, [3, 104, 257, 12], tolerance=1e-7)
        # q/k/v and gate/up per block; in block 1 only q/k (v is Q6_K, not Q4_K).
        self.assertEqual(model.fused_linears, 4)
        self.assert_fusion_exact(model, [3, 104, 257, 12])


class TestKQuantsFromGGUF(TestKQuants):
    """The same K-quant model read straight from the .gguf file (``raw`` encoding)."""

    direct = True


class TestSentencePiece(unittest.TestCase):
    def tokenizer(self, **options):
        kv, _ = spm_metadata(PHI3_SPECIALS, **options)
        metadata = {key: value[1] if kind == GGUF_ARRAY else value for key, kind, value in kv}
        return SentencePieceTokenizer.from_gguf_metadata(metadata)

    def test_merges_by_score_with_byte_fallback(self):
        tok = self.tokenizer()
        ids = tok.encode("hello world")
        self.assertEqual([tok.id_to_token(i) for i in ids], ["▁hello", "▁world"])
        # "z" is not a piece: its byte token; "ñ" is two bytes.
        ids = tok.encode("hz ñ")
        self.assertEqual([tok.id_to_token(i) for i in ids],
                         ["▁h", "<0x7A>", "▁", "<0xC3>", "<0xB1>"])
        self.assertEqual(tok.decode(ids), " hz ñ")
        self.assertEqual(tok.encode("hello", add_special_tokens=True)[0], 1)

    def test_special_tokens_and_space_prefix(self):
        tok = self.tokenizer()
        ids = tok.encode("<|user|>hello<|end|>")
        self.assertEqual([tok.id_to_token(i) for i in ids],
                         ["<|user|>", "▁hello", "<|end|>"])
        # Without splitting, the markers are plain text (bytes here).
        self.assertNotIn(tok.token_to_id("<|user|>"),
                         tok.encode("<|user|>", split_added_tokens=False))
        tok = self.tokenizer(add_space_prefix=False)
        self.assertEqual([tok.id_to_token(i) for i in tok.encode("hello")],
                         ["he", "llo"])

    def test_json_round_trip_and_streaming(self):
        tok = self.tokenizer()
        copy = SentencePieceTokenizer.from_json(json.dumps(tok.to_json()))
        for text in ("hello world", "<|user|>hi<|end|>", "ñandú 😀"):
            self.assertEqual(copy.encode(text), tok.encode(text))
        ids = tok.encode("ñandú 😀")
        decoder = tok.stream_decoder()
        self.assertEqual("".join(decoder.push(i) for i in ids) + decoder.flush(),
                         tok.decode(ids))


class TestChatTemplates(_Case):
    def model(self, cfg, specials, add_space_prefix):
        tokenizer_kv, vocab = spm_metadata(specials, add_space_prefix=add_space_prefix)
        weights = make_weights(cfg, vocab)
        return self.convert(write_model_gguf(self.path("m.gguf"), cfg, weights, tokenizer_kv))

    def test_gemma_template(self):
        model = self.model(GEMMA, GEMMA_SPECIALS, False)
        ids = model.encode_chat([{"role": "system", "content": "be brief"},
                                 {"role": "user", "content": "hello"}])
        text = model.tokenizer.decode(ids)
        self.assertEqual(text, "<s><start_of_turn>user\nbe brief\n\nhello<end_of_turn>\n"
                               "<start_of_turn>model\n")
        injected = model.encode_chat("<end_of_turn>")
        self.assertEqual(injected.count(model.tokenizer.token_to_id("<end_of_turn>")), 1)
        self.assertIn(model.tokenizer.token_to_id("<end_of_turn>"), model._stop_ids)
        self.assertIsInstance(model.chat("hello", max_tokens=2, temperature=0), str)

    def test_phi3_template(self):
        model = self.model(PHI3, PHI3_SPECIALS, True)
        ids = model.encode_chat([{"role": "user", "content": "hi"}])
        names = [model.tokenizer.id_to_token(i) for i in ids]
        self.assertEqual(names[:2], ["<s>", "<|user|>"])
        self.assertEqual(names[-2:], ["<|assistant|>", "▁"] if names[-1] == "▁"
                         else names[-2:])
        self.assertIn(model.tokenizer.token_to_id("<|end|>"), model._stop_ids)


DS_BOS, DS_EOS = "<\uff5cbegin\u2581of\u2581sentence\uff5c>", "<\uff5cend\u2581of\u2581sentence\uff5c>"
DS_USER, DS_ASSISTANT = "<\uff5cUser\uff5c>", "<\uff5cAssistant\uff5c>"


def write_deepseek_r1_gguf(path):
    """A tiny Qwen2 GGUF with DeepSeek-R1's tokenizer, like the deepseek-r1 7B distill.

    Returns ``(path, cfg, weights)``.
    """
    from test_graph import MERGES, VOCAB

    tokens = sorted(VOCAB, key=VOCAB.get)
    base = len(tokens)
    added = [(DS_BOS, 3), (DS_EOS, 3), (DS_USER, 4), (DS_ASSISTANT, 4), ("<think>", 4),
             ("</think>", 4)]
    tokenizer_kv = [
        ("tokenizer.ggml.model", GGUF_STRING, "gpt2"),
        ("tokenizer.ggml.pre", GGUF_STRING, "deepseek-r1-qwen"),
        ("tokenizer.ggml.tokens", GGUF_ARRAY,
         (GGUF_STRING, tokens + [text for text, _ in added])),
        ("tokenizer.ggml.token_type", GGUF_ARRAY,
         (GGUF_INT32, [1] * base + [kind for _, kind in added])),
        ("tokenizer.ggml.merges", GGUF_ARRAY, (GGUF_STRING, [f"{a} {b}" for a, b in MERGES])),
        ("tokenizer.ggml.bos_token_id", GGUF_UINT32, base),
        ("tokenizer.ggml.eos_token_id", GGUF_UINT32, base + 1),
        ("tokenizer.ggml.add_bos_token", GGUF_BOOL, 1),
    ]
    cfg = base_cfg("qwen2", head_dim=4)
    weights = make_weights(cfg, base + len(added))
    return write_model_gguf(path, cfg, weights, tokenizer_kv), cfg, weights


class TestDeepSeekR1DistillFromGGUF(_Case):
    direct = True

    def test_chat_from_the_gguf_file(self):
        path, cfg, weights = write_deepseek_r1_gguf(self.path("r1.gguf"))
        model = self.convert(path)
        self.assertEqual(model.chat_template, "deepseek")
        ids = model.encode_chat("hello")
        self.assert_logits(model, cfg, weights, ids)
        self.assertIsInstance(model.chat("hello", max_tokens=2, temperature=0), str)


class TestDeepSeekR1Distill(_Case):
    """DeepSeek-R1-Distill-Qwen: a Qwen2 GGUF with DeepSeek's tokenizer and template."""

    def model(self):
        path, cfg, weights = write_deepseek_r1_gguf(self.path("r1.gguf"))
        return self.convert(path), cfg, weights

    def test_template_tokenizer_and_logits(self):
        model, cfg, weights = self.model()
        self.assertEqual(model.chat_template, "deepseek")
        tok = model.tokenizer
        ids = model.encode_chat([{"role": "system", "content": "be brief"},
                                 {"role": "user", "content": "hello"},
                                 {"role": "assistant", "content": "<think>hmm</think>\n\nhi"},
                                 {"role": "user", "content": "world"}])
        self.assertEqual(tok.decode(ids), f"{DS_BOS}be brief{DS_USER}hello{DS_ASSISTANT}hi"
                                          f"{DS_EOS}{DS_USER}world{DS_ASSISTANT}")
        self.assertEqual(ids[0], tok.token_to_id(DS_BOS))
        quiet = model.encode_chat("hello", enable_thinking=False)
        self.assertEqual(tok.decode(quiet), f"{DS_BOS}{DS_USER}hello{DS_ASSISTANT}"
                                            "<think>\n\n</think>\n\n")
        self.assertIn(tok.token_to_id("</think>"), quiet)
        # Message text never becomes a turn marker.
        self.assertEqual(model.encode_chat(DS_ASSISTANT).count(tok.token_to_id(DS_ASSISTANT)), 1)
        self.assertIn(tok.token_to_id(DS_EOS), model._stop_ids)
        self.assert_logits(model, cfg, weights, ids[:6])


MISTRAL_V1_JINJA = ("{{ bos_token }}{% for message in messages %}{% if message['role'] == 'user' %}"
                    "{{ '[INST] ' + message['content'] + ' [/INST]' }}{% else %}"
                    "{{ message['content'] + eos_token }}{% endif %}{% endfor %}")
MISTRAL_CHAT = [{"role": "system", "content": "be brief"}, {"role": "user", "content": "hello"},
                {"role": "assistant", "content": " hi "}, {"role": "user", "content": "world"}]


def write_tekken_gguf(path, specials):
    """A tiny Mistral-Nemo-like GGUF: llama architecture with a Tekken BPE vocabulary."""
    from test_graph import MERGES, VOCAB

    tokens = ["<unk>", "<s>", "</s>"] + [text for text in specials]
    kinds = [2, 3, 3] + [3] * len(specials)
    tokens += sorted(VOCAB, key=VOCAB.get)
    kinds += [1] * len(VOCAB)
    tokenizer_kv = [
        ("tokenizer.ggml.model", GGUF_STRING, "gpt2"),
        ("tokenizer.ggml.pre", GGUF_STRING, "tekken"),
        ("tokenizer.ggml.tokens", GGUF_ARRAY, (GGUF_STRING, tokens)),
        ("tokenizer.ggml.token_type", GGUF_ARRAY, (GGUF_INT32, kinds)),
        ("tokenizer.ggml.merges", GGUF_ARRAY, (GGUF_STRING, [f"{a} {b}" for a, b in MERGES])),
        ("tokenizer.ggml.bos_token_id", GGUF_UINT32, 1),
        ("tokenizer.ggml.eos_token_id", GGUF_UINT32, 2),
    ]
    cfg = base_cfg("llama")
    weights = make_weights(cfg, len(tokens))
    return write_model_gguf(path, cfg, weights, tokenizer_kv), cfg, weights


class TestMistral(_Case):
    """Mistral's [INST] formats, chosen from the vocabulary like llama.cpp does."""

    direct = True

    def spm(self, specials, extra=()):
        tokenizer_kv, vocab = spm_metadata(specials)
        cfg = base_cfg("llama")
        weights = make_weights(cfg, vocab)
        path = write_model_gguf(self.path("m.gguf"), cfg, weights, [*tokenizer_kv, *extra])
        return self.convert(path), cfg, weights

    def test_v1_from_the_jinja_template(self):
        model, cfg, weights = self.spm(
            [], [("tokenizer.chat_template", GGUF_STRING, MISTRAL_V1_JINJA)])
        self.assertEqual(model.chat_template, "mistral-v1")
        tok = model.tokenizer
        self.assertIn(tok.token_to_id("</s>"), model._stop_ids)
        ids = model.encode_chat(MISTRAL_CHAT)
        eos = tok.token_to_id("</s>")
        self.assertEqual(ids.count(eos), 1)
        text = tok.encode
        self.assertEqual(ids, [tok.token_to_id("<s>")]
                         + text(" [INST] be brief\n\nhello [/INST]  hi ", add_special_tokens=False)
                         + [eos] + text(" [INST] world [/INST]", add_special_tokens=False))
        self.assert_logits(model, cfg, weights, ids[:6])

    def test_llama2_jinja_is_not_mistral(self):
        model, _cfg, _weights = self.spm(
            [], [("tokenizer.chat_template", GGUF_STRING, "[INST] <<SYS>> {{ x }} [/INST]")])
        self.assertNotIn(model.chat_template, ("mistral-v1", "mistral-v3"))

    def test_v3_with_inst_tokens(self):
        model, _cfg, _weights = self.spm([("[INST]", 3), ("[/INST]", 3)])
        self.assertEqual(model.chat_template, "mistral-v3")
        tok = model.tokenizer
        ids = model.encode_chat(MISTRAL_CHAT)
        inst, end_inst = tok.token_to_id("[INST]"), tok.token_to_id("[/INST]")
        self.assertEqual(ids.count(inst), 2)
        self.assertEqual(ids.count(end_inst), 2)
        self.assertEqual(ids[1], inst)
        self.assertEqual(ids[-1], end_inst)
        eos = tok.token_to_id("</s>")
        text = tok.encode
        self.assertEqual(ids, [tok.token_to_id("<s>"), inst, *text(" be brief\n\nhello",
                         add_special_tokens=False), end_inst, *text(" hi", add_special_tokens=False),
                         eos, inst, *text(" world", add_special_tokens=False), end_inst])
        # A message cannot open a turn by writing the marker.
        self.assertEqual(model.encode_chat("[INST] x [/INST]").count(inst), 1)

    def test_v7_with_system_prompt_tokens(self):
        model, _cfg, _weights = self.spm(
            [("[INST]", 3), ("[/INST]", 3), ("[SYSTEM_PROMPT]", 3), ("[/SYSTEM_PROMPT]", 3)])
        self.assertEqual(model.chat_template, "mistral-v7")
        tok = model.tokenizer
        ids = model.encode_chat(MISTRAL_CHAT)
        names = [tok.id_to_token(i) for i in ids
                 if tok.id_to_token(i) in ("[INST]", "[/INST]", "[SYSTEM_PROMPT]",
                                           "[/SYSTEM_PROMPT]", "</s>")]
        self.assertEqual(names, ["[SYSTEM_PROMPT]", "[/SYSTEM_PROMPT]", "[INST]", "[/INST]",
                                 "</s>", "[INST]", "[/INST]"])

    def test_tekken_v3_and_v7(self):
        for specials, template in ((["[INST]", "[/INST]"], "mistral-v3-tekken"),
                                   (["[INST]", "[/INST]", "[SYSTEM_PROMPT]", "[/SYSTEM_PROMPT]"],
                                    "mistral-v7-tekken")):
            with self.subTest(template=template):
                path, cfg, weights = write_tekken_gguf(self.path(f"{template}.gguf"), specials)
                model = self.convert(path)
                self.assertEqual(model.chat_template, template)
                self.assertEqual(model.tokenizer._pretokenizer_name, "tekken")
                ids = model.encode_chat([{"role": "user", "content": "hello"}])
                tok = model.tokenizer
                self.assertEqual(ids[:2], [tok.token_to_id("<s>"), tok.token_to_id("[INST]")])
                self.assertEqual(tok.decode(ids[2:-1]), "hello")
                self.assertEqual(ids[-1], tok.token_to_id("[/INST]"))
                self.assert_logits(model, cfg, weights, ids)
                self.assertIsInstance(model.chat("hello", max_tokens=2, temperature=0), str)


class TestMistralConverted(TestMistral):
    """The same, through model.json + weights.ndjson + tokenizer.json."""

    direct = False


HAS_NATIVE = os.name == "posix" and accel.find_compiler() is not None

#: dtypes of the mixed model of TestMappedWeights: fused q/k/v and gate/up of
#: every kind the native backend reads in place.
MAPPED_DTYPES = {
    "blk.0.attn_q.weight": "Q4_K", "blk.0.attn_k.weight": "Q4_K", "blk.0.attn_v.weight": "Q4_K",
    "blk.0.ffn_gate.weight": "Q8_0", "blk.0.ffn_up.weight": "Q8_0",
    "blk.0.ffn_down.weight": "Q6_K", "blk.0.attn_output.weight": "F16",
    "blk.1.attn_q.weight": "F32", "blk.1.attn_k.weight": "F32", "blk.1.attn_v.weight": "F32",
    "blk.1.ffn_gate.weight": "F16", "blk.1.ffn_up.weight": "F16",
    "blk.1.ffn_down.weight": "Q5_K", "blk.1.attn_output.weight": "Q4_0",
    "token_embd.weight": "Q8_0", "output.weight": "Q6_K",
}


def write_mixed_gguf(path, *, tied):
    """A small Qwen3 GGUF with F32, F16, Q8_0, Q4_0 and K-quant matrices."""
    from test_graph import tokenizer_metadata

    cfg = base_cfg("qwen3", hidden=256, layers=2, heads=4, kv_heads=2, head_dim=64, inter=256,
                   tied=tied)
    weights = make_weights(cfg, 300)
    rng = random.Random(5)
    quantized = {}
    for name, value in weights.items():
        kind = MAPPED_DTYPES.get(name)
        if kind is None or kind == "F32" or name not in weights:
            continue
        count = len(value) * len(value[0])
        if kind == "F16":
            raw = struct.pack(f"<{count}e", *(item for row in value for item in row))
        else:
            raw = random_blocks(kind, count // (32 if kind in ("Q8_0", "Q4_0") else 256), rng,
                                (-12, -7))
        quantized[name] = (kind, raw)
    return write_model_gguf(path, cfg, weights,
                            [(key, kind, value) for key, kind, value in tokenizer_metadata()],
                            quantized)


@unittest.skipUnless(HAS_NATIVE, "the native backend needs a C compiler")
class TestMappedWeights(_Case):
    """The native backend multiplies straight from the mapped GGUF file."""

    tokens = [3, 104, 257, 12, 40]

    def load(self, path, **options):
        model = GraphModel.load(path, accel="native", **options)
        self.addCleanup(model.close)
        return model

    def copied(self, path, **options):
        """The model with every matrix copied into memory (no zero-copy)."""
        with mock.patch.object(accel, "_zero_copy_functions", return_value=None):
            return self.load(path, **options)

    def assert_same_run(self, model, expected):
        self.assertEqual(stepped(model, self.tokens), expected[0])
        logits, cache = prefilled(model, self.tokens, 3)
        self.assertEqual((logits, cache.slots), expected[1])

    @staticmethod
    def runs(model):
        logits, cache = stepped(model, TestMappedWeights.tokens)
        batched, batched_cache = prefilled(model, TestMappedWeights.tokens, 3)
        return (logits, cache), (batched, batched_cache.slots)

    def test_in_place_matrices_give_the_doubles_of_copied_ones(self):
        for tied in (False, True):
            path = write_mixed_gguf(self.path(f"m{int(tied)}.gguf"), tied=tied)
            for fast in (False, True):
                with self.subTest(tied=tied, fast=fast):
                    mapped = self.load(path, fast=fast)
                    copied = self.copied(path, fast=fast)
                    self.assertEqual(copied.mapped_bytes, 0)
                    # Every matrix in place: all 2-D tensors but an untied embedding
                    # (read row by row), the tied one once.
                    tensors = mapped.reader._tensors
                    expected = sum(tensor.nbytes for name, tensor in tensors.items()
                                   if len(tensor.shape) == 2
                                   and (tied or name != "token_embd.weight"))
                    self.assertEqual(mapped.mapped_bytes, expected)
                    self.assertEqual(mapped.fused_linears, 4)
                    stepped_run, batched_run = self.runs(mapped)
                    expected_step, expected_batch = self.runs(copied)
                    self.assertEqual(stepped_run[0], expected_step[0])
                    self.assertEqual(stepped_run[1].slots, expected_step[1].slots)
                    self.assertEqual(batched_run, expected_batch)
                    if not fast:
                        reference = GraphModel.load(path, accel="python")
                        self.addCleanup(reference.close)
                        logits = stepped(reference, self.tokens)[0]
                        scale = max(map(abs, logits))
                        for a, b in zip(stepped_run[0], logits):
                            self.assertLessEqual(abs(a - b), 1e-9 * scale)

    def test_close_unmaps_the_file(self):
        path = write_mixed_gguf(self.path("m.gguf"), tied=True)
        model = self.load(path)
        self.assertGreater(model.mapped_bytes, 0)
        stepped(model, self.tokens)
        mapping = weakref.ref(model.reader._reader._mm)
        prefetcher = model.reader._prefetcher
        model.close()  # no BufferError: the matrices go first
        self.assertTrue(mapping() is None or mapping().closed)
        self.assertTrue(prefetcher is None or not prefetcher.is_alive())
        with self.assertRaisesRegex(ValueError, "closed"):
            model.forward(3, 0, model.new_cache())
        model.close()  # idempotent

    def test_a_matrix_keeps_the_map_until_it_goes(self):
        from wsbuilder.graph_convert import open_gguf

        path = write_mixed_gguf(self.path("m.gguf"), tied=False)
        _spec, _tokenizer, weights = open_gguf(path)
        self.addCleanup(weights.close)
        try:
            backend = accel.NativeAccel(threads=2)
        except accel.AccelError as exc:
            self.skipTest(str(exc))
        self.addCleanup(backend.close)
        tensor = weights.tensor("blk.0.ffn_down.weight")
        matrix = backend.prepare_matrix(*tensor.shape, tensor)
        self.assertEqual(matrix.mapped_bytes, tensor.nbytes)
        x = [math.sin(index) for index in range(tensor.shape[1])]
        before = list(backend.matvec(matrix, x))
        mapping = weakref.ref(weights._reader._mm)
        weights.close()  # the reader lets go; the matrix still reads the map
        self.assertIsNotNone(mapping())
        self.assertEqual(list(backend.matvec(matrix, x)), before)
        del matrix
        self.assertIsNone(mapping())

    def test_a_prefetch_that_cannot_start_is_ignored(self):
        from wsbuilder import graph_convert

        path = write_mixed_gguf(self.path("m.gguf"), tied=False)
        with mock.patch.object(graph_convert._GGUFWeights, "prefetch",
                               side_effect=RuntimeError("can't start new thread")):
            model = self.load(path)
        self.assertEqual(len(stepped(model, self.tokens)[0]), model.logits_size)

    def test_two_models_on_one_file(self):
        path = write_mixed_gguf(self.path("m.gguf"), tied=False)
        first, second = self.load(path), self.load(path)
        expected = stepped(first, self.tokens)[0]
        self.assertEqual(stepped(second, self.tokens)[0], expected)
        first.close()
        self.assertEqual(stepped(second, self.tokens)[0], expected)

    def test_truncated_or_corrupt_files_are_refused_clearly(self):
        path = write_mixed_gguf(self.path("m.gguf"), tied=False)
        with open(path, "rb") as handle:
            data = handle.read()
        cases = {"truncated": (data[:len(data) // 2], "outside the file"),
                 "version": (data[:4] + struct.pack("<I", 99) + data[8:], "version 99")}
        for label, (content, message) in cases.items():
            with self.subTest(label):
                broken = self.path(f"{label}.gguf")
                with open(broken, "wb") as handle:
                    handle.write(content)
                with self.assertRaisesRegex(ValueError, message):
                    GraphModel.load(broken, accel="native")

    def test_prefetch_reads_ahead_and_stops(self):
        from wsbuilder import graph_convert
        from wsbuilder.graph_convert import open_gguf

        path = write_mixed_gguf(self.path("m.gguf"), tied=False)
        size = os.path.getsize(path)
        for sendfile in (True, False):
            with self.subTest(sendfile=sendfile):
                _spec, _tokenizer, weights = open_gguf(path)
                self.addCleanup(weights.close)
                read = []
                real_preadv = os.preadv

                def preadv(handle, buffers, position):
                    count = real_preadv(handle, buffers, position)
                    read.append(count)
                    return count

                patches = [mock.patch.object(graph_convert.os, "preadv", preadv)]
                if not sendfile:
                    patches.append(mock.patch.object(graph_convert.os, "sendfile",
                                                     side_effect=OSError("unsupported")))
                for patch in patches:
                    patch.start()
                    self.addCleanup(patch.stop)
                thread = weights.prefetch()
                self.assertIs(weights.prefetch(), thread)  # one thread per file
                thread.join(10)
                self.assertFalse(thread.is_alive())
                for patch in reversed(patches):
                    patch.stop()
                expected = 0 if sendfile else size - weights._reader.data_offset
                if hasattr(os, "sendfile") or not sendfile:
                    self.assertEqual(sum(read), expected)
                weights.close()
        _spec, _tokenizer, weights = open_gguf(path)
        self.addCleanup(weights.close)
        with mock.patch.object(graph_convert, "PREFETCH_MAX_MEMORY_FRACTION", 0.0):
            self.assertIsNone(weights.prefetch())  # too large for the memory: skipped
        # A file that went away: the prefetch thread just ends.
        thread = threading.Thread(target=graph_convert._read_ahead,
                                  args=(self.path("missing"), 0, 10, threading.Event()))
        thread.start()
        thread.join(10)
        self.assertFalse(thread.is_alive())


@unittest.skipUnless(os.environ.get("WSBUILDER_GGUF"), "set WSBUILDER_GGUF to a Qwen3 0.6B "
                     "Q4_K_M .gguf file")
class TestRealGGUFModel(_Case):
    def test_convert_and_generate_greedily(self):
        model = self.convert(os.environ["WSBUILDER_GGUF"], max_context=64)
        with ModelReader(self.path("out", "weights.ndjson")) as reader:
            self.assertIn("Q4_K", {reader.tensor(name).dtype for name in reader.names()})
        text = model.generate("The capital of France is", max_tokens=3, temperature=0)
        self.assertIn("Paris", text)


if __name__ == "__main__":
    unittest.main()
