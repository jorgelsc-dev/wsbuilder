"""Run decoder language models described as a JSON graph, in pure Python.

A **graph model** is a directory with three files:

* ``model.json``: what the model computes, as data (format below).
* ``weights.ndjson``: the tensors, in the wsbuilder NDJSON format
  (:mod:`wsbuilder.ndjson_model`, usually base64 tensors).
* ``tokenizer.json``: a byte-level BPE tokenizer (:class:`~wsbuilder.bpe.BPETokenizer`,
  ``{"type": "bpe"}``) or a SentencePiece one
  (:class:`~wsbuilder.spm.SentencePieceTokenizer`, ``{"type": "sentencepiece"}``).

``model.json``::

    {"format": "wsbuilder-graph", "version": 1, "name": "...",
     "architecture": "qwen3",              # informative only
     "weights": "weights.ndjson",          # relative to model.json
     "tokenizer": {"type": "bpe", "file": "tokenizer.json"},   # or null
     "chat_template": "qwen3",             # one of CHAT_TEMPLATES or null
     "config": {"context_length": 40960, "bos_token_id": null,
                "add_bos_token": false, "eos_token_ids": [151645]},
     "generation": {"temperature": 0.6, "top_k": 20, "top_p": 0.95},
     "graph": {"embed": {"weight": "token_embd.weight"},
               "blocks": {"count": 28, "ops": [...]},
               "head": {"ops": [...]}}}

The graph runs once per token with a key/value cache. ``embed`` looks up the
token's row (optionally multiplied by ``scale``) into the value ``x``; the
``blocks`` ops run ``count`` times, each time with ``{i}`` in tensor names
replaced by the block number, and must leave the residual stream in ``x``;
the ``head`` ops start from ``x`` and must produce ``logits``. Each op is
``{"op": ..., "in": [value names], "out": name, ...attributes}`` and works
on vectors (lists of floats). A block op with ``"layers": [block numbers]``
runs only in those blocks (Gemma's alternating sliding-window layers); the
ops of version 1 are listed in
:data:`GRAPH_OPS` and documented in ``docs/llm.md``. Unknown ops, missing
tensors, wrong shapes, undefined values and paths outside the model
directory raise :class:`GraphFormatError` when the model is loaded, before
anything runs.

Any decoder expressible with these ops runs without code for its
architecture (Llama, Mistral, Qwen2, Qwen3 and others; see
:mod:`wsbuilder.graph_convert` to convert them). The matrix products and the
attention run on a backend of :mod:`wsbuilder.accel` (``accel=`` or
``$WSBUILDER_ACCEL``): C kernels compiled on demand (``native``), a pool of
processes over shared memory (``process``) or the pure Python reference
(``python``, about 10^8 multiply-adds per second).
"""

import array
import json
import math
import operator
import os
import random
from collections.abc import Mapping

from .accel import (
    AccelBackend,
    _requested_fast,
    _softmax,
    create_backend,
    ref_add,
    ref_argmax,
    ref_head_rms_norm,
    ref_mul,
    ref_rms_norm,
    ref_rope,
    ref_scale,
    ref_silu,
    ref_silu_value,
    ref_swiglu,
)
from .ia_lm import sample_token

__all__ = [
    "CHAT_TEMPLATES",
    "GRAPH_FORMAT",
    "GRAPH_FORMAT_VERSION",
    "GRAPH_OPS",
    "GraphBackend",
    "GraphCache",
    "GraphFormatError",
    "GraphModel",
    "TOKENIZER_TYPES",
    "load_tokenizer",
    "read_graph_spec",
]

GRAPH_FORMAT = "wsbuilder-graph"
GRAPH_FORMAT_VERSION = 1
#: Mistral's chat formats, as llama.cpp names them: v1 (Mistral 7B v0.1/v0.2),
#: v3 (v0.3, ``[INST]`` is a token), v3-tekken (Nemo) and v7 (Small 3, with
#: ``[SYSTEM_PROMPT]``; the Tekken variant without spaces).
MISTRAL_TEMPLATES = ("mistral-v1", "mistral-v3", "mistral-v3-tekken", "mistral-v7",
                     "mistral-v7-tekken")
CHAT_TEMPLATES = ("qwen3", "chatml", "llama3", "gemma", "phi3", "deepseek", *MISTRAL_TEMPLATES)
TOKENIZER_TYPES = ("bpe", "sentencepiece")
DEFAULT_MAX_CONTEXT = 4096
#: Largest ``experts`` of a ``moe`` op (DeepSeek-V3 has 256, Kimi K2 384).
MAX_EXPERTS = 1024
DEFAULT_GENERATION = {"max_tokens": 256, "temperature": 0.8, "top_k": None, "top_p": None,
                      "repeat_penalty": None}
#: Prompt tokens computed together: each matrix is read once per batch
#: (``AccelBackend.matmul``); the batch's intermediate values stay in memory.
PREFILL_BATCH = 32
_GENERATION_KEYS = ("max_tokens", "temperature", "top_k", "top_p", "repeat_penalty")
_REPEAT_WINDOW = 64
_MAX_SPEC_BYTES = 16 * 1024 * 1024
_mul = operator.mul
_add = operator.add
_SQRT_2_OVER_PI = math.sqrt(2.0 / math.pi)
_INV_SQRT_2 = 1.0 / math.sqrt(2.0)
_REQUIRED = object()


class GraphFormatError(ValueError):
    """A ``model.json`` graph that is invalid or does not match its weights."""


# -- reading model.json ----------------------------------------------------


def _safe_path(base_dir, value, what):
    """``value`` joined to ``base_dir``, refusing absolute paths and ``..``."""
    if not isinstance(value, str) or not value:
        raise GraphFormatError(f"{what} must be a relative file name")
    parts = value.replace("\\", "/").split("/")
    if (os.path.isabs(value) or value.startswith(("/", "\\")) or os.path.splitdrive(value)[0]
            or ".." in parts):
        raise GraphFormatError(f"{what} {value!r} must stay inside the model directory")
    path = os.path.join(base_dir, *parts)
    root = os.path.realpath(base_dir)
    if os.path.commonpath([root, os.path.realpath(path)]) != root:
        raise GraphFormatError(f"{what} {value!r} must stay inside the model directory")
    return path


def _id_or_none(value, what):
    if value is not None and (type(value) is not int or value < 0):
        raise GraphFormatError(f"{what} must be a token id or null")
    return value


def _is_gguf(path):
    """Whether ``path`` is a file that starts with the GGUF magic bytes."""
    try:
        with open(path, "rb") as handle:
            return handle.read(4) == b"GGUF"
    except OSError:
        return False


def read_graph_spec(path):
    """Read and check the top level of a ``model.json`` file; returns the dict.

    The graph itself is checked against the weights by :meth:`GraphModel.load`.
    """
    path = os.fspath(path)
    with open(path, "rb") as handle:
        raw = handle.read(_MAX_SPEC_BYTES + 1)
    if len(raw) > _MAX_SPEC_BYTES:
        raise GraphFormatError("model.json is too large")
    try:
        spec = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, ValueError) as exc:
        raise GraphFormatError("model.json is not valid JSON") from exc
    if not isinstance(spec, dict) or spec.get("format") != GRAPH_FORMAT:
        raise GraphFormatError(f"not a {GRAPH_FORMAT} model.json")
    version = spec.get("version")
    if type(version) is not int or version < 1:
        raise GraphFormatError("model.json has no valid version")
    if version > GRAPH_FORMAT_VERSION:
        raise GraphFormatError(
            f"graph version {version} is newer than this runtime ({GRAPH_FORMAT_VERSION})"
        )
    _check_keys(spec, _SPEC_KEYS, "model.json")
    for key in ("name", "architecture"):
        if spec.get(key) is not None and not isinstance(spec[key], str):
            raise GraphFormatError(f"{key} must be a string")
    base_dir = os.path.dirname(os.path.abspath(path))
    _safe_path(base_dir, spec.get("weights"), "weights")
    tokenizer = spec.get("tokenizer")
    if tokenizer is not None:
        if not isinstance(tokenizer, dict) or tokenizer.get("type") not in TOKENIZER_TYPES:
            raise GraphFormatError('tokenizer must be null or {"type": "bpe" or '
                                   '"sentencepiece", "file": ...}')
        _check_keys(tokenizer, ("type", "file"), "tokenizer")
        _safe_path(base_dir, tokenizer.get("file"), "tokenizer.file")
    template = spec.get("chat_template")
    if template is not None and template not in CHAT_TEMPLATES:
        raise GraphFormatError(f"unknown chat_template {template!r}; use one of {CHAT_TEMPLATES}")
    config = spec.setdefault("config", {})
    if not isinstance(config, dict):
        raise GraphFormatError("config must be an object")
    context = config.get("context_length")
    if context is not None and (type(context) is not int or context < 1):
        raise GraphFormatError("config.context_length must be a positive integer")
    _id_or_none(config.get("bos_token_id"), "config.bos_token_id")
    if not isinstance(config.get("add_bos_token", False), bool):
        raise GraphFormatError("config.add_bos_token must be true or false")
    eos = config.get("eos_token_ids", [])
    if not isinstance(eos, list):
        raise GraphFormatError("config.eos_token_ids must be a list of token ids")
    for token_id in eos:
        _id_or_none(token_id, "config.eos_token_ids")
    generation = spec.setdefault("generation", {})
    if not isinstance(generation, dict) or not set(generation) <= set(_GENERATION_KEYS):
        raise GraphFormatError(f"generation may only set {', '.join(_GENERATION_KEYS)}")
    for key, value in generation.items():
        if value is not None and (isinstance(value, bool) or not isinstance(value, (int, float))):
            raise GraphFormatError(f"generation.{key} must be a number")
    graph = spec.get("graph")
    if not isinstance(graph, dict):
        raise GraphFormatError("model.json has no graph object")
    _check_keys(graph, ("embed", "blocks", "head"), "graph")
    for key, allowed in (("embed", ("weight", "scale")), ("blocks", ("count", "ops")),
                         ("head", ("ops",))):
        if isinstance(graph.get(key), dict):
            _check_keys(graph[key], allowed, f"graph.{key}")
    return spec


def load_tokenizer(kind, path):
    """The tokenizer of a graph model: ``kind`` is ``"bpe"`` or ``"sentencepiece"``."""
    if kind == "bpe":
        from .bpe import BPETokenizer

        return BPETokenizer.from_file(path)
    if kind == "sentencepiece":
        from .spm import SentencePieceTokenizer

        return SentencePieceTokenizer.from_file(path)
    raise GraphFormatError(f"unknown tokenizer type {kind!r}; use one of {TOKENIZER_TYPES}")


def _spec_tokenizer(spec, base_dir):
    """The tokenizer a ``model.json`` names (relative to ``base_dir``), or None."""
    if spec.get("tokenizer") is None:
        return None
    tokenizer = load_tokenizer(spec["tokenizer"]["type"], _safe_path(
        base_dir, spec["tokenizer"]["file"], "tokenizer.file"))
    bos = spec["config"].get("bos_token_id")
    eos = spec["config"].get("eos_token_ids") or []
    for token_id in ([] if bos is None else [bos]) + eos:
        if tokenizer.id_to_token(token_id) is None:
            raise GraphFormatError(f"config token id {token_id} is not a token")
    tokenizer.bos_token_id = bos
    tokenizer.eos_token_id = eos[0] if eos else None
    return tokenizer


# -- compiling the graph ---------------------------------------------------


class _Weights:
    """Tensors of the weights file, converted once and shared by name.

    Matrices are stored by the algebra backend (:mod:`wsbuilder.accel`).
    """

    def __init__(self, reader, backend):
        self.reader = reader
        self.backend = backend
        self.matrices = {}
        self._vectors = {}
        #: Bytes of the matrices used in place from a mapped file (no copy).
        self.mapped_bytes = 0

    def prepare(self, rows, cols, source):
        """A matrix of the backend from ``source``, counted in ``mapped_bytes``."""
        matrix = self.backend.prepare_matrix(rows, cols, source)
        self.mapped_bytes += getattr(matrix, "mapped_bytes", 0)
        return matrix

    def tensor(self, name, where):
        if not isinstance(name, str) or not name:
            raise GraphFormatError(f"{where}: tensor names must be non-empty strings")
        if name not in self.reader:
            raise GraphFormatError(f"{where}: tensor {name!r} is missing from the weights")
        return self.reader.tensor(name)

    def matrix(self, name, where):
        rows = self.matrices.get(name)
        if rows is None:
            tensor = self.tensor(name, where)
            if len(tensor.shape) != 2:
                raise GraphFormatError(
                    f"{where}: tensor {name!r} has shape {list(tensor.shape)}, expected 2-D"
                )
            rows = self.prepare(tensor.shape[0], tensor.shape[1], tensor)
            self.matrices[name] = rows
        return rows

    def matrix_shape(self, name, where):
        tensor = self.tensor(name, where)
        if len(tensor.shape) != 2:
            raise GraphFormatError(
                f"{where}: tensor {name!r} has shape {list(tensor.shape)}, expected 2-D"
            )
        return tensor.shape

    def vector(self, name, where, size):
        values = self._vectors.get(name)
        if values is None:
            tensor = self.tensor(name, where)
            if tensor.shape != (size,):
                raise GraphFormatError(
                    f"{where}: tensor {name!r} has shape {list(tensor.shape)}, expected [{size}]"
                )
            values = [float(value) for value in tensor.to_array()]
            self._vectors[name] = values
        return values


class _Rope:
    """Rotation angles of one rope configuration, cached per position.

    ``inv_freq`` holds the angle per position of each rotated pair; ``mscale``
    multiplies the cosines and sines (YaRN's attention factor).
    """

    def __init__(self, inv_freq, mscale=1.0):
        self.inv_freq = list(inv_freq)
        self.mscale = mscale
        self._table = {}

    def angles(self, position):
        cached = self._table.get(position)
        if cached is None:
            m = self.mscale
            # array("d") keeps the floats exactly and goes to C without a copy.
            cached = (array.array("d", [math.cos(position * inv) * m for inv in self.inv_freq]),
                      array.array("d", [math.sin(position * inv) * m for inv in self.inv_freq]))
            self._table[position] = cached
        return cached


def _yarn_corr_dim(rotary_dim, original, rotations, theta):
    return rotary_dim * math.log(original / (rotations * 2 * math.pi)) / (2 * math.log(theta))


def _rope_frequencies(theta, rotary_dim, scaling, freq_factors, where):
    """``(inv_freq, mscale)`` of a rope op (llama.cpp ``rope_yarn`` for YaRN)."""
    half = rotary_dim // 2
    inv = [theta ** (-2.0 * index / rotary_dim) for index in range(half)]
    if freq_factors is not None:
        inv = [value / scale for value, scale in zip(inv, freq_factors)]
    mscale = 1.0
    if scaling is None:
        return inv, mscale
    if not isinstance(scaling, dict) or scaling.get("type") not in ("linear", "yarn"):
        raise GraphFormatError(f"{where}: scaling must be null or a 'linear' or 'yarn' scaling")
    kind = scaling["type"]
    allowed = {"type", "factor"} | ({"original_context", "beta_fast", "beta_slow",
                                     "ext_factor", "attn_factor"} if kind == "yarn" else set())
    _check_keys(scaling, allowed, f"{where} scaling")
    factor = _number(scaling.get("factor"), where, "scaling.factor", positive=True)
    if kind == "linear":
        return [value / factor for value in inv], mscale
    original = _integer(scaling.get("original_context"), where, "scaling.original_context")
    beta_fast = _number(scaling.get("beta_fast", 32.0), where, "scaling.beta_fast",
                        positive=True)
    beta_slow = _number(scaling.get("beta_slow", 1.0), where, "scaling.beta_slow",
                        positive=True)
    ext_factor = _number(scaling.get("ext_factor", 1.0), where, "scaling.ext_factor")
    mscale = _number(scaling.get("attn_factor", 1.0), where, "scaling.attn_factor",
                     positive=True)
    freq_scale = 1.0 / factor
    low = max(0.0, math.floor(_yarn_corr_dim(rotary_dim, original, beta_fast, theta)))
    high = min(rotary_dim - 1.0, math.ceil(_yarn_corr_dim(rotary_dim, original, beta_slow,
                                                           theta)))
    result = []
    for index, extrapolated in enumerate(inv):
        ramp = 1.0 - min(1.0, max(0.0, (index - low) / max(0.001, high - low)))
        mix = ramp * ext_factor
        result.append(extrapolated * freq_scale * (1.0 - mix) + extrapolated * mix)
    if ext_factor != 0.0:
        mscale *= 1.0 + 0.1 * math.log(factor)
    return result, mscale


class GraphCache:
    """The key/value cache of one sequence: create it with :meth:`GraphModel.new_cache`.

    ``length`` counts the positions held and ``tokens`` lists their ids, in
    order. The keys and values of a position depend only on the tokens up to
    it, so a later call whose prompt starts with the same ids can keep those
    positions (:meth:`common_prefix`, :meth:`truncate`) instead of computing
    them again: pass the cache as ``cache=`` to :meth:`GraphModel.generate`,
    :meth:`~GraphModel.stream`, :meth:`~GraphModel.chat` or
    :meth:`~GraphModel.stream_chat`. A cache belongs to one sequence (one
    conversation) and is not thread safe: never use it from two threads at once.
    """

    def __init__(self, slots, head_dims=None):
        slots = list(slots)
        # One (keys, values) pair per attention op, each with an array("d") per
        # KV head holding head_dim values per position: exact like the floats.
        self.slots = [([array.array("d") for _ in range(heads)],
                       [array.array("d") for _ in range(heads)]) for heads in slots]
        if head_dims is not None:
            head_dims = list(head_dims)
            if len(head_dims) != len(slots):
                raise ValueError("head_dims needs one value per slot")
        self.head_dims = head_dims
        self.length = 0
        self.tokens = []
        self._owner = None

    def common_prefix(self, token_ids):
        """How many leading ids of ``token_ids`` equal the cached tokens."""
        count = 0
        for cached, token in zip(self.tokens, token_ids):
            if cached != token:
                break
            count += 1
        return count

    def truncate(self, length):
        """Keep only the first ``length`` positions (``0 <= length <= self.length``)."""
        if type(length) is not int or not 0 <= length <= self.length:
            raise ValueError(f"length must be an integer from 0 to {self.length}")
        self._trim(length)

    def _trim(self, length, head_dims=None):
        # Also repairs a step that failed half way: every slot goes back to
        # exactly ``length`` positions, whatever it had appended. That needs
        # the head sizes (``self.head_dims`` or the model's); without them the
        # width is inferred, which is only right for a consistent cache.
        head_dims = self.head_dims if self.head_dims is not None else head_dims
        for index, (keys, values) in enumerate(self.slots):
            for arrays in (keys, values):
                for row in arrays:
                    if head_dims is not None:
                        width = head_dims[index]
                    else:
                        width = len(row) // self.length if self.length else 0
                    del row[length * width:]
        del self.tokens[length:]
        self.length = length

    def _layout(self):
        return [len(keys) for keys, _values in self.slots], self.head_dims


class _Context:
    __slots__ = ("position", "cache")

    def __init__(self, position, cache):
        self.position = position
        self.cache = cache


# The Python versions of the element-wise ops live in wsbuilder.accel, next
# to the backends' faster versions that must match them bit for bit.
_rms_norm = ref_rms_norm
_silu = ref_silu_value


def _sigmoid(value):
    if value >= 0.0:
        return 1.0 / (1.0 + math.exp(-value))
    exp = math.exp(value)
    return exp / (1.0 + exp)


def _gelu_value(value):
    return 0.5 * value * (1.0 + math.erf(value * _INV_SQRT_2))


_MOE_ACTIVATIONS = {"silu": _silu, "gelu": _gelu_value}


def _number(value, where, key, *, positive=False):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise GraphFormatError(f"{where}: {key} must be a number")
    if positive and value <= 0:
        raise GraphFormatError(f"{where}: {key} must be positive")
    return float(value)


def _flag(value, where, key):
    if not isinstance(value, bool):
        raise GraphFormatError(f"{where}: {key} must be true or false")
    return value


def _integer(value, where, key):
    if type(value) is not int or value < 1:
        raise GraphFormatError(f"{where}: {key} must be a positive integer")
    return value


def _released(views):
    """Release the memoryviews of ``views``; returns ``None``."""
    for view in views:
        if isinstance(view, memoryview):
            view.release()
    return None


class _StackedTensor:
    """2-D tensors of one dtype and width stacked by rows, read like one tensor
    (``raw_chunks``/``row_arrays``): the backend builds the stacked matrix in a
    single buffer straight from the parts, which are never stored alone, or,
    with ``raw_views`` (a mapped GGUF file), keeps each part where it is."""

    def __init__(self, tensors):
        self.tensors = tensors
        self.dtype = tensors[0].dtype
        self.encoding = getattr(tensors[0], "encoding", None)
        self.shape = (sum(tensor.shape[0] for tensor in tensors), tensors[0].shape[1])

    def raw_chunks(self):
        # Every part must hold the bytes per row of the first one (the backend
        # checks the total against the shape, which then fixes that size).
        row_bytes = None
        for tensor in self.tensors:
            size = 0
            for chunk in tensor.raw_chunks():
                size += len(chunk)
                yield chunk
            if row_bytes is None and size % tensor.shape[0] == 0:
                row_bytes = size // tensor.shape[0]
            if size != (row_bytes or 0) * tensor.shape[0] or not size:
                raise ValueError(f"tensor {_tensor_label(tensor)} has {size} bytes, which do "
                                 f"not fit its {tensor.shape[0]} rows")

    def raw_views(self):
        """The parts' bytes in place (``raw_views()`` of every part, read-only
        views of a mapped file), or ``None`` when a part has none."""
        views = []
        try:
            row_bytes = None
            for tensor in self.tensors:
                get = getattr(tensor, "raw_views", None)
                part = get() if callable(get) else None
                if part is None:
                    return _released(views)
                views.extend(part)
                size = sum(view.nbytes for view in part)
                if row_bytes is None and size % tensor.shape[0] == 0:
                    row_bytes = size // tensor.shape[0]
                if size != (row_bytes or 0) * tensor.shape[0] or not size:
                    raise ValueError(f"tensor {_tensor_label(tensor)} has {size} bytes, which "
                                     f"do not fit its {tensor.shape[0]} rows")
        except BaseException:
            _released(views)
            raise
        return views

    def row_arrays(self):
        for tensor in self.tensors:
            count = 0
            for row in tensor.row_arrays():
                count += 1
                yield row
            if count != tensor.shape[0]:
                raise ValueError(f"tensor {_tensor_label(tensor)} has {count} rows, expected "
                                 f"{tensor.shape[0]}")


def _tensor_label(tensor):
    name = getattr(tensor, "name", None)
    return repr(name) if name is not None else f"of shape {list(tensor.shape)}"


def _tensor_uses(graph, embed_name):
    """How many times the graph names each tensor (``{i}`` and ``{e}`` expanded).

    Only used to keep shared tensors out of fused ops: malformed parts are
    skipped here and reported by the compiler.
    """
    uses = {embed_name: 1}

    def add(name):
        uses[name] = uses.get(name, 0) + 1

    def scan(ops, block):
        for op in ops if isinstance(ops, list) else ():
            if not isinstance(op, dict):
                continue
            layers = op.get("layers")
            if block is not None and isinstance(layers, list) and block not in layers:
                continue
            names = [op.get(key) for key in OP_TENSOR_KEYS]
            experts = op.get("experts")
            if op.get("op") == "moe" and type(experts) is int and 0 < experts <= MAX_EXPERTS:
                names += [op[key].replace("{e}", str(expert)) for key in MOE_EXPERT_KEYS
                          if isinstance(op.get(key), str) for expert in range(experts)]
            for name in names:
                if isinstance(name, str):
                    add(name if block is None else name.replace("{i}", str(block)))

    blocks, head = graph.get("blocks"), graph.get("head")
    if isinstance(blocks, dict) and type(blocks.get("count")) is int:
        for block in range(blocks["count"]):
            scan(blocks.get("ops"), block)
    if isinstance(head, dict):
        scan(head.get("ops"), None)
    return uses


class _Compiler:
    """Turns graph ops into closures, checking names, attributes and shapes."""

    def __init__(self, weights):
        self.weights = weights
        self.attention_heads = []  # KV heads of each attention op, in order
        self.attention_dims = []  # and their head_dim
        self._ropes = {}
        #: How many times the graph names each tensor; ``None`` disables the
        #: fusion of linear ops (a tensor used twice is never fused).
        self.tensor_uses = None
        self.fused_linears = 0

    def _vector_op(self, name, reference):
        """The backend's version of an element-wise op (see ``accel.VECTOR_OPS``),
        or the Python reference; ``True`` with it when the backend has its own."""
        function = getattr(self.weights.backend, name, None)
        return (function, True) if function is not None else (reference, False)

    # -- helpers ---------------------------------------------------------

    @staticmethod
    def _attr(op, key, where, default=_REQUIRED):
        if key in op:
            return op[key]
        if default is _REQUIRED:
            raise GraphFormatError(f"{where}: missing attribute {key!r}")
        return default

    @staticmethod
    def _tensor_name(op, key, where, block, default=_REQUIRED):
        name = _Compiler._attr(op, key, where, default)
        if name is None:
            return None
        if not isinstance(name, str) or not name:
            raise GraphFormatError(f"{where}: {key} must be a tensor name")
        # Plain replacement, not str.format: names are data, never format specs.
        return name if block is None else name.replace("{i}", str(block))

    def _inputs(self, op, where, sizes, count):
        names = op.get("in")
        if (not isinstance(names, list) or len(names) != count
                or not all(isinstance(name, str) and name for name in names)):
            raise GraphFormatError(f"{where}: 'in' must list {count} value name(s)")
        for name in names:
            if name not in sizes:
                raise GraphFormatError(f"{where}: value {name!r} is used before it is defined")
        return names

    @staticmethod
    def _output(op, where):
        name = op.get("out")
        if not isinstance(name, str) or not name:
            raise GraphFormatError(f"{where}: 'out' must be a value name")
        return name

    # -- ops -------------------------------------------------------------

    def compile_ops(self, ops, sizes, location, block=None):
        if not isinstance(ops, list):
            raise GraphFormatError(f"{location}.ops must be a list")
        compiled = []
        fused = set()  # ops merged into the op before them
        for index, op in enumerate(ops):
            if index in fused:
                continue
            where = f"{location}.ops[{index}]"
            if block is not None:
                where += f" (block {block})"
            if not isinstance(op, dict):
                raise GraphFormatError(f"{where}: each op must be an object")
            kind = op.get("op")
            builder = _OP_BUILDERS.get(kind) if isinstance(kind, str) else None
            if builder is None:
                raise GraphFormatError(
                    f"{where}: unknown op {kind!r}; version {GRAPH_FORMAT_VERSION} supports "
                    f"{', '.join(GRAPH_OPS)}"
                )
            unknown = set(op) - _COMMON_KEYS - _OP_ATTRIBUTES[kind]
            if unknown:
                raise GraphFormatError(
                    f"{where} {kind}: unknown attribute(s) {', '.join(sorted(map(str, unknown)))}"
                )
            if "layers" in op:
                layers = op["layers"]
                if block is None:
                    raise GraphFormatError(f"{where} {kind}: 'layers' is only valid in blocks")
                if not isinstance(layers, list) or not all(
                        type(layer) is int and layer >= 0 for layer in layers):
                    raise GraphFormatError(f"{where} {kind}: 'layers' must list block numbers")
                if block not in layers:
                    continue
            group = self._linear_group(ops, index, sizes, block) if kind == "linear" else None
            if group:
                compiled.append(self._fused_linear(group, sizes, block))
                fused.update(member for member, _op in group[1:])
                continue
            run = builder(self, op, f"{where} {kind}", sizes, block)
            swiglu = self._swiglu(ops, index, sizes, location, block)
            if swiglu is not None:
                run = swiglu
                fused.add(index + 1)
            compiled.append(run)
        return compiled

    def _linear_group(self, ops, index, sizes, block):
        """Consecutive ``linear`` ops from ``index`` that can run as one product.

        The pattern is generic (no architecture names): ops right after one
        another that read the same input, with the same ``layers``, matrices
        of the same dtype, encoding and width, all with a bias or none, each
        tensor used by no other op of the graph (tied embeddings and shared
        matrices stay apart), and distinct outputs; an op that writes its own
        input ends the group. Returns ``[(index, op), ...]`` with two or more
        ops, or ``None``; anything unusual (a missing tensor, a wrong shape)
        is left to the plain op, which reports it.
        """
        uses = self.tensor_uses
        if uses is None:
            return None
        reader = self.weights.reader
        first = ops[index]
        source = first.get("in")
        if not (isinstance(source, list) and len(source) == 1 and isinstance(source[0], str)
                and source[0] in sizes):
            return None
        group, outs, kind = [], set(), None
        for position in range(index, len(ops)):
            op = ops[position]
            if (not isinstance(op, dict) or op.get("op") != "linear" or op.get("in") != source
                    or op.get("layers") != first.get("layers")
                    or set(op) - _COMMON_KEYS - _OP_ATTRIBUTES["linear"]):
                break
            out, weight, bias = op.get("out"), op.get("weight"), op.get("bias")
            if (not isinstance(out, str) or not out or out in outs
                    or not isinstance(weight, str) or not weight
                    or not (bias is None or isinstance(bias, str) and bias)):
                break
            weight = weight if block is None else weight.replace("{i}", str(block))
            bias = bias if block is None or bias is None else bias.replace("{i}", str(block))
            if weight not in reader or uses.get(weight) != 1 or (
                    bias is not None and (bias not in reader or uses.get(bias) != 1)):
                break
            tensor = reader.tensor(weight)
            if len(tensor.shape) != 2 or tensor.shape[1] != sizes[source[0]]:
                break
            if bias is not None:
                bias_tensor = reader.tensor(bias)
                if tuple(bias_tensor.shape) != (tensor.shape[0],):
                    break
            signature = (tensor.dtype, getattr(tensor, "encoding", None), tensor.shape[1],
                         bias is None)
            if kind is None:
                kind = signature
            elif signature != kind:
                break
            group.append((position, op))
            outs.add(out)
            if out == source[0]:
                break  # later ops read the new value
        return group if len(group) > 1 else None

    def _fused_linear(self, group, sizes, block):
        """One product with the matrices of ``group`` stacked by rows: each row
        gives the doubles it gives alone, and the output is cut back into the
        values of the original ops."""
        reader = self.weights.reader
        source = group[0][1]["in"][0]
        tensors, outs, biases = [], [], []
        for _index, op in group:
            name = self._tensor_name(op, "weight", "fused linear", block)
            tensor = reader.tensor(name)
            tensors.append(tensor)
            bias_name = self._tensor_name(op, "bias", "fused linear", block, None)
            if bias_name is not None:
                biases += self.weights.vector(bias_name, "fused linear", tensor.shape[0])
            outs.append(op["out"])
        stacked = _StackedTensor(tensors)
        matrix = self.weights.prepare(stacked.shape[0], stacked.shape[1], stacked)
        bias = self.weights.backend.prepare_vector(biases) if biases else None
        bounds = []
        start = 0
        for out, tensor in zip(outs, tensors):
            bounds.append((out, start, start + tensor.shape[0]))
            sizes[out] = tensor.shape[0]
            start += tensor.shape[0]
        self.fused_linears += 1
        matvec = self.weights.backend.matvec
        matmul = self.weights.backend.matmul

        def run(env, _ctx):
            result = matvec(matrix, env[source], bias)
            for out, begin, end in bounds:
                env[out] = result[begin:end]

        def run_batch(envs, _contexts):
            for env, result in zip(envs, matmul(matrix, [env[source] for env in envs], bias)):
                for out, begin, end in bounds:
                    env[out] = result[begin:end]
        run.batch = run_batch
        return run

    def _swiglu(self, ops, index, sizes, location, block):
        """``silu`` then ``mul`` by another value, as one op when the backend has
        ``swiglu``; ``None`` when they do not fit the pattern.

        The pattern is generic (no architecture names): op ``index`` is
        ``silu`` of ``a`` into ``t``, the next op is ``mul`` of ``t`` and
        another value ``b``, neither has ``layers``, and no later op reads
        ``t`` unless the ``mul`` writes it again. ``silu(a) * b`` then gives
        the same doubles as the two ops.
        """
        swiglu = getattr(self.weights.backend, "swiglu", None)
        if swiglu is None or index + 1 >= len(ops):
            return None
        first, second = ops[index], ops[index + 1]
        if (not isinstance(second, dict) or first.get("op") != "silu"
                or second.get("op") != "mul" or "layers" in first or "layers" in second):
            return None
        temp, (source,) = first["out"], first["in"]
        names = second.get("in")
        if not isinstance(names, list) or len(names) != 2 or names.count(temp) != 1:
            return None
        other = names[1] if names[0] == temp else names[0]
        out = second.get("out")
        if temp in ("x", "logits") or (out != temp and any(
                isinstance(later, dict) and isinstance(later.get("in"), list)
                and temp in later["in"] for later in ops[index + 2:])):
            return None
        # Validates the mul as when it runs alone (sizes, names, attributes).
        where = f"{location}.ops[{index + 1}]" + ("" if block is None else f" (block {block})")
        unknown = set(second) - _COMMON_KEYS - _OP_ATTRIBUTES["mul"]
        if unknown:
            return None
        self._mul_op(second, f"{where} mul", sizes, block)

        def run(env, _ctx):
            env[out] = swiglu(env[source], env[other])
        return run

    def _rms_norm(self, op, where, sizes, block):
        (source,) = self._inputs(op, where, sizes, 1)
        out = self._output(op, where)
        size = sizes[source]
        eps = _number(self._attr(op, "eps", where, 1e-6), where, "eps", positive=True)
        weight = self.weights.vector(self._tensor_name(op, "weight", where, block), where, size)
        if _flag(self._attr(op, "add_unit_offset", where, False), where, "add_unit_offset"):
            weight = [1.0 + value for value in weight]
        sizes[out] = size
        rms_norm, native = self._vector_op("rms_norm", _rms_norm)
        if native:
            weight = self.weights.backend.prepare_vector(weight)

        def run(env, _ctx):
            env[out] = rms_norm(env[source], weight, eps)
        return run

    def _head_rms_norm(self, op, where, sizes, block):
        (source,) = self._inputs(op, where, sizes, 1)
        out = self._output(op, where)
        head_dim = _integer(self._attr(op, "head_dim", where), where, "head_dim")
        size = sizes[source]
        if size % head_dim:
            raise GraphFormatError(f"{where}: size {size} is not a multiple of head_dim {head_dim}")
        eps = _number(self._attr(op, "eps", where, 1e-6), where, "eps", positive=True)
        weight = self.weights.vector(self._tensor_name(op, "weight", where, block), where,
                                     head_dim)
        if _flag(self._attr(op, "add_unit_offset", where, False), where, "add_unit_offset"):
            weight = [1.0 + value for value in weight]
        sizes[out] = size
        head_rms_norm, native = self._vector_op("head_rms_norm", ref_head_rms_norm)
        if native:
            weight = self.weights.backend.prepare_vector(weight)

        def run(env, _ctx):
            env[out] = head_rms_norm(env[source], weight, eps, head_dim)
        return run

    def _layer_norm(self, op, where, sizes, block):
        (source,) = self._inputs(op, where, sizes, 1)
        out = self._output(op, where)
        size = sizes[source]
        eps = _number(self._attr(op, "eps", where, 1e-5), where, "eps", positive=True)
        weight = self.weights.vector(self._tensor_name(op, "weight", where, block), where, size)
        bias_name = self._tensor_name(op, "bias", where, block, None)
        bias = None if bias_name is None else self.weights.vector(bias_name, where, size)
        sizes[out] = size

        def run(env, _ctx):
            x = env[source]
            mean = sum(x) / size
            centered = [value - mean for value in x]
            inverse = 1.0 / math.sqrt(sum(map(_mul, centered, centered)) / size + eps)
            result = [value * inverse * scale for value, scale in zip(centered, weight)]
            env[out] = result if bias is None else list(map(_add, result, bias))
        return run

    def _linear(self, op, where, sizes, block):
        (source,) = self._inputs(op, where, sizes, 1)
        out = self._output(op, where)
        name = self._tensor_name(op, "weight", where, block)
        rows_count, width = self.weights.matrix_shape(name, where)
        if width != sizes[source]:
            raise GraphFormatError(
                f"{where}: tensor {name!r} has shape {[rows_count, width]} but the input "
                f"{source!r} has size {sizes[source]}"
            )
        matrix = self.weights.matrix(name, where)
        bias_name = self._tensor_name(op, "bias", where, block, None)
        bias = (None if bias_name is None else self.weights.backend.prepare_vector(
            self.weights.vector(bias_name, where, rows_count)))
        matvec = self.weights.backend.matvec
        matmul = self.weights.backend.matmul
        sizes[out] = rows_count

        def run(env, _ctx):
            env[out] = matvec(matrix, env[source], bias)

        def run_batch(envs, _contexts):
            for env, result in zip(envs, matmul(matrix, [env[source] for env in envs], bias)):
                env[out] = result
        # GraphModel._prefill runs the op once for the tokens of a batch.
        run.batch = run_batch
        return run

    def _binary(name, reference):
        def build(self, op, where, sizes, _block):
            first, second = self._inputs(op, where, sizes, 2)
            out = self._output(op, where)
            if sizes[first] != sizes[second]:
                raise GraphFormatError(
                    f"{where}: {first!r} has size {sizes[first]} and {second!r} {sizes[second]}"
                )
            sizes[out] = sizes[first]
            function = self._vector_op(name, reference)[0]

            def run(env, _ctx):
                env[out] = function(env[first], env[second])
            return run
        return build

    def _unary(function):
        def build(self, op, where, sizes, _block):
            (source,) = self._inputs(op, where, sizes, 1)
            out = self._output(op, where)
            sizes[out] = sizes[source]

            def run(env, _ctx):
                env[out] = list(map(function, env[source]))
            return run
        return build

    def _scale(self, op, where, sizes, _block):
        (source,) = self._inputs(op, where, sizes, 1)
        out = self._output(op, where)
        factor = _number(self._attr(op, "value", where), where, "value")
        sizes[out] = sizes[source]
        scale = self._vector_op("scale", ref_scale)[0]

        def run(env, _ctx):
            env[out] = scale(env[source], factor)
        return run

    def _softcap(self, op, where, sizes, _block):
        (source,) = self._inputs(op, where, sizes, 1)
        out = self._output(op, where)
        cap = _number(self._attr(op, "cap", where), where, "cap", positive=True)
        sizes[out] = sizes[source]

        def run(env, _ctx):
            env[out] = [math.tanh(value / cap) * cap for value in env[source]]
        return run

    def _split(self, op, where, sizes, _block):
        (source,) = self._inputs(op, where, sizes, 1)
        outs = op.get("out")
        split_sizes = self._attr(op, "sizes", where)
        if (not isinstance(outs, list) or not outs
                or not all(isinstance(name, str) and name for name in outs)):
            raise GraphFormatError(f"{where}: 'out' must list the value names")
        if not isinstance(split_sizes, list) or len(split_sizes) != len(outs):
            raise GraphFormatError(f"{where}: 'sizes' must give one size per output")
        for size in split_sizes:
            _integer(size, where, "sizes")
        if sum(split_sizes) != sizes[source]:
            raise GraphFormatError(
                f"{where}: sizes add up to {sum(split_sizes)}, not {sizes[source]}"
            )
        bounds = []
        start = 0
        for name, size in zip(outs, split_sizes):
            bounds.append((name, start, start + size))
            sizes[name] = size
            start += size

        def run(env, _ctx):
            x = env[source]
            for name, begin, end in bounds:
                env[name] = x[begin:end]
        return run

    def _rope(self, op, where, sizes, block):
        (source,) = self._inputs(op, where, sizes, 1)
        out = self._output(op, where)
        head_dim = _integer(self._attr(op, "head_dim", where), where, "head_dim")
        size = sizes[source]
        if size % head_dim:
            raise GraphFormatError(f"{where}: size {size} is not a multiple of head_dim {head_dim}")
        rotary_dim = _integer(self._attr(op, "rotary_dim", where, head_dim), where, "rotary_dim")
        if rotary_dim % 2 or rotary_dim > head_dim:
            raise GraphFormatError(f"{where}: rotary_dim must be even and at most head_dim")
        style = self._attr(op, "style", where, "neox")
        if style not in ("neox", "interleaved"):
            raise GraphFormatError(f"{where}: style must be 'neox' or 'interleaved'")
        theta = _number(self._attr(op, "theta", where, 10000.0), where, "theta", positive=True)
        scaling = self._attr(op, "scaling", where, None)
        mscale = _number(self._attr(op, "mscale", where, 1.0), where, "mscale", positive=True)
        factors_name = self._tensor_name(op, "freq_factors", where, block, None)
        factors = (None if factors_name is None
                   else self.weights.vector(factors_name, where, rotary_dim // 2))
        key = (theta, rotary_dim, json.dumps(scaling, sort_keys=True), mscale, factors_name)
        rope = self._ropes.get(key)
        if rope is None:
            inv_freq, scale = _rope_frequencies(theta, rotary_dim, scaling, factors, where)
            rope = self._ropes[key] = _Rope(inv_freq, scale * mscale)
        sizes[out] = size
        half = rotary_dim // 2
        # neox (Hugging Face rotate_half): element i turns with element i + half;
        # interleaved (original RoPE, GGUF llama): elements 2i and 2i + 1 together.
        interleaved = style == "interleaved"
        rotate = self._vector_op("rope", ref_rope)[0]

        def run(env, ctx):
            cos, sin = rope.angles(ctx.position)
            env[out] = rotate(env[source], cos, sin, head_dim, half, interleaved)
        return run

    def _attention(self, op, where, sizes, _block):
        q_name, k_name, v_name = self._inputs(op, where, sizes, 3)
        out = self._output(op, where)
        heads = _integer(self._attr(op, "heads", where), where, "heads")
        kv_heads = _integer(self._attr(op, "kv_heads", where, heads), where, "kv_heads")
        head_dim = _integer(self._attr(op, "head_dim", where), where, "head_dim")
        if heads % kv_heads:
            raise GraphFormatError(f"{where}: heads ({heads}) must be a multiple of kv_heads "
                                   f"({kv_heads})")
        for name, expected in ((q_name, heads), (k_name, kv_heads), (v_name, kv_heads)):
            if sizes[name] != expected * head_dim:
                raise GraphFormatError(
                    f"{where}: {name!r} has size {sizes[name]}, expected {expected} x {head_dim}"
                )
        scale = _number(self._attr(op, "scale", where, 1.0 / math.sqrt(head_dim)), where, "scale")
        window = self._attr(op, "sliding_window", where, None)
        if window is not None:
            window = _integer(window, where, "sliding_window")
        softcap = self._attr(op, "logit_softcap", where, None)
        if softcap is not None:
            softcap = _number(softcap, where, "logit_softcap", positive=True)
        slot = len(self.attention_heads)
        self.attention_heads.append(kv_heads)
        self.attention_dims.append(head_dim)
        backend = self.weights.backend
        attend = backend.attend
        attend_batch = getattr(backend, "attend_batch", None)
        append_kv = getattr(backend, "append_kv", None) or _append_kv
        sizes[out] = heads * head_dim

        def run(env, ctx):
            # One array("d") per KV head, a row of head_dim values per position.
            keys, values = ctx.cache.slots[slot]
            append_kv(keys, values, [env[k_name]], [env[v_name]], kv_heads, head_dim)
            start = 0 if window is None else max(0, ctx.position + 1 - window)
            env[out] = attend(env[q_name], keys, values, heads, kv_heads, head_dim, start,
                              scale, softcap)

        def run_batch(envs, contexts):
            # The keys and values of every token first, then each query looks
            # at the positions up to its own: what one run() per token sees.
            keys, values = contexts[0].cache.slots[slot]
            append_kv(keys, values, [env[k_name] for env in envs],
                      [env[v_name] for env in envs], kv_heads, head_dim)
            positions = [ctx.position for ctx in contexts]
            starts = [0 if window is None else max(0, position + 1 - window)
                      for position in positions]
            lengths = [position + 1 for position in positions]
            results = attend_batch([env[q_name] for env in envs], keys, values, heads, kv_heads,
                                   head_dim, starts, lengths, scale, softcap)
            for env, result in zip(envs, results):
                env[out] = result
        if attend_batch is not None:
            run.batch = run_batch
        return run

    def _moe(self, op, where, sizes, block):
        """Mixture of experts: a router picks ``top_k`` of ``experts`` gated MLPs.

        Like llama.cpp's ``build_moe_ffn``: router logits, ``softmax`` or
        ``sigmoid`` gating, the ``top_k`` largest scores (``router_bias``
        shifts the choice only, DeepSeek-V3), optional renormalisation
        (``norm_topk``) and ``weights_scale``; each chosen expert computes
        ``down(act(gate(x)) * up(x))``. ``shared_*`` adds an always-on expert,
        scaled by ``sigmoid(shared_gate_inp . x)`` when given (Qwen2-MoE).
        Expert tensor names hold ``{e}``, the expert number.
        """
        (source,) = self._inputs(op, where, sizes, 1)
        out = self._output(op, where)
        width = sizes[source]
        count = _integer(self._attr(op, "experts", where), where, "experts")
        if count > MAX_EXPERTS:
            raise GraphFormatError(f"{where}: experts must be at most {MAX_EXPERTS}")
        top_k = _integer(self._attr(op, "top_k", where), where, "top_k")
        if top_k > count:
            raise GraphFormatError(f"{where}: top_k ({top_k}) is larger than experts ({count})")
        gating = self._attr(op, "gating", where, "softmax")
        if gating not in ("softmax", "sigmoid"):
            raise GraphFormatError(f"{where}: gating must be 'softmax' or 'sigmoid'")
        act = self._attr(op, "act", where, "silu")
        activation = _MOE_ACTIVATIONS.get(act) if isinstance(act, str) else None
        if activation is None:
            raise GraphFormatError(f"{where}: act must be one of {sorted(_MOE_ACTIVATIONS)}")
        norm_topk = _flag(self._attr(op, "norm_topk", where, False), where, "norm_topk")
        scale = _number(self._attr(op, "weights_scale", where, 1.0), where, "weights_scale",
                        positive=True)
        backend = self.weights.backend
        matvec = backend.matvec

        def mlp(names, what):
            """(gate, up, down) matrices of one expert, shapes checked."""
            gate_name, up_name, down_name = names
            gate_shape = self.weights.matrix_shape(gate_name, where)
            if gate_shape[1] != width or self.weights.matrix_shape(up_name, where) != gate_shape:
                raise GraphFormatError(f"{where}: the {what} gate/up matrices must be "
                                       f"[inner, {width}] and alike")
            if self.weights.matrix_shape(down_name, where) != (width, gate_shape[0]):
                raise GraphFormatError(f"{where}: the {what} down matrix must be "
                                       f"[{width}, {gate_shape[0]}]")
            return tuple(self.weights.matrix(name, where) for name in names)

        router_name = self._tensor_name(op, "router", where, block)
        if self.weights.matrix_shape(router_name, where) != (count, width):
            raise GraphFormatError(f"{where}: the router {router_name!r} must be "
                                   f"[{count}, {width}]")
        router = self.weights.matrix(router_name, where)
        bias_name = self._tensor_name(op, "router_bias", where, block, None)
        router_bias = None if bias_name is None else self.weights.vector(bias_name, where, count)
        templates = [self._tensor_name(op, key, where, block) for key in ("gate", "up", "down")]
        if not all("{e}" in template for template in templates):
            raise GraphFormatError(f"{where}: gate, up and down must hold {{e}}")
        experts = [mlp([template.replace("{e}", str(expert)) for template in templates],
                       f"expert {expert}") for expert in range(count)]
        shared_names = [self._tensor_name(op, f"shared_{key}", where, block, None)
                        for key in ("gate", "up", "down")]
        shared = None
        if any(shared_names):
            if not all(shared_names):
                raise GraphFormatError(f"{where}: give shared_gate, shared_up and shared_down")
            shared = mlp(shared_names, "shared")
        inp_name = self._tensor_name(op, "shared_gate_inp", where, block, None)
        shared_inp = None if inp_name is None else self.weights.vector(inp_name, where, width)
        if shared_inp is not None and shared is None:
            raise GraphFormatError(f"{where}: shared_gate_inp needs a shared expert")
        sizes[out] = width

        gated = (self._vector_op("swiglu", ref_swiglu)[0] if act == "silu"
                 else lambda a, b: list(map(_mul, map(activation, a), b)))

        def expert_out(matrices, x):
            gate, up, down = matrices
            return matvec(down, gated(matvec(gate, x), matvec(up, x)))

        def run(env, _ctx):
            x = env[source]
            logits = matvec(router, x)
            if gating == "softmax":
                probs = _softmax(logits)
            else:
                probs = [_sigmoid(value) for value in logits]
            choice = probs if router_bias is None else list(map(_add, probs, router_bias))
            chosen = sorted(range(count), key=choice.__getitem__, reverse=True)[:top_k]
            weights = [probs[index] for index in chosen]
            if norm_topk:
                total = sum(weights)
                weights = [value / total for value in weights] if total > 0.0 else weights
            result = [0.0] * width
            for index, weight in zip(chosen, weights):
                factor = weight * scale
                result = [acc + factor * value
                          for acc, value in zip(result, expert_out(experts[index], x))]
            if shared is not None:
                values = expert_out(shared, x)
                if shared_inp is not None:
                    gate = _sigmoid(sum(map(_mul, shared_inp, x)))
                    values = [value * gate for value in values]
                result = list(map(_add, result, values))
            env[out] = result
        return run

    _gelu = _unary(lambda value: 0.5 * value * (1.0 + math.erf(value * _INV_SQRT_2)))
    _gelu_tanh = _unary(lambda value: 0.5 * value * (
        1.0 + math.tanh(_SQRT_2_OVER_PI * (value + 0.044715 * value * value * value))))
    _relu = _unary(lambda value: value if value > 0.0 else 0.0)
    _add_op = _binary("add", ref_add)
    _mul_op = _binary("mul", ref_mul)

    def _silu_op(self, op, where, sizes, _block):
        (source,) = self._inputs(op, where, sizes, 1)
        out = self._output(op, where)
        sizes[out] = sizes[source]
        silu = self._vector_op("silu", ref_silu)[0]

        def run(env, _ctx):
            env[out] = silu(env[source])
        return run
    del _binary, _unary


_OP_BUILDERS = {
    "rms_norm": _Compiler._rms_norm,
    "head_rms_norm": _Compiler._head_rms_norm,
    "layer_norm": _Compiler._layer_norm,
    "linear": _Compiler._linear,
    "add": _Compiler._add_op,
    "mul": _Compiler._mul_op,
    "scale": _Compiler._scale,
    "silu": _Compiler._silu_op,
    "gelu": _Compiler._gelu,
    "gelu_tanh": _Compiler._gelu_tanh,
    "relu": _Compiler._relu,
    "split": _Compiler._split,
    "rope": _Compiler._rope,
    "attention": _Compiler._attention,
    "softcap": _Compiler._softcap,
    "moe": _Compiler._moe,
}
#: The ops of graph version 1.
GRAPH_OPS = tuple(_OP_BUILDERS)
_COMMON_KEYS = frozenset(("op", "in", "out", "layers"))
_OP_ATTRIBUTES = {
    "rms_norm": {"weight", "eps", "add_unit_offset"},
    "head_rms_norm": {"weight", "eps", "head_dim", "add_unit_offset"},
    "layer_norm": {"weight", "bias", "eps"},
    "linear": {"weight", "bias"},
    "add": set(), "mul": set(), "silu": set(), "gelu": set(), "gelu_tanh": set(),
    "relu": set(),
    "scale": {"value"},
    "softcap": {"cap"},
    "split": {"sizes"},
    "rope": {"head_dim", "rotary_dim", "style", "theta", "scaling", "freq_factors", "mscale"},
    "attention": {"heads", "kv_heads", "head_dim", "scale", "sliding_window", "logit_softcap"},
    "moe": {"router", "router_bias", "experts", "top_k", "gate", "up", "down", "act", "gating",
            "norm_topk", "weights_scale", "shared_gate", "shared_up", "shared_down",
            "shared_gate_inp"},
}
#: Tensor-name attributes of each op (``{i}`` expands per block, ``{e}`` per expert).
OP_TENSOR_KEYS = ("weight", "bias", "freq_factors", "router", "router_bias", "shared_gate",
                  "shared_up", "shared_down", "shared_gate_inp")
MOE_EXPERT_KEYS = ("gate", "up", "down")
_SPEC_KEYS = frozenset(("format", "version", "name", "architecture", "weights", "tokenizer",
                        "chat_template", "config", "generation", "graph", "metadata"))


def _append_kv(keys, values, ks, vs, kv_heads, head_dim):
    """Append keys and values to the cache rows (for backends without ``append_kv``)."""
    for rows, vectors in ((keys, ks), (values, vs)):
        for vector in vectors:
            for head in range(kv_heads):
                rows[head].extend(vector[head * head_dim:(head + 1) * head_dim])


def _check_keys(value, allowed, where):
    unknown = set(value) - set(allowed)
    if unknown:
        raise GraphFormatError(f"{where}: unknown key(s) {', '.join(sorted(map(str, unknown)))}")


# -- chat prompts ----------------------------------------------------------


def _chat_messages(messages, system):
    if isinstance(messages, str):
        messages = [{"role": "user", "content": messages}]
    if isinstance(messages, (bytes, Mapping)):
        raise TypeError("messages must be a sequence of mappings")
    items = []
    if system is not None:
        items.append(("system", str(system)))
    for message in messages:
        if not isinstance(message, Mapping):
            raise TypeError("each message must be a mapping with role and content")
        role = message.get("role")
        if role not in ("system", "user", "assistant"):
            raise ValueError(f"unsupported chat role {role!r}; use system, user or assistant")
        content = message.get("content")
        if content is not None and not isinstance(content, str):
            raise TypeError("content must be a string")
        items.append((role, content or ""))
    return items


def _control_id(tokenizer, token):
    token_id = tokenizer.token_to_id(token)
    if token_id is None or token not in tokenizer.special_tokens:
        raise ValueError(f"this chat template needs {token!r} as a special token")
    return token_id


def _encode_template(tokenizer, segments):
    """Ids of ``segments`` (``int`` control ids or text); text never yields added tokens."""
    ids = []
    pending = []
    for segment in segments:
        if type(segment) is int:
            if pending:
                ids += tokenizer.encode("".join(pending), split_added_tokens=False)
                pending.clear()
            ids.append(segment)
        else:
            pending.append(segment)
    if pending:
        ids += tokenizer.encode("".join(pending), split_added_tokens=False)
    return ids


def _encode_chatml(tokenizer, messages, system):
    start = _control_id(tokenizer, "<|im_start|>")
    end = _control_id(tokenizer, "<|im_end|>")
    segments = []
    for role, content in _chat_messages(messages, system):
        segments += [start, f"{role}\n{content}", end, "\n"]
    return _encode_template(tokenizer, segments + [start, "assistant\n"])


def _encode_llama3(tokenizer, messages, system, bos_token_id):
    start = _control_id(tokenizer, "<|start_header_id|>")
    end = _control_id(tokenizer, "<|end_header_id|>")
    eot = _control_id(tokenizer, "<|eot_id|>")
    segments = [] if bos_token_id is None else [bos_token_id]
    for role, content in _chat_messages(messages, system):
        segments += [start, role, end, "\n\n" + content.strip(), eot]
    return _encode_template(tokenizer, segments + [start, "assistant", end, "\n\n"])


def _encode_gemma(tokenizer, messages, system, bos_token_id):
    """Gemma: ``<start_of_turn>user\n...<end_of_turn>\n``, the assistant is ``model``.

    Gemma has no system turn: like the Gemma 3 template, system text opens the
    first user turn, followed by a blank line.
    """
    start = _control_id(tokenizer, "<start_of_turn>")
    end = _control_id(tokenizer, "<end_of_turn>")
    items = _chat_messages(messages, system)
    prefix = "\n\n".join(content.strip() for role, content in items if role == "system")
    segments = [] if bos_token_id is None else [bos_token_id]
    for role, content in items:
        if role == "system":
            continue
        text = content.strip()
        if prefix and role == "user":
            text, prefix = f"{prefix}\n\n{text}", ""
        segments += [start, f"{'model' if role == 'assistant' else 'user'}\n{text}", end, "\n"]
    if prefix:
        segments += [start, f"user\n{prefix}", end, "\n"]
    return _encode_template(tokenizer, segments + [start, "model\n"])


def _encode_phi3(tokenizer, messages, system):
    """Phi-3: ``<|user|>\n...<|end|>\n`` per message, then ``<|assistant|>\n``."""
    controls = {role: _control_id(tokenizer, f"<|{role}|>")
                for role in ("system", "user", "assistant")}
    end = _control_id(tokenizer, "<|end|>")
    segments = []
    for role, content in _chat_messages(messages, system):
        segments += [controls[role], f"\n{content}", end, "\n"]
    return _encode_template(tokenizer, segments + [controls["assistant"], "\n"])


#: DeepSeek-R1 and V3 control tokens (fullwidth bars, ``\u2581`` for spaces).
DEEPSEEK_USER = "<\uff5cUser\uff5c>"
DEEPSEEK_ASSISTANT = "<\uff5cAssistant\uff5c>"
DEEPSEEK_EOS = "<\uff5cend\u2581of\u2581sentence\uff5c>"


def _added_id(tokenizer, token):
    """Id of an added token, special or not (DeepSeek marks its turns as plain added tokens)."""
    token_id = tokenizer.token_to_id(token)
    if token_id is None:
        raise ValueError(f"this chat template needs the token {token!r}")
    return token_id


def _encode_deepseek(tokenizer, messages, system, enable_thinking):
    """DeepSeek-R1/V3: ``{system}<｜User｜>...<｜Assistant｜>...<｜end▁of▁sentence｜>``.

    Like the official template, system text
    comes first without a marker, the reasoning before ``</think>`` of
    earlier assistant turns is dropped, and the prompt ends with
    ``<｜Assistant｜>``; ``enable_thinking=False`` appends an empty
    ``<think>\n\n</think>\n\n`` block so the model answers directly.
    """
    user = _added_id(tokenizer, DEEPSEEK_USER)
    assistant = _added_id(tokenizer, DEEPSEEK_ASSISTANT)
    eos = _added_id(tokenizer, DEEPSEEK_EOS)
    items = _chat_messages(messages, system)
    segments = ["\n\n".join(content for role, content in items if role == "system")]
    for role, content in items:
        if role == "user":
            segments += [user, content]
        elif role == "assistant":
            if "</think>" in content:
                content = content.split("</think>", 1)[1].lstrip("\n")
            segments += [assistant, content, eos]
    segments.append(assistant)
    if not enable_thinking:
        think, end = tokenizer.token_to_id("<think>"), tokenizer.token_to_id("</think>")
        segments += [think if think is not None else "<think>", "\n\n",
                     end if end is not None else "</think>", "\n\n"]
    return _encode_template(tokenizer, [segment for segment in segments if segment != ""])


def _marker(tokenizer, text):
    """The id of ``text`` when it is a token of the vocabulary, else the text itself."""
    token_id = tokenizer.token_to_id(text)
    return text if token_id is None else token_id


def _encode_mistral(tokenizer, messages, system, variant):
    """Mistral's ``[INST] ... [/INST]`` prompts, like llama.cpp's mistral-v1/v3/v7 templates.

    v1/v3: the system text opens the next user turn, followed by a blank
    line; v1 puts spaces around the markers, v3 after ``[INST]`` and before
    the answer (trimmed), v3-tekken none. v7 has ``[SYSTEM_PROMPT]`` turns
    (with a space after each marker; none in the Tekken variant).
    """
    inst, end_inst = _marker(tokenizer, "[INST]"), _marker(tokenizer, "[/INST]")
    eos = _added_id(tokenizer, "</s>")
    items = _chat_messages(messages, system)
    segments = []
    if variant.startswith("mistral-v7"):
        space = "" if variant.endswith("tekken") else " "
        open_system = _marker(tokenizer, "[SYSTEM_PROMPT]")
        close_system = _marker(tokenizer, "[/SYSTEM_PROMPT]")
        for role, content in items:
            if role == "system":
                segments += [open_system, space + content, close_system]
            elif role == "user":
                segments += [inst, space + content, end_inst]
            else:
                segments += [space + content, eos]
        return _encode_template(tokenizer, [part for part in segments if part != ""])
    leading = " " if variant == "mistral-v1" else ""
    trailing = "" if variant == "mistral-v3-tekken" else " "
    inside = False
    for role, content in items:
        if not inside:
            segments += [leading, inst, trailing]
            inside = True
        if role == "system":
            segments.append(content + "\n\n")
        elif role == "user":
            segments += [content + leading, end_inst]
        else:
            text = content.strip() if variant == "mistral-v3" else content
            segments += [trailing + text, eos]
            inside = False
    return _encode_template(tokenizer, [part for part in segments if part != ""])


_TEMPLATE_END_TOKENS = {"deepseek": (DEEPSEEK_EOS,),
                        **{name: ("</s>",) for name in MISTRAL_TEMPLATES},
                        "qwen3": ("<|im_end|>", "<|endoftext|>"),
                        "chatml": ("<|im_end|>", "<|endoftext|>"),
                        "llama3": ("<|eot_id|>", "<|eom_id|>", "<|end_of_text|>"),
                        "gemma": ("<end_of_turn>", "<eos>"),
                        "phi3": ("<|end|>", "<|endoftext|>")}


# -- the model -------------------------------------------------------------


class GraphModel:
    """A language model run by interpreting a ``model.json`` graph (see the module docstring).

    Build it with :meth:`load`. ``forward`` computes the logits of one token;
    ``generate``/``stream`` continue a prompt and ``chat``/``stream_chat``
    answer messages with the model's chat template. ``max_context`` (default
    the smaller of ``config.context_length`` and 4096) caps the tokens of
    one sequence. ``accel`` is a backend name of :mod:`wsbuilder.accel`
    (``"auto"``, ``"native"``, ``"process"`` or ``"python"``; default
    ``$WSBUILDER_ACCEL`` or ``"auto"``) or an
    :class:`~wsbuilder.accel.AccelBackend`, which the caller then closes;
    ``accel_name`` tells which one runs. ``fuse`` (default true) merges
    consecutive ``linear`` ops that read the same value into one product
    (see :meth:`_Compiler._linear_group`); the results are the same doubles.

    ``fast=True`` (off by default; ``None`` follows ``$WSBUILDER_ACCEL_FAST``)
    runs the products of block-quantized matrices with int8 activations, like
    llama.cpp (see :mod:`wsbuilder.accel`): faster, but the logits are no
    longer bit-identical to the exact backends. It needs the ``native``
    backend (``python`` and ``process`` raise ``ValueError``; ``auto``
    falling back to ``python`` runs exact). With a backend object, ``fast``
    must be left ``None`` or match its own ``fast``. :attr:`fast` tells
    whether the mode is on.
    """

    def __init__(self, spec, reader, tokenizer=None, *, max_context=None, path=None,
                 accel=None, fuse=True, fast=None):
        if isinstance(accel, AccelBackend):
            if fast is not None and _requested_fast(fast) != accel.fast:
                raise ValueError(f"fast={fast!r} does not match the backend given (its fast is "
                                 f"{accel.fast}); create the backend with the mode wanted")
            self.accel, self._owns_accel = accel, False
        else:
            self.accel, self._owns_accel = create_backend(accel, fast=fast), True
        self._fuse = bool(fuse)
        try:
            self._setup(spec, reader, tokenizer, max_context, path)
        except BaseException:
            if self._owns_accel:
                self.accel.close()
            raise

    def _setup(self, spec, reader, tokenizer, max_context, path):
        self._closed = False
        self.spec = spec
        self.path = path
        self.name = spec.get("name") or "graph-model"
        self.architecture = spec.get("architecture")
        self.config = spec.get("config") or {}
        self.chat_template = spec.get("chat_template")
        self.tokenizer = tokenizer
        self.reader = reader
        self.defaults = dict(DEFAULT_GENERATION)
        self.defaults.update(spec.get("generation") or {})
        self._cache_key = object()  # marks the caches of this model
        self._compile(spec["graph"])
        context = self.config.get("context_length") or DEFAULT_MAX_CONTEXT
        if max_context is None:
            max_context = min(context, DEFAULT_MAX_CONTEXT)
        if type(max_context) is not int or max_context < 1:
            raise ValueError("max_context must be a positive integer")
        self.max_context = max_context
        self.bos_token_id = self.config.get("bos_token_id")
        self.add_bos_token = bool(self.config.get("add_bos_token", False))
        self._stop_ids = self._stop_token_ids()
        self._blocked_ids = self._undecodable_ids()
        self._argmax = getattr(self.accel, "argmax", None) or ref_argmax

    @property
    def accel_name(self):
        """The name of the algebra backend: ``native``, ``process`` or ``python``."""
        return self.accel.name

    @property
    def fast(self):
        """True when the products use the inexact int8 mode (``fast=True``)."""
        return bool(getattr(self.accel, "fast", False))

    @classmethod
    def load(cls, path, *, max_context=None, accel=None, fuse=True, fast=None):
        """Load ``model.json`` (or the directory holding it), its weights and tokenizer,
        or a ``.gguf`` file directly.

        A GGUF file (recognised by its magic bytes) runs as it is: the graph
        comes from its metadata (:func:`~wsbuilder.graph_convert.open_gguf`) and
        the matrices are read from the file in their own dtype, without a
        conversion step; the ``native`` backend multiplies them straight from
        the memory-mapped file (no copy: :attr:`mapped_bytes`) and a
        background thread reads the file ahead into the page cache. Do not
        change the file in place while the model is open. See the class
        docstring for ``max_context``, ``accel``, ``fuse`` and ``fast``.
        """
        from .ndjson_model import ModelReader

        path = os.fspath(path)
        if os.path.isdir(path):
            path = os.path.join(path, "model.json")
        elif _is_gguf(path):
            from .graph_convert import open_gguf

            spec, tokenizer, weights = open_gguf(path)
            try:
                model = cls(spec, weights, tokenizer, max_context=max_context, path=path,
                            accel=accel, fuse=fuse, fast=fast)
            except BaseException:
                weights.close()
                raise
            if model.mapped_bytes:
                # The products read the file in place: fill the page cache in
                # order now rather than page by page in the first products.
                try:
                    weights.prefetch()
                except (RuntimeError, OSError):
                    pass  # only a hint (no thread available, say)
            return model
        spec = read_graph_spec(path)
        base_dir = os.path.dirname(os.path.abspath(path))
        tokenizer = _spec_tokenizer(spec, base_dir)
        reader = ModelReader(_safe_path(base_dir, spec["weights"], "weights"))
        try:
            return cls(spec, reader, tokenizer, max_context=max_context, path=path, accel=accel,
                       fuse=fuse, fast=fast)
        except BaseException:
            reader.close()
            raise

    # -- compilation -----------------------------------------------------

    def _compile(self, graph):
        compiler = _Compiler(_Weights(self.reader, self.accel))
        embed = graph.get("embed")
        if not isinstance(embed, dict):
            raise GraphFormatError("graph.embed must be an object")
        embed_name = compiler._tensor_name(embed, "weight", "graph.embed", None)
        self.vocab_size, self.hidden_size = compiler.weights.matrix_shape(embed_name,
                                                                          "graph.embed")
        scale = embed.get("scale")
        self._embed_scale = None if scale is None else _number(scale, "graph.embed", "scale")
        blocks = graph.get("blocks")
        if not isinstance(blocks, dict):
            raise GraphFormatError("graph.blocks must be an object")
        count = blocks.get("count")
        if type(count) is not int or count < 0:
            raise GraphFormatError("graph.blocks.count must be a non-negative integer")
        # Every block has its own tensors, so a count above the number of
        # tensors is bogus; checking it first keeps a hostile model.json from
        # compiling blocks without end.
        tensor_total = len(self.reader.names())
        if count > tensor_total:
            raise GraphFormatError(
                f"graph.blocks.count is {count} but the weights hold only {tensor_total} "
                f"tensors"
            )
        if self._fuse:
            compiler.tensor_uses = _tensor_uses(graph, embed_name)
        self._blocks = []
        for block in range(count):
            sizes = {"x": self.hidden_size}
            self._blocks.append(compiler.compile_ops(blocks.get("ops"), sizes, "graph.blocks",
                                                     block))
            if sizes["x"] != self.hidden_size:
                raise GraphFormatError(
                    f"graph.blocks (block {block}) leaves x with size {sizes['x']}, "
                    f"not {self.hidden_size}"
                )
        head = graph.get("head")
        if not isinstance(head, dict):
            raise GraphFormatError("graph.head must be an object")
        sizes = {"x": self.hidden_size}
        self._head = compiler.compile_ops(head.get("ops"), sizes, "graph.head")
        if "logits" not in sizes:
            raise GraphFormatError("graph.head must produce the value 'logits'")
        self.logits_size = sizes["logits"]
        self._attention_heads = list(compiler.attention_heads)
        self._attention_dims = list(compiler.attention_dims)
        #: Number of fused linear groups (``fuse=True``); 0 when nothing matched.
        self.fused_linears = compiler.fused_linears
        # Tied embeddings: the head already stored the matrix; reuse its rows.
        self._embed_matrix = compiler.weights.matrices.get(embed_name)
        self._embed_tensor = self.reader.tensor(embed_name)
        if self._embed_matrix is None and not self._embed_tensor.row_reads:
            self._embed_matrix = compiler.weights.matrix(embed_name, "graph.embed")
        self.parameter_count = self.reader.parameter_count
        #: Bytes of the matrices the native backend uses in place from a
        #: memory-mapped GGUF file (no copy in memory); 0 when all are copied.
        self.mapped_bytes = compiler.weights.mapped_bytes

    def _stop_token_ids(self):
        ids = set(self.config.get("eos_token_ids") or [])
        if self.tokenizer is not None:
            if self.tokenizer.eos_token_id is not None:
                ids.add(self.tokenizer.eos_token_id)
            for token in _TEMPLATE_END_TOKENS.get(self.chat_template, ()):
                token_id = self.tokenizer.token_to_id(token)
                if token_id is not None:
                    ids.add(token_id)
        return frozenset(ids)

    def _undecodable_ids(self):
        """Logit ids the tokenizer cannot decode (padding rows): never sampled."""
        if self.tokenizer is None:
            return ()
        return tuple(index for index in range(self.logits_size)
                     if self.tokenizer.id_to_token(index) is None)

    # -- computation -----------------------------------------------------

    def new_cache(self):
        """An empty :class:`GraphCache` for one sequence of this model."""
        cache = GraphCache(self._attention_heads, self._attention_dims)
        cache._owner = self._cache_key
        return cache

    def _check_cache(self, cache):
        if not isinstance(cache, GraphCache):
            raise TypeError("cache must come from new_cache()")
        if cache._owner is not None and cache._owner is not self._cache_key:
            raise ValueError("the cache belongs to another model")
        heads, dims = cache._layout()
        if heads != self._attention_heads or dims not in (None, self._attention_dims):
            raise ValueError("the cache does not match this model's attention layers")
        if len(cache.tokens) != cache.length:
            raise ValueError("the cache tokens do not match its length")

    def _check_token(self, token_id):
        if type(token_id) is not int or not 0 <= token_id < self.vocab_size:
            raise ValueError(f"token id {token_id!r} is outside the vocabulary "
                             f"(0..{self.vocab_size - 1})")

    def _embedding(self, token_id):
        self._check_token(token_id)
        if self._embed_matrix is not None:
            row = self._embed_matrix.row(token_id)
        else:
            row = self._embed_tensor.row_array(token_id).tolist()
        if self._embed_scale is not None:
            row = [value * self._embed_scale for value in row]
        return row

    def _step(self, token_id, position, cache, want_logits):
        if self._closed:
            raise ValueError("the model is closed")
        if not isinstance(cache, GraphCache):
            raise TypeError("cache must come from new_cache()")
        if position != cache.length:
            raise ValueError(f"position {position} does not follow the cache "
                             f"({cache.length} tokens)")
        if position >= self.max_context:
            raise ValueError(f"the sequence exceeds max_context ({self.max_context} tokens)")
        ctx = _Context(position, cache)
        # The compiled ops as they are now: a close() from another thread
        # then ends this step with a clear error instead of a missing value.
        blocks, head = self._blocks, self._head
        x = self._embedding(token_id)  # checks the token before touching the cache
        try:
            for ops in blocks:
                env = {"x": x}
                for run in ops:
                    run(env, ctx)
                x = env["x"]
            cache.length += 1
            cache.tokens.append(token_id)
            if not want_logits:
                return None
            env = {"x": x}
            for run in head:
                run(env, ctx)
            return env["logits"]
        except BaseException:
            cache._trim(position, self._attention_dims)  # the step never happened
            raise

    def _prefill(self, token_ids, cache):
        """Feed ``token_ids`` after the tokens of ``cache``, without logits.

        The results equal one :meth:`_step` per token, bit for bit. Tokens go
        :data:`PREFILL_BATCH` at a time: an op with a batched runner
        (``run.batch(envs, contexts)``) runs once for all of them: ``linear``
        (one ``matmul`` reads each matrix once for the batch) and
        ``attention`` (appends the keys and values of every token, then each
        query attends to the positions up to its own, as when stepping, in
        one ``attend_batch``). The other ops run token by token, in order.
        """
        if self._closed:
            raise ValueError("the model is closed")
        if not isinstance(cache, GraphCache):
            raise TypeError("cache must come from new_cache()")
        token_ids = list(token_ids)
        if cache.length + len(token_ids) > self.max_context:
            raise ValueError(f"the sequence exceeds max_context ({self.max_context} tokens)")
        for token_id in token_ids:
            self._check_token(token_id)
        size = max(1, PREFILL_BATCH)
        blocks = self._blocks  # as in _step: a concurrent close() fails clearly
        for offset in range(0, len(token_ids), size):
            chunk = token_ids[offset:offset + size]
            start = cache.length
            try:
                contexts = [_Context(start + index, cache) for index in range(len(chunk))]
                xs = [self._embedding(token_id) for token_id in chunk]
                for ops in blocks:
                    envs = [{"x": x} for x in xs]
                    for run in ops:
                        batch = getattr(run, "batch", None)
                        if batch is not None:
                            batch(envs, contexts)
                        else:
                            for env, ctx in zip(envs, contexts):
                                run(env, ctx)
                    xs = [env["x"] for env in envs]
            except BaseException:
                cache._trim(start, self._attention_dims)  # keep the finished chunks only
                raise
            cache.length += len(chunk)
            cache.tokens.extend(chunk)

    def forward(self, token_id, position, cache):
        """Logits (a list of floats) of the token after ``token_id`` at ``position``.

        ``position`` must equal ``cache.length``: tokens are fed in order.
        """
        logits = self._step(token_id, position, cache, True)
        return logits.tolist() if isinstance(logits, array.array) else logits

    # -- generation ------------------------------------------------------

    def encode(self, prompt):
        """Token ids of a raw prompt (control tokens in the text are honoured)."""
        if isinstance(prompt, (list, tuple)):
            ids = list(prompt)
            if not all(type(token) is int for token in ids):
                raise TypeError("a prompt given as a list must hold token ids")
            return ids
        if not isinstance(prompt, str):
            raise TypeError("prompt must be a string or a list of token ids")
        self._need_tokenizer()
        ids = self.tokenizer.encode(prompt)
        if self.add_bos_token and self.bos_token_id is not None:
            ids.insert(0, self.bos_token_id)
        return ids

    def encode_chat(self, messages, *, enable_thinking=True, system=None):
        """Prompt ids of ``messages`` with the chat template; message text never
        becomes control tokens."""
        self._need_tokenizer()
        template = self.chat_template
        if template is None:
            raise ValueError(f"{self.name!r} has no chat template; use generate()")
        if template == "qwen3":
            if isinstance(messages, str):
                messages = [{"role": "user", "content": messages}]
            ids = self.tokenizer.encode_chat(messages, enable_thinking=enable_thinking,
                                             system=system)
        elif template == "chatml":
            ids = _encode_chatml(self.tokenizer, messages, system)
        elif template == "phi3":
            ids = _encode_phi3(self.tokenizer, messages, system)
        elif template == "deepseek":
            ids = _encode_deepseek(self.tokenizer, messages, system, enable_thinking)
        elif template in MISTRAL_TEMPLATES:
            ids = _encode_mistral(self.tokenizer, messages, system, template)
        elif template == "gemma":
            return _encode_gemma(self.tokenizer, messages, system,
                                 self.bos_token_id if self.add_bos_token else None)
        else:
            return _encode_llama3(self.tokenizer, messages, system, self.bos_token_id)
        if self.add_bos_token and self.bos_token_id is not None:
            ids.insert(0, self.bos_token_id)
        return ids

    def _need_tokenizer(self):
        if self.tokenizer is None:
            raise ValueError(f"{self.name!r} has no tokenizer; pass token ids")

    def _options(self, options):
        merged = dict(self.defaults)
        merged.update({key: value for key, value in options.items() if value is not None})
        return merged

    def _pieces(self, prompt_ids, state, *, cache=None, max_tokens=256, temperature=0.8,
                top_k=None, top_p=None, repeat_penalty=None, stop=None, seed=None, **_ignored):
        state["finish_reason"] = "length"
        state["prompt_tokens"] = len(prompt_ids)
        state["completion_tokens"] = 0
        state["cached_tokens"] = 0
        max_tokens = int(max_tokens)
        if max_tokens < 0:
            raise ValueError("max_tokens must not be negative")
        if not prompt_ids:
            raise ValueError("the prompt has no tokens")
        if len(prompt_ids) > self.max_context:
            raise ValueError(f"the prompt has {len(prompt_ids)} tokens; max_context is "
                             f"{self.max_context}")
        if repeat_penalty is not None and not repeat_penalty > 0:
            raise ValueError("repeat_penalty must be positive")
        if cache is not None:
            self._check_cache(cache)
            for token_id in prompt_ids:  # a bad prompt leaves the cache untouched
                self._check_token(token_id)
        stops = [stop] if isinstance(stop, str) else [text for text in (stop or ()) if text]
        holdback = max((len(text) for text in stops), default=1) - 1
        temperature = float(temperature)
        rng = random.Random(seed)
        decoder = (self.tokenizer.stream_decoder() if self.tokenizer is not None else None)
        if max_tokens == 0:
            return
        if cache is None:
            cache = self.new_cache()
            reused = 0
        else:
            # Keep the positions shared with the cached tokens; the last prompt
            # token always runs, since its logits pick the first answer token.
            reused = min(cache.common_prefix(prompt_ids), len(prompt_ids) - 1)
            cache.truncate(reused)
        state["cached_tokens"] = reused
        self._prefill(prompt_ids[reused:-1], cache)
        tokens = list(prompt_ids)
        pending = ""
        for _ in range(max_tokens):
            if len(tokens) >= self.max_context:
                break  # prompt + answer never exceed max_context tokens
            logits = self._step(tokens[-1], cache.length, cache, True)
            for index in self._blocked_ids:
                logits[index] = -math.inf
            if repeat_penalty and repeat_penalty != 1.0:
                # Hugging Face / llama.cpp: shrink the logits of recent tokens.
                for index in set(tokens[-_REPEAT_WINDOW:]):
                    if 0 <= index < len(logits):
                        value = logits[index]
                        logits[index] = (value / repeat_penalty if value > 0
                                         else value * repeat_penalty)
            if temperature <= 0:
                token = self._argmax(logits)
            else:
                token = sample_token(_softmax(logits), rng, temperature=temperature, top_k=top_k,
                                     top_p=top_p)
            if token in self._stop_ids:
                state["finish_reason"] = "stop"
                break
            tokens.append(token)
            state["completion_tokens"] += 1
            if decoder is None:
                continue
            pending += decoder.push(token)
            if stops:
                cut = min((pending.find(text) for text in stops if text in pending), default=-1)
                if cut >= 0:
                    if pending[:cut]:
                        yield pending[:cut]
                    state["finish_reason"] = "stop"
                    return
                if len(pending) > holdback:
                    ready = len(pending) - holdback
                    yield pending[:ready]
                    pending = pending[ready:]
            elif pending:
                yield pending
                pending = ""
        state["tokens"] = tokens
        if decoder is not None:
            pending += decoder.flush()
            if pending:
                yield pending

    def stream(self, prompt, *, cache=None, **options):
        """Yield text pieces continuing ``prompt`` (a string or token ids).

        Options: ``max_tokens`` (tokens), ``temperature`` (0 = greedy),
        ``top_k``, ``top_p``, ``repeat_penalty``, ``stop`` (strings) and
        ``seed``. Defaults come from ``generation`` in ``model.json``.
        Generation ends at an end-of-sequence token, at ``max_tokens``, at
        ``max_context`` or before a ``stop`` string.

        ``cache`` (a :meth:`new_cache` of this model) carries the key/value
        cache from one call to the next: the positions where the prompt
        starts like the cached tokens are reused, the rest is dropped, and the
        prompt and answer stay in it for the next call (all but the last
        answer token, which runs on the next call). The text is the same as
        without it, bit for bit. Use one cache per conversation and never
        from two threads at once.
        """
        return self._pieces(self.encode(prompt), {}, **self._options(options), cache=cache)

    def generate(self, prompt, *, cache=None, **options):
        """The text continuing ``prompt`` (see :meth:`stream` for the options)."""
        return "".join(self.stream(prompt, cache=cache, **options))

    def stream_chat(self, messages, *, enable_thinking=True, system=None, cache=None,
                    **options):
        """Yield the assistant's answer to ``messages`` piece by piece.

        With ``cache`` (see :meth:`stream`), the system prompt and the turns
        already in it are not computed again.
        """
        ids = self.encode_chat(messages, enable_thinking=enable_thinking, system=system)
        return self._pieces(ids, {}, **self._options(options), cache=cache)

    def chat(self, messages, *, cache=None, **options):
        """The assistant's answer to ``messages`` (see :meth:`stream_chat`)."""
        return "".join(self.stream_chat(messages, cache=cache, **options))

    def close(self):
        """Close the weights file and free the matrices and the backend's pools and
        shared memory (idempotent; a backend passed in by the caller stays open).

        The matrices go first, so a memory map they read is unmapped here; one
        still used by a product in another thread goes when that product ends."""
        self._closed = True
        self._blocks = []
        self._head = []
        self._embed_matrix = None
        self.reader.close()
        if self._owns_accel:
            self.accel.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def __repr__(self):
        return (f"<GraphModel {self.name} {self.architecture} {len(self._blocks)} blocks "
                f"vocab={self.vocab_size}>")


class GraphBackend:
    """A :class:`GraphModel` as a :class:`~wsbuilder.llm.LanguageModel` backend.

    ``model`` is a ``GraphModel`` or the path of a ``model.json`` (or its
    directory). ``defaults`` are generation options for calls that do not
    give them. ``usage`` counts real tokens. Chat calls accept
    ``enable_thinking`` and ``system``. A ``cache`` (see
    :meth:`GraphModel.stream`) goes per call, never in ``defaults``.
    """

    name = "wsbuilder-graph"

    def __init__(self, model, **defaults):
        if isinstance(model, (str, bytes)) or hasattr(model, "__fspath__"):
            model = GraphModel.load(model)
        if not isinstance(model, GraphModel):
            raise TypeError("model must be a GraphModel or the path of a model.json")
        if "cache" in defaults:
            # One cache shared by every call (and HTTP thread) would mix them.
            raise ValueError("a GraphCache is per conversation: pass cache= per call")
        self.model = model
        self.defaults = dict(defaults)

    def _options(self, options):
        merged = dict(self.defaults)
        merged.update({key: value for key, value in options.items() if value is not None})
        return self.model._options(merged)

    def _run(self, ids, options, stream):
        state = {}
        pieces = self.model._pieces(ids, state, **options)  # ``cache`` passes through
        if stream:
            return pieces
        text = "".join(pieces)
        usage = {"prompt_tokens": state["prompt_tokens"],
                 "completion_tokens": state["completion_tokens"]}
        usage["total_tokens"] = usage["prompt_tokens"] + usage["completion_tokens"]
        return {"text": text, "finish_reason": state["finish_reason"], "usage": usage}

    def complete(self, prompt, *, stream=False, **options):
        return self._run(self.model.encode(str(prompt)), self._options(options), stream)

    def chat(self, messages, *, stream=False, enable_thinking=None, system=None, **options):
        thinking = self.defaults.get("enable_thinking", True)
        if enable_thinking is not None:
            thinking = enable_thinking
        ids = self.model.encode_chat(messages, enable_thinking=bool(thinking), system=system)
        options = self._options(options)
        options.pop("enable_thinking", None)
        return self._run(ids, options, stream)

    def close(self):
        self.model.close()
