"""Load GGUF files as wsbuilder graph models.

:func:`open_gguf` reads a GGUF file and returns the graph (``model.json``
dict), the tokenizer and a weights reader over the memory-mapped tensors:
:meth:`GraphModel.load` and :func:`wsbuilder.models.import_gguf` run it
that way. :func:`convert_to_graph` writes the same model as ``model.json``,
``weights.ndjson`` and ``tokenizer.json`` (what
:meth:`wsbuilder.models.Model.save` does too).

Each supported architecture is a function that builds the graph JSON from a
few hyperparameters of the GGUF metadata (:data:`ARCHITECTURES`); tensors
keep their GGUF names (``token_embd.weight``, ``blk.{i}.attn_q.weight``...)
and are copied byte for byte when the dtype does not change, every ggml
block type the runtime reads (K-quants included) as it is. Byte-level BPE
and SentencePiece vocabularies
(:class:`~wsbuilder.spm.SentencePieceTokenizer`) are both supported.

Rotary embeddings: the Q and K rows of **llama** GGUF files are permuted so
that they rotate neighbouring pairs ``(2i, 2i + 1)``: those graphs use the
``interleaved`` style. Qwen2/Qwen3 and the others rotate pairs
``(i, i + d/2)`` (style ``neox``).
"""

import array
import json
import math
import os
import re
import struct
import sys
import threading
import uuid

from .graph import GRAPH_FORMAT, GRAPH_FORMAT_VERSION
from .ndjson_model import _BLOCK_DTYPES

__all__ = ["ARCHITECTURES", "convert_to_graph", "open_gguf"]

_TARGET_DTYPES = ("F32", "F16", "BF16")
#: Dtypes the graph runtime reads as they are (:mod:`wsbuilder.ndjson_model`, :mod:`wsbuilder.accel`).
_KEPT_DTYPES = ("F32", "F16", "BF16", *_BLOCK_DTYPES)
#: Tensor name prefixes of the vision parts of multimodal GGUF files
#: (Gemma 3 and others): text generation does not use them.
_VISION_PREFIXES = ("v.", "mm.")
_LITTLE = sys.byteorder == "little"

# -- architectures ---------------------------------------------------------


def _rope_ops(p, layers=None):
    """The rope ops of Q and K; ``p["rope_swa"]`` gives other settings to sliding layers."""
    hd = p["head_dim"]
    rope = {"head_dim": hd, "style": p["rope_style"], "theta": p["theta"]}
    if p.get("rotary_dim") and p["rotary_dim"] != hd:
        rope["rotary_dim"] = p["rotary_dim"]
    if p.get("rope_scaling"):
        rope["scaling"] = p["rope_scaling"]
    if p.get("freq_factors"):
        rope["freq_factors"] = p.get("freq_factors_tensor", "rope_freqs.weight")
    if p.get("mscale", 1.0) != 1.0:
        rope["mscale"] = p["mscale"]
    swa = p.get("rope_swa")
    if swa is None or not p.get("swa_layers"):
        return [{"op": "rope", "in": [name], "out": name, **rope} for name in ("q", "k")]
    sliding = p["swa_layers"]
    full = [index for index in range(p["layers"]) if index not in sliding]
    local = dict(rope, theta=swa["theta"])
    local.pop("scaling", None)
    if swa.get("scaling"):
        local["scaling"] = swa["scaling"]
    ops = []
    for settings, where in ((local, sliding), (rope, full)):
        if where:
            ops += [{"op": "rope", "in": [name], "out": name, "layers": where, **settings}
                    for name in ("q", "k")]
    return ops


def _decoder_graph(p):
    """The graph of a pre-norm decoder with GQA attention, RoPE and a gated MLP.

    ``p`` holds the hyperparameters and the flags of the architecture:
    ``bias`` (Q/K/V biases), ``out_bias`` (output projection bias),
    ``head_norm`` (Q/K RMSNorm per head), ``qkv_fused``/``ffn_fused`` (one
    matrix for Q/K/V or gate/up, split after the product), ``act`` (``silu``
    or ``gelu_tanh``), ``post_norms`` (Gemma 2/3 norms after attention and
    MLP), ``embed_scale``, ``attn_scale``, ``attn_softcap``,
    ``final_softcap``, ``rope_style``, ``freq_factors``, ``rope_scaling``,
    ``mscale``, ``sliding_window`` (all layers, or only ``swa_layers``),
    ``rope_swa`` (theta and scaling of the sliding layers) and ``tied``.
    """
    eps, hd = p["eps"], p["head_dim"]
    q_size, kv_size = p["heads"] * hd, p["kv_heads"] * hd
    ops = [{"op": "rms_norm", "in": ["x"], "out": "h", "weight": "blk.{i}.attn_norm.weight",
            "eps": eps}]
    if p.get("qkv_fused"):
        ops += [{"op": "linear", "in": ["h"], "out": "qkv", "weight": "blk.{i}.attn_qkv.weight"},
                {"op": "split", "in": ["qkv"], "out": ["q", "k", "v"],
                 "sizes": [q_size, kv_size, kv_size]}]
    else:
        for name in ("q", "k", "v"):
            op = {"op": "linear", "in": ["h"], "out": name,
                  "weight": f"blk.{{i}}.attn_{name}.weight"}
            if p.get("bias"):
                op["bias"] = f"blk.{{i}}.attn_{name}.bias"
            ops.append(op)
    if p.get("head_norm"):
        for name in ("q", "k"):
            ops.append({"op": "head_rms_norm", "in": [name], "out": name, "head_dim": hd,
                        "weight": f"blk.{{i}}.attn_{name}_norm.weight", "eps": eps})
    ops += _rope_ops(p)
    attention = {"op": "attention", "in": ["q", "k", "v"], "out": "a", "heads": p["heads"],
                 "kv_heads": p["kv_heads"], "head_dim": hd}
    if p.get("attn_scale") is not None:
        attention["scale"] = p["attn_scale"]
    if p.get("attn_softcap"):
        attention["logit_softcap"] = p["attn_softcap"]
    if p.get("sliding_window") and p.get("swa_layers") is None:
        attention["sliding_window"] = p["sliding_window"]
    if p.get("sliding_window") and p.get("swa_layers"):
        sliding = p["swa_layers"]
        full = [index for index in range(p["layers"]) if index not in sliding]
        ops.append(dict(attention, sliding_window=p["sliding_window"], layers=sliding))
        if full:
            ops.append(dict(attention, layers=full))
    else:
        ops.append(attention)
    ops.append(dict({"op": "linear", "in": ["a"], "out": "a",
                     "weight": "blk.{i}.attn_output.weight"},
                    **({"bias": "blk.{i}.attn_output.bias"} if p.get("out_bias") else {})))
    if p.get("post_norms"):
        ops.append({"op": "rms_norm", "in": ["a"], "out": "a",
                    "weight": "blk.{i}.post_attention_norm.weight", "eps": eps})
    ops += [
        {"op": "add", "in": ["x", "a"], "out": "x"},
        {"op": "rms_norm", "in": ["x"], "out": "h", "weight": "blk.{i}.ffn_norm.weight",
         "eps": eps},
    ]
    ops += _ffn_ops(p)
    if p.get("post_norms"):
        ops.append({"op": "rms_norm", "in": ["m"], "out": "m",
                    "weight": "blk.{i}.post_ffw_norm.weight", "eps": eps})
    ops.append({"op": "add", "in": ["x", "m"], "out": "x"})
    head = [
        {"op": "rms_norm", "in": ["x"], "out": "x", "weight": "output_norm.weight", "eps": eps},
        {"op": "linear", "in": ["x"], "out": "logits",
         "weight": "token_embd.weight" if p["tied"] else "output.weight"},
    ]
    if p.get("final_softcap"):
        head.append({"op": "softcap", "in": ["logits"], "out": "logits",
                     "cap": p["final_softcap"]})
    embed = {"weight": "token_embd.weight"}
    if p.get("embed_scale"):
        embed["scale"] = p["embed_scale"]
    return {"embed": embed,
            "blocks": {"count": p["layers"], "ops": ops},
            "head": {"ops": head}}


def _ffn_ops(p):
    """The MLP of a block: ``h`` -> ``m``; a mixture of experts when ``p["moe"]`` is set.

    ``p["moe"]["dense_layers"]`` keep a plain MLP (DeepSeek's first layers).
    """
    if p.get("ffn_fused"):
        dense = [{"op": "linear", "in": ["h"], "out": "gu", "weight": "blk.{i}.ffn_up.weight"},
                 {"op": "split", "in": ["gu"], "out": ["g", "u"],
                  "sizes": [p["inter"], p["inter"]]}]
    else:
        dense = [{"op": "linear", "in": ["h"], "out": "g", "weight": "blk.{i}.ffn_gate.weight"},
                 {"op": "linear", "in": ["h"], "out": "u", "weight": "blk.{i}.ffn_up.weight"}]
    dense += [
        {"op": p.get("act", "silu"), "in": ["g"], "out": "g"},
        {"op": "mul", "in": ["g", "u"], "out": "g"},
        {"op": "linear", "in": ["g"], "out": "m", "weight": "blk.{i}.ffn_down.weight"},
    ]
    moe = p.get("moe")
    if not moe:
        return dense
    op = {"op": "moe", "in": ["h"], "out": "m", "router": "blk.{i}.ffn_gate_inp.weight",
          "experts": moe["experts"], "top_k": moe["top_k"],
          "norm_topk": moe["norm_topk"]}
    for key in ("gate", "up", "down"):
        # Stacked experts are split per expert; old GGUF files (early Mixtral)
        # already hold one ffn_gate.E tensor per expert.
        op[key] = (f"blk.{{i}}.ffn_{key}.{{e}}.weight" if moe.get("per_expert")
                   else f"blk.{{i}}.ffn_{key}_exps.{{e}}.weight")
    if moe.get("gating", "softmax") != "softmax":
        op["gating"] = moe["gating"]
    if moe.get("scale", 1.0) != 1.0:
        op["weights_scale"] = moe["scale"]
    if moe.get("router_bias"):
        op["router_bias"] = "blk.{i}.exp_probs_b.bias"
    if moe.get("shared"):
        op.update(shared_gate="blk.{i}.ffn_gate_shexp.weight",
                  shared_up="blk.{i}.ffn_up_shexp.weight",
                  shared_down="blk.{i}.ffn_down_shexp.weight")
    if moe.get("shared_gate_inp"):
        op["shared_gate_inp"] = "blk.{i}.ffn_gate_inp_shexp.weight"
    dense_layers = moe.get("dense_layers") or []
    if not dense_layers:
        return [op]
    sparse = [index for index in range(p["layers"]) if index not in dense_layers]
    return ([dict(item, layers=dense_layers) for item in dense]
            + ([dict(op, layers=sparse)] if sparse else []))


def _llama(p):
    """Llama 2/3 and Mistral: no biases, interleaved RoPE in GGUF files."""
    return _decoder_graph(p)


def _qwen2(p):
    """Qwen2/Qwen2.5 (and Qwen2-MoE): biases on Q, K and V unless a GGUF file has none."""
    return _decoder_graph(dict(p, bias=p.get("bias", True)))


def _qwen3(p):
    """Qwen3: RMSNorm of each Q and K head before RoPE, no biases."""
    return _decoder_graph(dict(p, bias=False, head_norm=True))


def _gemma(p):
    """Gemma 1/2/3: GELU (tanh) MLP, embeddings scaled by sqrt(hidden), tied head.

    GGUF converters store Gemma's RMSNorm weights with the +1 already added.
    Gemma 2 and 3 add norms after attention and MLP; Gemma 2 caps the
    attention and final logits; Gemma 3 normalizes Q and K per head and gives
    its sliding layers their own RoPE base.
    """
    return _decoder_graph(dict(p, act="gelu_tanh"))


def _phi3(p):
    """Phi-3: fused Q/K/V and gate/up matrices, NEOX RoPE (LongRoPE factors)."""
    return _decoder_graph(p)


#: architecture -> (graph builder, chat template, RoPE style in GGUF files)
ARCHITECTURES = {
    "llama": (_llama, None, "interleaved"),
    "mistral": (_llama, None, "interleaved"),
    "qwen2": (_qwen2, "chatml", "neox"),
    "qwen3": (_qwen3, "qwen3", "neox"),
    "gemma": (_gemma, "gemma", "neox"),
    "gemma2": (_gemma, "gemma", "neox"),
    "gemma3": (_gemma, "gemma", "neox"),
    "phi3": (_phi3, "phi3", "neox"),
    "qwen2moe": (_qwen2, "chatml", "neox"),
    "qwen3moe": (_qwen3, "qwen3", "neox"),
}
#: Whether the router weights of the chosen experts are renormalised, as
#: llama.cpp hard-codes it per architecture (``expert_weights_norm`` overrides).
_MOE_NORM_TOPK = {"qwen2moe": False}


def _unsupported(architecture):
    return NotImplementedError(
        f"architecture {architecture!r} cannot be converted yet; supported: "
        f"{', '.join(sorted(ARCHITECTURES))}"
    )


# -- hyperparameters -------------------------------------------------------


def _positive_int(value, what):
    if type(value) is not int or value < 1:
        raise ValueError(f"{what} must be a positive integer, not {value!r}")
    return value


def _positive_float(value, what):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not value > 0:
        raise ValueError(f"{what} must be a positive number, not {value!r}")
    return float(value)


def _yarn_scaling(factor, original, *, beta_fast=32.0, beta_slow=1.0, ext_factor=1.0):
    """The graph's ``yarn`` rope scaling (llama.cpp ``rope_yarn``)."""
    scaling = {"type": "yarn", "factor": _positive_float(factor, "rope_scaling.factor"),
               "original_context": _positive_int(original, "rope_scaling.original_context")}
    for key, value in (("beta_fast", beta_fast), ("beta_slow", beta_slow)):
        if value != (32.0 if key == "beta_fast" else 1.0):
            scaling[key] = _positive_float(value, f"rope_scaling.{key}")
    if ext_factor != 1.0:
        scaling["ext_factor"] = float(ext_factor)
    return scaling


def _swa_layers(pattern, layers, default_period):
    """Sliding layers of a GGUF ``attention.sliding_window_pattern`` (period or flags)."""
    if isinstance(pattern, list):
        if len(pattern) != layers or not all(isinstance(flag, bool) for flag in pattern):
            raise ValueError("attention.sliding_window_pattern must give one flag per layer")
        return [index for index, flag in enumerate(pattern) if flag]
    period = default_period if pattern is None else _positive_int(
        pattern, "attention.sliding_window_pattern")
    # llama.cpp set_swa_pattern: layer i slides when i % period < period - 1.
    return [index for index in range(layers) if index % period < period - 1]


def _gguf_params(metadata, reader):
    architecture = metadata.get("general.architecture")
    if architecture not in ARCHITECTURES:
        raise _unsupported(architecture)

    def key(name, default=None):
        value = metadata.get(f"{architecture}.{name}", default)
        if value is None:
            raise ValueError(f"GGUF metadata needs {architecture}.{name}")
        return value

    def optional(name):
        return metadata.get(f"{architecture}.{name}")

    hidden = _positive_int(key("embedding_length"), "embedding_length")
    heads = _positive_int(key("attention.head_count"), "attention.head_count")
    head_dim = _positive_int(key("attention.key_length", hidden // heads),
                             "attention.key_length")
    layers = _positive_int(key("block_count"), "block_count")
    theta = optional("rope.freq_base") or optional("rope.global.freq_base") or 10000.0
    p = {
        "architecture": architecture,
        "hidden": hidden,
        "layers": layers,
        "heads": heads,
        "kv_heads": _positive_int(key("attention.head_count_kv", heads),
                                  "attention.head_count_kv"),
        "head_dim": head_dim,
        "rotary_dim": _positive_int(key("rope.dimension_count", head_dim),
                                    "rope.dimension_count"),
        "eps": _positive_float(key("attention.layer_norm_rms_epsilon", 1e-6),
                               "attention.layer_norm_rms_epsilon"),
        "theta": _positive_float(theta, "rope.freq_base"),
        "tied": "output.weight" not in reader,
        "context": metadata.get(f"{architecture}.context_length"),
        "rope_style": ARCHITECTURES[architecture][2],
        "bias": "blk.0.attn_q.bias" in reader,
        "out_bias": "blk.0.attn_output.bias" in reader,
        "freq_factors": "rope_freqs.weight" in reader,
    }
    kind = optional("rope.scaling.type")
    if kind == "linear":
        p["rope_scaling"] = {"type": "linear", "factor": _positive_float(
            key("rope.scaling.factor"), "rope.scaling.factor")}
    elif kind == "yarn":
        p["rope_scaling"] = _yarn_scaling(
            key("rope.scaling.factor"),
            optional("rope.scaling.original_context_length") or p["context"],
            beta_fast=optional("rope.scaling.yarn_beta_fast") or 32.0,
            beta_slow=optional("rope.scaling.yarn_beta_slow") or 1.0,
            ext_factor=(1.0 if optional("rope.scaling.yarn_ext_factor") is None
                        else optional("rope.scaling.yarn_ext_factor")))
        attn_factor = optional("rope.scaling.yarn_attn_factor")
        if attn_factor is not None and attn_factor != 1.0:
            p["rope_scaling"]["attn_factor"] = _positive_float(
                attn_factor, "rope.scaling.yarn_attn_factor")
    elif kind == "longrope":
        pass  # Phi-3: per-frequency factors in rope_factors_*.weight (below)
    elif kind not in (None, "none"):
        raise NotImplementedError(f"RoPE scaling {kind!r} is not supported")
    window = optional("attention.sliding_window")
    if window and architecture not in ("phi3",):
        p["sliding_window"] = _positive_int(window, "attention.sliding_window")
    _moe_params(p, architecture, optional, reader)
    if architecture.startswith("gemma"):
        _gemma_params(p, architecture, optional, reader)
    elif architecture == "phi3":
        _phi3_params(p, metadata, optional, reader)
    return p


def _moe_params(p, architecture, optional, reader):
    """Mixture-of-experts settings (Qwen2/3-MoE, Mixtral as ``llama``), from the GGUF metadata.

    A block is sparse when it has a router (``ffn_gate_inp``); the others keep
    a plain MLP. Experts are stacked in 3-D ``ffn_*_exps`` tensors, which the
    conversion splits into one matrix per expert.
    """
    sparse = [index for index in range(p["layers"])
              if f"blk.{index}.ffn_gate_inp.weight" in reader]
    if not sparse:
        return
    experts = _positive_int(optional("expert_count"), "expert_count")
    top_k = _positive_int(optional("expert_used_count"), "expert_used_count")
    if top_k > experts:
        raise ValueError("expert_used_count is larger than expert_count")
    norm = optional("expert_weights_norm")
    gating = optional("expert_gating_func")
    p["moe"] = {
        "experts": experts,
        "top_k": top_k,
        "norm_topk": _MOE_NORM_TOPK.get(architecture, True) if norm is None else bool(norm),
        # llama.cpp's LLAMA_EXPERT_GATING_FUNC_TYPE: 1 softmax, 2 sigmoid.
        "gating": "sigmoid" if gating == 2 else "softmax",
        "scale": float(optional("expert_weights_scale") or 1.0),
        "router_bias": f"blk.{sparse[0]}.exp_probs_b.bias" in reader,
        "shared": f"blk.{sparse[0]}.ffn_gate_shexp.weight" in reader,
        "shared_gate_inp": f"blk.{sparse[0]}.ffn_gate_inp_shexp.weight" in reader,
        "dense_layers": [index for index in range(p["layers"]) if index not in sparse],
        "per_expert": (f"blk.{sparse[0]}.ffn_gate_exps.weight" not in reader
                       and f"blk.{sparse[0]}.ffn_gate.0.weight" in reader),
    }
    if gating not in (None, 1, 2):
        raise NotImplementedError(f"expert gating function {gating!r} is not supported")


def _gemma_params(p, architecture, optional, reader):
    """Gemma specifics, as llama.cpp's gemma/gemma2/gemma3 graphs compute them."""
    p["embed_scale"] = math.sqrt(p["hidden"])
    # llama.cpp's f_attention_scale: the 27B models scale by hidden / heads.
    big = (architecture, p["layers"]) in (("gemma2", 46), ("gemma3", 62))
    p["attn_scale"] = 1.0 / math.sqrt(p["hidden"] // p["heads"] if big else p["head_dim"])
    if architecture == "gemma":
        p.pop("sliding_window", None)
        return
    p["post_norms"] = True
    if architecture == "gemma2":
        p["attn_softcap"] = optional("attn_logit_softcapping")
        p["final_softcap"] = optional("final_logit_softcapping")
        if p.get("sliding_window"):
            p["swa_layers"] = _swa_layers(optional("attention.sliding_window_pattern"),
                                          p["layers"], 2)
        return
    p["head_norm"] = True
    p["final_softcap"] = optional("final_logit_softcapping")
    if p.get("sliding_window"):
        p["swa_layers"] = _swa_layers(optional("attention.sliding_window_pattern"),
                                      p["layers"], 6)
        theta = (optional("rope.freq_base_swa") or optional("rope.local.freq_base")
                 or 10000.0)
        p["rope_swa"] = {"theta": _positive_float(theta, "rope.freq_base_swa")}


def _phi3_params(p, metadata, optional, reader):
    p["qkv_fused"] = "blk.0.attn_qkv.weight" in reader
    p["ffn_fused"] = "blk.0.ffn_gate.weight" not in reader
    if p["ffn_fused"]:
        p["inter"] = reader.tensor("blk.0.ffn_up.weight").shape[0] // 2
    # LongRoPE: llama.cpp uses the short factors up to the original context.
    if "rope_factors_short.weight" in reader:
        p["freq_factors"] = True
        p["freq_factors_tensor"] = "rope_factors_short.weight"
        p["ignored_tensors"] = ["rope_factors_long.weight"]
    attn_factor = optional("rope.scaling.attn_factor")
    if attn_factor is not None and attn_factor != 1.0:
        p["mscale"] = _positive_float(attn_factor, "rope.scaling.attn_factor")


# -- tensors ---------------------------------------------------------------


def _graph_tensors(graph, limit=None):
    """Every tensor name the graph uses, with ``{i}`` (block) and ``{e}`` (expert) expanded.

    ``limit`` caps the references expanded (``ValueError`` past it), so a
    bogus graph cannot make this loop for ever.
    """
    from .graph import MAX_EXPERTS, MOE_EXPERT_KEYS, OP_TENSOR_KEYS

    names = {graph["embed"]["weight"]: None}
    expanded = 0

    def add(name):
        nonlocal expanded
        expanded += 1
        if limit is not None and expanded > limit:
            raise ValueError("the graph references more tensors than the weights hold")
        names[name] = None

    for block in range(graph["blocks"]["count"]):
        for op in graph["blocks"]["ops"]:
            if "layers" in op and block not in op["layers"]:
                continue
            for key in OP_TENSOR_KEYS:
                if op.get(key):
                    add(op[key].replace("{i}", str(block)))
            if op.get("op") == "moe":
                experts = op.get("experts")
                if type(experts) is not int or not 0 < experts <= MAX_EXPERTS:
                    raise ValueError(f"moe experts must be an integer from 1 to {MAX_EXPERTS}")
                for expert in range(experts):
                    for key in MOE_EXPERT_KEYS:
                        add(op[key].replace("{i}", str(block)).replace("{e}", str(expert)))
    for op in graph["head"]["ops"]:
        for key in OP_TENSOR_KEYS:
            if op.get(key):
                add(op[key])
    return list(names)


def _float_bytes(values, dtype):
    """Little-endian ``dtype`` bytes of an ``array("f")`` (or a list of floats)."""
    if dtype == "F32":
        data = array.array("f", values)
        if not _LITTLE:
            data.byteswap()
        return data.tobytes()
    if dtype == "F16":
        out = bytearray()
        for start in range(0, len(values), 1 << 16):
            chunk = values[start:start + (1 << 16)]
            try:
                out += struct.pack(f"<{len(chunk)}e", *chunk)
            except (OverflowError, struct.error):
                out += b"".join(_f16(value) for value in chunk)
        return bytes(out)
    bits = array.array("I")
    bits.frombytes(_float_bytes(values, "F32"))
    if not _LITTLE:
        bits.byteswap()
    # bfloat16 = the float32 rounded to nearest even on its high 16 bits (NaN kept).
    half = array.array("H", (
        (value >> 16) | 0x40 if (value & 0x7F800000) == 0x7F800000 and value & 0x7FFFFF
        else ((value + 0x7FFF + ((value >> 16) & 1)) >> 16) & 0xFFFF
        for value in bits
    ))
    if not _LITTLE:
        half.byteswap()
    return half.tobytes()


def _f16(value):
    try:
        return struct.pack("<e", value)
    except (OverflowError, struct.error):
        return struct.pack("<e", math.copysign(math.inf, value))


class _Source:
    """A tensor of the source model, renamed and converted on demand."""

    def __init__(self, tensor, dtype, shape):
        self.tensor = tensor
        self.dtype = dtype
        self.shape = shape

    def __call__(self):
        if self.dtype == self.tensor.dtype:
            with self.tensor.raw() as view:
                return bytes(view)
        return _float_bytes(self.tensor.to_array(), self.dtype)


class _ExpertSource:
    """One expert of a stacked ``[experts, rows, cols]`` tensor, as a 2-D matrix."""

    def __init__(self, tensor, index, dtype):
        self.tensor = tensor
        self.index = index
        self.dtype = dtype
        experts = tensor.shape[0]
        self.shape = tuple(tensor.shape[1:])
        self.nbytes = tensor.nbytes // experts
        if self.nbytes * experts != tensor.nbytes:
            raise ValueError(f"the experts of {tensor.name!r} do not split evenly")

    def __call__(self):
        from .weights import _convert

        start = self.index * self.nbytes
        with self.tensor.raw() as view:
            part = view[start:start + self.nbytes]
            try:
                if self.dtype == self.tensor.dtype:
                    return bytes(part)
                count = self.shape[0] * self.shape[1]
                return _float_bytes(_convert(self.tensor.dtype, part, count), self.dtype)
            finally:
                part.release()


#: ``blk.N.ffn_gate_exps.E.weight``: expert E of the stacked ``blk.N.ffn_gate_exps.weight``.
_EXPERT_NAME = re.compile(r"(blk\.[0-9]+\.ffn_(?:gate|up|down)_exps)\.([0-9]+)\.weight")


def _target_dtype(tensor, dtype):
    if len(tensor.shape) < 2:
        return "F32"  # norms and biases are tiny: keep them exact
    if dtype is not None:
        return dtype
    return tensor.dtype if tensor.dtype in _KEPT_DTYPES else "F32"


# -- sources ---------------------------------------------------------------


def _ids(value):
    if value is None:
        return []
    values = value if isinstance(value, list) else [value]
    return [item for item in values if type(item) is int and item >= 0]


def _gguf_tokenizer(metadata):
    """``(tokenizer, graph tokenizer type)`` of GGUF metadata."""
    from .bpe import BPETokenizer
    from .spm import SentencePieceTokenizer

    model = metadata.get("tokenizer.ggml.model")
    if model == "llama":
        return SentencePieceTokenizer.from_gguf_metadata(metadata), "sentencepiece"
    if model == "gpt2":
        return BPETokenizer.from_gguf_metadata(metadata), "bpe"
    raise NotImplementedError(f"GGUF tokenizer model {model!r} is not supported; supported: "
                              "'gpt2' (byte-level BPE) and 'llama' (SentencePiece)")


def _from_gguf(source):
    from .weights import GGUFReader

    reader = GGUFReader(source)
    try:
        params = _gguf_params(reader.metadata, reader)
        tokenizer, kind = _gguf_tokenizer(reader.metadata)
    except BaseException:
        reader.close()
        raise
    metadata = reader.metadata
    eos = _ids(tokenizer.eos_token_id) + _ids(metadata.get("tokenizer.ggml.eot_token_id"))
    tensors = {name: name for name in reader.names() if not name.startswith(_VISION_PREFIXES)}
    return {
        "params": params, "reader": reader, "tensors": tensors, "tokenizer_type": kind,
        "tokenizer": tokenizer, "tokenizer_json": tokenizer.to_json(), "eos": eos,
        "add_bos": tokenizer.add_bos_token and tokenizer.bos_token_id is not None,
        "generation": {}, "name": reader.name or os.path.splitext(os.path.basename(source))[0],
        "chat_jinja": metadata.get("tokenizer.chat_template"),
    }


_TEMPLATE_TOKENS = {"qwen3": "<|im_start|>", "chatml": "<|im_start|>",
                    "gemma": "<start_of_turn>", "phi3": "<|assistant|>"}


def _mistral_template(tokenizer, jinja):
    """The Mistral chat format of a llama-architecture vocabulary, or None (llama.cpp's rules)."""
    tekken = getattr(tokenizer, "_pretokenizer_name", None) == "tekken"
    if tokenizer.token_to_id("[SYSTEM_PROMPT]") is not None:
        return "mistral-v7-tekken" if tekken else "mistral-v7"
    if tekken:
        return "mistral-v3-tekken"
    if tokenizer.token_to_id("[INST]") is not None:
        return "mistral-v3"
    # Mistral 7B v0.1/v0.2: [INST] is plain text, known from the GGUF's Jinja
    # template (Llama 2 uses [INST] too, with <<SYS>>: not this format).
    if isinstance(jinja, str) and "[INST]" in jinja and "<<SYS>>" not in jinja:
        return "mistral-v1"
    return None


def _chat_template(architecture, tokenizer, jinja=None):
    from .graph import DEEPSEEK_ASSISTANT, DEEPSEEK_USER

    # DeepSeek-R1 distilled into Qwen2.5, Qwen3 or Llama keeps the base
    # architecture but speaks DeepSeek's template (no <|im_start|>).
    if (tokenizer.token_to_id(DEEPSEEK_USER) is not None
            and tokenizer.token_to_id(DEEPSEEK_ASSISTANT) is not None):
        return "deepseek"
    template = ARCHITECTURES[architecture][1]
    if template is None and tokenizer.token_to_id("<|start_header_id|>") is not None:
        template = "llama3"
    if template is None and architecture in ("llama", "mistral"):
        template = _mistral_template(tokenizer, jinja)
    needed = _TEMPLATE_TOKENS.get(template)
    if needed is not None and tokenizer.token_to_id(needed) is None:
        template = None
    return template


def _write_json(path, data):
    temporary = f"{path}.tmp-{uuid.uuid4().hex}"
    try:
        with open(temporary, "w", encoding="utf-8", newline="\n") as handle:
            json.dump(data, handle, ensure_ascii=False, indent=1)
            handle.write("\n")
        os.replace(temporary, path)
    except BaseException:
        if os.path.exists(temporary):
            os.unlink(temporary)
        raise


def _plan(loaded):
    """``(graph, used tensor names, {expert name: (stacked name, index)})`` of a source.

    A source tensor the graph does not use means a feature it lacks: refuse
    instead of computing wrong logits.
    """
    params = loaded["params"]
    architecture = params["architecture"]
    graph = ARCHITECTURES[architecture][0](params)
    used = _graph_tensors(graph)
    ignored = set(used) | ({"output.weight"} if params["tied"] else set())
    ignored |= set(params.get("ignored_tensors", ()))
    experts = {}
    for tensor_name in used:
        match = _EXPERT_NAME.fullmatch(tensor_name)
        if match is not None:
            experts[tensor_name] = (f"{match.group(1)}.weight", int(match.group(2)))
            ignored.add(f"{match.group(1)}.weight")
    unused = sorted(set(loaded["tensors"]) - ignored)
    if unused:
        raise NotImplementedError(
            f"the {architecture} graph does not use {', '.join(unused[:5])}"
            f"{' ...' if len(unused) > 5 else ''}; this model variant is not supported"
        )
    return graph, used, experts


def _stacked(loaded, experts, tensor_name):
    """The stacked 3-D tensor and the index of the expert ``tensor_name``."""
    stacked, index = experts[tensor_name]
    source_name = loaded["tensors"].get(stacked)
    if source_name is None:
        raise ValueError(f"the source model has no tensor {stacked!r}")
    tensor = loaded["reader"].tensor(source_name)
    if len(tensor.shape) != 3 or index >= tensor.shape[0]:
        raise ValueError(f"{stacked!r} has shape {list(tensor.shape)}, expected "
                         f"[experts, rows, cols] with more than {index} experts")
    return tensor, index


def _spec(loaded, graph, name):
    params = loaded["params"]
    architecture = params["architecture"]
    tokenizer = loaded["tokenizer"]
    embed = loaded["reader"].tensor(loaded["tensors"]["token_embd.weight"])
    config = {
        "vocab_size": embed.shape[0],
        "hidden_size": params["hidden"],
        "num_layers": params["layers"],
        "context_length": params.get("context") or None,
        "bos_token_id": tokenizer.bos_token_id,
        "add_bos_token": bool(loaded["add_bos"]),
        "eos_token_ids": list(dict.fromkeys(loaded["eos"])),
    }
    return {
        "format": GRAPH_FORMAT,
        "version": GRAPH_FORMAT_VERSION,
        "name": name,
        "architecture": architecture,
        "weights": "weights.ndjson",
        "tokenizer": {"type": loaded["tokenizer_type"], "file": "tokenizer.json"},
        "chat_template": _chat_template(architecture, tokenizer, loaded.get("chat_jinja")),
        "config": config,
        "generation": loaded["generation"],
        "graph": graph,
    }


def convert_to_graph(source, out_dir, *, dtype=None, name=None):
    """Convert a model to ``out_dir/model.json`` (plus weights and tokenizer); returns its path.

    ``source`` is a GGUF file of a supported architecture
    (:data:`ARCHITECTURES`; others raise ``NotImplementedError``). A GGUF
    file does not need converting to run: :meth:`GraphModel.load` opens it
    directly (:func:`open_gguf`).
    ``dtype`` (``"F32"``, ``"F16"`` or ``"BF16"``) converts the matrices; by
    default they keep their dtype when the runtime can read it (F32, F16,
    BF16, the ggml blocks Q4_0, Q4_1, Q5_0, Q5_1, Q8_0 and the K-quants Q2_K
    to Q6_K) and become F32 otherwise (Q8_K does; IQ and other types raise
    ``NotImplementedError``). Norm and bias vectors are always F32. Tensors
    are copied one at a time.

    Mixture-of-experts GGUF files (Qwen2-MoE, Qwen3-MoE, Mixtral) keep their
    experts quantized, one matrix per expert, run by the graph's ``moe`` op.
    """
    from .ndjson_model import ModelWriter

    if dtype is not None and dtype not in _TARGET_DTYPES:
        raise ValueError(f"dtype must be None or one of {_TARGET_DTYPES}")
    source = os.fspath(source)
    if os.path.isdir(source):
        raise ValueError(f"{source!r} is a directory; give a .gguf file")
    loaded = _from_gguf(source)
    reader = loaded["reader"]
    try:
        params = loaded["params"]
        graph, used, experts = _plan(loaded)
        writer = ModelWriter(architecture=params["architecture"], name=name or loaded["name"])
        for tensor_name in used:
            if tensor_name in experts:
                tensor, index = _stacked(loaded, experts, tensor_name)
                target = dtype or (tensor.dtype if tensor.dtype in _KEPT_DTYPES else "F32")
                part = _ExpertSource(tensor, index, target)
                writer.add_tensor_bytes(tensor_name, part, shape=part.shape, dtype=target)
                continue
            source_name = loaded["tensors"].get(tensor_name)
            if source_name is None:
                raise ValueError(f"the source model has no tensor for {tensor_name!r}")
            tensor = reader.tensor(source_name)
            target = _target_dtype(tensor, dtype)
            writer.add_tensor_bytes(tensor_name, _Source(tensor, target, tensor.shape),
                                    shape=tensor.shape, dtype=target)
        spec = _spec(loaded, graph, writer.name)
        os.makedirs(out_dir, exist_ok=True)
        writer.write(os.path.join(out_dir, "weights.ndjson"))
        _write_json(os.path.join(out_dir, "tokenizer.json"), loaded["tokenizer_json"])
        model_path = os.path.join(out_dir, "model.json")
        _write_json(model_path, spec)
        return model_path
    finally:
        reader.close()


# -- running a GGUF file directly --------------------------------------------

#: Raw bytes per chunk when a matrix is copied out of the mapped file.
_CHUNK_BYTES = 1 << 20


class _MappedTensor:
    """A GGUF tensor (or one expert of a stacked tensor) as the graph engine reads it.

    Same reading interface as :class:`~wsbuilder.ndjson_model.ModelTensor`
    (``to_array``, ``row_array``, ``row_arrays``, ``raw_chunks``), straight
    from the memory-mapped file: nothing is converted or written.
    ``raw_views`` gives the bytes in place, for the native backend.
    """

    encoding = "raw"
    row_reads = True

    def __init__(self, name, tensor, offset=0, shape=None):
        self.name = name
        self.dtype = tensor.dtype
        self.shape = tuple(shape or tensor.shape)
        self._tensor = tensor
        self._offset = offset
        rows = self.shape[0] if self.shape else 1
        if len(self.shape) <= 1:
            self.nbytes = tensor.nbytes
        else:
            experts = tensor.shape[0] if shape is not None else 1
            self.nbytes = tensor.nbytes // experts
        self._row_bytes = self.nbytes // rows if len(self.shape) == 2 else self.nbytes

    def _bytes(self, start, end):
        with self._tensor.raw() as view:
            return bytes(view[self._offset + start:self._offset + end])

    def _count(self, rows=None):
        count = 1
        for dim in self.shape[1:] if rows is not None else self.shape:
            count *= dim
        return count * (rows or 1)

    def raw(self):
        """The little-endian tensor bytes, as in the GGUF file."""
        return self._bytes(0, self.nbytes)

    def to_array(self):
        from .weights import _convert

        return _convert(self.dtype, memoryview(self.raw()), self._count())

    def _check_2d(self):
        if len(self.shape) != 2:
            raise ValueError(f"{self.name!r} has shape {list(self.shape)}, not 2-D")

    def row_array(self, index):
        from .weights import _convert

        self._check_2d()
        if not 0 <= index < self.shape[0]:
            raise IndexError(f"row {index} is out of range")
        start = index * self._row_bytes
        return _convert(self.dtype, memoryview(self._bytes(start, start + self._row_bytes)),
                        self.shape[1])

    def row_arrays(self):
        from .weights import _convert

        self._check_2d()
        rows, width = self.shape
        step = max(1, _CHUNK_BYTES // max(1, self._row_bytes))
        for first in range(0, rows, step):
            count = min(rows, first + step) - first
            flat = _convert(self.dtype, memoryview(self._bytes(
                first * self._row_bytes, (first + count) * self._row_bytes)), count * width)
            for row in range(count):
                yield flat[row * width:(row + 1) * width]

    def raw_views(self):
        """The bytes as one read-only view of the mapped file, without a copy.

        The view keeps the map open until it is released (the native backend
        multiplies straight from it); the reader's ``close`` then leaves the
        map to go with the last view.
        """
        self._check_2d()
        with self._tensor.raw() as view:
            return [view[self._offset:self._offset + self.nbytes]]

    def raw_chunks(self):
        self._check_2d()
        step = max(1, _CHUNK_BYTES // max(1, self._row_bytes)) * self._row_bytes
        for start in range(0, self.nbytes, step):
            yield self._bytes(start, min(self.nbytes, start + step))


class _GGUFWeights:
    """The tensors of a GGUF file under the graph's names (the reader of a GraphModel)."""

    def __init__(self, loaded, used, experts):
        self._reader = loaded["reader"]
        self._tensors = {}
        self._prefetcher = None
        self._stop = threading.Event()
        for name in used:
            if name in experts:
                tensor, index = _stacked(loaded, experts, name)
                size = tensor.nbytes // tensor.shape[0]
                self._tensors[name] = _MappedTensor(name, tensor, index * size,
                                                    tensor.shape[1:])
            elif name in loaded["tensors"]:
                self._tensors[name] = _MappedTensor(
                    name, self._reader.tensor(loaded["tensors"][name]))
        self.parameter_count = sum(t._count() for t in self._tensors.values())

    def __contains__(self, name):
        return name in self._tensors

    def tensor(self, name):
        return self._tensors[name]

    def names(self):
        return list(self._tensors)

    def prefetch(self):
        """Read the tensor bytes into the page cache in a background thread.

        The native backend multiplies straight from the mapped file, so the
        first products would otherwise fault every page in, from many threads
        and out of order; one sequential read is much faster from a cold disk
        (and nearly free when the file is cached: the bytes go to
        ``/dev/null`` with ``sendfile`` where it exists, without a copy). A
        hint only: skipped when the tensors take more than
        :data:`PREFETCH_MAX_MEMORY_FRACTION` of the physical memory, stopped
        by :meth:`close`, and any error just ends it. Returns the thread, or
        ``None`` when skipped.
        """
        if self._prefetcher is not None or self._reader.closed:
            return self._prefetcher
        start, end = self._reader.data_offset, self._reader.file_size
        memory = _physical_memory()
        if end <= start or (memory and end - start > memory * PREFETCH_MAX_MEMORY_FRACTION):
            return None
        self._prefetcher = threading.Thread(
            target=_read_ahead, args=(self._reader.path, start, end, self._stop),
            name="wsbuilder-gguf-prefetch", daemon=True)
        self._prefetcher.start()
        return self._prefetcher

    def close(self):
        self._stop.set()
        prefetcher = self._prefetcher
        if prefetcher is not None and prefetcher is not threading.current_thread():
            prefetcher.join(PREFETCH_JOIN_SECONDS)
        self._reader.close()


#: :meth:`_GGUFWeights.prefetch` reads the tensors ahead only when they take at
#: most this fraction of the physical memory (the cache could not hold more).
PREFETCH_MAX_MEMORY_FRACTION = 0.5
#: Bytes per read of the prefetch thread (it checks for close() between reads).
_PREFETCH_CHUNK_BYTES = 8 << 20
#: Seconds close() waits for the prefetch thread to stop (one read at most).
PREFETCH_JOIN_SECONDS = 2.0


def _physical_memory():
    """Bytes of physical memory, or ``None`` when the system does not tell."""
    try:
        return os.sysconf("SC_PHYS_PAGES") * os.sysconf("SC_PAGE_SIZE")
    except (AttributeError, OSError, ValueError):
        return None


def _read_ahead(path, start, end, stop):
    """Read ``path`` from ``start`` to ``end`` in order, to fill the page cache."""
    try:
        handle = os.open(path, os.O_RDONLY)
    except OSError:
        return
    try:
        if hasattr(os, "posix_fadvise"):
            try:
                os.posix_fadvise(handle, start, end - start, os.POSIX_FADV_SEQUENTIAL)
            except OSError:
                pass  # a hint for the kernel's read-ahead; read anyway
        position = _send_to_null(handle, start, end, stop)
        buffer = bytearray(1 << 20)
        while position < end and not stop.is_set():
            count = os.preadv(handle, [buffer], position) if hasattr(os, "preadv") else 0
            if count <= 0:
                break
            position += count
    except OSError:
        pass
    finally:
        os.close(handle)


def _send_to_null(handle, start, end, stop):
    """``sendfile`` to ``/dev/null`` (reads into the cache without a copy); returns
    the position reached, ``start`` when it is not available."""
    if not hasattr(os, "sendfile"):
        return start
    position = start
    try:
        null = os.open(os.devnull, os.O_WRONLY)
    except OSError:
        return start
    try:
        while position < end and not stop.is_set():
            count = os.sendfile(null, handle, position, min(_PREFETCH_CHUNK_BYTES, end - position))
            if count <= 0:
                break
            position += count
    except OSError:
        pass
    finally:
        os.close(null)
    return position


def open_gguf(path, *, name=None):
    """``(spec, tokenizer, weights)`` to run a GGUF file as a graph model, without converting.

    The graph is built from the GGUF metadata like :func:`convert_to_graph`
    does, and ``weights`` reads every matrix from the memory-mapped file in
    its own dtype (quantized blocks included). Use :meth:`GraphModel.load`.
    """
    loaded = _from_gguf(os.fspath(path))
    try:
        graph, used, experts = _plan(loaded)
        missing = [tensor for tensor in used if tensor not in loaded["tensors"]
                   and tensor not in experts]
        if missing:
            raise ValueError(f"the GGUF file has no tensor {missing[0]!r}")
        spec = _spec(loaded, graph, name or loaded["name"])
        weights = _GGUFWeights(loaded, used, experts)
    except BaseException:
        loaded["reader"].close()
        raise
    tokenizer = loaded["tokenizer"]
    eos = spec["config"]["eos_token_ids"]
    tokenizer.eos_token_id = eos[0] if eos else None
    return spec, tokenizer, weights
