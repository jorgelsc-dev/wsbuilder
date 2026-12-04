"""Import and save language models: ``import_gguf``, ``import_model``, ``import_weights``.

A model is three things: what it computes (``model.json``, the graph
format of :mod:`wsbuilder.graph`), its weights (an NDJSON file of
:mod:`wsbuilder.ndjson_model`) and its tokenizer. This module loads them
from the format you have and saves them in wsbuilder's own format::

    from wsbuilder import models

    model = models.import_gguf("/modelos/qwen3-8b-q4_k_m.gguf")
    print(model.chat([{"role": "user", "content": "hola"}]))
    model.save("/modelos/qwen3-8b")     # qwen3-8b.json, qwen3-8b.ndjson, qwen3-8b.tokenizer.json

    again = models.import_model("/modelos/qwen3-8b.json")
    other = models.import_model("/modelos/qwen3-8b.json",
                                weights="/modelos/qwen3-8b-finetuned.ndjson")
    other.import_weights("/modelos/otros-pesos.ndjson")  # replace the weights

Nothing runs until the model is used: importing and saving read the tensors
one at a time (a GGUF file is memory-mapped), so a model larger than the RAM
can still be saved. Quantized tensors (``Q4_K``, ``Q8_0``...) are saved byte
for byte.
"""

import json
import os
import uuid

from .graph import GraphFormatError, GraphModel, _safe_path, _spec_tokenizer, read_graph_spec
from .ndjson_model import ModelReader, ModelWriter

__all__ = ["Model", "import_gguf", "import_model", "import_weights"]


def import_weights(path):
    """Open an NDJSON weights file (:class:`~wsbuilder.ndjson_model.ModelReader`)."""
    return ModelReader(os.fspath(path))


def import_gguf(path, *, name=None):
    """Import a ``.gguf`` file (architectures of :data:`wsbuilder.graph_convert.ARCHITECTURES`).

    The graph comes from the GGUF metadata and the tensors stay in the
    memory-mapped file until the model runs or is saved.
    """
    from .graph_convert import open_gguf

    path = os.fspath(path)
    spec, tokenizer, weights = open_gguf(path, name=name)
    return Model(spec, weights, tokenizer, source=path)


def import_model(path, *, weights=None):
    """Import a ``model.json`` (or the directory holding it).

    ``weights`` is the NDJSON weights file, a path or an
    :func:`import_weights` reader; by default the file the ``model.json``
    names (its ``"weights"`` field, relative to it).
    """
    path = os.fspath(path)
    if os.path.isdir(path):
        path = os.path.join(path, "model.json")
    spec = read_graph_spec(path)
    base_dir = os.path.dirname(os.path.abspath(path))
    tokenizer = _spec_tokenizer(spec, base_dir)
    if weights is None:
        weights = _safe_path(base_dir, spec["weights"], "weights")
    reader = weights if isinstance(weights, ModelReader) else import_weights(weights)
    model = Model(spec, reader, tokenizer, source=path)
    try:
        model._check_weights()
    except BaseException:
        if reader is not weights:
            reader.close()
        raise
    return model


def _stem(path):
    """``"dir/name"`` of ``"dir/name.json"``, ``"dir/name.ndjson"`` or ``"dir/name"``."""
    path = os.fspath(path)
    for suffix in (".json", ".ndjson"):
        if path.endswith(suffix):
            return path[:-len(suffix)]
    return path


def _write_json(path, data):
    temporary = os.path.join(os.path.dirname(os.path.abspath(path)),
                             f".{os.path.basename(path)}.tmp-{uuid.uuid4().hex}")
    try:
        with open(temporary, "w", encoding="utf-8", newline="\n") as handle:
            json.dump(data, handle, ensure_ascii=False, indent=1)
            handle.write("\n")
        os.replace(temporary, path)
    except BaseException:
        if os.path.exists(temporary):
            os.unlink(temporary)
        raise


class _Kept:
    """Stands for a reader that must stay open when a GraphModel closes."""

    @staticmethod
    def close():
        pass


class Model:
    """An imported model: ``spec`` (the ``model.json`` dict), ``weights`` and ``tokenizer``.

    :meth:`save` writes it in wsbuilder's format; :meth:`chat`,
    :meth:`generate` and their ``stream_*`` forms run it (the matrices are
    loaded on first use, see :class:`~wsbuilder.graph.GraphModel`; ``accel``
    and ``max_context`` of the first call to :meth:`graph` choose how).
    """

    def __init__(self, spec, weights, tokenizer, *, source=None):
        self.spec = spec
        self.weights = weights
        self.tokenizer = tokenizer
        self.source = source
        self._graph = None

    @property
    def name(self):
        return self.spec.get("name")

    @property
    def architecture(self):
        return self.spec.get("architecture")

    def _check_weights(self):
        """Every tensor the graph uses must be in the weights (``GraphFormatError``)."""
        from .graph_convert import _graph_tensors

        names = set(self.weights.names())
        try:
            used = _graph_tensors(self.spec["graph"], limit=4 * len(names) + 64)
        except (KeyError, TypeError, AttributeError) as exc:
            raise GraphFormatError("model.json has a malformed graph") from exc
        except ValueError as exc:
            raise GraphFormatError(str(exc)) from exc
        missing = [tensor for tensor in used if tensor not in names]
        if missing:
            raise GraphFormatError(f"the weights have no tensor {missing[0]!r} used by the graph")

    def import_weights(self, path):
        """Replace the weights with an NDJSON file (a path or an :func:`import_weights` reader)."""
        reader = path if isinstance(path, ModelReader) else import_weights(path)
        old, self.weights = self.weights, reader
        try:
            self._check_weights()
        except BaseException:
            self.weights = old
            if reader is not path:
                reader.close()
            raise
        self._release_graph()
        old.close()
        return self

    # -- saving ----------------------------------------------------------

    def save(self, path):
        """Save as ``<path>.json``, ``<path>.ndjson`` and ``<path>.tokenizer.json``.

        ``path`` may end in ``.json`` or ``.ndjson`` (the same three files are
        written next to each other). The weights keep their dtype, quantized
        blocks included; files are written atomically. Returns the path of
        the ``.json`` file, which :func:`import_model` (or
        :meth:`GraphModel.load`) reads back.
        """
        stem = os.path.abspath(_stem(path))
        os.makedirs(os.path.dirname(stem), exist_ok=True)
        base = os.path.basename(stem)
        spec_path, weights_path = f"{stem}.json", f"{stem}.ndjson"
        tokenizer_path = f"{stem}.tokenizer.json"
        reading = getattr(self.weights, "path", None)
        if reading is not None and os.path.abspath(reading) == weights_path:
            raise ValueError(f"{weights_path!r} holds the weights being read; save elsewhere")
        writer = ModelWriter(architecture=self.architecture, name=self.name)
        for tensor_name in self.weights.names():
            tensor = self.weights.tensor(tensor_name)
            writer.add_tensor_bytes(tensor_name, tensor.raw, shape=tensor.shape,
                                    dtype=tensor.dtype)
        writer.write(weights_path)
        spec = dict(self.spec, weights=f"{base}.ndjson")
        if self.tokenizer is not None:
            spec["tokenizer"] = dict(self.spec["tokenizer"], file=f"{base}.tokenizer.json")
            _write_json(tokenizer_path, self.tokenizer.to_json())
        _write_json(spec_path, spec)
        return spec_path

    # -- running ---------------------------------------------------------

    def graph(self, *, accel=None, max_context=None):
        """The :class:`~wsbuilder.graph.GraphModel` that runs this model (built once)."""
        if self._graph is None:
            self._graph = GraphModel(self.spec, self.weights, self.tokenizer,
                                     max_context=max_context, path=self.source, accel=accel)
        return self._graph

    def generate(self, prompt, **options):
        return self.graph().generate(prompt, **options)

    def stream(self, prompt, **options):
        return self.graph().stream(prompt, **options)

    def chat(self, messages, **options):
        return self.graph().chat(messages, **options)

    def stream_chat(self, messages, **options):
        return self.graph().stream_chat(messages, **options)

    def _release_graph(self):
        graph, self._graph = self._graph, None
        if graph is not None:
            # GraphModel.close closes its reader: keep ours open.
            graph.reader = _Kept()
            graph.close()

    def close(self):
        self._release_graph()
        self.weights.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def __repr__(self):
        return f"<Model {self.name!r} {self.architecture} from {self.source!r}>"
