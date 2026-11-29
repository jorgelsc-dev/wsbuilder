"""Find the GGUF file of a model downloaded with ``ollama pull``, stdlib only.

Ollama keeps its models under ``$OLLAMA_MODELS`` (default ``~/.ollama/models``):

* ``manifests/<registry>/<namespace>/<model>/<tag>``: a JSON manifest whose
  ``layers`` list blobs by ``mediaType`` and ``digest`` (``sha256:<hex>``);
* ``blobs/sha256-<hex>``: the blobs. The layer
  ``application/vnd.ollama.image.model`` is the GGUF file; others hold the
  chat template, the default parameters (JSON), the system prompt, the
  license or a vision projector.

:func:`ollama_gguf_path` reads the manifest and returns the GGUF blob, which
:func:`wsbuilder.convert_to_graph` converts like any ``.gguf`` file. Nothing
here runs or contacts Ollama.
"""

import json
import os
import re

__all__ = ["OLLAMA_LAYER_TYPES", "ollama_gguf_path", "ollama_models_dir"]

DEFAULT_REGISTRY = "registry.ollama.ai"
DEFAULT_NAMESPACE = "library"
DEFAULT_TAG = "latest"
#: Layer name -> Ollama media type.
OLLAMA_LAYER_TYPES = {
    "model": "application/vnd.ollama.image.model",
    "template": "application/vnd.ollama.image.template",
    "params": "application/vnd.ollama.image.params",
    "system": "application/vnd.ollama.image.system",
    "license": "application/vnd.ollama.image.license",
    "projector": "application/vnd.ollama.image.projector",
    "adapter": "application/vnd.ollama.image.adapter",
}
_MAX_MANIFEST_BYTES = 1024 * 1024
_PART = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]*")
_HOST = re.compile(r"[A-Za-z0-9][A-Za-z0-9.-]*(:[0-9]+)?")
_DIGEST = re.compile(r"sha256:([0-9a-f]{64})")
_SYSTEM_DIRS = ("/usr/share/ollama/.ollama/models", "/var/lib/ollama/.ollama/models")


def ollama_models_dir():
    """``$OLLAMA_MODELS`` or ``~/.ollama/models`` (whether it exists or not)."""
    return os.environ.get("OLLAMA_MODELS") or os.path.join(os.path.expanduser("~"), ".ollama",
                                                           "models")


def _parse_name(name):
    """``(registry, namespace, model, tag)`` of ``[registry/][namespace/]model[:tag]``."""
    if not isinstance(name, str) or not name.strip():
        raise ValueError("the Ollama model name must be a non-empty string")
    name = name.strip()
    tag = DEFAULT_TAG
    last = name.rsplit("/", 1)[-1]
    if ":" in last:
        name, tag = name.rsplit(":", 1)
    parts = name.split("/")
    if len(parts) == 1:
        registry, namespace, model = DEFAULT_REGISTRY, DEFAULT_NAMESPACE, parts[0]
    elif len(parts) == 2:
        registry, (namespace, model) = DEFAULT_REGISTRY, parts
    elif len(parts) == 3:
        registry, namespace, model = parts
    else:
        raise ValueError(f"bad Ollama model name {name!r}")
    if not _HOST.fullmatch(registry) or not all(
            _PART.fullmatch(part) for part in (namespace, model, tag)):
        raise ValueError(f"bad Ollama model name {name!r}")
    return registry, namespace, model.lower(), tag


def _read_manifest(path):
    with open(path, "rb") as handle:
        raw = handle.read(_MAX_MANIFEST_BYTES + 1)
    if len(raw) > _MAX_MANIFEST_BYTES:
        raise ValueError(f"the Ollama manifest {path!r} is too large")
    try:
        manifest = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, ValueError) as exc:
        raise ValueError(f"the Ollama manifest {path!r} is not valid JSON") from exc
    layers = manifest.get("layers") if isinstance(manifest, dict) else None
    if not isinstance(layers, list):
        raise ValueError(f"the Ollama manifest {path!r} has no layers")
    return layers


def ollama_gguf_path(name, models_dir=None, *, layers=False):
    """The GGUF blob of the Ollama model ``name`` (``"qwen3:0.6b"``, ``"llama3.2"``...).

    ``name`` is ``[registry/][namespace/]model[:tag]`` like in ``ollama
    pull`` (defaults ``registry.ollama.ai``, ``library``, ``latest``).
    ``models_dir`` defaults to :func:`ollama_models_dir`, then the directories
    of Ollama's Linux service. With ``layers=True`` returns a dict with the
    path of each layer present (keys of :data:`OLLAMA_LAYER_TYPES`: ``model``,
    ``template``, ``params``...). Raises ``FileNotFoundError`` when the model
    or its blob is missing and ``ValueError`` for a bad name or manifest.
    """
    registry, namespace, model, tag = _parse_name(name)
    if models_dir is not None:
        candidates = [os.fspath(models_dir)]
    else:
        candidates = [ollama_models_dir(), *_SYSTEM_DIRS]
    for directory in candidates:
        manifest = os.path.join(directory, "manifests", registry, namespace, model, tag)
        if os.path.isfile(manifest):
            break
    else:
        raise FileNotFoundError(f"Ollama model {name!r} not found (looked for "
                                f"manifests/{registry}/{namespace}/{model}/{tag} in "
                                f"{', '.join(candidates)}); run `ollama pull {name}` first")
    by_type = {media: key for key, media in OLLAMA_LAYER_TYPES.items()}
    found = {}
    for layer in _read_manifest(manifest):
        if not isinstance(layer, dict):
            raise ValueError(f"the Ollama manifest {manifest!r} has a bad layer")
        key = by_type.get(layer.get("mediaType"))
        if key is None or key in found:
            continue
        match = _DIGEST.fullmatch(str(layer.get("digest", "")))
        if match is None:
            raise ValueError(f"the Ollama manifest {manifest!r} has a bad digest")
        blob = os.path.join(directory, "blobs", f"sha256-{match.group(1)}")
        if not os.path.isfile(blob):
            raise FileNotFoundError(f"the blob {blob!r} of {name!r} is missing")
        size = layer.get("size")
        if type(size) is int and os.path.getsize(blob) != size:
            raise ValueError(f"the blob {blob!r} of {name!r} has the wrong size "
                             "(an interrupted download?)")
        found[key] = blob
    if "model" not in found:
        raise ValueError(f"the Ollama model {name!r} has no GGUF model layer")
    return found if layers else found["model"]
