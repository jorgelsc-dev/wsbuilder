"""Find the GGUF file of a model downloaded with ``ollama pull``, stdlib only.

Ollama keeps its models under ``$OLLAMA_MODELS`` (default ``~/.ollama/models``):

* ``manifests/<registry>/<namespace>/<model>/<tag>``: a JSON manifest whose
  ``layers`` list blobs by ``mediaType`` and ``digest`` (``sha256:<hex>``);
* ``blobs/sha256-<hex>``: the blobs. The layer
  ``application/vnd.ollama.image.model`` is the GGUF file; others hold the
  chat template, the default parameters (JSON), the system prompt, the
  license or a vision projector.

:func:`ollama_gguf_path` reads the manifest and returns the GGUF blob, which
:func:`wsbuilder.convert_to_graph` converts like any ``.gguf`` file.

:func:`ollama_pull` downloads a model without Ollama: it speaks the registry
protocol ``ollama pull`` uses (the OCI distribution API: ``GET
/v2/<namespace>/<model>/manifests/<tag>`` then ``/blobs/sha256:<hex>``),
checks the SHA-256 of every blob and writes the same layout, so Ollama
itself sees the model afterwards. Besides ``registry.ollama.ai`` it works
with any registry of that protocol, such as Hugging Face's
(``hf.co/<owner>/<repo>:<quant>``, any GGUF repository of the Hub).
"""

import json
import os
import re
import urllib.error
import urllib.request
import uuid

__all__ = ["OLLAMA_LAYER_TYPES", "ollama_gguf_path", "ollama_manifest", "ollama_models_dir",
           "ollama_pull"]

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


def _parse_name(name, *, keep_case=False):
    """``(registry, namespace, model, tag)`` of ``[registry/][namespace/]model[:tag]``.

    The model is lower-cased (Ollama's file names) unless ``keep_case``
    (registry URLs: Hugging Face repository names keep their case).
    """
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
    return registry, namespace, model if keep_case else model.lower(), tag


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
            if key != "model":
                continue  # ollama_pull leaves out projectors and adapters
            raise FileNotFoundError(f"the blob {blob!r} of {name!r} is missing")
        size = layer.get("size")
        if type(size) is int and os.path.getsize(blob) != size:
            raise ValueError(f"the blob {blob!r} of {name!r} has the wrong size "
                             "(an interrupted download?)")
        found[key] = blob
    if "model" not in found:
        raise ValueError(f"the Ollama model {name!r} has no GGUF model layer")
    return found if layers else found["model"]


# -- pulling from a registry ------------------------------------------------

#: The layers :func:`ollama_pull` fetches by default (vision projectors and
#: adapters are left out: text generation does not use them).
DEFAULT_PULL_LAYERS = ("model", "template", "params", "system", "license")
_MANIFEST_ACCEPT = ("application/vnd.docker.distribution.manifest.v2+json, "
                    "application/vnd.oci.image.manifest.v1+json")


def _registry_base(registry, allow_http):
    scheme = "http" if allow_http and registry.split(":")[0] in ("localhost", "127.0.0.1") \
        else "https"
    return f"{scheme}://{registry}/v2"


def ollama_manifest(name, *, token=None, timeout=30.0, allow_http=False):
    """The registry manifest of ``name`` as a dict (``config`` and ``layers``).

    ``name`` is ``[registry/][namespace/]model[:tag]`` like in ``ollama pull``:
    ``"deepseek-r1:7b"``, ``"qwen3:30b"``, ``"hf.co/unsloth/Qwen3-8B-GGUF:Q4_K_M"``.
    ``allow_http`` allows plain HTTP for a registry on ``localhost`` only
    (tests, a local mirror). Raises :class:`~wsbuilder.llm.DownloadError`.
    """
    from .llm import DownloadError, _opener

    registry, namespace, model, tag = _parse_name(name, keep_case=True)
    url = f"{_registry_base(registry, allow_http)}/{namespace}/{model}/manifests/{tag}"
    headers = {"User-Agent": "wsbuilder-llm", "Accept": _MANIFEST_ACCEPT}
    if token:
        headers["Authorization"] = f"Bearer {token}"
    try:
        with _opener().open(urllib.request.Request(url, headers=headers),
                            timeout=timeout) as response:
            raw = response.read(_MAX_MANIFEST_BYTES + 1)
    except urllib.error.HTTPError as exc:
        exc.close()
        if exc.code == 404:
            raise DownloadError(f"the registry has no model {name!r} (HTTP 404 for {url})") \
                from exc
        raise DownloadError(f"fetching the manifest of {name!r} failed: HTTP {exc.code}") \
            from exc
    except (urllib.error.URLError, OSError) as exc:
        raise DownloadError(f"fetching the manifest of {name!r} failed: "
                            f"{getattr(exc, 'reason', exc)}") from exc
    if len(raw) > _MAX_MANIFEST_BYTES:
        raise DownloadError(f"the manifest of {name!r} is too large")
    try:
        manifest = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, ValueError) as exc:
        raise DownloadError(f"the manifest of {name!r} is not valid JSON") from exc
    if not isinstance(manifest, dict) or not isinstance(manifest.get("layers"), list):
        raise DownloadError(f"the manifest of {name!r} has no layers")
    return manifest


def _checked_layer(layer, name):
    from .llm import DownloadError

    if not isinstance(layer, dict):
        raise DownloadError(f"the manifest of {name!r} has a bad layer")
    match = _DIGEST.fullmatch(str(layer.get("digest", "")))
    size = layer.get("size")
    if match is None or type(size) is not int or size < 0:
        raise DownloadError(f"the manifest of {name!r} has a bad digest or size")
    return match.group(1), size


def ollama_pull(name, models_dir=None, *, layers=DEFAULT_PULL_LAYERS, token=None,
                progress=None, timeout=60.0, max_bytes=None, allow_http=False,
                cancel_event=None):
    """Download the Ollama model ``name`` without Ollama; returns its GGUF path.

    Blobs go to ``models_dir`` (default :func:`ollama_models_dir`) in Ollama's
    layout: ``blobs/sha256-<hex>``, each checked against its digest (an
    interrupted download resumes), then the manifest, written last and
    atomically, so a model is either complete or absent. A blob already
    there with the right size is not downloaded again. ``layers`` names the
    layers to fetch (keys of :data:`OLLAMA_LAYER_TYPES`; the GGUF ``model``
    always). ``progress(done, total)`` counts bytes over every blob;
    ``max_bytes`` caps the total (default
    :data:`~wsbuilder.llm.DEFAULT_MAX_DOWNLOAD_BYTES`). Pass the result
    to :func:`wsbuilder.convert_to_graph` or use
    :meth:`wsbuilder.ModelStore.download_ollama`.
    """
    from .llm import DEFAULT_MAX_DOWNLOAD_BYTES, DownloadError, download_file

    max_bytes = DEFAULT_MAX_DOWNLOAD_BYTES if max_bytes is None else max_bytes
    wanted = {OLLAMA_LAYER_TYPES[key] for key in set(layers) | {"model"}}
    registry, namespace, model, tag = _parse_name(name)
    _, _, remote_model, _ = _parse_name(name, keep_case=True)
    manifest = ollama_manifest(name, token=token, timeout=timeout, allow_http=allow_http)
    blobs = []
    config = manifest.get("config")
    if isinstance(config, dict) and config.get("digest"):
        blobs.append(_checked_layer(config, name))
    has_model = False
    for layer in manifest["layers"]:
        digest, size = _checked_layer(layer, name)
        if layer.get("mediaType") == OLLAMA_LAYER_TYPES["model"]:
            has_model = True
        if layer.get("mediaType") in wanted:
            blobs.append((digest, size))
    if not has_model:
        raise DownloadError(f"{name!r} has no GGUF model layer")
    blobs = list(dict.fromkeys(blobs))
    total = sum(size for _, size in blobs)
    if total > max_bytes:
        raise DownloadError(f"{name!r} is {total} bytes, over max_bytes={max_bytes}")
    directory = os.fspath(models_dir) if models_dir is not None else ollama_models_dir()
    blob_dir = os.path.join(directory, "blobs")
    os.makedirs(blob_dir, exist_ok=True)
    base = f"{_registry_base(registry, allow_http)}/{namespace}/{remote_model}/blobs"
    done = 0
    for digest, size in blobs:
        if cancel_event is not None and cancel_event.is_set():
            raise DownloadError("download cancelled")
        path = os.path.join(blob_dir, f"sha256-{digest}")
        if not (os.path.isfile(path) and os.path.getsize(path) == size):
            start = done

            def report(count, _total, start=start):
                if progress is not None:
                    progress(start + count, total)

            download_file(f"{base}/sha256:{digest}", path, sha256=digest, token=token,
                          progress=report, timeout=timeout, max_bytes=size,
                          allow_http=allow_http, cancel_event=cancel_event)
        done += size
        if progress is not None:
            progress(done, total)
    target = os.path.join(directory, "manifests", registry, namespace, model, tag)
    os.makedirs(os.path.dirname(target), exist_ok=True)
    temporary = f"{target}.tmp-{uuid.uuid4().hex}"
    try:
        with open(temporary, "w", encoding="utf-8") as handle:
            json.dump(manifest, handle)
        os.replace(temporary, target)
    except BaseException:
        if os.path.exists(temporary):
            os.unlink(temporary)
        raise
    return ollama_gguf_path(name, directory)
