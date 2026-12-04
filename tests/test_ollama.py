import hashlib
import http.server
import json
import os
import tempfile
import threading
import unittest
from unittest import mock

from wsbuilder import ModelStore, ollama_gguf_path, ollama_manifest, ollama_pull
from wsbuilder.llm import DownloadError
from wsbuilder.ollama import OLLAMA_LAYER_TYPES, ollama_models_dir


class TestOllamaGGUFPath(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.models = temporary.name

    def blob(self, data):
        digest = hashlib.sha256(data).hexdigest()
        os.makedirs(os.path.join(self.models, "blobs"), exist_ok=True)
        with open(os.path.join(self.models, "blobs", f"sha256-{digest}"), "wb") as handle:
            handle.write(data)
        return {"digest": f"sha256:{digest}", "size": len(data)}

    def manifest(self, parts, layers):
        path = os.path.join(self.models, "manifests", *parts)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w") as handle:
            json.dump({"schemaVersion": 2, "layers": layers}, handle)

    def pull(self, parts=("registry.ollama.ai", "library", "qwen3", "0.6b")):
        model = dict(self.blob(b"GGUF model bytes"), mediaType=OLLAMA_LAYER_TYPES["model"])
        template = dict(self.blob(b"{{ .Prompt }}"), mediaType=OLLAMA_LAYER_TYPES["template"])
        params = dict(self.blob(b'{"temperature": 0.6}'), mediaType=OLLAMA_LAYER_TYPES["params"])
        self.manifest(parts, [model, template, params])
        return model

    def test_finds_the_model_blob_and_layers(self):
        model = self.pull()
        path = ollama_gguf_path("qwen3:0.6b", self.models)
        self.assertEqual(os.path.basename(path), model["digest"].replace(":", "-"))
        layers = ollama_gguf_path("qwen3:0.6b", self.models, layers=True)
        self.assertEqual(set(layers), {"model", "template", "params"})
        with open(layers["params"]) as handle:
            self.assertEqual(json.load(handle), {"temperature": 0.6})

    def test_names_default_to_latest_library_and_registry(self):
        self.pull(("registry.ollama.ai", "library", "llama3.2", "latest"))
        self.assertTrue(ollama_gguf_path("llama3.2", self.models))
        self.pull(("registry.ollama.ai", "someone", "model", "q4"))
        self.assertTrue(ollama_gguf_path("someone/model:q4", self.models))
        self.pull(("example.com:5000", "team", "model", "latest"))
        self.assertTrue(ollama_gguf_path("example.com:5000/team/model", self.models))

    def test_models_dir_comes_from_the_environment(self):
        self.pull()
        with mock.patch.dict(os.environ, {"OLLAMA_MODELS": self.models}):
            self.assertEqual(ollama_models_dir(), self.models)
            self.assertTrue(ollama_gguf_path("qwen3:0.6b"))

    def test_errors(self):
        with self.assertRaises(FileNotFoundError):
            ollama_gguf_path("qwen3:0.6b", self.models)
        for name in ("", "../x", "a/b/c/d", "qwen3:../../x", "model:"):
            with self.assertRaises(ValueError, msg=name):
                ollama_gguf_path(name, self.models)
        parts = ("registry.ollama.ai", "library", "bad", "latest")
        self.manifest(parts, [{"mediaType": OLLAMA_LAYER_TYPES["model"],
                               "digest": "sha256:../../etc/passwd"}])
        with self.assertRaises(ValueError):
            ollama_gguf_path("bad", self.models)
        missing = {"mediaType": OLLAMA_LAYER_TYPES["model"], "digest": "sha256:" + "0" * 64}
        self.manifest(parts, [missing])
        with self.assertRaises(FileNotFoundError):
            ollama_gguf_path("bad", self.models)
        short = dict(self.blob(b"partial"), mediaType=OLLAMA_LAYER_TYPES["model"])
        short["size"] += 1
        self.manifest(parts, [short])
        with self.assertRaises(ValueError):
            ollama_gguf_path("bad", self.models)
        self.manifest(parts, [dict(self.blob(b"t"), mediaType=OLLAMA_LAYER_TYPES["template"])])
        with self.assertRaises(ValueError):
            ollama_gguf_path("bad", self.models)


class _Registry(http.server.BaseHTTPRequestHandler):
    """A registry speaking the API of ``ollama pull``; blobs redirect to a "CDN" path."""

    manifests = {}
    blobs = {}
    requests = []

    def log_message(self, *_args):
        pass

    def send(self, status, body=b"", headers=()):
        self.send_response(status)
        for key, value in headers:
            self.send_header(key, value)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        self.requests.append(self.path)
        if self.path in self.manifests:
            if "manifest.v2+json" not in self.headers.get("Accept", ""):
                return self.send(406)
            return self.send(200, json.dumps(self.manifests[self.path]).encode())
        if "/blobs/sha256:" in self.path:
            digest = self.path.rsplit(":", 1)[1]
            if digest not in self.blobs:  # only known hex digests reach the header
                return self.send(404)
            return self.send(307, headers=[("Location", f"/cdn/{digest}")])
        if self.path.startswith("/cdn/") and self.path[5:] in self.blobs:
            return self.send(200, self.blobs[self.path[5:]])
        return self.send(404, b'{"errors": [{"code": "MANIFEST_UNKNOWN"}]}')


class TestOllamaPull(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.directory = temporary.name
        _Registry.manifests, _Registry.blobs, _Registry.requests = {}, {}, []
        self.server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _Registry)
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        self.addCleanup(self.server.server_close)
        self.addCleanup(self.server.shutdown)
        self.registry = f"127.0.0.1:{self.server.server_address[1]}"

    def layer(self, kind, data):
        digest = hashlib.sha256(data).hexdigest()
        _Registry.blobs[digest] = data
        return {"mediaType": OLLAMA_LAYER_TYPES.get(kind, kind), "digest": f"sha256:{digest}",
                "size": len(data)}

    def publish(self, model="tiny-r1", tag="7b", gguf=b"GGUF fake", params=None):
        layers = [self.layer("model", gguf),
                  self.layer("template", b"{{ .Prompt }}"),
                  self.layer("params", json.dumps(params or {"temperature": 0.6}).encode()),
                  self.layer("projector", b"vision weights")]
        config = self.layer("application/vnd.docker.container.image.v1+json", b'{"os":"linux"}')
        _Registry.manifests[f"/v2/library/{model}/manifests/{tag}"] = {
            "schemaVersion": 2, "config": config, "layers": layers}
        return f"{self.registry}/library/{model}:{tag}"

    def test_pull_writes_ollamas_layout_and_skips_vision_layers(self):
        name = self.publish()
        models = os.path.join(self.directory, "models")
        seen = []
        path = ollama_pull(name, models, allow_http=True,
                           progress=lambda done, total: seen.append((done, total)))
        with open(path, "rb") as handle:
            self.assertEqual(handle.read(), b"GGUF fake")
        self.assertEqual(ollama_gguf_path(name, models), path)
        layers = ollama_gguf_path(name, models, layers=True)
        self.assertEqual(set(layers), {"model", "template", "params"})
        self.assertFalse(any("sha256:" + hashlib.sha256(b"vision weights").hexdigest() in r
                             for r in _Registry.requests))
        self.assertEqual(seen[-1][0], seen[-1][1])
        manifest = os.path.join(models, "manifests", self.registry, "library", "tiny-r1", "7b")
        self.assertTrue(os.path.isfile(manifest))
        # A second pull only reads the manifest.
        _Registry.requests.clear()
        ollama_pull(name, models, allow_http=True)
        self.assertEqual(_Registry.requests, ["/v2/library/tiny-r1/manifests/7b"])

    def test_bad_blobs_and_unknown_models(self):
        name = self.publish()
        digest = next(iter(_Registry.blobs))
        _Registry.blobs[digest] = b"GGUF evil"  # same size, other bytes
        models = os.path.join(self.directory, "models")
        with self.assertRaisesRegex(DownloadError, "SHA-256"):
            ollama_pull(name, models, allow_http=True)
        self.assertFalse(os.path.exists(os.path.join(models, "manifests")))
        with self.assertRaisesRegex(DownloadError, "404"):
            ollama_manifest(f"{self.registry}/library/missing:1b", allow_http=True)
        with self.assertRaisesRegex(DownloadError, "max_bytes"):
            ollama_pull(name, models, allow_http=True, max_bytes=10)
        with self.assertRaises(DownloadError):  # plain HTTP only for localhost registries
            ollama_manifest(name)
        _Registry.manifests["/v2/library/nomodel/manifests/latest"] = {
            "schemaVersion": 2, "layers": [self.layer("template", b"x")]}
        with self.assertRaisesRegex(DownloadError, "no GGUF"):
            ollama_pull(f"{self.registry}/library/nomodel", models, allow_http=True)

    def test_store_downloads_converts_and_cleans_up(self):
        from test_graph_gguf import write_deepseek_r1_gguf

        gguf_path, _cfg, _weights = write_deepseek_r1_gguf(os.path.join(self.directory, "r1"))
        with open(gguf_path, "rb") as handle:
            gguf = handle.read()
        name = self.publish(gguf=gguf, params={"temperature": 0.6, "top_p": 0.95,
                                                "stop": ["<x>"]})
        store = ModelStore(os.path.join(self.directory, "store"))
        self.addCleanup(store.close)
        record = store.download_ollama(name, allow_http=True)
        self.assertEqual(record.format, "graph")
        self.assertEqual(record.source, f"ollama:{name}")
        self.assertEqual(record.summary["chat_template"], "deepseek")
        self.assertEqual(record.summary["generation"], {"temperature": 0.6, "top_p": 0.95})
        private = os.path.join(store.root, ".ollama", "blobs")
        self.assertEqual(os.listdir(private), [])
        model = store.load(record.id, accel="python")
        self.assertIsInstance(model.chat([{"role": "user", "content": "hello"}],
                                         max_tokens=2, temperature=0), str)
        kept = store.download_ollama(name, allow_http=True, convert=False, keep_gguf=True)
        self.assertEqual(kept.format, "gguf")
        self.assertEqual(len(os.listdir(private)), 4)  # model, template, params, config


if __name__ == "__main__":
    unittest.main()
