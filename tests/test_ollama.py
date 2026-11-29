import hashlib
import json
import os
import tempfile
import unittest
from unittest import mock

from wsbuilder import ollama_gguf_path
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


if __name__ == "__main__":
    unittest.main()
