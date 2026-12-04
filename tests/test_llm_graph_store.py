"""Graph models (model.json + weights.ndjson + tokenizer.json) in ModelStore."""

import hashlib
import json
import os
import shutil
import tempfile
import threading
import time
import unittest
import urllib.error
import urllib.request
from unittest import mock

from test_graph import QWEN3, random_weights, write_gguf
from wsbuilder import (
    App,
    GraphBackend,
    GraphFormatError,
    GraphModel,
    HTTPServer,
    ModelStore,
    convert_to_graph,
)

_saved_env = {}
_env_dir = None


def setUpModule():
    # Models and compiled kernels go to private directories, never to ~/.cache.
    global _env_dir
    _env_dir = tempfile.TemporaryDirectory()
    for key, sub in (("WSBUILDER_MODELS", "models"), ("WSBUILDER_CACHE", "cache")):
        _saved_env[key] = os.environ.get(key)
        os.environ[key] = os.path.join(_env_dir.name, sub)


def tearDownModule():
    for key, value in _saved_env.items():
        if value is None:
            os.environ.pop(key, None)
        else:
            os.environ[key] = value
    _env_dir.cleanup()


class _StoreCase(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.directory = temporary.name
        self.store = ModelStore(self.path("models"))
        self.addCleanup(self.store.close)

    def path(self, *parts):
        return os.path.join(self.directory, *parts)

    def gguf(self, name="tiny", cfg=QWEN3):
        return write_gguf(self.path(f"{name}.gguf"), cfg, random_weights(cfg))

    def graph_dir(self, name="graph"):
        convert_to_graph(self.gguf(f"{name}-source"), self.path(name), name=name)
        return self.path(name)

    def assertStoreClean(self):
        """No model, and nothing left in the staging area."""
        self.assertEqual(self.store.list(), [])
        self.assertIn(sorted(os.listdir(self.store.root)), ([], [".staging"]))
        staging = os.path.join(self.store.root, ".staging")
        self.assertEqual(os.listdir(staging) if os.path.isdir(staging) else [], [])

    def rewrite_spec(self, directory, **changes):
        spec_path = os.path.join(directory, "model.json")
        with open(spec_path, encoding="utf-8") as handle:
            spec = json.load(handle)
        spec.update(changes)
        with open(spec_path, "w", encoding="utf-8") as handle:
            json.dump(spec, handle)


class TestImportGraph(_StoreCase):
    def test_import_from_model_json_and_from_directory(self):
        source = self.graph_dir()
        by_json = self.store.import_graph(os.path.join(source, "model.json"))
        by_dir = self.store.import_graph(source, name="Other name", model_id="other")
        self.assertEqual((by_json.id, by_json.format, by_json.filename), ("graph", "graph",
                                                                          "model.json"))
        self.assertEqual((by_dir.id, by_dir.name), ("other", "Other name"))
        files = by_json.summary["files"]
        self.assertEqual(sorted(files), ["model.json", "tokenizer.json", "weights.ndjson"])
        for name, info in files.items():
            with open(os.path.join(source, name), "rb") as handle:
                data = handle.read()
            self.assertEqual(info, {"size": len(data), "sha256": hashlib.sha256(data).hexdigest()})
        self.assertEqual(by_json.size, sum(info["size"] for info in files.values()))
        self.assertEqual(by_json.sha256, files["model.json"]["sha256"])
        summary = by_json.summary
        self.assertEqual((summary["architecture"], summary["chat_template"]), ("qwen3", "qwen3"))
        self.assertEqual(summary["config"]["num_layers"], QWEN3["layers"])
        self.assertGreater(summary["parameters"], 0)
        self.assertEqual(list(summary["dtypes"]), ["F32"])
        self.assertTrue(by_json.source.startswith("file:"))
        self.assertTrue(self.store.verify(by_json.id))

    def test_import_file_delegates_graphs(self):
        source = self.graph_dir()
        self.assertEqual(self.store.import_file(source).format, "graph")
        self.assertEqual(self.store.import_file(os.path.join(source, "model.json")).format, "graph")

    def test_only_referenced_files_are_copied(self):
        source = self.graph_dir()
        for extra in ("notes.txt", "model.safetensors"):
            with open(os.path.join(source, extra), "wb") as handle:
                handle.write(b"not part of the model")
        record = self.store.import_graph(source)
        self.assertEqual(sorted(os.listdir(record.directory)),
                         ["manifest.json", "model.json", "tokenizer.json", "weights.ndjson"])

    def test_references_in_sub_directories_keep_their_names(self):
        source = self.graph_dir()
        os.makedirs(os.path.join(source, "parts"))
        os.replace(os.path.join(source, "weights.ndjson"),
                   os.path.join(source, "parts", "weights.ndjson"))
        self.rewrite_spec(source, weights="parts/weights.ndjson")
        record = self.store.import_graph(source)
        self.assertIn("parts/weights.ndjson", record.summary["files"])
        self.assertTrue(self.store.verify(record.id))
        with self.store.open(record.id) as reader:
            self.assertGreater(len(reader.names()), 0)

    def test_escaping_references_are_refused(self):
        source = self.graph_dir()
        shutil.copyfile(os.path.join(source, "weights.ndjson"), self.path("outside.ndjson"))
        for weights in ("../outside.ndjson", self.path("outside.ndjson")):
            with self.subTest(weights=weights):
                self.rewrite_spec(source, weights=weights)
                with self.assertRaises(ValueError):
                    self.store.import_graph(source)
        self.assertStoreClean()

    def test_a_symlink_that_escapes_is_refused(self):
        source = self.graph_dir()
        weights = os.path.join(source, "weights.ndjson")
        os.replace(weights, self.path("outside.ndjson"))
        os.symlink(self.path("outside.ndjson"), weights)
        with self.assertRaises(ValueError):
            self.store.import_graph(source)
        self.assertStoreClean()

    def test_a_symlink_inside_the_directory_is_copied(self):
        source = self.graph_dir()
        os.replace(os.path.join(source, "weights.ndjson"), os.path.join(source, "real.ndjson"))
        os.symlink("real.ndjson", os.path.join(source, "weights.ndjson"))
        record = self.store.import_graph(source)
        stored = os.path.join(record.directory, "weights.ndjson")
        self.assertFalse(os.path.islink(stored))
        self.assertTrue(self.store.verify(record.id))

    def test_duplicate_and_reserved_names_are_refused(self):
        source = self.graph_dir()
        for changes in ({"tokenizer": {"type": "bpe", "file": "weights.ndjson"}},
                        {"weights": "manifest.json"}, {"weights": ".hidden"}):
            with self.subTest(changes=changes):
                self.rewrite_spec(source, **changes)
                with self.assertRaises(ValueError):
                    self.store.import_graph(source)
                self.rewrite_spec(source, weights="weights.ndjson",
                                  tokenizer={"type": "bpe", "file": "tokenizer.json"})
        self.assertStoreClean()

    def test_invalid_json_and_corrupt_weights_are_refused(self):
        source = self.graph_dir()
        with open(os.path.join(source, "weights.ndjson"), "r+b") as handle:
            handle.seek(10)
            handle.write(b"\x00garbage\x00")
        with self.assertRaises(ValueError):
            self.store.import_graph(source)
        with open(os.path.join(source, "model.json"), "w") as handle:
            handle.write("{not json")
        with self.assertRaises(GraphFormatError):
            self.store.import_graph(source)
        with self.assertRaises(FileNotFoundError):
            self.store.import_graph(self.path("missing"))
        self.assertStoreClean()

    def test_missing_graph_tensors_and_bad_tokenizers_are_refused(self):
        source = self.graph_dir()
        with open(os.path.join(source, "model.json"), encoding="utf-8") as handle:
            spec = json.load(handle)
        spec["graph"]["embed"]["weight"] = "no.such.tensor"
        self.rewrite_spec(source, graph=spec["graph"])
        with self.assertRaisesRegex(ValueError, "no.such.tensor"):
            self.store.import_graph(source)
        source = self.graph_dir("second")
        with open(os.path.join(source, "tokenizer.json"), "w") as handle:
            json.dump({"model": {"type": "Unigram"}}, handle)
        with self.assertRaisesRegex(ValueError, "tokenizer"):
            self.store.import_graph(source)
        self.assertStoreClean()

    def test_absurd_block_counts_are_refused_before_expanding(self):
        source = self.graph_dir()
        with open(os.path.join(source, "model.json"), encoding="utf-8") as handle:
            graph = json.load(handle)["graph"]
        for count, ops in ((10**7, graph["blocks"]["ops"]), (10**12, []), (-1, []), ("2", [])):
            with self.subTest(count=count, ops=len(ops)):
                self.rewrite_spec(source, graph=dict(graph, blocks={"count": count, "ops": ops}))
                with self.assertRaisesRegex(ValueError, "count"):
                    self.store.import_graph(source)
        self.assertStoreClean()

    def test_a_failure_half_way_leaves_nothing(self):
        source = self.graph_dir()
        real_copy = shutil.copyfile
        calls = []

        def failing_copy(src, dst, *args, **kwargs):
            calls.append(src)
            if len(calls) == 2:
                raise OSError("disk full")
            return real_copy(src, dst, *args, **kwargs)

        with mock.patch("wsbuilder.llm.shutil.copyfile", failing_copy), \
                self.assertRaises(OSError):
            self.store.import_graph(source)
        self.assertStoreClean()
        with mock.patch.object(ModelStore, "_write_manifest", side_effect=OSError("boom")), \
                self.assertRaises(OSError):
            self.store.import_graph(source)
        self.assertStoreClean()
        # The source is untouched and imports fine afterwards.
        self.assertEqual(self.store.import_graph(source).id, "graph")

    def test_move_and_restore_on_failure(self):
        source = self.graph_dir()
        weights = os.path.join(source, "weights.ndjson")
        with open(weights, "rb") as handle:
            original = handle.read()
        with open(os.path.join(source, "tokenizer.json"), "w") as handle:
            json.dump({"model": {"type": "Unigram"}}, handle)
        with self.assertRaises(ValueError):
            self.store.import_graph(source, move=True)
        with open(weights, "rb") as handle:
            self.assertEqual(handle.read(), original)
        self.assertStoreClean()
        source = self.graph_dir("good")
        record = self.store.import_graph(source, move=True)
        self.assertEqual(os.listdir(source), [])
        self.assertTrue(self.store.verify(record.id))


class TestConvert(_StoreCase):
    def test_convert_a_gguf_file_with_a_name_and_dtype(self):
        source = self.gguf()
        record = self.store.convert(source, name="Tiny Qwen3", dtype="F16")
        self.assertEqual((record.id, record.format, record.name), ("tiny-qwen3", "graph",
                                                                   "Tiny Qwen3"))
        self.assertEqual(record.source, f"convert:{os.path.abspath(source)}")
        self.assertIn("F16", record.summary["dtypes"])
        self.assertTrue(self.store.verify(record.id))
        self.assertEqual(os.listdir(os.path.join(self.store.root, ".staging")), [])

    def test_convert_a_local_gguf_file(self):
        path = write_gguf(self.path("tiny.gguf"), QWEN3, random_weights(QWEN3))
        record = self.store.convert(path)
        self.assertEqual((record.format, record.summary["architecture"]), ("graph", "qwen3"))
        self.assertEqual(record.name, "tiny-qwen3")

    def test_convert_a_stored_gguf_model(self):
        path = write_gguf(self.path("tiny.gguf"), QWEN3, random_weights(QWEN3))
        gguf = self.store.import_file(path, model_id="tiny-gguf")
        # The GGUF runs as it is, and like its conversion.
        direct = self.store.load(gguf.id, accel="python")
        record = self.store.convert(gguf.id, model_id="tiny-graph")
        self.assertEqual((record.id, record.source), ("tiny-graph", "convert:tiny-gguf"))
        model = self.store.load(record.id, accel="python")
        text = model.generate("hello", max_tokens=3, temperature=0)
        self.assertIsInstance(text, str)
        self.assertEqual(direct.generate("hello", max_tokens=3, temperature=0), text)
        with self.assertRaisesRegex(ValueError, "already a graph"):
            self.store.convert(record.id)

    def test_only_gguf_files_are_converted(self):
        header = json.dumps({"x": {"dtype": "F32", "shape": [1], "data_offsets": [0, 4]}})
        header += " " * (-len(header) % 8)
        safetensors = self.path("w.safetensors")
        with open(safetensors, "wb") as handle:
            handle.write(len(header).to_bytes(8, "little") + header.encode() + b"\0" * 4)
        record = self.store.import_file(safetensors)
        self.assertEqual(record.format, "safetensors")
        with self.assertRaisesRegex(ValueError, "only GGUF"):
            self.store.convert(record.id)
        self.store.remove(record.id)
        with self.assertRaisesRegex(ValueError, "not a GGUF"):
            self.store.convert(safetensors)
        with self.assertRaisesRegex(ValueError, "not a GGUF"):
            self.store.convert(self.directory)
        self.assertStoreClean()

    def test_unsupported_architectures_and_missing_sources(self):
        source = self.gguf(cfg=dict(QWEN3, architecture="falcon"))
        with self.assertRaises(NotImplementedError):
            self.store.convert(source)
        with self.assertRaises(FileNotFoundError):
            self.store.convert(self.path("nothing-here"))
        self.assertStoreClean()


class TestStoredGraphs(_StoreCase):
    def setUp(self):
        super().setUp()
        self.source = self.graph_dir()
        self.record = self.store.import_graph(self.source)

    def test_load_generates_like_graph_model(self):
        model = self.store.load(self.record.id, accel="python", max_context=32)
        self.assertIs(self.store.load(self.record.id), model)
        self.assertEqual(model.name, self.record.id)
        self.assertEqual(model.backend.model.accel_name, "python")
        self.assertEqual(model.backend.model.max_context, 32)
        direct = GraphModel.load(self.source, accel="python")
        self.addCleanup(direct.close)
        expected = GraphBackend(direct).complete("hello", max_tokens=6, temperature=0)["text"]
        self.assertEqual(model.generate("hello", max_tokens=6, temperature=0), expected)
        chat = model.chat([{"role": "user", "content": "hi"}], max_tokens=3, temperature=0)
        self.assertIsInstance(chat, str)
        self.store.unload(self.record.id)

    def test_open_returns_the_weights_reader(self):
        with self.store.open(self.record.id) as reader:
            self.assertIn("token_embd.weight", reader.names())

    def test_verify_detects_altered_and_missing_files(self):
        self.assertTrue(self.store.verify(self.record.id))
        weights = os.path.join(self.record.directory, "weights.ndjson")
        with open(weights, "rb") as handle:
            original = handle.read()
        with open(weights, "r+b") as handle:
            handle.seek(len(original) - 5)
            handle.write(b"9")
        self.assertFalse(self.store.verify(self.record.id))
        with open(weights, "wb") as handle:
            handle.write(original)
        self.assertTrue(self.store.verify(self.record.id))
        os.unlink(os.path.join(self.record.directory, "tokenizer.json"))
        self.assertFalse(self.store.verify(self.record.id))

    def test_export_copies_the_whole_directory(self):
        target = self.path("exported")
        self.assertEqual(self.store.export(self.record.id, target), target)
        self.assertEqual(sorted(os.listdir(target)),
                         ["model.json", "tokenizer.json", "weights.ndjson"])
        with self.assertRaises(FileExistsError):
            self.store.export(self.record.id, target)
        self.assertEqual([entry for entry in os.listdir(self.directory) if ".tmp-" in entry], [])
        again = self.store.import_graph(target, model_id="again")
        self.assertEqual(again.summary["files"], self.record.summary["files"])

    def test_list_rename_total_size_and_remove(self):
        listed = self.store.list()
        self.assertEqual([record.id for record in listed], [self.record.id])
        json.dumps([record.to_dict() for record in listed])
        self.assertEqual(self.store.total_size(), self.record.size)
        self.assertEqual(self.store.rename(self.record.id, "Renamed").name, "Renamed")
        self.assertEqual(self.store.get(self.record.id).summary, self.record.summary)
        self.store.load(self.record.id, accel="python")
        self.store.remove(self.record.id)
        self.assertNotIn(self.record.id, self.store)
        self.assertFalse(os.path.exists(self.record.directory))


# -- a stand-in for the Hub serving whole model repositories ----------------


class TestHttpGraphRoutes(_StoreCase):
    def setUp(self):
        super().setUp()
        self.app = App()
        self.addCleanup(self.app.close)
        self.app.enable_llm(self.store, allow_download=True, allow_import=True,
                            download_hosts=["models.example"],
                            backend_options={"accel": "python", "max_tokens": 3})
        self.server = HTTPServer("127.0.0.1", 0, self.app)
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        self.addCleanup(self.server.stop)
        self.assertTrue(self.server.wait_until_serving(5))
        host, port = self.server.server_address
        self.base = f"http://{host}:{port}"

    def call(self, method, path, body=None):
        data = None if body is None else json.dumps(body).encode()
        request = urllib.request.Request(self.base + path, data=data, method=method,
                                         headers={"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(request, timeout=30) as response:
                return response.status, json.loads(response.read())
        except urllib.error.HTTPError as exc:
            with exc:
                return exc.code, json.loads(exc.read())

    def finished(self, task_id):
        deadline = time.monotonic() + 60
        while time.monotonic() < deadline:
            status, snapshot = self.call("GET", f"/api/llm/tasks?id={task_id}")
            self.assertEqual(status, 200)
            if snapshot["status"] in ("completed", "failed"):
                return snapshot
            time.sleep(0.05)
        self.fail("the task did not finish")

    def test_import_a_graph_directory_and_chat(self):
        status, record = self.call("POST", "/api/llm/import", {"path": self.graph_dir()})
        self.assertEqual((status, record["format"]), (201, "graph"))
        status, listing = self.call("GET", "/api/llm/models")
        self.assertEqual(listing["models"][0]["summary"]["chat_template"], "qwen3")
        status, answer = self.call("POST", "/api/llm/chat", {
            "model": record["id"], "messages": [{"role": "user", "content": "hi"}]})
        self.assertEqual(status, 200)
        self.assertIsInstance(answer["text"], str)
        broken = self.graph_dir("broken")
        self.rewrite_spec(broken, weights="../x.ndjson")
        self.assertEqual(self.call("POST", "/api/llm/import", {"path": broken})[0], 400)

    def test_convert_runs_as_a_task(self):
        status, body = self.call("POST", "/api/llm/convert",
                                 {"source": self.gguf(), "name": "Over HTTP", "dtype": "F32"})
        self.assertEqual(status, 202)
        snapshot = self.finished(body["task"])
        self.assertEqual(snapshot["status"], "completed", snapshot.get("error"))
        self.assertEqual((snapshot["result"]["id"], snapshot["result"]["format"]),
                         ("over-http", "graph"))
        status, body = self.call("POST", "/api/llm/convert", {"source": self.path("nothing")})
        snapshot = self.finished(body["task"])
        self.assertEqual(snapshot["status"], "failed")
        for bad in ({}, {"source": 3}, {"source": "x", "dtype": 16}, {"source": "x", "name": 1}):
            with self.subTest(bad=bad):
                self.assertEqual(self.call("POST", "/api/llm/convert", bad)[0], 400)

    def test_downloads_take_an_https_url_of_an_allowed_host(self):
        for body, status in (({"url": "https://elsewhere.example/m.gguf"}, 403),
                             ({"url": "http://models.example/m.gguf"}, 400),
                             ({"repo": "owner/model"}, 403)):
            with self.subTest(body=body):
                self.assertEqual(self.call("POST", "/api/llm/download", body)[0], status)


if __name__ == "__main__":
    unittest.main()
