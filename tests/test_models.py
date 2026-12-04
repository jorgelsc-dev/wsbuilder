"""wsbuilder.models: import_gguf, import_model, import_weights and Model.save."""

import os
import tempfile
import unittest

from test_graph import quantize_q8_0
from test_graph_gguf import (
    base_cfg,
    make_weights,
    reference_logits,
    spm_metadata,
    write_deepseek_r1_gguf,
    write_model_gguf,
    write_tekken_gguf,
)
from wsbuilder import GraphFormatError, LanguageModel, ModelReader, ModelStore, ModelWriter, models


class TestModels(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.directory = temporary.name

    def path(self, *parts):
        return os.path.join(self.directory, *parts)

    def moe_gguf(self):
        """A Qwen3-MoE GGUF whose experts of block 1 are Q8_0."""
        cfg = base_cfg("qwen3moe", hidden=32, heads=4, head_dim=8,
                       moe={"experts": 4, "top_k": 2, "inter": 32, "norm": True})
        tokenizer_kv, vocab = spm_metadata([])
        weights = make_weights(cfg, vocab)
        name = "blk.1.ffn_up_exps.weight"
        raw, decoded = b"", []
        for matrix in weights[name]:
            part, values = quantize_q8_0([value for row in matrix for value in row])
            raw += part
            decoded.append([values[i:i + 32] for i in range(0, len(values), 32)])
        weights[name] = decoded
        path = write_model_gguf(self.path("moe.gguf"), cfg, weights, tokenizer_kv,
                                quantized={name: ("Q8_0", raw)})
        return path, cfg, weights

    def logits(self, model, tokens):
        graph = model.graph(accel="python")
        cache = graph.new_cache()
        return [graph.forward(token, position, cache) for position, token in enumerate(tokens)]

    def test_import_gguf_save_and_import_model_again(self):
        path, cfg, weights = self.moe_gguf()
        tokens = [1, 5, 270, 3]
        with models.import_gguf(path) as model:
            self.assertEqual(model.architecture, "qwen3moe")
            expected = self.logits(model, tokens)
            saved = model.save(self.path("out", "moe"))
        self.assertEqual(saved, self.path("out", "moe.json"))
        self.assertEqual(sorted(os.listdir(self.path("out"))),
                         ["moe.json", "moe.ndjson", "moe.tokenizer.json"])
        with ModelReader(self.path("out", "moe.ndjson")) as reader:
            self.assertEqual(reader.tensor("blk.1.ffn_up_exps.2.weight").dtype, "Q8_0")
        with models.import_model(saved) as again:
            self.assertEqual(self.logits(again, tokens), expected)
        reference = reference_logits(cfg, weights, tokens)
        for got, want in zip(expected, reference):
            self.assertLess(max(abs(a - b) for a, b in zip(got, want)), 1e-6)

    def test_chat_with_an_imported_gguf_and_its_saved_copy(self):
        path, _cfg, _weights = write_deepseek_r1_gguf(self.path("r1.gguf"))
        model = models.import_gguf(path)
        self.addCleanup(model.close)
        answer = model.chat("hello", max_tokens=3, temperature=0)
        self.assertIsInstance(answer, str)
        copy = models.import_model(model.save(self.path("r1-copy.json")))
        self.addCleanup(copy.close)
        self.assertEqual(copy.graph().chat_template, "deepseek")
        self.assertEqual(copy.chat("hello", max_tokens=3, temperature=0), answer)

    def test_weights_from_another_file(self):
        path, _cfg, _weights = write_deepseek_r1_gguf(self.path("r1.gguf"))
        with models.import_gguf(path) as model:
            spec_path = model.save(self.path("a"))
            model.save(self.path("b.ndjson"))
        weights = models.import_weights(self.path("b.ndjson"))
        model = models.import_model(spec_path, weights=weights)
        self.addCleanup(model.close)
        self.assertIs(model.weights, weights)
        before = model.generate("hello", max_tokens=2, temperature=0)
        model.import_weights(self.path("a.ndjson"))
        self.assertEqual(model.generate("hello", max_tokens=2, temperature=0), before)
        # Weights without the graph's tensors are refused, and the old ones stay.
        ModelWriter().add_tensor("x", [1.0], shape=(1,)).write(self.path("bad.ndjson"))
        with self.assertRaisesRegex(GraphFormatError, "no tensor"):
            model.import_weights(self.path("bad.ndjson"))
        with self.assertRaisesRegex(GraphFormatError, "no tensor"):
            models.import_model(spec_path, weights=self.path("bad.ndjson"))
        self.assertIsInstance(model.generate("hello", max_tokens=2), str)
        with self.assertRaisesRegex(ValueError, "being read"):
            model.save(self.path("a.json"))

    def test_tekken_mistral_saved_and_imported_again(self):
        path, _cfg, _weights = write_tekken_gguf(
            self.path("nemo.gguf"), ["[INST]", "[/INST]", "[SYSTEM_PROMPT]", "[/SYSTEM_PROMPT]"])
        messages = [{"role": "system", "content": "be brief"},
                    {"role": "user", "content": "HelloWorld 2024 ok!"}]
        with models.import_gguf(path) as model:
            ids = model.graph().encode_chat(messages)
            answer = model.chat(messages, max_tokens=3, temperature=0)
            saved = model.save(self.path("nemo"))
        with models.import_model(saved) as again:
            graph = again.graph()
            self.assertEqual(graph.chat_template, "mistral-v7-tekken")
            self.assertEqual(again.tokenizer._pretokenizer_name, "tekken")
            self.assertEqual(graph.encode_chat(messages), ids)
            self.assertEqual(again.chat(messages, max_tokens=3, temperature=0), answer)

    def test_a_saved_model_loads_by_format_and_in_the_store(self):
        path, _cfg, _weights = write_deepseek_r1_gguf(self.path("r1.gguf"))
        with models.import_gguf(path) as model:
            answer = model.chat("hello", max_tokens=3, temperature=0)
            saved = model.save(self.path("saved", "r1"))
        llm = LanguageModel.from_file(saved, format="graph", temperature=0, max_tokens=3)
        self.addCleanup(llm.close)
        self.assertEqual(llm.chat("hello"), answer)
        with self.assertRaisesRegex(ValueError, "not a gguf"):
            LanguageModel.from_file(saved, format="gguf")
        store = ModelStore(self.path("store"))
        self.addCleanup(store.close)
        for format in (None, "graph"):
            with self.subTest(format=format):
                record = store.import_file(saved, format=format, model_id=f"r1-{format or 'auto'}")
                self.assertEqual(record.format, "graph")
                self.assertTrue(store.verify(record.id))
                bot = store.load(record.id, temperature=0, max_tokens=3)
                self.assertEqual(bot.chat("hello"), answer)
        # Any other .json file is not taken for a graph.
        with open(self.path("other.json"), "w") as handle:
            handle.write('{"format": "something-else"}')
        with self.assertRaisesRegex(ValueError, "not a graph"):
            LanguageModel.from_file(self.path("other.json"), format="graph")


if __name__ == "__main__":
    unittest.main()
