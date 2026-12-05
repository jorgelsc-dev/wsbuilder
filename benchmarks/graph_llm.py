"""Benchmark prefill and decode speed of a graph language model.

The model can be a ``model.json`` directory or a GGUF file. The benchmark
feeds a fixed Spanish chat prompt, decodes greedily and reports load time,
prefill tokens/s, time to first token (TTFT), decode tokens/s and the host load
average before and after the run::

    python benchmarks/graph_llm.py path/to/model.gguf --accel native --decode 32

Results depend on the machine and its current load; compare runs on the same
host. ``--src`` selects the wsbuilder sources to import, so the same command
can measure another checkout for an A/B comparison::

    python benchmarks/graph_llm.py path/to/model.gguf --src ../before/src
"""

import argparse
import inspect
import json
import os
import sys
import time

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src")

SYSTEM = (
    "Eres un asistente tecnico que responde siempre en espanol, con frases claras y "
    "breves. Trabajas para un equipo que mantiene un framework web escrito en Python "
    "con servidores HTTP/1.1, HTTP/2 y HTTP/3, WebSocket, una base de datos SQLite, "
    "una cache en memoria, metricas, registros en formato NDJSON y tareas en segundo "
    "plano. Cuando te pregunten por un error, explica primero la causa mas probable, "
    "despues como comprobarla y por ultimo como corregirla. Si no sabes algo, dilo sin "
    "inventar datos. No uses listas largas ni repitas la pregunta."
)
QUESTION = (
    "Un cliente se queja de que la primera respuesta de nuestro servidor tarda mucho "
    "cuando la conexion esta fria, pero las siguientes son rapidas. Que revisarias "
    "primero y por que?"
)


def _loadavg():
    try:
        return [round(value, 2) for value in os.getloadavg()]
    except (AttributeError, OSError):
        return None


def _encode(model):
    messages = [{"role": "user", "content": QUESTION}]
    if model.chat_template is None:
        return model.encode(f"{SYSTEM}\n\n{QUESTION}")
    options = {"system": SYSTEM}
    if "enable_thinking" in inspect.signature(model.encode_chat).parameters:
        options["enable_thinking"] = False
    return model.encode_chat(messages, **options)


def _argmax(logits, blocked):
    for index in blocked:
        logits[index] = float("-inf")
    return max(range(len(logits)), key=logits.__getitem__)


def _prefill(model, token_ids, cache):
    # Keep the script useful for an A/B checkout from before batched prefill.
    prefill = getattr(model, "_prefill", None)
    if prefill is not None:
        prefill(token_ids, cache)
        return
    for token_id in token_ids:
        model._step(token_id, cache.length, cache, False)


def measure(model, token_ids, decode):
    """Return timing counters for one deterministic prompt and generation."""
    if not token_ids:
        raise ValueError("the fixed prompt encoded to no tokens")
    if len(token_ids) + decode > model.max_context:
        raise ValueError(
            f"prompt ({len(token_ids)}) plus decode ({decode}) exceeds "
            f"max_context ({model.max_context})"
        )
    blocked = getattr(model, "_blocked_ids", ())
    cache = model.new_cache()
    started = time.perf_counter()
    _prefill(model, token_ids[:-1], cache)
    prefilled = time.perf_counter()
    logits = model.forward(token_ids[-1], cache.length, cache)
    token = _argmax(logits, blocked)
    first = time.perf_counter()
    generated = 1
    while generated < decode:
        logits = model.forward(token, cache.length, cache)
        token = _argmax(logits, blocked)
        generated += 1
    finished = time.perf_counter()
    prefill_seconds = prefilled - started
    decode_steps = generated - 1
    decode_seconds = finished - first
    return {
        "prompt_tokens": len(token_ids),
        "prefill_s": prefill_seconds,
        "prefill_tok_s": ((len(token_ids) - 1) / prefill_seconds
                          if len(token_ids) > 1 and prefill_seconds > 0 else None),
        "ttft_s": first - started,
        "decode_tokens": generated,
        "decode_s": decode_seconds,
        "decode_tok_s": (decode_steps / decode_seconds
                         if decode_steps and decode_seconds > 0 else None),
    }


def run(options):
    sys.path.insert(0, os.path.abspath(options.src))
    import wsbuilder.graph
    from wsbuilder.graph import GraphModel

    package = os.path.dirname(os.path.abspath(wsbuilder.graph.__file__))
    report = {
        "model": os.path.abspath(options.model),
        "src": os.path.dirname(package),
        "cpu_count": os.cpu_count(),
        "loadavg_before": _loadavg(),
    }
    started = time.perf_counter()
    model = GraphModel.load(options.model, accel=options.accel,
                            max_context=options.max_context)
    try:
        report["load_s"] = time.perf_counter() - started
        report["accel"] = model.accel_name
        report["max_context"] = model.max_context
        report.update(measure(model, _encode(model), options.decode))
    finally:
        model.close()
    report["loadavg_after"] = _loadavg()
    return report


def _format(value):
    if isinstance(value, float):
        return f"{value:.4f}" if value < 10 else f"{value:.1f}"
    return str(value)


def print_report(report):
    width = max(map(len, report))
    for name, value in report.items():
        print(f"{name.ljust(width)}  {_format(value)}")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("model", help="model.json, its directory or a GGUF file")
    parser.add_argument("--accel", default=None, help="auto, native, process or python")
    parser.add_argument("--decode", type=int, default=16,
                        help="number of tokens to decode (default: 16)")
    parser.add_argument("--max-context", type=int, default=None,
                        help="override the model context limit")
    parser.add_argument("--src", default=ROOT,
                        help="wsbuilder sources to import (default: ../src)")
    parser.add_argument("--json", metavar="PATH", help="also write JSON results")
    options = parser.parse_args(argv)
    if options.decode < 1:
        parser.error("--decode must be at least 1")
    report = run(options)
    print_report(report)
    if options.json:
        with open(options.json, "w", encoding="utf-8") as handle:
            json.dump(report, handle, indent=2)
            handle.write("\n")


if __name__ == "__main__":
    main()
