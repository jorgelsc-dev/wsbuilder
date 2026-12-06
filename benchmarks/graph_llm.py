"""Speed of a graph language model (``model.json`` directory or ``.gguf``).

Feeds a fixed Spanish chat prompt (a system prompt and a question, about 200
tokens) with greedy decoding and reports the load time, the prefill and decode
speeds and the time to the first token. With ``--turns 2`` or more, each
following turn adds the previous answer and a new question and measures the
time to the first token with ``cache=`` (the key/value cache of the previous
turn, reusing the shared prefix) next to a run from scratch::

    python benchmarks/graph_llm.py path/to/model.gguf --accel native --decode 16 --turns 2

The numbers depend on the machine and its load (the load average is printed
before and after); compare runs on the same host only. ``--src`` picks the
wsbuilder sources to measure (default: the ``src`` next to this script), so
another checkout gives the "before"::

    python benchmarks/graph_llm.py path/to/model.gguf --src ../other-checkout/src

Versions without ``cache=`` still run the first turn. ``--fast`` loads the
model with ``fast=True`` (the inexact int8 products of the native backend);
the first answer's token ids go to the JSON report, so two runs can be
compared for agreement.
"""

import argparse
import inspect
import json
import os
import sys
import time

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src")

SYSTEM = (
    "Eres un asistente técnico que responde siempre en español, con frases claras y "
    "breves. Trabajas para un equipo que mantiene un framework web escrito en Python "
    "con servidores HTTP/1.1, HTTP/2 y HTTP/3, WebSocket, una base de datos SQLite, "
    "una caché en memoria, métricas, registros en formato NDJSON y tareas en segundo "
    "plano. Cuando te pregunten por un error, explica primero la causa más probable, "
    "después cómo comprobarla y por último cómo corregirla. Si no sabes algo, dilo sin "
    "inventar datos. No uses listas largas ni repitas la pregunta. Si la respuesta "
    "necesita código, escribe solo el fragmento imprescindible y explica qué hace cada "
    "parte en una línea."
)
QUESTIONS = [
    "Un cliente se queja de que la primera respuesta de nuestro servidor tarda mucho "
    "cuando la conexión está fría, pero las siguientes son rápidas. ¿Qué revisarías "
    "primero y por qué?",
    "¿Y si el problema solo aparece cuando el servidor usa TLS?",
    "Resume en dos frases lo que hemos hablado.",
    "¿Qué métrica añadirías para detectarlo antes?",
]


def _argmax(logits, blocked):
    for index in blocked:
        logits[index] = float("-inf")
    return max(range(len(logits)), key=logits.__getitem__)


def _prefill(model, token_ids, cache):
    if hasattr(model, "_prefill"):
        model._prefill(token_ids, cache)
    else:  # versions without batched prefill
        for token_id in token_ids:
            model.forward(token_id, cache.length, cache)


def _encode(model, messages, repeat=1):
    system = "\n\n".join([SYSTEM] * repeat)
    if model.chat_template is None:
        text = system + "\n\n" + "\n\n".join(message["content"] for message in messages)
        return model.encode(text)
    options = {"system": system}
    if "enable_thinking" in inspect.signature(model.encode_chat).parameters:
        options["enable_thinking"] = False
    return model.encode_chat(messages, **options)


def first_turn(model, ids, decode):
    """Prefill, first token and greedy decode, timed step by step."""
    blocked = getattr(model, "_blocked_ids", ())
    cache = model.new_cache()
    start = time.perf_counter()
    _prefill(model, ids[:-1], cache)
    prefilled = time.perf_counter()
    token = _argmax(model.forward(ids[-1], cache.length, cache), blocked)
    first = time.perf_counter()
    answer = [token]
    while len(answer) < decode and cache.length < model.max_context:
        token = _argmax(model.forward(token, cache.length, cache), blocked)
        answer.append(token)
    done = time.perf_counter()
    prefill_s = prefilled - start
    steps = len(answer) - 1
    return cache, answer, {
        "prompt_tokens": len(ids),
        "prefill_s": prefill_s,
        "prefill_tok_s": (len(ids) - 1) / prefill_s if prefill_s > 0 else None,
        "ttft_s": first - start,
        "decode_tokens": len(answer),
        "decode_tok_s": steps / (done - first) if steps and done > first else None,
    }


def _first_token(model, ids, cache):
    """Time to the first token through ``_pieces`` (one generated token)."""
    state = {}
    options = {"max_tokens": 1, "temperature": 0}
    if cache is not None:
        options["cache"] = cache
    start = time.perf_counter()
    for _piece in model._pieces(ids, state, **options):
        pass
    return time.perf_counter() - start, state


def next_turn(model, ids, cache, decode, cold):
    result = {"prompt_tokens": len(ids)}
    if cold:
        result["ttft_cold_s"] = _first_token(model, ids, None)[0]
    seconds, state = _first_token(model, ids, cache)
    result["ttft_cached_s"] = seconds
    result["cached_tokens"] = state["cached_tokens"]
    result["computed_tokens"] = len(ids) - state["cached_tokens"]
    if cold and seconds > 0:
        result["speedup"] = result["ttft_cold_s"] / seconds
    # The answer for the next turn, continuing in the same cache.
    tokens = state.get("tokens", list(ids))
    if len(tokens) > len(ids) and decode > 1:
        state = {}
        for _piece in model._pieces(tokens, state, cache=cache, max_tokens=decode - 1,
                                    temperature=0):
            pass
        tokens = state.get("tokens", tokens)
    return tokens[len(ids):], result


def _loadavg():
    try:
        return [round(value, 2) for value in os.getloadavg()]
    except (AttributeError, OSError):
        return None


def _format(value):
    if isinstance(value, float):
        return f"{value:.4f}" if value < 10 else f"{value:.1f}"
    return str(value)


def run(args):
    sys.path.insert(0, os.path.abspath(args.src))
    import wsbuilder.graph
    from wsbuilder.graph import GraphModel

    package = os.path.dirname(os.path.abspath(wsbuilder.graph.__file__))
    report = {"model": os.path.abspath(args.model), "src": os.path.dirname(package),
              "cpu_count": os.cpu_count(), "loadavg_before": _loadavg()}
    options = {"fast": True} if args.fast else {}
    start = time.perf_counter()
    model = GraphModel.load(args.model, accel=args.accel, max_context=args.max_context,
                            **options)
    try:
        report["load_s"] = time.perf_counter() - start
        report["accel"] = getattr(model, "accel_name", None)
        report["fast"] = bool(getattr(model, "fast", False))
        report["max_context"] = model.max_context
        messages = [{"role": "user", "content": QUESTIONS[0]}]
        ids = _encode(model, messages, args.system_repeat)
        cache, answer, report["turn1"] = first_turn(model, ids, args.decode)
        report["answer_ids"] = list(answer)
        if model.tokenizer is not None:
            report["answer_text"] = model.tokenizer.decode(answer)
        report["turns"] = []
        supports_cache = "cache" in inspect.signature(model._pieces).parameters
        if args.turns > 1 and not supports_cache:
            report["note"] = "this version has no cache=; only the first turn ran"
        for turn in range(2, args.turns + 1 if supports_cache else 1):
            text = model.tokenizer.decode(answer) if model.tokenizer is not None else ""
            messages = messages + [
                {"role": "assistant", "content": text},
                {"role": "user", "content": QUESTIONS[(turn - 1) % len(QUESTIONS)]},
            ]
            ids = _encode(model, messages, args.system_repeat)
            if len(ids) + args.decode > model.max_context:
                report["note"] = f"turn {turn} would exceed max_context; stopped"
                break
            answer, result = next_turn(model, ids, cache, args.decode, not args.skip_cold)
            result["turn"] = turn
            report["turns"].append(result)
    finally:
        model.close()
    report["loadavg_after"] = _loadavg()
    return report


def print_report(report):
    rows = [("model", report["model"]), ("src", report["src"]),
            ("accel", report.get("accel")), ("fast", report.get("fast")),
            ("cpu_count", report["cpu_count"]), ("max_context", report.get("max_context")),
            ("loadavg_before", report["loadavg_before"]),
            ("loadavg_after", report["loadavg_after"]), ("load_s", report.get("load_s"))]
    rows += [(f"turn1.{key}", value) for key, value in report.get("turn1", {}).items()]
    for result in report.get("turns", []):
        rows += [(f"turn{result['turn']}.{key}", value) for key, value in result.items()
                 if key != "turn"]
    if "answer_text" in report:
        rows.append(("answer_text", repr(report["answer_text"][:80])))
    if "note" in report:
        rows.append(("note", report["note"]))
    width = max(len(name) for name, _value in rows)
    for name, value in rows:
        print(f"{name.ljust(width)}  {_format(value)}")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("model", help="model.json, its directory or a .gguf file")
    parser.add_argument("--accel", default=None, help="auto, native, process or python")
    parser.add_argument("--fast", action="store_true",
                        help="int8 products (fast=True; not bit-identical to the exact mode)")
    parser.add_argument("--decode", type=int, default=16, help="tokens to generate per turn")
    parser.add_argument("--turns", type=int, default=1, help="chat turns (2+ uses cache=)")
    parser.add_argument("--max-context", type=int, default=None, help="max_context of the model")
    parser.add_argument("--system-repeat", type=int, default=1, metavar="N",
                        help="repeat the system prompt N times (longer prompts)")
    parser.add_argument("--skip-cold", action="store_true",
                        help="do not time the later turns from scratch")
    parser.add_argument("--src", default=ROOT,
                        help="wsbuilder sources to import (default: ../src of this script)")
    parser.add_argument("--json", metavar="PATH", help="also write the results as JSON")
    args = parser.parse_args(argv)
    if args.decode < 1 or args.turns < 1 or args.system_repeat < 1:
        parser.error("--decode, --turns and --system-repeat must be at least 1")
    report = run(args)
    print_report(report)
    if args.json:
        with open(args.json, "w", encoding="utf-8") as handle:
            json.dump(report, handle, indent=2)
            handle.write("\n")


if __name__ == "__main__":
    main()
