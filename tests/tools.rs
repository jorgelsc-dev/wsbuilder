//! Lectura de las llamadas a herramientas que escribe un modelo.

use wsbuilder::json::Json;
use wsbuilder::obj;
use wsbuilder::tools::{ChatPiece, ToolCall, ToolCallParser};

fn tools() -> Vec<Json> {
    let kind = |name: &str| obj!("type" => name);
    let maybe = obj!("anyOf" => Json::Array(vec![kind("integer"), kind("null")]));
    let either = obj!("type" => Json::Array(vec!["string".into(), "null".into()]));
    let properties = obj!(
        "text" => kind("string"), "int" => kind("integer"), "num" => kind("number"), "flag" => kind("boolean"),
        "list" => kind("array"), "map" => kind("object"), "maybe" => maybe, "either" => either, "free" => Json::object(),
    );
    let parameters = obj!("type" => "object", "properties" => properties);
    vec![obj!("type" => "function", "function" => obj!("name" => "f", "parameters" => parameters))]
}

/// El texto y las llamadas (nombre y argumentos), dando la respuesta en trozos de `step` letras.
fn read(template: &str, text: &str, step: usize) -> (String, Vec<(String, Json)>) {
    let mut parser = ToolCallParser::new(template, &tools()).unwrap();
    let letters: Vec<char> = text.chars().collect();
    let mut pieces: Vec<ChatPiece> = Vec::new();
    for part in letters.chunks(step) {
        pieces.extend(parser.push(&part.iter().collect::<String>()));
    }
    pieces.extend(parser.finish());
    let (mut out, mut calls) = (String::new(), Vec::new());
    for piece in pieces {
        match piece {
            ChatPiece::Text(text) => out.push_str(&text),
            ChatPiece::ToolCall(call) => calls.push((call.name, call.arguments)),
        }
    }
    assert_eq!(parser.calls(), calls.len());
    (out, calls)
}

/// Lo mismo, llegue como llegue.
fn read_as(template: &str, text: &str) -> (String, Vec<(String, Json)>) {
    let whole = read(template, text, usize::MAX);
    for step in 1..12 {
        assert_eq!(read(template, text, step), whole, "{step}");
    }
    whole
}

fn read_all(text: &str) -> (String, Vec<(String, Json)>) {
    read_as("seed-oss", text)
}

fn call(arguments: &str) -> String {
    format!("<seed:tool_call>\n<function=f>\n{arguments}</function>\n</seed:tool_call>")
}

fn argument(name: &str, value: &str) -> Json {
    let (text, calls) = read_all(&call(&format!("<parameter={name}>{value}</parameter>\n")));
    assert_eq!((text.as_str(), calls.len()), ("", 1));
    calls[0].1.get(name).unwrap().clone()
}

#[test]
fn text_and_calls_are_told_apart() {
    let think = "<seed:think>Puedo usar <seed:tool_call> o no.</seed:think>";
    let text = format!(
        "{think}\nLo miro.\n\n{}\n{}",
        call("<parameter=text>La Habana</parameter>\n<parameter=int>3</parameter>\n"),
        call("")
    );
    let (out, calls) = read_all(&text);
    assert_eq!(out, format!("{think}\nLo miro."));
    let first = obj!("text" => "La Habana", "int" => 3);
    assert_eq!(calls, [("f".to_string(), first), ("f".to_string(), Json::object())]);
    // Varias funciones en un mismo bloque.
    let (out, calls) =
        read_all("<seed:tool_call><function=a></function><function=b></function></seed:tool_call> y ya \n");
    assert_eq!((out.as_str(), calls.len()), (" y ya", 2));
}

#[test]
fn other_text_is_left_as_it_is() {
    for text in [
        "",
        " hola \n",
        "a < b y <seed:otra> \n\n<seed:tool",
        "<seed:think>sin acabar </seed:thin",
        " \n<seed:tool_call>\n<function=f>\n<parameter=int>3",
        "x \n<seed:tool_call>nada</function></seed:tool_call> \nz ",
        "<seed:tool_call>\n<function=></function>\n</seed:tool_call>",
        "<seed:tool_call>\n</seed:tool_call>\n",
    ] {
        assert_eq!(read_all(text), (text.to_string(), Vec::new()));
    }
}

#[test]
fn a_finished_call_counts_without_its_last_mark() {
    let (out, calls) = read_all("Voy.\n<seed:tool_call>\n<function=f>\n<parameter=int>3</parameter>\n</function>\n");
    assert_eq!(
        (out.as_str(), calls),
        ("Voy.", vec![("f".to_string(), obj!("int" => 3))])
    );
}

#[test]
fn arguments_may_carry_marks() {
    let text = "a</parameter> b </seed:tool_call>\n<function=g> ñ\n";
    assert_eq!(argument("text", text), Json::from(text));
}

#[test]
fn arguments_take_the_type_of_the_schema() {
    let json = |text: &str| Json::parse(text).unwrap();
    for (name, text, expected) in [
        ("text", "3", "\"3\""),
        ("text", "null", "\"null\""),
        ("text", " a ", "\" a \""),
        ("int", " 3\n", "3"),
        ("int", "3.0", "3"),
        ("int", "3.5", "\"3.5\""),
        ("int", "tres", "\"tres\""),
        ("num", "3", "3"),
        ("num", "-2.5e1", "-25.0"),
        ("flag", "True", "true"),
        ("flag", "false", "false"),
        ("list", "[1, \"a\"]", "[1, \"a\"]"),
        ("list", "['a', (1, 2.5), None,]", "[\"a\", [1, 2.5], null]"),
        ("list", "['a'", "\"['a'\""),
        (
            "map",
            "{'a': True, \"b\": {'c': 'd\\'\\n\\u00f1\\x41'}}",
            "{\"a\": true, \"b\": {\"c\": \"d'\\nñA\"}}",
        ),
        ("map", "{1: 2}", "\"{1: 2}\""),
        ("map", "[1]", "\"[1]\""),
        ("maybe", "None", "null"),
        ("maybe", "4", "4"),
        ("either", "null", "null"),
        ("either", "4", "\"4\""),
        ("free", "4", "4"),
        ("free", "rojo", "\"rojo\""),
        // No está en el esquema.
        ("otro", "4", "\"4\""),
    ] {
        assert_eq!(argument(name, text), json(expected), "{name} {text}");
    }
    let deep = format!("{}{}", "[".repeat(5000), "]".repeat(5000));
    assert_eq!(argument("list", &deep), Json::from(deep.as_str()));
}

#[test]
fn qwen3_calls_are_json() {
    let think = "<think>\nUso <tool_call> o no.\n</think>";
    let text = format!(
        "{think}\n\nVoy.\n<tool_call>\n{{\"name\": \"f\", \"arguments\": {{\"text\": \"a\\\"</tool_call>\", \"int\": 3}}}}\n\
         </tool_call>\n<tool_call>\n{{\"name\": \"g\", \"arguments\": {{}}}}\n</tool_call>\n"
    );
    let (out, calls) = read_as("qwen3", &text);
    assert_eq!(out, format!("{think}\n\nVoy."));
    let first = obj!("text" => "a\"</tool_call>", "int" => 3);
    assert_eq!(calls, [("f".to_string(), first), ("g".to_string(), Json::object())]);
    // Sin la última marca, pero acabada.
    let (_, calls) = read_as("qwen3", "<tool_call>\n{\"name\": \"g\"}\n");
    assert_eq!(calls, [("g".to_string(), Json::object())]);
    // Los tipos son los del esquema, aunque el modelo los ponga entre comillas.
    let quoted = "{\"text\": \"3\", \"int\": \"3\", \"num\": \"2.5\", \"flag\": \"true\", \"list\": \"[1]\", \"free\": \"3\", \"x\": \"3\", \"either\": \"null\", \"maybe\": \"no\"}";
    let (_, calls) = read_as(
        "qwen3",
        &format!("<tool_call>\n{{\"name\": \"f\", \"arguments\": {quoted}}}\n</tool_call>"),
    );
    let list = Json::Array(vec![1.into()]);
    let typed = obj!(
        "text" => "3", "int" => 3, "num" => 2.5, "flag" => true, "list" => list, "free" => "3", "x" => "3",
        "either" => "null", "maybe" => "no",
    );
    assert_eq!(calls, [("f".to_string(), typed)]);
    for text in [
        " hola \n",
        "<tool_call>\n{\"name\": \"f\", \"argum",
        "<tool_call>\nnada\n</tool_call> y más \n",
        "<tool_call>{\"name\": \"f\", \"arguments\": [1]}</tool_call>",
        "<tool_call>{\"arguments\": {}}</tool_call>",
        "<tool_call>{\"name\": \"f</tool_call>\n",
        "<seed:tool_call>\n<function=f>\n</function>\n</seed:tool_call>",
    ] {
        assert_eq!(read_as("qwen3", text), (text.to_string(), Vec::new()));
    }
}

#[test]
fn calls_travel_as_openai_json() {
    let call = ToolCall::new("f", obj!("a" => 1));
    assert!(call.id.starts_with("call_") && call.id != ToolCall::new("f", Json::object()).id);
    let json = call.to_json();
    assert_eq!(
        json.get("function"),
        Some(&obj!("name" => "f", "arguments" => "{\"a\":1}"))
    );
    assert_eq!(ToolCall::from_json(&json), Some(call));
    let bare = ToolCall::from_json(&obj!("name" => "g", "arguments" => "")).unwrap();
    assert_eq!((bare.name.as_str(), bare.arguments), ("g", Json::object()));
    assert_eq!(ToolCall::from_json(&obj!("function" => Json::object())), None);
    assert!(ToolCallParser::new("chatml", &[]).is_none());
}
