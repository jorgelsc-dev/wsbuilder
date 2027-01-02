//! Tokenizador BPE frente a tokenizaciones de referencia guardadas en
//! `tests/data/bpe` (pre-tokenizadores, encode/decode, errores y chat).

use wsbuilder::bpe::{
    format_qwen3_chat, pretokenize_gpt2, pretokenize_llama3, pretokenize_qwen2, pretokenize_seed, pretokenize_tekken,
    BPETokenizer, BpeOptions, BpeOverrides, ChatOptions, EncodeOptions, Pretokenizer, TokenizerError,
};
use wsbuilder::json::Json;

fn strings(value: &Json) -> Vec<String> {
    value
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_str().unwrap().to_string())
        .collect()
}

fn ids(value: &Json) -> Vec<u32> {
    value
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_i64().unwrap() as u32)
        .collect()
}

fn opt_id(value: Option<&Json>) -> Option<u32> {
    value.and_then(Json::as_i64).map(|v| v as u32)
}

fn overrides(spec: &Json) -> Result<BpeOverrides, TokenizerError> {
    let mut o = BpeOverrides::default();
    if let Some(Json::Str(name)) = spec.get("pretokenizer") {
        o.pretokenizer = Some(Pretokenizer::from_name(name)?);
    }
    if let Some(v) = spec.get("normalizer") {
        o.normalizer = Some(strings(v));
    }
    o.ignore_merges = spec.get("ignore_merges").and_then(Json::as_bool);
    o.add_bos_token = spec.get("add_bos_token").and_then(Json::as_bool);
    o.add_prefix_space = spec.get("add_prefix_space").and_then(Json::as_bool);
    if let Some(v) = spec.get("bos_token_id") {
        o.bos_token_id = Some(v.as_i64());
    }
    Ok(o)
}

fn options(spec: &Json) -> BpeOptions {
    let mut o = BpeOptions::default();
    if let Some(Json::Str(name)) = spec.get("pretokenizer") {
        o.pretokenizer = Pretokenizer::from_name(name).unwrap();
    }
    if let Some(v) = spec.get("normalizer") {
        o.normalizer = strings(v);
    }
    if let Some(Json::Array(items)) = spec.get("added_tokens") {
        o.added_tokens = items.clone();
    }
    o.bos_token_id = spec.get("bos_token_id").and_then(Json::as_i64);
    o.eos_token_id = spec.get("eos_token_id").and_then(Json::as_i64);
    o.add_bos_token = spec.get("add_bos_token").and_then(Json::as_bool).unwrap_or(false);
    o.add_eos_token = spec.get("add_eos_token").and_then(Json::as_bool).unwrap_or(false);
    o.add_prefix_space = spec.get("add_prefix_space").and_then(Json::as_bool).unwrap_or(false);
    if let Some(v) = spec.get("unused_token_ids") {
        o.unused_token_ids = v.as_array().unwrap().iter().map(|v| v.as_i64().unwrap()).collect();
    }
    o
}

fn build(entry: &Json) -> Result<BPETokenizer, TokenizerError> {
    let source = entry.get("source").unwrap();
    let spec = entry.get("overrides").unwrap();
    match entry.get("kind").and_then(Json::as_str).unwrap() {
        "json" => BPETokenizer::from_json(source, &overrides(spec)?),
        "gguf" => BPETokenizer::from_gguf_metadata(source, &overrides(spec)?),
        _ => {
            let vocab = source
                .get("vocab")
                .unwrap()
                .as_array()
                .unwrap()
                .iter()
                .map(|p| {
                    (
                        p.at(0).unwrap().as_str().unwrap().to_string(),
                        p.at(1).unwrap().as_i64().unwrap(),
                    )
                })
                .collect();
            let merges = wsbuilder::bpe::parse_merges(source.get("merges").unwrap())?;
            BPETokenizer::new(vocab, merges, options(spec))
        }
    }
}

fn check_error(error: TokenizerError, expected: &Json, context: &str) {
    let (kind, message) = match &error {
        TokenizerError::Value(m) => ("ValueError", m),
        TokenizerError::Type(m) => ("TypeError", m),
        TokenizerError::Io(m) => ("OSError", m),
    };
    assert_eq!(kind, expected.get("type").unwrap().as_str().unwrap(), "{context}");
    assert_eq!(message, expected.get("message").unwrap().as_str().unwrap(), "{context}");
}

fn pairs(tokens: Vec<(String, u32)>) -> Json {
    Json::Array(
        tokens
            .into_iter()
            .map(|(c, id)| Json::Array(vec![Json::Str(c), Json::Int(id as i64)]))
            .collect(),
    )
}

#[test]
fn tokenizers_match_reference_results() {
    let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/data/bpe");
    let expected = Json::parse(&std::fs::read_to_string(dir.join("expected.json")).unwrap()).unwrap();

    for case in expected.get("pretokenize").unwrap().as_array().unwrap() {
        let text = case.get("text").unwrap().as_str().unwrap();
        assert_eq!(
            pretokenize_qwen2(text),
            strings(case.get("qwen2").unwrap()),
            "qwen2 {text:?}"
        );
        assert_eq!(
            pretokenize_llama3(text),
            strings(case.get("llama3").unwrap()),
            "llama3 {text:?}"
        );
        assert_eq!(
            pretokenize_gpt2(text),
            strings(case.get("gpt2").unwrap()),
            "gpt2 {text:?}"
        );
        assert_eq!(
            pretokenize_tekken(text),
            strings(case.get("tekken").unwrap()),
            "tekken {text:?}"
        );
    }

    for (index, entry) in expected
        .get("tokenizers")
        .unwrap()
        .as_array()
        .unwrap()
        .iter()
        .enumerate()
    {
        let tok = match build(entry) {
            Ok(tok) => tok,
            Err(error) => {
                let wanted = entry
                    .get("error")
                    .unwrap_or_else(|| panic!("tokenizer {index}: {error}"));
                check_error(error, wanted, &format!("tokenizer {index}"));
                continue;
            }
        };
        let ctx = format!("tokenizer {index}");
        assert_eq!(tok.to_json().unwrap(), *entry.get("to_json").unwrap(), "{ctx}");
        assert_eq!(
            tok.vocab_size() as i64,
            entry.get("vocab_size").unwrap().as_i64().unwrap(),
            "{ctx}"
        );
        assert_eq!(
            pairs(tok.special_tokens()),
            *entry.get("special_tokens").unwrap(),
            "{ctx}"
        );
        assert_eq!(pairs(tok.added_tokens()), *entry.get("added_tokens").unwrap(), "{ctx}");
        assert_eq!(tok.bos_token_id, opt_id(entry.get("bos_token_id")), "{ctx}");
        assert_eq!(tok.eos_token_id, opt_id(entry.get("eos_token_id")), "{ctx}");
        assert_eq!(tok.pad_token_id, opt_id(entry.get("pad_token_id")), "{ctx}");
        assert_eq!(
            Some(tok.add_bos_token),
            entry.get("add_bos_token").unwrap().as_bool(),
            "{ctx}"
        );
        assert_eq!(
            Some(tok.add_eos_token),
            entry.get("add_eos_token").unwrap().as_bool(),
            "{ctx}"
        );
        assert_eq!(
            Some(tok.ignore_merges),
            entry.get("ignore_merges").unwrap().as_bool(),
            "{ctx}"
        );
        assert_eq!(
            Some(tok.add_prefix_space),
            entry.get("add_prefix_space").unwrap().as_bool(),
            "{ctx}"
        );
        // La copia por to_json codifica igual.
        let copy = BPETokenizer::from_json(&tok.to_json().unwrap(), &BpeOverrides::default()).unwrap();
        assert_eq!(copy.to_json().unwrap(), tok.to_json().unwrap(), "{ctx}");
        for item in entry.get("encodes").unwrap().as_array().unwrap() {
            let text = item.get("text").unwrap().as_str().unwrap();
            let flags: Vec<bool> = item
                .get("flags")
                .unwrap()
                .as_array()
                .unwrap()
                .iter()
                .map(|f| f.as_bool().unwrap())
                .collect();
            let opts = EncodeOptions {
                add_special_tokens: flags[0],
                allow_special: flags[1],
                split_added_tokens: flags[2],
            };
            match tok.encode_with(text, &opts) {
                Ok(got) => {
                    let want = ids(item
                        .get("ids")
                        .unwrap_or_else(|| panic!("{ctx} {text:?} {flags:?}: {got:?}")));
                    assert_eq!(got, want, "{ctx} {text:?} {flags:?}");
                    if !flags[0] {
                        assert_eq!(copy.encode_with(text, &opts).unwrap(), want, "{ctx} copy {text:?}");
                    }
                    assert_eq!(
                        tok.decode(&got, false).unwrap(),
                        item.get("decoded").unwrap().as_str().unwrap()
                    );
                    assert_eq!(
                        tok.decode(&got, true).unwrap(),
                        item.get("decoded_skip").unwrap().as_str().unwrap()
                    );
                }
                Err(error) => {
                    let want = item.get("error").unwrap_or_else(|| panic!("{ctx} {text:?}: {error}"));
                    assert_eq!(error.to_string(), want.as_str().unwrap(), "{ctx} {text:?}");
                }
            }
        }
        for item in entry.get("decodes").unwrap().as_array().unwrap() {
            let list = ids(item.get("ids").unwrap());
            assert_eq!(
                tok.decode(&list, false).unwrap(),
                item.get("text").unwrap().as_str().unwrap(),
                "{ctx} {list:?}"
            );
            assert_eq!(
                tok.decode(&list, true).unwrap(),
                item.get("skip").unwrap().as_str().unwrap(),
                "{ctx}"
            );
            let mut stream = tok.stream_decoder(false);
            let mut pieces: Vec<String> = list.iter().map(|id| stream.push(*id).unwrap()).collect();
            pieces.push(stream.flush());
            assert_eq!(pieces, strings(item.get("stream").unwrap()), "{ctx} stream {list:?}");
        }
    }

    for entry in expected.get("errors").unwrap().as_array().unwrap() {
        let error = build(entry)
            .err()
            .unwrap_or_else(|| panic!("no error for {}", entry.dump()));
        check_error(
            error,
            entry.get("error").unwrap(),
            &entry.get("overrides").unwrap().dump(),
        );
    }

    let main = BPETokenizer::from_json(
        &expected
            .get("tokenizers")
            .unwrap()
            .at(0)
            .unwrap()
            .get("source")
            .unwrap()
            .clone(),
        &BpeOverrides::default(),
    )
    .unwrap();
    for item in expected.get("chats").unwrap().as_array().unwrap() {
        let messages = item.get("messages").unwrap().as_array().unwrap();
        let spec = item.get("options").unwrap();
        let mut options = ChatOptions::default();
        if let Some(v) = spec.get("add_generation_prompt") {
            options.add_generation_prompt = v.as_bool().unwrap();
        }
        if let Some(v) = spec.get("enable_thinking") {
            options.enable_thinking = v.as_bool().unwrap();
        }
        options.system = spec.get("system").and_then(Json::as_str).map(str::to_string);
        match format_qwen3_chat(messages, &options) {
            Ok(prompt) => {
                assert_eq!(prompt, item.get("prompt").unwrap().as_str().unwrap(), "{}", item.dump());
                let got = main.encode_chat(messages, &options).unwrap();
                assert_eq!(got, ids(item.get("ids").unwrap()), "{}", item.dump());
            }
            Err(error) => check_error(error, item.get("error").unwrap(), &item.dump()),
        }
    }

    let pretrained = Json::parse(&std::fs::read_to_string(dir.join("pretrained.json")).unwrap()).unwrap();
    let tok = BPETokenizer::from_pretrained_dir(dir.join("pretrained"), &BpeOverrides::default()).unwrap();
    assert_eq!(tok.bos_token_id, opt_id(pretrained.get("bos")));
    assert_eq!(tok.eos_token_id, opt_id(pretrained.get("eos")));
    assert_eq!(tok.pad_token_id, opt_id(pretrained.get("pad")));
    assert_eq!(Some(tok.add_bos_token), pretrained.get("add_bos").unwrap().as_bool());
    assert_eq!(Some(tok.add_eos_token), pretrained.get("add_eos").unwrap().as_bool());
    let opts = EncodeOptions {
        add_special_tokens: true,
        ..EncodeOptions::default()
    };
    assert_eq!(
        tok.encode_with("hola", &opts).unwrap(),
        ids(pretrained.get("ids").unwrap())
    );
}

/// La división de Seed, con lo que da su regex en la biblioteca `tokenizers`: los saltos
/// de línea van aparte de los signos.
#[test]
fn seed_splits_like_its_regex() {
    let cases: [(&str, &[&str]); 5] = [
        (
            "Hola, ¿qué tal?\n\n¡Bien!\r\n",
            &["Hola", ",", " ¿", "qué", " tal", "?", "\n\n", "¡Bien", "!", "\r\n"],
        ),
        (
            "I'LL pay 2024!!\n",
            &["I", "'LL", " pay", " ", "2", "0", "2", "4", "!!", "\n"],
        ),
        (
            "fn f() {\n    x;\n}\n",
            &["fn", " f", "()", " {", "\n", "   ", " x", ";", "\n", "}", "\n"],
        ),
        (" ...\n\n  a  ", &[" ...", "\n\n", " ", " a", "  "]),
        ("中文。\n日本", &["中文", "。", "\n", "日本"]),
    ];
    for (text, pieces) in cases {
        assert_eq!(pretokenize_seed(text), pieces, "{text:?}");
    }
    // Su `tokenizer.json` se escribe y se vuelve a leer.
    let options = BpeOptions {
        pretokenizer: Pretokenizer::Seed,
        ..BpeOptions::default()
    };
    let tokenizer = BPETokenizer::new(vec![("a".into(), 0)], Vec::new(), options).unwrap();
    let json = tokenizer.to_json().unwrap();
    let read = BPETokenizer::from_json(&json, &BpeOverrides::default()).unwrap();
    assert_eq!(read.to_json().unwrap().dump(), json.dump());
}

/// Los textos de `qwen3_tools.json` los da la plantilla Jinja del modelo.
#[test]
fn qwen3_tools_follow_their_template() {
    let cases = Json::parse(include_str!("data/qwen3_tools.json")).unwrap();
    for case in cases.as_array().unwrap() {
        let options = ChatOptions {
            enable_thinking: case.get("thinking").unwrap().as_bool().unwrap(),
            tools: case.get("tools").unwrap().as_array().unwrap().to_vec(),
            ..ChatOptions::default()
        };
        let messages = case.get("messages").unwrap().as_array().unwrap();
        let prompt = format_qwen3_chat(messages, &options).unwrap();
        assert_eq!(prompt, case.get("text").unwrap().as_str().unwrap(), "{}", case.dump());
    }
}

/// Lo mismo con la plantilla oficial de Qwen3-Coder, que no razona: la opción no cambia nada.
#[test]
fn qwen3_coder_tools_follow_their_template() {
    let cases = Json::parse(include_str!("data/qwen3_coder_tools.json")).unwrap();
    for (index, case) in cases.as_array().unwrap().iter().enumerate() {
        let options = ChatOptions {
            enable_thinking: index % 2 == 0,
            tools: case.get("tools").unwrap().as_array().unwrap().to_vec(),
            coder: true,
            ..ChatOptions::default()
        };
        let messages = case.get("messages").unwrap().as_array().unwrap();
        let prompt = format_qwen3_chat(messages, &options).unwrap();
        assert_eq!(prompt, case.get("text").unwrap().as_str().unwrap(), "{}", case.dump());
    }
    let options = ChatOptions {
        tools: vec![Json::object()],
        coder: true,
        ..ChatOptions::default()
    };
    assert!(format_qwen3_chat(&[], &options).is_err());
}
