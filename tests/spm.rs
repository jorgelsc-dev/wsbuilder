//! Tokenizador SentencePiece frente a tokenizaciones de referencia guardadas
//! en `tests/data/spm`.

use wsbuilder::bpe::{EncodeOptions, TokenizerError};
use wsbuilder::json::Json;
use wsbuilder::spm::{SentencePieceTokenizer, SpmOverrides};

fn ids(value: &Json) -> Vec<u32> {
    value
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_i64().unwrap() as u32)
        .collect()
}

fn strings(value: &Json) -> Vec<String> {
    value
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_str().unwrap().to_string())
        .collect()
}

#[test]
fn sentencepiece_matches_reference_results() {
    let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/data/spm");
    let expected = Json::parse(&std::fs::read_to_string(dir.join("expected.json")).unwrap()).unwrap();
    for (index, case) in expected.get("cases").unwrap().as_array().unwrap().iter().enumerate() {
        let ctx = format!("case {index}");
        let tok = SentencePieceTokenizer::from_gguf_metadata(case.get("metadata").unwrap(), &SpmOverrides::default())
            .unwrap();
        assert_eq!(tok.to_json(), *case.get("to_json").unwrap(), "{ctx}");
        let specials: Vec<Json> = tok
            .special_tokens()
            .into_iter()
            .map(|(t, id)| Json::Array(vec![Json::Str(t), Json::Int(id as i64)]))
            .collect();
        assert_eq!(Json::Array(specials), *case.get("special_tokens").unwrap(), "{ctx}");
        let copy = SentencePieceTokenizer::from_json_bytes(tok.to_json().dump().as_bytes()).unwrap();
        for item in case.get("encodes").unwrap().as_array().unwrap() {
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
                    let want = ids(item.get("ids").unwrap_or_else(|| panic!("{ctx} {text:?}: {got:?}")));
                    assert_eq!(got, want, "{ctx} {text:?} {flags:?}");
                    assert_eq!(copy.encode_with(text, &opts).unwrap(), want, "{ctx} copy");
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
        for item in case.get("decodes").unwrap().as_array().unwrap() {
            let list = ids(item.get("ids").unwrap());
            assert_eq!(
                tok.decode(&list, false).unwrap(),
                item.get("text").unwrap().as_str().unwrap(),
                "{ctx}"
            );
            assert_eq!(
                tok.decode(&list, true).unwrap(),
                item.get("skip").unwrap().as_str().unwrap(),
                "{ctx}"
            );
            let mut stream = tok.stream_decoder(false);
            let mut pieces: Vec<String> = list.iter().map(|id| stream.push(*id).unwrap()).collect();
            pieces.push(stream.flush());
            assert_eq!(pieces, strings(item.get("stream").unwrap()), "{ctx} {list:?}");
        }
    }
    for entry in expected.get("errors").unwrap().as_array().unwrap() {
        let data = entry.get("data").unwrap();
        let result = match entry.get("kind").unwrap().as_str().unwrap() {
            "gguf" => SentencePieceTokenizer::from_gguf_metadata(data, &SpmOverrides::default()),
            _ => SentencePieceTokenizer::from_json(data),
        };
        let error = result
            .err()
            .unwrap_or_else(|| panic!("no error for {}", entry.get("error").unwrap().dump()));
        let (kind, message) = match &error {
            TokenizerError::Value(m) => ("ValueError", m),
            TokenizerError::Type(m) => ("TypeError", m),
            TokenizerError::Io(m) => ("OSError", m),
        };
        let want = entry.get("error").unwrap();
        assert_eq!(kind, want.get("type").unwrap().as_str().unwrap());
        assert_eq!(message, want.get("message").unwrap().as_str().unwrap());
    }
}
