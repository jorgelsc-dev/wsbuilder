//! Modelo de lenguaje a nivel de byte frente a resultados de referencia
//! guardados en `tests/data/ia_lm` (pesos, generación y NDJSON, bit a bit).

use wsbuilder::ia_lm::{
    format_chat, sample_token, ByteLanguageModel, GenerateOptions, LmEpoch, LmFitOptions, NativeBackend, SampleOptions,
};
use wsbuilder::json::Json;
use wsbuilder::pyrandom::PyRandom;

fn floats(value: &Json) -> Vec<f64> {
    value.as_array().unwrap().iter().map(|v| v.as_f64().unwrap()).collect()
}

fn matrix(value: &Json) -> Vec<Vec<f64>> {
    value.as_array().unwrap().iter().map(floats).collect()
}

fn check_weights(model: &ByteLanguageModel, expected: &Json, what: &str) {
    assert_eq!(
        model.embeddings,
        matrix(expected.get("embeddings").unwrap()),
        "{what} embeddings"
    );
    let layers = expected.get("layers").unwrap().as_array().unwrap();
    assert_eq!(model.layers.len(), layers.len());
    for (index, (layer, wanted)) in model.layers.iter().zip(layers).enumerate() {
        assert_eq!(layer.0, matrix(wanted.at(0).unwrap()), "{what} layer {index} weights");
        assert_eq!(layer.1, floats(wanted.at(1).unwrap()), "{what} layer {index} biases");
    }
    assert_eq!(
        model.output_weights,
        matrix(expected.get("output_weights").unwrap()),
        "{what} output"
    );
    assert_eq!(
        model.output_biases,
        floats(expected.get("output_biases").unwrap()),
        "{what} output biases"
    );
}

fn history(value: &Json) -> Vec<LmEpoch> {
    value
        .as_array()
        .unwrap()
        .iter()
        .map(|e| LmEpoch {
            epoch: e.get("epoch").unwrap().as_i64().unwrap(),
            loss: e.get("loss").unwrap().as_f64().unwrap(),
            learning_rate: e.get("learning_rate").and_then(Json::as_f64),
        })
        .collect()
}

fn options(spec: &Json) -> GenerateOptions {
    GenerateOptions {
        max_tokens: spec.get("max_tokens").and_then(Json::as_i64),
        temperature: spec.get("temperature").and_then(Json::as_f64),
        top_k: spec.get("top_k").and_then(Json::as_i64),
        top_p: spec.get("top_p").and_then(Json::as_f64),
        repeat_penalty: spec.get("repeat_penalty").and_then(Json::as_f64),
        stop: match spec.get("stop") {
            Some(Json::Str(s)) => Some(vec![s.clone()]),
            Some(Json::Array(items)) => Some(items.iter().map(|s| s.as_str().unwrap().to_string()).collect()),
            _ => None,
        },
        seed: spec.get("seed").and_then(Json::as_i64),
    }
}

#[test]
fn byte_language_model_matches_reference_results() {
    let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/data/ia_lm");
    let expected = Json::parse(&std::fs::read_to_string(dir.join("expected.json")).unwrap()).unwrap();
    let mut model = ByteLanguageModel::new(5, 4, &[8, 6], Some(7)).unwrap();
    check_weights(&model, expected.get("initial").unwrap(), "initial");
    let texts = ["hola mundo", "hola amigo ñ", "adiós 😀"];
    let fit = LmFitOptions {
        epochs: 3,
        learning_rate: 0.08,
        decay: 0.8,
        seed: Some(11),
        ..LmFitOptions::default()
    };
    assert_eq!(
        model.fit(&texts, &fit).unwrap(),
        history(expected.get("history").unwrap())
    );
    let conversations = vec![vec![
        wsbuilder::obj!("role" => "user", "content" => "hola"),
        wsbuilder::obj!("role" => "assistant", "content" => "buenas"),
    ]];
    let fit = LmFitOptions {
        epochs: 2,
        seed: Some(5),
        shuffle: false,
        ..LmFitOptions::default()
    };
    assert_eq!(
        model.fit_chat(&conversations, &fit).unwrap(),
        history(expected.get("chat_history").unwrap())
    );
    check_weights(&model, expected.get("trained").unwrap(), "trained");
    assert_eq!(
        model.trained_bytes as i64,
        expected.get("trained_bytes").unwrap().as_i64().unwrap()
    );
    assert_eq!(
        model.perplexity("hola mundo"),
        expected.get("perplexity").unwrap().as_f64().unwrap()
    );
    assert_eq!(model.describe(), *expected.get("describe").unwrap());
    assert_eq!(model.to_string(), expected.get("repr").unwrap().as_str().unwrap());

    for item in expected.get("generations").unwrap().as_array().unwrap() {
        let prompt = item.get("prompt").unwrap().as_str().unwrap();
        let generation = model
            .generate_full(prompt, &options(item.get("options").unwrap()))
            .unwrap();
        assert_eq!(
            generation.text,
            item.get("text").unwrap().as_str().unwrap(),
            "{}",
            item.dump()
        );
        assert_eq!(
            generation.finish_reason,
            item.get("finish_reason").unwrap().as_str().unwrap(),
            "{}",
            item.dump()
        );
        assert_eq!(
            generation.completion_tokens as i64,
            item.get("completion_tokens").unwrap().as_i64().unwrap()
        );
    }
    let user = [wsbuilder::obj!("role" => "user", "content" => "hola")];
    let chat_options = GenerateOptions {
        seed: Some(9),
        max_tokens: Some(30),
        ..GenerateOptions::default()
    };
    assert_eq!(
        model.chat(&user, &chat_options).unwrap(),
        expected.get("chat").unwrap().as_str().unwrap()
    );

    let defaults = GenerateOptions {
        temperature: Some(0.9),
        seed: Some(3),
        ..GenerateOptions::default()
    };
    let backend = NativeBackend::new(model.clone(), defaults);
    let complete = backend.complete(
        "hola",
        &GenerateOptions {
            max_tokens: Some(12),
            ..GenerateOptions::default()
        },
    );
    assert_eq!(complete.unwrap().to_json(), *expected.get("backend_complete").unwrap());
    let chat = backend.chat(
        &user,
        &GenerateOptions {
            stop: Some(vec!["x".into()]),
            max_tokens: Some(30),
            ..GenerateOptions::default()
        },
    );
    assert_eq!(chat.unwrap().to_json(), *expected.get("backend_chat").unwrap());
    let messages = [
        wsbuilder::obj!("role" => "system", "content" => Json::Null),
        wsbuilder::obj!("role" => "tool", "content" => 5),
    ];
    assert_eq!(
        format_chat(&messages, true).unwrap(),
        expected.get("format_chat").unwrap().as_str().unwrap()
    );

    for item in expected.get("samples").unwrap().as_array().unwrap() {
        let mut probs = floats(item.get("probs").unwrap());
        let spec = item.get("options").unwrap();
        let recent: Vec<usize> = spec
            .get("recent")
            .unwrap()
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_i64().unwrap() as usize)
            .collect();
        let options = SampleOptions {
            temperature: spec.get("temperature").unwrap().as_f64().unwrap(),
            top_k: spec.get("top_k").and_then(Json::as_i64),
            top_p: spec.get("top_p").and_then(Json::as_f64),
            recent: &recent,
            repeat_penalty: spec.get("repeat_penalty").and_then(Json::as_f64),
        };
        let mut rng = PyRandom::from_i64(item.get("seed").unwrap().as_i64().unwrap());
        let token = sample_token(&mut probs, &mut rng, &options);
        assert_eq!(
            token as i64,
            item.get("token").unwrap().as_i64().unwrap(),
            "{}",
            item.dump()
        );
        assert_eq!(probs, floats(item.get("after").unwrap()), "{}", item.dump());
    }

    // NDJSON: mismos bytes que los de referencia, y el fichero F32 se lee igual.
    let ours = model.to_model("F64", Some("tiny")).unwrap().to_bytes().unwrap();
    assert!(
        ours == std::fs::read(dir.join("model_f64.ndjson")).unwrap(),
        "F64 NDJSON bytes differ"
    );
    let ours = model.to_model("F32", None).unwrap().to_bytes().unwrap();
    assert!(
        ours == std::fs::read(dir.join("model_f32.ndjson")).unwrap(),
        "F32 NDJSON bytes differ"
    );
    let loaded = ByteLanguageModel::load(dir.join("model_f32.ndjson")).unwrap();
    let wanted = Json::parse(&std::fs::read_to_string(dir.join("loaded.json")).unwrap()).unwrap();
    let text = loaded
        .generate(
            "hola",
            &GenerateOptions {
                seed: Some(1),
                ..GenerateOptions::default()
            },
        )
        .unwrap();
    assert_eq!(text, wanted.get("text").unwrap().as_str().unwrap());
    assert_eq!(loaded.history, history(wanted.get("history").unwrap()));
}

#[test]
fn trains_in_a_background_task() {
    use std::sync::{Arc, Mutex};
    use wsbuilder::ia_lm::{submit_lm_training_task, LmTrainingData, LmTrainingOptions};
    let manager = wsbuilder::tasks::TaskManager::new(2, 10);
    let model = Arc::new(Mutex::new(ByteLanguageModel::new(3, 3, &[8], Some(1)).unwrap()));
    let data = LmTrainingData::Texts(vec!["abc".into(), "abd".into()]);
    let options = LmTrainingOptions {
        epochs: 3,
        seed: Some(2),
        ..LmTrainingOptions::default()
    };
    let handle = submit_lm_training_task(&manager, model.clone(), data, options, "lm-train", "ia", None).unwrap();
    let result = handle.result(Some(std::time::Duration::from_secs(30))).unwrap();
    assert_eq!(result.as_array().unwrap().len(), 3);
    let meta = handle.metadata();
    assert_eq!(meta.get("module").unwrap().as_str(), Some("wsbuilder.ia_lm"));
    assert_eq!(meta.get("epoch").unwrap().as_i64(), Some(3));
    assert_eq!(model.lock().unwrap().history.len(), 3);
    manager.close(std::time::Duration::from_secs(1));
}
