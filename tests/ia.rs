//! IA: entrenamiento, guardado y rasgos idénticos a los resultados de
//! referencia guardados en `tests/data/ia`, bit a bit.

use std::path::{Path, PathBuf};

use wsbuilder::ia::{
    audio_features, describe_data, evaluate_errors, load_wav, DataSet, FitOptions, HashingTextVectorizer,
    NeuralNetwork, DEFAULT_CONFIDENCE,
};
use wsbuilder::json::Json;
use wsbuilder::ndjson_model::{ModelReader, ModelWriter};
use wsbuilder::predicts::{matinv, Predictor};
use wsbuilder::weights::TensorArray;

fn bits(values: &[f64]) -> Vec<i64> {
    values.iter().map(|v| v.to_bits() as i64).collect()
}

fn ints(value: &Json) -> Vec<i64> {
    value.as_array().unwrap().iter().map(|v| v.as_i64().unwrap()).collect()
}

fn floats(value: &Json) -> Vec<f64> {
    value.as_array().unwrap().iter().map(|v| v.as_f64().unwrap()).collect()
}

fn matrix(value: &Json) -> Vec<Vec<f64>> {
    value.as_array().unwrap().iter().map(floats).collect()
}

fn fixtures() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/data/ia")
}

fn build(case: &Json) -> NeuralNetwork {
    let mut net = NeuralNetwork::new(
        Some(case.get("seed").unwrap().as_i64().unwrap() as u64),
        case.get("lr").unwrap().as_f64().unwrap(),
        case.get("loss").unwrap().as_str().unwrap(),
        case.get("task").unwrap().as_str().unwrap(),
        0.5,
    )
    .unwrap();
    for layer in case.get("layers").unwrap().as_array().unwrap() {
        let units = layer.at(0).unwrap().as_i64().unwrap() as usize;
        let inputs = layer.at(1).unwrap().as_i64().map(|v| v as usize);
        net.add_dense(units, inputs, layer.at(2).unwrap().as_str().unwrap())
            .unwrap();
    }
    net
}

#[test]
fn networks_train_like_the_reference() {
    let dir = fixtures();
    let fixture = Json::parse(&std::fs::read_to_string(dir.join("fixture.json")).unwrap()).unwrap();
    let x = matrix(fixture.get("X").unwrap());
    for (index, entry) in fixture.get("networks").unwrap().as_array().unwrap().iter().enumerate() {
        let case = entry.get("case").unwrap();
        let mut net = build(case);
        let fit = case.get("fit").unwrap();
        let options = FitOptions {
            epochs: fit.get("epochs").unwrap().as_i64().unwrap() as usize,
            batch_size: fit.get("batch_size").and_then(Json::as_i64).map(|v| v as usize),
            ..FitOptions::default()
        };
        let history = match case.get("kind").unwrap().as_str().unwrap() {
            "fit" => net.fit(&x, &matrix(entry.get("Y").unwrap()), &options).unwrap(),
            _ => {
                let labels = entry.get("labels").unwrap().as_array().unwrap().clone();
                let classes = entry.get("classes").and_then(Json::as_array).cloned();
                net.fit_classification(&x, &labels, classes.as_deref(), &options)
                    .unwrap()
            }
        };
        assert_eq!(
            bits(&history.loss),
            ints(entry.get("history").unwrap()),
            "historia de la red {index}"
        );
        for (layer_index, layer) in net.layers.iter().enumerate() {
            let flat: Vec<f64> = layer.weights.iter().flatten().copied().collect();
            assert_eq!(
                bits(&flat),
                ints(entry.get("weights").unwrap().at(layer_index).unwrap()),
                "pesos {index}"
            );
            assert_eq!(
                bits(&layer.biases),
                ints(entry.get("biases").unwrap().at(layer_index).unwrap())
            );
        }
        for (row, expected) in x.iter().zip(entry.get("predictions").unwrap().as_array().unwrap()) {
            assert_eq!(bits(&net.predict(row).unwrap()), ints(expected));
        }
        for (summary, expected) in net
            .calibration()
            .unwrap()
            .iter()
            .zip(entry.get("calibration").unwrap().as_array().unwrap())
        {
            for (key, value) in summary.to_json().as_object_pairs() {
                let wanted = expected.get(&key).unwrap();
                match value {
                    Json::Float(f) => assert_eq!(f.to_bits() as i64, wanted.as_i64().unwrap(), "{key}"),
                    other => assert_eq!(&other, wanted, "{key}"),
                }
            }
        }
        let metrics = net.predict_with_metrics(&x[0], None, None, DEFAULT_CONFIDENCE).unwrap();
        assert_eq!(metrics, *entry.get("with_metrics").unwrap());
        if let Some(accuracy) = entry.get("accuracy") {
            let labels = entry.get("labels").unwrap().as_array().unwrap().clone();
            assert_eq!(net.accuracy(&x, &labels).unwrap(), accuracy.as_f64().unwrap());
        }
        if let Some(expected) = entry.get("metrics") {
            let labels = entry.get("labels").unwrap().as_array().unwrap().clone();
            assert_eq!(net.classification_metrics(&x, &labels).unwrap(), *expected);
        }
        for dtype in ["F64", "F32", "F16"] {
            let stored = dir.join(format!("net{index}_{dtype}.ndjson"));
            let ours = net
                .to_model(dtype, Some(&format!("case{index}")))
                .unwrap()
                .to_bytes()
                .unwrap();
            assert_eq!(
                String::from_utf8(ours).unwrap(),
                std::fs::read_to_string(&stored).unwrap(),
                "{dtype}"
            );
            let mut loaded = NeuralNetwork::load(&stored, None).unwrap();
            if dtype == "F64" {
                assert_eq!(loaded.predict(&x[3]).unwrap(), net.predict(&x[3]).unwrap());
            }
        }
    }
}

trait Pairs {
    fn as_object_pairs(&self) -> Vec<(String, Json)>;
}

impl Pairs for Json {
    fn as_object_pairs(&self) -> Vec<(String, Json)> {
        match self {
            Json::Object(fields) => fields.clone(),
            _ => Vec::new(),
        }
    }
}

#[test]
fn text_stats_audio_and_models_match_the_reference() {
    let dir = fixtures();
    let fixture = Json::parse(&std::fs::read_to_string(dir.join("fixture.json")).unwrap()).unwrap();
    let texts: Vec<String> = fixture
        .get("texts")
        .unwrap()
        .as_array()
        .unwrap()
        .iter()
        .map(|t| t.as_str().unwrap().to_string())
        .collect();
    for entry in fixture.get("vectorizers").unwrap().as_array().unwrap() {
        let config = entry.get("config").unwrap();
        let range = ints(config.get("ngram_range").unwrap());
        let vectorizer = HashingTextVectorizer::new(
            config.get("n_features").and_then(Json::as_i64).unwrap_or(256) as usize,
            (range[0] as usize, range[1] as usize),
            config.get("lowercase").and_then(Json::as_bool).unwrap_or(true),
            config.get("normalize").and_then(Json::as_bool).unwrap_or(true),
            100_000,
        )
        .unwrap();
        for (text, expected) in texts.iter().zip(entry.get("vectors").unwrap().as_array().unwrap()) {
            assert_eq!(bits(&vectorizer.transform(text).unwrap()), ints(expected), "{text}");
        }
    }

    let stats = fixture.get("stats").unwrap();
    let values = floats(stats.get("values").unwrap());
    let check = |ours: Json, expected: &Json| {
        for (key, value) in ours.as_object_pairs() {
            let wanted = expected.get(&key).unwrap();
            match value {
                Json::Float(f) => assert_eq!(f.to_bits() as i64, wanted.as_i64().unwrap(), "{key}"),
                other => assert_eq!(&other, wanted, "{key}"),
            }
        }
    };
    check(
        describe_data(&values, 0.9).unwrap().to_json(),
        stats.get("describe").unwrap(),
    );
    let reversed: Vec<f64> = values.iter().rev().copied().collect();
    check(
        evaluate_errors(&values, &reversed, 0.99, None).unwrap().to_json(),
        stats.get("errors").unwrap(),
    );
    let x = matrix(fixture.get("X").unwrap());
    let data = DataSet::new(x.clone(), Some(x.iter().map(|r| vec![r[0]]).collect())).unwrap();
    let (train, test) = data.split(0.7, true, Some(4)).unwrap();
    let split = stats.get("split").unwrap();
    assert_eq!(train.x, matrix(split.at(0).unwrap()));
    assert_eq!(test.x, matrix(split.at(1).unwrap()));
    let batches: Vec<Vec<Vec<f64>>> = data
        .batches(4, true, Some(9))
        .unwrap()
        .into_iter()
        .map(|b| b.x)
        .collect();
    let expected: Vec<Vec<Vec<f64>>> = stats
        .get("batches")
        .unwrap()
        .as_array()
        .unwrap()
        .iter()
        .map(matrix)
        .collect();
    assert_eq!(batches, expected);
    let (std, _) = data.standardize(1e-12).unwrap();
    let rows: Vec<Vec<i64>> = std.x.iter().map(|r| bits(r)).collect();
    assert_eq!(
        rows,
        stats
            .get("standardize")
            .unwrap()
            .as_array()
            .unwrap()
            .iter()
            .map(ints)
            .collect::<Vec<_>>()
    );
    let (scaled, _) = data.normalize_min_max(-1.0, 2.0).unwrap();
    let rows: Vec<Vec<i64>> = scaled.x.iter().map(|r| bits(r)).collect();
    assert_eq!(
        rows,
        stats
            .get("minmax")
            .unwrap()
            .as_array()
            .unwrap()
            .iter()
            .map(ints)
            .collect::<Vec<_>>()
    );

    for name in ["mono16.wav", "stereo24.wav", "u8.wav"] {
        let audio = load_wav(dir.join(name), 1_000_000, 8).unwrap();
        assert_eq!(
            bits(&audio.samples),
            ints(fixture.get("audio_samples").unwrap().get(name).unwrap()),
            "{name}"
        );
        assert_eq!(
            bits(&audio_features(&audio)),
            ints(fixture.get("audio").unwrap().get(name).unwrap()),
            "{name}"
        );
    }

    check_mixed_model(&dir.join("mixed.ndjson"));

    let predicts = fixture.get("predicts").unwrap();
    let px = matrix(predicts.get("X").unwrap());
    let py: Vec<Vec<f64>> = x
        .iter()
        .enumerate()
        .map(|(i, r)| vec![r[0] * 2.0 - r[2] + 0.1 * ((i * 7) % 5) as f64, r[1]])
        .collect();
    let mut model = Predictor::new();
    model.fit(&px, &py).unwrap();
    assert_eq!(model.rank as i64, predicts.get("rank").unwrap().as_i64().unwrap());
    for (coefs, expected) in model
        .coefs
        .iter()
        .zip(predicts.get("coefs").unwrap().as_array().unwrap())
    {
        assert_eq!(bits(coefs), ints(expected));
    }
    assert_eq!(bits(&model.bias), ints(predicts.get("bias").unwrap()));
    assert_eq!(bits(&model.std), ints(predicts.get("std").unwrap()));
    let p = model.predict(&[0.3, -0.2, 0.1, 0.9]).unwrap();
    let expected = predicts.get("predict").unwrap();
    for (ours, wanted) in [&p.prediction, &p.deviation, &p.lower, &p.upper]
        .iter()
        .zip(expected.as_array().unwrap())
    {
        assert_eq!(bits(ours), ints(wanted));
    }
    let inverse = matinv(&[vec![4.0, 7.0, 1.0], vec![2.0, 6.0, 0.5], vec![1.0, -3.0, 9.0]]).unwrap();
    let rows: Vec<Vec<i64>> = inverse.iter().map(|r| bits(r)).collect();
    assert_eq!(
        rows,
        predicts
            .get("inverse")
            .unwrap()
            .as_array()
            .unwrap()
            .iter()
            .map(ints)
            .collect::<Vec<_>>()
    );
}

fn check_mixed_model(path: &Path) {
    let mut writer = ModelWriter::new(Some("mixed"), Some("ñandú"));
    writer
        .add_metadata("vocab", Json::Array(vec![Json::from("a"), Json::from("b")]))
        .unwrap();
    writer.add_metadata("eps", 1e-05).unwrap();
    writer.add_metadata("big", 1e16).unwrap();
    writer
        .add_tensor(
            "f32",
            &[0.1, -2.5, 1e-8, 3.4e38, 1e39, f64::NAN],
            Some(&[2, 3]),
            "F32",
            "json",
        )
        .unwrap();
    writer
        .add_tensor(
            "f16",
            &[0.1, 65519.0, 65520.0, 6e-8, -0.0, f64::NEG_INFINITY],
            None,
            "F16",
            "json",
        )
        .unwrap();
    writer
        .add_tensor("bf16", &[0.1, 1.00390625, 3.0, -7.25], Some(&[2, 2]), "BF16", "base64")
        .unwrap();
    writer
        .add_tensor("i32", &[1i64, -2, 2147483647], None, "I32", "json")
        .unwrap();
    writer
        .add_tensor("i64b", &[1i64, -2, 1 << 62], None, "I64", "base64")
        .unwrap();
    writer
        .add_tensor("f64b", &[0.1, 1e300, -1e-300, 2.0], Some(&[2, 2]), "F64", "base64")
        .unwrap();
    let q4: Vec<u8> = (0..18u8).chain(0..18u8).collect();
    writer.add_tensor_bytes("q4", q4, &[2, 32], "Q4_0").unwrap();
    assert_eq!(
        String::from_utf8(writer.to_bytes().unwrap()).unwrap(),
        std::fs::read_to_string(path).unwrap()
    );

    let reader = ModelReader::open(path).unwrap();
    assert_eq!(reader.name(), Some("ñandú"));
    assert_eq!(reader.version(), 2);
    let f16 = reader.tensor("f16").unwrap().values().unwrap();
    assert_eq!(f16[1], 65504.0);
    assert_eq!(f16[2], f64::INFINITY);
    assert_eq!(
        reader.tensor("i64b").unwrap().to_array().unwrap(),
        TensorArray::I64(vec![1, -2, 1 << 62])
    );
    assert_eq!(
        reader.tensor("f64b").unwrap().row_array(1).unwrap(),
        TensorArray::F64(vec![-1e-300, 2.0])
    );
    assert_eq!(
        reader.tensor("bf16").unwrap().values().unwrap(),
        [0.10009765625, 1.0, 3.0, -7.25]
    );
    let q4 = reader.tensor("q4").unwrap();
    assert_eq!(q4.raw().unwrap().len(), 36);
    assert_eq!(q4.row_array(1).unwrap().len(), 32);
    let summary = reader.summary();
    assert_eq!(
        summary.get("parameters").and_then(Json::as_i64),
        Some(6 + 6 + 4 + 3 + 3 + 4 + 64)
    );
}

#[test]
fn trains_in_a_background_task() {
    use std::sync::{Arc, Mutex};
    use std::time::Duration;
    use wsbuilder::ia::{submit_training_task, TrainingData, TrainingOptions};
    use wsbuilder::tasks::{TaskManager, TaskStatus};

    let manager = TaskManager::new(2, 16);
    let mut net = NeuralNetwork::with_seed(Some(2));
    net.add_dense(3, Some(1), "tanh").unwrap();
    net.add_dense(1, None, "linear").unwrap();
    let network = Arc::new(Mutex::new(net));
    let x: Vec<Vec<f64>> = (0..10).map(|i| vec![i as f64 / 10.0]).collect();
    let y: Vec<Vec<f64>> = x.iter().map(|r| vec![r[0] * 3.0]).collect();
    let data = TrainingData::Regression {
        x: x.clone(),
        y: y.clone(),
    };
    let options = TrainingOptions {
        epochs: 50,
        ..TrainingOptions::default()
    };
    let handle = submit_training_task(&manager, Arc::clone(&network), data, options, "ia-train", "ia").unwrap();
    let result = handle.result(Some(Duration::from_secs(30))).unwrap();
    assert_eq!(result.get("loss").and_then(Json::as_array).map(Vec::len), Some(50));
    assert!(network.lock().unwrap().calibration().is_ok());

    let slow = TrainingData::Regression { x, y };
    let options = TrainingOptions {
        epochs: 50_000_000,
        ..TrainingOptions::default()
    };
    let handle = submit_training_task(&manager, Arc::clone(&network), slow, options, "ia-slow", "ia").unwrap();
    std::thread::sleep(Duration::from_millis(50));
    handle.cancel();
    handle.wait(Some(Duration::from_secs(30)));
    assert_eq!(handle.status(), TaskStatus::Cancelled);
    manager.close(Duration::from_secs(5));
}
