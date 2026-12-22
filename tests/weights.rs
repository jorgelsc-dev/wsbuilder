//! Lectores de pesos (safetensors, shards, GGUF) frente a lecturas de
//! referencia guardadas en `tests/data/weights`.

use wsbuilder::json::Json;
use wsbuilder::weights::{detect_weights_format, open_weights};

#[test]
fn readers_match_reference_results() {
    let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/data/weights");
    let expected = Json::parse(&std::fs::read_to_string(dir.join("expected.json")).unwrap()).unwrap();
    let Json::Object(files) = expected else { panic!() };
    for (name, entry) in files {
        let path = dir.join(&name);
        let reader = open_weights(&path).unwrap();
        assert_eq!(reader.summary().unwrap(), *entry.get("summary").unwrap(), "{name}");
        let Some(Json::Object(values)) = entry.get("values") else {
            panic!()
        };
        for (tensor_name, wanted) in values {
            let tensor = reader.tensor(tensor_name).unwrap();
            if wanted.is_null() {
                assert!(tensor.to_array().is_err() || tensor.dtype == "F8_E4M3");
                continue;
            }
            let shape: Vec<usize> = wanted
                .get("shape")
                .unwrap()
                .as_array()
                .unwrap()
                .iter()
                .map(|d| d.as_i64().unwrap() as usize)
                .collect();
            assert_eq!(tensor.shape, shape, "{tensor_name}");
            let ours = tensor.values().unwrap();
            let theirs: Vec<f64> = wanted
                .get("values")
                .unwrap()
                .as_array()
                .unwrap()
                .iter()
                .map(|v| v.as_f64().unwrap())
                .collect();
            assert_eq!(ours, theirs, "{name}/{tensor_name}");
        }
        reader.close();
        assert!(reader.closed());
        assert_eq!(reader.tensor("w").unwrap_err().0, "the weights reader is closed");
    }
    assert_eq!(detect_weights_format(dir.join("model.gguf")), Some("gguf"));
    assert_eq!(
        detect_weights_format(dir.join("model.safetensors")),
        Some("safetensors")
    );
    assert_eq!(detect_weights_format(dir.join("expected.json")), None);
}
