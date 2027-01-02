//! Lectores de pesos (safetensors, shards, GGUF) frente a lecturas de
//! referencia guardadas en `tests/data/weights`.

use wsbuilder::json::Json;
use wsbuilder::weights::{convert, detect_weights_format, open_weights, TensorArray};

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

/// Los valores de 64 bloques de bytes cualesquiera, contra los que da el paquete `gguf`
/// de Python: los primeros y el FNV-1a de todos.
#[test]
fn iq_blocks_match_the_reference_values() {
    for (dtype, size, values, first, hash) in [
        (
            "IQ1_S",
            50,
            256,
            [-0.94940185546875, -0.94940185546875, -0.94940185546875],
            0x6af6_6935_cda9_58c2u64,
        ),
        (
            "IQ1_M",
            56,
            256,
            [0.3341064453125, 3.0069580078125, 0.3341064453125],
            0xbab3_3138_ae37_b585,
        ),
        (
            "IQ2_XXS",
            66,
            256,
            [0.50634765625, 0.50634765625, 2.72161865234375],
            0x2675_ecf2_5fd0_4615,
        ),
        (
            "IQ2_XS",
            74,
            256,
            [1.58233642578125, -0.50634765625, -1.58233642578125],
            0x6465_2e9e_6465_033f,
        ),
        (
            "IQ2_S",
            82,
            256,
            [29.93780517578125, 17.40570068359375, 29.93780517578125],
            0x29ad_a6b4_26ea_1a68,
        ),
        (
            "IQ3_XXS",
            98,
            256,
            [-13.67138671875, -7.59521484375, -16.70947265625],
            0x5fc8_d957_2509_746b,
        ),
        (
            "IQ3_S",
            110,
            256,
            [98.73779296875, -59.24267578125, 72.40771484375],
            0x8c92_4030_d132_a221,
        ),
        (
            "IQ4_NL",
            18,
            32,
            [-19.2412109375, 42.02685546875, -6.58251953125],
            0xe908_7515_68d7_723b,
        ),
        (
            "IQ4_XS",
            136,
            256,
            [1050.67138671875, -164.56298828125, 1607.65380859375],
            0x72f7_2f80_2193_7077,
        ),
    ] {
        let mut data: Vec<u8> = (0..64 * size).map(|k| (k * 167 + 13 + k / 7 * 29) as u8).collect();
        for block in data.chunks_exact_mut(size) {
            // Una escala `f16` de un tamaño normal. La de IQ1_M está repartida por los últimos
            // bytes, con el exponente al final.
            match dtype {
                "IQ1_M" => block[55] = block[55] & 0x0f | 0x30,
                _ => block[1] = block[1] & 0x83 | 0x38,
            }
        }
        let TensorArray::F32(got) = convert(dtype, &data, 64 * values).unwrap() else {
            panic!("{dtype}")
        };
        assert_eq!([got[0], got[1], got[2]].map(f64::from), first, "{dtype}");
        let bytes = got.iter().flat_map(|v| v.to_le_bytes());
        let fnv = bytes.fold(0xcbf2_9ce4_8422_2325u64, |h, b| {
            (h ^ u64::from(b)).wrapping_mul(0x0100_0000_01b3)
        });
        assert_eq!(fnv, hash, "{dtype}");
        assert!(convert(dtype, &data[1..], 64 * values).is_err(), "{dtype}");
    }
}
