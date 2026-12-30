//! El motor de grafos con un modelo diminuto en memoria: el prefill por lotes
//! da lo mismo que un paso por token, y el modo `fast` (int8 y caché `f16`) no
//! depende de los hilos ni de AVX2 y se parece al exacto. Una caché guardada en
//! un fichero sigue donde estaba, y proponer tokens no cambia lo que se escribe.

use std::path::PathBuf;
use std::sync::Arc;

use wsbuilder::accel::{Accel, AccelOptions, MatrixPart};
use wsbuilder::graph::{GraphCache, GraphModel, GraphModelOptions, GraphResult, MatrixSource, TensorInfo, TensorStore};
use wsbuilder::ia_lm::GenerateOptions;
use wsbuilder::json::Json;

const HIDDEN: usize = 64;
const VOCAB: usize = 48;

/// Matrices Q8_0 y vectores a uno, según el nombre.
#[derive(Default)]
struct Tiny {
    /// El fichero de pesos que dice tener.
    file: Option<PathBuf>,
}

fn shape(name: &str) -> Vec<usize> {
    match name.rsplit('.').next().unwrap() {
        "embed" | "head" => vec![VOCAB, HIDDEN],
        "k" | "v" => vec![HIDDEN / 2, HIDDEN],
        "gate" | "up" => vec![2 * HIDDEN, HIDDEN],
        "down" => vec![HIDDEN, 2 * HIDDEN],
        "norm" => vec![HIDDEN],
        _ => vec![HIDDEN, HIDDEN],
    }
}

/// Bloques Q8_0: una escala `f16` de 2^-10 y 32 valores pseudoaleatorios.
fn blocks(name: &str) -> Vec<u8> {
    let mut state = name
        .bytes()
        .fold(17u64, |s, b| s.wrapping_mul(31).wrapping_add(b as u64));
    let count = shape(name).iter().product::<usize>() / 32;
    let mut out = Vec::with_capacity(count * 34);
    for _ in 0..count {
        out.extend(0x1400u16.to_le_bytes());
        for _ in 0..32 {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            out.push((state >> 40) as u8);
        }
    }
    out
}

impl TensorStore for Tiny {
    fn contains(&self, name: &str) -> bool {
        self.names().iter().any(|n| n == name)
    }
    fn names(&self) -> Vec<String> {
        let mut names: Vec<String> = ["embed", "head", "norm"].map(String::from).into();
        for block in 0..2 {
            names.extend(["norm", "q", "k", "v", "o", "gate", "up", "down"].map(|part| format!("b{block}.{part}")));
        }
        names
    }
    fn info(&self, name: &str) -> GraphResult<TensorInfo> {
        let shape = shape(name);
        Ok(TensorInfo {
            name: name.into(),
            dtype: if shape.len() == 1 { "F32" } else { "Q8_0" }.into(),
            shape,
            encoding: "raw".into(),
        })
    }
    fn values(&self, name: &str) -> GraphResult<Vec<f64>> {
        let size = shape(name);
        if size.len() == 1 {
            return Ok(vec![1.0; size[0]]);
        }
        let values = blocks(name);
        let values = values.chunks_exact(34).flat_map(|b| b[2..].iter());
        Ok(values.map(|&v| v as i8 as f64 / 1024.0).collect())
    }
    fn matrix_source(&self, name: &str) -> GraphResult<MatrixSource> {
        Ok(MatrixSource::Parts(vec![MatrixPart::Owned(blocks(name))]))
    }
    fn row_reads(&self, _name: &str) -> bool {
        true
    }
    fn row(&self, name: &str, index: usize) -> GraphResult<Vec<f64>> {
        Ok(self.values(name)?[index * HIDDEN..(index + 1) * HIDDEN].to_vec())
    }
    fn raw(&self, name: &str) -> GraphResult<Vec<u8>> {
        Ok(blocks(name))
    }
    fn parameter_count(&self) -> usize {
        0
    }
    fn file_path(&self) -> Option<PathBuf> {
        self.file.clone()
    }
    fn close(&self) {}
}

const SPEC: &str = r#"{"format": "wsbuilder-graph", "version": 1, "weights": "w", "config": {"context_length": 256},
"generation": {}, "graph": {"embed": {"weight": "embed"}, "blocks": {"count": 2, "ops": [
 {"op": "rms_norm", "in": ["x"], "out": "n", "weight": "b{i}.norm", "eps": 1e-6},
 {"op": "linear", "in": ["n"], "out": "q", "weight": "b{i}.q"},
 {"op": "linear", "in": ["n"], "out": "k", "weight": "b{i}.k"},
 {"op": "linear", "in": ["n"], "out": "v", "weight": "b{i}.v"},
 {"op": "rope", "in": ["q"], "out": "q", "head_dim": 16},
 {"op": "rope", "in": ["k"], "out": "k", "head_dim": 16},
 {"op": "attention", "in": ["q", "k", "v"], "out": "a", "heads": 4, "kv_heads": 2, "head_dim": 16},
 {"op": "linear", "in": ["a"], "out": "a", "weight": "b{i}.o"},
 {"op": "add", "in": ["x", "a"], "out": "x"},
 {"op": "rms_norm", "in": ["x"], "out": "n", "weight": "b{i}.norm", "eps": 1e-6},
 {"op": "linear", "in": ["n"], "out": "g", "weight": "b{i}.gate"},
 {"op": "linear", "in": ["n"], "out": "u", "weight": "b{i}.up"},
 {"op": "silu", "in": ["g"], "out": "g"},
 {"op": "mul", "in": ["g", "u"], "out": "m"},
 {"op": "linear", "in": ["m"], "out": "m", "weight": "b{i}.down"},
 {"op": "add", "in": ["x", "m"], "out": "x"}]},
"head": {"ops": [{"op": "rms_norm", "in": ["x"], "out": "x", "weight": "norm", "eps": 1e-6},
 {"op": "linear", "in": ["x"], "out": "logits", "weight": "head"}]}}}"#;

fn model(name: &str, fast: bool, threads: usize, simd: &str) -> GraphModel {
    model_from(Tiny::default(), name, fast, threads, simd)
}

fn model_from(store: Tiny, name: &str, fast: bool, threads: usize, simd: &str) -> GraphModel {
    model_with(store, name, fast, threads, simd, GraphModelOptions::default())
}

fn model_with(
    store: Tiny,
    name: &str,
    fast: bool,
    threads: usize,
    simd: &str,
    options: GraphModelOptions,
) -> GraphModel {
    let accel = AccelOptions {
        threads: Some(threads),
        chunk_macs: Some(256),
        simd: Some(simd.into()),
        fast: Some(fast),
    };
    let options = GraphModelOptions {
        backend: Some(Arc::new(Accel::with_options(name, accel).unwrap())),
        ..options
    };
    GraphModel::new(Json::parse(SPEC).unwrap(), Box::new(store), None, None, &options).unwrap()
}

/// Los logits tras `ids`, con prefill por lotes o paso a paso.
fn logits(model: &GraphModel, ids: &[u32], batch: bool) -> (Vec<f64>, GraphCache) {
    let mut cache = model.new_cache();
    let (last, first) = ids.split_last().unwrap();
    if batch {
        model.prefill(first, &mut cache).unwrap();
    } else {
        for (i, &id) in first.iter().enumerate() {
            model.forward(id, i, &mut cache).unwrap();
        }
    }
    (model.forward(*last, first.len(), &mut cache).unwrap(), cache)
}

fn ids(count: usize) -> Vec<u32> {
    (0..count).map(|i| (i * 7 % VOCAB) as u32).collect()
}

#[test]
fn prefill_matches_one_step_per_token() {
    // Más de un lote de prefill (32), y uno incompleto.
    let ids = ids(45);
    for (name, fast) in [("native", false), ("native", true), ("reference", false)] {
        let expected = logits(&model(name, fast, 1, "none"), &ids, false).0;
        assert!(expected.iter().all(|v| v.is_finite()) && expected.iter().any(|v| *v != expected[0]));
        for threads in [1, 4] {
            for simd in ["none", "auto"] {
                let model = model(name, fast, threads, simd);
                let ctx = format!("{name} fast={fast} threads={threads} simd={simd}");
                assert_eq!(logits(&model, &ids, true).0, expected, "{ctx} prefill");
                assert_eq!(logits(&model, &ids, false).0, expected, "{ctx} steps");
            }
        }
    }
}

#[test]
fn the_fast_mode_stays_close_to_the_exact_one() {
    let ids = ids(40);
    let exact = logits(&model("native", false, 2, "auto"), &ids, true).0;
    let fast = logits(&model("native", true, 2, "auto"), &ids, true).0;
    let size = exact.iter().map(|v| v * v).sum::<f64>().sqrt();
    let error = exact
        .iter()
        .zip(&fast)
        .map(|(a, b)| (a - b) * (a - b))
        .sum::<f64>()
        .sqrt();
    assert!(error > 0.0 && error < 0.03 * size, "relative error {}", error / size);
}

#[test]
fn a_cache_is_cut_and_reused() {
    let (first, second) = (ids(20), [ids(12), vec![3, 5, 9]].concat());
    for fast in [false, true] {
        let model = model("native", fast, 2, "auto");
        let mut cache = logits(&model, &first, true).1;
        assert_eq!(cache.common_prefix(&second), 12);
        cache.truncate(12).unwrap();
        model.prefill(&second[12..14], &mut cache).unwrap();
        let reused = model.forward(second[14], 14, &mut cache).unwrap();
        assert_eq!(reused, logits(&model, &second, true).0, "fast={fast}");
        assert_eq!((cache.length, &cache.tokens), (15, &second));
        assert!(cache.truncate(16).is_err());
    }
}

#[test]
fn a_cache_made_by_hand_works_in_both_modes() {
    let ids = ids(10);
    for fast in [false, true] {
        let model = model("native", fast, 2, "auto");
        let mut cache = GraphCache::new(&[2, 2], Some(&[16, 16])).unwrap();
        model.prefill(&ids, &mut cache).unwrap();
        assert_eq!(cache.length, 10);
        assert!(model.forward(VOCAB as u32, 10, &mut cache).is_err());
    }
}

#[test]
fn a_saved_cache_continues_where_it_was() {
    let dir = std::env::temp_dir().join(format!("wsbuilder-kv-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let (weights, saved) = (dir.join("weights"), dir.join("cache.kv"));
    std::fs::write(&weights, "uno").unwrap();
    let load = |fast: bool| {
        let store = Tiny {
            file: Some(weights.clone()),
        };
        model_from(store, "native", fast, 2, "auto")
    };
    let ids = ids(41);
    for fast in [false, true] {
        let first = load(fast);
        let mut cache = first.new_cache();
        first.prefill(&ids[..40], &mut cache).unwrap();
        first.save_cache(&cache, &saved).unwrap();
        let expected = first.forward(ids[40], 40, &mut cache).unwrap();

        // Otro proceso: el modelo se vuelve a cargar.
        let second = load(fast);
        let mut cache = second.load_cache(&saved).unwrap();
        assert_eq!((cache.length, &cache.tokens[..]), (40, &ids[..40]));
        assert_eq!(
            second.forward(ids[40], 40, &mut cache).unwrap(),
            expected,
            "fast={fast}"
        );
    }
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        assert_eq!(std::fs::metadata(&saved).unwrap().permissions().mode() & 0o777, 0o600);
    }

    let whole = std::fs::read(&saved).unwrap();
    let model = load(true);
    let error = |model: &GraphModel| model.load_cache(&saved).unwrap_err().to_string();
    for cut in [0, 20, 60, whole.len() - 1] {
        std::fs::write(&saved, &whole[..cut]).unwrap();
        assert!(error(&model).contains(if cut < 56 { "not a saved cache" } else { "incomplete" }));
    }
    // Unas posiciones absurdas no reservan memoria.
    let mut huge = whole.clone();
    huge[48..56].copy_from_slice(&u64::MAX.to_le_bytes());
    std::fs::write(&saved, &huge).unwrap();
    assert!(error(&model).contains("max_context"));
    // Otros pesos en el mismo sitio.
    std::fs::write(&saved, &whole).unwrap();
    assert!(model.load_cache(&saved).is_ok());
    std::fs::write(&weights, "otros pesos").unwrap();
    assert!(error(&load(true)).contains("another model"));
    // Un modelo que no está en un fichero.
    let memory = self::model("native", true, 1, "auto");
    assert!(memory.save_cache(&memory.new_cache(), &saved).is_err());
    std::fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn a_batch_gives_the_logits_of_every_step() {
    let ids = ids(45);
    for (name, fast) in [("native", false), ("native", true), ("reference", false)] {
        let model = model(name, fast, 4, "auto");
        let (mut steps, mut batch) = (model.new_cache(), model.new_cache());
        let expected: Vec<Vec<f64>> = (0..45).map(|i| model.forward(ids[i], i, &mut steps).unwrap()).collect();
        assert_eq!(
            model.forward_batch(&ids, &mut batch).unwrap(),
            expected,
            "{name} fast={fast}"
        );
        assert_eq!((batch.length, &batch.tokens), (45, &ids));
        // Un id que no existe o demasiados tokens: la caché no cambia.
        assert!(model.forward_batch(&[1, VOCAB as u32], &mut batch).is_err());
        assert!(model.forward_batch(&[1; 212], &mut batch).is_err());
        assert_eq!(batch.length, 45);
    }
}

#[test]
fn proposing_tokens_does_not_change_the_text() {
    // Con frases repetidas en el prompt hay de dónde copiar.
    let prompt: Vec<u32> = ids(12).into_iter().cycle().take(36).collect();
    let mut accepted = 0;
    for fast in [false, true] {
        let load = |lookup: usize| {
            let options = GraphModelOptions {
                lookup: Some(lookup),
                ..GraphModelOptions::default()
            };
            model_with(Tiny::default(), "native", fast, 2, "auto", options)
        };
        let (plain, eager) = (load(0), load(8));
        for (temperature, repeat_penalty) in [(0.0, 1.0), (0.0, 1.1), (0.05, 1.0), (0.8, 1.0)] {
            for max_tokens in [1, 7, 90, 400] {
                let options = GenerateOptions {
                    max_tokens: Some(max_tokens),
                    temperature: Some(temperature),
                    repeat_penalty: Some(repeat_penalty),
                    seed: Some(3),
                    ..GenerateOptions::default()
                };
                let run = |model: &GraphModel| {
                    let mut cache = model.new_cache();
                    let mut stream = GraphModel::stream_ids(model, prompt.clone(), Some(&mut cache), &options).unwrap();
                    stream.text().unwrap();
                    let counts = (stream.proposed_tokens, stream.accepted_tokens);
                    let result = (stream.tokens().to_vec(), stream.finish_reason, stream.completion_tokens);
                    // Las propuestas sin usar no se quedan en la caché.
                    assert_eq!(cache.common_prefix(&result.0), cache.length);
                    assert!(cache.length + 1 >= result.0.len());
                    (result, counts)
                };
                let (expected, none) = run(&plain);
                let (got, counts) = run(&eager);
                assert_eq!(none, (0, 0));
                assert_eq!(
                    got, expected,
                    "fast={fast} temperature={temperature} max_tokens={max_tokens}"
                );
                assert!(counts.1 <= counts.0);
                accepted += counts.1;
            }
        }
    }
    assert!(accepted > 0);
}

#[test]
fn reading_the_prompt_can_be_followed_and_cancelled() {
    let model = model("native", true, 2, "auto");
    let ids = ids(100);
    let mut cache = model.new_cache();
    let mut seen = Vec::new();
    let done = model.prefill_with(&ids[..70], &mut cache, |read, total| {
        seen.push((read, total));
        true
    });
    assert!(done.unwrap());
    assert_eq!(
        (cache.length, seen.first(), seen.last()),
        (70, Some(&(0, 70)), Some(&(70, 70)))
    );

    // Cancelar a mitad de un lote conserva los anteriores.
    let mut calls = 0;
    let mut cache = model.new_cache();
    let mut stream =
        GraphModel::stream_ids(&model, ids.clone(), Some(&mut cache), &GenerateOptions::default()).unwrap();
    let read = stream.read_prompt(|read, _| {
        calls += usize::from(read == 64);
        calls < 2
    });
    assert!(!read.unwrap());
    assert_eq!(stream.text().unwrap(), "");
    assert_eq!((stream.finish_reason, stream.completion_tokens), ("cancelled", 0));
    assert_eq!((cache.length, &cache.tokens[..]), (64, &ids[..64]));
    // Sin tokens que escribir, la caché no se toca.
    let nothing = GenerateOptions {
        max_tokens: Some(0),
        ..GenerateOptions::default()
    };
    let mut stream = GraphModel::stream_ids(&model, vec![1, 2], Some(&mut cache), &nothing).unwrap();
    assert_eq!(stream.text().unwrap(), "");
    assert_eq!(cache.length, 64);
    // Lo leído sirve para seguir.
    model.prefill(&ids[64..99], &mut cache).unwrap();
    assert_eq!(
        model.forward(ids[99], 99, &mut cache).unwrap(),
        logits(&model, &ids, true).0
    );
}

#[test]
fn resting_does_not_change_the_results() {
    let load = |duty: f64| {
        let options = GraphModelOptions {
            duty: Some(duty),
            ..GraphModelOptions::default()
        };
        GraphModel::new(
            Json::parse(SPEC).unwrap(),
            Box::new(Tiny::default()),
            None,
            None,
            &options,
        )
    };
    let ids = ids(40);
    assert_eq!(
        logits(&load(0.5).unwrap(), &ids, true).0,
        logits(&load(1.0).unwrap(), &ids, true).0
    );
    for duty in [0.0, -1.0, 1.5, f64::NAN] {
        assert!(load(duty).is_err());
    }
}
