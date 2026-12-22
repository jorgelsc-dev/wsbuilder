//! Núcleos de `accel` (nativo, modo rápido y referencia) frente a resultados
//! de referencia guardados en `tests/data/accel`, bit a bit.

mod common;

use common::{hexes, same_doubles};
use wsbuilder::accel::{Accel, AccelOptions, Matrix};
use wsbuilder::crypto::base64_decode;
use wsbuilder::json::Json;

fn backend(name: &str, fast: bool, threads: usize) -> Accel {
    Accel::with_options(
        name,
        AccelOptions {
            threads: Some(threads),
            chunk_macs: Some(256),
            fast: Some(fast),
            ..AccelOptions::default()
        },
    )
    .unwrap()
}

#[test]
fn kernels_match_reference_results() {
    let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/data/accel");
    let data = Json::parse(&std::fs::read_to_string(dir.join("accel.json")).unwrap()).unwrap();
    for threads in [1, 3] {
        let native = backend("native", false, threads);
        let fast = backend("native", true, threads);
        let reference = backend("reference", false, threads);
        for case in data.get("cases").unwrap().as_array().unwrap() {
            let dtype = case.get("dtype").unwrap().as_str().unwrap();
            let rows = case.get("rows").unwrap().as_i64().unwrap() as usize;
            let cols = case.get("cols").unwrap().as_i64().unwrap() as usize;
            let bytes = base64_decode(case.get("data").unwrap().as_str().unwrap()).unwrap();
            let matrix = Matrix::from_bytes(rows, cols, dtype, bytes).unwrap();
            let x = hexes(case.get("x").unwrap());
            let bias = hexes(case.get("bias").unwrap());
            let xs: Vec<Vec<f64>> = case.get("xs").unwrap().as_array().unwrap().iter().map(hexes).collect();
            let refs: Vec<&[f64]> = xs.iter().map(Vec::as_slice).collect();
            let ctx = format!("{dtype} threads={threads}");
            assert!(
                same_doubles(&matrix.row(3).unwrap(), &hexes(case.get("row3").unwrap())),
                "{ctx} row"
            );
            let got = native.matvec(&matrix, &x, Some(&bias)).unwrap();
            assert!(same_doubles(&got, &hexes(case.get("native").unwrap())), "{ctx} native");
            let got = reference.matvec(&matrix, &x, Some(&bias)).unwrap();
            assert!(
                same_doubles(&got, &hexes(case.get("reference").unwrap())),
                "{ctx} reference"
            );
            for (label, accel) in [("native_batch", &native), ("reference_batch", &reference)] {
                let got = accel.matmul(&matrix, &refs, None).unwrap();
                for (g, e) in got.iter().zip(case.get(label).unwrap().as_array().unwrap()) {
                    assert!(same_doubles(g, &hexes(e)), "{ctx} {label}");
                }
            }
            if let Some(expected) = case.get("fast") {
                let got = fast.matvec(&matrix, &x, Some(&bias)).unwrap();
                assert!(same_doubles(&got, &hexes(expected)), "{ctx} fast {got:?}");
                let got = fast.matmul(&matrix, &refs, None).unwrap();
                for (g, e) in got.iter().zip(case.get("fast_batch").unwrap().as_array().unwrap()) {
                    assert!(same_doubles(g, &hexes(e)), "{ctx} fast_batch");
                }
            }
        }
        let attention = data.get("attention").unwrap();
        let size = |key: &str| attention.get(key).unwrap().as_i64().unwrap() as usize;
        let (heads, kv_heads, head_dim) = (size("heads"), size("kv_heads"), size("head_dim"));
        let lists = |key: &str| -> Vec<Vec<f64>> {
            attention
                .get(key)
                .unwrap()
                .as_array()
                .unwrap()
                .iter()
                .map(hexes)
                .collect()
        };
        let (keys, values, qs) = (lists("keys"), lists("values"), lists("qs"));
        let refs: Vec<&[f64]> = qs.iter().map(Vec::as_slice).collect();
        let results = attention.get("results").unwrap();
        for (name, accel) in [("native", &native), ("reference", &reference)] {
            for cap in [None, Some(3.0)] {
                let label = format!("{name}-{}", cap.map_or("None".to_string(), |c: f64| format!("{c:.1}")));
                let expected = results.get(&label).unwrap();
                let single = accel
                    .attend(&qs[0], &keys, &values, heads, kv_heads, head_dim, 1, 0.35, cap)
                    .unwrap();
                assert!(
                    same_doubles(&single, &hexes(expected.get("single").unwrap())),
                    "{label}"
                );
                let batch = accel
                    .attend_batch(
                        &refs,
                        &keys,
                        &values,
                        heads,
                        kv_heads,
                        head_dim,
                        &[0, 1, 2],
                        &[4, 5, 6],
                        0.35,
                        cap,
                    )
                    .unwrap();
                for (g, e) in batch.iter().zip(expected.get("batch").unwrap().as_array().unwrap()) {
                    assert!(same_doubles(g, &hexes(e)), "{label} batch");
                }
            }
        }
    }
}
