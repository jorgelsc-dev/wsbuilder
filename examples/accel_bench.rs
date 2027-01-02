//! Velocidad de los productos de matrices en esta CPU, sin necesidad de ningún
//! modelo, con cada nivel SIMD que tenga:
//! `cargo run --release --example accel_bench -- [hilos] [formatos]`.
//!
//! `escribir` es un producto con un vector (un token nuevo); `a la vez`, con 4 (varias
//! conversaciones), y `leer`, con 32 (un trozo del prompt), en miles de millones de
//! pesos por segundo.

use std::time::{Duration, Instant};

use wsbuilder::accel::{default_threads, Accel, AccelOptions, Matrix, MatrixDtype, SIMD_LEVELS};

/// Columnas, filas y vectores que se leen juntos: una matriz que no cabe en la
/// caché, como las de un modelo.
const COLS: usize = 2048;
const ROWS: usize = 16384;
const BATCH: usize = 32;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let threads = args
        .first()
        .map(|v| v.parse())
        .transpose()?
        .unwrap_or_else(default_threads);
    let names = args.get(1).map_or(
        "F16,Q8_0,Q4_0,Q4_K,Q5_K,Q6_K,IQ4_XS,IQ1_M,IQ2_XXS,IQ3_S",
        String::as_str,
    );
    let mut seed = 1u64;
    let mut random = || {
        seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        (seed >> 33) as u32
    };
    let xs: Vec<Vec<f64>> = (0..BATCH)
        .map(|_| {
            (0..COLS)
                .map(|_| {
                    // Como en un modelo, unos pocos valores son mucho mayores.
                    let size = if random() % 500 == 0 { 30.0 } else { 1.0 };
                    size * (random() as f64 / f64::from(u32::MAX) - 0.25)
                })
                .collect()
        })
        .collect();
    let xs: Vec<&[f64]> = xs.iter().map(Vec::as_slice).collect();
    println!("| formato | simd | escribir | a la vez | leer |\n| --- | --- | ---: | ---: | ---: |");
    for name in names.split(',') {
        let kind = MatrixDtype::from_name(name).ok_or_else(|| format!("formato desconocido: {name}"))?;
        let mut data: Vec<u8> = (0..ROWS * kind.row_bytes(COLS)?).map(|_| random() as u8).collect();
        if kind.quantized() {
            // Sin el bit alto, ninguna escala es infinita.
            data.iter_mut().for_each(|byte| *byte &= 0x3b);
        } else {
            // El exponente, como el de los pesos de un modelo: de 0,004 a 0,5.
            let size = kind.row_bytes(1)?;
            for value in data.chunks_exact_mut(size) {
                value[size - 1] = value[size - 1] & 0x80 | (0x3c - (value[0] & 1));
            }
        }
        let matrix = Matrix::from_bytes(ROWS, COLS, name, data)?;
        for &simd in SIMD_LEVELS.iter().filter(|&&level| level != "auto") {
            let options = AccelOptions {
                threads: Some(threads),
                simd: Some(simd.into()),
                ..AccelOptions::default()
            };
            // Los niveles que no tiene esta CPU.
            let Ok(accel) = Accel::with_options("native", options) else {
                continue;
            };
            let speed = |xs: &[&[f64]]| -> Result<f64, Box<dyn std::error::Error>> {
                let (mut best, start) = (Duration::MAX, Instant::now());
                while best == Duration::MAX || start.elapsed() < Duration::from_millis(400) {
                    let round = Instant::now();
                    std::hint::black_box(accel.matmul(&matrix, xs, None)?);
                    best = best.min(round.elapsed());
                }
                Ok((ROWS * COLS * xs.len()) as f64 / best.as_secs_f64() / 1e9)
            };
            println!(
                "| {name} | {simd} | {:.1} | {:.1} | {:.1} |",
                speed(&xs[..1])?,
                speed(&xs[..4])?,
                speed(&xs)?
            );
        }
    }
    println!("\n{threads} hilos; miles de millones de pesos por segundo");
    Ok(())
}
