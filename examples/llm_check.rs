//! Cuánto se aparta el núcleo nativo del de referencia con un GGUF de verdad:
//! `cargo run --release --example llm_check -- modelo.gguf [tokens]`.
//!
//! Los dos leen los mismos tokens, y en cada posición se comparan los logits y las
//! probabilidades del token siguiente.

use std::sync::Arc;

use wsbuilder::accel::{argmax, create_backend};
use wsbuilder::graph::{GraphModel, GraphModelOptions};

const TEXT: &str = "La luz del sol tarda unos ocho minutos en llegar a la Tierra. \
    Water boils at 100 degrees at sea level, but at a lower temperature in the mountains. \
    fn main() { let total: u32 = (1..=10).sum(); println!(\"{total}\"); } \
    El veloz murciélago hindú comía feliz cardillo y kiwi mientras la cigüeña tocaba el saxofón. ";

/// El logaritmo de las probabilidades.
fn log_softmax(logits: &[f64]) -> Vec<f64> {
    let peak = logits.iter().copied().fold(f64::MIN, f64::max);
    let total = peak + logits.iter().map(|v| (v - peak).exp()).sum::<f64>().ln();
    logits.iter().map(|v| v - total).collect()
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let Some(path) = args.first() else {
        return Err("uso: llm_check modelo.gguf [tokens]".into());
    };
    let count: usize = args.get(1).map_or(Ok(64), |v| v.parse())?;
    let load = |name: &str| -> Result<GraphModel, Box<dyn std::error::Error>> {
        let options = GraphModelOptions {
            backend: Some(Arc::new(create_backend(Some(name), None)?)),
            ..GraphModelOptions::default()
        };
        Ok(GraphModel::load(path, &options)?)
    };
    let (native, reference) = (load("native")?, load("reference")?);
    let mut ids = native.encode(TEXT)?;
    ids.truncate(count.max(2));

    let read = |model: &GraphModel| -> Result<Vec<Vec<f64>>, Box<dyn std::error::Error>> {
        let mut logits = Vec::new();
        let mut cache = model.new_cache();
        for batch in ids.chunks(16) {
            logits.extend(model.forward_batch(batch, &mut cache)?);
        }
        Ok(logits)
    };
    let (got, want) = (read(&native)?, read(&reference)?);

    let (mut same, mut kl, mut worst_kl) = (0, 0.0, 0.0f64);
    let (mut error, mut size) = (0.0, 0.0);
    let (mut loss_got, mut loss_want) = (0.0, 0.0);
    for (i, (got, want)) in got.iter().zip(&want).enumerate() {
        same += usize::from(argmax(got) == argmax(want));
        let mean = want.iter().sum::<f64>() / want.len() as f64;
        for (a, b) in got.iter().zip(want) {
            error += (a - b).powi(2);
            size += (b - mean).powi(2);
        }
        let (p, q) = (log_softmax(want), log_softmax(got));
        let divergence: f64 = p.iter().zip(&q).map(|(p, q)| p.exp() * (p - q)).sum();
        kl += divergence;
        worst_kl = worst_kl.max(divergence);
        if let Some(&next) = ids.get(i + 1) {
            loss_got -= q[next as usize];
            loss_want -= p[next as usize];
        }
    }
    let total = ids.len() as f64;
    println!("{} tokens", ids.len());
    println!("mismo token más probable  {same}/{}", ids.len());
    println!("error relativo (logits)   {:.3e}", (error / size).sqrt());
    println!("KL media / peor (nats)    {:.3e} / {worst_kl:.3e}", kl / total);
    println!(
        "perplejidad               {:.4} (referencia {:.4})",
        (loss_got / (total - 1.0)).exp(),
        (loss_want / (total - 1.0)).exp()
    );
    Ok(())
}
