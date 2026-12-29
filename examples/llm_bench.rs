//! Tokens por segundo de un GGUF, leyendo un prompt y escribiendo:
//! `cargo run --release --example llm_bench -- modelo.gguf [fast|exact] [hilos] [leer] [escribir]`.

use std::sync::Arc;
use std::time::Instant;

use wsbuilder::accel::{argmax, Accel, AccelOptions};
use wsbuilder::graph::{GraphModel, GraphModelOptions};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let Some(path) = args.first() else {
        return Err("uso: llm_bench modelo.gguf [fast|exact] [hilos] [leer] [escribir]".into());
    };
    let number = |at: usize, default: usize| args.get(at).map_or(Ok(default), |v| v.parse());
    let fast = args.get(1).map_or(true, |mode| mode == "fast");
    let threads = args.get(2).map(|v| v.parse()).transpose()?;
    let (read, write) = (number(3, 128)?.max(1), number(4, 32)?.max(1));

    let accel = Accel::with_options(
        "native",
        AccelOptions {
            threads,
            fast: Some(fast),
            ..AccelOptions::default()
        },
    )?;
    println!("{accel:?} simd={}", accel.simd());
    let options = GraphModelOptions {
        backend: Some(Arc::new(accel)),
        ..GraphModelOptions::default()
    };
    let start = Instant::now();
    let model = GraphModel::load(path, &options)?;
    println!("carga     {:>8.2} s", start.elapsed().as_secs_f64());

    let mut ids = Vec::new();
    while ids.len() <= read {
        ids.extend(model.encode("El veloz murciélago hindú comía feliz cardillo y kiwi. ")?);
    }
    ids.truncate(read + 1);
    let mut cache = model.new_cache();
    let start = Instant::now();
    model.prefill(&ids[..read], &mut cache)?;
    println!(
        "lectura   {:>8.2} tokens/s",
        read as f64 / start.elapsed().as_secs_f64()
    );

    let mut out = vec![ids[read]];
    let start = Instant::now();
    for _ in 0..write {
        let logits = model.forward(out[out.len() - 1], cache.length, &mut cache)?;
        out.push(argmax(&logits) as u32);
    }
    println!(
        "escritura {:>8.2} tokens/s",
        write as f64 / start.elapsed().as_secs_f64()
    );
    println!("ids       {:?}", &out[1..out.len().min(17)]);
    Ok(())
}
