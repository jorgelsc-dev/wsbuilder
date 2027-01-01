//! Tokens por segundo de un GGUF, leyendo un prompt, escribiendo, con varias
//! conversaciones a la vez y, si se da otro más pequeño, con él de borrador:
//! `cargo run --release --example llm_bench -- modelo.gguf [hilos] [leer] [escribir] [borrador.gguf]`.

use std::sync::Arc;
use std::time::Instant;

use wsbuilder::accel::{argmax, Accel, AccelOptions};
use wsbuilder::graph::{GraphChatOptions, GraphModel, GraphModelOptions};
use wsbuilder::ia_lm::GenerateOptions;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let Some(path) = args.first() else {
        return Err("uso: llm_bench modelo.gguf [hilos] [leer] [escribir] [borrador.gguf]".into());
    };
    let number = |at: usize, default: usize| args.get(at).map_or(Ok(default), |v| v.parse());
    let threads = args.get(1).map(|v| v.parse()).transpose()?;
    let (read, write) = (number(2, 128)?.max(1), number(3, 32)?.max(1));

    let accel = Accel::with_options(
        "auto",
        AccelOptions {
            threads,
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
    while ids.len() <= read.max(16) {
        ids.extend(model.encode("El veloz murciélago hindú comía feliz cardillo y kiwi. ")?);
    }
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

    let options = GenerateOptions {
        max_tokens: Some(write as i64),
        temperature: Some(0.0),
        ..GenerateOptions::default()
    };
    for count in [2, 4, 8] {
        let start = Instant::now();
        let written: usize = std::thread::scope(|scope| {
            let chats: Vec<_> = (0..count)
                .map(|k| {
                    let (model, options, ids) = (&model, &options, ids[k..k + 8].to_vec());
                    scope.spawn(move || -> Result<usize, String> {
                        let stream = GraphModel::stream_ids(model, ids, None, options);
                        let mut stream = stream.map_err(|error| error.to_string())?;
                        stream.text().map_err(|error| error.to_string())?;
                        Ok(stream.completion_tokens)
                    })
                })
                .collect();
            chats
                .into_iter()
                .map(|chat| chat.join().map_err(|_| "una conversación falló".to_string())?)
                .sum::<Result<usize, String>>()
        })?;
        println!(
            "{count} a la vez {:>7.2} tokens/s entre todas",
            written as f64 / start.elapsed().as_secs_f64()
        );
    }

    let Some(path) = args.get(4) else {
        return Ok(());
    };
    let small = GraphModelOptions {
        backend: Some(model.accel().clone()),
        ..GraphModelOptions::default()
    };
    let draft = Arc::new(GraphModel::load(path, &small)?);
    let chat = GraphChatOptions {
        enable_thinking: false,
        ..GraphChatOptions::default()
    };
    let questions = [
        ("texto", "Explica en un párrafo por qué el cielo es azul."),
        (
            "código",
            "Escribe una función en Python que lea un CSV y devuelva una lista de diccionarios.",
        ),
    ];
    for (name, question) in questions {
        let (mut speeds, mut texts, mut counts) = (Vec::new(), Vec::new(), (0, 0));
        for draft in [None, Some(draft.clone())] {
            model.set_draft(draft)?;
            let mut cache = model.new_cache();
            let mut stream = model.stream_chat(&question.into(), &chat, Some(&mut cache), &options)?;
            stream.read_prompt(|_, _| true)?;
            let start = Instant::now();
            texts.push(stream.text()?);
            speeds.push(stream.completion_tokens as f64 / start.elapsed().as_secs_f64());
            counts = (stream.accepted_tokens, stream.proposed_tokens);
        }
        println!(
            "{name:<9} {:>8.2} tokens/s; con borrador {:.2} ({:.2} veces, {} aciertos de {}; {})",
            speeds[0],
            speeds[1],
            speeds[1] / speeds[0],
            counts.0,
            counts.1,
            if texts[0] == texts[1] {
                "mismo texto"
            } else {
                "¡otro texto!"
            },
        );
    }
    Ok(())
}
