//! Modelo de lenguaje nativo a nivel de byte, entrenado y ejecutado sin
//! dependencias.
//!
//! [`ByteLanguageModel`] lee los últimos `context` bytes de un texto UTF-8 y
//! predice el siguiente byte con una red pequeña (un embedding por byte, una o
//! más capas `tanh` y un softmax sobre los 256 bytes más un token de fin de
//! texto): el modelo de lenguaje neuronal probabilístico clásico.
//!
//! * [`ByteLanguageModel::fit`] lo entrena con descenso de gradiente
//!   estocástico (o [`fit_chat`](ByteLanguageModel::fit_chat) con
//!   conversaciones).
//! * [`ByteLanguageModel::generate`] / [`stream`](ByteLanguageModel::stream)
//!   muestrean texto con `temperature`, `top_k`, `top_p`, `repeat_penalty`,
//!   `stop` y `seed`.
//! * [`save`](ByteLanguageModel::save) / [`load`](ByteLanguageModel::load)
//!   usan el formato NDJSON de wsbuilder (arquitectura `wsbuilder.bytelm`).
//!
//! Con la misma semilla, entrenar y generar da siempre exactamente los mismos
//! pesos y el mismo texto (generador MT19937 y sumas compensadas).

use std::collections::HashSet;
use std::fmt;
use std::path::Path;
use std::sync::{Arc, Mutex};

use crate::bpe::Utf8StreamDecoder;
use crate::ia::{check_cancelled, py_max, py_sum, IaError, IaResult};
use crate::json::Json;
use crate::ndjson_model::{ModelReader, ModelWriter};
use crate::pyrandom::PyRandom;
use crate::tasks::{TaskContext, TaskHandle, TaskManager};
use crate::unicode::py_repr;

/// Arquitectura de los ficheros NDJSON del modelo.
pub const BYTELM_ARCHITECTURE: &str = "wsbuilder.bytelm";
const BYTES: usize = 256;
/// Relleno antes del comienzo del texto.
pub const BOS: usize = 256;
/// Fin de texto.
pub const EOS: usize = 257;
/// Tamaño del vocabulario (256 bytes, BOS y EOS).
pub const VOCAB: usize = 258;
const CHAT_ROLES: [&str; 4] = ["system", "user", "assistant", "tool"];
/// Parada por defecto del chat: el comienzo del siguiente mensaje.
pub const CHAT_STOP: &str = "\n<|";

fn value_err<T>(message: impl Into<String>) -> IaResult<T> {
    Err(IaError::Value(message.into()))
}

/// Texto de un valor JSON (las cadenas sin comillas).
fn py_str(value: &Json) -> String {
    match value {
        Json::Str(s) => s.clone(),
        other => other.py_repr(),
    }
}

/// El texto de un chat: un bloque `<|rol|>contenido` por mensaje.
///
/// Los mensajes se separan con un salto de línea. Con
/// `add_generation_prompt` el texto acaba en `<|assistant|>` para que el
/// modelo continúe con la respuesta; los textos de entrenamiento no lo llevan.
pub fn format_chat(messages: &[Json], add_generation_prompt: bool) -> IaResult<String> {
    let mut parts = Vec::with_capacity(messages.len() + 1);
    for message in messages {
        let role = message.get("role").map(py_str).unwrap_or_default();
        if !CHAT_ROLES.contains(&role.as_str()) {
            return value_err(format!("unknown message role {}", py_repr(&role)));
        }
        let content = message.get("content").map(py_str).unwrap_or_default();
        parts.push(format!("<|{role}|>{content}"));
    }
    if add_generation_prompt {
        parts.push("<|assistant|>".to_string());
    }
    Ok(parts.join("\n"))
}

/// Un mensaje de usuario como chat (`format_chat("texto")`).
pub fn format_chat_text(text: &str, add_generation_prompt: bool) -> String {
    let message = crate::obj!("role" => "user", "content" => text);
    format_chat(std::slice::from_ref(&message), add_generation_prompt).unwrap()
}

fn positive(value: usize, name: &str) -> IaResult<usize> {
    if value < 1 {
        return value_err(format!("{name} must be a positive integer"));
    }
    Ok(value)
}

fn positive_json(value: Option<&Json>, name: &str) -> IaResult<usize> {
    match value {
        Some(Json::Int(v)) if *v >= 1 => Ok(*v as usize),
        _ => value_err(format!("{name} must be a positive integer")),
    }
}

fn softmax_in_place(logits: &mut [f64]) {
    let peak = py_max(logits);
    let mut total = 0.0;
    for value in logits.iter_mut() {
        let exp = (*value - peak).exp();
        *value = exp;
        total += exp;
    }
    let inverse = 1.0 / total;
    for value in logits.iter_mut() {
        *value *= inverse;
    }
}

fn dot(row: &[f64], values: &[f64]) -> f64 {
    py_sum(row.iter().zip(values).map(|(a, b)| a * b))
}

/// Opciones de muestreo de [`sample_token`].
#[derive(Clone, Debug)]
pub struct SampleOptions<'a> {
    pub temperature: f64,
    pub top_k: Option<i64>,
    pub top_p: Option<f64>,
    pub recent: &'a [usize],
    pub repeat_penalty: Option<f64>,
}

impl Default for SampleOptions<'_> {
    fn default() -> Self {
        SampleOptions {
            temperature: 1.0,
            top_k: None,
            top_p: None,
            recent: &[],
            repeat_penalty: None,
        }
    }
}

/// Elige un id de `probabilities` (que la penalización cambia en su sitio).
///
/// `repeat_penalty` divide la probabilidad de cada id de `recent`;
/// `temperature <= 0` elige el más probable; si no, las probabilidades se
/// elevan a `1 / temperature`, se cortan a los `top_k` más probables y al
/// menor conjunto cuya masa llega a `top_p`, y se sortea un id con `rng`.
pub fn sample_token(probabilities: &mut [f64], rng: &mut PyRandom, options: &SampleOptions) -> usize {
    if let Some(penalty) = options.repeat_penalty {
        if penalty != 0.0 && penalty != 1.0 {
            let unique: HashSet<usize> = options.recent.iter().copied().collect();
            for token in unique {
                if token < probabilities.len() {
                    probabilities[token] /= penalty;
                }
            }
        }
    }
    let count = probabilities.len();
    if options.temperature <= 0.0 {
        // max(ids, key=...): el primero de los mayores.
        let mut best = 0;
        for index in 1..count {
            if probabilities[index] > probabilities[best] {
                best = index;
            }
        }
        return best;
    }
    let power = 1.0 / options.temperature;
    if let Some(choice) = sample_few(probabilities, power, rng, options) {
        return choice;
    }
    sample_all(probabilities, power, rng, options)
}

/// [`sample_token`] con `temperature > 0`, ordenando todo el vocabulario.
fn sample_all(probabilities: &[f64], power: f64, rng: &mut PyRandom, options: &SampleOptions) -> usize {
    let count = probabilities.len();
    let powered;
    let probabilities: &[f64] = if options.temperature != 1.0 {
        powered = probabilities
            .iter()
            .map(|&p| if p > 0.0 { p.powf(power) } else { 0.0 })
            .collect::<Vec<f64>>();
        &powered
    } else {
        probabilities
    };
    // sorted(ids, key, reverse=True): estable, de mayor a menor.
    let mut ranked: Vec<usize> = (0..count).collect();
    ranked.sort_by(|&a, &b| {
        probabilities[b]
            .partial_cmp(&probabilities[a])
            .unwrap_or(std::cmp::Ordering::Equal)
    });
    if let Some(top_k) = options.top_k.filter(|k| *k != 0) {
        ranked.truncate(top_k.max(1) as usize);
    }
    sample_ranked(ranked, |t| probabilities[t], rng, options)
}

/// El final de [`sample_token`]: el corte de `top_p` y el sorteo entre los ids
/// `ranked`, de más a menos probables.
fn sample_ranked(
    mut ranked: Vec<usize>,
    probability: impl Fn(usize) -> f64,
    rng: &mut PyRandom,
    options: &SampleOptions,
) -> usize {
    if let Some(top_p) = options.top_p.filter(|p| 0.0 < *p && *p < 1.0) {
        let mut total = py_sum(ranked.iter().map(|&t| probability(t)));
        if total == 0.0 {
            total = 1.0;
        }
        let mut kept = Vec::new();
        let mut running = 0.0;
        for &token in &ranked {
            kept.push(token);
            running += probability(token) / total;
            if running >= top_p {
                break;
            }
        }
        ranked = kept;
    }
    let weights: Vec<f64> = ranked.iter().map(|&t| probability(t)).collect();
    if py_sum(weights.iter().copied()).partial_cmp(&0.0) != Some(std::cmp::Ordering::Greater) {
        return ranked[0];
    }
    match rng.choice_weighted(&weights) {
        Some(index) => ranked[index],
        None => ranked[0],
    }
}

/// Vocabulario a partir del cual [`sample_few`] sale a cuenta.
const FEW_MIN_VOCAB: usize = 1024;
/// Partes de la probabilidad mayor por debajo de las que un id solo se acota:
/// se prueba la siguiente si con la anterior no se puede decidir.
const FEW_FLOORS: [f64; 3] = [1e-4, 1e-6, 1e-8];
/// Margen relativo de las comparaciones de [`sample_few`], muy por encima del
/// error de redondeo de sumar todo un vocabulario.
const FEW_MARGIN: f64 = 1e-9;

/// [`sample_token`] con `temperature > 0` sin elevar ni ordenar todo el
/// vocabulario: solo los ids que pueden salir. Da el mismo id y deja `rng`
/// igual; `None` (sin tocar `rng`) si no se puede asegurar.
fn sample_few(probabilities: &[f64], power: f64, rng: &mut PyRandom, options: &SampleOptions) -> Option<usize> {
    let count = probabilities.len();
    if count < FEW_MIN_VOCAB || !(1e-3..=1e3).contains(&power) {
        return None;
    }
    let raise = |p: f64| if power == 1.0 { p } else { p.powf(power) };
    // Los ids de probabilidad >= `floor`, ya elevada y de mayor a menor; los
    // empates, por id, como en una ordenación estable.
    let rank = |floor: f64| {
        let mut ranked: Vec<(f64, usize)> = probabilities
            .iter()
            .enumerate()
            .filter(|(_, &p)| p >= floor)
            .map(|(id, &p)| (raise(p), id))
            .collect();
        ranked.sort_unstable_by(|a, b| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)));
        ranked
    };
    let mut peak = 0.0f64;
    for &p in probabilities {
        if !(0.0..=f64::MAX).contains(&p) {
            return None;
        }
        peak = peak.max(p);
    }
    if let Some(top_k) = options.top_k.filter(|k| *k != 0) {
        let top_k = top_k.max(1) as usize;
        if top_k >= count {
            return None;
        }
        let mut values = probabilities.to_vec();
        let last = *values.select_nth_unstable_by(top_k - 1, |a, b| b.total_cmp(a)).1;
        // Uno bastante menor que el último no puede adelantarlo al redondear,
        // salvo que la potencia se quede sin precisión.
        if raise(last) < 1e-290 {
            return None;
        }
        let mut ranked = rank(last * (1.0 - 1e-6));
        ranked.truncate(top_k);
        let ids = (0..ranked.len()).collect();
        return Some(ranked[sample_ranked(ids, |t| ranked[t].0, rng, options)].1);
    }
    let highest = raise(peak);
    if power < 1.0 || highest < 1e-290 {
        return None;
    }
    let top_p = options.top_p.filter(|p| 0.0 < *p && *p < 1.0);
    let mut ahead = rng.clone();
    let part = top_p.unwrap_or_else(|| ahead.random());
    for share in FEW_FLOORS {
        let floor = peak * share;
        let ranked = rank(floor);
        let held: f64 = ranked.iter().map(|(p, _)| p).sum();
        // Lo que falta, como mucho: si p / peak <= share y power >= 1,
        // (p / peak)^power <= p / peak * share^(power - 1).
        let rest: f64 = probabilities.iter().map(|&p| if p < floor { p } else { 0.0 }).sum();
        let rest = rest / peak * share.powf(power - 1.0) * highest;
        let low = part * held * (1.0 - FEW_MARGIN);
        let high = part * (held + rest) * (1.0 + FEW_MARGIN);
        // Dónde llega la suma a esa parte del total, si no depende de lo que falta.
        let mut running = 0.0;
        let mut first = None;
        for (index, (p, _)) in ranked.iter().enumerate() {
            running += p;
            if running < low {
                continue;
            }
            let first = *first.get_or_insert(index);
            if running < high {
                continue;
            }
            if first != index {
                break;
            }
            if top_p.is_some() {
                let weights: Vec<f64> = ranked[..=index].iter().map(|(p, _)| *p).collect();
                return Some(ranked[rng.choice_weighted(&weights).unwrap_or(0)].1);
            }
            *rng = ahead;
            return Some(ranked[index].1);
        }
    }
    None
}

/// Una época del historial de entrenamiento.
#[derive(Clone, Debug, PartialEq)]
pub struct LmEpoch {
    pub epoch: i64,
    /// Pérdida media en nats por byte.
    pub loss: f64,
    /// `None` en los historiales leídos de un fichero.
    pub learning_rate: Option<f64>,
}

impl LmEpoch {
    /// `{"epoch", "loss", "learning_rate"}`.
    pub fn to_json(&self) -> Json {
        let mut entry = crate::obj!("epoch" => self.epoch, "loss" => self.loss);
        if let Some(rate) = self.learning_rate {
            entry.set("learning_rate", rate);
        }
        entry
    }
}

/// Opciones de [`ByteLanguageModel::fit`].
pub struct LmFitOptions<'a> {
    pub epochs: usize,
    pub learning_rate: f64,
    /// Factor del ritmo de aprendizaje tras cada época.
    pub decay: f64,
    pub shuffle: bool,
    pub seed: Option<i64>,
    pub max_samples: usize,
    /// `progress(epoch, mean_loss)` tras cada época.
    pub progress: Option<&'a dyn Fn(i64, f64)>,
    /// Tarea que puede cancelar el entrenamiento.
    pub task: Option<&'a TaskContext>,
}

impl Default for LmFitOptions<'_> {
    fn default() -> Self {
        LmFitOptions {
            epochs: 10,
            learning_rate: 0.05,
            decay: 0.9,
            shuffle: true,
            seed: None,
            max_samples: 5_000_000,
            progress: None,
            task: None,
        }
    }
}

/// Opciones de generación (las que no se dan toman su valor por defecto).
#[derive(Clone, Debug, Default, PartialEq)]
pub struct GenerateOptions {
    /// Bytes como máximo (256).
    pub max_tokens: Option<i64>,
    /// 0.8; `<= 0` elige siempre el byte más probable.
    pub temperature: Option<f64>,
    pub top_k: Option<i64>,
    pub top_p: Option<f64>,
    pub repeat_penalty: Option<f64>,
    /// Textos que terminan la generación (no se incluyen).
    pub stop: Option<Vec<String>>,
    pub seed: Option<i64>,
}

impl GenerateOptions {
    /// Cada opción de `self`, o la de `defaults` si falta.
    pub fn or(&self, defaults: &GenerateOptions) -> GenerateOptions {
        GenerateOptions {
            max_tokens: self.max_tokens.or(defaults.max_tokens),
            temperature: self.temperature.or(defaults.temperature),
            top_k: self.top_k.or(defaults.top_k),
            top_p: self.top_p.or(defaults.top_p),
            repeat_penalty: self.repeat_penalty.or(defaults.repeat_penalty),
            stop: self.stop.clone().or_else(|| defaults.stop.clone()),
            seed: self.seed.or(defaults.seed),
        }
    }
}

/// Resultado completo de una generación.
#[derive(Clone, Debug, PartialEq)]
pub struct Generation {
    pub text: String,
    /// `"stop"` (fin de texto o parada) o `"length"`.
    pub finish_reason: &'static str,
    /// Bytes generados.
    pub completion_tokens: usize,
}

/// Modelo de lenguaje neuronal a nivel de byte (ver el módulo).
///
/// `context` es cuántos bytes anteriores ve el modelo, `embedding` el tamaño
/// del vector de cada byte y `hidden` los tamaños de las capas `tanh`.
#[derive(Clone, Debug)]
pub struct ByteLanguageModel {
    pub context: usize,
    pub embedding: usize,
    pub hidden: Vec<usize>,
    /// `VOCAB` x `embedding`.
    pub embeddings: Vec<Vec<f64>>,
    /// (pesos `salidas x entradas`, sesgos) por capa oculta.
    pub layers: Vec<(Vec<Vec<f64>>, Vec<f64>)>,
    /// `VOCAB` x última capa.
    pub output_weights: Vec<Vec<f64>>,
    pub output_biases: Vec<f64>,
    pub trained_bytes: u64,
    pub history: Vec<LmEpoch>,
}

impl fmt::Display for ByteLanguageModel {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let hidden: Vec<String> = self.hidden.iter().map(usize::to_string).collect();
        write!(
            f,
            "<ByteLanguageModel context={} embedding={} hidden=[{}] parameters={}>",
            self.context,
            self.embedding,
            hidden.join(", "),
            self.parameter_count()
        )
    }
}

impl ByteLanguageModel {
    /// Modelo con pesos aleatorios (`seed` los hace reproducibles).
    pub fn new(context: usize, embedding: usize, hidden: &[usize], seed: Option<i64>) -> IaResult<Self> {
        let context = positive(context, "context")?;
        let embedding = positive(embedding, "embedding")?;
        let hidden = hidden
            .iter()
            .map(|&s| positive(s, "hidden size"))
            .collect::<IaResult<Vec<usize>>>()?;
        if hidden.is_empty() {
            return value_err("hidden needs at least one layer");
        }
        if context > 4096 || embedding > 4096 || hidden.iter().max().copied().unwrap_or(0) > 65536 {
            return value_err("model sizes are too large");
        }
        let mut rng = match seed {
            Some(seed) => PyRandom::from_i64(seed),
            None => PyRandom::new(None),
        };
        let embeddings = (0..VOCAB)
            .map(|_| (0..embedding).map(|_| rng.gauss(0.0, 0.5)).collect())
            .collect::<Vec<Vec<f64>>>();
        let mut layers = Vec::with_capacity(hidden.len());
        let mut inputs = context * embedding;
        for &size in &hidden {
            let scale = 1.0 / (inputs as f64).sqrt();
            let weights = (0..size)
                .map(|_| (0..inputs).map(|_| rng.uniform(-scale, scale)).collect())
                .collect();
            layers.push((weights, vec![0.0; size]));
            inputs = size;
        }
        let scale = 1.0 / (inputs as f64).sqrt();
        let output_weights = (0..VOCAB)
            .map(|_| (0..inputs).map(|_| rng.uniform(-scale, scale)).collect())
            .collect();
        Ok(ByteLanguageModel {
            context,
            embedding,
            hidden,
            embeddings,
            layers,
            output_weights,
            output_biases: vec![0.0; VOCAB],
            trained_bytes: 0,
            history: Vec::new(),
        })
    }

    /// Modelo con los tamaños por defecto (24, 12, `[96]`).
    pub fn with_defaults(seed: Option<i64>) -> IaResult<Self> {
        ByteLanguageModel::new(24, 12, &[96], seed)
    }

    /// Número de parámetros.
    pub fn parameter_count(&self) -> usize {
        let mut total = VOCAB * self.embedding;
        for (weights, biases) in &self.layers {
            total += weights.len() * weights.first().map_or(0, Vec::len) + biases.len();
        }
        total + VOCAB * self.hidden.last().copied().unwrap_or(0) + VOCAB
    }

    /// Resumen JSON del modelo.
    pub fn describe(&self) -> Json {
        crate::obj!(
            "architecture" => BYTELM_ARCHITECTURE,
            "context" => self.context,
            "embedding" => self.embedding,
            "hidden" => Json::Array(self.hidden.iter().map(|&h| Json::from(h)).collect()),
            "vocab_size" => VOCAB,
            "parameters" => self.parameter_count(),
            "trained_bytes" => self.trained_bytes,
        )
    }

    // -- la red ----------------------------------------------------------------

    fn window(&self, tokens: &[usize]) -> Vec<usize> {
        let start = tokens.len().saturating_sub(self.context);
        let mut window = vec![BOS; self.context - (tokens.len() - start)];
        window.extend_from_slice(&tokens[start..]);
        window
    }

    /// Activaciones de cada capa y logits de salida para una ventana.
    fn forward(&self, window: &[usize]) -> (Vec<Vec<f64>>, Vec<f64>) {
        let mut values = Vec::with_capacity(window.len() * self.embedding);
        for &token in window {
            values.extend_from_slice(&self.embeddings[token]);
        }
        let mut activations = vec![values];
        for (weights, biases) in &self.layers {
            let last = activations.last().unwrap();
            let next: Vec<f64> = weights
                .iter()
                .zip(biases)
                .map(|(row, bias)| (bias + dot(row, last)).tanh())
                .collect();
            activations.push(next);
        }
        let last = activations.last().unwrap();
        let logits = self
            .output_weights
            .iter()
            .zip(&self.output_biases)
            .map(|(row, bias)| bias + dot(row, last))
            .collect();
        (activations, logits)
    }

    /// Probabilidad de cada uno de los 258 tokens que siguen a `tokens`.
    pub fn next_token_probabilities(&self, tokens: &[usize]) -> Vec<f64> {
        let mut logits = self.forward(&self.window(tokens)).1;
        softmax_in_place(&mut logits);
        logits
    }

    fn train_step(&mut self, window: &[usize], target: usize, learning_rate: f64) -> f64 {
        let (activations, mut grad) = self.forward(window);
        softmax_in_place(&mut grad);
        let loss = -grad[target].max(1e-300).ln();
        grad[target] -= 1.0;
        let last = activations.last().unwrap();
        let width = last.len();
        // Capa de salida: el gradiente hacia la última capa oculta usa los
        // pesos antes de actualizarlos.
        let mut grad_hidden = vec![0.0; width];
        for (token, &g) in grad.iter().enumerate() {
            if -1e-7 < g && g < 1e-7 {
                continue;
            }
            let row = &mut self.output_weights[token];
            for j in 0..width {
                grad_hidden[j] += g * row[j];
            }
            let step = learning_rate * g;
            for j in 0..width {
                row[j] -= step * last[j];
            }
            self.output_biases[token] -= step;
        }
        // Capas ocultas, de la última a la primera.
        for index in (0..self.layers.len()).rev() {
            let (weights, biases) = &mut self.layers[index];
            let outputs = &activations[index + 1];
            let inputs = &activations[index];
            let size = inputs.len();
            let grad_z: Vec<f64> = grad_hidden
                .iter()
                .zip(outputs)
                .map(|(g, o)| g * (1.0 - o * o))
                .collect();
            let mut grad_inputs = vec![0.0; size];
            for (unit, &g) in grad_z.iter().enumerate() {
                if g == 0.0 {
                    continue;
                }
                let row = &mut weights[unit];
                for j in 0..size {
                    grad_inputs[j] += g * row[j];
                }
                let step = learning_rate * g;
                for j in 0..size {
                    row[j] -= step * inputs[j];
                }
                biases[unit] -= step;
            }
            grad_hidden = grad_inputs;
        }
        // Embeddings de los bytes de la ventana.
        let size = self.embedding;
        for (position, &token) in window.iter().enumerate() {
            let vector = &mut self.embeddings[token];
            let offset = position * size;
            for j in 0..size {
                vector[j] -= learning_rate * grad_hidden[offset + j];
            }
        }
        loss
    }

    // -- entrenamiento -----------------------------------------------------------

    /// Tokens de cada texto con el relleno inicial y EOS; las muestras son
    /// `(texto, posición del objetivo)`.
    fn samples<S: AsRef<str>>(&self, texts: &[S]) -> (Vec<Vec<usize>>, Vec<(u32, u32)>) {
        let mut streams = Vec::with_capacity(texts.len());
        let mut samples = Vec::new();
        for (text_index, text) in texts.iter().enumerate() {
            let mut tokens = vec![BOS; self.context];
            tokens.extend(text.as_ref().bytes().map(usize::from));
            tokens.push(EOS);
            for index in self.context..tokens.len() {
                samples.push((text_index as u32, index as u32));
            }
            streams.push(tokens);
        }
        (streams, samples)
    }

    /// Entrena con `texts`; devuelve el historial de esta llamada.
    ///
    /// Cada texto se aprende de su primer byte al final, seguido del token de
    /// fin de texto. Tras cada época el ritmo se multiplica por `decay`.
    pub fn fit<S: AsRef<str>>(&mut self, texts: &[S], options: &LmFitOptions) -> IaResult<Vec<LmEpoch>> {
        let epochs = positive(options.epochs, "epochs")?;
        if options.learning_rate.partial_cmp(&0.0) != Some(std::cmp::Ordering::Greater) {
            return value_err("learning_rate must be positive");
        }
        let (streams, mut samples) = self.samples(texts);
        if samples.is_empty() {
            return value_err("there is no text to learn from");
        }
        if samples.len() > options.max_samples {
            return value_err(format!(
                "{} training bytes exceed max_samples={}",
                samples.len(),
                options.max_samples
            ));
        }
        let mut rng = match options.seed {
            Some(seed) => PyRandom::from_i64(seed),
            None => PyRandom::new(None),
        };
        let mut rate = options.learning_rate;
        let mut history = Vec::with_capacity(epochs);
        let context = self.context;
        for epoch in 1..=epochs as i64 {
            if options.shuffle {
                rng.shuffle(&mut samples);
            }
            let mut total = 0.0;
            for (count, &(text, index)) in samples.iter().enumerate() {
                if count % 256 == 0 {
                    check_cancelled(options.task)?;
                }
                let tokens = &streams[text as usize];
                let index = index as usize;
                total += self.train_step(&tokens[index - context..index], tokens[index], rate);
            }
            let mean = total / samples.len() as f64;
            if !mean.is_finite() {
                return Err(IaError::Runtime("training diverged; lower the learning_rate".into()));
            }
            let entry = LmEpoch {
                epoch,
                loss: mean,
                learning_rate: Some(rate),
            };
            history.push(entry.clone());
            self.history.push(entry);
            if let Some(progress) = options.progress {
                progress(epoch, mean);
            }
            rate *= options.decay;
        }
        self.trained_bytes += (samples.len() * epochs) as u64;
        Ok(history)
    }

    /// Entrena con conversaciones: listas de mensajes `{"role", "content"}`.
    pub fn fit_chat(&mut self, conversations: &[Vec<Json>], options: &LmFitOptions) -> IaResult<Vec<LmEpoch>> {
        let texts = conversations
            .iter()
            .map(|c| format_chat(c, false))
            .collect::<IaResult<Vec<String>>>()?;
        self.fit(&texts, options)
    }

    /// `exp` de la pérdida media por byte de `text` (menos es mejor).
    pub fn perplexity(&self, text: &str) -> f64 {
        let (streams, samples) = self.samples(&[text]);
        let mut total = 0.0;
        for &(_, index) in &samples {
            let index = index as usize;
            let mut probabilities = self.forward(&streams[0][index - self.context..index]).1;
            softmax_in_place(&mut probabilities);
            total -= probabilities[streams[0][index]].max(1e-300).ln();
        }
        (total / samples.len() as f64).exp()
    }

    // -- generación --------------------------------------------------------------

    /// Iterador de trozos de texto que continúan `prompt`.
    ///
    /// `max_tokens` cuenta bytes. La generación termina con el token de fin,
    /// en `max_tokens` o antes de cualquier texto de `stop`.
    pub fn stream(&self, prompt: &str, options: &GenerateOptions) -> IaResult<ByteLmStream<'_>> {
        let max_tokens = options.max_tokens.unwrap_or(256);
        if max_tokens < 0 {
            return value_err("max_tokens must not be negative");
        }
        let stops: Vec<String> = options
            .stop
            .iter()
            .flatten()
            .filter(|s| !s.is_empty())
            .cloned()
            .collect();
        let holdback = stops.iter().map(|s| s.chars().count()).max().unwrap_or(1) - 1;
        Ok(ByteLmStream {
            model: self,
            rng: match options.seed {
                Some(seed) => PyRandom::from_i64(seed),
                None => PyRandom::new(None),
            },
            tokens: prompt.bytes().map(usize::from).collect(),
            decoder: Utf8StreamDecoder::new(),
            temperature: options.temperature.unwrap_or(0.8),
            top_k: options.top_k,
            top_p: options.top_p,
            repeat_penalty: options.repeat_penalty,
            stops,
            holdback,
            remaining: max_tokens as usize,
            pending: String::new(),
            done: false,
            finish_reason: "length",
            completion_tokens: 0,
        })
    }

    /// Generación completa con su motivo de fin.
    pub fn generate_full(&self, prompt: &str, options: &GenerateOptions) -> IaResult<Generation> {
        let mut stream = self.stream(prompt, options)?;
        let text: String = stream.by_ref().collect();
        Ok(Generation {
            text,
            finish_reason: stream.finish_reason,
            completion_tokens: stream.completion_tokens,
        })
    }

    /// El texto que continúa `prompt`.
    pub fn generate(&self, prompt: &str, options: &GenerateOptions) -> IaResult<String> {
        Ok(self.generate_full(prompt, options)?.text)
    }

    /// Respuesta del asistente a `messages` (parada por defecto `"\n<|"`).
    pub fn chat(&self, messages: &[Json], options: &GenerateOptions) -> IaResult<String> {
        let mut options = options.clone();
        if options.stop.is_none() {
            options.stop = Some(vec![CHAT_STOP.to_string()]);
        }
        self.generate(&format_chat(messages, true)?, &options)
    }

    // -- persistencia (NDJSON) -------------------------------------------------

    /// [`ModelWriter`] con este modelo.
    pub fn to_model(&self, dtype: &str, name: Option<&str>) -> IaResult<ModelWriter> {
        let mut writer = ModelWriter::new(Some(BYTELM_ARCHITECTURE), name);
        writer.add_metadata("context", self.context)?;
        writer.add_metadata("embedding", self.embedding)?;
        writer.add_metadata(
            "hidden",
            Json::Array(self.hidden.iter().map(|&h| Json::from(h)).collect()),
        )?;
        writer.add_metadata("vocab_size", VOCAB)?;
        writer.add_metadata("tokenizer", "utf-8 bytes, 256=bos, 257=eos")?;
        writer.add_metadata(
            "chat_template",
            "<|role|>content, one message per line, then <|assistant|>",
        )?;
        writer.add_metadata("trained_bytes", self.trained_bytes)?;
        let start = self.history.len().saturating_sub(100);
        let history = self.history[start..]
            .iter()
            .map(|e| crate::obj!("epoch" => e.epoch, "loss" => e.loss))
            .collect();
        writer.add_metadata("history", Json::Array(history))?;
        writer.add_rows("tok_embd.weight", &self.embeddings, dtype, "json")?;
        for (index, (weights, biases)) in self.layers.iter().enumerate() {
            writer.add_rows(&format!("blk.{index}.weight"), weights, dtype, "json")?;
            writer.add_tensor(&format!("blk.{index}.bias"), biases, None, dtype, "json")?;
        }
        writer.add_rows("output.weight", &self.output_weights, dtype, "json")?;
        writer.add_tensor("output.bias", &self.output_biases, None, dtype, "json")?;
        Ok(writer)
    }

    /// Escribe el modelo y sus pesos en un fichero NDJSON (de forma atómica).
    pub fn save(&self, path: impl AsRef<Path>, dtype: &str, name: Option<&str>) -> IaResult<()> {
        self.to_model(dtype, name)?.write(path)?;
        Ok(())
    }

    /// Lee el modelo de un [`ModelReader`] abierto.
    pub fn from_reader(reader: &ModelReader) -> IaResult<Self> {
        if reader.architecture() != Some(BYTELM_ARCHITECTURE) {
            let shown = reader.architecture().map(py_repr).unwrap_or_else(|| "None".into());
            return value_err(format!("not a wsbuilder byte language model (architecture {shown})"));
        }
        let meta = &reader.metadata;
        if meta.get("vocab_size").is_some_and(|v| v.as_i64() != Some(VOCAB as i64)) {
            return value_err("unsupported vocabulary size");
        }
        let context = positive_json(meta.get("context"), "context")?;
        let embedding = positive_json(meta.get("embedding"), "embedding")?;
        let hidden = match meta.get("hidden") {
            Some(Json::Array(items)) => items
                .iter()
                .map(|v| positive_json(Some(v), "hidden size"))
                .collect::<IaResult<Vec<usize>>>()?,
            _ => Vec::new(),
        };
        if hidden.is_empty() {
            return value_err("the model has no hidden layers");
        }
        let shape_text = |shape: &[usize]| match shape {
            [one] => format!("({one},)"),
            dims => format!("({})", dims.iter().map(usize::to_string).collect::<Vec<_>>().join(", ")),
        };
        let matrix = |name: &str, rows: usize, cols: usize| -> IaResult<Vec<Vec<f64>>> {
            let tensor = reader.tensor(name)?;
            if tensor.shape != [rows, cols] {
                return value_err(format!(
                    "{name} has shape {}, expected {}",
                    shape_text(&tensor.shape),
                    shape_text(&[rows, cols])
                ));
            }
            Ok(tensor.rows()?)
        };
        let vector = |name: &str, size: usize| -> IaResult<Vec<f64>> {
            let tensor = reader.tensor(name)?;
            if tensor.shape != [size] {
                return value_err(format!(
                    "{name} has shape {}, expected {}",
                    shape_text(&tensor.shape),
                    shape_text(&[size])
                ));
            }
            Ok(tensor.values()?)
        };
        let embeddings = matrix("tok_embd.weight", VOCAB, embedding)?;
        let mut layers = Vec::with_capacity(hidden.len());
        let mut inputs = context * embedding;
        for (index, &size) in hidden.iter().enumerate() {
            layers.push((
                matrix(&format!("blk.{index}.weight"), size, inputs)?,
                vector(&format!("blk.{index}.bias"), size)?,
            ));
            inputs = size;
        }
        let output_weights = matrix("output.weight", VOCAB, inputs)?;
        let output_biases = vector("output.bias", VOCAB)?;
        let trained_bytes = meta.get("trained_bytes").and_then(Json::as_i64).unwrap_or(0).max(0) as u64;
        let history = match meta.get("history") {
            Some(Json::Array(items)) => items
                .iter()
                .map(|e| LmEpoch {
                    epoch: e.get("epoch").and_then(Json::as_i64).unwrap_or(0),
                    loss: e.get("loss").and_then(Json::as_f64).unwrap_or(f64::NAN),
                    learning_rate: e.get("learning_rate").and_then(Json::as_f64),
                })
                .collect(),
            _ => Vec::new(),
        };
        Ok(ByteLanguageModel {
            context,
            embedding,
            hidden,
            embeddings,
            layers,
            output_weights,
            output_biases,
            trained_bytes,
            history,
        })
    }

    /// Lee un modelo escrito por [`save`](Self::save).
    pub fn load(path: impl AsRef<Path>) -> IaResult<Self> {
        let reader = ModelReader::open(path)?;
        let model = ByteLanguageModel::from_reader(&reader);
        reader.close();
        model
    }
}

/// Generación en curso de [`ByteLanguageModel::stream`] (un iterador de trozos).
pub struct ByteLmStream<'a> {
    model: &'a ByteLanguageModel,
    rng: PyRandom,
    tokens: Vec<usize>,
    decoder: Utf8StreamDecoder,
    temperature: f64,
    top_k: Option<i64>,
    top_p: Option<f64>,
    repeat_penalty: Option<f64>,
    stops: Vec<String>,
    holdback: usize,
    remaining: usize,
    pending: String,
    done: bool,
    finish_reason: &'static str,
    completion_tokens: usize,
}

impl ByteLmStream<'_> {
    /// `"stop"` o `"length"` (válido cuando el iterador termina).
    pub fn finish_reason(&self) -> &'static str {
        self.finish_reason
    }

    /// Bytes generados hasta ahora.
    pub fn completion_tokens(&self) -> usize {
        self.completion_tokens
    }
}

impl Iterator for ByteLmStream<'_> {
    type Item = String;

    fn next(&mut self) -> Option<String> {
        if self.done {
            return None;
        }
        while self.remaining > 0 {
            self.remaining -= 1;
            let mut probabilities = self.model.next_token_probabilities(&self.tokens);
            let start = self.tokens.len().saturating_sub(self.model.context);
            let options = SampleOptions {
                temperature: self.temperature,
                top_k: self.top_k,
                top_p: self.top_p,
                recent: &self.tokens[start..],
                repeat_penalty: self.repeat_penalty,
            };
            let token = sample_token(&mut probabilities, &mut self.rng, &options);
            if token >= BYTES {
                self.finish_reason = "stop";
                break;
            }
            self.tokens.push(token);
            self.completion_tokens += 1;
            let text = self.decoder.decode(&[token as u8]);
            self.pending.push_str(&text);
            if !self.stops.is_empty() {
                let cut = self.stops.iter().filter_map(|s| self.pending.find(s.as_str())).min();
                if let Some(cut) = cut {
                    self.done = true;
                    self.finish_reason = "stop";
                    let piece = self.pending[..cut].to_string();
                    return if piece.is_empty() { None } else { Some(piece) };
                }
                let length = self.pending.chars().count();
                if length > self.holdback {
                    let ready = length - self.holdback;
                    let split = self
                        .pending
                        .char_indices()
                        .nth(ready)
                        .map_or(self.pending.len(), |(i, _)| i);
                    let rest = self.pending.split_off(split);
                    return Some(std::mem::replace(&mut self.pending, rest));
                }
            } else if !self.pending.is_empty() {
                return Some(std::mem::take(&mut self.pending));
            }
        }
        self.done = true;
        let tail = self.decoder.flush();
        self.pending.push_str(&tail);
        if self.pending.is_empty() {
            None
        } else {
            Some(std::mem::take(&mut self.pending))
        }
    }
}

/// Uso de tokens de una respuesta (bytes).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Usage {
    pub prompt_tokens: usize,
    pub completion_tokens: usize,
    pub total_tokens: usize,
}

/// Respuesta de [`NativeBackend`].
#[derive(Clone, Debug, PartialEq)]
pub struct Completion {
    pub text: String,
    pub finish_reason: &'static str,
    pub usage: Usage,
}

impl Completion {
    /// `{"text", "finish_reason", "usage": {...}}`.
    pub fn to_json(&self) -> Json {
        crate::obj!(
            "text" => self.text.as_str(),
            "finish_reason" => self.finish_reason,
            "usage" => crate::obj!(
                "prompt_tokens" => self.usage.prompt_tokens,
                "completion_tokens" => self.usage.completion_tokens,
                "total_tokens" => self.usage.total_tokens,
            ),
        )
    }
}

/// Un [`ByteLanguageModel`] como backend de modelo de lenguaje.
///
/// `defaults` son las opciones de generación usadas cuando una llamada no las
/// da. Los tokens de `usage` son bytes.
#[derive(Clone, Debug)]
pub struct NativeBackend {
    pub model: Arc<ByteLanguageModel>,
    pub defaults: GenerateOptions,
}

impl NativeBackend {
    /// Nombre del backend.
    pub const NAME: &'static str = "wsbuilder-native";

    pub fn new(model: ByteLanguageModel, defaults: GenerateOptions) -> NativeBackend {
        NativeBackend {
            model: Arc::new(model),
            defaults,
        }
    }

    /// Carga el modelo de un fichero NDJSON.
    pub fn load(path: impl AsRef<Path>, defaults: GenerateOptions) -> IaResult<NativeBackend> {
        Ok(NativeBackend::new(ByteLanguageModel::load(path)?, defaults))
    }

    fn run(&self, prompt: &str, options: &GenerateOptions) -> IaResult<Completion> {
        let generation = self.model.generate_full(prompt, options)?;
        let prompt_tokens = prompt.len();
        Ok(Completion {
            text: generation.text,
            finish_reason: generation.finish_reason,
            usage: Usage {
                prompt_tokens,
                completion_tokens: generation.completion_tokens,
                total_tokens: prompt_tokens + generation.completion_tokens,
            },
        })
    }

    fn chat_options(&self, options: &GenerateOptions) -> GenerateOptions {
        let mut merged = options.or(&self.defaults);
        let mut stops = merged.stop.take().unwrap_or_default();
        stops.push(CHAT_STOP.to_string());
        merged.stop = Some(stops);
        merged
    }

    /// Completa `prompt`.
    pub fn complete(&self, prompt: &str, options: &GenerateOptions) -> IaResult<Completion> {
        self.run(prompt, &options.or(&self.defaults))
    }

    /// Completa `prompt` en streaming.
    pub fn complete_stream(&self, prompt: &str, options: &GenerateOptions) -> IaResult<ByteLmStream<'_>> {
        self.model.stream(prompt, &options.or(&self.defaults))
    }

    /// Responde a `messages`.
    pub fn chat(&self, messages: &[Json], options: &GenerateOptions) -> IaResult<Completion> {
        self.run(&format_chat(messages, true)?, &self.chat_options(options))
    }

    /// Responde a `messages` en streaming.
    pub fn chat_stream(&self, messages: &[Json], options: &GenerateOptions) -> IaResult<ByteLmStream<'_>> {
        self.model
            .stream(&format_chat(messages, true)?, &self.chat_options(options))
    }
}

/// Datos de [`submit_lm_training_task`].
#[derive(Clone, Debug)]
pub enum LmTrainingData {
    Texts(Vec<String>),
    Conversations(Vec<Vec<Json>>),
}

/// Opciones de entrenamiento sin la tarea ni el progreso.
#[derive(Clone, Debug)]
pub struct LmTrainingOptions {
    pub epochs: usize,
    pub learning_rate: f64,
    pub decay: f64,
    pub shuffle: bool,
    pub seed: Option<i64>,
    pub max_samples: usize,
}

impl Default for LmTrainingOptions {
    fn default() -> Self {
        let d = LmFitOptions::default();
        LmTrainingOptions {
            epochs: d.epochs,
            learning_rate: d.learning_rate,
            decay: d.decay,
            shuffle: d.shuffle,
            seed: d.seed,
            max_samples: d.max_samples,
        }
    }
}

/// Entrena un [`ByteLanguageModel`] en segundo plano con un [`TaskManager`].
///
/// Los metadatos de la tarea llevan `{"epoch", "loss"}` según avanza; el
/// resultado es el historial.
pub fn submit_lm_training_task(
    manager: &TaskManager,
    model: Arc<Mutex<ByteLanguageModel>>,
    data: LmTrainingData,
    options: LmTrainingOptions,
    name: &str,
    group: &str,
    metadata: Option<Json>,
) -> Result<TaskHandle, String> {
    let mut task_metadata = match metadata {
        Some(meta @ Json::Object(_)) => meta,
        _ => Json::object(),
    };
    if task_metadata.get("module").is_none() {
        task_metadata.set("module", "wsbuilder.ia_lm");
    }
    manager.spawn_with_metadata(name, group, task_metadata, move |ctx| {
        let mut model = model.lock().unwrap_or_else(|p| p.into_inner());
        let progress = |epoch: i64, loss: f64| {
            ctx.set_metadata("epoch", epoch);
            ctx.set_metadata("loss", loss);
        };
        let fit = LmFitOptions {
            epochs: options.epochs,
            learning_rate: options.learning_rate,
            decay: options.decay,
            shuffle: options.shuffle,
            seed: options.seed,
            max_samples: options.max_samples,
            progress: Some(&progress),
            task: Some(&ctx),
        };
        let history = match &data {
            LmTrainingData::Texts(texts) => model.fit(texts, &fit),
            LmTrainingData::Conversations(conversations) => model.fit_chat(conversations, &fit),
        };
        history
            .map(|h| Json::Array(h.iter().map(LmEpoch::to_json).collect()))
            .map_err(|e| e.to_string())
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn chat_format_and_sampling() {
        let messages = [crate::obj!("role" => "user", "content" => "hola")];
        assert_eq!(format_chat(&messages, true).unwrap(), "<|user|>hola\n<|assistant|>");
        let bad = [crate::obj!("role" => "bot")];
        assert_eq!(
            format_chat(&bad, true).unwrap_err().to_string(),
            "unknown message role 'bot'"
        );
        let mut rng = PyRandom::from_seed(1);
        let mut probs = vec![0.1, 0.6, 0.3];
        let greedy = SampleOptions {
            temperature: 0.0,
            ..SampleOptions::default()
        };
        assert_eq!(sample_token(&mut probs, &mut rng, &greedy), 1);
        let top1 = SampleOptions {
            top_k: Some(1),
            ..SampleOptions::default()
        };
        assert_eq!(sample_token(&mut probs, &mut rng, &top1), 1);
    }

    #[test]
    fn learns_a_tiny_corpus_and_round_trips() {
        let mut model = ByteLanguageModel::new(4, 4, &[16], Some(3)).unwrap();
        let options = LmFitOptions {
            epochs: 30,
            learning_rate: 0.1,
            seed: Some(1),
            ..LmFitOptions::default()
        };
        let history = model.fit(&["abcabc"], &options).unwrap();
        assert!(history.last().unwrap().loss < history[0].loss);
        let greedy = GenerateOptions {
            temperature: Some(0.0),
            max_tokens: Some(6),
            ..GenerateOptions::default()
        };
        let text = model.generate("ab", &greedy).unwrap();
        assert!(text.starts_with('c'), "{text:?}");
        let path = std::env::temp_dir().join(format!("wsbuilder-bytelm-{}.ndjson", std::process::id()));
        model.save(&path, "F64", Some("tiny")).unwrap();
        let copy = ByteLanguageModel::load(&path).unwrap();
        std::fs::remove_file(&path).ok();
        assert_eq!(copy.generate("ab", &greedy).unwrap(), text);
        assert_eq!(copy.parameter_count(), model.parameter_count());
    }
    #[test]
    fn sampling_a_few_ids_matches_sampling_them_all() {
        let mut rng = PyRandom::from_seed(7);
        let (mut few, mut total) = (0, 0);
        // Repartos concentrados y planos, con empates y con ceros.
        for spread in [0.0, 0.5, 3.0, 12.0, 400.0] {
            let scores: Vec<f64> = (0..4000).map(|_| (spread * rng.random() * 8.0).round() / 8.0).collect();
            let probabilities = crate::accel::softmax(&scores);
            for temperature in [0.05, 0.3, 0.8, 1.0, 1.7] {
                for top_k in [None, Some(0), Some(1), Some(40), Some(3999), Some(9000)] {
                    for top_p in [None, Some(0.1), Some(0.5), Some(0.95), Some(1.0)] {
                        let options = SampleOptions {
                            temperature,
                            top_k,
                            top_p,
                            ..SampleOptions::default()
                        };
                        let power = 1.0 / temperature;
                        for _ in 0..3 {
                            let mut other = rng.clone();
                            let chosen = sample_few(&probabilities, power, &mut other, &options);
                            let expected = sample_all(&probabilities, power, &mut rng, &options);
                            total += 1;
                            if let Some(chosen) = chosen {
                                few += 1;
                                assert_eq!(chosen, expected, "{spread} {temperature} {top_k:?} {top_p:?}");
                                assert_eq!(other.random().to_bits(), rng.clone().random().to_bits());
                            }
                        }
                    }
                }
            }
        }
        assert!(few * 2 > total, "{few} of {total}");
        // Con un `NaN` o un infinito no se adelanta nada.
        let mut bad = vec![1.0; 4000];
        bad[7] = f64::NAN;
        assert_eq!(sample_few(&bad, 1.0, &mut rng, &SampleOptions::default()), None);
    }
}
