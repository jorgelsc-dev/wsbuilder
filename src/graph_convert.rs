//! Ficheros GGUF como modelos de grafo.
//!
//! [`open_gguf`] lee un GGUF y devuelve el grafo (el `model.json`), el
//! tokenizador y los tensores sobre el fichero proyectado:
//! [`GraphModel::load`](crate::graph::GraphModel::load) lo ejecuta así.
//! [`convert_to_graph`] escribe el mismo modelo como `model.json`,
//! `weights.ndjson` y `tokenizer.json`.
//!
//! Cada arquitectura soportada ([`ARCHITECTURES`]) construye el grafo con unos
//! pocos hiperparámetros de los metadatos; los tensores conservan sus nombres
//! GGUF (`token_embd.weight`, `blk.{i}.attn_q.weight`...) y se copian byte a
//! byte cuando no cambia el tipo (los bloques de ggml, K-quants incluidos).
//!
//! RoPE: las filas de Q y K de los GGUF **llama** están permutadas para girar
//! pares vecinos `(2i, 2i + 1)` (estilo `interleaved`); Qwen2/Qwen3 y el
//! resto giran `(i, i + d/2)` (estilo `neox`).

use std::collections::{HashMap, HashSet};
use std::os::unix::io::AsRawFd;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::thread::JoinHandle;

use crate::accel::{MatrixDtype, MatrixPart};
use crate::bpe::{BPETokenizer, BpeOverrides};
use crate::graph::{
    GraphError, GraphResult, GraphTokenizer, MatrixSource, TensorInfo, TensorStore, DEEPSEEK_ASSISTANT, DEEPSEEK_USER,
    GRAPH_FORMAT, GRAPH_FORMAT_VERSION, MAX_EXPERTS, MOE_EXPERT_KEYS, OP_TENSOR_KEYS,
};
use crate::json::Json;
use crate::ndjson_model::ModelWriter;
use crate::obj;
use crate::spm::{SentencePieceTokenizer, SpmOverrides};
use crate::unicode::py_repr;
use crate::weights::{self, GGUFReader, WeightTensor, WeightsReader};

/// Tipos a los que se pueden convertir las matrices.
pub const TARGET_DTYPES: &[&str] = &["F32", "F16", "BF16"];
/// Tipos que el runtime lee tal cual.
const KEPT_DTYPES: &[&str] = &[
    "F32", "F16", "BF16", "Q8_0", "Q4_0", "Q4_1", "Q5_0", "Q5_1", "Q2_K", "Q3_K", "Q4_K", "Q5_K", "Q6_K", "IQ1_S",
    "IQ1_M", "IQ2_XXS", "IQ2_XS", "IQ2_S", "IQ3_XXS", "IQ3_S", "IQ4_NL", "IQ4_XS",
];
/// Prefijos de los tensores de visión de los GGUF multimodales.
const VISION_PREFIXES: &[&str] = &["v.", "mm."];
/// Fracción de la memoria física hasta la que [`GGUFWeights::prefetch`] lee el fichero.
pub const PREFETCH_MAX_MEMORY_FRACTION: f64 = 0.5;
const PREFETCH_CHUNK_BYTES: usize = 8 << 20;

/// Arquitecturas: `(nombre, plantilla de chat, estilo de RoPE en GGUF)`.
pub const ARCHITECTURES: &[(&str, Option<&str>, &str)] = &[
    ("llama", None, "interleaved"),
    ("mistral", None, "interleaved"),
    ("qwen2", Some("chatml"), "neox"),
    ("qwen3", Some("qwen3"), "neox"),
    ("gemma", Some("gemma"), "neox"),
    ("gemma2", Some("gemma"), "neox"),
    ("gemma3", Some("gemma"), "neox"),
    ("phi3", Some("phi3"), "neox"),
    ("qwen2moe", Some("chatml"), "neox"),
    ("qwen3moe", Some("qwen3"), "neox"),
    ("seed_oss", Some("seed-oss"), "neox"),
];

fn architecture(name: &str) -> Option<&'static (&'static str, Option<&'static str>, &'static str)> {
    ARCHITECTURES.iter().find(|(arch, _, _)| *arch == name)
}

fn value_err<T>(message: impl Into<String>) -> GraphResult<T> {
    Err(GraphError::Value(message.into()))
}

fn not_implemented<T>(message: impl Into<String>) -> GraphResult<T> {
    Err(GraphError::NotImplemented(message.into()))
}

fn unsupported<T>(architecture: Option<&Json>) -> GraphResult<T> {
    let mut names: Vec<&str> = ARCHITECTURES.iter().map(|(name, _, _)| *name).collect();
    names.sort_unstable();
    not_implemented(format!(
        "architecture {} cannot be converted yet; supported: {}",
        architecture.map_or("None".to_string(), Json::py_repr),
        names.join(", ")
    ))
}

// ------------------------------------------------------------ hiperparámetros

#[derive(Clone, Debug, Default)]
struct MoeParams {
    experts: i64,
    top_k: i64,
    norm_topk: bool,
    gating: &'static str,
    scale: f64,
    router_bias: bool,
    shared: bool,
    shared_gate_inp: bool,
    dense_layers: Vec<usize>,
    per_expert: bool,
}

#[derive(Clone, Debug, Default)]
struct Params {
    architecture: String,
    hidden: i64,
    layers: usize,
    heads: i64,
    kv_heads: i64,
    head_dim: i64,
    rotary_dim: i64,
    eps: f64,
    theta: f64,
    tied: bool,
    context: Option<Json>,
    rope_style: &'static str,
    bias: bool,
    out_bias: bool,
    freq_factors: bool,
    freq_factors_tensor: Option<String>,
    rope_scaling: Option<Json>,
    mscale: Option<f64>,
    sliding_window: Option<i64>,
    swa_layers: Option<Vec<usize>>,
    rope_swa_theta: Option<f64>,
    moe: Option<MoeParams>,
    embed_scale: Option<f64>,
    attn_scale: Option<f64>,
    attn_softcap: Option<Json>,
    final_softcap: Option<Json>,
    post_norms: bool,
    head_norm: bool,
    qkv_fused: bool,
    ffn_fused: bool,
    inter: i64,
    act: &'static str,
    ignored_tensors: Vec<String>,
}

fn positive_int(value: Option<&Json>, what: &str) -> GraphResult<i64> {
    match value {
        Some(Json::Int(n)) if *n >= 1 => Ok(*n),
        other => value_err(format!(
            "{what} must be a positive integer, not {}",
            other.map_or("None".to_string(), Json::py_repr)
        )),
    }
}

fn positive_float(value: Option<&Json>, what: &str) -> GraphResult<f64> {
    let number = match value {
        Some(Json::Int(n)) => Some(*n as f64),
        Some(Json::Float(f)) => Some(*f),
        _ => None,
    };
    match number {
        Some(n) if n > 0.0 => Ok(n),
        _ => value_err(format!(
            "{what} must be a positive number, not {}",
            value.map_or("None".to_string(), Json::py_repr)
        )),
    }
}

/// `value` si es verdadero ([`Json::truthy`]); si no, `default`.
fn or_default(value: Option<&Json>, default: Json) -> Json {
    match value {
        Some(v) if v.truthy() => v.clone(),
        _ => default,
    }
}

fn float_of(value: &Json) -> f64 {
    match value {
        Json::Int(n) => *n as f64,
        Json::Float(f) => *f,
        Json::Bool(b) => *b as i64 as f64,
        _ => f64::NAN,
    }
}

fn yarn_scaling(
    factor: Option<&Json>,
    original: Option<&Json>,
    beta_fast: &Json,
    beta_slow: &Json,
    ext_factor: &Json,
) -> GraphResult<Json> {
    let mut scaling = obj!(
        "type" => "yarn",
        "factor" => positive_float(factor, "rope_scaling.factor")?,
        "original_context" => positive_int(original, "rope_scaling.original_context")?,
    );
    for (key, value, default) in [("beta_fast", beta_fast, 32.0), ("beta_slow", beta_slow, 1.0)] {
        if float_of(value) != default {
            scaling.set(key, positive_float(Some(value), &format!("rope_scaling.{key}"))?);
        }
    }
    if float_of(ext_factor) != 1.0 {
        scaling.set("ext_factor", float_of(ext_factor));
    }
    Ok(scaling)
}

fn swa_layers(pattern: Option<&Json>, layers: usize, default_period: i64) -> GraphResult<Vec<usize>> {
    if let Some(Json::Array(flags)) = pattern {
        if flags.len() != layers || !flags.iter().all(|f| matches!(f, Json::Bool(_))) {
            return value_err("attention.sliding_window_pattern must give one flag per layer");
        }
        return Ok((0..layers).filter(|&i| flags[i] == Json::Bool(true)).collect());
    }
    let period = match pattern {
        None | Some(Json::Null) => default_period,
        value => positive_int(value, "attention.sliding_window_pattern")?,
    } as usize;
    // set_swa_pattern de llama.cpp: la capa i desliza si i % period < period - 1.
    Ok((0..layers).filter(|i| i % period < period - 1).collect())
}

fn gguf_params(metadata: &Json, reader: &GGUFReader) -> GraphResult<Params> {
    let arch_value = metadata.get("general.architecture");
    let Some(arch) = arch_value.and_then(Json::as_str).filter(|a| architecture(a).is_some()) else {
        return unsupported(arch_value);
    };
    let optional = |name: &str| metadata.get(&format!("{arch}.{name}")).filter(|v| !v.is_null());
    let key = |name: &str, default: Option<Json>| -> GraphResult<Json> {
        match optional(name).cloned().or(default) {
            Some(value) => Ok(value),
            None => value_err(format!("GGUF metadata needs {arch}.{name}")),
        }
    };
    let has = |name: &str| reader.contains(name);
    let hidden = positive_int(Some(&key("embedding_length", None)?), "embedding_length")?;
    let heads = positive_int(Some(&key("attention.head_count", None)?), "attention.head_count")?;
    let head_dim = positive_int(
        Some(&key("attention.key_length", Some(Json::Int(hidden.div_euclid(heads))))?),
        "attention.key_length",
    )?;
    let layers = positive_int(Some(&key("block_count", None)?), "block_count")? as usize;
    let theta = or_default(
        optional("rope.freq_base"),
        or_default(optional("rope.global.freq_base"), Json::Float(10000.0)),
    );
    let mut p = Params {
        architecture: arch.to_string(),
        hidden,
        layers,
        heads,
        kv_heads: positive_int(
            Some(&key("attention.head_count_kv", Some(Json::Int(heads)))?),
            "attention.head_count_kv",
        )?,
        head_dim,
        rotary_dim: positive_int(
            Some(&key("rope.dimension_count", Some(Json::Int(head_dim)))?),
            "rope.dimension_count",
        )?,
        eps: positive_float(
            Some(&key("attention.layer_norm_rms_epsilon", Some(Json::Float(1e-6)))?),
            "attention.layer_norm_rms_epsilon",
        )?,
        theta: positive_float(Some(&theta), "rope.freq_base")?,
        tied: !has("output.weight"),
        context: metadata.get(&format!("{arch}.context_length")).cloned(),
        rope_style: architecture(arch).unwrap().2,
        bias: has("blk.0.attn_q.bias"),
        out_bias: has("blk.0.attn_output.bias"),
        freq_factors: has("rope_freqs.weight"),
        act: "silu",
        ..Params::default()
    };
    match optional("rope.scaling.type") {
        Some(Json::Str(kind)) if kind == "linear" => {
            p.rope_scaling = Some(obj!(
                "type" => "linear",
                "factor" => positive_float(Some(&key("rope.scaling.factor", None)?), "rope.scaling.factor")?,
            ));
        }
        Some(Json::Str(kind)) if kind == "yarn" => {
            let factor = key("rope.scaling.factor", None)?;
            let original = or_default(
                optional("rope.scaling.original_context_length"),
                p.context.clone().unwrap_or(Json::Null),
            );
            let mut scaling = yarn_scaling(
                Some(&factor),
                Some(&original).filter(|v| !v.is_null()),
                &or_default(optional("rope.scaling.yarn_beta_fast"), Json::Float(32.0)),
                &or_default(optional("rope.scaling.yarn_beta_slow"), Json::Float(1.0)),
                &optional("rope.scaling.yarn_ext_factor")
                    .cloned()
                    .unwrap_or(Json::Float(1.0)),
            )?;
            if let Some(attn_factor) = optional("rope.scaling.yarn_attn_factor") {
                if float_of(attn_factor) != 1.0 {
                    scaling.set(
                        "attn_factor",
                        positive_float(Some(attn_factor), "rope.scaling.yarn_attn_factor")?,
                    );
                }
            }
            p.rope_scaling = Some(scaling);
        }
        Some(Json::Str(kind)) if kind == "longrope" || kind == "none" => {}
        None => {}
        Some(other) => return not_implemented(format!("RoPE scaling {} is not supported", other.py_repr())),
    }
    if let Some(window) = optional("attention.sliding_window") {
        if window.truthy() && arch != "phi3" {
            p.sliding_window = Some(positive_int(Some(window), "attention.sliding_window")?);
        }
    }
    moe_params(&mut p, arch, &optional, reader)?;
    if arch.starts_with("gemma") {
        gemma_params(&mut p, arch, &optional)?;
    } else if arch == "phi3" {
        phi3_params(&mut p, &optional, reader)?;
    }
    Ok(p)
}

fn moe_params<'m>(
    p: &mut Params,
    arch: &str,
    optional: &dyn Fn(&str) -> Option<&'m Json>,
    reader: &GGUFReader,
) -> GraphResult<()> {
    let sparse: Vec<usize> = (0..p.layers)
        .filter(|i| reader.contains(&format!("blk.{i}.ffn_gate_inp.weight")))
        .collect();
    let Some(&first) = sparse.first() else {
        return Ok(());
    };
    let experts = positive_int(optional("expert_count"), "expert_count")?;
    let top_k = positive_int(optional("expert_used_count"), "expert_used_count")?;
    if top_k > experts {
        return value_err("expert_used_count is larger than expert_count");
    }
    let norm = optional("expert_weights_norm");
    let gating = optional("expert_gating_func");
    let has = |name: String| reader.contains(&name);
    p.moe = Some(MoeParams {
        experts,
        top_k,
        norm_topk: match norm {
            None => arch != "qwen2moe",
            Some(value) => value.truthy(),
        },
        gating: if gating.is_some_and(|g| float_of(g) == 2.0) {
            "sigmoid"
        } else {
            "softmax"
        },
        scale: float_of(&or_default(optional("expert_weights_scale"), Json::Float(1.0))),
        router_bias: has(format!("blk.{first}.exp_probs_b.bias")),
        shared: has(format!("blk.{first}.ffn_gate_shexp.weight")),
        shared_gate_inp: has(format!("blk.{first}.ffn_gate_inp_shexp.weight")),
        dense_layers: (0..p.layers).filter(|i| !sparse.contains(i)).collect(),
        per_expert: !has(format!("blk.{first}.ffn_gate_exps.weight")) && has(format!("blk.{first}.ffn_gate.0.weight")),
    });
    if let Some(gating) = gating {
        if !matches!(gating, Json::Int(1) | Json::Int(2)) {
            return not_implemented(format!("expert gating function {} is not supported", gating.py_repr()));
        }
    }
    Ok(())
}

fn gemma_params<'m>(p: &mut Params, arch: &str, optional: &dyn Fn(&str) -> Option<&'m Json>) -> GraphResult<()> {
    p.embed_scale = Some((p.hidden as f64).sqrt());
    let big = (arch == "gemma2" && p.layers == 46) || (arch == "gemma3" && p.layers == 62);
    let width = if big { p.hidden.div_euclid(p.heads) } else { p.head_dim };
    p.attn_scale = Some(1.0 / (width as f64).sqrt());
    p.act = "gelu_tanh";
    if arch == "gemma" {
        p.sliding_window = None;
        return Ok(());
    }
    p.post_norms = true;
    if arch == "gemma2" {
        p.attn_softcap = optional("attn_logit_softcapping").cloned();
        p.final_softcap = optional("final_logit_softcapping").cloned();
        if p.sliding_window.is_some() {
            p.swa_layers = Some(swa_layers(optional("attention.sliding_window_pattern"), p.layers, 2)?);
        }
        return Ok(());
    }
    p.head_norm = true;
    p.final_softcap = optional("final_logit_softcapping").cloned();
    if p.sliding_window.is_some() {
        p.swa_layers = Some(swa_layers(optional("attention.sliding_window_pattern"), p.layers, 6)?);
        let theta = or_default(
            optional("rope.freq_base_swa"),
            or_default(optional("rope.local.freq_base"), Json::Float(10000.0)),
        );
        p.rope_swa_theta = Some(positive_float(Some(&theta), "rope.freq_base_swa")?);
    }
    Ok(())
}

fn phi3_params<'m>(
    p: &mut Params,
    optional: &dyn Fn(&str) -> Option<&'m Json>,
    reader: &GGUFReader,
) -> GraphResult<()> {
    p.qkv_fused = reader.contains("blk.0.attn_qkv.weight");
    p.ffn_fused = !reader.contains("blk.0.ffn_gate.weight");
    if p.ffn_fused {
        let up = reader.tensor("blk.0.ffn_up.weight")?;
        p.inter = (up.shape.first().copied().unwrap_or(0) / 2) as i64;
    }
    if reader.contains("rope_factors_short.weight") {
        p.freq_factors = true;
        p.freq_factors_tensor = Some("rope_factors_short.weight".into());
        p.ignored_tensors = vec!["rope_factors_long.weight".into()];
    }
    if let Some(attn_factor) = optional("rope.scaling.attn_factor") {
        if float_of(attn_factor) != 1.0 {
            p.mscale = Some(positive_float(Some(attn_factor), "rope.scaling.attn_factor")?);
        }
    }
    Ok(())
}

// ------------------------------------------------------------ el grafo

fn layer_list(layers: &[usize]) -> Json {
    Json::Array(layers.iter().map(|&l| Json::Int(l as i64)).collect())
}

/// `dict(op, key=value)`: reemplaza en su sitio o añade al final.
fn with(op: &Json, key: &str, value: Json) -> Json {
    let mut copy = op.clone();
    copy.set(key, value);
    copy
}

fn op_head(op: &str, inputs: &[&str], out: Json) -> Json {
    obj!(
        "op" => op,
        "in" => Json::Array(inputs.iter().map(|s| Json::from(*s)).collect()),
        "out" => out,
    )
}

fn extend(mut target: Json, extra: &Json) -> Json {
    if let Json::Object(fields) = extra {
        for (key, value) in fields {
            target.set(key, value.clone());
        }
    }
    target
}

fn rope_ops(p: &Params) -> Vec<Json> {
    let hd = p.head_dim;
    let mut rope = obj!("head_dim" => hd, "style" => p.rope_style, "theta" => p.theta);
    if p.rotary_dim != 0 && p.rotary_dim != hd {
        rope.set("rotary_dim", p.rotary_dim);
    }
    if let Some(scaling) = &p.rope_scaling {
        rope.set("scaling", scaling.clone());
    }
    if p.freq_factors {
        rope.set(
            "freq_factors",
            p.freq_factors_tensor
                .clone()
                .unwrap_or_else(|| "rope_freqs.weight".into()),
        );
    }
    if let Some(mscale) = p.mscale {
        if mscale != 1.0 {
            rope.set("mscale", mscale);
        }
    }
    let plain = |settings: &Json, layers: Option<&[usize]>| -> Vec<Json> {
        ["q", "k"]
            .iter()
            .map(|name| {
                let mut op = op_head("rope", &[name], Json::from(*name));
                if let Some(layers) = layers {
                    op.set("layers", layer_list(layers));
                }
                extend(op, settings)
            })
            .collect()
    };
    let (Some(theta), Some(sliding)) = (p.rope_swa_theta, p.swa_layers.as_deref().filter(|s| !s.is_empty())) else {
        return plain(&rope, None);
    };
    let full: Vec<usize> = (0..p.layers).filter(|i| !sliding.contains(i)).collect();
    let mut local = with(&rope, "theta", Json::Float(theta));
    if let Json::Object(fields) = &mut local {
        fields.retain(|(k, _)| k != "scaling");
    }
    let mut ops = Vec::new();
    for (settings, layers) in [(&local, sliding), (&rope, &full[..])] {
        if !layers.is_empty() {
            ops.extend(plain(settings, Some(layers)));
        }
    }
    ops
}

fn ffn_ops(p: &Params) -> Vec<Json> {
    let mut dense = if p.ffn_fused {
        vec![
            extend(
                op_head("linear", &["h"], "gu".into()),
                &obj!("weight" => "blk.{i}.ffn_up.weight"),
            ),
            extend(
                op_head("split", &["gu"], Json::Array(vec!["g".into(), "u".into()])),
                &obj!("sizes" => Json::Array(vec![Json::Int(p.inter), Json::Int(p.inter)])),
            ),
        ]
    } else {
        vec![
            extend(
                op_head("linear", &["h"], "g".into()),
                &obj!("weight" => "blk.{i}.ffn_gate.weight"),
            ),
            extend(
                op_head("linear", &["h"], "u".into()),
                &obj!("weight" => "blk.{i}.ffn_up.weight"),
            ),
        ]
    };
    dense.push(op_head(p.act, &["g"], "g".into()));
    dense.push(op_head("mul", &["g", "u"], "g".into()));
    dense.push(extend(
        op_head("linear", &["g"], "m".into()),
        &obj!("weight" => "blk.{i}.ffn_down.weight"),
    ));
    let Some(moe) = &p.moe else {
        return dense;
    };
    let mut op = extend(
        op_head("moe", &["h"], "m".into()),
        &obj!(
            "router" => "blk.{i}.ffn_gate_inp.weight",
            "experts" => moe.experts,
            "top_k" => moe.top_k,
            "norm_topk" => moe.norm_topk,
        ),
    );
    for key in ["gate", "up", "down"] {
        let name = if moe.per_expert {
            format!("blk.{{i}}.ffn_{key}.{{e}}.weight")
        } else {
            format!("blk.{{i}}.ffn_{key}_exps.{{e}}.weight")
        };
        op.set(key, name);
    }
    if moe.gating != "softmax" {
        op.set("gating", moe.gating);
    }
    if moe.scale != 1.0 {
        op.set("weights_scale", moe.scale);
    }
    if moe.router_bias {
        op.set("router_bias", "blk.{i}.exp_probs_b.bias");
    }
    if moe.shared {
        op.set("shared_gate", "blk.{i}.ffn_gate_shexp.weight");
        op.set("shared_up", "blk.{i}.ffn_up_shexp.weight");
        op.set("shared_down", "blk.{i}.ffn_down_shexp.weight");
    }
    if moe.shared_gate_inp {
        op.set("shared_gate_inp", "blk.{i}.ffn_gate_inp_shexp.weight");
    }
    if moe.dense_layers.is_empty() {
        return vec![op];
    }
    let sparse: Vec<usize> = (0..p.layers).filter(|i| !moe.dense_layers.contains(i)).collect();
    let mut ops: Vec<Json> = dense
        .iter()
        .map(|item| with(item, "layers", layer_list(&moe.dense_layers)))
        .collect();
    if !sparse.is_empty() {
        ops.push(with(&op, "layers", layer_list(&sparse)));
    }
    ops
}

/// El grafo de un decodificador pre-norma con atención GQA, RoPE y MLP con puerta.
fn decoder_graph(p: &Params) -> Json {
    let (eps, hd) = (p.eps, p.head_dim);
    let (q_size, kv_size) = (p.heads * hd, p.kv_heads * hd);
    let mut ops = vec![extend(
        op_head("rms_norm", &["x"], "h".into()),
        &obj!("weight" => "blk.{i}.attn_norm.weight", "eps" => eps),
    )];
    if p.qkv_fused {
        ops.push(extend(
            op_head("linear", &["h"], "qkv".into()),
            &obj!("weight" => "blk.{i}.attn_qkv.weight"),
        ));
        ops.push(extend(
            op_head("split", &["qkv"], Json::Array(vec!["q".into(), "k".into(), "v".into()])),
            &obj!("sizes" => Json::Array(vec![Json::Int(q_size), Json::Int(kv_size), Json::Int(kv_size)])),
        ));
    } else {
        for name in ["q", "k", "v"] {
            let mut op = extend(
                op_head("linear", &["h"], name.into()),
                &obj!("weight" => format!("blk.{{i}}.attn_{name}.weight")),
            );
            if p.bias {
                op.set("bias", format!("blk.{{i}}.attn_{name}.bias"));
            }
            ops.push(op);
        }
    }
    if p.head_norm {
        for name in ["q", "k"] {
            ops.push(extend(
                op_head("head_rms_norm", &[name], name.into()),
                &obj!("head_dim" => hd, "weight" => format!("blk.{{i}}.attn_{name}_norm.weight"), "eps" => eps),
            ));
        }
    }
    ops.extend(rope_ops(p));
    let mut attention = extend(
        op_head("attention", &["q", "k", "v"], "a".into()),
        &obj!("heads" => p.heads, "kv_heads" => p.kv_heads, "head_dim" => hd),
    );
    if let Some(scale) = p.attn_scale {
        attention.set("scale", scale);
    }
    if let Some(cap) = p.attn_softcap.as_ref().filter(|c| c.truthy()) {
        attention.set("logit_softcap", cap.clone());
    }
    let window = p.sliding_window.filter(|&w| w != 0);
    match (window, p.swa_layers.as_deref()) {
        (Some(window), None) => {
            attention.set("sliding_window", window);
            ops.push(attention);
        }
        (Some(window), Some(sliding)) if !sliding.is_empty() => {
            let full: Vec<usize> = (0..p.layers).filter(|i| !sliding.contains(i)).collect();
            let local = with(&attention, "sliding_window", Json::Int(window));
            ops.push(with(&local, "layers", layer_list(sliding)));
            if !full.is_empty() {
                ops.push(with(&attention, "layers", layer_list(&full)));
            }
        }
        _ => ops.push(attention),
    }
    let mut output = extend(
        op_head("linear", &["a"], "a".into()),
        &obj!("weight" => "blk.{i}.attn_output.weight"),
    );
    if p.out_bias {
        output.set("bias", "blk.{i}.attn_output.bias");
    }
    ops.push(output);
    if p.post_norms {
        ops.push(extend(
            op_head("rms_norm", &["a"], "a".into()),
            &obj!("weight" => "blk.{i}.post_attention_norm.weight", "eps" => eps),
        ));
    }
    ops.push(op_head("add", &["x", "a"], "x".into()));
    // En Seed-OSS, `post_attention_norm` es la norma de antes del MLP.
    let ffn_norm = if p.architecture == "seed_oss" {
        "blk.{i}.post_attention_norm.weight"
    } else {
        "blk.{i}.ffn_norm.weight"
    };
    ops.push(extend(
        op_head("rms_norm", &["x"], "h".into()),
        &obj!("weight" => ffn_norm, "eps" => eps),
    ));
    ops.extend(ffn_ops(p));
    if p.post_norms {
        ops.push(extend(
            op_head("rms_norm", &["m"], "m".into()),
            &obj!("weight" => "blk.{i}.post_ffw_norm.weight", "eps" => eps),
        ));
    }
    ops.push(op_head("add", &["x", "m"], "x".into()));
    let mut head = vec![
        extend(
            op_head("rms_norm", &["x"], "x".into()),
            &obj!("weight" => "output_norm.weight", "eps" => eps),
        ),
        extend(
            op_head("linear", &["x"], "logits".into()),
            &obj!("weight" => if p.tied { "token_embd.weight" } else { "output.weight" }),
        ),
    ];
    if let Some(cap) = p.final_softcap.as_ref().filter(|c| c.truthy()) {
        head.push(extend(
            op_head("softcap", &["logits"], "logits".into()),
            &obj!("cap" => cap.clone()),
        ));
    }
    let mut embed = obj!("weight" => "token_embd.weight");
    if let Some(scale) = p.embed_scale.filter(|&s| s != 0.0) {
        embed.set("scale", scale);
    }
    obj!(
        "embed" => embed,
        "blocks" => obj!("count" => p.layers, "ops" => Json::Array(ops)),
        "head" => obj!("ops" => Json::Array(head)),
    )
}

fn build_graph(p: &Params) -> Json {
    let mut p = p.clone();
    match p.architecture.as_str() {
        "qwen3" | "qwen3moe" => {
            p.bias = false;
            p.head_norm = true;
        }
        "gemma" | "gemma2" | "gemma3" => p.act = "gelu_tanh",
        _ => {}
    }
    decoder_graph(&p)
}

// ------------------------------------------------------------ tensores

/// Cada nombre de tensor que usa el grafo (`{i}` y `{e}` expandidos), en orden.
///
/// `limit` acota las referencias expandidas: un grafo falso no puede hacer
/// girar el bucle sin fin.
pub fn graph_tensors(graph: &Json, limit: Option<usize>) -> GraphResult<Vec<String>> {
    let mut names = Vec::new();
    let mut seen = HashSet::new();
    let mut expanded = 0usize;
    let embed = graph
        .get("embed")
        .and_then(|e| e.get("weight"))
        .and_then(Json::as_str)
        .unwrap_or_default()
        .to_string();
    seen.insert(embed.clone());
    names.push(embed);
    let mut add = |name: String, names: &mut Vec<String>| -> GraphResult<()> {
        expanded += 1;
        if limit.is_some_and(|limit| expanded > limit) {
            return value_err("the graph references more tensors than the weights hold");
        }
        if seen.insert(name.clone()) {
            names.push(name);
        }
        Ok(())
    };
    let blocks = graph.get("blocks");
    let count = blocks
        .and_then(|b| b.get("count"))
        .and_then(Json::as_i64)
        .unwrap_or(0)
        .max(0) as usize;
    let block_ops: &[Json] = blocks
        .and_then(|b| b.get("ops"))
        .and_then(Json::as_array)
        .map_or(&[], Vec::as_slice);
    for block in 0..count {
        for op in block_ops {
            if let Some(Json::Array(layers)) = op.get("layers") {
                if !layers.iter().any(|l| l.as_i64() == Some(block as i64)) {
                    continue;
                }
            }
            for key in OP_TENSOR_KEYS {
                if let Some(name) = op.get(key).filter(|v| v.truthy()).and_then(Json::as_str) {
                    add(name.replace("{i}", &block.to_string()), &mut names)?;
                }
            }
            if op.get("op").and_then(Json::as_str) == Some("moe") {
                let experts = match op.get("experts") {
                    Some(Json::Int(n)) if *n > 0 && *n <= MAX_EXPERTS => *n,
                    _ => return value_err(format!("moe experts must be an integer from 1 to {MAX_EXPERTS}")),
                };
                for expert in 0..experts {
                    for key in MOE_EXPERT_KEYS {
                        let template = op.get(key).and_then(Json::as_str).unwrap_or_default();
                        add(
                            template
                                .replace("{i}", &block.to_string())
                                .replace("{e}", &expert.to_string()),
                            &mut names,
                        )?;
                    }
                }
            }
        }
    }
    let head_ops: &[Json] = graph
        .get("head")
        .and_then(|h| h.get("ops"))
        .and_then(Json::as_array)
        .map_or(&[], Vec::as_slice);
    for op in head_ops {
        for key in OP_TENSOR_KEYS {
            if let Some(name) = op.get(key).filter(|v| v.truthy()).and_then(Json::as_str) {
                add(name.to_string(), &mut names)?;
            }
        }
    }
    Ok(names)
}

/// `blk.N.ffn_(gate|up|down)_exps.E.weight` → `(blk.N.ffn_..._exps.weight, E)`.
fn expert_name(name: &str) -> Option<(String, usize)> {
    let rest = name.strip_prefix("blk.")?;
    let digits = rest.find(|c: char| !c.is_ascii_digit())?;
    if digits == 0 {
        return None;
    }
    let after = rest[digits..].strip_prefix(".ffn_")?;
    let kind = ["gate", "up", "down"].into_iter().find(|k| after.starts_with(k))?;
    let after = after[kind.len()..].strip_prefix("_exps.")?;
    let index_text = after.strip_suffix(".weight")?;
    if index_text.is_empty() || !index_text.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    let stacked_len = name.len() - index_text.len() - ".weight".len() - 1;
    Some((format!("{}.weight", &name[..stacked_len]), index_text.parse().ok()?))
}

/// `dtype` de las bytes de `values` en little-endian (F32, F16 o BF16).
fn float_bytes(values: &[f32], dtype: &str) -> Vec<u8> {
    let mut out = Vec::with_capacity(values.len() * 4);
    match dtype {
        "F32" => {
            for v in values {
                out.extend_from_slice(&v.to_le_bytes());
            }
        }
        "F16" => {
            for &v in values {
                let bits =
                    weights::f64_to_f16_bits(v as f64).unwrap_or(if v.is_sign_negative() { 0xFC00 } else { 0x7C00 });
                out.extend_from_slice(&bits.to_le_bytes());
            }
        }
        _ => {
            for &v in values {
                out.extend_from_slice(&weights::bf16_bits(v as f64).to_le_bytes());
            }
        }
    }
    out
}

fn converted(dtype: &str, data: &[u8], count: usize, target: &str) -> GraphResult<Vec<u8>> {
    Ok(float_bytes(&weights::convert(dtype, data, count)?.to_f32(), target))
}

fn target_dtype(tensor: &WeightTensor, dtype: Option<&str>) -> String {
    if tensor.shape.len() < 2 {
        return "F32".into();
    }
    if let Some(dtype) = dtype {
        return dtype.into();
    }
    if KEPT_DTYPES.contains(&tensor.dtype.as_str()) {
        tensor.dtype.clone()
    } else {
        "F32".into()
    }
}

// ------------------------------------------------------------ fuentes

fn ids(value: Option<&Json>) -> Vec<i64> {
    let items = match value {
        None | Some(Json::Null) => return Vec::new(),
        Some(Json::Array(items)) => items.clone(),
        Some(other) => vec![other.clone()],
    };
    items
        .iter()
        .filter_map(|v| match v {
            Json::Int(n) if *n >= 0 => Some(*n),
            _ => None,
        })
        .collect()
}

/// `(tokenizador, tipo)` de los metadatos GGUF.
pub fn gguf_tokenizer(metadata: &Json) -> GraphResult<(GraphTokenizer, &'static str)> {
    match metadata.get("tokenizer.ggml.model") {
        Some(Json::Str(model)) if model == "llama" => Ok((
            GraphTokenizer::SentencePiece(SentencePieceTokenizer::from_gguf_metadata(
                metadata,
                &SpmOverrides::default(),
            )?),
            "sentencepiece",
        )),
        Some(Json::Str(model)) if model == "gpt2" => Ok((
            GraphTokenizer::Bpe(BPETokenizer::from_gguf_metadata(metadata, &BpeOverrides::default())?),
            "bpe",
        )),
        other => not_implemented(format!(
            "GGUF tokenizer model {} is not supported; supported: 'gpt2' (byte-level BPE) and 'llama' (SentencePiece)",
            other.map_or("None".to_string(), Json::py_repr)
        )),
    }
}

struct Loaded {
    params: Params,
    reader: Arc<GGUFReader>,
    /// Los tensores del fichero que cuentan (sin los de visión), en orden.
    tensors: Vec<String>,
    tokenizer_type: &'static str,
    tokenizer: GraphTokenizer,
    tokenizer_json: Json,
    eos: Vec<i64>,
    add_bos: bool,
    name: String,
    chat_jinja: Option<Json>,
}

impl Loaded {
    fn has(&self, name: &str) -> bool {
        self.reader.contains(name) && !VISION_PREFIXES.iter().any(|p| name.starts_with(p))
    }
}

fn from_gguf(source: &Path) -> GraphResult<Loaded> {
    let reader = GGUFReader::open(source)?;
    let result = (|| {
        let params = gguf_params(&reader.metadata, &reader)?;
        let (tokenizer, kind) = gguf_tokenizer(&reader.metadata)?;
        Ok((params, tokenizer, kind))
    })();
    let (params, tokenizer, kind) = match result {
        Ok(parts) => parts,
        Err(error) => {
            reader.close();
            return Err(error);
        }
    };
    let metadata = &reader.metadata;
    let mut eos: Vec<i64> = tokenizer.eos_token_id().map(|id| id as i64).into_iter().collect();
    eos.extend(ids(metadata.get("tokenizer.ggml.eot_token_id")));
    let tensors = reader
        .names()
        .into_iter()
        .filter(|name| !VISION_PREFIXES.iter().any(|p| name.starts_with(p)))
        .collect();
    let name = match WeightsReader::name(&reader).filter(|n| !n.is_empty()) {
        Some(name) => name,
        None => source
            .file_stem()
            .map(|s| s.to_string_lossy().into_owned())
            .unwrap_or_default(),
    };
    let tokenizer_json = tokenizer.to_json()?;
    Ok(Loaded {
        add_bos: tokenizer.add_bos_token() && tokenizer.bos_token_id().is_some(),
        chat_jinja: metadata.get("tokenizer.chat_template").cloned(),
        params,
        tensors,
        tokenizer_type: kind,
        tokenizer,
        tokenizer_json,
        eos,
        name,
        reader: Arc::new(reader),
    })
}

fn mistral_template(tokenizer: &GraphTokenizer, jinja: Option<&Json>) -> Option<&'static str> {
    let tekken = tokenizer.pretokenizer_name() == Some("tekken");
    if tokenizer.token_to_id("[SYSTEM_PROMPT]").is_some() {
        return Some(if tekken { "mistral-v7-tekken" } else { "mistral-v7" });
    }
    if tekken {
        return Some("mistral-v3-tekken");
    }
    if tokenizer.token_to_id("[INST]").is_some() {
        return Some("mistral-v3");
    }
    match jinja {
        Some(Json::Str(text)) if text.contains("[INST]") && !text.contains("<<SYS>>") => Some("mistral-v1"),
        _ => None,
    }
}

/// La plantilla de chat de una arquitectura y su vocabulario.
pub fn chat_template(
    architecture_name: &str,
    tokenizer: &GraphTokenizer,
    jinja: Option<&Json>,
) -> Option<&'static str> {
    if tokenizer.token_to_id(DEEPSEEK_USER).is_some() && tokenizer.token_to_id(DEEPSEEK_ASSISTANT).is_some() {
        return Some("deepseek");
    }
    let mut template = architecture(architecture_name).and_then(|a| a.1);
    if template.is_none() && tokenizer.token_to_id("<|start_header_id|>").is_some() {
        template = Some("llama3");
    }
    if template.is_none() && matches!(architecture_name, "llama" | "mistral") {
        template = mistral_template(tokenizer, jinja);
    }
    // Qwen3-Coder es un Qwen3 que escribe las llamadas a herramientas en etiquetas.
    let jinja = jinja.and_then(Json::as_str).unwrap_or("");
    if template == Some("qwen3") && jinja.contains("<function=") && !jinja.contains("<think>") {
        template = Some("qwen3-coder");
    }
    let needed = match template {
        Some("qwen3" | "qwen3-coder" | "chatml") => Some("<|im_start|>"),
        Some("gemma") => Some("<start_of_turn>"),
        Some("phi3") => Some("<|assistant|>"),
        Some("seed-oss") => Some("<seed:bos>"),
        _ => None,
    };
    if needed.is_some_and(|token| tokenizer.token_to_id(token).is_none()) {
        return None;
    }
    template
}

/// Si la plantilla Jinja de un modelo no deja elegir si razona.
///
/// Los primeros Qwen3 sí; los de 2507, no, y el bloque de razonamiento vacío
/// con el que se apaga los confunde. Sin la plantilla se supone que deja.
fn fixed_thinking(template: Option<&str>, jinja: Option<&Json>) -> bool {
    let jinja = jinja.and_then(Json::as_str).unwrap_or("");
    template == Some("qwen3") && !jinja.is_empty() && !jinja.contains("enable_thinking")
}

/// Escribe `data` como `json.dump(..., ensure_ascii=False, indent=1)` más un
/// salto de línea, de forma atómica.
pub(crate) fn write_json(path: &Path, data: &Json) -> GraphResult<()> {
    let mut text = data.dump_indent(1);
    text.push('\n');
    atomic_write(path, text.as_bytes())
}

pub(crate) fn atomic_write(path: &Path, data: &[u8]) -> GraphResult<()> {
    let temporary = PathBuf::from(format!("{}.tmp-{}", path.display(), {
        let mut bytes = [0u8; 16];
        crate::crypto::random_bytes(&mut bytes);
        bytes.iter().map(|b| format!("{b:02x}")).collect::<String>()
    }));
    let result = std::fs::write(&temporary, data).and_then(|()| std::fs::rename(&temporary, path));
    if let Err(error) = result {
        let _ = std::fs::remove_file(&temporary);
        return Err(GraphError::Io(error.to_string()));
    }
    Ok(())
}

struct Plan {
    graph: Json,
    used: Vec<String>,
    experts: HashMap<String, (String, usize)>,
}

fn plan(loaded: &Loaded) -> GraphResult<Plan> {
    let params = &loaded.params;
    let graph = build_graph(params);
    let used = graph_tensors(&graph, None)?;
    let mut ignored: HashSet<String> = used.iter().cloned().collect();
    if params.tied {
        ignored.insert("output.weight".into());
    }
    ignored.extend(params.ignored_tensors.iter().cloned());
    let mut experts = HashMap::new();
    for name in &used {
        if let Some((stacked, index)) = expert_name(name) {
            ignored.insert(stacked.clone());
            experts.insert(name.clone(), (stacked, index));
        }
    }
    let mut unused: Vec<&String> = loaded.tensors.iter().filter(|n| !ignored.contains(*n)).collect();
    unused.sort();
    unused.dedup();
    if !unused.is_empty() {
        let shown: Vec<&str> = unused.iter().take(5).map(|s| s.as_str()).collect();
        return not_implemented(format!(
            "the {} graph does not use {}{}; this model variant is not supported",
            params.architecture,
            shown.join(", "),
            if unused.len() > 5 { " ..." } else { "" }
        ));
    }
    Ok(Plan { graph, used, experts })
}

fn stacked(
    loaded: &Loaded,
    experts: &HashMap<String, (String, usize)>,
    name: &str,
) -> GraphResult<(WeightTensor, usize)> {
    let (stacked, index) = &experts[name];
    if !loaded.has(stacked) {
        return value_err(format!("the source model has no tensor {}", py_repr(stacked)));
    }
    let tensor = loaded.reader.tensor(stacked)?;
    if tensor.shape.len() != 3 || *index >= tensor.shape[0] {
        return value_err(format!(
            "{} has shape {}, expected [experts, rows, cols] with more than {index} experts",
            py_repr(stacked),
            crate::graph::py_list(&tensor.shape)
        ));
    }
    Ok((tensor, *index))
}

fn spec(loaded: &Loaded, graph: Json, name: &str) -> GraphResult<Json> {
    let params = &loaded.params;
    let tokenizer = &loaded.tokenizer;
    let embed = loaded.reader.tensor("token_embd.weight")?;
    let mut eos = Vec::new();
    for id in &loaded.eos {
        if !eos.contains(id) {
            eos.push(*id);
        }
    }
    let context = match &params.context {
        Some(value) if value.truthy() => value.clone(),
        _ => Json::Null,
    };
    let template = chat_template(&params.architecture, tokenizer, loaded.chat_jinja.as_ref());
    let mut config = obj!(
        "vocab_size" => embed.shape[0],
        "hidden_size" => params.hidden,
        "num_layers" => params.layers,
        "context_length" => context,
        "bos_token_id" => tokenizer.bos_token_id().map_or(Json::Null, |id| Json::Int(id as i64)),
        "add_bos_token" => loaded.add_bos,
        "eos_token_ids" => Json::Array(eos.into_iter().map(Json::Int).collect()),
    );
    if fixed_thinking(template, loaded.chat_jinja.as_ref()) {
        config.set("thinking_switch", false);
    }
    Ok(obj!(
        "format" => GRAPH_FORMAT,
        "version" => GRAPH_FORMAT_VERSION,
        "name" => name,
        "architecture" => params.architecture.as_str(),
        "weights" => "weights.ndjson",
        "tokenizer" => obj!("type" => loaded.tokenizer_type, "file" => "tokenizer.json"),
        "chat_template" => template.map_or(Json::Null, Json::from),
        "config" => config,
        "generation" => Json::object(),
        "graph" => graph,
    ))
}

/// Convierte un GGUF en `out_dir/model.json` (más pesos y tokenizador) y
/// devuelve su ruta.
///
/// `dtype` (`F32`, `F16` o `BF16`) convierte las matrices; por defecto
/// conservan su tipo si el runtime lo lee (F32, F16, BF16, Q4_0, Q4_1, Q5_0,
/// Q5_1, Q8_0, los K-quants Q2_K a Q6_K y de IQ1 a IQ4) y pasan a F32 si no. Los vectores
/// de normas y sesgos son siempre F32. Los GGUF de mezcla de expertos
/// guardan una matriz por experto.
pub fn convert_to_graph(
    source: impl AsRef<Path>,
    out_dir: impl AsRef<Path>,
    dtype: Option<&str>,
    name: Option<&str>,
) -> GraphResult<PathBuf> {
    if let Some(dtype) = dtype {
        if !TARGET_DTYPES.contains(&dtype) {
            return value_err("dtype must be None or one of ('F32', 'F16', 'BF16')");
        }
    }
    let source = source.as_ref();
    let out_dir = out_dir.as_ref();
    if source.is_dir() {
        return value_err(format!(
            "{} is a directory; give a .gguf file",
            py_repr(&source.to_string_lossy())
        ));
    }
    let loaded = from_gguf(source)?;
    let result = convert_loaded(&loaded, out_dir, dtype, name);
    loaded.reader.close();
    result
}

fn convert_loaded(loaded: &Loaded, out_dir: &Path, dtype: Option<&str>, name: Option<&str>) -> GraphResult<PathBuf> {
    let Plan { graph, used, experts } = plan(loaded)?;
    let name = name.filter(|n| !n.is_empty()).unwrap_or(&loaded.name).to_string();
    let mut writer = ModelWriter::new(Some(&loaded.params.architecture), Some(&name));
    for tensor_name in &used {
        if experts.contains_key(tensor_name) {
            let (tensor, index) = stacked(loaded, &experts, tensor_name)?;
            let target = match dtype {
                Some(dtype) => dtype.to_string(),
                None if KEPT_DTYPES.contains(&tensor.dtype.as_str()) => tensor.dtype.clone(),
                None => "F32".to_string(),
            };
            let shape = tensor.shape[1..].to_vec();
            let size = tensor.nbytes / tensor.shape[0];
            if size * tensor.shape[0] != tensor.nbytes {
                return value_err(format!("the experts of {} do not split evenly", py_repr(&tensor.name)));
            }
            let count = shape[0] * shape[1];
            let source_dtype = tensor.dtype.clone();
            let same = source_dtype == target;
            let target_dtype = target.clone();
            writer.add_tensor_lazy(
                tensor_name,
                Box::new(move || {
                    let part = &tensor.raw()[index * size..(index + 1) * size];
                    if same {
                        Ok(part.to_vec())
                    } else {
                        converted(&source_dtype, part, count, &target_dtype).map_err(|e| e.to_string())
                    }
                }),
                &shape,
                &target,
            )?;
            continue;
        }
        if !loaded.has(tensor_name) {
            return value_err(format!("the source model has no tensor for {}", py_repr(tensor_name)));
        }
        let tensor = loaded.reader.tensor(tensor_name)?;
        let target = target_dtype(&tensor, dtype);
        let shape = tensor.shape.clone();
        let same = tensor.dtype == target;
        let target_dtype = target.clone();
        writer.add_tensor_lazy(
            tensor_name,
            Box::new(move || {
                if same {
                    Ok(tensor.raw().to_vec())
                } else {
                    converted(&tensor.dtype, tensor.raw(), tensor.element_count, &target_dtype)
                        .map_err(|e| e.to_string())
                }
            }),
            &shape,
            &target,
        )?;
    }
    let spec = spec(loaded, graph, &name)?;
    std::fs::create_dir_all(out_dir).map_err(|e| GraphError::Io(e.to_string()))?;
    writer.write(out_dir.join("weights.ndjson"))?;
    write_json(&out_dir.join("tokenizer.json"), &loaded.tokenizer_json)?;
    let model_path = out_dir.join("model.json");
    write_json(&model_path, &spec)?;
    Ok(model_path)
}

// ------------------------------------------------------------ GGUF directo

struct MappedTensor {
    tensor: WeightTensor,
    offset: usize,
    shape: Vec<usize>,
    nbytes: usize,
    row_bytes: usize,
}

impl MappedTensor {
    fn new(tensor: WeightTensor, offset: usize, shape: Option<Vec<usize>>) -> MappedTensor {
        let expert = shape.is_some();
        let shape = shape.unwrap_or_else(|| tensor.shape.clone());
        let nbytes = if shape.len() <= 1 {
            tensor.nbytes
        } else if expert {
            tensor.nbytes / tensor.shape[0]
        } else {
            tensor.nbytes
        };
        let rows = shape.first().copied().unwrap_or(1).max(1);
        let row_bytes = if shape.len() == 2 { nbytes / rows } else { nbytes };
        MappedTensor {
            tensor,
            offset,
            shape,
            nbytes,
            row_bytes,
        }
    }

    fn bytes(&self) -> &[u8] {
        &self.tensor.raw()[self.offset..self.offset + self.nbytes]
    }

    fn count(&self) -> usize {
        self.shape.iter().product()
    }
}

/// Los tensores de un GGUF con los nombres del grafo (los de un
/// [`GraphModel`](crate::graph::GraphModel) cargado del GGUF), sobre el
/// fichero proyectado: nada se convierte ni se escribe.
pub struct GGUFWeights {
    reader: Arc<GGUFReader>,
    order: Vec<String>,
    tensors: HashMap<String, MappedTensor>,
    parameter_count: usize,
    stop: Arc<AtomicBool>,
    prefetcher: Mutex<Option<JoinHandle<()>>>,
    closed: AtomicBool,
}

impl GGUFWeights {
    fn new(loaded: &Loaded, used: &[String], experts: &HashMap<String, (String, usize)>) -> GraphResult<GGUFWeights> {
        let mut order = Vec::new();
        let mut tensors = HashMap::new();
        for name in used {
            if experts.contains_key(name) {
                let (tensor, index) = stacked(loaded, experts, name)?;
                let size = tensor.nbytes / tensor.shape[0];
                let shape = tensor.shape[1..].to_vec();
                tensors.insert(name.clone(), MappedTensor::new(tensor, index * size, Some(shape)));
                order.push(name.clone());
            } else if loaded.has(name) {
                tensors.insert(name.clone(), MappedTensor::new(loaded.reader.tensor(name)?, 0, None));
                order.push(name.clone());
            }
        }
        let parameter_count = tensors.values().map(MappedTensor::count).sum();
        Ok(GGUFWeights {
            reader: loaded.reader.clone(),
            order,
            tensors,
            parameter_count,
            stop: Arc::new(AtomicBool::new(false)),
            prefetcher: Mutex::new(None),
            closed: AtomicBool::new(false),
        })
    }

    fn get(&self, name: &str) -> GraphResult<&MappedTensor> {
        if self.closed.load(Ordering::SeqCst) {
            return value_err("the weights reader is closed");
        }
        self.tensors
            .get(name)
            .ok_or_else(|| GraphError::Value(format!("no tensor {}", py_repr(name))))
    }

    fn check_2d(tensor: &MappedTensor, name: &str) -> GraphResult<()> {
        if tensor.shape.len() != 2 {
            return value_err(format!(
                "{} has shape {}, not 2-D",
                py_repr(name),
                crate::graph::py_list(&tensor.shape)
            ));
        }
        Ok(())
    }
}

impl TensorStore for GGUFWeights {
    fn contains(&self, name: &str) -> bool {
        self.tensors.contains_key(name)
    }

    fn names(&self) -> Vec<String> {
        self.order.clone()
    }

    fn info(&self, name: &str) -> GraphResult<TensorInfo> {
        let tensor = self.get(name)?;
        Ok(TensorInfo {
            name: name.to_string(),
            shape: tensor.shape.clone(),
            dtype: tensor.tensor.dtype.clone(),
            encoding: "raw".into(),
        })
    }

    fn values(&self, name: &str) -> GraphResult<Vec<f64>> {
        let tensor = self.get(name)?;
        Ok(weights::convert(&tensor.tensor.dtype, tensor.bytes(), tensor.count())?.to_f64())
    }

    fn matrix_source(&self, name: &str) -> GraphResult<MatrixSource> {
        let tensor = self.get(name)?;
        GGUFWeights::check_2d(tensor, name)?;
        if MatrixDtype::from_name(&tensor.tensor.dtype).is_some() {
            let (mapping, offset) = tensor.tensor.mapping();
            return Ok(MatrixSource::Parts(vec![MatrixPart::Mapped {
                mapping,
                offset: offset + tensor.offset,
                len: tensor.nbytes,
            }]));
        }
        Ok(MatrixSource::F32(
            weights::convert(&tensor.tensor.dtype, tensor.bytes(), tensor.count())?.to_f32(),
        ))
    }

    fn row_reads(&self, name: &str) -> bool {
        self.tensors.contains_key(name)
    }

    fn row(&self, name: &str, index: usize) -> GraphResult<Vec<f64>> {
        let tensor = self.get(name)?;
        GGUFWeights::check_2d(tensor, name)?;
        if index >= tensor.shape[0] {
            return Err(GraphError::Value(format!("row {index} is out of range")));
        }
        let start = index * tensor.row_bytes;
        let data = &tensor.bytes()[start..start + tensor.row_bytes];
        Ok(weights::convert(&tensor.tensor.dtype, data, tensor.shape[1])?.to_f64())
    }

    fn raw(&self, name: &str) -> GraphResult<Vec<u8>> {
        Ok(self.get(name)?.bytes().to_vec())
    }

    fn parameter_count(&self) -> usize {
        self.parameter_count
    }

    fn file_path(&self) -> Option<PathBuf> {
        Some(self.reader.path().to_path_buf())
    }

    fn close(&self) {
        self.stop.store(true, Ordering::SeqCst);
        if let Some(handle) = self.prefetcher.lock().unwrap_or_else(|e| e.into_inner()).take() {
            let _ = handle.join();
        }
        self.closed.store(true, Ordering::SeqCst);
        self.reader.close();
    }

    /// Lee el fichero en orden en un hilo para llenar la caché de páginas
    /// (con `sendfile` a `/dev/null`, sin copia). Solo una pista: se omite si
    /// los tensores ocupan más de [`PREFETCH_MAX_MEMORY_FRACTION`] de la
    /// memoria física y se detiene con `close`.
    fn prefetch(&self) {
        let mut slot = self.prefetcher.lock().unwrap_or_else(|e| e.into_inner());
        if slot.is_some() || self.reader.closed() {
            return;
        }
        let (start, end) = (self.reader.data_offset as u64, self.reader.file_size());
        let memory = physical_memory();
        if end <= start || memory.is_some_and(|m| (end - start) as f64 > m as f64 * PREFETCH_MAX_MEMORY_FRACTION) {
            return;
        }
        let path = self.reader.path().to_path_buf();
        let stop = self.stop.clone();
        *slot = std::thread::Builder::new()
            .name("wsbuilder-gguf-prefetch".into())
            .spawn(move || read_ahead(&path, start, end, &stop))
            .ok();
    }
}

extern "C" {
    fn sysconf(name: i32) -> i64;
    fn sendfile(out_fd: i32, in_fd: i32, offset: *mut i64, count: usize) -> isize;
}

/// Bytes de memoria física, o `None` si el sistema no lo dice.
fn physical_memory() -> Option<u64> {
    // _SC_PHYS_PAGES y _SC_PAGESIZE de Linux.
    // SAFETY: sysconf solo lee una configuración del sistema.
    let (pages, size) = unsafe { (sysconf(85), sysconf(30)) };
    (pages > 0 && size > 0).then(|| pages as u64 * size as u64)
}

fn read_ahead(path: &Path, start: u64, end: u64, stop: &AtomicBool) {
    let Ok(file) = std::fs::File::open(path) else {
        return;
    };
    let Ok(null) = std::fs::OpenOptions::new().write(true).open("/dev/null") else {
        return;
    };
    let mut position = start as i64;
    while (position as u64) < end && !stop.load(Ordering::SeqCst) {
        let count = PREFETCH_CHUNK_BYTES.min((end - position as u64) as usize);
        // SAFETY: descriptores abiertos y un desplazamiento propio.
        let sent = unsafe { sendfile(null.as_raw_fd(), file.as_raw_fd(), &mut position, count) };
        if sent <= 0 {
            break;
        }
    }
}

/// `(spec, tokenizador, tensores)` para ejecutar un GGUF como modelo de
/// grafo sin convertirlo: el grafo sale de los metadatos como en
/// [`convert_to_graph`] y las matrices se leen del fichero proyectado en su
/// tipo (bloques cuantizados incluidos).
pub fn open_gguf(path: &Path) -> GraphResult<(Json, GraphTokenizer, GGUFWeights)> {
    open_gguf_named(path, None)
}

/// Como [`open_gguf`] con otro nombre de modelo.
pub fn open_gguf_named(path: &Path, name: Option<&str>) -> GraphResult<(Json, GraphTokenizer, GGUFWeights)> {
    let loaded = from_gguf(path)?;
    let result = (|| {
        let Plan { graph, used, experts } = plan(&loaded)?;
        if let Some(missing) = used.iter().find(|t| !loaded.has(t) && !experts.contains_key(*t)) {
            return value_err(format!("the GGUF file has no tensor {}", py_repr(missing)));
        }
        let name = name.filter(|n| !n.is_empty()).unwrap_or(&loaded.name).to_string();
        let spec = spec(&loaded, graph, &name)?;
        let weights = GGUFWeights::new(&loaded, &used, &experts)?;
        Ok((spec, weights))
    })();
    let (spec, weights) = match result {
        Ok(parts) => parts,
        Err(error) => {
            loaded.reader.close();
            return Err(error);
        }
    };
    let mut tokenizer = loaded.tokenizer;
    let eos = spec
        .get("config")
        .and_then(|c| c.get("eos_token_ids"))
        .and_then(Json::as_array)
        .and_then(|items| items.first())
        .and_then(Json::as_i64);
    tokenizer.set_eos(eos.map(|id| id as u32));
    Ok((spec, tokenizer, weights))
}
