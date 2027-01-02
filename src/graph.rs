//! Modelos de lenguaje descritos como un grafo JSON.
//!
//! Un **modelo de grafo** es un directorio con tres ficheros:
//!
//! * `model.json`: lo que calcula el modelo, como datos (formato abajo).
//! * `weights.ndjson`: los tensores en el formato NDJSON de wsbuilder
//!   ([`crate::ndjson_model`]).
//! * `tokenizer.json`: un BPE a nivel de byte ([`crate::bpe`], `{"type":
//!   "bpe"}`) o un SentencePiece ([`crate::spm`], `{"type": "sentencepiece"}`).
//!
//! ```json
//! {"format": "wsbuilder-graph", "version": 1, "name": "...",
//!  "architecture": "qwen3",
//!  "weights": "weights.ndjson",
//!  "tokenizer": {"type": "bpe", "file": "tokenizer.json"},
//!  "chat_template": "qwen3",
//!  "config": {"context_length": 40960, "bos_token_id": null,
//!             "add_bos_token": false, "eos_token_ids": [151645]},
//!  "generation": {"temperature": 0.6, "top_k": 20, "top_p": 0.95},
//!  "graph": {"embed": {"weight": "token_embd.weight"},
//!            "blocks": {"count": 28, "ops": [...]},
//!            "head": {"ops": [...]}}}
//! ```
//!
//! El grafo se ejecuta una vez por token con una caché de claves y valores:
//! `embed` toma la fila del token (multiplicada por `scale` si se da) en el
//! valor `x`; las operaciones de `blocks` se repiten `count` veces con
//! `{i}` cambiado por el número de bloque y dejan el flujo residual en `x`;
//! las de `head` parten de `x` y producen `logits`. Cada operación es
//! `{"op": ..., "in": [valores], "out": nombre, ...atributos}` (ver
//! [`GRAPH_OPS`]); con `"layers": [bloques]` solo corre en esos bloques. Una
//! operación desconocida, un tensor que falta, una forma que no encaja o una
//! ruta fuera del directorio dan [`GraphError::Format`] al cargar, antes de
//! calcular nada.
//!
//! Los productos y la atención corren en un backend de [`crate::accel`]
//! (`native` por defecto; `reference`, el núcleo de referencia, da los mismos
//! dobles sin optimizar). Un fichero `.gguf` se carga directamente
//! ([`crate::graph_convert::open_gguf`]): las matrices se multiplican desde
//! el fichero proyectado en memoria, sin copia.

use std::collections::{HashMap, HashSet, VecDeque};
use std::fmt;
use std::ops::Deref;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, RwLock};
use std::time::{Duration, Instant};

mod draft;
mod saved;
mod shared;

use crate::accel::{self, Accel, AccelError, Half, Matrix, MatrixPart};
use crate::bpe::{BPETokenizer, BpeOverrides, ChatOptions, EncodeOptions, TokenizerError, Utf8StreamDecoder};
use crate::ia::py_sum;
use crate::ia_lm::{sample_token, Completion, GenerateOptions, SampleOptions, Usage};
use crate::json::Json;
use crate::ndjson_model::{ModelReader, ModelTensor};
use crate::pyrandom::PyRandom;
use crate::spm::SentencePieceTokenizer;
use crate::tools::{self, ToolCallParser, SEED_CALL, SEED_CALL_END, SEED_THINK, SEED_THINK_END, TOOL_TEMPLATES};
use crate::unicode::py_repr;
use crate::weights::TensorArray;

/// Valor de `"format"` de un `model.json`.
pub const GRAPH_FORMAT: &str = "wsbuilder-graph";
/// Versión del formato que entiende este runtime.
pub const GRAPH_FORMAT_VERSION: i64 = 1;
/// Formatos de chat de Mistral, con los nombres de llama.cpp.
pub const MISTRAL_TEMPLATES: &[&str] = &[
    "mistral-v1",
    "mistral-v3",
    "mistral-v3-tekken",
    "mistral-v7",
    "mistral-v7-tekken",
];
/// Plantillas de chat conocidas.
pub const CHAT_TEMPLATES: &[&str] = &[
    "qwen3",
    "chatml",
    "llama3",
    "gemma",
    "phi3",
    "deepseek",
    "seed-oss",
    "mistral-v1",
    "mistral-v3",
    "mistral-v3-tekken",
    "mistral-v7",
    "mistral-v7-tekken",
];
/// Tipos de tokenizador de un grafo.
pub const TOKENIZER_TYPES: &[&str] = &["bpe", "sentencepiece"];
/// Contexto por defecto (si `config.context_length` no es menor).
pub const DEFAULT_MAX_CONTEXT: usize = 4096;
/// Expertos como mucho en una operación `moe`.
pub const MAX_EXPERTS: i64 = 1024;
/// Tokens del prompt calculados juntos (cada matriz se lee una vez por lote).
pub const PREFILL_BATCH: usize = 64;
/// Tokens que se proponen de una vez al escribir, si no se indica otra cosa
/// ([`GraphModelOptions::lookup`]).
pub const DEFAULT_LOOKUP: usize = 8;
/// Operaciones de la versión 1 del grafo.
pub const GRAPH_OPS: &[&str] = &[
    "rms_norm",
    "head_rms_norm",
    "layer_norm",
    "linear",
    "add",
    "mul",
    "scale",
    "silu",
    "gelu",
    "gelu_tanh",
    "relu",
    "split",
    "rope",
    "attention",
    "softcap",
    "moe",
];
/// Atributos con nombre de tensor (`{i}` por bloque, `{e}` por experto).
pub const OP_TENSOR_KEYS: &[&str] = &[
    "weight",
    "bias",
    "freq_factors",
    "router",
    "router_bias",
    "shared_gate",
    "shared_up",
    "shared_down",
    "shared_gate_inp",
];
/// Atributos de experto de `moe`.
pub const MOE_EXPERT_KEYS: &[&str] = &["gate", "up", "down"];
/// Tokens de control de DeepSeek-R1/V3.
pub const DEEPSEEK_USER: &str = "<\u{ff5c}User\u{ff5c}>";
pub const DEEPSEEK_ASSISTANT: &str = "<\u{ff5c}Assistant\u{ff5c}>";
pub const DEEPSEEK_EOS: &str = "<\u{ff5c}end\u{2581}of\u{2581}sentence\u{ff5c}>";
/// El mensaje de sistema de Seed-OSS cuando hay herramientas y nadie da otro.
const SEED_TOOLS_SYSTEM: &str = "You are Doubao, a helpful AI assistant. You may call one or more functions to \
     assist with the user query.";
/// Cómo se le explica a Seed-OSS que escriba las llamadas.
const SEED_TOOLS_FORMAT: &str = "工具调用请遵循如下格式:\n";
const SEED_TOOLS_EXAMPLE: &str = "\n<function=example_function_name>\n\
     <parameter=example_parameter_1>value_1</parameter>\n\
     <parameter=example_parameter_2>This is the value for the second parameter\nthat can span\nmultiple \
     lines</parameter>\n</function>\n";
/// Lo que la plantilla de Seed-OSS le dice al modelo para que no razone.
const SEED_NO_THINKING: &str = "You are an intelligent assistant that can answer questions in one step without the \
     need for reasoning and thinking, that is, your thinking budget is 0. Next, please skip the thinking process and \
     directly start answering the user's questions.\n";

const GENERATION_KEYS: &[&str] = &["max_tokens", "temperature", "top_k", "top_p", "repeat_penalty"];
const REPEAT_WINDOW: usize = 64;
/// Ids finales que deben haber salido antes para proponer lo que los siguió:
/// primero se buscan los grupos largos, que aciertan más.
const LOOKUP_GRAMS: [usize; 2] = [3, 2];
/// Tokens que se escriben sin proponer, como mucho, tras fallar varias veces.
const LOOKUP_MAX_PAUSE: usize = 32;
/// La menor parte del tiempo que se puede pedir con [`GraphModelOptions::duty`].
const MIN_DUTY: f64 = 0.05;
/// Trabajo entre dos pausas. Con tramos de pocos milisegundos la CPU no llega a
/// subir de frecuencia y calcula bastante más despacio; con medio segundo, se
/// calienta casi como sin pausas.
const WORK_SPELL: Duration = Duration::from_millis(100);
const MAX_SPEC_BYTES: u64 = 16 * 1024 * 1024;
const COMMON_KEYS: &[&str] = &["op", "in", "out", "layers"];
const SPEC_KEYS: &[&str] = &[
    "format",
    "version",
    "name",
    "architecture",
    "weights",
    "tokenizer",
    "chat_template",
    "config",
    "generation",
    "graph",
    "metadata",
];

fn op_attributes(kind: &str) -> &'static [&'static str] {
    match kind {
        "rms_norm" => &["weight", "eps", "add_unit_offset"],
        "head_rms_norm" => &["weight", "eps", "head_dim", "add_unit_offset"],
        "layer_norm" => &["weight", "bias", "eps"],
        "linear" => &["weight", "bias"],
        "scale" => &["value"],
        "softcap" => &["cap"],
        "split" => &["sizes"],
        "rope" => &[
            "head_dim",
            "rotary_dim",
            "style",
            "theta",
            "scaling",
            "freq_factors",
            "mscale",
        ],
        "attention" => &[
            "heads",
            "kv_heads",
            "head_dim",
            "scale",
            "sliding_window",
            "logit_softcap",
        ],
        "moe" => &[
            "router",
            "router_bias",
            "experts",
            "top_k",
            "gate",
            "up",
            "down",
            "act",
            "gating",
            "norm_topk",
            "weights_scale",
            "shared_gate",
            "shared_up",
            "shared_down",
            "shared_gate_inp",
        ],
        _ => &[],
    }
}

// ------------------------------------------------------------ errores

/// Error del motor de grafos.
#[derive(Clone, Debug, PartialEq)]
pub enum GraphError {
    /// `GraphFormatError`: un `model.json` inválido o que no encaja con sus pesos.
    Format(String),
    /// `ValueError`.
    Value(String),
    /// `TypeError`.
    Type(String),
    /// `NotImplementedError`: una arquitectura o variante no soportada.
    NotImplemented(String),
    /// Error de entrada/salida.
    Io(String),
}

impl fmt::Display for GraphError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            GraphError::Format(m)
            | GraphError::Value(m)
            | GraphError::Type(m)
            | GraphError::NotImplemented(m)
            | GraphError::Io(m) => f.write_str(m),
        }
    }
}

impl std::error::Error for GraphError {}

impl From<AccelError> for GraphError {
    fn from(e: AccelError) -> Self {
        GraphError::Value(e.to_string())
    }
}

impl From<TokenizerError> for GraphError {
    fn from(e: TokenizerError) -> Self {
        match e {
            TokenizerError::Type(m) => GraphError::Type(m),
            TokenizerError::Io(m) => GraphError::Io(m),
            TokenizerError::Value(m) => GraphError::Value(m),
        }
    }
}

impl From<crate::ndjson_model::ModelFormatError> for GraphError {
    fn from(e: crate::ndjson_model::ModelFormatError) -> Self {
        GraphError::Value(e.to_string())
    }
}

impl From<crate::weights::WeightsError> for GraphError {
    fn from(e: crate::weights::WeightsError) -> Self {
        GraphError::Value(e.to_string())
    }
}

/// Resultado de este módulo.
pub type GraphResult<T> = Result<T, GraphError>;

fn format_err<T>(message: impl Into<String>) -> GraphResult<T> {
    Err(GraphError::Format(message.into()))
}

fn value_err<T>(message: impl Into<String>) -> GraphResult<T> {
    Err(GraphError::Value(message.into()))
}

pub(crate) fn py_list(values: &[usize]) -> String {
    format!(
        "[{}]",
        values.iter().map(|v| v.to_string()).collect::<Vec<_>>().join(", ")
    )
}

fn py_tuple_of_str(values: &[&str]) -> String {
    format!("({})", values.iter().map(|v| py_repr(v)).collect::<Vec<_>>().join(", "))
}

// ------------------------------------------------------------ model.json

/// La ruta real de `path` aunque no exista (como `os.path.realpath`).
pub(crate) fn real_path(path: &Path) -> PathBuf {
    let absolute = if path.is_absolute() {
        path.to_path_buf()
    } else {
        std::env::current_dir().unwrap_or_default().join(path)
    };
    let mut existing = absolute.clone();
    let mut rest: Vec<std::ffi::OsString> = Vec::new();
    loop {
        if let Ok(mut out) = std::fs::canonicalize(&existing) {
            for part in rest.iter().rev() {
                if part == ".." {
                    out.pop();
                } else if part != "." {
                    out.push(part);
                }
            }
            return out;
        }
        match (existing.file_name().map(|n| n.to_os_string()), existing.parent()) {
            (Some(name), Some(parent)) => {
                rest.push(name);
                existing = parent.to_path_buf();
            }
            _ => return absolute,
        }
    }
}

/// `value` unido a `base_dir`, sin rutas absolutas ni `..`.
pub fn safe_path(base_dir: &Path, value: Option<&Json>, what: &str) -> GraphResult<PathBuf> {
    let Some(Json::Str(value)) = value else {
        return format_err(format!("{what} must be a relative file name"));
    };
    if value.is_empty() {
        return format_err(format!("{what} must be a relative file name"));
    }
    let normalized = value.replace('\\', "/");
    let parts: Vec<&str> = normalized.split('/').collect();
    let drive = value.len() >= 2 && value.as_bytes()[1] == b':' && value.as_bytes()[0].is_ascii_alphabetic();
    if value.starts_with('/') || value.starts_with('\\') || drive || parts.contains(&"..") {
        return format_err(format!(
            "{what} {} must stay inside the model directory",
            py_repr(value)
        ));
    }
    let mut path = base_dir.to_path_buf();
    for part in &parts {
        path.push(part);
    }
    let root = real_path(base_dir);
    if !real_path(&path).starts_with(&root) {
        return format_err(format!(
            "{what} {} must stay inside the model directory",
            py_repr(value)
        ));
    }
    Ok(path)
}

fn check_keys(value: &Json, allowed: &[&str], where_: &str) -> GraphResult<()> {
    let mut unknown: Vec<&str> = match value {
        Json::Object(fields) => fields
            .iter()
            .map(|(k, _)| k.as_str())
            .filter(|k| !allowed.contains(k))
            .collect(),
        _ => Vec::new(),
    };
    if unknown.is_empty() {
        return Ok(());
    }
    unknown.sort_unstable();
    unknown.dedup();
    format_err(format!("{where_}: unknown key(s) {}", unknown.join(", ")))
}

fn id_or_none(value: Option<&Json>, what: &str) -> GraphResult<Option<u32>> {
    match value {
        None | Some(Json::Null) => Ok(None),
        Some(Json::Int(n)) if *n >= 0 && *n <= u32::MAX as i64 => Ok(Some(*n as u32)),
        _ => format_err(format!("{what} must be a token id or null")),
    }
}

fn is_number(value: &Json) -> bool {
    matches!(value, Json::Int(_) | Json::Float(_))
}

fn number_of(value: &Json) -> Option<f64> {
    match value {
        Json::Int(n) => Some(*n as f64),
        Json::Float(f) => Some(*f),
        _ => None,
    }
}

/// `true` si `path` empieza por los bytes mágicos de GGUF.
pub fn is_gguf(path: &Path) -> bool {
    use std::io::Read;
    let mut magic = [0u8; 4];
    std::fs::File::open(path)
        .and_then(|mut f| f.read_exact(&mut magic))
        .map(|_| &magic == b"GGUF")
        .unwrap_or(false)
}

/// Lee y comprueba el nivel superior de un `model.json`; devuelve el objeto
/// (con `config` y `generation` añadidos si faltan). El grafo se comprueba
/// contra los pesos al cargar el modelo.
pub fn read_graph_spec(path: impl AsRef<Path>) -> GraphResult<Json> {
    use std::io::Read;
    let path = path.as_ref();
    let mut raw = Vec::new();
    std::fs::File::open(path)
        .and_then(|f| f.take(MAX_SPEC_BYTES + 1).read_to_end(&mut raw))
        .map_err(|e| GraphError::Io(format!("{}: {e}", path.display())))?;
    if raw.len() as u64 > MAX_SPEC_BYTES {
        return format_err("model.json is too large");
    }
    let text = std::str::from_utf8(&raw).map_err(|_| GraphError::Format("model.json is not valid JSON".into()))?;
    let mut spec = Json::parse(text).map_err(|_| GraphError::Format("model.json is not valid JSON".into()))?;
    if !matches!(spec, Json::Object(_)) || spec.get("format").and_then(Json::as_str) != Some(GRAPH_FORMAT) {
        return format_err(format!("not a {GRAPH_FORMAT} model.json"));
    }
    let version = match spec.get("version") {
        Some(Json::Int(v)) if *v >= 1 => *v,
        _ => return format_err("model.json has no valid version"),
    };
    if version > GRAPH_FORMAT_VERSION {
        return format_err(format!(
            "graph version {version} is newer than this runtime ({GRAPH_FORMAT_VERSION})"
        ));
    }
    check_keys(&spec, SPEC_KEYS, "model.json")?;
    for key in ["name", "architecture"] {
        if !matches!(spec.get(key), None | Some(Json::Null) | Some(Json::Str(_))) {
            return format_err(format!("{key} must be a string"));
        }
    }
    let base_dir = real_parent(path);
    safe_path(&base_dir, spec.get("weights"), "weights")?;
    match spec.get("tokenizer") {
        None | Some(Json::Null) => {}
        Some(tokenizer) => {
            let kind = tokenizer.get("type").and_then(Json::as_str);
            if !matches!(tokenizer, Json::Object(_)) || !kind.is_some_and(|k| TOKENIZER_TYPES.contains(&k)) {
                return format_err("tokenizer must be null or {\"type\": \"bpe\" or \"sentencepiece\", \"file\": ...}");
            }
            check_keys(tokenizer, &["type", "file"], "tokenizer")?;
            safe_path(&base_dir, tokenizer.get("file"), "tokenizer.file")?;
        }
    }
    match spec.get("chat_template") {
        None | Some(Json::Null) => {}
        Some(Json::Str(t)) if CHAT_TEMPLATES.contains(&t.as_str()) => {}
        Some(other) => {
            return format_err(format!(
                "unknown chat_template {}; use one of {}",
                other.py_repr(),
                py_tuple_of_str(CHAT_TEMPLATES)
            ))
        }
    }
    if spec.get("config").is_none() {
        spec.set("config", Json::Object(Vec::new()));
    }
    let config = spec.get("config").unwrap();
    if !matches!(config, Json::Object(_)) {
        return format_err("config must be an object");
    }
    match config.get("context_length") {
        None | Some(Json::Null) => {}
        Some(Json::Int(n)) if *n >= 1 => {}
        _ => return format_err("config.context_length must be a positive integer"),
    }
    id_or_none(config.get("bos_token_id"), "config.bos_token_id")?;
    for key in ["add_bos_token", "thinking_switch"] {
        if !matches!(config.get(key), None | Some(Json::Bool(_))) {
            return format_err(format!("config.{key} must be true or false"));
        }
    }
    match config.get("eos_token_ids") {
        None => {}
        Some(Json::Array(items)) => {
            for item in items {
                id_or_none(Some(item), "config.eos_token_ids")?;
            }
        }
        Some(_) => return format_err("config.eos_token_ids must be a list of token ids"),
    }
    if spec.get("generation").is_none() {
        spec.set("generation", Json::Object(Vec::new()));
    }
    let generation = spec.get("generation").unwrap();
    let Json::Object(fields) = generation else {
        return format_err(format!("generation may only set {}", GENERATION_KEYS.join(", ")));
    };
    if fields.iter().any(|(k, _)| !GENERATION_KEYS.contains(&k.as_str())) {
        return format_err(format!("generation may only set {}", GENERATION_KEYS.join(", ")));
    }
    for (key, value) in fields {
        if !matches!(value, Json::Null) && !is_number(value) {
            return format_err(format!("generation.{key} must be a number"));
        }
    }
    let Some(graph) = spec.get("graph").filter(|g| matches!(g, Json::Object(_))) else {
        return format_err("model.json has no graph object");
    };
    check_keys(graph, &["embed", "blocks", "head"], "graph")?;
    for (key, allowed) in [
        ("embed", &["weight", "scale"][..]),
        ("blocks", &["count", "ops"][..]),
        ("head", &["ops"][..]),
    ] {
        if let Some(part @ Json::Object(_)) = graph.get(key) {
            check_keys(part, allowed, &format!("graph.{key}"))?;
        }
    }
    Ok(spec)
}

pub(crate) fn real_parent(path: &Path) -> PathBuf {
    let absolute = if path.is_absolute() {
        path.to_path_buf()
    } else {
        std::env::current_dir().unwrap_or_default().join(path)
    };
    absolute.parent().map(Path::to_path_buf).unwrap_or_default()
}

// ------------------------------------------------------------ tokenizador

/// El tokenizador de un grafo: BPE a nivel de byte o SentencePiece.
#[allow(clippy::large_enum_variant)]
pub enum GraphTokenizer {
    Bpe(BPETokenizer),
    SentencePiece(SentencePieceTokenizer),
}

/// Carga el tokenizador de un grafo: `kind` es `"bpe"` o `"sentencepiece"`.
pub fn load_tokenizer(kind: &str, path: impl AsRef<Path>) -> GraphResult<GraphTokenizer> {
    match kind {
        "bpe" => Ok(GraphTokenizer::Bpe(BPETokenizer::from_file(
            path,
            &BpeOverrides::default(),
        )?)),
        "sentencepiece" => Ok(GraphTokenizer::SentencePiece(SentencePieceTokenizer::from_file(path)?)),
        _ => format_err(format!(
            "unknown tokenizer type {}; use one of {}",
            py_repr(kind),
            py_tuple_of_str(TOKENIZER_TYPES)
        )),
    }
}

impl GraphTokenizer {
    /// `"bpe"` o `"sentencepiece"`.
    pub fn kind(&self) -> &'static str {
        match self {
            GraphTokenizer::Bpe(_) => "bpe",
            GraphTokenizer::SentencePiece(_) => "sentencepiece",
        }
    }

    /// Ids de `text` con las opciones por defecto.
    pub fn encode(&self, text: &str) -> GraphResult<Vec<u32>> {
        self.encode_with(text, &EncodeOptions::default())
    }

    /// Ids de `text`.
    pub fn encode_with(&self, text: &str, options: &EncodeOptions) -> GraphResult<Vec<u32>> {
        Ok(match self {
            GraphTokenizer::Bpe(t) => t.encode_with(text, options)?,
            GraphTokenizer::SentencePiece(t) => t.encode_with(text, options)?,
        })
    }

    /// Texto de `ids`.
    pub fn decode(&self, ids: &[u32], skip_special_tokens: bool) -> GraphResult<String> {
        Ok(match self {
            GraphTokenizer::Bpe(t) => t.decode(ids, skip_special_tokens)?,
            GraphTokenizer::SentencePiece(t) => t.decode(ids, skip_special_tokens)?,
        })
    }

    /// Bytes de un token.
    pub fn token_bytes(&self, token_id: u32, skip_special_tokens: bool) -> GraphResult<Vec<u8>> {
        Ok(match self {
            GraphTokenizer::Bpe(t) => t.token_bytes(token_id, skip_special_tokens)?,
            GraphTokenizer::SentencePiece(t) => t.token_bytes(token_id, skip_special_tokens)?,
        })
    }

    /// Id de un token.
    pub fn token_to_id(&self, token: &str) -> Option<u32> {
        match self {
            GraphTokenizer::Bpe(t) => t.token_to_id(token),
            GraphTokenizer::SentencePiece(t) => t.token_to_id(token),
        }
    }

    /// Texto de un id.
    pub fn id_to_token(&self, token_id: u32) -> Option<String> {
        match self {
            GraphTokenizer::Bpe(t) => t.id_to_token(token_id).map(str::to_string),
            GraphTokenizer::SentencePiece(t) => t.id_to_token(token_id).map(str::to_string),
        }
    }

    /// Tokens especiales `(texto, id)`.
    pub fn special_tokens(&self) -> Vec<(String, u32)> {
        match self {
            GraphTokenizer::Bpe(t) => t.special_tokens(),
            GraphTokenizer::SentencePiece(t) => t.special_tokens(),
        }
    }

    /// Número de tokens.
    pub fn vocab_size(&self) -> usize {
        match self {
            GraphTokenizer::Bpe(t) => t.vocab_size(),
            GraphTokenizer::SentencePiece(t) => t.vocab_size(),
        }
    }

    /// Nombre del pre-tokenizador (BPE).
    pub fn pretokenizer_name(&self) -> Option<&'static str> {
        match self {
            GraphTokenizer::Bpe(t) => t.pretokenizer_name(),
            GraphTokenizer::SentencePiece(_) => None,
        }
    }

    /// Id de BOS.
    pub fn bos_token_id(&self) -> Option<u32> {
        match self {
            GraphTokenizer::Bpe(t) => t.bos_token_id,
            GraphTokenizer::SentencePiece(t) => t.bos_token_id,
        }
    }

    /// Id de EOS.
    pub fn eos_token_id(&self) -> Option<u32> {
        match self {
            GraphTokenizer::Bpe(t) => t.eos_token_id,
            GraphTokenizer::SentencePiece(t) => t.eos_token_id,
        }
    }

    /// `true` si el tokenizador añade BOS.
    pub fn add_bos_token(&self) -> bool {
        match self {
            GraphTokenizer::Bpe(t) => t.add_bos_token,
            GraphTokenizer::SentencePiece(t) => t.add_bos_token,
        }
    }

    /// Cambia BOS y EOS.
    pub fn set_bos_eos(&mut self, bos: Option<u32>, eos: Option<u32>) {
        match self {
            GraphTokenizer::Bpe(t) => {
                t.bos_token_id = bos;
                t.eos_token_id = eos;
            }
            GraphTokenizer::SentencePiece(t) => {
                t.bos_token_id = bos;
                t.eos_token_id = eos;
            }
        }
    }

    /// Cambia EOS.
    pub fn set_eos(&mut self, eos: Option<u32>) {
        match self {
            GraphTokenizer::Bpe(t) => t.eos_token_id = eos,
            GraphTokenizer::SentencePiece(t) => t.eos_token_id = eos,
        }
    }

    /// El JSON del tokenizador (`tokenizer.json`).
    pub fn to_json(&self) -> GraphResult<Json> {
        match self {
            GraphTokenizer::Bpe(t) => Ok(t.to_json()?),
            GraphTokenizer::SentencePiece(t) => Ok(t.to_json()),
        }
    }
}

/// El tokenizador que nombra un `model.json` (relativo a `base_dir`), con el
/// BOS y el primer EOS de su `config`.
pub fn spec_tokenizer(spec: &Json, base_dir: &Path) -> GraphResult<Option<GraphTokenizer>> {
    let Some(tokenizer) = spec.get("tokenizer").filter(|t| !matches!(t, Json::Null)) else {
        return Ok(None);
    };
    let kind = tokenizer.get("type").and_then(Json::as_str).unwrap_or_default();
    let mut loaded = load_tokenizer(kind, safe_path(base_dir, tokenizer.get("file"), "tokenizer.file")?)?;
    let config = spec.get("config");
    let bos = id_or_none(config.and_then(|c| c.get("bos_token_id")), "config.bos_token_id")?;
    let eos: Vec<u32> = match config.and_then(|c| c.get("eos_token_ids")) {
        Some(Json::Array(items)) => items
            .iter()
            .filter_map(|v| id_or_none(Some(v), "config.eos_token_ids").ok().flatten())
            .collect(),
        _ => Vec::new(),
    };
    for token_id in bos.iter().chain(&eos) {
        if loaded.id_to_token(*token_id).is_none() {
            return format_err(format!("config token id {token_id} is not a token"));
        }
    }
    loaded.set_bos_eos(bos, eos.first().copied());
    Ok(Some(loaded))
}

// ------------------------------------------------------------ tensores

/// Forma y tipo de un tensor.
#[derive(Clone, Debug, PartialEq)]
pub struct TensorInfo {
    pub name: String,
    pub shape: Vec<usize>,
    pub dtype: String,
    /// `"json"`, `"base64"` o `"raw"` (un fichero proyectado).
    pub encoding: String,
}

/// Los datos de una matriz para [`Matrix`].
pub enum MatrixSource {
    /// Bytes en su tipo, en trozos de filas enteras.
    Parts(Vec<MatrixPart>),
    /// Valores `f32` exactos (tensores JSON o tipos sin núcleo propio).
    F32(Vec<f32>),
    /// Valores `f64`.
    F64(Vec<f64>),
}

/// Los tensores de un modelo: un [`ModelReader`] NDJSON o un GGUF proyectado
/// ([`crate::graph_convert::GGUFWeights`]).
pub trait TensorStore: Send + Sync {
    /// `true` si hay un tensor `name`.
    fn contains(&self, name: &str) -> bool;
    /// Nombres en orden.
    fn names(&self) -> Vec<String>;
    /// Forma y tipo.
    fn info(&self, name: &str) -> GraphResult<TensorInfo>;
    /// Los valores planos como dobles.
    fn values(&self, name: &str) -> GraphResult<Vec<f64>>;
    /// Los datos de un tensor 2-D para una matriz.
    fn matrix_source(&self, name: &str) -> GraphResult<MatrixSource>;
    /// `true` si [`row`](Self::row) lee solo los bytes de la fila.
    fn row_reads(&self, name: &str) -> bool;
    /// La fila `index` de un tensor 2-D.
    fn row(&self, name: &str, index: usize) -> GraphResult<Vec<f64>>;
    /// Los bytes little-endian del tensor.
    fn raw(&self, name: &str) -> GraphResult<Vec<u8>>;
    /// Número de parámetros.
    fn parameter_count(&self) -> usize;
    /// El fichero de pesos.
    fn file_path(&self) -> Option<PathBuf>;
    /// Cierra el fichero.
    fn close(&self);
    /// Lee los tensores por adelantado en la caché de páginas (una pista).
    fn prefetch(&self) {}
}

fn array_source(array: TensorArray) -> MatrixSource {
    match array {
        TensorArray::F32(values) => MatrixSource::F32(values),
        other => MatrixSource::F64(other.to_f64()),
    }
}

fn ndjson_tensor<'a>(reader: &'a ModelReader, name: &str) -> GraphResult<&'a ModelTensor> {
    Ok(reader.tensor(name)?)
}

impl TensorStore for ModelReader {
    fn contains(&self, name: &str) -> bool {
        ModelReader::contains(self, name)
    }

    fn names(&self) -> Vec<String> {
        ModelReader::names(self).into_iter().map(str::to_string).collect()
    }

    fn info(&self, name: &str) -> GraphResult<TensorInfo> {
        let tensor = ndjson_tensor(self, name)?;
        Ok(TensorInfo {
            name: tensor.name.clone(),
            shape: tensor.shape.clone(),
            dtype: tensor.dtype.clone(),
            encoding: tensor.encoding.clone(),
        })
    }

    fn values(&self, name: &str) -> GraphResult<Vec<f64>> {
        Ok(ndjson_tensor(self, name)?.values()?)
    }

    fn matrix_source(&self, name: &str) -> GraphResult<MatrixSource> {
        let tensor = ndjson_tensor(self, name)?;
        if tensor.encoding == "base64" && accel::MatrixDtype::from_name(&tensor.dtype).is_some() {
            let chunks = tensor.raw_chunks()?;
            let total = chunks.iter().map(Vec::len).sum();
            let mut data = Vec::with_capacity(total);
            for chunk in chunks {
                data.extend_from_slice(&chunk);
            }
            return Ok(MatrixSource::Parts(vec![MatrixPart::Owned(data)]));
        }
        Ok(array_source(tensor.to_array()?))
    }

    fn row_reads(&self, name: &str) -> bool {
        self.tensor(name).map(ModelTensor::row_reads).unwrap_or(false)
    }

    fn row(&self, name: &str, index: usize) -> GraphResult<Vec<f64>> {
        Ok(ndjson_tensor(self, name)?.row_array(index)?.to_f64())
    }

    fn raw(&self, name: &str) -> GraphResult<Vec<u8>> {
        Ok(ndjson_tensor(self, name)?.raw()?)
    }

    fn parameter_count(&self) -> usize {
        ModelReader::parameter_count(self)
    }

    fn file_path(&self) -> Option<PathBuf> {
        Some(ModelReader::file_path(self).to_path_buf())
    }

    fn close(&self) {
        ModelReader::close(self)
    }
}

/// La matriz de unos tensores apilados por filas (iguales en tipo y ancho).
fn stacked_matrix(store: &dyn TensorStore, names: &[String], rows: usize, cols: usize) -> GraphResult<Matrix> {
    let infos: Vec<TensorInfo> = names.iter().map(|n| store.info(n)).collect::<GraphResult<_>>()?;
    let mut parts = Vec::new();
    let mut f32s = Vec::new();
    let mut f64s = Vec::new();
    let mut kind = None;
    for name in names {
        match store.matrix_source(name)? {
            MatrixSource::Parts(more) => {
                kind.get_or_insert(0);
                parts.extend(more);
            }
            MatrixSource::F32(values) => {
                kind.get_or_insert(1);
                f32s.extend(values);
            }
            MatrixSource::F64(values) => {
                kind.get_or_insert(2);
                f64s.extend(values);
            }
        }
    }
    let dtype = infos[0].dtype.as_str();
    Ok(match kind {
        Some(0) if f32s.is_empty() && f64s.is_empty() => Matrix::from_parts(rows, cols, dtype, parts)?,
        Some(1) if parts.is_empty() && f64s.is_empty() => Matrix::from_f32(rows, cols, &f32s)?,
        Some(2) if parts.is_empty() && f32s.is_empty() => Matrix::from_f64(rows, cols, &f64s)?,
        _ => return value_err("the stacked tensors do not have the same layout"),
    })
}

// ------------------------------------------------------------ RoPE

/// `(cos, sin)` de una posición.
type Angles = Arc<(Vec<f64>, Vec<f64>)>;
/// Las claves y valores de una atención: un vector por cabeza KV.
/// Filas de claves y de valores de una atención, una por cabeza KV.
#[derive(Clone, Debug)]
enum SlotRows {
    /// Exactas, para `reference`.
    F64(Vec<Vec<f64>>, Vec<Vec<f64>>),
    /// La cuarta parte de memoria, para `native`.
    F16(Vec<Vec<Half>>, Vec<Vec<Half>>),
}

impl SlotRows {
    fn new(heads: usize, half: bool) -> SlotRows {
        if half {
            SlotRows::F16(vec![Vec::new(); heads], vec![Vec::new(); heads])
        } else {
            SlotRows::F64(vec![Vec::new(); heads], vec![Vec::new(); heads])
        }
    }

    fn heads(&self) -> usize {
        match self {
            SlotRows::F64(keys, _) => keys.len(),
            SlotRows::F16(keys, _) => keys.len(),
        }
    }

    /// Recorta cada fila a `length` posiciones de las `held` que tiene.
    fn trim(&mut self, length: usize, held: usize, width: Option<usize>) {
        fn cut<T>(rows: &mut [Vec<T>], length: usize, held: usize, width: Option<usize>) {
            for row in rows {
                let width = width.unwrap_or(row.len().checked_div(held).unwrap_or(0));
                row.truncate(length * width);
            }
        }
        match self {
            SlotRows::F64(keys, values) => {
                cut(keys, length, held, width);
                cut(values, length, held, width);
            }
            SlotRows::F16(keys, values) => {
                cut(keys, length, held, width);
                cut(values, length, held, width);
            }
        }
    }
}

/// Ángulos de una configuración de RoPE, guardados por posición.
pub struct Rope {
    inv_freq: Vec<f64>,
    mscale: f64,
    table: Mutex<HashMap<usize, Angles>>,
}

impl Rope {
    fn new(inv_freq: Vec<f64>, mscale: f64) -> Rope {
        Rope {
            inv_freq,
            mscale,
            table: Mutex::new(HashMap::new()),
        }
    }

    /// `(cos, sin)` de cada par en `position`, por `mscale`.
    pub fn angles(&self, position: usize) -> Arc<(Vec<f64>, Vec<f64>)> {
        let mut table = self.table.lock().unwrap_or_else(|p| p.into_inner());
        table
            .entry(position)
            .or_insert_with(|| {
                let m = self.mscale;
                let p = position as f64;
                Arc::new((
                    self.inv_freq.iter().map(|inv| (p * inv).cos() * m).collect(),
                    self.inv_freq.iter().map(|inv| (p * inv).sin() * m).collect(),
                ))
            })
            .clone()
    }
}

fn py_max2(a: f64, b: f64) -> f64 {
    if b > a {
        b
    } else {
        a
    }
}

fn py_min2(a: f64, b: f64) -> f64 {
    if b < a {
        b
    } else {
        a
    }
}

fn yarn_corr_dim(rotary_dim: usize, original: f64, rotations: f64, theta: f64) -> f64 {
    rotary_dim as f64 * (original / (rotations * 2.0 * std::f64::consts::PI)).ln() / (2.0 * theta.ln())
}

fn number(value: Option<&Json>, where_: &str, key: &str, positive: bool) -> GraphResult<f64> {
    let parsed = value.and_then(number_of).filter(|v| v.is_finite());
    let Some(value) = parsed else {
        return format_err(format!("{where_}: {key} must be a number"));
    };
    if positive && value <= 0.0 {
        return format_err(format!("{where_}: {key} must be positive"));
    }
    Ok(value)
}

fn flag(value: &Json, where_: &str, key: &str) -> GraphResult<bool> {
    match value {
        Json::Bool(b) => Ok(*b),
        _ => format_err(format!("{where_}: {key} must be true or false")),
    }
}

fn integer(value: Option<&Json>, where_: &str, key: &str) -> GraphResult<usize> {
    match value {
        Some(Json::Int(n)) if *n >= 1 => Ok(*n as usize),
        _ => format_err(format!("{where_}: {key} must be a positive integer")),
    }
}

/// `(inv_freq, mscale)` de una operación `rope` (`rope_yarn` de llama.cpp para YaRN).
fn rope_frequencies(
    theta: f64,
    rotary_dim: usize,
    scaling: &Json,
    freq_factors: Option<&[f64]>,
    where_: &str,
) -> GraphResult<(Vec<f64>, f64)> {
    let half = rotary_dim / 2;
    let mut inv: Vec<f64> = (0..half)
        .map(|index| theta.powf(-2.0 * index as f64 / rotary_dim as f64))
        .collect();
    if let Some(factors) = freq_factors {
        inv = inv.iter().zip(factors).map(|(v, s)| v / s).collect();
    }
    let mut mscale = 1.0;
    if matches!(scaling, Json::Null) {
        return Ok((inv, mscale));
    }
    let kind = scaling.get("type").and_then(Json::as_str);
    if !matches!(scaling, Json::Object(_)) || !matches!(kind, Some("linear") | Some("yarn")) {
        return format_err(format!(
            "{where_}: scaling must be null or a 'linear' or 'yarn' scaling"
        ));
    }
    let yarn = kind == Some("yarn");
    let allowed: &[&str] = if yarn {
        &[
            "type",
            "factor",
            "original_context",
            "beta_fast",
            "beta_slow",
            "ext_factor",
            "attn_factor",
        ]
    } else {
        &["type", "factor"]
    };
    check_keys(scaling, allowed, &format!("{where_} scaling"))?;
    let factor = number(scaling.get("factor"), where_, "scaling.factor", true)?;
    if !yarn {
        return Ok((inv.iter().map(|v| v / factor).collect(), mscale));
    }
    let original = integer(scaling.get("original_context"), where_, "scaling.original_context")? as f64;
    let or_default = |key: &str, default: f64| scaling.get(key).cloned().unwrap_or(Json::Float(default));
    let beta_fast = number(Some(&or_default("beta_fast", 32.0)), where_, "scaling.beta_fast", true)?;
    let beta_slow = number(Some(&or_default("beta_slow", 1.0)), where_, "scaling.beta_slow", true)?;
    let ext_factor = number(
        Some(&or_default("ext_factor", 1.0)),
        where_,
        "scaling.ext_factor",
        false,
    )?;
    mscale = number(
        Some(&or_default("attn_factor", 1.0)),
        where_,
        "scaling.attn_factor",
        true,
    )?;
    let freq_scale = 1.0 / factor;
    let low = py_max2(0.0, yarn_corr_dim(rotary_dim, original, beta_fast, theta).floor());
    let high = py_min2(
        rotary_dim as f64 - 1.0,
        yarn_corr_dim(rotary_dim, original, beta_slow, theta).ceil(),
    );
    let result = inv
        .iter()
        .enumerate()
        .map(|(index, &extrapolated)| {
            let ramp = 1.0 - py_min2(1.0, py_max2(0.0, (index as f64 - low) / py_max2(0.001, high - low)));
            let mix = ramp * ext_factor;
            extrapolated * freq_scale * (1.0 - mix) + extrapolated * mix
        })
        .collect();
    if ext_factor != 0.0 {
        mscale *= 1.0 + 0.1 * factor.ln();
    }
    Ok((result, mscale))
}

// ------------------------------------------------------------ caché KV

static NEXT_OWNER: AtomicU64 = AtomicU64::new(1);

/// La caché de claves y valores de una secuencia: créala con
/// [`GraphModel::new_cache`].
///
/// `length` cuenta las posiciones guardadas y `tokens` sus ids. Una llamada
/// cuyo prompt empieza por los mismos ids reutiliza esas posiciones
/// ([`common_prefix`](Self::common_prefix), [`truncate`](Self::truncate)).
/// Una caché es de una secuencia (una conversación). La de `reference`
/// guarda `f64`; las demás, `f16`. Se puede guardar en un fichero:
/// [`GraphModel::save_cache`].
#[derive(Clone, Debug, Default)]
pub struct GraphCache {
    slots: Vec<SlotRows>,
    head_dims: Option<Vec<usize>>,
    /// Posiciones guardadas.
    pub length: usize,
    /// Ids de esas posiciones.
    pub tokens: Vec<u32>,
    owner: Option<u64>,
}

impl GraphCache {
    /// Una caché vacía con `slots[i]` cabezas KV en la atención `i`.
    pub fn new(slots: &[usize], head_dims: Option<&[usize]>) -> GraphResult<GraphCache> {
        if let Some(dims) = head_dims {
            if dims.len() != slots.len() {
                return value_err("head_dims needs one value per slot");
            }
        }
        Ok(GraphCache {
            slots: slots.iter().map(|&heads| SlotRows::new(heads, false)).collect(),
            head_dims: head_dims.map(<[usize]>::to_vec),
            length: 0,
            tokens: Vec::new(),
            owner: None,
        })
    }

    /// Cuántos ids iniciales de `token_ids` coinciden con los guardados.
    pub fn common_prefix(&self, token_ids: &[u32]) -> usize {
        self.tokens.iter().zip(token_ids).take_while(|(a, b)| a == b).count()
    }

    /// Deja solo las primeras `length` posiciones.
    pub fn truncate(&mut self, length: usize) -> GraphResult<()> {
        if length > self.length {
            return value_err(format!("length must be an integer from 0 to {}", self.length));
        }
        self.trim(length, None);
        Ok(())
    }

    fn trim(&mut self, length: usize, head_dims: Option<&[usize]>) {
        let dims = self.head_dims.clone().or_else(|| head_dims.map(<[usize]>::to_vec));
        let held = self.length;
        for (index, rows) in self.slots.iter_mut().enumerate() {
            rows.trim(length, held, dims.as_ref().map(|dims| dims[index]));
        }
        self.tokens.truncate(length);
        self.length = length;
    }

    /// Una copia de las primeras `length` posiciones.
    fn fork(&self, length: usize) -> GraphCache {
        fn part<T: Copy>(rows: &[Vec<T>], length: usize, held: usize) -> Vec<Vec<T>> {
            let size = |row: &Vec<T>| row.len() / held.max(1) * length;
            rows.iter().map(|row| row[..size(row)].to_vec()).collect()
        }
        let (length, held) = (length.min(self.length), self.length);
        let copy = |rows: &SlotRows| match rows {
            SlotRows::F64(k, v) => SlotRows::F64(part(k, length, held), part(v, length, held)),
            SlotRows::F16(k, v) => SlotRows::F16(part(k, length, held), part(v, length, held)),
        };
        GraphCache {
            slots: self.slots.iter().map(copy).collect(),
            head_dims: self.head_dims.clone(),
            length,
            tokens: self.tokens[..length].to_vec(),
            owner: self.owner,
        }
    }

    fn layout(&self) -> (Vec<usize>, Option<&Vec<usize>>) {
        (
            self.slots.iter().map(SlotRows::heads).collect(),
            self.head_dims.as_ref(),
        )
    }
}

// ------------------------------------------------------------ operaciones

type Slot = usize;
type Vector = Arc<Vec<f64>>;

struct Moe {
    src: Slot,
    out: Slot,
    width: usize,
    count: usize,
    top_k: usize,
    softmax_gating: bool,
    silu: bool,
    norm_topk: bool,
    scale: f64,
    router: Arc<Matrix>,
    router_bias: Option<Vector>,
    experts: Vec<[Arc<Matrix>; 3]>,
    shared: Option<[Arc<Matrix>; 3]>,
    shared_inp: Option<Vector>,
}

enum Op {
    RmsNorm {
        src: Slot,
        out: Slot,
        weight: Vector,
        eps: f64,
    },
    HeadRmsNorm {
        src: Slot,
        out: Slot,
        weight: Vector,
        eps: f64,
        head_dim: usize,
    },
    LayerNorm {
        src: Slot,
        out: Slot,
        weight: Vector,
        bias: Option<Vector>,
        eps: f64,
    },
    Linear {
        src: Slot,
        out: Slot,
        matrix: Arc<Matrix>,
        bias: Option<Vector>,
    },
    Fused {
        src: Slot,
        matrix: Arc<Matrix>,
        bias: Option<Vector>,
        bounds: Vec<(Slot, usize, usize)>,
    },
    Add {
        a: Slot,
        b: Slot,
        out: Slot,
    },
    Mul {
        a: Slot,
        b: Slot,
        out: Slot,
    },
    Swiglu {
        a: Slot,
        b: Slot,
        out: Slot,
    },
    Unary {
        src: Slot,
        out: Slot,
        kind: Unary,
    },
    Split {
        src: Slot,
        bounds: Vec<(Slot, usize, usize)>,
    },
    Rope {
        src: Slot,
        out: Slot,
        rope: Arc<Rope>,
        head_dim: usize,
        half: usize,
        interleaved: bool,
    },
    Attention {
        q: Slot,
        k: Slot,
        v: Slot,
        out: Slot,
        heads: usize,
        kv_heads: usize,
        head_dim: usize,
        scale: f64,
        window: Option<usize>,
        softcap: Option<f64>,
        slot: usize,
    },
    Moe(Box<Moe>),
}

#[derive(Clone, Copy)]
enum Unary {
    Silu,
    Gelu,
    GeluTanh,
    Relu,
    Scale(f64),
    Softcap(f64),
}

extern "C" {
    fn erf(x: f64) -> f64;
}

/// `erf` de la libm del sistema.
pub fn py_erf(x: f64) -> f64 {
    // SAFETY: función pura de la libm.
    unsafe { erf(x) }
}

fn sqrt_2_over_pi() -> f64 {
    (2.0 / std::f64::consts::PI).sqrt()
}

fn inv_sqrt_2() -> f64 {
    1.0 / 2f64.sqrt()
}

fn gelu_value(value: f64) -> f64 {
    0.5 * value * (1.0 + py_erf(value * inv_sqrt_2()))
}

fn sigmoid(value: f64) -> f64 {
    if value >= 0.0 {
        1.0 / (1.0 + (-value).exp())
    } else {
        let exp = value.exp();
        exp / (1.0 + exp)
    }
}

impl Unary {
    fn apply(self, x: &[f64]) -> Vec<f64> {
        match self {
            Unary::Silu => accel::silu(x),
            Unary::Gelu => x.iter().map(|&v| gelu_value(v)).collect(),
            Unary::GeluTanh => {
                let c = sqrt_2_over_pi();
                x.iter()
                    .map(|&v| 0.5 * v * (1.0 + (c * (v + 0.044715 * v * v * v)).tanh()))
                    .collect()
            }
            Unary::Relu => x.iter().map(|&v| if v > 0.0 { v } else { 0.0 }).collect(),
            Unary::Scale(factor) => accel::scale(x, factor),
            Unary::Softcap(cap) => x.iter().map(|v| (v / cap).tanh() * cap).collect(),
        }
    }
}

/// Los tokens que una secuencia pasa en un lote, tras los de su caché.
struct Turn<'a> {
    ids: &'a [u32],
    cache: &'a mut GraphCache,
    want_logits: bool,
}

impl Op {
    fn batched(&self) -> bool {
        matches!(self, Op::Linear { .. } | Op::Fused { .. } | Op::Attention { .. })
    }

    /// Las operaciones que no tocan la caché: con entornos distintos se pueden
    /// ejecutar a la vez.
    fn run_local(&self, env: &mut [Vec<f64>], position: usize, accel: &Accel) -> GraphResult<()> {
        match self {
            Op::RmsNorm { src, out, weight, eps } => env[*out] = accel::rms_norm(&env[*src], weight, *eps),
            Op::HeadRmsNorm {
                src,
                out,
                weight,
                eps,
                head_dim,
            } => env[*out] = accel::head_rms_norm(&env[*src], weight, *eps, *head_dim),
            Op::LayerNorm {
                src,
                out,
                weight,
                bias,
                eps,
            } => {
                let x = &env[*src];
                let size = x.len() as f64;
                let mean = py_sum(x.iter().copied()) / size;
                let centered: Vec<f64> = x.iter().map(|v| v - mean).collect();
                let inverse = 1.0 / (py_sum(centered.iter().map(|v| v * v)) / size + eps).sqrt();
                let mut result: Vec<f64> = centered
                    .iter()
                    .zip(weight.iter())
                    .map(|(v, w)| v * inverse * w)
                    .collect();
                if let Some(bias) = bias {
                    result = accel::add(&result, bias);
                }
                env[*out] = result;
            }
            Op::Linear { src, out, matrix, bias } => {
                env[*out] = accel.matvec(matrix, &env[*src], bias.as_deref().map(Vec::as_slice))?;
            }
            Op::Fused {
                src,
                matrix,
                bias,
                bounds,
            } => {
                let result = accel.matvec(matrix, &env[*src], bias.as_deref().map(Vec::as_slice))?;
                for (out, begin, end) in bounds {
                    env[*out] = result[*begin..*end].to_vec();
                }
            }
            Op::Add { a, b, out } => env[*out] = accel::add(&env[*a], &env[*b]),
            Op::Mul { a, b, out } => env[*out] = accel::mul(&env[*a], &env[*b]),
            Op::Swiglu { a, b, out } => env[*out] = accel.swiglu(&env[*a], &env[*b]),
            Op::Unary { src, out, kind } => env[*out] = kind.apply(&env[*src]),
            Op::Split { src, bounds } => {
                let x = env[*src].clone();
                for (out, begin, end) in bounds {
                    env[*out] = x[*begin..*end].to_vec();
                }
            }
            Op::Rope {
                src,
                out,
                rope,
                head_dim,
                half,
                interleaved,
            } => {
                let angles = rope.angles(position);
                env[*out] = accel::rope(&env[*src], &angles.0, &angles.1, *head_dim, *half, *interleaved);
            }
            Op::Attention { .. } => return value_err("the attention needs the cache"),
            Op::Moe(moe) => env[moe.out] = moe.run(&env[moe.src], accel)?,
        }
        Ok(())
    }

    fn run_batch(
        &self,
        envs: &mut [Vec<Vec<f64>>],
        positions: &[usize],
        turns: &mut [Turn<'_>],
        accel: &Accel,
    ) -> GraphResult<()> {
        match self {
            Op::Linear { src, out, matrix, bias } => {
                let inputs: Vec<&[f64]> = envs.iter().map(|env| env[*src].as_slice()).collect();
                let results = accel.matmul(matrix, &inputs, bias.as_deref().map(Vec::as_slice))?;
                for (env, result) in envs.iter_mut().zip(results) {
                    env[*out] = result;
                }
            }
            Op::Fused {
                src,
                matrix,
                bias,
                bounds,
            } => {
                let inputs: Vec<&[f64]> = envs.iter().map(|env| env[*src].as_slice()).collect();
                let results = accel.matmul(matrix, &inputs, bias.as_deref().map(Vec::as_slice))?;
                for (env, result) in envs.iter_mut().zip(results) {
                    for (slot, begin, end) in bounds {
                        env[*slot] = result[*begin..*end].to_vec();
                    }
                }
            }
            Op::Attention {
                q,
                k,
                v,
                out,
                heads,
                kv_heads,
                head_dim,
                scale,
                window,
                softcap,
                slot,
            } => {
                let mut from = 0;
                // Cada secuencia, con su caché.
                for turn in turns {
                    let to = from + turn.ids.len();
                    let (envs, positions) = (&mut envs[from..to], &positions[from..to]);
                    from = to;
                    let inputs = |slot: usize| -> Vec<&[f64]> { envs.iter().map(|env| env[slot].as_slice()).collect() };
                    let (qs, ks, vs) = (inputs(*q), inputs(*k), inputs(*v));
                    let starts: Vec<usize> = positions
                        .iter()
                        .map(|&p| window.map_or(0, |w| (p + 1).saturating_sub(w)))
                        .collect();
                    let lengths: Vec<usize> = positions.iter().map(|p| p + 1).collect();
                    macro_rules! attend {
                        ($keys:expr, $values:expr) => {{
                            accel.append_rows($keys, $values, &ks, &vs, *kv_heads, *head_dim)?;
                            accel.attend_batch_rows(
                                &qs, $keys, $values, *heads, *kv_heads, *head_dim, &starts, &lengths, *scale, *softcap,
                            )?
                        }};
                    }
                    let results = match &mut turn.cache.slots[*slot] {
                        SlotRows::F64(keys, values) => attend!(keys, values),
                        SlotRows::F16(keys, values) => attend!(keys, values),
                    };
                    for (env, result) in envs.iter_mut().zip(results) {
                        env[*out] = result;
                    }
                }
            }
            _ => {
                for (env, &position) in envs.iter_mut().zip(positions) {
                    self.run_local(env, position, accel)?;
                }
            }
        }
        Ok(())
    }
}

/// Ejecuta `ops`, que no tocan la caché, para cada token de un lote. Cada token
/// tiene su entorno, así que se reparten entre los hilos con el mismo resultado.
fn run_group(ops: &[Op], envs: &mut [Vec<Vec<f64>>], positions: &[usize], accel: &Accel) -> GraphResult<()> {
    let mut items: Vec<_> = envs.iter_mut().map(|env| (env, Ok(()))).collect();
    accel.for_each(&mut items, |i, (env, result)| {
        *result = ops.iter().try_for_each(|op| op.run_local(env, positions[i], accel));
    });
    items.into_iter().try_for_each(|(_, result)| result)
}

/// Ejecuta `ops` para un lote de tokens: las que se reparten por filas, una vez
/// para todos, y las demás, cada token en un hilo.
fn run_ops(
    ops: &[Op],
    envs: &mut [Vec<Vec<f64>>],
    positions: &[usize],
    turns: &mut [Turn<'_>],
    accel: &Accel,
) -> GraphResult<()> {
    let mut rest = ops;
    while let Some((op, tail)) = rest.split_first() {
        if op.batched() {
            op.run_batch(envs, positions, turns, accel)?;
            rest = tail;
        } else {
            let count = rest.iter().take_while(|op| !op.batched()).count();
            let (group, tail) = rest.split_at(count);
            run_group(group, envs, positions, accel)?;
            rest = tail;
        }
    }
    Ok(())
}

impl Moe {
    fn expert_out(&self, matrices: &[Arc<Matrix>; 3], x: &[f64], accel: &Accel) -> GraphResult<Vec<f64>> {
        let gate = accel.matvec(&matrices[0], x, None)?;
        let up = accel.matvec(&matrices[1], x, None)?;
        let gated = if self.silu {
            accel.swiglu(&gate, &up)
        } else {
            gate.iter().zip(&up).map(|(&a, b)| gelu_value(a) * b).collect()
        };
        Ok(accel.matvec(&matrices[2], &gated, None)?)
    }

    fn run(&self, x: &[f64], accel: &Accel) -> GraphResult<Vec<f64>> {
        let logits = accel.matvec(&self.router, x, None)?;
        let probs = if self.softmax_gating {
            accel::softmax(&logits)
        } else {
            logits.iter().map(|&v| sigmoid(v)).collect()
        };
        let choice = match &self.router_bias {
            Some(bias) => accel::add(&probs, bias),
            None => probs.clone(),
        };
        let mut order: Vec<usize> = (0..self.count).collect();
        // sorted(..., reverse=True) es estable: los empates conservan el orden.
        order.sort_by(|&a, &b| choice[b].partial_cmp(&choice[a]).unwrap_or(std::cmp::Ordering::Equal));
        let chosen = &order[..self.top_k];
        let mut weights: Vec<f64> = chosen.iter().map(|&i| probs[i]).collect();
        if self.norm_topk {
            let total = py_sum(weights.iter().copied());
            if total > 0.0 {
                weights = weights.iter().map(|w| w / total).collect();
            }
        }
        let mut result = vec![0.0f64; self.width];
        for (&index, weight) in chosen.iter().zip(&weights) {
            let factor = weight * self.scale;
            let values = self.expert_out(&self.experts[index], x, accel)?;
            for (acc, value) in result.iter_mut().zip(values) {
                *acc += factor * value;
            }
        }
        if let Some(shared) = &self.shared {
            let mut values = self.expert_out(shared, x, accel)?;
            if let Some(inp) = &self.shared_inp {
                let gate = sigmoid(py_sum(inp.iter().zip(x).map(|(a, b)| a * b)));
                values = values.iter().map(|v| v * gate).collect();
            }
            result = accel::add(&result, &values);
        }
        Ok(result)
    }
}

// ------------------------------------------------------------ compilador

fn attr<'a>(op: &'a Json, key: &str, where_: &str) -> GraphResult<&'a Json> {
    op.get(key)
        .ok_or_else(|| GraphError::Format(format!("{where_}: missing attribute {}", py_repr(key))))
}

fn attr_or(op: &Json, key: &str, default: Json) -> Json {
    op.get(key).cloned().unwrap_or(default)
}

fn op_keys(op: &Json) -> Vec<&str> {
    match op {
        Json::Object(fields) => fields.iter().map(|(k, _)| k.as_str()).collect(),
        _ => Vec::new(),
    }
}

fn unknown_attributes(op: &Json, kind: &str) -> Vec<String> {
    let allowed = op_attributes(kind);
    let mut unknown: Vec<String> = op_keys(op)
        .into_iter()
        .filter(|k| !COMMON_KEYS.contains(k) && !allowed.contains(k))
        .map(str::to_string)
        .collect();
    unknown.sort();
    unknown
}

/// Cuántas veces nombra el grafo cada tensor (`{i}` y `{e}` expandidos);
/// solo sirve para no fusionar tensores compartidos.
fn tensor_uses(graph: &Json, embed_name: &str) -> HashMap<String, usize> {
    let mut uses = HashMap::new();
    uses.insert(embed_name.to_string(), 1);
    let scan = |ops: Option<&Json>, block: Option<usize>, uses: &mut HashMap<String, usize>| {
        let Some(Json::Array(ops)) = ops else {
            return;
        };
        for op in ops {
            if !matches!(op, Json::Object(_)) {
                continue;
            }
            if let (Some(block), Some(Json::Array(layers))) = (block, op.get("layers")) {
                if !layers.iter().any(|l| l.as_i64() == Some(block as i64)) {
                    continue;
                }
            }
            let mut names: Vec<String> = OP_TENSOR_KEYS
                .iter()
                .filter_map(|key| op.get(key).and_then(Json::as_str).map(str::to_string))
                .collect();
            if op.get("op").and_then(Json::as_str) == Some("moe") {
                if let Some(Json::Int(experts)) = op.get("experts") {
                    if *experts > 0 && *experts <= MAX_EXPERTS {
                        for key in MOE_EXPERT_KEYS {
                            if let Some(template) = op.get(key).and_then(Json::as_str) {
                                for expert in 0..*experts {
                                    names.push(template.replace("{e}", &expert.to_string()));
                                }
                            }
                        }
                    }
                }
            }
            for name in names {
                let name = match block {
                    Some(b) => name.replace("{i}", &b.to_string()),
                    None => name,
                };
                *uses.entry(name).or_insert(0) += 1;
            }
        }
    };
    if let Some(Json::Int(count)) = graph.get("blocks").and_then(|b| b.get("count")) {
        for block in 0..(*count).max(0) as usize {
            scan(graph.get("blocks").and_then(|b| b.get("ops")), Some(block), &mut uses);
        }
    }
    if let Some(head) = graph.get("head") {
        scan(head.get("ops"), None, &mut uses);
    }
    uses
}

struct Compiler<'a> {
    store: &'a dyn TensorStore,
    count_mapped: bool,
    matrices: HashMap<String, Arc<Matrix>>,
    vectors: HashMap<String, Vector>,
    mapped_bytes: usize,
    attention_heads: Vec<usize>,
    attention_dims: Vec<usize>,
    ropes: HashMap<String, Arc<Rope>>,
    uses: Option<HashMap<String, usize>>,
    fused_linears: usize,
    slots: HashMap<String, Slot>,
}

type Sizes = HashMap<String, usize>;

impl<'a> Compiler<'a> {
    fn new(store: &'a dyn TensorStore, count_mapped: bool) -> Compiler<'a> {
        let mut slots = HashMap::new();
        slots.insert("x".to_string(), 0);
        Compiler {
            store,
            count_mapped,
            matrices: HashMap::new(),
            vectors: HashMap::new(),
            mapped_bytes: 0,
            attention_heads: Vec::new(),
            attention_dims: Vec::new(),
            ropes: HashMap::new(),
            uses: None,
            fused_linears: 0,
            slots,
        }
    }

    fn slot(&mut self, name: &str) -> Slot {
        let next = self.slots.len();
        *self.slots.entry(name.to_string()).or_insert(next)
    }

    fn info(&self, name: &str, where_: &str) -> GraphResult<TensorInfo> {
        if name.is_empty() {
            return format_err(format!("{where_}: tensor names must be non-empty strings"));
        }
        if !self.store.contains(name) {
            return format_err(format!(
                "{where_}: tensor {} is missing from the weights",
                py_repr(name)
            ));
        }
        self.store.info(name)
    }

    fn matrix_shape(&self, name: &str, where_: &str) -> GraphResult<(usize, usize)> {
        let info = self.info(name, where_)?;
        if info.shape.len() != 2 {
            return format_err(format!(
                "{where_}: tensor {} has shape {}, expected 2-D",
                py_repr(name),
                py_list(&info.shape)
            ));
        }
        Ok((info.shape[0], info.shape[1]))
    }

    fn prepare(&mut self, names: &[String], rows: usize, cols: usize) -> GraphResult<Arc<Matrix>> {
        let matrix = stacked_matrix(self.store, names, rows, cols)?;
        // Los productos del núcleo de referencia no leen el fichero en su sitio.
        if self.count_mapped {
            self.mapped_bytes += matrix.mapped_bytes;
        }
        Ok(Arc::new(matrix))
    }

    fn matrix(&mut self, name: &str, where_: &str) -> GraphResult<Arc<Matrix>> {
        if let Some(matrix) = self.matrices.get(name) {
            return Ok(matrix.clone());
        }
        let (rows, cols) = self.matrix_shape(name, where_)?;
        let matrix = self.prepare(&[name.to_string()], rows, cols)?;
        self.matrices.insert(name.to_string(), matrix.clone());
        Ok(matrix)
    }

    fn vector(&mut self, name: &str, where_: &str, size: usize) -> GraphResult<Vector> {
        if let Some(values) = self.vectors.get(name) {
            return Ok(values.clone());
        }
        let info = self.info(name, where_)?;
        if info.shape != [size] {
            return format_err(format!(
                "{where_}: tensor {} has shape {}, expected [{size}]",
                py_repr(name),
                py_list(&info.shape)
            ));
        }
        let values = Arc::new(self.store.values(name)?);
        self.vectors.insert(name.to_string(), values.clone());
        Ok(values)
    }

    fn tensor_name(
        op: &Json,
        key: &str,
        where_: &str,
        block: Option<usize>,
        required: bool,
    ) -> GraphResult<Option<String>> {
        let value = match op.get(key) {
            Some(value) => value,
            None if required => return format_err(format!("{where_}: missing attribute {}", py_repr(key))),
            None => return Ok(None),
        };
        match value {
            Json::Null => Ok(None),
            Json::Str(name) if !name.is_empty() => Ok(Some(match block {
                Some(b) => name.replace("{i}", &b.to_string()),
                None => name.clone(),
            })),
            _ => format_err(format!("{where_}: {key} must be a tensor name")),
        }
    }

    fn required_name(op: &Json, key: &str, where_: &str, block: Option<usize>) -> GraphResult<String> {
        // Un `null` obligatorio llega a `_Weights.tensor`, que lo rechaza así.
        Compiler::tensor_name(op, key, where_, block, true)?
            .ok_or_else(|| GraphError::Format(format!("{where_}: tensor names must be non-empty strings")))
    }

    fn inputs(op: &Json, where_: &str, sizes: &Sizes, count: usize) -> GraphResult<Vec<String>> {
        let names: Option<Vec<String>> = match op.get("in") {
            Some(Json::Array(items)) if items.len() == count => items
                .iter()
                .map(|v| v.as_str().filter(|s| !s.is_empty()).map(str::to_string))
                .collect(),
            _ => None,
        };
        let Some(names) = names else {
            return format_err(format!("{where_}: 'in' must list {count} value name(s)"));
        };
        for name in &names {
            if !sizes.contains_key(name) {
                return format_err(format!(
                    "{where_}: value {} is used before it is defined",
                    py_repr(name)
                ));
            }
        }
        Ok(names)
    }

    fn output(op: &Json, where_: &str) -> GraphResult<String> {
        match op.get("out") {
            Some(Json::Str(name)) if !name.is_empty() => Ok(name.clone()),
            _ => format_err(format!("{where_}: 'out' must be a value name")),
        }
    }

    fn compile_ops(
        &mut self,
        ops: Option<&Json>,
        sizes: &mut Sizes,
        location: &str,
        block: Option<usize>,
    ) -> GraphResult<Vec<Op>> {
        let Some(Json::Array(ops)) = ops else {
            return format_err(format!("{location}.ops must be a list"));
        };
        let mut compiled = Vec::new();
        let mut fused = HashSet::new();
        for (index, op) in ops.iter().enumerate() {
            if fused.contains(&index) {
                continue;
            }
            let mut where_ = format!("{location}.ops[{index}]");
            if let Some(b) = block {
                where_ += &format!(" (block {b})");
            }
            if !matches!(op, Json::Object(_)) {
                return format_err(format!("{where_}: each op must be an object"));
            }
            let kind = match op.get("op") {
                Some(Json::Str(k)) if GRAPH_OPS.contains(&k.as_str()) => k.clone(),
                other => {
                    return format_err(format!(
                        "{where_}: unknown op {}; version {GRAPH_FORMAT_VERSION} supports {}",
                        other.map_or("None".to_string(), Json::py_repr),
                        GRAPH_OPS.join(", ")
                    ))
                }
            };
            let unknown = unknown_attributes(op, &kind);
            if !unknown.is_empty() {
                return format_err(format!("{where_} {kind}: unknown attribute(s) {}", unknown.join(", ")));
            }
            if let Some(layers) = op.get("layers") {
                let Some(block) = block else {
                    return format_err(format!("{where_} {kind}: 'layers' is only valid in blocks"));
                };
                let valid = matches!(layers, Json::Array(items)
                    if items.iter().all(|l| matches!(l, Json::Int(n) if *n >= 0)));
                if !valid {
                    return format_err(format!("{where_} {kind}: 'layers' must list block numbers"));
                }
                if !layers
                    .as_array()
                    .unwrap()
                    .iter()
                    .any(|l| l.as_i64() == Some(block as i64))
                {
                    continue;
                }
            }
            if kind == "linear" {
                if let Some(group) = self.linear_group(ops, index, sizes, block)? {
                    compiled.push(self.fused_linear(&group, sizes, block)?);
                    fused.extend(group[1..].iter().map(|(i, _)| *i));
                    continue;
                }
            }
            let mut run = self.build(&kind, op, &format!("{where_} {kind}"), sizes, block)?;
            if let Some(swiglu) = self.swiglu(ops, index, sizes, location, block)? {
                run = swiglu;
                fused.insert(index + 1);
            }
            compiled.push(run);
        }
        Ok(compiled)
    }

    fn linear_group<'j>(
        &self,
        ops: &'j [Json],
        index: usize,
        sizes: &Sizes,
        block: Option<usize>,
    ) -> GraphResult<Option<Vec<(usize, &'j Json)>>> {
        let Some(uses) = &self.uses else {
            return Ok(None);
        };
        let first = &ops[index];
        let source = match first.get("in") {
            Some(Json::Array(items)) if items.len() == 1 => match items[0].as_str() {
                Some(s) if sizes.contains_key(s) => s.to_string(),
                _ => return Ok(None),
            },
            _ => return Ok(None),
        };
        let expand = |name: &str| match block {
            Some(b) => name.replace("{i}", &b.to_string()),
            None => name.to_string(),
        };
        let mut group = Vec::new();
        let mut outs = HashSet::new();
        let mut signature: Option<(String, String, usize, bool)> = None;
        for (position, op) in ops.iter().enumerate().skip(index) {
            if !matches!(op, Json::Object(_))
                || op.get("op").and_then(Json::as_str) != Some("linear")
                || op.get("in") != first.get("in")
                || op.get("layers") != first.get("layers")
                || !unknown_attributes(op, "linear").is_empty()
            {
                break;
            }
            let out = op.get("out").and_then(Json::as_str).filter(|s| !s.is_empty());
            let weight = op.get("weight").and_then(Json::as_str).filter(|s| !s.is_empty());
            let bias = op.get("bias");
            let bias_ok =
                matches!(bias, None | Some(Json::Null)) || bias.and_then(Json::as_str).is_some_and(|s| !s.is_empty());
            let (Some(out), Some(weight)) = (out, weight) else {
                break;
            };
            if outs.contains(out) || !bias_ok {
                break;
            }
            let weight = expand(weight);
            let bias = bias.and_then(Json::as_str).map(expand);
            if !self.store.contains(&weight)
                || uses.get(&weight) != Some(&1)
                || bias
                    .as_ref()
                    .is_some_and(|b| !self.store.contains(b) || uses.get(b) != Some(&1))
            {
                break;
            }
            let info = self.store.info(&weight)?;
            if info.shape.len() != 2 || info.shape[1] != sizes[&source] {
                break;
            }
            if let Some(bias) = &bias {
                if self.store.info(bias)?.shape != [info.shape[0]] {
                    break;
                }
            }
            let this = (info.dtype.clone(), info.encoding.clone(), info.shape[1], bias.is_none());
            match &signature {
                None => signature = Some(this),
                Some(kind) if *kind != this => break,
                _ => {}
            }
            group.push((position, op));
            outs.insert(out.to_string());
            if out == source {
                break;
            }
        }
        Ok((group.len() > 1).then_some(group))
    }

    fn fused_linear(&mut self, group: &[(usize, &Json)], sizes: &mut Sizes, block: Option<usize>) -> GraphResult<Op> {
        let source = group[0].1.get("in").unwrap().as_array().unwrap()[0]
            .as_str()
            .unwrap()
            .to_string();
        let mut names = Vec::new();
        let mut shapes = Vec::new();
        let mut biases = Vec::new();
        let mut outs = Vec::new();
        for (_, op) in group {
            let name = Compiler::required_name(op, "weight", "fused linear", block)?;
            let (rows, cols) = self.matrix_shape(&name, "fused linear")?;
            if let Some(bias) = Compiler::tensor_name(op, "bias", "fused linear", block, false)? {
                biases.extend(self.vector(&bias, "fused linear", rows)?.iter().copied());
            }
            names.push(name);
            shapes.push((rows, cols));
            outs.push(op.get("out").unwrap().as_str().unwrap().to_string());
        }
        let rows: usize = shapes.iter().map(|s| s.0).sum();
        let matrix = self.prepare(&names, rows, shapes[0].1)?;
        let mut bounds = Vec::new();
        let mut start = 0;
        for (out, (count, _)) in outs.iter().zip(&shapes) {
            bounds.push((self.slot(out), start, start + count));
            sizes.insert(out.clone(), *count);
            start += count;
        }
        self.fused_linears += 1;
        Ok(Op::Fused {
            src: self.slot(&source),
            matrix,
            bias: (!biases.is_empty()).then(|| Arc::new(biases)),
            bounds,
        })
    }

    fn swiglu(
        &mut self,
        ops: &[Json],
        index: usize,
        sizes: &mut Sizes,
        location: &str,
        block: Option<usize>,
    ) -> GraphResult<Option<Op>> {
        if index + 1 >= ops.len() {
            return Ok(None);
        }
        let (first, second) = (&ops[index], &ops[index + 1]);
        if !matches!(second, Json::Object(_))
            || first.get("op").and_then(Json::as_str) != Some("silu")
            || second.get("op").and_then(Json::as_str) != Some("mul")
            || first.get("layers").is_some()
            || second.get("layers").is_some()
        {
            return Ok(None);
        }
        let temp = first.get("out").and_then(Json::as_str).unwrap_or_default().to_string();
        let source = first.get("in").unwrap().as_array().unwrap()[0]
            .as_str()
            .unwrap()
            .to_string();
        let names: Vec<&str> = match second.get("in") {
            Some(Json::Array(items)) if items.len() == 2 => items.iter().map(|v| v.as_str().unwrap_or("")).collect(),
            _ => return Ok(None),
        };
        if names.iter().filter(|n| **n == temp).count() != 1 {
            return Ok(None);
        }
        let other = if names[0] == temp { names[1] } else { names[0] }.to_string();
        let out = second.get("out");
        let reads_temp = ops[index + 2..].iter().any(|later| {
            matches!(later.get("in"), Some(Json::Array(items)) if items.iter().any(|n| n.as_str() == Some(&temp)))
        });
        if temp == "x" || temp == "logits" || (out.and_then(Json::as_str) != Some(&temp) && reads_temp) {
            return Ok(None);
        }
        if !unknown_attributes(second, "mul").is_empty() {
            return Ok(None);
        }
        let mut where_ = format!("{location}.ops[{}]", index + 1);
        if let Some(b) = block {
            where_ += &format!(" (block {b})");
        }
        let Op::Mul { out, .. } = self.binary(second, &format!("{where_} mul"), sizes, true)? else {
            unreachable!()
        };
        Ok(Some(Op::Swiglu {
            a: self.slot(&source),
            b: self.slot(&other),
            out,
        }))
    }

    fn build(
        &mut self,
        kind: &str,
        op: &Json,
        where_: &str,
        sizes: &mut Sizes,
        block: Option<usize>,
    ) -> GraphResult<Op> {
        match kind {
            "rms_norm" | "head_rms_norm" => self.rms_norm(op, where_, sizes, block, kind == "head_rms_norm"),
            "layer_norm" => self.layer_norm(op, where_, sizes, block),
            "linear" => self.linear(op, where_, sizes, block),
            "add" => self.binary(op, where_, sizes, false),
            "mul" => self.binary(op, where_, sizes, true),
            "scale" | "softcap" | "silu" | "gelu" | "gelu_tanh" | "relu" => self.unary(kind, op, where_, sizes),
            "split" => self.split(op, where_, sizes),
            "rope" => self.rope(op, where_, sizes, block),
            "attention" => self.attention(op, where_, sizes),
            _ => self.moe(op, where_, sizes, block),
        }
    }

    fn rms_norm(
        &mut self,
        op: &Json,
        where_: &str,
        sizes: &mut Sizes,
        block: Option<usize>,
        per_head: bool,
    ) -> GraphResult<Op> {
        let source = Compiler::inputs(op, where_, sizes, 1)?.remove(0);
        let out = Compiler::output(op, where_)?;
        let size = sizes[&source];
        let head_dim = if per_head {
            let head_dim = integer(Some(attr(op, "head_dim", where_)?), where_, "head_dim")?;
            if size % head_dim != 0 {
                return format_err(format!(
                    "{where_}: size {size} is not a multiple of head_dim {head_dim}"
                ));
            }
            head_dim
        } else {
            size
        };
        let eps = number(Some(&attr_or(op, "eps", Json::Float(1e-6))), where_, "eps", true)?;
        let name = Compiler::required_name(op, "weight", where_, block)?;
        let mut weight = self.vector(&name, where_, head_dim)?;
        if flag(
            &attr_or(op, "add_unit_offset", Json::Bool(false)),
            where_,
            "add_unit_offset",
        )? {
            weight = Arc::new(weight.iter().map(|v| 1.0 + v).collect());
        }
        sizes.insert(out.clone(), size);
        let (src, out) = (self.slot(&source), self.slot(&out));
        Ok(if per_head {
            Op::HeadRmsNorm {
                src,
                out,
                weight,
                eps,
                head_dim,
            }
        } else {
            Op::RmsNorm { src, out, weight, eps }
        })
    }

    fn layer_norm(&mut self, op: &Json, where_: &str, sizes: &mut Sizes, block: Option<usize>) -> GraphResult<Op> {
        let source = Compiler::inputs(op, where_, sizes, 1)?.remove(0);
        let out = Compiler::output(op, where_)?;
        let size = sizes[&source];
        let eps = number(Some(&attr_or(op, "eps", Json::Float(1e-5))), where_, "eps", true)?;
        let name = Compiler::required_name(op, "weight", where_, block)?;
        let weight = self.vector(&name, where_, size)?;
        let bias = match Compiler::tensor_name(op, "bias", where_, block, false)? {
            Some(bias) => Some(self.vector(&bias, where_, size)?),
            None => None,
        };
        sizes.insert(out.clone(), size);
        Ok(Op::LayerNorm {
            src: self.slot(&source),
            out: self.slot(&out),
            weight,
            bias,
            eps,
        })
    }

    fn linear(&mut self, op: &Json, where_: &str, sizes: &mut Sizes, block: Option<usize>) -> GraphResult<Op> {
        let source = Compiler::inputs(op, where_, sizes, 1)?.remove(0);
        let out = Compiler::output(op, where_)?;
        let name = Compiler::required_name(op, "weight", where_, block)?;
        let (rows, width) = self.matrix_shape(&name, where_)?;
        if width != sizes[&source] {
            return format_err(format!(
                "{where_}: tensor {} has shape [{rows}, {width}] but the input {} has size {}",
                py_repr(&name),
                py_repr(&source),
                sizes[&source]
            ));
        }
        let matrix = self.matrix(&name, where_)?;
        let bias = match Compiler::tensor_name(op, "bias", where_, block, false)? {
            Some(bias) => Some(self.vector(&bias, where_, rows)?),
            None => None,
        };
        sizes.insert(out.clone(), rows);
        Ok(Op::Linear {
            src: self.slot(&source),
            out: self.slot(&out),
            matrix,
            bias,
        })
    }

    fn binary(&mut self, op: &Json, where_: &str, sizes: &mut Sizes, multiply: bool) -> GraphResult<Op> {
        let names = Compiler::inputs(op, where_, sizes, 2)?;
        let out = Compiler::output(op, where_)?;
        let (first, second) = (&names[0], &names[1]);
        if sizes[first] != sizes[second] {
            return format_err(format!(
                "{where_}: {} has size {} and {} {}",
                py_repr(first),
                sizes[first],
                py_repr(second),
                sizes[second]
            ));
        }
        sizes.insert(out.clone(), sizes[first]);
        let (a, b, out) = (self.slot(first), self.slot(second), self.slot(&out));
        Ok(if multiply {
            Op::Mul { a, b, out }
        } else {
            Op::Add { a, b, out }
        })
    }

    fn unary(&mut self, kind: &str, op: &Json, where_: &str, sizes: &mut Sizes) -> GraphResult<Op> {
        let source = Compiler::inputs(op, where_, sizes, 1)?.remove(0);
        let out = Compiler::output(op, where_)?;
        let kind = match kind {
            "scale" => Unary::Scale(number(Some(attr(op, "value", where_)?), where_, "value", false)?),
            "softcap" => Unary::Softcap(number(Some(attr(op, "cap", where_)?), where_, "cap", true)?),
            "silu" => Unary::Silu,
            "gelu" => Unary::Gelu,
            "gelu_tanh" => Unary::GeluTanh,
            _ => Unary::Relu,
        };
        sizes.insert(out.clone(), sizes[&source]);
        Ok(Op::Unary {
            src: self.slot(&source),
            out: self.slot(&out),
            kind,
        })
    }

    fn split(&mut self, op: &Json, where_: &str, sizes: &mut Sizes) -> GraphResult<Op> {
        let source = Compiler::inputs(op, where_, sizes, 1)?.remove(0);
        let split_sizes = attr(op, "sizes", where_)?;
        let outs: Option<Vec<String>> = match op.get("out") {
            Some(Json::Array(items)) if !items.is_empty() => items
                .iter()
                .map(|v| v.as_str().filter(|s| !s.is_empty()).map(str::to_string))
                .collect(),
            _ => None,
        };
        let Some(outs) = outs else {
            return format_err(format!("{where_}: 'out' must list the value names"));
        };
        let Some(items) = split_sizes.as_array().filter(|items| items.len() == outs.len()) else {
            return format_err(format!("{where_}: 'sizes' must give one size per output"));
        };
        let counts: Vec<usize> = items
            .iter()
            .map(|v| integer(Some(v), where_, "sizes"))
            .collect::<GraphResult<_>>()?;
        let total: usize = counts.iter().sum();
        if total != sizes[&source] {
            return format_err(format!("{where_}: sizes add up to {total}, not {}", sizes[&source]));
        }
        let mut bounds = Vec::new();
        let mut start = 0;
        for (name, count) in outs.iter().zip(counts) {
            bounds.push((self.slot(name), start, start + count));
            sizes.insert(name.clone(), count);
            start += count;
        }
        Ok(Op::Split {
            src: self.slot(&source),
            bounds,
        })
    }

    fn rope(&mut self, op: &Json, where_: &str, sizes: &mut Sizes, block: Option<usize>) -> GraphResult<Op> {
        let source = Compiler::inputs(op, where_, sizes, 1)?.remove(0);
        let out = Compiler::output(op, where_)?;
        let head_dim = integer(Some(attr(op, "head_dim", where_)?), where_, "head_dim")?;
        let size = sizes[&source];
        if size % head_dim != 0 {
            return format_err(format!(
                "{where_}: size {size} is not a multiple of head_dim {head_dim}"
            ));
        }
        let rotary_dim = integer(
            Some(&attr_or(op, "rotary_dim", Json::Int(head_dim as i64))),
            where_,
            "rotary_dim",
        )?;
        if rotary_dim % 2 != 0 || rotary_dim > head_dim {
            return format_err(format!("{where_}: rotary_dim must be even and at most head_dim"));
        }
        let style = attr_or(op, "style", Json::from("neox"));
        let interleaved = match style.as_str() {
            Some("neox") => false,
            Some("interleaved") => true,
            _ => return format_err(format!("{where_}: style must be 'neox' or 'interleaved'")),
        };
        let theta = number(Some(&attr_or(op, "theta", Json::Float(10000.0))), where_, "theta", true)?;
        let scaling = attr_or(op, "scaling", Json::Null);
        let mscale = number(Some(&attr_or(op, "mscale", Json::Float(1.0))), where_, "mscale", true)?;
        let factors_name = Compiler::tensor_name(op, "freq_factors", where_, block, false)?;
        let factors = match &factors_name {
            Some(name) => Some(self.vector(name, where_, rotary_dim / 2)?),
            None => None,
        };
        let key = format!(
            "{}|{rotary_dim}|{}|{}|{:?}",
            theta.to_bits(),
            scaling,
            mscale.to_bits(),
            factors_name
        );
        let rope = match self.ropes.get(&key) {
            Some(rope) => rope.clone(),
            None => {
                let (inv_freq, scale) = rope_frequencies(
                    theta,
                    rotary_dim,
                    &scaling,
                    factors.as_deref().map(Vec::as_slice),
                    where_,
                )?;
                let rope = Arc::new(Rope::new(inv_freq, scale * mscale));
                self.ropes.insert(key, rope.clone());
                rope
            }
        };
        sizes.insert(out.clone(), size);
        Ok(Op::Rope {
            src: self.slot(&source),
            out: self.slot(&out),
            rope,
            head_dim,
            half: rotary_dim / 2,
            interleaved,
        })
    }

    fn attention(&mut self, op: &Json, where_: &str, sizes: &mut Sizes) -> GraphResult<Op> {
        let names = Compiler::inputs(op, where_, sizes, 3)?;
        let out = Compiler::output(op, where_)?;
        let heads = integer(Some(attr(op, "heads", where_)?), where_, "heads")?;
        let kv_heads = integer(
            Some(&attr_or(op, "kv_heads", Json::Int(heads as i64))),
            where_,
            "kv_heads",
        )?;
        let head_dim = integer(Some(attr(op, "head_dim", where_)?), where_, "head_dim")?;
        if heads % kv_heads != 0 {
            return format_err(format!(
                "{where_}: heads ({heads}) must be a multiple of kv_heads ({kv_heads})"
            ));
        }
        for (name, expected) in names.iter().zip([heads, kv_heads, kv_heads]) {
            if sizes[name] != expected * head_dim {
                return format_err(format!(
                    "{where_}: {} has size {}, expected {expected} x {head_dim}",
                    py_repr(name),
                    sizes[name]
                ));
            }
        }
        let scale = number(
            Some(&attr_or(op, "scale", Json::Float(1.0 / (head_dim as f64).sqrt()))),
            where_,
            "scale",
            false,
        )?;
        let window = match attr_or(op, "sliding_window", Json::Null) {
            Json::Null => None,
            value => Some(integer(Some(&value), where_, "sliding_window")?),
        };
        let softcap = match attr_or(op, "logit_softcap", Json::Null) {
            Json::Null => None,
            value => Some(number(Some(&value), where_, "logit_softcap", true)?),
        };
        let slot = self.attention_heads.len();
        self.attention_heads.push(kv_heads);
        self.attention_dims.push(head_dim);
        sizes.insert(out.clone(), heads * head_dim);
        Ok(Op::Attention {
            q: self.slot(&names[0]),
            k: self.slot(&names[1]),
            v: self.slot(&names[2]),
            out: self.slot(&out),
            heads,
            kv_heads,
            head_dim,
            scale,
            window,
            softcap,
            slot,
        })
    }

    fn mlp(&mut self, names: [&str; 3], what: &str, width: usize, where_: &str) -> GraphResult<[Arc<Matrix>; 3]> {
        let gate = self.matrix_shape(names[0], where_)?;
        if gate.1 != width || self.matrix_shape(names[1], where_)? != gate {
            return format_err(format!(
                "{where_}: the {what} gate/up matrices must be [inner, {width}] and alike"
            ));
        }
        if self.matrix_shape(names[2], where_)? != (width, gate.0) {
            return format_err(format!(
                "{where_}: the {what} down matrix must be [{width}, {}]",
                gate.0
            ));
        }
        Ok([
            self.matrix(names[0], where_)?,
            self.matrix(names[1], where_)?,
            self.matrix(names[2], where_)?,
        ])
    }

    fn moe(&mut self, op: &Json, where_: &str, sizes: &mut Sizes, block: Option<usize>) -> GraphResult<Op> {
        let source = Compiler::inputs(op, where_, sizes, 1)?.remove(0);
        let out = Compiler::output(op, where_)?;
        let width = sizes[&source];
        let count = integer(Some(attr(op, "experts", where_)?), where_, "experts")?;
        if count as i64 > MAX_EXPERTS {
            return format_err(format!("{where_}: experts must be at most {MAX_EXPERTS}"));
        }
        let top_k = integer(Some(attr(op, "top_k", where_)?), where_, "top_k")?;
        if top_k > count {
            return format_err(format!("{where_}: top_k ({top_k}) is larger than experts ({count})"));
        }
        let gating = attr_or(op, "gating", Json::from("softmax"));
        let softmax_gating = match gating.as_str() {
            Some("softmax") => true,
            Some("sigmoid") => false,
            _ => return format_err(format!("{where_}: gating must be 'softmax' or 'sigmoid'")),
        };
        let act = attr_or(op, "act", Json::from("silu"));
        let silu = match act.as_str() {
            Some("silu") => true,
            Some("gelu") => false,
            _ => return format_err(format!("{where_}: act must be one of ['gelu', 'silu']")),
        };
        let norm_topk = flag(&attr_or(op, "norm_topk", Json::Bool(false)), where_, "norm_topk")?;
        let scale = number(
            Some(&attr_or(op, "weights_scale", Json::Float(1.0))),
            where_,
            "weights_scale",
            true,
        )?;
        let router_name = Compiler::required_name(op, "router", where_, block)?;
        if self.matrix_shape(&router_name, where_)? != (count, width) {
            return format_err(format!(
                "{where_}: the router {} must be [{count}, {width}]",
                py_repr(&router_name)
            ));
        }
        let router = self.matrix(&router_name, where_)?;
        let router_bias = match Compiler::tensor_name(op, "router_bias", where_, block, false)? {
            Some(name) => Some(self.vector(&name, where_, count)?),
            None => None,
        };
        let templates = [
            Compiler::required_name(op, "gate", where_, block)?,
            Compiler::required_name(op, "up", where_, block)?,
            Compiler::required_name(op, "down", where_, block)?,
        ];
        if !templates.iter().all(|t| t.contains("{e}")) {
            return format_err(format!("{where_}: gate, up and down must hold {{e}}"));
        }
        let mut experts = Vec::with_capacity(count);
        for expert in 0..count {
            let names: Vec<String> = templates
                .iter()
                .map(|t| t.replace("{e}", &expert.to_string()))
                .collect();
            experts.push(self.mlp(
                [&names[0], &names[1], &names[2]],
                &format!("expert {expert}"),
                width,
                where_,
            )?);
        }
        let shared_names = [
            Compiler::tensor_name(op, "shared_gate", where_, block, false)?,
            Compiler::tensor_name(op, "shared_up", where_, block, false)?,
            Compiler::tensor_name(op, "shared_down", where_, block, false)?,
        ];
        let shared = if shared_names.iter().any(Option::is_some) {
            let [Some(g), Some(u), Some(d)] = &shared_names else {
                return format_err(format!("{where_}: give shared_gate, shared_up and shared_down"));
            };
            Some(self.mlp([g, u, d], "shared", width, where_)?)
        } else {
            None
        };
        let shared_inp = match Compiler::tensor_name(op, "shared_gate_inp", where_, block, false)? {
            Some(name) => Some(self.vector(&name, where_, width)?),
            None => None,
        };
        if shared_inp.is_some() && shared.is_none() {
            return format_err(format!("{where_}: shared_gate_inp needs a shared expert"));
        }
        sizes.insert(out.clone(), width);
        Ok(Op::Moe(Box::new(Moe {
            src: self.slot(&source),
            out: self.slot(&out),
            width,
            count,
            top_k,
            softmax_gating,
            silu,
            norm_topk,
            scale,
            router,
            router_bias,
            experts,
            shared,
            shared_inp,
        })))
    }
}

// ------------------------------------------------------------ plantillas de chat

fn template_end_tokens(template: &str) -> &'static [&'static str] {
    match template {
        "deepseek" => &[DEEPSEEK_EOS],
        t if MISTRAL_TEMPLATES.contains(&t) => &["</s>"],
        "qwen3" | "chatml" => &["<|im_end|>", "<|endoftext|>"],
        "llama3" => &["<|eot_id|>", "<|eom_id|>", "<|end_of_text|>"],
        "gemma" => &["<end_of_turn>", "<eos>"],
        "phi3" => &["<|end|>", "<|endoftext|>"],
        "seed-oss" => &["<seed:eos>"],
        _ => &[],
    }
}

/// Un mensaje de un chat.
struct ChatTurn {
    role: String,
    content: String,
    /// Las llamadas a herramientas de un mensaje del asistente.
    calls: Vec<Json>,
    /// El razonamiento de ese mensaje, si viene aparte (`reasoning_content`).
    reasoning: String,
}

impl ChatTurn {
    fn system(content: &str) -> ChatTurn {
        ChatTurn {
            role: "system".to_string(),
            content: content.to_string(),
            calls: Vec::new(),
            reasoning: String::new(),
        }
    }
}

/// `(role, content)` de unos mensajes, para las plantillas sin herramientas.
fn chat_messages(messages: &Json, system: Option<&str>) -> GraphResult<Vec<(String, String)>> {
    let turns = chat_turns(messages, system, &["system", "user", "assistant"])?;
    if turns.iter().any(|turn| !turn.calls.is_empty()) {
        return value_err("this chat template does not support tool calls");
    }
    Ok(turns.into_iter().map(|turn| (turn.role, turn.content)).collect())
}

/// Los mensajes de un chat, con papeles de `roles`: un texto es un mensaje de usuario.
fn chat_turns(messages: &Json, system: Option<&str>, roles: &[&str]) -> GraphResult<Vec<ChatTurn>> {
    let single;
    let list = match messages {
        Json::Str(text) => {
            single = [crate::obj!("role" => "user", "content" => text.as_str())];
            &single[..]
        }
        Json::Array(items) => &items[..],
        _ => return Err(GraphError::Type("messages must be a sequence of mappings".into())),
    };
    let mut items: Vec<ChatTurn> = system.map(ChatTurn::system).into_iter().collect();
    for message in list {
        if !matches!(message, Json::Object(_)) {
            return Err(GraphError::Type(
                "each message must be a mapping with role and content".into(),
            ));
        }
        let role = match message.get("role") {
            Some(Json::Str(role)) if roles.contains(&role.as_str()) => role.clone(),
            other => {
                let (last, first) = roles.split_last().unwrap_or((&"", &[]));
                return value_err(format!(
                    "unsupported chat role {}; use {} or {last}",
                    other.map_or("None".to_string(), Json::py_repr),
                    first.join(", ")
                ));
            }
        };
        let content = match message.get("content") {
            None | Some(Json::Null) => String::new(),
            Some(Json::Str(text)) => text.clone(),
            Some(_) => return Err(GraphError::Type("content must be a string".into())),
        };
        let calls = match message.get("tool_calls") {
            Some(Json::Array(calls)) if role == "assistant" => calls.clone(),
            _ => Vec::new(),
        };
        let reasoning = match message.get("reasoning_content") {
            Some(Json::Str(text)) if role == "assistant" => text.clone(),
            _ => String::new(),
        };
        items.push(ChatTurn {
            role,
            content,
            calls,
            reasoning,
        });
    }
    Ok(items)
}

/// Un trozo de plantilla: un id de control o texto.
enum Seg {
    Id(u32),
    Text(String),
}

impl Seg {
    fn is_empty(&self) -> bool {
        matches!(self, Seg::Text(text) if text.is_empty())
    }
}

fn text(value: impl Into<String>) -> Seg {
    Seg::Text(value.into())
}

fn control_id(tokenizer: &GraphTokenizer, token: &str) -> GraphResult<u32> {
    match tokenizer.token_to_id(token) {
        Some(id) if tokenizer.special_tokens().iter().any(|(t, _)| t == token) => Ok(id),
        _ => value_err(format!(
            "this chat template needs {} as a special token",
            py_repr(token)
        )),
    }
}

fn added_id(tokenizer: &GraphTokenizer, token: &str) -> GraphResult<u32> {
    tokenizer
        .token_to_id(token)
        .ok_or_else(|| GraphError::Value(format!("this chat template needs the token {}", py_repr(token))))
}

fn marker(tokenizer: &GraphTokenizer, token: &str) -> Seg {
    match tokenizer.token_to_id(token) {
        Some(id) => Seg::Id(id),
        None => text(token),
    }
}

/// Los ids de `segments`: el texto nunca da tokens añadidos.
fn encode_template(tokenizer: &GraphTokenizer, segments: Vec<Seg>) -> GraphResult<Vec<u32>> {
    let options = EncodeOptions {
        split_added_tokens: false,
        ..EncodeOptions::default()
    };
    let mut ids = Vec::new();
    let mut pending = String::new();
    for segment in segments {
        match segment {
            Seg::Id(id) => {
                if !pending.is_empty() {
                    ids.extend(tokenizer.encode_with(&pending, &options)?);
                    pending.clear();
                }
                ids.push(id);
            }
            Seg::Text(part) => pending.push_str(&part),
        }
    }
    if !pending.is_empty() {
        ids.extend(tokenizer.encode_with(&pending, &options)?);
    }
    Ok(ids)
}

fn encode_chatml(tokenizer: &GraphTokenizer, messages: &Json, system: Option<&str>) -> GraphResult<Vec<u32>> {
    let start = control_id(tokenizer, "<|im_start|>")?;
    let end = control_id(tokenizer, "<|im_end|>")?;
    let mut segments = Vec::new();
    for (role, content) in chat_messages(messages, system)? {
        segments.extend([
            Seg::Id(start),
            text(format!("{role}\n{content}")),
            Seg::Id(end),
            text("\n"),
        ]);
    }
    segments.extend([Seg::Id(start), text("assistant\n")]);
    encode_template(tokenizer, segments)
}

fn encode_llama3(
    tokenizer: &GraphTokenizer,
    messages: &Json,
    system: Option<&str>,
    bos: Option<u32>,
) -> GraphResult<Vec<u32>> {
    let start = control_id(tokenizer, "<|start_header_id|>")?;
    let end = control_id(tokenizer, "<|end_header_id|>")?;
    let eot = control_id(tokenizer, "<|eot_id|>")?;
    let mut segments: Vec<Seg> = bos.map(Seg::Id).into_iter().collect();
    for (role, content) in chat_messages(messages, system)? {
        segments.extend([
            Seg::Id(start),
            text(role),
            Seg::Id(end),
            text(format!("\n\n{}", py_strip(&content))),
            Seg::Id(eot),
        ]);
    }
    segments.extend([Seg::Id(start), text("assistant"), Seg::Id(end), text("\n\n")]);
    encode_template(tokenizer, segments)
}

/// `str.isspace()` de un carácter: White_Space de Unicode más los
/// separadores U+001C..U+001F, que también cuentan.
fn py_isspace(c: char) -> bool {
    c.is_whitespace() || ('\u{1c}'..='\u{1f}').contains(&c)
}

/// `str.strip()`.
fn py_strip(value: &str) -> &str {
    value.trim_matches(py_isspace)
}

fn encode_gemma(
    tokenizer: &GraphTokenizer,
    messages: &Json,
    system: Option<&str>,
    bos: Option<u32>,
) -> GraphResult<Vec<u32>> {
    let start = control_id(tokenizer, "<start_of_turn>")?;
    let end = control_id(tokenizer, "<end_of_turn>")?;
    let items = chat_messages(messages, system)?;
    let mut prefix = items
        .iter()
        .filter(|(role, _)| role == "system")
        .map(|(_, content)| py_strip(content))
        .collect::<Vec<_>>()
        .join("\n\n");
    let mut segments: Vec<Seg> = bos.map(Seg::Id).into_iter().collect();
    for (role, content) in &items {
        if role == "system" {
            continue;
        }
        let mut body = py_strip(content).to_string();
        if !prefix.is_empty() && role == "user" {
            body = format!("{prefix}\n\n{body}");
            prefix.clear();
        }
        let who = if role == "assistant" { "model" } else { "user" };
        segments.extend([Seg::Id(start), text(format!("{who}\n{body}")), Seg::Id(end), text("\n")]);
    }
    if !prefix.is_empty() {
        segments.extend([
            Seg::Id(start),
            text(format!("user\n{prefix}")),
            Seg::Id(end),
            text("\n"),
        ]);
    }
    segments.extend([Seg::Id(start), text("model\n")]);
    encode_template(tokenizer, segments)
}

fn encode_phi3(tokenizer: &GraphTokenizer, messages: &Json, system: Option<&str>) -> GraphResult<Vec<u32>> {
    let system_id = control_id(tokenizer, "<|system|>")?;
    let user_id = control_id(tokenizer, "<|user|>")?;
    let assistant_id = control_id(tokenizer, "<|assistant|>")?;
    let end = control_id(tokenizer, "<|end|>")?;
    let mut segments = Vec::new();
    for (role, content) in chat_messages(messages, system)? {
        let control = match role.as_str() {
            "system" => system_id,
            "user" => user_id,
            _ => assistant_id,
        };
        segments.extend([Seg::Id(control), text(format!("\n{content}")), Seg::Id(end), text("\n")]);
    }
    segments.extend([Seg::Id(assistant_id), text("\n")]);
    encode_template(tokenizer, segments)
}

fn encode_deepseek(
    tokenizer: &GraphTokenizer,
    messages: &Json,
    system: Option<&str>,
    enable_thinking: bool,
) -> GraphResult<Vec<u32>> {
    let user = added_id(tokenizer, DEEPSEEK_USER)?;
    let assistant = added_id(tokenizer, DEEPSEEK_ASSISTANT)?;
    let eos = added_id(tokenizer, DEEPSEEK_EOS)?;
    let items = chat_messages(messages, system)?;
    let mut segments = vec![text(
        items
            .iter()
            .filter(|(role, _)| role == "system")
            .map(|(_, content)| content.as_str())
            .collect::<Vec<_>>()
            .join("\n\n"),
    )];
    for (role, content) in &items {
        match role.as_str() {
            "user" => segments.extend([Seg::Id(user), text(content.clone())]),
            "assistant" => {
                let answer = match content.split_once("</think>") {
                    Some((_, after)) => after.trim_start_matches('\n'),
                    None => content.as_str(),
                };
                segments.extend([Seg::Id(assistant), text(answer), Seg::Id(eos)]);
            }
            _ => {}
        }
    }
    segments.push(Seg::Id(assistant));
    if !enable_thinking {
        segments.extend([
            marker(tokenizer, "<think>"),
            text("\n\n"),
            marker(tokenizer, "</think>"),
            text("\n\n"),
        ]);
    }
    segments.retain(|segment| !segment.is_empty());
    encode_template(tokenizer, segments)
}

/// La plantilla de Seed-OSS. Como ella, recorta las respuestas anteriores y deja sin
/// cerrar las vacías; el razonamiento de esas respuestas solo se repite si viene aparte.
fn encode_seed(tokenizer: &GraphTokenizer, messages: &Json, chat: &GraphChatOptions) -> GraphResult<Vec<u32>> {
    let start = control_id(tokenizer, "<seed:bos>")?;
    let end = control_id(tokenizer, "<seed:eos>")?;
    // Las marcas de una llamada solo van como tokens cuando la llamada es de verdad.
    let call = |body: String| -> GraphResult<[Seg; 3]> {
        Ok([
            Seg::Id(added_id(tokenizer, SEED_CALL)?),
            text(body),
            Seg::Id(added_id(tokenizer, SEED_CALL_END)?),
        ])
    };
    let roles = ["system", "user", "assistant", "tool"];
    let mut turns = chat_turns(messages, chat.system.as_deref(), &roles)?;
    let mut segments = Vec::new();
    if !chat.tools.is_empty() {
        let system = match turns.first().is_some_and(|turn| turn.role == "system") {
            true => turns.remove(0).content,
            false => SEED_TOOLS_SYSTEM.to_string(),
        };
        let tools = tools::seed_tools(&chat.tools);
        segments.extend([
            Seg::Id(start),
            text(format!("system\n{system}{tools}\n{SEED_TOOLS_FORMAT}")),
        ]);
        segments.extend(call(SEED_TOOLS_EXAMPLE.to_string())?);
        segments.extend([text("\n"), Seg::Id(end)]);
    }
    if !chat.enable_thinking {
        // Detrás del primer mensaje de sistema, si lo hay.
        let first = usize::from(chat.tools.is_empty() && turns.first().is_some_and(|turn| turn.role == "system"));
        turns.insert(first, ChatTurn::system(SEED_NO_THINKING));
    }
    for turn in &turns {
        segments.push(Seg::Id(start));
        if turn.role != "assistant" {
            segments.extend([text(format!("{}\n{}", turn.role, turn.content)), Seg::Id(end)]);
            continue;
        }
        segments.push(text("assistant"));
        let reasoning = py_strip(&turn.reasoning);
        if !reasoning.is_empty() {
            segments.extend([
                text("\n"),
                Seg::Id(added_id(tokenizer, SEED_THINK)?),
                text(reasoning),
                Seg::Id(added_id(tokenizer, SEED_THINK_END)?),
            ]);
        }
        let answer = turn.content.rsplit(SEED_THINK_END).next().unwrap_or(&turn.content);
        let answer = py_strip(answer);
        if !answer.is_empty() {
            let tail = if turn.calls.is_empty() { "" } else { "\n" };
            segments.push(text(format!("\n{answer}{tail}")));
        }
        for item in &turn.calls {
            segments.push(text("\n"));
            segments.extend(call(tools::seed_call(item).map_err(GraphError::Value)?)?);
        }
        if !answer.is_empty() || !turn.calls.is_empty() {
            segments.push(Seg::Id(end));
        }
    }
    segments.extend([Seg::Id(start), text("assistant\n")]);
    if !chat.enable_thinking {
        // El modelo escribe siempre esto: ya escrito, solo queda la respuesta.
        segments.extend([
            Seg::Id(added_id(tokenizer, SEED_THINK)?),
            Seg::Id(added_id(tokenizer, "<seed:cot_budget_reflect>")?),
            text("The current thinking budget is 0, so I will directly start answering the question."),
            Seg::Id(added_id(tokenizer, "</seed:cot_budget_reflect>")?),
            text("\n"),
            Seg::Id(added_id(tokenizer, SEED_THINK_END)?),
        ]);
    }
    encode_template(tokenizer, segments)
}

fn encode_mistral(
    tokenizer: &GraphTokenizer,
    messages: &Json,
    system: Option<&str>,
    variant: &str,
) -> GraphResult<Vec<u32>> {
    let inst = || marker(tokenizer, "[INST]");
    let end_inst = || marker(tokenizer, "[/INST]");
    let eos = added_id(tokenizer, "</s>")?;
    let items = chat_messages(messages, system)?;
    let mut segments = Vec::new();
    if variant.starts_with("mistral-v7") {
        let space = if variant.ends_with("tekken") { "" } else { " " };
        for (role, content) in &items {
            match role.as_str() {
                "system" => segments.extend([
                    marker(tokenizer, "[SYSTEM_PROMPT]"),
                    text(format!("{space}{content}")),
                    marker(tokenizer, "[/SYSTEM_PROMPT]"),
                ]),
                "user" => segments.extend([inst(), text(format!("{space}{content}")), end_inst()]),
                _ => segments.extend([text(format!("{space}{content}")), Seg::Id(eos)]),
            }
        }
    } else {
        let leading = if variant == "mistral-v1" { " " } else { "" };
        let trailing = if variant == "mistral-v3-tekken" { "" } else { " " };
        let mut inside = false;
        for (role, content) in &items {
            if !inside {
                segments.extend([text(leading), inst(), text(trailing)]);
                inside = true;
            }
            match role.as_str() {
                "system" => segments.push(text(format!("{content}\n\n"))),
                "user" => segments.extend([text(format!("{content}{leading}")), end_inst()]),
                _ => {
                    let answer = if variant == "mistral-v3" {
                        py_strip(content)
                    } else {
                        content.as_str()
                    };
                    segments.extend([text(format!("{trailing}{answer}")), Seg::Id(eos)]);
                    inside = false;
                }
            }
        }
    }
    segments.retain(|segment| !segment.is_empty());
    encode_template(tokenizer, segments)
}

// ------------------------------------------------------------ el modelo

/// Opciones de [`GraphModel::load`].
#[derive(Clone, Default)]
pub struct GraphModelOptions {
    /// Tokens como máximo de una secuencia (por defecto el menor de
    /// `config.context_length` y 4096).
    pub max_context: Option<usize>,
    /// Nombre del backend: `auto`, `native`, `process` o `reference` (por
    /// defecto `$WSBUILDER_ACCEL` o `auto`).
    pub accel: Option<String>,
    /// Un backend ya creado (en lugar de `accel`).
    pub backend: Option<Arc<Accel>>,
    /// `false` no fusiona las operaciones `linear` consecutivas.
    pub no_fuse: bool,
    /// Tokens como mucho que se proponen de una vez al escribir, copiados de lo
    /// que siguió antes a las mismas palabras (por defecto [`DEFAULT_LOOKUP`];
    /// 0 lo apaga). El modelo los comprueba en un lote: el texto es el mismo y
    /// se escribe antes si repite partes del prompt.
    pub lookup: Option<usize>,
    /// Parte del tiempo que se calcula, de 0,05 a 1 (por defecto, sin pausas):
    /// menos calor y una respuesta más lenta. El sistema suele bajar además la
    /// frecuencia de una CPU que descansa, así que tarda más de lo que dice la
    /// proporción: en un portátil, 0,7 deja la mitad de velocidad y 0,5, la sexta
    /// parte.
    pub duty: Option<f64>,
}

/// Las operaciones compiladas (las libera [`GraphModel::close`]).
struct Compiled {
    blocks: Vec<Vec<Op>>,
    head: Vec<Op>,
    slots: usize,
    logits: Slot,
    embed_matrix: Option<Arc<Matrix>>,
}

/// Un modelo de lenguaje que interpreta un grafo `model.json` (ver el módulo).
///
/// Se crea con [`load`](Self::load). [`forward`](Self::forward) da los
/// logits de un token; [`generate`](Self::generate)/[`stream`](Self::stream)
/// continúan un prompt y [`chat`](Self::chat)/[`stream_chat`](Self::stream_chat)
/// responden con la plantilla de chat del modelo. Se puede compartir entre
/// hilos: cada secuencia lleva su propia [`GraphCache`].
pub struct GraphModel {
    pub spec: Json,
    pub path: Option<PathBuf>,
    pub name: String,
    pub architecture: Option<String>,
    pub config: Json,
    pub chat_template: Option<String>,
    pub tokenizer: Option<Arc<GraphTokenizer>>,
    /// Opciones de generación por defecto (`generation` del `model.json`).
    pub defaults: GenerateOptions,
    pub max_context: usize,
    pub vocab_size: usize,
    pub hidden_size: usize,
    pub logits_size: usize,
    pub bos_token_id: Option<u32>,
    pub add_bos_token: bool,
    /// Grupos `linear` fusionados (0 si ninguno encajó).
    pub fused_linears: usize,
    /// Bytes de las matrices usadas en su sitio de un GGUF proyectado.
    pub mapped_bytes: usize,
    pub parameter_count: usize,
    accel: Arc<Accel>,
    store: Arc<dyn TensorStore>,
    /// `false`: los tensores son de otro ([`crate::models::Model`]) y `close` no los cierra.
    owns_store: bool,
    compiled: RwLock<Option<Arc<Compiled>>>,
    closed: AtomicBool,
    embed_name: String,
    embed_scale: Option<f64>,
    attention_heads: Vec<usize>,
    attention_dims: Vec<usize>,
    stop_ids: HashSet<u32>,
    blocked_ids: Vec<usize>,
    owner: u64,
    conversations: Arc<shared::Conversations>,
    batches: Arc<shared::Batches>,
    lookup: usize,
    draft: Mutex<Option<Arc<GraphModel>>>,
    times: Arc<draft::Times>,
    /// Segundos de pausa por segundo de cálculo.
    rest: f64,
    /// Nanosegundos de cálculo desde la última pausa.
    worked: AtomicU64,
}

impl fmt::Debug for GraphModel {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{self}")
    }
}

impl fmt::Display for GraphModel {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let blocks = self.compiled().map_or(0, |c| c.blocks.len());
        write!(
            f,
            "<GraphModel {} {} {blocks} blocks vocab={}>",
            self.name,
            self.architecture.as_deref().unwrap_or("None"),
            self.vocab_size
        )
    }
}

fn default_generation(spec: &Json) -> GenerateOptions {
    let get = |key: &str| spec.get("generation").and_then(|g| g.get(key)).and_then(Json::as_f64);
    GenerateOptions {
        max_tokens: Some(get("max_tokens").map_or(256, |v| v as i64)),
        temperature: Some(get("temperature").unwrap_or(0.8)),
        top_k: get("top_k").map(|v| v as i64),
        top_p: get("top_p"),
        repeat_penalty: get("repeat_penalty"),
        stop: None,
        seed: None,
    }
}

struct CompileOutput {
    compiled: Compiled,
    vocab_size: usize,
    hidden_size: usize,
    logits_size: usize,
    embed_scale: Option<f64>,
    attention_heads: Vec<usize>,
    attention_dims: Vec<usize>,
    fused_linears: usize,
    mapped_bytes: usize,
    embed_name: String,
}

fn compile_graph(store: &dyn TensorStore, graph: &Json, fuse: bool, count_mapped: bool) -> GraphResult<CompileOutput> {
    let mut compiler = Compiler::new(store, count_mapped);
    let Some(embed @ Json::Object(_)) = graph.get("embed") else {
        return format_err("graph.embed must be an object");
    };
    let embed_name = Compiler::required_name(embed, "weight", "graph.embed", None)?;
    let (vocab_size, hidden_size) = compiler.matrix_shape(&embed_name, "graph.embed")?;
    let embed_scale = match embed.get("scale") {
        None | Some(Json::Null) => None,
        value => Some(number(value, "graph.embed", "scale", false)?),
    };
    let Some(blocks @ Json::Object(_)) = graph.get("blocks") else {
        return format_err("graph.blocks must be an object");
    };
    let count = match blocks.get("count") {
        Some(Json::Int(n)) if *n >= 0 => *n as usize,
        _ => return format_err("graph.blocks.count must be a non-negative integer"),
    };
    let tensor_total = store.names().len();
    if count > tensor_total {
        return format_err(format!(
            "graph.blocks.count is {count} but the weights hold only {tensor_total} tensors"
        ));
    }
    if fuse {
        compiler.uses = Some(tensor_uses(graph, &embed_name));
    }
    let mut compiled_blocks = Vec::with_capacity(count);
    for block in 0..count {
        let mut sizes = HashMap::from([("x".to_string(), hidden_size)]);
        compiled_blocks.push(compiler.compile_ops(blocks.get("ops"), &mut sizes, "graph.blocks", Some(block))?);
        if sizes["x"] != hidden_size {
            return format_err(format!(
                "graph.blocks (block {block}) leaves x with size {}, not {hidden_size}",
                sizes["x"]
            ));
        }
    }
    let Some(head @ Json::Object(_)) = graph.get("head") else {
        return format_err("graph.head must be an object");
    };
    let mut sizes = HashMap::from([("x".to_string(), hidden_size)]);
    let head_ops = compiler.compile_ops(head.get("ops"), &mut sizes, "graph.head", None)?;
    let Some(&logits_size) = sizes.get("logits") else {
        return format_err("graph.head must produce the value 'logits'");
    };
    let mut embed_matrix = compiler.matrices.get(&embed_name).cloned();
    if embed_matrix.is_none() && !store.row_reads(&embed_name) {
        embed_matrix = Some(compiler.matrix(&embed_name, "graph.embed")?);
    }
    let logits = compiler.slot("logits");
    let compiled = Compiled {
        blocks: compiled_blocks,
        head: head_ops,
        slots: compiler.slots.len(),
        logits,
        embed_matrix,
    };
    Ok(CompileOutput {
        compiled,
        vocab_size,
        hidden_size,
        logits_size,
        embed_scale,
        attention_heads: compiler.attention_heads,
        attention_dims: compiler.attention_dims,
        fused_linears: compiler.fused_linears,
        mapped_bytes: compiler.mapped_bytes,
        embed_name,
    })
}

impl GraphModel {
    /// Un modelo de `spec`, sus tensores y su tokenizador (que pasan a ser suyos).
    pub fn new(
        spec: Json,
        store: Box<dyn TensorStore>,
        tokenizer: Option<GraphTokenizer>,
        path: Option<PathBuf>,
        options: &GraphModelOptions,
    ) -> GraphResult<GraphModel> {
        let store: Arc<dyn TensorStore> = Arc::from(store);
        GraphModel::build(spec, store, true, tokenizer.map(Arc::new), path, options)
    }

    /// Un modelo sobre tensores y tokenizador compartidos: [`close`](Self::close)
    /// no cierra los tensores, que siguen siendo de quien los pasa.
    pub fn shared(
        spec: Json,
        store: Arc<dyn TensorStore>,
        tokenizer: Option<Arc<GraphTokenizer>>,
        path: Option<PathBuf>,
        options: &GraphModelOptions,
    ) -> GraphResult<GraphModel> {
        GraphModel::build(spec, store, false, tokenizer, path, options)
    }

    fn build(
        spec: Json,
        store: Arc<dyn TensorStore>,
        owns_store: bool,
        tokenizer: Option<Arc<GraphTokenizer>>,
        path: Option<PathBuf>,
        options: &GraphModelOptions,
    ) -> GraphResult<GraphModel> {
        let accel = match &options.backend {
            Some(backend) => backend.clone(),
            None => Arc::new(accel::create_backend(options.accel.as_deref(), None)?),
        };
        let rest = match options.duty {
            None => 0.0,
            Some(duty) if (MIN_DUTY..=1.0).contains(&duty) => 1.0 / duty - 1.0,
            Some(_) => return value_err(format!("duty must be from {MIN_DUTY} to 1")),
        };
        let config = match spec.get("config") {
            Some(config @ Json::Object(_)) => config.clone(),
            _ => Json::Object(Vec::new()),
        };
        let mut model = GraphModel {
            name: match spec.get("name") {
                Some(Json::Str(name)) if !name.is_empty() => name.clone(),
                _ => "graph-model".to_string(),
            },
            architecture: spec.get("architecture").and_then(Json::as_str).map(str::to_string),
            chat_template: spec.get("chat_template").and_then(Json::as_str).map(str::to_string),
            defaults: default_generation(&spec),
            bos_token_id: config.get("bos_token_id").and_then(Json::as_i64).map(|v| v as u32),
            add_bos_token: config.get("add_bos_token").is_some_and(Json::truthy),
            config,
            spec,
            path,
            tokenizer,
            max_context: 0,
            vocab_size: 0,
            hidden_size: 0,
            logits_size: 0,
            fused_linears: 0,
            mapped_bytes: 0,
            parameter_count: 0,
            accel,
            store,
            owns_store,
            compiled: RwLock::new(None),
            closed: AtomicBool::new(false),
            embed_name: String::new(),
            embed_scale: None,
            attention_heads: Vec::new(),
            attention_dims: Vec::new(),
            stop_ids: HashSet::new(),
            blocked_ids: Vec::new(),
            owner: NEXT_OWNER.fetch_add(1, Ordering::Relaxed),
            conversations: Arc::default(),
            batches: Arc::default(),
            lookup: options.lookup.unwrap_or(DEFAULT_LOOKUP),
            draft: Mutex::new(None),
            times: Arc::default(),
            rest,
            worked: AtomicU64::new(0),
        };
        let graph = model.spec.get("graph").cloned().unwrap_or(Json::Null);
        model.compile(&graph, !options.no_fuse)?;
        let context = match model.config.get("context_length") {
            Some(Json::Int(n)) if *n != 0 => *n as usize,
            _ => DEFAULT_MAX_CONTEXT,
        };
        model.max_context = match options.max_context {
            None => context.min(DEFAULT_MAX_CONTEXT),
            Some(0) => return value_err("max_context must be a positive integer"),
            Some(n) => n,
        };
        model.stop_ids = model.stop_token_ids();
        model.blocked_ids = model.undecodable_ids();
        Ok(model)
    }

    /// Carga `model.json` (o el directorio que lo tiene), sus pesos y su
    /// tokenizador, o un fichero `.gguf` directamente (reconocido por sus
    /// bytes mágicos: el grafo sale de sus metadatos y las matrices se
    /// multiplican desde el fichero proyectado, sin copia).
    pub fn load(path: impl AsRef<Path>, options: &GraphModelOptions) -> GraphResult<GraphModel> {
        let mut path = path.as_ref().to_path_buf();
        if path.is_dir() {
            path = path.join("model.json");
        } else if is_gguf(&path) {
            let (spec, tokenizer, weights) = crate::graph_convert::open_gguf(&path)?;
            let weights: Box<dyn TensorStore> = Box::new(weights);
            let model = GraphModel::new(spec, weights, Some(tokenizer), Some(path), options)?;
            if model.mapped_bytes > 0 {
                model.store.prefetch();
            }
            return Ok(model);
        }
        let spec = read_graph_spec(&path)?;
        let base_dir = real_parent(&path);
        let tokenizer = spec_tokenizer(&spec, &base_dir)?;
        let weights = safe_path(&base_dir, spec.get("weights"), "weights")?;
        let reader = ModelReader::open(&weights)?;
        GraphModel::new(spec, Box::new(reader), tokenizer, Some(path), options)
    }

    /// Un modelo más pequeño con el mismo vocabulario que escribe por delante: este
    /// comprueba en un lote los tokens que propone.
    ///
    /// El texto es el mismo que sin él, con cualquier temperatura, y se escribe antes si
    /// el borrador acierta. Las generaciones miden el tiempo y lo apartan mientras no
    /// compensa, o si hay otras a la vez, que ya comparten los lotes. Conviene uno de la
    /// misma familia de una décima a una cuarta parte del tamaño, cargado con el
    /// [`backend`](GraphModelOptions::backend) de este ([`accel`](Self::accel)) para que
    /// no compitan por los núcleos. Si su vocabulario es otro, `ValueError`.
    pub fn set_draft(&self, draft: Option<Arc<GraphModel>>) -> GraphResult<()> {
        if let Some(draft) = &draft {
            if !draft::same_tokens(self, draft) {
                return value_err(format!(
                    "the draft model {} has another vocabulary",
                    py_repr(&draft.name)
                ));
            }
        }
        *self.draft.lock().unwrap_or_else(|e| e.into_inner()) = draft;
        Ok(())
    }

    /// El modelo borrador ([`set_draft`](Self::set_draft)).
    pub fn draft(&self) -> Option<Arc<GraphModel>> {
        self.draft.lock().unwrap_or_else(|e| e.into_inner()).clone()
    }

    /// El nombre del backend: `native`, `process` o `reference`.
    pub fn accel_name(&self) -> &'static str {
        self.accel.name()
    }

    /// El backend de álgebra.
    pub fn accel(&self) -> &Arc<Accel> {
        &self.accel
    }

    /// Los tensores del modelo.
    pub fn store(&self) -> &dyn TensorStore {
        self.store.as_ref()
    }

    fn compiled(&self) -> Option<Arc<Compiled>> {
        self.compiled.read().unwrap_or_else(|e| e.into_inner()).clone()
    }

    fn compile(&mut self, graph: &Json, fuse: bool) -> GraphResult<()> {
        let native = self.accel.kernel() == accel::Kernel::Native;
        let out = compile_graph(self.store.as_ref(), graph, fuse, native)?;
        self.vocab_size = out.vocab_size;
        self.hidden_size = out.hidden_size;
        self.logits_size = out.logits_size;
        self.embed_scale = out.embed_scale;
        self.attention_heads = out.attention_heads;
        self.attention_dims = out.attention_dims;
        self.fused_linears = out.fused_linears;
        self.mapped_bytes = out.mapped_bytes;
        self.parameter_count = self.store.parameter_count();
        self.embed_name = out.embed_name;
        *self.compiled.write().unwrap_or_else(|e| e.into_inner()) = Some(Arc::new(out.compiled));
        Ok(())
    }

    fn stop_token_ids(&self) -> HashSet<u32> {
        let mut ids: HashSet<u32> = match self.config.get("eos_token_ids") {
            Some(Json::Array(items)) => items.iter().filter_map(Json::as_i64).map(|v| v as u32).collect(),
            _ => HashSet::new(),
        };
        if let Some(tokenizer) = &self.tokenizer {
            if let Some(eos) = tokenizer.eos_token_id() {
                ids.insert(eos);
            }
            for token in template_end_tokens(self.chat_template.as_deref().unwrap_or("")) {
                if let Some(id) = tokenizer.token_to_id(token) {
                    ids.insert(id);
                }
            }
        }
        ids
    }

    /// Ids de logit que el tokenizador no sabe decodificar (filas de relleno).
    fn undecodable_ids(&self) -> Vec<usize> {
        let Some(tokenizer) = &self.tokenizer else {
            return Vec::new();
        };
        (0..self.logits_size)
            .filter(|&index| u32::try_from(index).map_or(true, |id| tokenizer.id_to_token(id).is_none()))
            .collect()
    }

    /// Los ids que terminan una generación.
    pub fn stop_ids(&self) -> &HashSet<u32> {
        &self.stop_ids
    }

    // -- cálculo -------------------------------------------------------

    /// Una [`GraphCache`] vacía para una secuencia de este modelo.
    pub fn new_cache(&self) -> GraphCache {
        self.cache_with(self.accel.kernel() == accel::Kernel::Native)
    }

    fn cache_with(&self, half: bool) -> GraphCache {
        let mut cache = GraphCache::new(&self.attention_heads, Some(&self.attention_dims)).expect("one dim per slot");
        if half {
            cache.slots = self
                .attention_heads
                .iter()
                .map(|&heads| SlotRows::new(heads, true))
                .collect();
        }
        cache.owner = Some(self.owner);
        cache
    }

    fn check_cache(&self, cache: &GraphCache) -> GraphResult<()> {
        if cache.owner.is_some_and(|owner| owner != self.owner) {
            return value_err("the cache belongs to another model");
        }
        let (heads, dims) = cache.layout();
        if heads != self.attention_heads || dims.is_some_and(|d| *d != self.attention_dims) {
            return value_err("the cache does not match this model's attention layers");
        }
        if cache.tokens.len() != cache.length {
            return value_err("the cache tokens do not match its length");
        }
        Ok(())
    }

    fn check_token(&self, token_id: u32) -> GraphResult<()> {
        if token_id as usize >= self.vocab_size {
            return value_err(format!(
                "token id {token_id} is outside the vocabulary (0..{})",
                self.vocab_size as i64 - 1
            ));
        }
        Ok(())
    }

    fn embedding(&self, token_id: u32, compiled: &Compiled) -> GraphResult<Vec<f64>> {
        self.check_token(token_id)?;
        let row = match &compiled.embed_matrix {
            Some(matrix) => matrix.row(token_id as usize)?,
            None => self.store.row(&self.embed_name, token_id as usize)?,
        };
        Ok(match self.embed_scale {
            Some(scale) => row.iter().map(|v| v * scale).collect(),
            None => row,
        })
    }

    fn live(&self) -> GraphResult<Arc<Compiled>> {
        match self.compiled() {
            Some(compiled) if !self.closed.load(Ordering::SeqCst) => Ok(compiled),
            _ => value_err("the model is closed"),
        }
    }

    fn env(compiled: &Compiled, x: Vec<f64>) -> Vec<Vec<f64>> {
        let mut env = vec![Vec::new(); compiled.slots];
        env[0] = x;
        env
    }

    /// Descansa lo que toca por el trabajo hecho desde `started`, cuando se
    /// juntan [`WORK_SPELL`] de trabajo.
    fn pause(&self, started: Instant) {
        if self.rest <= 0.0 {
            return;
        }
        let spell = started.elapsed().as_nanos() as u64;
        let worked = self.worked.fetch_add(spell, Ordering::Relaxed) + spell;
        if u128::from(worked) >= WORK_SPELL.as_nanos() {
            self.worked.store(0, Ordering::Relaxed);
            std::thread::sleep(Duration::from_nanos(worked).mul_f64(self.rest));
        }
    }

    /// Pasa `token_ids` tras los tokens de `cache`, sin logits: lo mismo que
    /// un paso por token, bit a bit, de [`PREFILL_BATCH`] en
    /// [`PREFILL_BATCH`] (las operaciones `linear` y `attention` corren una
    /// vez por lote).
    ///
    /// Una generación no lo necesita: lee su prompt ella misma.
    pub fn prefill(&self, token_ids: &[u32], cache: &mut GraphCache) -> GraphResult<()> {
        self.prefill_with(token_ids, cache, |_, _| true).map(drop)
    }

    /// [`prefill`](Self::prefill) que se puede seguir y cancelar.
    ///
    /// Llama a `progress(leídos, total)` antes de cada bloque del modelo, varias
    /// veces por lote, y al terminar. Si devuelve `false`, para y da `false`: la caché
    /// conserva los lotes completos.
    pub fn prefill_with(
        &self,
        token_ids: &[u32],
        cache: &mut GraphCache,
        mut progress: impl FnMut(usize, usize) -> bool,
    ) -> GraphResult<bool> {
        self.check_batch(token_ids, cache)?;
        let mut read = 0;
        for chunk in token_ids.chunks(PREFILL_BATCH.max(1)) {
            let mut go = || progress(read, token_ids.len());
            if self.pass_one(chunk, cache, false, &mut go)?.is_none() {
                return Ok(false);
            }
            read += chunk.len();
        }
        Ok(progress(read, token_ids.len()))
    }

    /// Pasa `token_ids` y da los logits que siguen a cada uno: los mismos, bit
    /// a bit, que [`forward`](Self::forward) token a token.
    pub fn forward_batch(&self, token_ids: &[u32], cache: &mut GraphCache) -> GraphResult<Vec<Vec<f64>>> {
        self.check_batch(token_ids, cache)?;
        let start = cache.length;
        let mut logits = Vec::with_capacity(token_ids.len());
        for chunk in token_ids.chunks(PREFILL_BATCH.max(1)) {
            match self.pass_one(chunk, cache, true, &mut || true) {
                Ok(part) => logits.extend(part.unwrap_or_default()),
                Err(error) => {
                    cache.trim(start, Some(&self.attention_dims));
                    return Err(error);
                }
            }
        }
        Ok(logits)
    }

    fn check_batch(&self, token_ids: &[u32], cache: &GraphCache) -> GraphResult<()> {
        if cache.length + token_ids.len() > self.max_context {
            return value_err(format!(
                "the sequence exceeds max_context ({} tokens)",
                self.max_context
            ));
        }
        token_ids.iter().try_for_each(|&token_id| self.check_token(token_id))
    }

    /// [`pass`](Self::pass) de una sola secuencia.
    fn pass_one(
        &self,
        ids: &[u32],
        cache: &mut GraphCache,
        want_logits: bool,
        go: &mut dyn FnMut() -> bool,
    ) -> GraphResult<Option<Vec<Vec<f64>>>> {
        let mut turns = [Turn {
            ids,
            cache,
            want_logits,
        }];
        let result = self.pass(&mut turns, go)?;
        Ok(result.map(|mut logits| logits.pop().unwrap_or_default()))
    }

    /// Un lote: por secuencia, los logits de cada token (ninguno sin
    /// `want_logits`), o `None` si `go` devuelve `false` antes de algún bloque.
    /// Entonces, o si falla, las cachés quedan como estaban.
    fn pass(&self, turns: &mut [Turn<'_>], go: &mut dyn FnMut() -> bool) -> GraphResult<Option<Vec<Vec<Vec<f64>>>>> {
        let compiled = self.live()?;
        let accel = self.accel.as_ref();
        let positions: Vec<usize> = turns
            .iter()
            .flat_map(|turn| turn.cache.length..turn.cache.length + turn.ids.len())
            .collect();
        let result = (|| {
            let ids = turns.iter().flat_map(|turn| turn.ids);
            let mut xs = ids
                .map(|&id| self.embedding(id, &compiled))
                .collect::<GraphResult<Vec<_>>>()?;
            for ops in &compiled.blocks {
                if !go() {
                    return Ok(None);
                }
                let started = Instant::now();
                let mut envs: Vec<_> = xs.into_iter().map(|x| GraphModel::env(&compiled, x)).collect();
                run_ops(ops, &mut envs, &positions, turns, accel)?;
                xs = envs.into_iter().map(|mut env| std::mem::take(&mut env[0])).collect();
                self.pause(started);
            }
            // Solo las posiciones cuyos logits se piden: la cabeza es la matriz mayor.
            let wanted = turns.iter().flat_map(|turn| turn.ids.iter().map(|_| turn.want_logits));
            let (mut envs, mut places) = (Vec::new(), Vec::new());
            for ((x, &position), wanted) in xs.into_iter().zip(&positions).zip(wanted) {
                if wanted {
                    envs.push(GraphModel::env(&compiled, x));
                    places.push(position);
                }
            }
            if !envs.is_empty() {
                run_ops(&compiled.head, &mut envs, &places, turns, accel)?;
            }
            let mut logits = envs.iter_mut().map(|env| std::mem::take(&mut env[compiled.logits]));
            let counts = turns
                .iter()
                .map(|turn| if turn.want_logits { turn.ids.len() } else { 0 });
            Ok(Some(
                counts.map(|count| logits.by_ref().take(count).collect()).collect(),
            ))
        })();
        let done = matches!(result, Ok(Some(_)));
        for turn in turns {
            if done {
                turn.cache.length += turn.ids.len();
                turn.cache.tokens.extend_from_slice(turn.ids);
            } else {
                turn.cache.trim(turn.cache.length, Some(&self.attention_dims));
            }
        }
        result
    }

    /// Los logits del token que sigue a `token_id` en `position`
    /// (`position` debe ser `cache.length`).
    pub fn forward(&self, token_id: u32, position: usize, cache: &mut GraphCache) -> GraphResult<Vec<f64>> {
        if position != cache.length {
            return value_err(format!(
                "position {position} does not follow the cache ({} tokens)",
                cache.length
            ));
        }
        self.check_batch(&[token_id], cache)?;
        let logits = self.pass_one(&[token_id], cache, true, &mut || true)?;
        Ok(logits.and_then(|mut logits| logits.pop()).unwrap_or_default())
    }

    // -- texto ---------------------------------------------------------

    fn need_tokenizer(&self) -> GraphResult<&GraphTokenizer> {
        self.tokenizer
            .as_deref()
            .ok_or_else(|| GraphError::Value(format!("{} has no tokenizer; pass token ids", py_repr(&self.name))))
    }

    /// Los ids de un prompt (los tokens de control del texto cuentan).
    pub fn encode(&self, prompt: &str) -> GraphResult<Vec<u32>> {
        let mut ids = self.need_tokenizer()?.encode(prompt)?;
        if self.add_bos_token {
            if let Some(bos) = self.bos_token_id {
                ids.insert(0, bos);
            }
        }
        Ok(ids)
    }

    /// Los ids del prompt de `messages` (un texto o una lista de
    /// `{"role", "content"}`) con la plantilla de chat; el texto de los
    /// mensajes nunca da tokens de control.
    pub fn encode_chat(&self, messages: &Json, enable_thinking: bool, system: Option<&str>) -> GraphResult<Vec<u32>> {
        let chat = GraphChatOptions {
            enable_thinking,
            system: system.map(str::to_string),
            ..GraphChatOptions::default()
        };
        self.encode_chat_with(messages, &chat)
    }

    /// Si `enable_thinking` cambia algo: hay modelos que nunca razonan, o que siempre lo hacen.
    /// En los demás la opción no tiene efecto.
    ///
    /// En Qwen3 depende del modelo: los de 2507 y Qwen3-Coder no dejan elegir.
    pub fn thinking_switch(&self) -> bool {
        matches!(self.chat_template.as_deref(), Some("qwen3" | "deepseek" | "seed-oss"))
            && self.config.get("thinking_switch") != Some(&Json::Bool(false))
    }

    /// Como [`encode_chat`](Self::encode_chat), con todas las opciones. Con las plantillas
    /// de [`TOOL_TEMPLATES`], los mensajes pueden llevar `tool_calls` y ser de rol `tool`.
    pub fn encode_chat_with(&self, messages: &Json, chat: &GraphChatOptions) -> GraphResult<Vec<u32>> {
        let (enable_thinking, system) = (chat.enable_thinking, chat.system.as_deref());
        let tokenizer = self.need_tokenizer()?;
        let Some(template) = self.chat_template.as_deref() else {
            return value_err(format!("{} has no chat template; use generate()", py_repr(&self.name)));
        };
        if !chat.tools.is_empty() {
            if !TOOL_TEMPLATES.contains(&template) {
                return value_err(format!("the {template} chat template does not support tools"));
            }
            tools::check_tools(&chat.tools).map_err(GraphError::Value)?;
        }
        let bos = if self.add_bos_token { self.bos_token_id } else { None };
        let mut ids = match template {
            "qwen3" => {
                let GraphTokenizer::Bpe(bpe) = tokenizer else {
                    return Err(GraphError::Type("the qwen3 chat template needs a BPE tokenizer".into()));
                };
                let list = match messages {
                    Json::Str(content) => vec![crate::obj!("role" => "user", "content" => content.as_str())],
                    Json::Array(items) => items.clone(),
                    _ => return Err(GraphError::Type("messages must be a sequence of mappings".into())),
                };
                let options = ChatOptions {
                    add_generation_prompt: true,
                    enable_thinking: enable_thinking || !self.thinking_switch(),
                    system: system.map(str::to_string),
                    tools: chat.tools.clone(),
                };
                bpe.encode_chat(&list, &options)?
            }
            "chatml" => encode_chatml(tokenizer, messages, system)?,
            "phi3" => encode_phi3(tokenizer, messages, system)?,
            "deepseek" => encode_deepseek(tokenizer, messages, system, enable_thinking)?,
            "seed-oss" => return encode_seed(tokenizer, messages, chat),
            t if MISTRAL_TEMPLATES.contains(&t) => encode_mistral(tokenizer, messages, system, t)?,
            "gemma" => return encode_gemma(tokenizer, messages, system, bos),
            _ => return encode_llama3(tokenizer, messages, system, self.bos_token_id),
        };
        if let Some(bos) = bos {
            ids.insert(0, bos);
        }
        Ok(ids)
    }

    /// Las opciones de `options` completadas con [`defaults`](Self::defaults).
    pub fn options(&self, options: &GenerateOptions) -> GenerateOptions {
        options.or(&self.defaults)
    }

    /// Genera a partir de unos ids: un iterador de trozos de texto.
    ///
    /// Las posiciones en que el prompt empieza como una generación anterior no se
    /// vuelven a leer: el modelo guarda las últimas conversaciones, que entre
    /// todas ocupan como mucho lo que una de `max_context` tokens. `cache` (una
    /// [`new_cache`](Self::new_cache) de este modelo) usa en su lugar la de quien
    /// llama.
    ///
    /// Las generaciones que coinciden, en varios hilos, se calculan en un mismo
    /// lote. El texto es siempre el mismo que sin nada de esto, bit a bit.
    pub fn stream_ids<'c, M: Deref<Target = GraphModel>>(
        model: M,
        prompt_ids: Vec<u32>,
        cache: Option<&'c mut GraphCache>,
        options: &GenerateOptions,
    ) -> GraphResult<GraphStream<'c, M>> {
        let options = model.options(options);
        let cache = match cache {
            Some(cache) => CacheSlot::Borrowed(cache),
            None => CacheSlot::Pooled(shared::Pooled::new(&model)),
        };
        GraphStream::new(model, prompt_ids, cache, &options)
    }

    /// Trozos de texto que continúan `prompt` (ver [`stream_ids`](Self::stream_ids)).
    ///
    /// Opciones: `max_tokens`, `temperature` (0 = voraz), `top_k`, `top_p`,
    /// `repeat_penalty`, `stop` y `seed`; las que faltan salen de
    /// `generation` del `model.json`. La generación termina en un token de
    /// fin, en `max_tokens`, en `max_context` o antes de un texto de `stop`.
    pub fn stream<'c>(
        &self,
        prompt: &str,
        cache: Option<&'c mut GraphCache>,
        options: &GenerateOptions,
    ) -> GraphResult<GraphStream<'c, &Self>> {
        let ids = self.encode(prompt)?;
        GraphModel::stream_ids(self, ids, cache, options)
    }

    /// El texto que continúa `prompt`.
    pub fn generate(
        &self,
        prompt: &str,
        cache: Option<&mut GraphCache>,
        options: &GenerateOptions,
    ) -> GraphResult<String> {
        self.stream(prompt, cache, options)?.collect()
    }

    /// La respuesta del asistente a `messages`, trozo a trozo.
    ///
    /// Con herramientas, las llamadas van en el texto como las escribe el modelo:
    /// [`ToolCallParser`] las separa.
    pub fn stream_chat<'c>(
        &self,
        messages: &Json,
        chat: &GraphChatOptions,
        cache: Option<&'c mut GraphCache>,
        options: &GenerateOptions,
    ) -> GraphResult<GraphStream<'c, &Self>> {
        let ids = self.encode_chat_with(messages, chat)?;
        GraphModel::stream_ids(self, ids, cache, options)
    }

    /// La respuesta del asistente a `messages` (ver [`stream_chat`](Self::stream_chat)).
    pub fn chat(
        &self,
        messages: &Json,
        chat: &GraphChatOptions,
        cache: Option<&mut GraphCache>,
        options: &GenerateOptions,
    ) -> GraphResult<String> {
        self.stream_chat(messages, chat, cache, options)?.collect()
    }

    /// Cierra el fichero de pesos y libera las matrices (idempotente).
    pub fn close(&self) {
        self.closed.store(true, Ordering::SeqCst);
        self.compiled.write().unwrap_or_else(|e| e.into_inner()).take();
        self.conversations.close();
        self.draft.lock().unwrap_or_else(|e| e.into_inner()).take();
        if self.owns_store {
            self.store.close();
        }
    }

    /// `true` tras [`close`](Self::close).
    pub fn is_closed(&self) -> bool {
        self.closed.load(Ordering::SeqCst)
    }
}

impl Drop for GraphModel {
    fn drop(&mut self) {
        if self.owns_store {
            self.store.close();
        }
    }
}

/// Opciones de chat: `enable_thinking` (por defecto `true`), un prompt de sistema y las
/// herramientas que puede pedir el modelo.
#[derive(Clone, Debug)]
pub struct GraphChatOptions {
    /// Sin efecto en los modelos que no dejan elegir (ver [`GraphModel::thinking_switch`]).
    pub enable_thinking: bool,
    pub system: Option<String>,
    /// En el formato de OpenAI (ver [`crate::tools`]); solo con las plantillas de
    /// [`TOOL_TEMPLATES`].
    pub tools: Vec<Json>,
}

impl Default for GraphChatOptions {
    fn default() -> Self {
        GraphChatOptions {
            enable_thinking: true,
            system: None,
            tools: Vec::new(),
        }
    }
}

/// La caché de una generación.
enum CacheSlot<'c> {
    /// De las que guarda el modelo.
    Pooled(shared::Pooled),
    /// La de quien llama.
    Borrowed(&'c mut GraphCache),
}

impl CacheSlot<'_> {
    fn get(&mut self) -> &mut GraphCache {
        match self {
            CacheSlot::Pooled(cache) => cache.get(),
            CacheSlot::Borrowed(cache) => cache,
        }
    }
}

/// El generador de texto de un [`GraphModel`]: cada
/// elemento es un trozo de texto. Tras agotarse dice el motivo del final y
/// los tokens contados.
pub struct GraphStream<'c, M: Deref<Target = GraphModel>> {
    model: M,
    cache: CacheSlot<'c>,
    seat: shared::Seat,
    prompt_ids: Vec<u32>,
    tokens: Vec<u32>,
    remaining: usize,
    temperature: f64,
    top_k: Option<i64>,
    top_p: Option<f64>,
    repeat_penalty: Option<f64>,
    stops: Vec<String>,
    holdback: usize,
    rng: PyRandom,
    decoder: Option<Utf8StreamDecoder>,
    pending: String,
    started: bool,
    done: bool,
    /// `"stop"`, `"length"` o `"cancelled"` ([`read_prompt`](Self::read_prompt)).
    pub finish_reason: &'static str,
    pub prompt_tokens: usize,
    pub completion_tokens: usize,
    /// Posiciones del prompt reutilizadas de la caché.
    pub cached_tokens: usize,
    /// Tokens propuestos, por repetición o por el borrador, y cuántos eligió el modelo.
    pub proposed_tokens: usize,
    pub accepted_tokens: usize,
    lookup: Lookup,
    draft: Option<draft::Draft>,
    /// Propuestas ya calculadas: el token y los logits que lo siguen.
    ready: VecDeque<(u32, Vec<f64>)>,
    /// Tamaño y aciertos de la última propuesta por repetición, y lo que tardó el último
    /// lote.
    lookup_size: usize,
    hits: usize,
    seconds: f64,
}

/// Divide por `penalty` los logits positivos, y multiplica los demás, de los últimos
/// [`REPEAT_WINDOW`] tokens de `tokens` seguidos de `more`.
fn penalize(logits: &mut [f64], tokens: &[u32], more: &[u32], penalty: f64) {
    if penalty == 0.0 || penalty == 1.0 {
        return;
    }
    let recent = more.iter().rev().chain(tokens.iter().rev()).take(REPEAT_WINDOW);
    for index in recent.copied().collect::<HashSet<u32>>() {
        if let Some(value) = logits.get_mut(index as usize) {
            *value = if *value > 0.0 {
                *value / penalty
            } else {
                *value * penalty
            };
        }
    }
}

/// Propone los tokens que siguieron antes a los últimos escritos.
struct Lookup {
    /// Tokens como mucho por propuesta; 0 no propone.
    max: usize,
    size: usize,
    /// Tokens que faltan para volver a proponer y los de la próxima pausa.
    wait: usize,
    pause: usize,
}

impl Lookup {
    fn new(max: usize) -> Lookup {
        let max = max.min(PREFILL_BATCH - 1);
        Lookup {
            max,
            size: max.min(4),
            wait: 0,
            pause: 1,
        }
    }

    /// Hasta `limit` tokens que pueden seguir a `tokens`.
    fn propose(&mut self, tokens: &[u32], limit: usize) -> Vec<u32> {
        let size = self.size.min(limit);
        if size == 0 {
            return Vec::new();
        }
        if self.wait > 0 {
            self.wait -= 1;
            return Vec::new();
        }
        for gram in LOOKUP_GRAMS {
            let Some(split) = tokens.len().checked_sub(gram) else {
                continue;
            };
            let (before, last) = (&tokens[..tokens.len() - 1], &tokens[split..]);
            if let Some(at) = before.windows(gram).rposition(|group| group == last) {
                return tokens[at + gram..].iter().take(size).copied().collect();
            }
        }
        Vec::new()
    }

    /// Ajusta la próxima propuesta a los aciertos de esta.
    fn learn(&mut self, proposed: usize, accepted: usize) {
        if accepted == 0 {
            self.wait = self.pause;
            self.pause = (2 * self.pause).min(LOOKUP_MAX_PAUSE);
            self.size = 2.min(self.max);
        } else {
            self.pause = 1;
            self.size = if accepted == proposed {
                2 * proposed
            } else {
                accepted + 1
            }
            .min(self.max);
        }
    }
}

impl<'c, M: Deref<Target = GraphModel>> GraphStream<'c, M> {
    fn new(model: M, prompt_ids: Vec<u32>, cache: CacheSlot<'c>, options: &GenerateOptions) -> GraphResult<Self> {
        let max_tokens = options.max_tokens.unwrap_or(256);
        if max_tokens < 0 {
            return value_err("max_tokens must not be negative");
        }
        if prompt_ids.is_empty() {
            return value_err("the prompt has no tokens");
        }
        if prompt_ids.len() > model.max_context {
            return value_err(format!(
                "the prompt has {} tokens; max_context is {}",
                prompt_ids.len(),
                model.max_context
            ));
        }
        if let Some(penalty) = options.repeat_penalty {
            if penalty.is_nan() || penalty <= 0.0 {
                return value_err("repeat_penalty must be positive");
            }
        }
        if let CacheSlot::Borrowed(cache) = &cache {
            model.check_cache(cache)?;
        }
        for &token_id in &prompt_ids {
            model.check_token(token_id)?;
        }
        let stops: Vec<String> = options
            .stop
            .iter()
            .flatten()
            .filter(|text| !text.is_empty())
            .cloned()
            .collect();
        let holdback = stops.iter().map(|text| text.chars().count()).max().unwrap_or(1) - 1;
        let rng = match options.seed {
            Some(seed) => PyRandom::from_i64(seed),
            None => PyRandom::new(None),
        };
        let decoder = model.tokenizer.as_ref().map(|_| Utf8StreamDecoder::new());
        let lookup = Lookup::new(model.lookup);
        let draft = draft::Draft::new(&model, prompt_ids.len());
        Ok(GraphStream {
            prompt_tokens: prompt_ids.len(),
            tokens: prompt_ids.clone(),
            prompt_ids,
            seat: shared::Seat::new(&model),
            model,
            cache,
            remaining: max_tokens as usize,
            temperature: options.temperature.unwrap_or(0.8),
            top_k: options.top_k,
            top_p: options.top_p,
            repeat_penalty: options.repeat_penalty,
            stops,
            holdback,
            rng,
            decoder,
            pending: String::new(),
            started: false,
            done: false,
            finish_reason: "length",
            completion_tokens: 0,
            cached_tokens: 0,
            proposed_tokens: 0,
            accepted_tokens: 0,
            lookup,
            draft,
            ready: VecDeque::new(),
            lookup_size: 0,
            hits: 0,
            seconds: 0.0,
        })
    }

    /// Lee ya el prompt, en lugar de al pedir el primer trozo, llamando a
    /// `progress(leídos, total)` como [`GraphModel::prefill_with`] (sin contar
    /// las posiciones reutilizadas).
    ///
    /// Si `progress` devuelve `false`, da `false` y la generación termina con
    /// `finish_reason` `"cancelled"`; la caché conserva lo leído. Una vez
    /// empezada la generación no hace nada.
    pub fn read_prompt(&mut self, progress: impl FnMut(usize, usize) -> bool) -> GraphResult<bool> {
        if self.started || self.done {
            return Ok(!self.done);
        }
        self.started = true;
        if self.remaining == 0 {
            self.done = true;
            return Ok(true);
        }
        let read = self.start(progress);
        if !matches!(read, Ok(true)) {
            self.done = true;
        }
        if let Ok(false) = read {
            self.finish_reason = "cancelled";
        }
        read
    }

    /// Los ids del prompt y de la respuesta hasta ahora.
    pub fn tokens(&self) -> &[u32] {
        &self.tokens
    }

    /// Consume el generador y devuelve el texto completo.
    pub fn text(&mut self) -> GraphResult<String> {
        let mut text = String::new();
        for piece in self.by_ref() {
            text.push_str(&piece?);
        }
        Ok(text)
    }

    /// Lee el prompt; `false` si se canceló.
    fn start(&mut self, mut progress: impl FnMut(usize, usize) -> bool) -> GraphResult<bool> {
        let ids = &self.prompt_ids;
        if let CacheSlot::Pooled(pooled) = &mut self.cache {
            pooled.find(ids);
        }
        let cache = self.cache.get();
        let (held, end) = (cache.common_prefix(ids).min(ids.len() - 1), ids.len() - 1);
        cache.truncate(held)?;
        self.cached_tokens = held;
        let (mut read, total) = (0, end - held);
        for chunk in ids[held..end].chunks(PREFILL_BATCH) {
            let mut go = || progress(read, total);
            if self.seat.pass(&self.model, chunk, cache, false, &mut go)?.is_none() {
                return Ok(false);
            }
            read += chunk.len();
        }
        Ok(progress(read, total))
    }

    /// Los logits que siguen al último token: los ya calculados, si era el
    /// propuesto, o los de un paso, con las propuestas que haya para después.
    fn logits(&mut self) -> GraphResult<Vec<f64>> {
        let last = *self.tokens.last().expect("the prompt has tokens");
        if let Some((token, logits)) = self.ready.pop_front() {
            if token == last {
                self.accepted_tokens += 1;
                self.hits += 1;
                return Ok(logits);
            }
            self.settle()?;
        }
        if self.lookup_size > 0 {
            self.lookup.learn(self.lookup_size, self.hits);
        } else if let Some(draft) = &mut self.draft {
            draft.learn(self.seconds, self.hits + 1);
        }
        (self.lookup_size, self.hits) = (0, 0);
        // `remaining` son los tokens que aún se pueden pedir después de este.
        let limit = self.remaining.min(self.model.max_context - self.tokens.len());
        let mut draft = self.lookup.propose(&self.tokens, limit);
        self.lookup_size = draft.len();
        // Con otras generaciones, los lotes ya van llenos, y el borrador las haría esperar.
        let alone = self.draft.is_some() && self.seat.alone();
        if let (true, true, Some(small)) = (draft.is_empty(), alone, &mut self.draft) {
            let choice = draft::Choice {
                temperature: self.temperature,
                repeat_penalty: self.repeat_penalty,
            };
            draft = small.propose(&self.model, &self.tokens, limit, &choice);
        }
        self.proposed_tokens += draft.len();
        let cache = self.cache.get();
        let batch: Vec<u32> = std::iter::once(last).chain(draft.iter().copied()).collect();
        let started = Instant::now();
        let logits = self.seat.pass(&self.model, &batch, cache, true, &mut || true)?;
        self.seconds = started.elapsed().as_secs_f64();
        if alone {
            self.model.times.measure(batch.len(), self.seconds);
        }
        let mut logits = logits.unwrap_or_default().into_iter();
        let first = logits.next().unwrap_or_default();
        self.ready = draft.into_iter().zip(logits).collect();
        Ok(first)
    }

    /// Deja el sitio en los lotes y quita de la caché las propuestas sin usar.
    fn finish(&mut self) -> GraphResult<()> {
        self.done = true;
        self.draft = None;
        self.seat.leave();
        self.settle()
    }

    /// Quita de la caché las propuestas que no se usaron.
    fn settle(&mut self) -> GraphResult<()> {
        self.ready.clear();
        let cache = self.cache.get();
        cache.truncate(cache.common_prefix(&self.tokens))
    }

    fn sample(&mut self, mut logits: Vec<f64>) -> u32 {
        for &index in &self.model.blocked_ids {
            if index < logits.len() {
                logits[index] = f64::NEG_INFINITY;
            }
        }
        if let Some(penalty) = self.repeat_penalty {
            penalize(&mut logits, &self.tokens, &[], penalty);
        }
        if self.temperature <= 0.0 {
            return accel::argmax(&logits) as u32;
        }
        let mut probabilities = self.model.accel.softmax(&logits);
        let options = SampleOptions {
            temperature: self.temperature,
            top_k: self.top_k,
            top_p: self.top_p,
            ..SampleOptions::default()
        };
        sample_token(&mut probabilities, &mut self.rng, &options) as u32
    }

    fn advance(&mut self) -> GraphResult<Option<String>> {
        if self.done {
            return Ok(None);
        }
        self.read_prompt(|_, _| true)?;
        if self.done {
            return Ok(None);
        }
        while self.remaining > 0 {
            self.remaining -= 1;
            if self.tokens.len() >= self.model.max_context {
                self.remaining = 0;
                break;
            }
            let logits = self.logits()?;
            let token = self.sample(logits);
            if self.model.stop_ids.contains(&token) {
                self.finish_reason = "stop";
                self.remaining = 0;
                break;
            }
            self.tokens.push(token);
            self.completion_tokens += 1;
            let Some(decoder) = self.decoder.as_mut() else {
                continue;
            };
            let tokenizer = self.model.tokenizer.as_ref().expect("a decoder needs a tokenizer");
            let data = tokenizer.token_bytes(token, false)?;
            self.pending.push_str(&decoder.decode(&data));
            if !self.stops.is_empty() {
                let cut = self
                    .stops
                    .iter()
                    .filter_map(|text| self.pending.find(text.as_str()))
                    .min();
                if let Some(cut) = cut {
                    self.finish_reason = "stop";
                    self.finish()?;
                    let piece = self.pending[..cut].to_string();
                    self.pending.clear();
                    return Ok((!piece.is_empty()).then_some(piece));
                }
                let count = self.pending.chars().count();
                if count > self.holdback {
                    let ready = count - self.holdback;
                    let split = self
                        .pending
                        .char_indices()
                        .nth(ready)
                        .map_or(self.pending.len(), |(i, _)| i);
                    let rest = self.pending.split_off(split);
                    return Ok(Some(std::mem::replace(&mut self.pending, rest)));
                }
            } else if !self.pending.is_empty() {
                return Ok(Some(std::mem::take(&mut self.pending)));
            }
        }
        self.finish()?;
        if let Some(decoder) = self.decoder.as_mut() {
            self.pending.push_str(&decoder.flush());
        }
        let piece = std::mem::take(&mut self.pending);
        Ok((!piece.is_empty()).then_some(piece))
    }
}

impl<M: Deref<Target = GraphModel>> Iterator for GraphStream<'_, M> {
    type Item = GraphResult<String>;

    fn next(&mut self) -> Option<Self::Item> {
        match self.advance() {
            Ok(piece) => piece.map(Ok),
            Err(error) => {
                self.done = true;
                Some(Err(error))
            }
        }
    }
}

// ------------------------------------------------------------ backend

/// Un [`GraphModel`] como backend de `LanguageModel` (`crate::llm`).
///
/// `defaults` son las opciones de generación de las llamadas que no las
/// dan; `usage` cuenta tokens reales. Sin `cache`, el modelo recuerda las últimas
/// conversaciones (ver [`GraphModel::stream_ids`]).
#[derive(Clone)]
pub struct GraphBackend {
    pub model: Arc<GraphModel>,
    pub defaults: GenerateOptions,
    /// `enable_thinking` por defecto de las llamadas de chat (`true`).
    pub enable_thinking: bool,
}

impl GraphBackend {
    /// Nombre del backend.
    pub const NAME: &'static str = "wsbuilder-graph";

    pub fn new(model: Arc<GraphModel>, defaults: GenerateOptions) -> GraphBackend {
        GraphBackend {
            model,
            defaults,
            enable_thinking: true,
        }
    }

    /// Carga el modelo de `path` (un `model.json`, su directorio o un GGUF).
    pub fn load(path: impl AsRef<Path>, defaults: GenerateOptions) -> GraphResult<GraphBackend> {
        Ok(GraphBackend::new(
            Arc::new(GraphModel::load(path, &GraphModelOptions::default())?),
            defaults,
        ))
    }

    fn options(&self, options: &GenerateOptions) -> GenerateOptions {
        options.or(&self.defaults)
    }

    fn run(&self, ids: Vec<u32>, options: &GenerateOptions, cache: Option<&mut GraphCache>) -> GraphResult<Completion> {
        let mut stream = GraphModel::stream_ids(&*self.model, ids, cache, &self.options(options))?;
        let text = stream.text()?;
        Ok(Completion {
            text,
            finish_reason: stream.finish_reason,
            usage: Usage {
                prompt_tokens: stream.prompt_tokens,
                completion_tokens: stream.completion_tokens,
                total_tokens: stream.prompt_tokens + stream.completion_tokens,
            },
        })
    }

    /// Completa `prompt`.
    pub fn complete(
        &self,
        prompt: &str,
        options: &GenerateOptions,
        cache: Option<&mut GraphCache>,
    ) -> GraphResult<Completion> {
        self.run(self.model.encode(prompt)?, options, cache)
    }

    /// Completa `prompt` en streaming.
    pub fn complete_stream(
        &self,
        prompt: &str,
        options: &GenerateOptions,
    ) -> GraphResult<GraphStream<'static, Arc<GraphModel>>> {
        let ids = self.model.encode(prompt)?;
        GraphModel::stream_ids(self.model.clone(), ids, None, &self.options(options))
    }

    fn chat_ids(&self, messages: &Json, enable_thinking: Option<bool>, system: Option<&str>) -> GraphResult<Vec<u32>> {
        self.model
            .encode_chat(messages, enable_thinking.unwrap_or(self.enable_thinking), system)
    }

    /// Responde a `messages`.
    pub fn chat(
        &self,
        messages: &Json,
        enable_thinking: Option<bool>,
        system: Option<&str>,
        options: &GenerateOptions,
        cache: Option<&mut GraphCache>,
    ) -> GraphResult<Completion> {
        self.run(self.chat_ids(messages, enable_thinking, system)?, options, cache)
    }

    /// Responde a `messages` en streaming.
    pub fn chat_stream(
        &self,
        messages: &Json,
        enable_thinking: Option<bool>,
        system: Option<&str>,
        options: &GenerateOptions,
    ) -> GraphResult<GraphStream<'static, Arc<GraphModel>>> {
        let ids = self.chat_ids(messages, enable_thinking, system)?;
        GraphModel::stream_ids(self.model.clone(), ids, None, &self.options(options))
    }

    /// Lo que escribe el modelo cuando puede llamar a `tools`, y quien separa las llamadas.
    pub(crate) fn chat_tools(
        &self,
        messages: &Json,
        tools: &[Json],
        options: &GenerateOptions,
    ) -> GraphResult<(GraphStream<'static, Arc<GraphModel>>, ToolCallParser)> {
        let chat = GraphChatOptions {
            enable_thinking: self.enable_thinking,
            system: None,
            tools: tools.to_vec(),
        };
        let ids = self.model.encode_chat_with(messages, &chat)?;
        let template = self.model.chat_template.as_deref().unwrap_or("");
        let Some(parser) = ToolCallParser::new(template, tools) else {
            return value_err(format!("the {template} chat template does not support tools"));
        };
        let stream = GraphModel::stream_ids(self.model.clone(), ids, None, &self.options(options))?;
        Ok((stream, parser))
    }

    /// Cierra el modelo.
    pub fn close(&self) {
        self.model.close();
    }
}
