//! Modelos de lenguaje: importarlos, guardarlos, descargarlos y ejecutarlos.
//!
//! Los modelos son ficheros NDJSON de wsbuilder ([`crate::ndjson_model`]),
//! grafos ([`crate::graph`]: un `model.json` y los ficheros que nombra) o
//! ficheros GGUF, que se ejecutan tal cual. Tres piezas independientes:
//!
//! * [`ModelStore`] guarda modelos en un directorio, cada uno con un
//!   `manifest.json` (nombre, formato, tamaño, SHA-256, origen y un resumen
//!   de sus metadatos). Los modelos se importan del disco, se descargan, se
//!   convierten, se exportan y se borran. Los ficheros safetensors se pueden
//!   guardar e inspeccionar, pero no ejecutar.
//! * [`download_file`] baja un fichero por HTTPS: reanudable, con tope de
//!   tamaño, verificado con un SHA-256 si se da, y sin pasar nunca el token a
//!   otro host en una redirección.
//! * [`LanguageModel`] ejecuta un modelo con un backend: los guardados corren
//!   en este proceso ([`NativeBackend`], [`GraphBackend`]); cualquier
//!   servidor con la API de OpenAI sirve con [`OpenAICompatibleBackend`].
//!
//! [`install_llm`] publica un almacén y sus modelos por HTTP, con un
//! `/v1/chat/completions` compatible con OpenAI.

use std::collections::HashMap;
use std::fmt;
use std::fs;
use std::io::{Read, Write};
use std::path::{Component, Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::mpsc;
use std::sync::{Arc, Mutex};
use std::time::Duration;

use crate::client::{HttpClient, ResponseBody, SendOptions};
use crate::graph::{load_tokenizer, read_graph_spec, GraphBackend, GraphError, GraphModel, GraphModelOptions};
use crate::graph_convert::{convert_to_graph, graph_tensors};
use crate::hash::Sha256;
use crate::http::{Headers, Request, Response};
use crate::ia::{IaError, NeuralNetwork};
use crate::ia_lm::{ByteLanguageModel, Completion, GenerateOptions, NativeBackend, BYTELM_ARCHITECTURE};
use crate::json::Json;
use crate::ndjson_model::{is_model_file, ModelFormatError, ModelReader, ModelWriter};
use crate::obj;
use crate::tools::{check_tools, ChatPiece, ToolCall};
use crate::unicode::py_repr;
use crate::weights::{detect_weights_format, open_weights, WeightsError, WeightsReader};

/// Las descargas mayores se rechazan salvo que se suba el tope.
pub const DEFAULT_MAX_DOWNLOAD_BYTES: u64 = 200 * 1024 * 1024 * 1024;
const CHUNK: usize = 1024 * 1024;
const MANIFEST: &str = "manifest.json";
const GRAPH_SPEC: &str = "model.json";
const MAX_REDIRECTS: usize = 10;

/// Formatos que se pueden cargar: un `.gguf`, un grafo (`model.json`,
/// cualquier `.json` de grafo o su directorio) y el NDJSON de wsbuilder.
pub const LOADABLE_FORMATS: [&str; 3] = ["gguf", "graph", "ndjson"];
const LOADABLE_REPR: &str = "('gguf', 'graph', 'ndjson')";
const WEIGHT_FORMATS: [&str; 2] = ["safetensors", "gguf"];

// ------------------------------------------------------------ errores

/// Errores de este módulo, con el nombre de su tipo
/// ([`kind`](Self::kind)).
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum LlmError {
    /// `ValueError` (y sus subclases `GraphFormatError`, `ModelFormatError`...).
    Value(String),
    /// `TypeError`.
    Type(String),
    /// `KeyError`: no hay tal modelo.
    Key(String),
    /// `FileNotFoundError`: el mensaje es la ruta.
    NotFound(String),
    /// `FileExistsError`.
    Exists(String),
    /// `NotImplementedError`.
    NotImplemented(String),
    /// `OSError`.
    Io(String),
    /// `DownloadError`.
    Download(String),
    /// `RuntimeError`.
    Runtime(String),
    /// `ConnectionError`.
    Connection(String),
}

impl LlmError {
    /// El nombre del tipo de error (`ValueError`, `KeyError`...).
    pub fn kind(&self) -> &'static str {
        match self {
            LlmError::Value(_) => "ValueError",
            LlmError::Type(_) => "TypeError",
            LlmError::Key(_) => "KeyError",
            LlmError::NotFound(_) => "FileNotFoundError",
            LlmError::Exists(_) => "FileExistsError",
            LlmError::NotImplemented(_) => "NotImplementedError",
            LlmError::Io(_) => "OSError",
            LlmError::Download(_) => "DownloadError",
            LlmError::Runtime(_) => "RuntimeError",
            LlmError::Connection(_) => "ConnectionError",
        }
    }

    /// El mensaje, sin el tipo.
    pub fn message(&self) -> &str {
        match self {
            LlmError::Value(m)
            | LlmError::Type(m)
            | LlmError::Key(m)
            | LlmError::NotFound(m)
            | LlmError::Exists(m)
            | LlmError::NotImplemented(m)
            | LlmError::Io(m)
            | LlmError::Download(m)
            | LlmError::Runtime(m)
            | LlmError::Connection(m) => m,
        }
    }

    /// `ValueError` y sus subclases: lo que una ruta HTTP responde con 400.
    fn is_value(&self) -> bool {
        matches!(self, LlmError::Value(_))
    }
}

impl fmt::Display for LlmError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.message())
    }
}

impl std::error::Error for LlmError {}

/// Resultado de este módulo.
pub type LlmResult<T> = Result<T, LlmError>;

impl From<GraphError> for LlmError {
    fn from(error: GraphError) -> Self {
        let message = error.to_string();
        match error {
            GraphError::Format(_) | GraphError::Value(_) => LlmError::Value(message),
            GraphError::Type(_) => LlmError::Type(message),
            GraphError::NotImplemented(_) => LlmError::NotImplemented(message),
            GraphError::Io(_) => LlmError::Io(message),
        }
    }
}

impl From<ModelFormatError> for LlmError {
    fn from(error: ModelFormatError) -> Self {
        LlmError::Value(error.to_string())
    }
}

impl From<WeightsError> for LlmError {
    fn from(error: WeightsError) -> Self {
        LlmError::Value(error.to_string())
    }
}

impl From<IaError> for LlmError {
    fn from(error: IaError) -> Self {
        let message = error.to_string();
        match error {
            IaError::Value(_) => LlmError::Value(message),
            IaError::Type(_) => LlmError::Type(message),
            _ => LlmError::Runtime(message),
        }
    }
}

fn io_error(error: std::io::Error, path: &Path) -> LlmError {
    let text = path.to_string_lossy();
    let message = match error.raw_os_error() {
        Some(code) => {
            let mut description = error.to_string();
            if let Some(i) = description.find(" (os error") {
                description.truncate(i);
            }
            format!("[Errno {code}] {description}: {}", py_repr(&text))
        }
        None => error.to_string(),
    };
    match error.kind() {
        std::io::ErrorKind::NotFound => LlmError::NotFound(message),
        std::io::ErrorKind::AlreadyExists => LlmError::Exists(message),
        _ => LlmError::Io(message),
    }
}

fn value<T>(message: impl Into<String>) -> LlmResult<T> {
    Err(LlmError::Value(message.into()))
}

// ------------------------------------------------------------ rutas

/// `$WSBUILDER_MODELS`, o `~/.cache/wsbuilder/models` (`$XDG_CACHE_HOME` si está definido).
pub fn default_model_root() -> PathBuf {
    if let Some(configured) = std::env::var_os("WSBUILDER_MODELS").filter(|v| !v.is_empty()) {
        let text = configured.to_string_lossy().into_owned();
        let expanded = match text.strip_prefix('~') {
            Some(rest) if rest.is_empty() || rest.starts_with('/') => format!("{}{rest}", home_dir().display()),
            _ => text,
        };
        return absolute(Path::new(&expanded));
    }
    let base = match std::env::var_os("XDG_CACHE_HOME").filter(|v| !v.is_empty()) {
        Some(base) => PathBuf::from(base),
        None => home_dir().join(".cache"),
    };
    base.join("wsbuilder").join("models")
}

fn home_dir() -> PathBuf {
    std::env::var_os("HOME")
        .filter(|v| !v.is_empty())
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from("/"))
}

/// `os.path.abspath`: absoluta y normalizada, sin resolver enlaces.
fn absolute(path: &Path) -> PathBuf {
    let joined = if path.is_absolute() {
        path.to_path_buf()
    } else {
        std::env::current_dir().unwrap_or_default().join(path)
    };
    let mut out = PathBuf::from("/");
    for component in joined.components() {
        match component {
            Component::ParentDir => {
                out.pop();
            }
            Component::Normal(part) => out.push(part),
            _ => {}
        }
    }
    out
}

/// `os.path.realpath`: resuelve los enlaces de la parte que existe.
fn realpath(path: &Path) -> PathBuf {
    let path = absolute(path);
    let mut existing = path.clone();
    let mut tail = Vec::new();
    loop {
        if let Ok(real) = fs::canonicalize(&existing) {
            let mut out = real;
            for part in tail.iter().rev() {
                out.push(part);
            }
            return out;
        }
        match (existing.file_name().map(|n| n.to_os_string()), existing.parent()) {
            (Some(name), Some(parent)) => {
                tail.push(name);
                existing = parent.to_path_buf();
            }
            _ => return path,
        }
    }
}

fn path_text(path: &Path) -> String {
    path.to_string_lossy().into_owned()
}

fn hex(bytes: &[u8]) -> String {
    bytes.iter().map(|b| format!("{b:02x}")).collect()
}

fn random_hex() -> String {
    let mut bytes = [0u8; 16];
    crate::crypto::random_bytes(&mut bytes);
    hex(&bytes)
}

// ------------------------------------------------------------ formatos

/// `"ndjson"` para un modelo de wsbuilder, `"safetensors"` o `"gguf"` para
/// esos ficheros de pesos, si no `"unknown"`.
pub fn detect_model_format(path: impl AsRef<Path>) -> &'static str {
    let path = path.as_ref();
    if is_model_file(path) {
        return "ndjson";
    }
    detect_weights_format(path).unwrap_or("unknown")
}

/// Un directorio, `model.json` o un `.json` cuyos primeros bytes nombran el formato de grafo.
fn is_graph_path(path: &Path) -> bool {
    if path.is_dir() || path.file_name().is_some_and(|n| n == GRAPH_SPEC) {
        return true;
    }
    if !path_text(path).to_lowercase().ends_with(".json") || !path.is_file() {
        return false;
    }
    let mut head = Vec::new();
    if fs::File::open(path)
        .and_then(|f| f.take(4096).read_to_end(&mut head))
        .is_err()
    {
        return false;
    }
    graph_mark(&head)
}

/// `"format"\s*:\s*"wsbuilder-graph"` en `data`.
fn graph_mark(data: &[u8]) -> bool {
    let key = b"\"format\"";
    let value = b"\"wsbuilder-graph\"";
    let space = |b: u8| matches!(b, b' ' | b'\t' | b'\n' | b'\r' | 0x0b | 0x0c);
    let mut start = 0;
    while let Some(found) = data[start..].windows(key.len()).position(|w| w == key) {
        let mut i = start + found + key.len();
        while i < data.len() && space(data[i]) {
            i += 1;
        }
        if i < data.len() && data[i] == b':' {
            i += 1;
            while i < data.len() && space(data[i]) {
                i += 1;
            }
            if data[i..].starts_with(value) {
                return true;
            }
        }
        start += found + 1;
    }
    false
}

fn path_format(path: &Path) -> &'static str {
    if is_graph_path(path) {
        "graph"
    } else {
        detect_model_format(path)
    }
}

/// El formato de `path`, que debe ser `format` si se da.
fn check_format(path: &Path, format: Option<&str>) -> LlmResult<&'static str> {
    if let Some(format) = format {
        if !LOADABLE_FORMATS.contains(&format) {
            return value(format!(
                "unknown format {}; use one of {LOADABLE_REPR}",
                py_repr(format)
            ));
        }
    }
    if fs::symlink_metadata(path).is_err() || !path.exists() {
        return Err(LlmError::NotFound(path_text(path)));
    }
    let actual = path_format(path);
    if let Some(format) = format {
        if actual != format {
            return value(format!(
                "{} is not a {format} model (it looks like {actual})",
                py_repr(&path_text(path))
            ));
        }
    }
    Ok(actual)
}

/// Un resumen de los metadatos de un fichero de modelo (solo su tamaño para otros ficheros).
pub fn summarize_model_file(path: impl AsRef<Path>) -> LlmResult<Json> {
    let path = path.as_ref();
    let kind = detect_model_format(path);
    if kind == "ndjson" {
        let reader = ModelReader::open(path)?;
        let summary = reader.summary();
        reader.close();
        return Ok(summary);
    }
    if WEIGHT_FORMATS.contains(&kind) {
        let reader = open_weights(path)?;
        let summary = reader.summary();
        reader.close();
        return Ok(summary?);
    }
    let size = fs::metadata(path).map_err(|e| io_error(e, path))?.len();
    Ok(obj!("format" => "unknown", "file_size" => size))
}

fn sha256_of(path: &Path) -> LlmResult<String> {
    let mut file = fs::File::open(path).map_err(|e| io_error(e, path))?;
    let mut digest = Sha256::new();
    let mut buffer = vec![0u8; CHUNK];
    loop {
        let n = file.read(&mut buffer).map_err(|e| io_error(e, path))?;
        if n == 0 {
            break;
        }
        digest.update(&buffer[..n]);
    }
    Ok(hex(&digest.finalize()))
}

/// `[^a-z0-9._-]+` → `-`, sin `-._` en los bordes; `"model"` si queda vacío.
fn slug(text: &str) -> String {
    let mut out = String::new();
    let mut run = false;
    for c in text.to_lowercase().chars() {
        if c.is_ascii_lowercase() || c.is_ascii_digit() || matches!(c, '.' | '_' | '-') {
            out.push(c);
            run = false;
        } else if !run {
            out.push('-');
            run = true;
        }
    }
    let trimmed = out.trim_matches(|c| matches!(c, '-' | '.' | '_'));
    let slug = if trimmed.is_empty() { "model" } else { trimmed };
    slug.chars().take(100).collect()
}

/// `^[a-z0-9][a-z0-9._-]{0,127}$`.
fn safe_id(text: &str) -> bool {
    let bytes = text.as_bytes();
    !bytes.is_empty()
        && bytes.len() <= 128
        && (bytes[0].is_ascii_lowercase() || bytes[0].is_ascii_digit())
        && bytes
            .iter()
            .all(|&b| b.is_ascii_lowercase() || b.is_ascii_digit() || matches!(b, b'.' | b'_' | b'-'))
}

fn is_sha256(text: &str) -> bool {
    text.len() == 64 && text.bytes().all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
}

fn safe_filename(name: &str) -> LlmResult<String> {
    let base = name
        .replace('\\', "/")
        .rsplit('/')
        .next()
        .unwrap_or_default()
        .to_string();
    if base.is_empty() || base == "." || base == ".." || base.starts_with('.') {
        return value(format!("unsafe file name {}", py_repr(name)));
    }
    Ok(base)
}

/// `os.path.splitext(name)[0]`.
fn split_ext(name: &str) -> &str {
    let lead = name.len() - name.trim_start_matches('.').len();
    match name[lead..].rfind('.') {
        Some(i) => &name[..lead + i],
        None => name,
    }
}

fn now() -> String {
    let stamp = crate::timeutil::iso_utc(crate::timeutil::now_unix().floor());
    format!("{}Z", &stamp[..19])
}

// ------------------------------------------------------------ grafos

/// Una referencia de `model.json` como nombre `a/b` normalizado; rechaza las que escapan.
fn relative_name(value: Option<&Json>, what: &str) -> LlmResult<String> {
    let Some(Json::Str(text)) = value.filter(|v| !matches!(v, Json::Str(s) if s.is_empty())) else {
        return self::value(format!("{what} must be a relative file name"));
    };
    let parts: Vec<&str> = text.split(['/', '\\']).collect();
    if text.starts_with('/')
        || parts
            .iter()
            .any(|p| p.is_empty() || *p == "." || *p == ".." || p.starts_with('.'))
    {
        return self::value(format!(
            "{what} {} must be a plain path inside the model directory",
            py_repr(text)
        ));
    }
    let name = parts.join("/");
    let folded = name.to_lowercase();
    if folded == GRAPH_SPEC || folded == MANIFEST {
        return self::value(format!("{what} {} uses a reserved file name", py_repr(text)));
    }
    Ok(name)
}

/// Los ficheros que nombra un `model.json` (los pesos primero).
fn graph_references(spec: &Json) -> LlmResult<Vec<String>> {
    let mut names = vec![relative_name(spec.get("weights"), "weights")?];
    if let Some(tokenizer) = spec.get("tokenizer").filter(|t| !t.is_null()) {
        names.push(relative_name(tokenizer.get("file"), "tokenizer.file")?);
    }
    let folded: std::collections::HashSet<String> = names.iter().map(|n| n.to_lowercase()).collect();
    if folded.len() != names.len() {
        return value("model.json references the same file twice");
    }
    Ok(names)
}

/// `directory/name` si su ruta real queda dentro de `directory`.
fn inside(directory: &Path, name: &str) -> LlmResult<PathBuf> {
    let mut path = directory.to_path_buf();
    for part in name.split('/') {
        path.push(part);
    }
    let root = realpath(directory);
    if !realpath(&path).starts_with(&root) {
        return value(format!("{} points outside the model directory", py_repr(name)));
    }
    Ok(path)
}

fn graph_spec_path(path: &Path) -> LlmResult<PathBuf> {
    let mut path = absolute(path);
    if path.is_dir() {
        path = path.join(GRAPH_SPEC);
    }
    if !path.is_file() {
        return Err(LlmError::NotFound(path_text(&path)));
    }
    Ok(path)
}

fn or_value(first: Option<&Json>, second: Option<&Json>) -> Json {
    first.filter(|v| v.truthy()).or(second).cloned().unwrap_or(Json::Null)
}

/// Valida un directorio de grafo sin ejecutarlo y lo resume:
/// `(resumen, tamaño, sha256 de model.json)`.
fn summarize_graph(directory: &Path) -> LlmResult<(Json, u64, String)> {
    let spec = read_graph_spec(directory.join(GRAPH_SPEC))?;
    let references = graph_references(&spec)?;
    let weights_path = inside(directory, &references[0])?;
    let malformed = |e: ModelFormatError| {
        LlmError::Value(format!(
            "the weights file {} is malformed: {e}",
            py_repr(&references[0])
        ))
    };
    let reader = ModelReader::open(&weights_path).map_err(malformed)?;
    let weights = reader.summary();
    let names: std::collections::HashSet<String> = reader.names().into_iter().map(str::to_string).collect();
    reader.close();
    let graph = spec.get("graph").cloned().unwrap_or(Json::Null);
    let count = graph.get("blocks").and_then(|b| b.get("count"));
    if !matches!(count, Some(Json::Int(n)) if *n >= 0 && *n as usize <= names.len()) {
        return value(format!(
            "graph.blocks.count must be an integer between 0 and the {} tensors of the weights",
            names.len()
        ));
    }
    let used = graph_tensors(&graph, Some(4 * names.len() + 64))?;
    if let Some(missing) = used.iter().find(|t| !names.contains(*t)) {
        return value(format!(
            "the weights have no tensor {} used by the graph",
            py_repr(missing)
        ));
    }
    if references.len() > 1 {
        let kind = spec
            .get("tokenizer")
            .and_then(|t| t.get("type"))
            .and_then(Json::as_str)
            .unwrap_or_default()
            .to_string();
        let path = inside(directory, &references[1])?;
        if let Err(error) = load_tokenizer(&kind, path) {
            let error = LlmError::from(error);
            if error.is_value() || matches!(error, LlmError::Type(_)) {
                return value(format!(
                    "the tokenizer {} is malformed: {error}",
                    py_repr(&references[1])
                ));
            }
            return Err(error);
        }
    }
    let mut files = Json::object();
    let mut size = 0u64;
    for name in std::iter::once(GRAPH_SPEC.to_string()).chain(references.iter().cloned()) {
        let path = inside(directory, &name)?;
        let length = fs::metadata(&path).map_err(|e| io_error(e, &path))?.len();
        size += length;
        files.set(&name, obj!("size" => length, "sha256" => sha256_of(&path)?));
    }
    let digest = files
        .get(GRAPH_SPEC)
        .and_then(|f| f.get("sha256"))
        .and_then(Json::as_str)
        .unwrap_or_default()
        .to_string();
    let empty = Json::object();
    let summary = obj!(
        "format" => "graph",
        "name" => or_value(spec.get("name"), weights.get("name")),
        "architecture" => or_value(spec.get("architecture"), weights.get("architecture")),
        "parameters" => weights.get("parameters").cloned().unwrap_or(Json::Null),
        "tensors" => weights.get("tensors").cloned().unwrap_or(Json::Null),
        "dtypes" => weights.get("dtypes").cloned().unwrap_or(Json::Null),
        "config" => or_value(spec.get("config"), Some(&empty)),
        "generation" => or_value(spec.get("generation"), Some(&empty)),
        "chat_template" => spec.get("chat_template").cloned().unwrap_or(Json::Null),
        "weights" => references[0].as_str(),
        "tokenizer" => references.get(1).map_or(Json::Null, |t| Json::from(t.as_str())),
        "files" => files,
    );
    Ok((summary, size, digest))
}

// ------------------------------------------------------------ descargas

/// Opciones de [`download_file`].
pub struct DownloadOptions<'a> {
    /// El SHA-256 que debe tener el fichero (64 hexadecimales).
    pub sha256: Option<String>,
    /// Cabeceras extra.
    pub headers: Vec<(String, String)>,
    /// Token bearer, solo para el primer host.
    pub token: Option<String>,
    /// Reanuda desde `destino.part` (solo con `sha256`).
    pub resume: bool,
    /// `progress(hechos, total)` según llegan los bytes.
    pub progress: Option<&'a (dyn Fn(u64, Option<u64>) + Sync)>,
    /// Plazo de cada operación de red, en segundos.
    pub timeout: f64,
    pub max_bytes: u64,
    /// Permite `http://` (solo para pruebas locales).
    pub allow_http: bool,
    /// `true` cancela la descarga.
    pub cancel: Option<&'a (dyn Fn() -> bool + Sync)>,
}

impl Default for DownloadOptions<'_> {
    fn default() -> Self {
        DownloadOptions {
            sha256: None,
            headers: Vec::new(),
            token: None,
            resume: true,
            progress: None,
            timeout: 60.0,
            max_bytes: DEFAULT_MAX_DOWNLOAD_BYTES,
            allow_http: false,
            cancel: None,
        }
    }
}

fn check_url(url: &str, allow_http: bool) -> LlmResult<()> {
    let scheme = url
        .split_once(':')
        .map(|(s, _)| s.to_ascii_lowercase())
        .unwrap_or_default();
    if scheme == "https" || (scheme == "http" && allow_http) {
        return Ok(());
    }
    Err(LlmError::Download(format!(
        "only https:// downloads are allowed, not {}",
        py_repr(url)
    )))
}

/// `(scheme, netloc, target)` de una URL `http(s)://` (sin fragmento).
fn split_url(url: &str) -> Option<(String, String, String)> {
    let url = url.split('#').next().unwrap_or_default();
    let (scheme, rest) = url.split_once("://")?;
    let (netloc, target) = match rest.find(['/', '?']) {
        Some(i) => (&rest[..i], &rest[i..]),
        None => (rest, ""),
    };
    let target = if target.is_empty() {
        "/".to_string()
    } else if target.starts_with('?') {
        format!("/{target}")
    } else {
        target.to_string()
    };
    Some((scheme.to_ascii_lowercase(), netloc.to_string(), target))
}

/// `urllib.parse.urljoin(base, location)` para las formas que dan las redirecciones.
fn join_url(base: &str, location: &str) -> String {
    if location.contains("://") {
        return location.to_string();
    }
    let Some((scheme, netloc, target)) = split_url(base) else {
        return location.to_string();
    };
    if let Some(rest) = location.strip_prefix("//") {
        return format!("{scheme}://{rest}");
    }
    if location.starts_with('/') {
        return format!("{scheme}://{netloc}{location}");
    }
    let path = target.split('?').next().unwrap_or("/");
    let directory = &path[..path.rfind('/').map_or(0, |i| i + 1)];
    format!("{scheme}://{netloc}{directory}{location}")
}

/// Una respuesta de [`open_url`]: estado, cabeceras y cuerpo en trozos.
struct Opened {
    status: u16,
    headers: Headers,
    body: Box<dyn Iterator<Item = Vec<u8>> + Send>,
}

enum OpenError {
    /// `HTTPError`: el estado final no es 2xx (o una redirección rechazada).
    Status(u16, Vec<u8>),
    /// `URLError`/`OSError`.
    Network(String),
}

/// Pide `url` siguiendo redirecciones: sin `Authorization` ni `Cookie` al
/// cambiar de host, y nunca de HTTPS a HTTP.
fn open_url(
    url: &str,
    method: &str,
    headers: &[(String, String)],
    body: &[u8],
    timeout: f64,
    stream: bool,
) -> Result<Opened, OpenError> {
    let mut url = url.to_string();
    let mut headers: Vec<(String, String)> = headers.to_vec();
    let mut method = method.to_string();
    let mut body = body.to_vec();
    let timeout = Duration::from_secs_f64(timeout.max(0.001));
    for _ in 0..=MAX_REDIRECTS {
        let Some((scheme, netloc, target)) = split_url(&url) else {
            return Err(OpenError::Network(format!("unknown url type: {}", py_repr(&url))));
        };
        let client = HttpClient::new(&format!("{scheme}://{netloc}")).map_err(|e| OpenError::Network(e.to_string()))?;
        let mut request_headers = Headers::new();
        for (name, value) in &headers {
            request_headers.set(name, value);
        }
        let options = SendOptions {
            io_timeout: timeout,
            body_timeout: timeout,
            stream_unbounded: stream,
            max_body: crate::client::DEFAULT_MAX_RESPONSE_BYTES,
            stream_all: stream,
        };
        let response = client
            .send(&method, &target, &request_headers, &body, &options)
            .map_err(|e| OpenError::Network(e.to_string()))?;
        let status = response.status;
        let chunks: Box<dyn Iterator<Item = Vec<u8>> + Send> = match response.body {
            ResponseBody::Full(data) => Box::new(std::iter::once(data).filter(|d| !d.is_empty())),
            ResponseBody::Stream(stream) => stream,
        };
        if matches!(status, 301 | 302 | 303 | 307 | 308) {
            let Some(location) = response.headers.get("location").map(str::to_string) else {
                return Err(OpenError::Status(status, Vec::new()));
            };
            let next = join_url(&url, location.trim());
            let Some((new_scheme, new_netloc, _)) = split_url(&next) else {
                return Err(OpenError::Status(status, Vec::new()));
            };
            if new_scheme != "http" && new_scheme != "https" {
                return Err(OpenError::Status(status, Vec::new()));
            }
            if new_netloc.to_lowercase() != netloc.to_lowercase() {
                headers.retain(|(name, _)| {
                    !name.eq_ignore_ascii_case("authorization") && !name.eq_ignore_ascii_case("cookie")
                });
            }
            if scheme == "https" && new_scheme != "https" {
                return Err(OpenError::Status(status, Vec::new()));
            }
            if (301..=303).contains(&status) && method != "HEAD" {
                if method == "POST" && status != 303 {
                    // urllib no redirige un POST con 301/302 (HTTPError).
                    return Err(OpenError::Status(status, chunks.flatten().take(2000).collect()));
                }
                method = "GET".to_string();
                body.clear();
                headers.retain(|(name, _)| {
                    !name.eq_ignore_ascii_case("content-type") && !name.eq_ignore_ascii_case("content-length")
                });
            }
            url = next;
            continue;
        }
        if !(200..300).contains(&status) {
            return Err(OpenError::Status(status, chunks.flatten().take(2000).collect()));
        }
        return Ok(Opened {
            status,
            headers: response.headers,
            body: chunks,
        });
    }
    Err(OpenError::Status(302, Vec::new()))
}

/// Baja `url` a `destination` de forma atómica y devuelve su SHA-256.
///
/// Los bytes van a `destination + ".part"`; una descarga interrumpida se
/// reanuda desde ahí con `Range` si el servidor lo admite (solo con
/// `sha256`, sin él no se puede confiar en que sea un mismo fichero). Con
/// `sha256` el resultado debe coincidir o el fichero se borra.
pub fn download_file(url: &str, destination: impl AsRef<Path>, options: &DownloadOptions) -> LlmResult<String> {
    check_url(url, options.allow_http)?;
    let expected = options
        .sha256
        .as_ref()
        .filter(|s| !s.is_empty())
        .map(|s| s.to_lowercase());
    if expected.as_deref().is_some_and(|e| !is_sha256(e)) {
        return value("sha256 must be 64 hexadecimal characters");
    }
    let destination = destination.as_ref().to_path_buf();
    let partial = PathBuf::from(format!("{}.part", destination.display()));
    if let Some(parent) = absolute(&destination).parent() {
        fs::create_dir_all(parent).map_err(|e| io_error(e, parent))?;
    }
    let mut headers = vec![("User-Agent".to_string(), "wsbuilder-llm".to_string())];
    for (name, value) in &options.headers {
        headers.retain(|(n, _)| !n.eq_ignore_ascii_case(name));
        headers.push((name.clone(), value.clone()));
    }
    if let Some(token) = options.token.as_ref().filter(|t| !t.is_empty()) {
        headers.push(("Authorization".to_string(), format!("Bearer {token}")));
    }
    let mut offset = if options.resume {
        fs::metadata(&partial).map(|m| m.len()).unwrap_or(0)
    } else {
        0
    };
    if offset > 0 && expected.is_none() {
        offset = 0;
    }
    if offset > 0 {
        headers.push(("Range".to_string(), format!("bytes={offset}-")));
    }
    let response = match open_url(url, "GET", &headers, b"", options.timeout, true) {
        Ok(response) => response,
        Err(OpenError::Status(416, _)) if offset > 0 => {
            fs::remove_file(&partial).map_err(|e| io_error(e, &partial))?;
            let again = DownloadOptions {
                sha256: options.sha256.clone(),
                headers: options.headers.clone(),
                token: options.token.clone(),
                resume: false,
                progress: options.progress,
                timeout: options.timeout,
                max_bytes: options.max_bytes,
                allow_http: options.allow_http,
                cancel: options.cancel,
            };
            return download_file(url, &destination, &again);
        }
        Err(OpenError::Status(code, _)) => {
            return Err(LlmError::Download(format!("download failed: HTTP {code} for {url}")));
        }
        Err(OpenError::Network(reason)) => return Err(LlmError::Download(format!("download failed: {reason}"))),
    };
    let mut digest = Sha256::new();
    let append = offset > 0 && response.status == 206;
    if append {
        let mut file = fs::File::open(&partial).map_err(|e| io_error(e, &partial))?;
        let mut buffer = vec![0u8; CHUNK];
        loop {
            let n = file.read(&mut buffer).map_err(|e| io_error(e, &partial))?;
            if n == 0 {
                break;
            }
            digest.update(&buffer[..n]);
        }
    } else {
        offset = 0;
    }
    let total = response
        .headers
        .get("content-length")
        .filter(|l| !l.is_empty() && l.bytes().all(|b| b.is_ascii_digit()))
        .and_then(|l| l.parse::<u64>().ok())
        .map(|l| offset + l);
    if let Some(total) = total {
        if total > options.max_bytes {
            return Err(LlmError::Download(format!(
                "download is {total} bytes, over max_bytes={}",
                options.max_bytes
            )));
        }
    }
    let mut file = fs::OpenOptions::new()
        .create(true)
        .write(true)
        .append(append)
        .truncate(!append)
        .open(&partial)
        .map_err(|e| io_error(e, &partial))?;
    let mut done = offset;
    for chunk in response.body {
        if options.cancel.is_some_and(|cancel| cancel()) {
            return Err(LlmError::Download("download cancelled".into()));
        }
        done += chunk.len() as u64;
        if done > options.max_bytes {
            return Err(LlmError::Download(format!(
                "download exceeds max_bytes={}",
                options.max_bytes
            )));
        }
        file.write_all(&chunk).map_err(|e| io_error(e, &partial))?;
        digest.update(&chunk);
        if let Some(progress) = options.progress {
            progress(done, total);
        }
    }
    if options.cancel.is_some_and(|cancel| cancel()) {
        return Err(LlmError::Download("download cancelled".into()));
    }
    file.flush()
        .and_then(|()| file.sync_all())
        .map_err(|e| io_error(e, &partial))?;
    drop(file);
    if let Some(total) = total {
        if done != total {
            return Err(LlmError::Download(format!("download ended at {done} of {total} bytes")));
        }
    }
    let actual = hex(&digest.finalize());
    if let Some(expected) = expected {
        if actual != expected {
            let _ = fs::remove_file(&partial);
            return Err(LlmError::Download(format!(
                "SHA-256 mismatch: expected {expected}, got {actual}"
            )));
        }
    }
    fs::rename(&partial, &destination).map_err(|e| io_error(e, &destination))?;
    Ok(actual)
}

// ------------------------------------------------------------ almacén

/// Un modelo guardado: su fichero y lo que se sabe de él.
#[derive(Clone, Debug, PartialEq)]
pub struct ModelRecord {
    pub id: String,
    pub name: String,
    pub filename: String,
    pub format: String,
    pub size: u64,
    pub sha256: Option<String>,
    pub source: Option<String>,
    pub created_at: Option<String>,
    pub summary: Json,
    pub root: PathBuf,
}

impl ModelRecord {
    /// `root/id`.
    pub fn directory(&self) -> PathBuf {
        self.root.join(&self.id)
    }

    /// El fichero del modelo (`model.json` para un grafo).
    pub fn path(&self) -> PathBuf {
        self.directory().join(&self.filename)
    }

    /// El `manifest.json` (sin `root`).
    pub fn to_json(&self) -> Json {
        let text = |v: &Option<String>| v.as_deref().map_or(Json::Null, Json::from);
        obj!(
            "id" => self.id.as_str(),
            "name" => self.name.as_str(),
            "filename" => self.filename.as_str(),
            "format" => self.format.as_str(),
            "size" => self.size,
            "sha256" => text(&self.sha256),
            "source" => text(&self.source),
            "created_at" => text(&self.created_at),
            "summary" => self.summary.clone(),
        )
    }

    /// Lee un manifiesto.
    pub fn from_json(data: &Json, root: &Path) -> LlmResult<ModelRecord> {
        let bad = || LlmError::Value("malformed manifest".into());
        let id = data.get("id").and_then(Json::as_str).ok_or_else(bad)?.to_string();
        let name = match data.get("name") {
            Some(Json::Str(name)) if !name.is_empty() => name.clone(),
            Some(other) if other.truthy() => other.py_repr(),
            _ => id.clone(),
        };
        let filename = safe_filename(data.get("filename").and_then(Json::as_str).ok_or_else(bad)?)?;
        let size = match data.get("size") {
            None => 0,
            Some(Json::Int(n)) if *n >= 0 => *n as u64,
            Some(Json::Float(f)) if f.is_finite() && *f >= 0.0 => *f as u64,
            Some(Json::Bool(b)) => u64::from(*b),
            Some(_) => return Err(bad()),
        };
        let text = |key: &str| data.get(key).and_then(Json::as_str).map(str::to_string);
        let summary = match data.get("summary") {
            Some(summary @ Json::Object(_)) => summary.clone(),
            Some(other) if other.truthy() => return Err(bad()),
            _ => Json::object(),
        };
        Ok(ModelRecord {
            id,
            name,
            filename,
            format: text("format").unwrap_or_else(|| "unknown".into()),
            size,
            sha256: text("sha256"),
            source: text("source"),
            created_at: text("created_at"),
            summary,
            root: root.to_path_buf(),
        })
    }
}

impl fmt::Display for ModelRecord {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "<ModelRecord {} {} {} bytes>", self.id, self.format, self.size)
    }
}

/// Opciones de carga: las del [`GraphModel`] y las de generación por defecto.
#[derive(Clone, Debug, Default)]
pub struct LoadOptions {
    pub accel: Option<String>,
    pub max_context: Option<usize>,
    pub defaults: GenerateOptions,
}

/// Un cargador propio para [`ModelStore::with_loader`].
pub type Loader = Arc<dyn Fn(&ModelRecord, &LoadOptions) -> LlmResult<LanguageModel> + Send + Sync>;

/// Un lector abierto de [`ModelStore::open`].
pub enum StoredReader {
    /// Un NDJSON de wsbuilder (o los pesos de un grafo).
    Ndjson(ModelReader),
    /// Un fichero safetensors o GGUF.
    Weights(Box<dyn WeightsReader + Send + Sync>),
}

/// Un modelo que se puede guardar con [`ModelStore::add`].
pub trait StorableModel {
    /// La arquitectura que escribe.
    fn architecture(&self) -> &str;
    /// El NDJSON del modelo.
    fn to_model(&self, dtype: &str, name: Option<&str>) -> LlmResult<ModelWriter>;
}

impl StorableModel for ByteLanguageModel {
    fn architecture(&self) -> &str {
        BYTELM_ARCHITECTURE
    }

    fn to_model(&self, dtype: &str, name: Option<&str>) -> LlmResult<ModelWriter> {
        Ok(ByteLanguageModel::to_model(self, dtype, name)?)
    }
}

impl StorableModel for NeuralNetwork {
    fn architecture(&self) -> &str {
        crate::ia::MODEL_ARCHITECTURE
    }

    fn to_model(&self, dtype: &str, name: Option<&str>) -> LlmResult<ModelWriter> {
        Ok(NeuralNetwork::to_model(self, dtype, name)?)
    }
}

/// `shutil.move`: renombra, o copia y borra entre sistemas de ficheros.
fn move_file(from: &Path, to: &Path) -> LlmResult<()> {
    if fs::rename(from, to).is_ok() {
        return Ok(());
    }
    fs::copy(from, to).map_err(|e| io_error(e, from))?;
    fs::remove_file(from).map_err(|e| io_error(e, from))
}

/// Un directorio de modelos, un subdirectorio por modelo.
///
/// Cada directorio tiene el fichero del modelo (o, para un grafo,
/// `model.json` y los ficheros que nombra) y un `manifest.json`; no hay un
/// índice compartido que se pueda corromper, y las escrituras van a ficheros
/// temporales y `rename`.
///
/// [`load`](Self::load) ejecuta los modelos `wsbuilder.bytelm`, los grafos y
/// los GGUF; un `loader` propio lo sustituye para todos.
pub struct ModelStore {
    pub root: PathBuf,
    loader: Option<Loader>,
    lock: Mutex<()>,
    loaded: Mutex<HashMap<String, Arc<LanguageModel>>>,
}

impl fmt::Debug for ModelStore {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "<ModelStore {}>", self.root.display())
    }
}

impl ModelStore {
    /// Un almacén en `root` (por defecto [`default_model_root`]).
    pub fn new(root: Option<&Path>) -> LlmResult<ModelStore> {
        let root = root.map_or_else(default_model_root, absolute);
        fs::create_dir_all(&root).map_err(|e| io_error(e, &root))?;
        Ok(ModelStore {
            root,
            loader: None,
            lock: Mutex::new(()),
            loaded: Mutex::new(HashMap::new()),
        })
    }

    /// Cambia el cargador de [`load`](Self::load).
    pub fn with_loader(mut self, loader: Loader) -> ModelStore {
        self.loader = Some(loader);
        self
    }

    // -- consultas -----------------------------------------------------

    /// Los modelos, por id.
    pub fn list(&self) -> Vec<ModelRecord> {
        let mut entries: Vec<String> = match fs::read_dir(&self.root) {
            Ok(entries) => entries
                .filter_map(Result::ok)
                .map(|e| e.file_name().to_string_lossy().into_owned())
                .collect(),
            Err(_) => Vec::new(),
        };
        entries.sort();
        entries.iter().filter_map(|id| self.read_manifest(id)).collect()
    }

    /// El modelo `model_id` (`KeyError` si no está).
    pub fn get(&self, model_id: &str) -> LlmResult<ModelRecord> {
        self.read_manifest(model_id)
            .ok_or_else(|| LlmError::Key(format!("no model {} in {}", py_repr(model_id), self.root.display())))
    }

    /// `true` si hay un modelo `model_id`.
    pub fn contains(&self, model_id: &str) -> bool {
        self.read_manifest(model_id).is_some()
    }

    /// El fichero del modelo.
    pub fn path(&self, model_id: &str) -> LlmResult<PathBuf> {
        Ok(self.get(model_id)?.path())
    }

    fn read_manifest(&self, model_id: &str) -> Option<ModelRecord> {
        if !safe_id(model_id) {
            return None;
        }
        let text = fs::read_to_string(self.root.join(model_id).join(MANIFEST)).ok()?;
        let record = ModelRecord::from_json(&Json::parse(&text).ok()?, &self.root).ok()?;
        if record.id != model_id || !record.path().is_file() {
            return None;
        }
        Some(record)
    }

    fn write_manifest(&self, record: &ModelRecord, directory: Option<&Path>) -> LlmResult<()> {
        let directory = directory.map_or_else(|| record.directory(), Path::to_path_buf);
        let manifest = directory.join(MANIFEST);
        let temporary = directory.join(format!("{MANIFEST}.tmp-{}", random_hex()));
        fs::write(&temporary, record.to_json().dump_indent(2)).map_err(|e| io_error(e, &temporary))?;
        fs::rename(&temporary, &manifest).map_err(|e| {
            let _ = fs::remove_file(&temporary);
            io_error(e, &manifest)
        })
    }

    fn new_id(&self, name: &str, model_id: Option<&str>) -> LlmResult<String> {
        if let Some(model_id) = model_id {
            if !safe_id(model_id) {
                return value("model ids use lowercase letters, digits, '.', '_' and '-'");
            }
            if fs::symlink_metadata(self.root.join(model_id)).is_ok() {
                return Err(LlmError::Exists(format!("model {} already exists", py_repr(model_id))));
            }
            return Ok(model_id.to_string());
        }
        let base = slug(name);
        let mut candidate = base.clone();
        let mut counter = 2;
        while fs::symlink_metadata(self.root.join(&candidate)).is_ok() {
            candidate = format!("{base}-{counter}");
            counter += 1;
        }
        Ok(candidate)
    }

    // -- altas ---------------------------------------------------------

    #[allow(clippy::too_many_arguments)]
    fn register(
        &self,
        staged: &Path,
        name: Option<&str>,
        filename: &str,
        source: &str,
        model_id: Option<&str>,
        sha256: Option<String>,
        require_known_format: bool,
    ) -> LlmResult<ModelRecord> {
        let mut kind = detect_model_format(staged);
        if require_known_format && kind == "unknown" {
            return value(
                "not a known model file: wsbuilder NDJSON, safetensors or GGUF (pass require_known_format = false)",
            );
        }
        let size = fs::metadata(staged).map_err(|e| io_error(e, staged))?.len();
        let summary = match summarize_model_file(staged) {
            Ok(summary) => summary,
            Err(LlmError::Value(message)) => {
                if require_known_format {
                    return value(format!("the model file is malformed: {message}"));
                }
                kind = "unknown";
                obj!("format" => "unknown", "file_size" => size)
            }
            Err(other) => return Err(other),
        };
        let digest = match sha256 {
            Some(digest) => digest,
            None => sha256_of(staged)?,
        };
        let summary_name = summary
            .get("name")
            .filter(|n| n.truthy())
            .map(|n| n.as_str().map_or_else(|| n.py_repr(), str::to_string));
        let name = name.filter(|n| !n.is_empty()).map(str::to_string);
        let id_hint = name
            .clone()
            .or(summary_name.clone())
            .unwrap_or_else(|| filename.to_string());
        let label = name.or(summary_name).unwrap_or_else(|| split_ext(filename).to_string());
        let fields = ModelRecord {
            id: String::new(),
            name: label,
            filename: filename.to_string(),
            format: kind.to_string(),
            size,
            sha256: Some(digest),
            source: Some(source.to_string()),
            created_at: None,
            summary,
            root: self.root.clone(),
        };
        self.commit(&id_hint, model_id, fields, |record| {
            let directory = record.directory();
            fs::create_dir(&directory).map_err(|e| io_error(e, &directory))?;
            fs::rename(staged, record.path()).map_err(|e| io_error(e, staged))?;
            self.write_manifest(record, None)
        })
    }

    /// Elige el id y `populate(record)` llena su directorio, con el cerrojo tomado.
    fn commit(
        &self,
        id_hint: &str,
        model_id: Option<&str>,
        mut record: ModelRecord,
        populate: impl FnOnce(&ModelRecord) -> LlmResult<()>,
    ) -> LlmResult<ModelRecord> {
        let _guard = self.lock.lock().unwrap_or_else(|e| e.into_inner());
        record.id = self.new_id(id_hint, model_id)?;
        record.created_at = Some(now());
        populate(&record)?;
        Ok(record)
    }

    fn register_graph(
        &self,
        staged_dir: &Path,
        name: Option<&str>,
        model_id: Option<&str>,
        source: &str,
    ) -> LlmResult<ModelRecord> {
        let (summary, size, digest) = summarize_graph(staged_dir)?;
        let label = name
            .filter(|n| !n.is_empty())
            .map(str::to_string)
            .or_else(|| {
                summary
                    .get("name")
                    .filter(|n| n.truthy())
                    .map(|n| n.as_str().map_or_else(|| n.py_repr(), str::to_string))
            })
            .unwrap_or_else(|| "graph-model".to_string());
        let fields = ModelRecord {
            id: String::new(),
            name: label.clone(),
            filename: GRAPH_SPEC.to_string(),
            format: "graph".to_string(),
            size,
            sha256: Some(digest),
            source: Some(source.to_string()),
            created_at: None,
            summary,
            root: self.root.clone(),
        };
        self.commit(&label, model_id, fields, |record| {
            self.write_manifest(record, Some(staged_dir))?;
            let directory = record.directory();
            fs::rename(staged_dir, &directory).map_err(|e| io_error(e, &directory))
        })
    }

    fn staging_path(&self, filename: &str) -> LlmResult<PathBuf> {
        let staging = self.root.join(".staging");
        fs::create_dir_all(&staging).map_err(|e| io_error(e, &staging))?;
        Ok(staging.join(format!("{}-{filename}", random_hex())))
    }

    fn staging_dir(&self, label: &str) -> LlmResult<PathBuf> {
        let path = self.staging_path(label)?;
        fs::create_dir(&path).map_err(|e| io_error(e, &path))?;
        Ok(path)
    }

    /// Copia (o mueve) un fichero de modelo al almacén.
    ///
    /// Un grafo (`model.json` o su directorio) se importa con
    /// [`import_graph`](Self::import_graph). `format` (uno de
    /// [`LOADABLE_FORMATS`]) rechaza un fichero de otro formato.
    pub fn import_file(
        &self,
        path: impl AsRef<Path>,
        name: Option<&str>,
        model_id: Option<&str>,
        move_file_in: bool,
        require_known_format: bool,
        format: Option<&str>,
    ) -> LlmResult<ModelRecord> {
        let path = path.as_ref();
        if format.is_some() {
            check_format(path, format)?;
        }
        let source = absolute(path);
        if is_graph_path(&source) {
            return self.import_graph(&source, name, model_id, move_file_in, None);
        }
        if !source.is_file() {
            return Err(LlmError::NotFound(path_text(&source)));
        }
        let filename = safe_filename(
            &source
                .file_name()
                .map(|n| n.to_string_lossy().into_owned())
                .unwrap_or_default(),
        )?;
        let staged = self.staging_path(&filename)?;
        if move_file_in {
            move_file(&source, &staged)?;
        } else {
            fs::copy(&source, &staged).map_err(|e| io_error(e, &source))?;
        }
        let result = self.register(
            &staged,
            name,
            &filename,
            &format!("file:{}", source.display()),
            model_id,
            None,
            require_known_format,
        );
        if result.is_err() && staged.exists() {
            if move_file_in {
                let _ = move_file(&staged, &source);
            } else {
                let _ = fs::remove_file(&staged);
            }
        }
        result
    }

    /// Baja un fichero de modelo al almacén.
    ///
    /// `filename` por defecto es el último segmento de la ruta de la URL. El
    /// fichero en preparación tiene un nombre fijo por URL, así que una
    /// descarga interrumpida se reanuda.
    pub fn download(
        &self,
        url: &str,
        name: Option<&str>,
        model_id: Option<&str>,
        filename: Option<&str>,
        options: &DownloadOptions,
        require_known_format: bool,
    ) -> LlmResult<ModelRecord> {
        let from_url = split_url(url)
            .map(|(_, _, target)| {
                let path = target.split('?').next().unwrap_or_default().to_string();
                path.rsplit('/').next().unwrap_or_default().to_string()
            })
            .unwrap_or_default();
        let filename = filename
            .filter(|f| !f.is_empty())
            .map(str::to_string)
            .or(Some(from_url).filter(|f| !f.is_empty()))
            .unwrap_or_else(|| "model.ndjson".to_string());
        let filename = safe_filename(&filename)?;
        let mut key = Sha256::new();
        key.update(format!("{url}|{}", options.sha256.as_deref().unwrap_or_default()).as_bytes());
        let key = hex(&key.finalize())[..16].to_string();
        let staging = self.root.join(".staging");
        fs::create_dir_all(&staging).map_err(|e| io_error(e, &staging))?;
        let staged = staging.join(format!("{key}-{filename}"));
        let digest = download_file(url, &staged, options)?;
        let result = self.register(
            &staged,
            name,
            &filename,
            url,
            model_id,
            Some(digest),
            require_known_format,
        );
        if result.is_err() && staged.exists() {
            let _ = fs::remove_file(&staged);
        }
        result
    }

    // -- grafos --------------------------------------------------------

    /// Importa un grafo: un `model.json` o el directorio que lo tiene.
    ///
    /// Solo se copian (o mueven) `model.json` y los ficheros que nombra; las
    /// referencias que salen del directorio, también por un enlace, se
    /// rechazan. La copia se valida sin ejecutar el modelo y aparece en el
    /// almacén con un solo `rename`.
    pub fn import_graph(
        &self,
        path: impl AsRef<Path>,
        name: Option<&str>,
        model_id: Option<&str>,
        move_files: bool,
        source: Option<&str>,
    ) -> LlmResult<ModelRecord> {
        let spec_path = graph_spec_path(path.as_ref())?;
        let base_dir = spec_path.parent().map(Path::to_path_buf).unwrap_or_default();
        let references = graph_references(&read_graph_spec(&spec_path)?)?;
        let mut sources = vec![(GRAPH_SPEC.to_string(), spec_path.clone())];
        for reference in references {
            let file_path = inside(&base_dir, &reference)?;
            if !file_path.is_file() {
                return Err(LlmError::NotFound(path_text(&file_path)));
            }
            sources.push((reference, file_path));
        }
        let staged_dir = self.staging_dir("graph")?;
        let mut moved: Vec<(PathBuf, PathBuf)> = Vec::new();
        let is_link = |p: &Path| fs::symlink_metadata(p).is_ok_and(|m| m.file_type().is_symlink());
        let result = (|| {
            for (reference, file_path) in &sources {
                let mut target = staged_dir.clone();
                for part in reference.split('/') {
                    target.push(part);
                }
                if let Some(parent) = target.parent() {
                    fs::create_dir_all(parent).map_err(|e| io_error(e, parent))?;
                }
                if move_files && !is_link(file_path) {
                    move_file(file_path, &target)?;
                    moved.push((target, file_path.clone()));
                } else {
                    fs::copy(file_path, &target).map_err(|e| io_error(e, file_path))?;
                }
            }
            let default_source = format!("file:{}", spec_path.display());
            self.register_graph(&staged_dir, name, model_id, source.unwrap_or(&default_source))
        })();
        match result {
            Ok(record) => {
                if move_files {
                    for (_, file_path) in &sources {
                        if is_link(file_path) {
                            let _ = fs::remove_file(file_path);
                        }
                    }
                }
                Ok(record)
            }
            Err(error) => {
                for (target, file_path) in moved.iter().rev() {
                    if target.exists() {
                        let _ = move_file(target, file_path);
                    }
                }
                let _ = fs::remove_dir_all(&staged_dir);
                Err(error)
            }
        }
    }

    /// Convierte un modelo al formato de grafo y lo guarda; devuelve el nuevo registro.
    ///
    /// `source` es el id de un GGUF guardado o la ruta de un `.gguf`; un texto
    /// que nombra un modelo guardado se toma primero como id.
    pub fn convert(
        &self,
        source: &str,
        name: Option<&str>,
        model_id: Option<&str>,
        dtype: Option<&str>,
    ) -> LlmResult<ModelRecord> {
        let (path, origin, label) = if self.contains(source) {
            let record = self.get(source)?;
            if record.format == "graph" {
                return value(format!("{} is already a graph model", py_repr(&record.id)));
            }
            if record.format != "gguf" {
                return value(format!(
                    "{} ({}) cannot be converted; only GGUF files can",
                    py_repr(&record.id),
                    record.format
                ));
            }
            (record.path(), record.id.clone(), Some(record.name.clone()))
        } else {
            let path = absolute(Path::new(source));
            if !path.exists() {
                return Err(LlmError::NotFound(path_text(&path)));
            }
            if detect_model_format(&path) != "gguf" {
                return value(format!("{} is not a GGUF file", py_repr(&path_text(&path))));
            }
            let origin = path_text(&path);
            (path, origin, None)
        };
        let graph_name = name.filter(|n| !n.is_empty()).map(str::to_string).or(label);
        let staged_dir = self.staging_dir("convert")?;
        let result = convert_to_graph(&path, &staged_dir, dtype, graph_name.as_deref())
            .map_err(LlmError::from)
            .and_then(|_| self.register_graph(&staged_dir, name, model_id, &format!("convert:{origin}")));
        if result.is_err() {
            let _ = fs::remove_dir_all(&staged_dir);
        }
        result
    }

    // -- otras operaciones ---------------------------------------------

    /// `[(nombre relativo, ruta, info)]` de un grafo guardado.
    fn graph_files(&self, record: &ModelRecord) -> LlmResult<Vec<(String, PathBuf, Json)>> {
        let files = match record.summary.get("files") {
            Some(Json::Object(files)) if files.iter().any(|(k, _)| k == GRAPH_SPEC) => files.clone(),
            _ => return value(format!("{} has no file list", py_repr(&record.id))),
        };
        let directory = record.directory();
        let mut out = Vec::new();
        for (name, info) in files {
            let name = if name == GRAPH_SPEC {
                name
            } else {
                relative_name(Some(&Json::Str(name)), "file")?
            };
            if !matches!(info, Json::Object(_)) {
                return value(format!("{} has a malformed file list", py_repr(&record.id)));
            }
            let path = inside(&directory, &name)?;
            out.push((name, path, info));
        }
        Ok(out)
    }

    /// Copia un modelo fuera del almacén; devuelve la nueva ruta.
    ///
    /// Un grafo se copia como directorio en `destination`, que no debe
    /// existir; la copia se arma en un directorio hermano temporal.
    pub fn export(&self, model_id: &str, destination: impl AsRef<Path>) -> LlmResult<PathBuf> {
        let record = self.get(model_id)?;
        let mut target = destination.as_ref().to_path_buf();
        if record.format == "graph" {
            target = absolute(&target);
            if fs::symlink_metadata(&target).is_ok() {
                return Err(LlmError::Exists(path_text(&target)));
            }
            let temporary = PathBuf::from(format!("{}.tmp-{}", target.display(), random_hex()));
            let result = (|| {
                for (name, path, _) in self.graph_files(&record)? {
                    let mut copy = temporary.clone();
                    for part in name.split('/') {
                        copy.push(part);
                    }
                    if let Some(parent) = copy.parent() {
                        fs::create_dir_all(parent).map_err(|e| io_error(e, parent))?;
                    }
                    fs::copy(&path, &copy).map_err(|e| io_error(e, &path))?;
                }
                fs::rename(&temporary, &target).map_err(|e| io_error(e, &target))
            })();
            if let Err(error) = result {
                let _ = fs::remove_dir_all(&temporary);
                return Err(error);
            }
            return Ok(target);
        }
        if target.is_dir() {
            target = target.join(&record.filename);
        }
        if target.exists() {
            return Err(LlmError::Exists(path_text(&target)));
        }
        let temporary = PathBuf::from(format!("{}.tmp-{}", target.display(), random_hex()));
        fs::copy(record.path(), &temporary).map_err(|e| io_error(e, &record.path()))?;
        fs::rename(&temporary, &target).map_err(|e| io_error(e, &target))?;
        Ok(target)
    }

    /// Recalcula el SHA-256: `true` si el fichero no cambió (para un grafo,
    /// cada fichero de su resumen con su tamaño y SHA-256).
    pub fn verify(&self, model_id: &str) -> LlmResult<bool> {
        let record = self.get(model_id)?;
        if record.format == "graph" {
            let Ok(files) = self.graph_files(&record) else {
                return Ok(false);
            };
            for (_, path, info) in files {
                let size = fs::metadata(&path).ok().filter(|m| m.is_file()).map(|m| m.len());
                if size.is_none()
                    || info.get("size").and_then(Json::as_i64) != size.map(|s| s as i64)
                    || info.get("sha256").and_then(Json::as_str) != Some(sha256_of(&path)?.as_str())
                {
                    return Ok(false);
                }
            }
            let recorded = record
                .summary
                .get("files")
                .and_then(|f| f.get(GRAPH_SPEC))
                .and_then(|f| f.get("sha256"))
                .and_then(Json::as_str);
            return Ok(record.sha256.as_deref() == recorded);
        }
        Ok(match &record.sha256 {
            Some(digest) => sha256_of(&record.path())? == *digest,
            None => false,
        })
    }

    /// Cambia el nombre de un modelo.
    pub fn rename(&self, model_id: &str, name: &str) -> LlmResult<ModelRecord> {
        let mut record = self.get(model_id)?;
        record.name = name.to_string();
        self.write_manifest(&record, None)?;
        Ok(record)
    }

    /// Borra un modelo y su directorio.
    pub fn remove(&self, model_id: &str) -> LlmResult<ModelRecord> {
        let _guard = self.lock.lock().unwrap_or_else(|e| e.into_inner());
        let record = self.get(model_id)?;
        self.unload(model_id);
        let directory = record.directory();
        fs::remove_dir_all(&directory).map_err(|e| io_error(e, &directory))?;
        Ok(record)
    }

    /// Bytes de todos los modelos.
    pub fn total_size(&self) -> u64 {
        self.list().iter().map(|r| r.size).sum()
    }

    // -- ejecutar ------------------------------------------------------

    /// Un lector del modelo: [`ModelReader`] para NDJSON y para los pesos de
    /// un grafo, el de [`open_weights`] para safetensors y GGUF.
    pub fn open(&self, model_id: &str) -> LlmResult<StoredReader> {
        let record = self.get(model_id)?;
        if WEIGHT_FORMATS.contains(&record.format.as_str()) {
            return Ok(StoredReader::Weights(open_weights(record.path())?));
        }
        if record.format == "graph" {
            let weights = relative_name(record.summary.get("weights"), "weights")?;
            return Ok(StoredReader::Ndjson(ModelReader::open(inside(
                &record.directory(),
                &weights,
            )?)?));
        }
        Ok(StoredReader::Ndjson(ModelReader::open(record.path())?))
    }

    /// Un modelo `wsbuilder.dense` guardado como [`NeuralNetwork`].
    pub fn load_network(&self, model_id: &str, seed: Option<u64>) -> LlmResult<NeuralNetwork> {
        Ok(NeuralNetwork::load(self.get(model_id)?.path(), seed)?)
    }

    /// Un [`LanguageModel`] de un modelo guardado (cacheado por id; [`unload`](Self::unload) lo suelta).
    ///
    /// Los `wsbuilder.bytelm` corren con [`NativeBackend`]; los grafos y los
    /// GGUF (tal cual, sin convertir) con [`LanguageModel::from_graph`]. Si hay guardado
    /// otro mucho más pequeño con el mismo vocabulario, este lo usa de borrador
    /// ([`GraphModel::set_draft`]): el texto es el mismo y se escribe antes.
    /// `NotImplementedError` para un modelo que ningún backend ejecuta.
    pub fn load(&self, model_id: &str, options: &LoadOptions) -> LlmResult<Arc<LanguageModel>> {
        let mut loaded = self.loaded.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(model) = loaded.get(model_id) {
            return Ok(model.clone());
        }
        let record = self.get(model_id)?;
        let model = match &self.loader {
            Some(loader) => loader(&record, options)?,
            None if GRAPH_FORMATS.contains(&record.format.as_str()) => {
                let model = graph_model(&record.path(), options)?;
                self.find_draft(&record, &model);
                graph_language_model(model, options, Some(&record.id))
            }
            None => native_loader(&record, options)?,
        };
        let model = Arc::new(model);
        loaded.insert(model_id.to_string(), model.clone());
        Ok(model)
    }

    /// Da a `model`, el de `record`, el borrador más pequeño que sirva: uno guardado de la
    /// misma arquitectura, con el mismo vocabulario y una cuarta parte de su tamaño o menos.
    fn find_draft(&self, record: &ModelRecord, model: &GraphModel) {
        let architecture = record.summary.get("architecture");
        let mut small: Vec<ModelRecord> = self.list();
        small.retain(|other| {
            GRAPH_FORMATS.contains(&other.format.as_str())
                && other.size <= record.size / DRAFT_SHARE
                && other.summary.get("architecture") == architecture
        });
        small.sort_by_key(|other| other.size);
        let options = GraphModelOptions {
            backend: Some(model.accel().clone()),
            max_context: Some(model.max_context),
            ..GraphModelOptions::default()
        };
        for other in small {
            // Solo sirve para ir más deprisa: si uno no se puede usar, se prueba otro.
            let draft = GraphModel::load(other.path(), &options);
            if draft.is_ok_and(|draft| model.set_draft(Some(Arc::new(draft))).is_ok()) {
                return;
            }
        }
    }

    /// Guarda un modelo ([`ByteLanguageModel`], [`NeuralNetwork`]) en el almacén.
    pub fn add(
        &self,
        model: &dyn StorableModel,
        name: Option<&str>,
        model_id: Option<&str>,
        dtype: &str,
    ) -> LlmResult<ModelRecord> {
        let label = name
            .filter(|n| !n.is_empty())
            .unwrap_or(model.architecture())
            .to_string();
        let filename = safe_filename(&format!("{}.ndjson", slug(&label)))?;
        let staged = self.staging_path(&filename)?;
        model.to_model(dtype, Some(&label))?.write(&staged)?;
        let result = self.register(&staged, Some(&label), &filename, "wsbuilder", model_id, None, true);
        if result.is_err() && staged.exists() {
            let _ = fs::remove_file(&staged);
        }
        result
    }

    /// Suelta (y cierra) un modelo cargado.
    pub fn unload(&self, model_id: &str) {
        let model = self.loaded.lock().unwrap_or_else(|e| e.into_inner()).remove(model_id);
        if let Some(model) = model {
            model.close();
        }
    }

    /// Cierra todos los modelos cargados.
    pub fn close(&self) {
        let loaded = std::mem::take(&mut *self.loaded.lock().unwrap_or_else(|e| e.into_inner()));
        for model in loaded.values() {
            model.close();
        }
    }
}

/// Formatos que ejecuta [`GraphModel`].
const GRAPH_FORMATS: [&str; 2] = ["graph", "gguf"];
/// Cuántas veces menor tiene que ser un borrador para compensar.
const DRAFT_SHARE: u64 = 4;

fn graph_model(path: &Path, options: &LoadOptions) -> LlmResult<GraphModel> {
    let options = GraphModelOptions {
        max_context: options.max_context,
        accel: options.accel.clone(),
        ..GraphModelOptions::default()
    };
    Ok(GraphModel::load(path, &options)?)
}

fn graph_language_model(model: GraphModel, options: &LoadOptions, name: Option<&str>) -> LanguageModel {
    let model_name = model.name.clone();
    let backend = GraphBackend::new(Arc::new(model), options.defaults.clone());
    LanguageModel::new(Box::new(backend), Some(name.unwrap_or(&model_name)))
}

/// Carga un modelo que no ejecuta [`GraphModel`].
fn native_loader(record: &ModelRecord, options: &LoadOptions) -> LlmResult<LanguageModel> {
    let architecture = record.summary.get("architecture").cloned().unwrap_or(Json::Null);
    if WEIGHT_FORMATS.contains(&record.format.as_str()) {
        return Err(LlmError::NotImplemented(format!(
            "{} is a {} weights file (architecture {}); a lone safetensors file has no config or tokenizer \
             to run; store a .gguf file or a graph model instead",
            py_repr(&record.id),
            record.format,
            architecture.py_repr()
        )));
    }
    if record.format != "ndjson" || architecture.as_str() != Some(BYTELM_ARCHITECTURE) {
        return Err(LlmError::NotImplemented(format!(
            "{} ({}, architecture {}) is not a language model wsbuilder can run; train one with \
             wsbuilder.ByteLanguageModel",
            py_repr(&record.id),
            record.format,
            architecture.py_repr()
        )));
    }
    Ok(LanguageModel::new(
        Box::new(NativeBackend::load(record.path(), options.defaults.clone())?),
        Some(&record.id),
    ))
}

// ------------------------------------------------------------ backends

/// Texto, motivo de fin y uso de una respuesta.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct ChatResult {
    pub text: String,
    pub finish_reason: Option<String>,
    pub usage: Option<Json>,
    /// Las herramientas que pide el modelo; si hay alguna, `finish_reason` es `tool_calls`.
    pub tool_calls: Vec<ToolCall>,
}

impl ChatResult {
    /// `{"text", "finish_reason", "usage"}` y, si hay llamadas, `tool_calls`.
    pub fn to_json(&self) -> Json {
        let mut out = obj!(
            "text" => self.text.as_str(),
            "finish_reason" => self.finish_reason.as_deref().map_or(Json::Null, Json::from),
            "usage" => self.usage.clone().unwrap_or(Json::Null),
        );
        if !self.tool_calls.is_empty() {
            out.set("tool_calls", calls_json(&self.tool_calls));
        }
        out
    }

    /// La respuesta como mensaje del asistente, para seguir la conversación.
    pub fn message(&self) -> Json {
        let mut out = obj!("role" => "assistant", "content" => self.text.as_str());
        if !self.tool_calls.is_empty() {
            if self.text.is_empty() {
                out.set("content", Json::Null);
            }
            out.set("tool_calls", calls_json(&self.tool_calls));
        }
        out
    }
}

fn calls_json(calls: &[ToolCall]) -> Json {
    Json::Array(calls.iter().map(ToolCall::to_json).collect())
}

impl From<Completion> for ChatResult {
    fn from(completion: Completion) -> Self {
        let usage = completion.to_json().get("usage").cloned();
        ChatResult {
            text: completion.text,
            finish_reason: Some(completion.finish_reason.to_string()),
            usage,
            tool_calls: Vec::new(),
        }
    }
}

/// Trozos de texto de una generación en streaming.
pub type TextStream = Box<dyn Iterator<Item = LlmResult<String>> + Send>;

/// Trozos de texto y llamadas a herramientas de una respuesta en streaming.
pub type PieceStream = Box<dyn Iterator<Item = LlmResult<ChatPiece>> + Send>;

/// Lo que ejecuta un [`LanguageModel`].
pub trait LlmBackend: Send + Sync {
    /// El nombre del backend.
    fn name(&self) -> &str;
    /// El nombre del modelo, si el backend lo sabe (el de OpenAI).
    fn model_name(&self) -> Option<&str> {
        None
    }
    /// Completa `prompt`.
    fn complete(&self, prompt: &str, options: &GenerateOptions) -> LlmResult<ChatResult>;
    /// Completa `prompt` trozo a trozo.
    fn complete_stream(&self, prompt: &str, options: &GenerateOptions) -> LlmResult<TextStream>;
    /// Responde a `messages` (`[{role, content}]`).
    fn chat(&self, messages: &[Json], options: &GenerateOptions) -> LlmResult<ChatResult>;
    /// Responde a `messages` trozo a trozo.
    fn chat_stream(&self, messages: &[Json], options: &GenerateOptions) -> LlmResult<TextStream>;
    /// Responde a `messages`; el modelo puede pedir que se llame a una de `tools`.
    ///
    /// Un backend que no lo implementa da un error.
    fn chat_tools(&self, _messages: &[Json], _tools: &[Json], _options: &GenerateOptions) -> LlmResult<ChatResult> {
        value(format!("the {} backend does not support tools", self.name()))
    }
    /// Como [`chat_tools`](Self::chat_tools), trozo a trozo. Cada llamada sale entera.
    fn chat_tools_stream(
        &self,
        _messages: &[Json],
        _tools: &[Json],
        _options: &GenerateOptions,
    ) -> LlmResult<PieceStream> {
        value(format!("the {} backend does not support tools", self.name()))
    }
    /// Libera el modelo.
    fn close(&self) {}
}

/// Ejecuta un [`crate::ia_lm::ByteLmStream`] en un hilo y pasa sus trozos
/// por un canal sin búfer: el hilo genera a medida que se consume y para
/// si el consumidor se va.
fn native_stream(
    backend: &NativeBackend,
    prompt: Option<String>,
    messages: Vec<Json>,
    options: GenerateOptions,
) -> LlmResult<TextStream> {
    let backend = backend.clone();
    let (ready_tx, ready_rx) = mpsc::sync_channel::<LlmResult<()>>(1);
    let (tx, rx) = mpsc::sync_channel::<String>(0);
    std::thread::Builder::new()
        .name("wsbuilder-llm-stream".into())
        .spawn(move || {
            let stream = match &prompt {
                Some(prompt) => backend.complete_stream(prompt, &options),
                None => backend.chat_stream(&messages, &options),
            };
            match stream {
                Ok(stream) => {
                    if ready_tx.send(Ok(())).is_err() {
                        return;
                    }
                    for piece in stream {
                        if tx.send(piece).is_err() {
                            return;
                        }
                    }
                }
                Err(error) => {
                    let _ = ready_tx.send(Err(error.into()));
                }
            }
        })
        .map_err(|e| LlmError::Runtime(e.to_string()))?;
    match ready_rx.recv() {
        Ok(Ok(())) => Ok(Box::new(rx.into_iter().map(Ok))),
        Ok(Err(error)) => Err(error),
        Err(_) => Err(LlmError::Runtime("the generation thread stopped".into())),
    }
}

impl LlmBackend for NativeBackend {
    fn name(&self) -> &str {
        NativeBackend::NAME
    }

    fn complete(&self, prompt: &str, options: &GenerateOptions) -> LlmResult<ChatResult> {
        Ok(NativeBackend::complete(self, prompt, options)?.into())
    }

    fn complete_stream(&self, prompt: &str, options: &GenerateOptions) -> LlmResult<TextStream> {
        native_stream(self, Some(prompt.to_string()), Vec::new(), options.clone())
    }

    fn chat(&self, messages: &[Json], options: &GenerateOptions) -> LlmResult<ChatResult> {
        Ok(NativeBackend::chat(self, messages, options)?.into())
    }

    fn chat_stream(&self, messages: &[Json], options: &GenerateOptions) -> LlmResult<TextStream> {
        native_stream(self, None, messages.to_vec(), options.clone())
    }
}

impl LlmBackend for GraphBackend {
    fn name(&self) -> &str {
        GraphBackend::NAME
    }

    fn complete(&self, prompt: &str, options: &GenerateOptions) -> LlmResult<ChatResult> {
        Ok(GraphBackend::complete(self, prompt, options, None)?.into())
    }

    fn complete_stream(&self, prompt: &str, options: &GenerateOptions) -> LlmResult<TextStream> {
        let stream = GraphBackend::complete_stream(self, prompt, options)?;
        Ok(Box::new(stream.map(|piece| piece.map_err(LlmError::from))))
    }

    fn chat(&self, messages: &[Json], options: &GenerateOptions) -> LlmResult<ChatResult> {
        let messages = Json::Array(messages.to_vec());
        Ok(GraphBackend::chat(self, &messages, None, None, options, None)?.into())
    }

    fn chat_stream(&self, messages: &[Json], options: &GenerateOptions) -> LlmResult<TextStream> {
        let messages = Json::Array(messages.to_vec());
        let stream = GraphBackend::chat_stream(self, &messages, None, None, options)?;
        Ok(Box::new(stream.map(|piece| piece.map_err(LlmError::from))))
    }

    fn chat_tools(&self, messages: &[Json], tools: &[Json], options: &GenerateOptions) -> LlmResult<ChatResult> {
        let messages = Json::Array(messages.to_vec());
        let (mut stream, mut parser) = GraphBackend::chat_tools(self, &messages, tools, options)?;
        let mut result = ChatResult::default();
        let mut pieces = parser.push(&stream.text()?);
        pieces.extend(parser.finish());
        for piece in pieces {
            match piece {
                ChatPiece::Text(text) => result.text.push_str(&text),
                ChatPiece::ToolCall(call) => result.tool_calls.push(call),
            }
        }
        let called = !result.tool_calls.is_empty() && stream.finish_reason == "stop";
        result.finish_reason = Some(if called { "tool_calls" } else { stream.finish_reason }.to_string());
        result.usage = Some(obj!(
            "prompt_tokens" => stream.prompt_tokens,
            "completion_tokens" => stream.completion_tokens,
            "total_tokens" => stream.prompt_tokens + stream.completion_tokens,
        ));
        Ok(result)
    }

    fn chat_tools_stream(
        &self,
        messages: &[Json],
        tools: &[Json],
        options: &GenerateOptions,
    ) -> LlmResult<PieceStream> {
        let messages = Json::Array(messages.to_vec());
        let (mut stream, mut parser) = GraphBackend::chat_tools(self, &messages, tools, options)?;
        let mut done = false;
        let pieces = std::iter::from_fn(move || {
            if done {
                return None;
            }
            Some(match stream.next() {
                Some(Ok(text)) => parser.push(&text).into_iter().map(Ok).collect(),
                Some(Err(error)) => {
                    done = true;
                    vec![Err(LlmError::from(error))]
                }
                None => {
                    done = true;
                    parser.finish().into_iter().map(Ok).collect::<Vec<_>>()
                }
            })
        });
        Ok(Box::new(pieces.flatten()))
    }

    fn close(&self) {
        GraphBackend::close(self);
    }
}

/// Las opciones de generación que se mandan a un servidor OpenAI.
fn generation_options(body: &mut Json, options: &GenerateOptions) {
    if let Some(v) = options.max_tokens {
        body.set("max_tokens", v);
    }
    if let Some(v) = options.temperature {
        body.set("temperature", v);
    }
    if let Some(v) = options.top_p {
        body.set("top_p", v);
    }
    if let Some(v) = options.top_k {
        body.set("top_k", v);
    }
    if let Some(stop) = &options.stop {
        body.set(
            "stop",
            Json::Array(stop.iter().map(|s| Json::from(s.as_str())).collect()),
        );
    }
    if let Some(v) = options.seed {
        body.set("seed", v);
    }
    if let Some(v) = options.repeat_penalty {
        body.set("repeat_penalty", v);
    }
}

/// Cualquier servidor con la API de chat de OpenAI.
///
/// Ejemplos de `base_url`: `http://localhost:11434/v1` (Ollama),
/// `http://localhost:8080/v1` (servidor de llama.cpp), `https://api.openai.com/v1`.
#[derive(Clone, Debug)]
pub struct OpenAICompatibleBackend {
    pub base_url: String,
    pub model: String,
    pub api_key: Option<String>,
    /// Segundos.
    pub timeout: f64,
    pub headers: Vec<(String, String)>,
}

impl OpenAICompatibleBackend {
    pub const NAME: &'static str = "openai-compatible";

    pub fn new(
        base_url: &str,
        model: &str,
        api_key: Option<&str>,
        timeout: Option<f64>,
        headers: Vec<(String, String)>,
    ) -> LlmResult<OpenAICompatibleBackend> {
        match split_url(base_url) {
            Some((scheme, netloc, _)) if (scheme == "http" || scheme == "https") && !netloc.is_empty() => {}
            _ => return value("base_url must be an http(s) URL"),
        }
        Ok(OpenAICompatibleBackend {
            base_url: base_url.trim_end_matches('/').to_string(),
            model: model.to_string(),
            api_key: api_key.map(str::to_string),
            timeout: timeout.unwrap_or(120.0),
            headers,
        })
    }

    fn post(&self, path: &str, body: &Json, stream: bool) -> LlmResult<Opened> {
        let mut headers = vec![
            ("Content-Type".to_string(), "application/json".to_string()),
            ("User-Agent".to_string(), "wsbuilder-llm".to_string()),
        ];
        for (name, value) in &self.headers {
            headers.retain(|(n, _)| !n.eq_ignore_ascii_case(name));
            headers.push((name.clone(), value.clone()));
        }
        if let Some(key) = self.api_key.as_ref().filter(|k| !k.is_empty()) {
            headers.push(("Authorization".to_string(), format!("Bearer {key}")));
        }
        let url = format!("{}{path}", self.base_url);
        let data = body.py_dumps(true).into_bytes();
        open_url(&url, "POST", &headers, &data, self.timeout, stream).map_err(|error| match error {
            OpenError::Status(code, detail) => {
                LlmError::Runtime(format!("{url}: HTTP {code} {}", String::from_utf8_lossy(&detail)))
            }
            OpenError::Network(reason) => LlmError::Connection(format!("{url}: {reason}")),
        })
    }

    fn json_post(&self, path: &str, body: &Json) -> LlmResult<Json> {
        let response = self.post(path, body, false)?;
        let data: Vec<u8> = response.body.flatten().collect();
        Json::parse(&String::from_utf8_lossy(&data))
            .map_err(|e| LlmError::Value(format!("{}{path}: {e}", self.base_url)))
    }

    fn first_choice(&self, result: &Json) -> LlmResult<Json> {
        result
            .get("choices")
            .and_then(Json::as_array)
            .and_then(|c| c.first())
            .cloned()
            .ok_or_else(|| LlmError::Runtime(format!("{}: the response has no choices", self.base_url)))
    }

    fn events(&self, path: &str, body: &Json) -> LlmResult<SseChoices> {
        let response = self.post(path, body, true)?;
        Ok(SseChoices {
            body: response.body,
            buffer: Vec::new(),
            done: false,
        })
    }

    fn tools_body(&self, messages: &[Json], tools: &[Json], options: &GenerateOptions) -> Json {
        let mut body = self.body("messages", Json::Array(messages.to_vec()), options);
        body.set("tools", Json::Array(tools.to_vec()));
        body
    }

    /// La respuesta de un chat.
    fn reply(&self, body: &Json) -> LlmResult<ChatResult> {
        let result = self.json_post("/chat/completions", body)?;
        let choice = self.first_choice(&result)?;
        let message = choice.get("message");
        let calls = message.and_then(|m| m.get("tool_calls")).and_then(Json::as_array);
        Ok(ChatResult {
            text: message
                .and_then(|m| m.get("content"))
                .and_then(Json::as_str)
                .unwrap_or_default()
                .to_string(),
            finish_reason: choice.get("finish_reason").and_then(Json::as_str).map(str::to_string),
            usage: result.get("usage").cloned().filter(|u| !u.is_null()),
            tool_calls: calls.into_iter().flatten().filter_map(ToolCall::from_json).collect(),
        })
    }

    fn body(&self, key: &str, value: Json, options: &GenerateOptions) -> Json {
        let mut body = obj!("model" => self.model.as_str());
        body.set(key, value);
        generation_options(&mut body, options);
        body
    }
}

/// El texto de un trozo, si lo hay.
fn piece_text(piece: Option<&Json>) -> Option<String> {
    piece
        .and_then(Json::as_str)
        .filter(|text| !text.is_empty())
        .map(str::to_string)
}

/// Añade a `calls` los trozos de llamada de un `delta`: cada una llega repartida, con su `index`.
fn merge_calls(calls: &mut Vec<(i64, [String; 3])>, delta: &Json) {
    for part in delta.get("tool_calls").and_then(Json::as_array).into_iter().flatten() {
        let index = match part.get("index") {
            Some(Json::Int(index)) => *index,
            _ => calls.len() as i64,
        };
        let at = calls.iter().position(|(i, _)| *i == index).unwrap_or_else(|| {
            calls.push((index, Default::default()));
            calls.len() - 1
        });
        let function = part.get("function");
        let fields = [
            part.get("id"),
            function.and_then(|f| f.get("name")),
            function.and_then(|f| f.get("arguments")),
        ];
        for (out, field) in calls[at].1.iter_mut().zip(fields) {
            out.push_str(field.and_then(Json::as_str).unwrap_or(""));
        }
    }
}

/// La primera respuesta de cada suceso de un flujo SSE de OpenAI.
struct SseChoices {
    body: Box<dyn Iterator<Item = Vec<u8>> + Send>,
    buffer: Vec<u8>,
    done: bool,
}

impl SseChoices {
    fn line(&mut self) -> Option<Vec<u8>> {
        loop {
            if let Some(i) = self.buffer.iter().position(|&b| b == b'\n') {
                let line: Vec<u8> = self.buffer.drain(..=i).collect();
                return Some(line);
            }
            match self.body.next() {
                Some(chunk) => self.buffer.extend_from_slice(&chunk),
                None if self.buffer.is_empty() => return None,
                None => return Some(std::mem::take(&mut self.buffer)),
            }
        }
    }
}

impl Iterator for SseChoices {
    type Item = Json;

    fn next(&mut self) -> Option<Json> {
        while !self.done {
            let Some(raw) = self.line() else {
                self.done = true;
                break;
            };
            let line = String::from_utf8_lossy(&raw);
            let line = line.trim();
            let Some(data) = line.strip_prefix("data:") else {
                continue;
            };
            let data = data.trim();
            if data == "[DONE]" {
                self.done = true;
                break;
            }
            let Ok(event) = Json::parse(data) else {
                continue;
            };
            if let Some(choice) = event.get("choices").and_then(Json::as_array).and_then(|c| c.first()) {
                return Some(choice.clone());
            }
        }
        None
    }
}

impl LlmBackend for OpenAICompatibleBackend {
    fn name(&self) -> &str {
        Self::NAME
    }

    fn model_name(&self) -> Option<&str> {
        Some(&self.model)
    }

    fn complete(&self, prompt: &str, options: &GenerateOptions) -> LlmResult<ChatResult> {
        let result = self.json_post("/completions", &self.body("prompt", Json::from(prompt), options))?;
        let choice = self.first_choice(&result)?;
        Ok(ChatResult {
            text: choice
                .get("text")
                .and_then(Json::as_str)
                .unwrap_or_default()
                .to_string(),
            finish_reason: choice.get("finish_reason").and_then(Json::as_str).map(str::to_string),
            usage: result.get("usage").cloned().filter(|u| !u.is_null()),
            tool_calls: Vec::new(),
        })
    }

    fn complete_stream(&self, prompt: &str, options: &GenerateOptions) -> LlmResult<TextStream> {
        let mut body = self.body("prompt", Json::from(prompt), options);
        body.set("stream", true);
        let choices = self.events("/completions", &body)?;
        Ok(Box::new(choices.filter_map(|c| piece_text(c.get("text")).map(Ok))))
    }

    fn chat(&self, messages: &[Json], options: &GenerateOptions) -> LlmResult<ChatResult> {
        self.reply(&self.body("messages", Json::Array(messages.to_vec()), options))
    }

    fn chat_stream(&self, messages: &[Json], options: &GenerateOptions) -> LlmResult<TextStream> {
        let mut body = self.body("messages", Json::Array(messages.to_vec()), options);
        body.set("stream", true);
        let choices = self.events("/chat/completions", &body)?;
        Ok(Box::new(choices.filter_map(|c| {
            piece_text(c.get("delta").and_then(|d| d.get("content"))).map(Ok)
        })))
    }

    fn chat_tools(&self, messages: &[Json], tools: &[Json], options: &GenerateOptions) -> LlmResult<ChatResult> {
        self.reply(&self.tools_body(messages, tools, options))
    }

    fn chat_tools_stream(
        &self,
        messages: &[Json],
        tools: &[Json],
        options: &GenerateOptions,
    ) -> LlmResult<PieceStream> {
        let mut body = self.tools_body(messages, tools, options);
        body.set("stream", true);
        let mut choices = self.events("/chat/completions", &body)?;
        let mut parts = Vec::new();
        let mut calls = None;
        Ok(Box::new(std::iter::from_fn(move || loop {
            if let Some(calls) = &mut calls {
                let calls: &mut std::vec::IntoIter<ToolCall> = calls;
                return calls.next().map(|call| Ok(ChatPiece::ToolCall(call)));
            }
            let Some(choice) = choices.next() else {
                let whole = std::mem::take(&mut parts).into_iter().filter_map(|(_, part)| {
                    let [id, name, arguments]: [String; 3] = part;
                    let function = obj!("name" => name, "arguments" => arguments);
                    ToolCall::from_json(&obj!("id" => id, "function" => function))
                });
                calls = Some(whole.collect::<Vec<_>>().into_iter());
                continue;
            };
            let Some(delta) = choice.get("delta") else { continue };
            merge_calls(&mut parts, delta);
            if let Some(text) = piece_text(delta.get("content")) {
                return Some(Ok(ChatPiece::Text(text)));
            }
        })))
    }
}

/// Un modelo detrás de un backend, con una interfaz pequeña para todos.
///
/// `generate(prompt)` y `chat(messages)` devuelven el texto;
/// `stream_generate` y `stream_chat` lo dan trozo a trozo;
/// `chat_completion` devuelve texto, motivo de fin y uso. Con `chat_tools` y
/// `stream_chat_tools` el modelo puede pedir que se llame a una herramienta (ver [`crate::tools`]).
pub struct LanguageModel {
    pub backend: Box<dyn LlmBackend>,
    pub name: String,
}

impl fmt::Debug for LanguageModel {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "<LanguageModel {} {}>", self.name, self.backend.name())
    }
}

impl LanguageModel {
    /// Un modelo con `backend`; `name` por defecto es el modelo del backend o su nombre.
    pub fn new(backend: Box<dyn LlmBackend>, name: Option<&str>) -> LanguageModel {
        let name = name
            .filter(|n| !n.is_empty())
            .or(backend.model_name())
            .unwrap_or(backend.name())
            .to_string();
        LanguageModel { backend, name }
    }

    /// Carga un fichero: `format` es `"gguf"`, `"graph"` o `"ndjson"`
    /// (`None` lo detecta); un fichero de otro formato da `ValueError`.
    pub fn from_file(path: impl AsRef<Path>, format: Option<&str>, options: &LoadOptions) -> LlmResult<LanguageModel> {
        let path = path.as_ref();
        let kind = check_format(path, format)?;
        let name = absolute(path)
            .file_name()
            .map(|n| n.to_string_lossy().into_owned())
            .unwrap_or_default();
        if kind == "gguf" || kind == "graph" {
            return LanguageModel::from_graph(path, options, Some(&name));
        }
        if kind != "ndjson" {
            return value(format!(
                "{} is a {kind} file; use one of {LOADABLE_REPR}",
                py_repr(&path_text(path))
            ));
        }
        Ok(LanguageModel::new(
            Box::new(NativeBackend::load(path, options.defaults.clone())?),
            Some(&name),
        ))
    }

    /// Un [`ByteLanguageModel`] como modelo de lenguaje.
    pub fn native(model: ByteLanguageModel, name: Option<&str>, defaults: GenerateOptions) -> LanguageModel {
        LanguageModel::new(
            Box::new(NativeBackend::new(model, defaults)),
            Some(name.unwrap_or("native")),
        )
    }

    /// Un grafo (`model.json`, su directorio o un `.gguf`) ejecutado por [`GraphModel`].
    pub fn from_graph(path: impl AsRef<Path>, options: &LoadOptions, name: Option<&str>) -> LlmResult<LanguageModel> {
        Ok(graph_language_model(
            graph_model(path.as_ref(), options)?,
            options,
            name,
        ))
    }

    /// Un servidor con la API de OpenAI.
    pub fn from_openai(backend: OpenAICompatibleBackend) -> LanguageModel {
        let name = backend.model.clone();
        LanguageModel::new(Box::new(backend), Some(&name))
    }

    /// `messages` como `[{role, content}]`: un texto es un mensaje de usuario. Se conserva
    /// también lo que va con las herramientas: `tool_calls`, `tool_call_id`, `name` y
    /// `reasoning_content`.
    pub fn messages(messages: &Json) -> LlmResult<Vec<Json>> {
        if let Json::Str(text) = messages {
            return Ok(vec![obj!("role" => "user", "content" => text.as_str())]);
        }
        let items: Vec<Json> = match messages {
            Json::Array(items) => items.clone(),
            Json::Object(fields) => fields.iter().map(|(k, _)| Json::from(k.as_str())).collect(),
            Json::Null => return Err(LlmError::Type("'NoneType' object is not iterable".into())),
            other => return Err(LlmError::Type(format!("{} object is not iterable", py_type(other)))),
        };
        let mut out = Vec::new();
        for message in items {
            let Json::Object(_) = message else {
                return Err(LlmError::Type(format!(
                    "{} object has no attribute 'get'",
                    py_type(&message)
                )));
            };
            let role = py_str(message.get("role").unwrap_or(&Json::from("")));
            if !matches!(role.as_str(), "system" | "user" | "assistant" | "tool") {
                return value(format!("unknown message role {}", py_repr(&role)));
            }
            let calls = message.get("tool_calls").filter(|calls| calls.truthy());
            let content = match message.get("content") {
                // Solo llama.
                None | Some(Json::Null) if calls.is_some() => Json::Null,
                content => py_str(content.unwrap_or(&Json::from(""))).into(),
            };
            let mut kept = obj!("role" => role, "content" => content);
            for key in ["name", "tool_call_id", "reasoning_content"] {
                if let Some(text @ Json::Str(_)) = message.get(key) {
                    kept.set(key, text.clone());
                }
            }
            if let Some(calls) = calls {
                kept.set("tool_calls", calls.clone());
            }
            out.push(kept);
        }
        Ok(out)
    }

    /// El texto que continúa `prompt`.
    pub fn generate(&self, prompt: &str, options: &GenerateOptions) -> LlmResult<String> {
        Ok(self.backend.complete(prompt, options)?.text)
    }

    /// La respuesta completa a `prompt`.
    pub fn complete(&self, prompt: &str, options: &GenerateOptions) -> LlmResult<ChatResult> {
        self.backend.complete(prompt, options)
    }

    /// Trozos del texto que continúa `prompt`.
    pub fn stream_generate(&self, prompt: &str, options: &GenerateOptions) -> LlmResult<TextStream> {
        self.backend.complete_stream(prompt, options)
    }

    /// El texto de la respuesta a `messages`.
    pub fn chat(&self, messages: &Json, options: &GenerateOptions) -> LlmResult<String> {
        Ok(self.chat_completion(messages, options)?.text)
    }

    /// Texto, motivo de fin y uso de la respuesta a `messages`.
    pub fn chat_completion(&self, messages: &Json, options: &GenerateOptions) -> LlmResult<ChatResult> {
        self.backend.chat(&LanguageModel::messages(messages)?, options)
    }

    /// La respuesta a `messages`, trozo a trozo.
    pub fn stream_chat(&self, messages: &Json, options: &GenerateOptions) -> LlmResult<TextStream> {
        self.backend.chat_stream(&LanguageModel::messages(messages)?, options)
    }

    /// La respuesta a `messages`, en la que el modelo puede pedir que se llame a una de
    /// `tools`. Sin herramientas es [`chat_completion`](Self::chat_completion).
    pub fn chat_tools(&self, messages: &Json, tools: &[Json], options: &GenerateOptions) -> LlmResult<ChatResult> {
        if tools.is_empty() {
            return self.chat_completion(messages, options);
        }
        check_tools(tools).map_err(LlmError::Value)?;
        self.backend
            .chat_tools(&LanguageModel::messages(messages)?, tools, options)
    }

    /// Como [`chat_tools`](Self::chat_tools), trozo a trozo.
    pub fn stream_chat_tools(
        &self,
        messages: &Json,
        tools: &[Json],
        options: &GenerateOptions,
    ) -> LlmResult<PieceStream> {
        if tools.is_empty() {
            let pieces = self.stream_chat(messages, options)?;
            return Ok(Box::new(pieces.map(|piece| piece.map(ChatPiece::Text))));
        }
        check_tools(tools).map_err(LlmError::Value)?;
        self.backend
            .chat_tools_stream(&LanguageModel::messages(messages)?, tools, options)
    }

    /// Libera el backend.
    pub fn close(&self) {
        self.backend.close();
    }
}

/// `type(value).__name__` entre comillas, para los `TypeError`.
fn py_type(value: &Json) -> &'static str {
    match value {
        Json::Null => "'NoneType'",
        Json::Bool(_) => "'bool'",
        Json::Int(_) => "'int'",
        Json::Float(_) => "'float'",
        Json::Str(_) => "'str'",
        Json::Array(_) => "'list'",
        Json::Object(_) => "'dict'",
    }
}

/// Texto de un valor JSON (las cadenas sin comillas).
fn py_str(value: &Json) -> String {
    match value {
        Json::Str(text) => text.clone(),
        other => other.py_repr(),
    }
}

// ------------------------------------------------------------ HTTP

/// Topes de lo que acepta `POST train` (entrena en la CPU del servidor).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TrainLimits {
    pub max_text_bytes: usize,
    pub max_context: i64,
    pub max_embedding: i64,
    pub max_hidden: i64,
    pub max_layers: usize,
    pub max_epochs: i64,
}

/// Límites por defecto del entrenamiento por HTTP.
pub const DEFAULT_TRAIN_LIMITS: TrainLimits = TrainLimits {
    max_text_bytes: 1024 * 1024,
    max_context: 128,
    max_embedding: 64,
    max_hidden: 512,
    max_layers: 4,
    max_epochs: 500,
};

impl Default for TrainLimits {
    fn default() -> Self {
        DEFAULT_TRAIN_LIMITS
    }
}

/// Un `POST train` validado.
#[derive(Clone, Debug, PartialEq)]
pub struct TrainingSpec {
    pub name: String,
    pub texts: Option<Vec<String>>,
    pub conversations: Option<Vec<Vec<Json>>>,
    pub context: usize,
    pub embedding: usize,
    pub hidden: Vec<usize>,
    pub epochs: usize,
    pub learning_rate: f64,
    pub seed: Option<i64>,
}

/// Valida el cuerpo de un `POST train` contra `limits`.
pub fn training_spec(payload: &Json, limits: &TrainLimits) -> LlmResult<TrainingSpec> {
    let integer = |key: &str, default: i64, cap: i64| -> LlmResult<usize> {
        let v = match payload.get(key) {
            None => default,
            Some(Json::Int(n)) => *n,
            Some(_) => return value(format!("{key} must be an integer between 1 and {cap}")),
        };
        if !(1..=cap).contains(&v) {
            return value(format!("{key} must be an integer between 1 and {cap}"));
        }
        Ok(v as usize)
    };
    let texts = payload.get("texts").filter(|t| !t.is_null());
    let conversations = payload.get("conversations").filter(|c| !c.is_null());
    if texts.is_none() == conversations.is_none() {
        return value("send either texts or conversations");
    }
    let mut out_texts = None;
    let mut out_conversations = None;
    let size: usize;
    if let Some(texts) = texts {
        let list = match texts {
            Json::Str(text) => vec![text.clone()],
            Json::Array(items) if items.iter().all(|t| matches!(t, Json::Str(_))) => {
                items.iter().filter_map(|t| t.as_str().map(str::to_string)).collect()
            }
            _ => return value("texts must be a list of strings"),
        };
        size = list.iter().map(String::len).sum();
        out_texts = Some(list);
    } else {
        let bad = || value("conversations must be lists of {role, content} messages");
        let Some(Json::Array(items)) = conversations else {
            return bad();
        };
        let mut list = Vec::new();
        for conversation in items {
            let Json::Array(messages) = conversation else {
                return bad();
            };
            if !messages.iter().all(|m| matches!(m, Json::Object(_))) {
                return bad();
            }
            list.push(messages.clone());
        }
        size = list
            .iter()
            .flatten()
            .map(|m| py_str(m.get("content").unwrap_or(&Json::from(""))).len() + 16)
            .sum();
        out_conversations = Some(list);
    }
    if size > limits.max_text_bytes {
        return value(format!("the training text exceeds {} bytes", limits.max_text_bytes));
    }
    let hidden_error = || {
        value(format!(
            "hidden must list 1 to {} sizes up to {}",
            limits.max_layers, limits.max_hidden
        ))
    };
    let hidden = match payload.get("hidden") {
        None => vec![Json::Int(96)],
        Some(Json::Int(n)) => vec![Json::Int(*n)],
        Some(Json::Bool(b)) => vec![Json::Bool(*b)],
        Some(Json::Array(items)) => items.clone(),
        Some(_) => return hidden_error(),
    };
    if hidden.is_empty() || hidden.len() > limits.max_layers {
        return hidden_error();
    }
    let mut sizes = Vec::new();
    for h in &hidden {
        match h {
            Json::Int(n) if (1..=limits.max_hidden).contains(n) => sizes.push(*n as usize),
            _ => return hidden_error(),
        }
    }
    let rate = match payload.get("learning_rate") {
        None => 0.05,
        Some(Json::Int(n)) => *n as f64,
        Some(Json::Float(f)) => *f,
        Some(_) => return value("learning_rate must be a number in (0, 10]"),
    };
    if !(rate > 0.0 && rate <= 10.0) {
        return value("learning_rate must be a number in (0, 10]");
    }
    let seed = match payload.get("seed") {
        None | Some(Json::Null) => None,
        Some(Json::Int(n)) => Some(*n),
        Some(_) => return value("seed must be an integer"),
    };
    let name = match payload.get("name") {
        Some(name) if name.truthy() => py_str(name),
        _ => "native-model".to_string(),
    };
    Ok(TrainingSpec {
        name: name.chars().take(100).collect(),
        texts: out_texts,
        conversations: out_conversations,
        context: integer("context", 24, limits.max_context)?,
        embedding: integer("embedding", 12, limits.max_embedding)?,
        hidden: sizes,
        epochs: integer("epochs", 10, limits.max_epochs)?,
        learning_rate: rate,
        seed,
    })
}

/// Opciones de [`install_llm`].
#[derive(Clone)]
pub struct LlmRoutes {
    /// Prefijo de las rutas (`/api/llm`).
    pub prefix: String,
    /// Modelos extra por nombre (por ejemplo, uno de un servidor OpenAI).
    pub models: HashMap<String, Arc<LanguageModel>>,
    pub allow_download: bool,
    pub allow_import: bool,
    pub allow_delete: bool,
    pub allow_train: bool,
    /// Prefijo de la API de OpenAI (`/v1`); `None` la quita.
    pub openai_path: Option<String>,
    /// Opciones de [`ModelStore::load`].
    pub backend_options: LoadOptions,
    /// Hosts de los que se puede descargar (vacío: cualquiera).
    pub download_hosts: Vec<String>,
    pub train_limits: TrainLimits,
}

impl Default for LlmRoutes {
    fn default() -> Self {
        LlmRoutes {
            prefix: "/api/llm".to_string(),
            models: HashMap::new(),
            allow_download: false,
            allow_import: false,
            allow_delete: false,
            allow_train: false,
            openai_path: Some("/v1".to_string()),
            backend_options: LoadOptions::default(),
            download_hosts: Vec::new(),
            train_limits: DEFAULT_TRAIN_LIMITS,
        }
    }
}

fn error_response(status: u16, message: &str) -> Response {
    Response::json(&obj!("error" => obj!("message" => message))).status(status)
}

fn internal_error() -> Response {
    Response::json(&obj!("status" => "error", "message" => "Internal Server Error")).status(500)
}

fn body_of(request: &Request) -> LlmResult<Json> {
    match request.json() {
        Some(payload @ Json::Object(_)) => Ok(payload),
        _ => value("send a JSON object"),
    }
}

/// Las opciones de generación de un cuerpo (`max_tokens`, `temperature`,
/// `top_p`, `top_k`, `stop`, `seed`).
fn payload_options(payload: &Json) -> LlmResult<GenerateOptions> {
    let mut options = GenerateOptions::default();
    let number = |key: &str| -> LlmResult<Option<f64>> {
        match payload.get(key) {
            None | Some(Json::Null) => Ok(None),
            Some(Json::Int(n)) => Ok(Some(*n as f64)),
            Some(Json::Float(f)) => Ok(Some(*f)),
            Some(Json::Bool(b)) => Ok(Some(f64::from(u8::from(*b)))),
            Some(other) => value(format!("{key} must be a number, not {}", py_type(other))),
        }
    };
    let integer = |key: &str| -> LlmResult<Option<i64>> {
        match payload.get(key) {
            None | Some(Json::Null) => Ok(None),
            Some(Json::Int(n)) => Ok(Some(*n)),
            Some(Json::Bool(b)) => Ok(Some(i64::from(*b))),
            Some(other) => value(format!("{key} must be an integer, not {}", py_type(other))),
        }
    };
    options.max_tokens = integer("max_tokens")?;
    options.temperature = number("temperature")?;
    options.top_p = number("top_p")?;
    options.top_k = integer("top_k")?;
    options.seed = integer("seed")?;
    options.stop = match payload.get("stop") {
        None | Some(Json::Null) => None,
        Some(Json::Str(stop)) => Some(vec![stop.clone()]),
        Some(Json::Array(items)) => Some(items.iter().map(py_str).collect()),
        Some(other) => return value(format!("stop must be a string or a list, not {}", py_type(other))),
    };
    Ok(options)
}

/// Las herramientas de un cuerpo. `tool_choice` puede ser `auto` o `none`: no hay forma de
/// obligar al modelo a llamar a una.
fn payload_tools(payload: &Json) -> LlmResult<Vec<Json>> {
    let tools = match payload.get("tools") {
        None | Some(Json::Null) => Vec::new(),
        Some(Json::Array(tools)) => tools.clone(),
        Some(other) => return value(format!("tools must be a list, not {}", py_type(other))),
    };
    match payload.get("tool_choice") {
        None | Some(Json::Null) => Ok(tools),
        Some(Json::Str(choice)) if choice == "auto" => Ok(tools),
        Some(Json::Str(choice)) if choice == "none" => Ok(Vec::new()),
        _ => value("tool_choice must be 'auto' or 'none'"),
    }
}

struct Shared {
    store: Arc<ModelStore>,
    extra: HashMap<String, Arc<LanguageModel>>,
    backend_options: LoadOptions,
}

impl Shared {
    fn model_for(&self, name: &str) -> Result<Arc<LanguageModel>, Response> {
        if let Some(model) = self.extra.get(name) {
            return Ok(model.clone());
        }
        if self.store.contains(name) {
            return match self.store.load(name, &self.backend_options) {
                Ok(model) => Ok(model),
                Err(LlmError::Key(_)) => Err(error_response(404, &format!("unknown model {}", py_repr(name)))),
                Err(error @ LlmError::NotImplemented(_)) => Err(error_response(501, error.message())),
                Err(error) if error.is_value() => Err(error_response(400, error.message())),
                Err(_) => Err(internal_error()),
            };
        }
        Err(error_response(404, &format!("unknown model {}", py_repr(name))))
    }

    /// El modelo y las opciones de un cuerpo, o la respuesta de error.
    fn run(&self, payload: &Json) -> Result<(Arc<LanguageModel>, GenerateOptions), Response> {
        let name = match payload.get("model") {
            Some(name) if name.truthy() => py_str(name),
            _ => String::new(),
        };
        let model = self.model_for(&name)?;
        let options = payload_options(payload).map_err(|e| error_response(400, e.message()))?;
        Ok((model, options))
    }
}

fn failure(error: LlmError) -> Response {
    if error.is_value() {
        error_response(400, error.message())
    } else {
        internal_error()
    }
}

fn ndjson_stream(pieces: impl Iterator<Item = LlmResult<ChatPiece>> + Send + 'static) -> Response {
    let lines = pieces.map_while(Result::ok).map(|piece| {
        let line = match piece {
            ChatPiece::Text(text) => obj!("content" => text),
            ChatPiece::ToolCall(call) => obj!("tool_calls" => calls_json(&[call])),
        };
        format!("{}\n", line.py_dumps(false)).into_bytes()
    });
    Response::stream(lines, "application/x-ndjson")
}

fn merge(mut head: Json, tail: &Json) -> Json {
    if let Json::Object(fields) = tail {
        for (key, value) in fields {
            head.set(key, value.clone());
        }
    }
    head
}

/// Publica un [`ModelStore`] y sus modelos en `app`.
///
/// Rutas bajo `prefix`: `GET models`, `GET model?id=`, `POST chat`
/// (`{"model", "messages", "tools", "stream"}`; en streaming responde NDJSON),
/// `POST generate` y, si se permiten, `POST download`, `POST import`,
/// `POST convert`, `POST delete`, `POST train` y `GET tasks?id=`. Con
/// `openai_path` (`/v1`), `POST /v1/chat/completions` y `GET /v1/models`
/// hablan la API de OpenAI.
///
/// Descargar, importar, borrar y entrenar cambian el disco del servidor (y
/// entrenar usa su CPU), así que están desactivados por defecto; protege
/// estas rutas con la seguridad de la app antes de exponerlas.
pub fn install_llm(
    app: &mut crate::app::App,
    store: Option<Arc<ModelStore>>,
    routes: LlmRoutes,
) -> LlmResult<Arc<ModelStore>> {
    let store = match store {
        Some(store) => store,
        None => Arc::new(ModelStore::new(None)?),
    };
    let base = format!("/{}", routes.prefix.trim_matches('/'));
    let hosts: Vec<String> = routes.download_hosts.iter().map(|h| h.to_lowercase()).collect();
    let mut remote: Vec<String> = routes.models.keys().cloned().collect();
    remote.sort();
    let shared = Arc::new(Shared {
        store: store.clone(),
        extra: routes.models.clone(),
        backend_options: routes.backend_options.clone(),
    });

    {
        let store = store.clone();
        let remote = remote.clone();
        app.api(&format!("{base}/models"), move |_request: &Request| {
            let stored: Vec<Json> = store
                .list()
                .iter()
                .map(|record| {
                    let mut data = record.to_json();
                    if record.format != "graph" {
                        // Un GGUF lleva su plantilla Jinja entera; un grafo nombra la suya.
                        if let Some(Json::Object(mut fields)) = data.get("summary").cloned() {
                            fields.retain(|(k, _)| k != "chat_template");
                            data.set("summary", Json::Object(fields));
                        }
                    }
                    data
                })
                .collect();
            let remote: Vec<Json> = remote.iter().map(|n| Json::from(n.as_str())).collect();
            obj!("models" => Json::Array(stored), "remote" => Json::Array(remote))
        });
    }
    {
        let store = store.clone();
        app.api(&format!("{base}/model"), move |request: &Request| {
            match store.get(request.query_param("id").unwrap_or_default()) {
                Ok(record) => Response::json(&record.to_json()),
                Err(_) => error_response(404, "unknown model"),
            }
        });
    }
    {
        let shared = shared.clone();
        app.api_methods(&format!("{base}/chat"), &["POST"], move |request: &Request| {
            let payload = match body_of(request) {
                Ok(payload) => payload,
                Err(error) => return failure(error),
            };
            let (model, options) = match shared.run(&payload) {
                Ok(prepared) => prepared,
                Err(response) => return response,
            };
            let messages = payload
                .get("messages")
                .filter(|m| m.truthy())
                .cloned()
                .unwrap_or(Json::Array(Vec::new()));
            let tools = match payload_tools(&payload) {
                Ok(tools) => tools,
                Err(error) => return failure(error),
            };
            if payload.get("stream").is_some_and(Json::truthy) {
                return match model.stream_chat_tools(&messages, &tools, &options) {
                    Ok(pieces) => ndjson_stream(pieces),
                    Err(error) => failure(error),
                };
            }
            match model.chat_tools(&messages, &tools, &options) {
                Ok(result) => Response::json(&merge(
                    obj!("model" => payload.get("model").cloned().unwrap_or(Json::Null)),
                    &result.to_json(),
                )),
                Err(error) => failure(error),
            }
        });
    }
    {
        let shared = shared.clone();
        app.api_methods(&format!("{base}/generate"), &["POST"], move |request: &Request| {
            let payload = match body_of(request) {
                Ok(payload) => payload,
                Err(error) => return failure(error),
            };
            let (model, options) = match shared.run(&payload) {
                Ok(prepared) => prepared,
                Err(response) => return response,
            };
            let prompt = match payload.get("prompt") {
                Some(prompt) if prompt.truthy() => py_str(prompt),
                _ => String::new(),
            };
            if payload.get("stream").is_some_and(Json::truthy) {
                return match model.stream_generate(&prompt, &options) {
                    Ok(pieces) => ndjson_stream(pieces.map(|piece| piece.map(ChatPiece::Text))),
                    Err(error) => failure(error),
                };
            }
            match model.complete(&prompt, &options) {
                Ok(result) => Response::json(&merge(
                    obj!("model" => payload.get("model").cloned().unwrap_or(Json::Null)),
                    &result.to_json(),
                )),
                Err(error) => failure(error),
            }
        });
    }
    let tasks = app.tasks.clone();
    if routes.allow_download {
        let store = store.clone();
        let tasks = tasks.clone();
        app.api_methods(&format!("{base}/download"), &["POST"], move |request: &Request| {
            let payload = match body_of(request) {
                Ok(payload) => payload,
                Err(error) => return failure(error),
            };
            let url = match payload.get("url") {
                Some(url) if url.truthy() => py_str(url),
                _ => String::new(),
            };
            let parts = split_url(&url);
            let host = parts
                .as_ref()
                .map(|(_, netloc, _)| {
                    let netloc = netloc.rsplit('@').next().unwrap_or_default();
                    let host = match netloc.strip_prefix('[') {
                        Some(rest) => rest.split(']').next().unwrap_or_default(),
                        None => netloc.split(':').next().unwrap_or_default(),
                    };
                    host.to_lowercase()
                })
                .unwrap_or_default();
            if !hosts.is_empty() && !hosts.contains(&host) {
                let shown = if host.is_empty() { "that URL" } else { host.as_str() };
                return error_response(403, &format!("downloads from {shown} are not allowed"));
            }
            if parts.as_ref().map(|(scheme, _, _)| scheme.as_str()) != Some("https") {
                return error_response(400, "only https:// downloads are allowed");
            }
            let text = |key: &str| payload.get(key).filter(|v| !v.is_null()).map(py_str);
            let name = text("name");
            let sha256 = text("sha256");
            let store = store.clone();
            let job_url = url.clone();
            let spawned = tasks.spawn_with_metadata("llm-download", "llm", obj!("url" => url.as_str()), move |ctx| {
                let report = |done: u64, total: Option<u64>| {
                    ctx.set_metadata(
                        "progress",
                        obj!("done" => done, "total" => total.map_or(Json::Null, Json::from)),
                    );
                };
                let cancel = || ctx.cancelled();
                let options = DownloadOptions {
                    sha256,
                    progress: Some(&report),
                    cancel: Some(&cancel),
                    ..DownloadOptions::default()
                };
                store
                    .download(&job_url, name.as_deref(), None, None, &options, true)
                    .map(|record| record.to_json())
                    .map_err(|e| e.to_string())
            });
            match spawned {
                Ok(task) => Response::json(&obj!("task" => task.id)).status(202),
                Err(message) => error_response(503, &message),
            }
        });
    }
    if routes.allow_train {
        let store = store.clone();
        let tasks = tasks.clone();
        let limits = routes.train_limits.clone();
        app.api_methods(&format!("{base}/train"), &["POST"], move |request: &Request| {
            let spec = match body_of(request).and_then(|payload| training_spec(&payload, &limits)) {
                Ok(spec) => spec,
                Err(error) => return failure(error),
            };
            let model = match ByteLanguageModel::new(spec.context, spec.embedding, &spec.hidden, spec.seed) {
                Ok(model) => model,
                Err(error) => return error_response(400, &error.to_string()),
            };
            let store = store.clone();
            let metadata = obj!("name" => spec.name.as_str(), "epochs" => spec.epochs);
            let spawned = tasks.spawn_with_metadata("llm-train", "llm", metadata, move |ctx| {
                let mut model = model;
                let progress = |epoch: i64, loss: f64| {
                    ctx.set_metadata("epoch", epoch);
                    ctx.set_metadata("loss", loss);
                };
                let fit = crate::ia_lm::LmFitOptions {
                    epochs: spec.epochs,
                    learning_rate: spec.learning_rate,
                    seed: spec.seed,
                    progress: Some(&progress),
                    task: Some(&ctx),
                    ..crate::ia_lm::LmFitOptions::default()
                };
                let fitted = match (&spec.conversations, &spec.texts) {
                    (Some(conversations), _) => model.fit_chat(conversations, &fit),
                    (None, Some(texts)) => model.fit(texts, &fit),
                    (None, None) => Ok(Vec::new()),
                };
                fitted.map_err(|e| e.to_string())?;
                store
                    .add(&model, Some(&spec.name), None, "F32")
                    .map(|record| record.to_json())
                    .map_err(|e| e.to_string())
            });
            match spawned {
                Ok(task) => Response::json(&obj!("task" => task.id)).status(202),
                Err(message) => error_response(503, &message),
            }
        });
    }
    if routes.allow_download || routes.allow_train || routes.allow_import {
        let tasks = tasks.clone();
        app.api(&format!("{base}/tasks"), move |request: &Request| {
            let task = request
                .query_param("id")
                .and_then(|id| id.parse::<u64>().ok())
                .and_then(|id| tasks.get(id));
            let Some(task) = task else {
                return error_response(404, "unknown task");
            };
            let mut snapshot = task.snapshot();
            if task.status() == crate::tasks::TaskStatus::Done {
                if let Ok(result) = task.result(Some(Duration::ZERO)) {
                    snapshot.set("result", result);
                }
            }
            Response::json(&snapshot)
        });
    }
    if routes.allow_import {
        let import_store = store.clone();
        app.api_methods(&format!("{base}/import"), &["POST"], move |request: &Request| {
            let result = body_of(request).and_then(|payload| {
                let format = match payload.get("format") {
                    None | Some(Json::Null) => None,
                    Some(Json::Str(format)) => Some(format.clone()),
                    Some(_) => return value("format must be a string"),
                };
                let path = match payload.get("path") {
                    Some(path) if path.truthy() => py_str(path),
                    _ => String::new(),
                };
                let name = payload.get("name").filter(|n| !n.is_null()).map(py_str);
                import_store.import_file(&path, name.as_deref(), None, false, true, format.as_deref())
            });
            match result {
                Ok(record) => Response::json(&record.to_json()).status(201),
                Err(error @ (LlmError::Value(_) | LlmError::NotFound(_) | LlmError::Exists(_))) => {
                    error_response(400, error.message())
                }
                Err(_) => internal_error(),
            }
        });
        let store = store.clone();
        let tasks = tasks.clone();
        app.api_methods(&format!("{base}/convert"), &["POST"], move |request: &Request| {
            let payload = match body_of(request) {
                Ok(payload) => payload,
                Err(error) => return failure(error),
            };
            let source = match payload.get("source") {
                Some(Json::Str(source)) if !source.is_empty() => source.clone(),
                _ => return error_response(400, "send the source: a stored model id or a local path"),
            };
            let name = match payload.get("name") {
                None | Some(Json::Null) => None,
                Some(Json::Str(name)) => Some(name.clone()),
                Some(_) => return error_response(400, "name must be a string"),
            };
            let dtype = match payload.get("dtype") {
                None | Some(Json::Null) => None,
                Some(Json::Str(dtype)) => Some(dtype.clone()),
                Some(_) => return error_response(400, "dtype must be a string"),
            };
            let store = store.clone();
            let metadata = obj!("source" => source.as_str());
            let spawned = tasks.spawn_with_metadata("llm-convert", "llm", metadata, move |_ctx| {
                store
                    .convert(&source, name.as_deref(), None, dtype.as_deref())
                    .map(|record| record.to_json())
                    .map_err(|e| e.to_string())
            });
            match spawned {
                Ok(task) => Response::json(&obj!("task" => task.id)).status(202),
                Err(message) => error_response(503, &message),
            }
        });
    }
    if routes.allow_delete {
        let store = store.clone();
        app.api_methods(&format!("{base}/delete"), &["POST"], move |request: &Request| {
            let result = body_of(request).and_then(|payload| {
                let id = match payload.get("id") {
                    Some(id) if id.truthy() => py_str(id),
                    _ => String::new(),
                };
                store.remove(&id)
            });
            match result {
                Ok(record) => Response::json(&obj!("deleted" => record.id)),
                Err(LlmError::Key(_)) => error_response(404, "unknown model"),
                Err(error) => failure(error),
            }
        });
    }
    if let Some(openai_path) = &routes.openai_path {
        let openai_base = format!("/{}", openai_path.trim_matches('/'));
        if openai_base != "/" || !openai_path.is_empty() {
            let models_store = store.clone();
            let remote = remote.clone();
            app.api(&format!("{openai_base}/models"), move |_request: &Request| {
                let names = models_store
                    .list()
                    .into_iter()
                    .map(|r| r.id)
                    .chain(remote.iter().cloned());
                let data: Vec<Json> = names
                    .map(|name| obj!("id" => name, "object" => "model", "owned_by" => "wsbuilder"))
                    .collect();
                obj!("object" => "list", "data" => Json::Array(data))
            });
            let shared = shared.clone();
            app.api_methods(
                &format!("{openai_base}/chat/completions"),
                &["POST"],
                move |request: &Request| openai_chat(&shared, request),
            );
        }
    }
    Ok(store)
}

fn openai_chat(shared: &Shared, request: &Request) -> Response {
    let payload = match body_of(request) {
        Ok(payload) => payload,
        Err(error) => return failure(error),
    };
    let (model, options) = match shared.run(&payload) {
        Ok(prepared) => prepared,
        Err(response) => return response,
    };
    let messages = payload
        .get("messages")
        .filter(|m| m.truthy())
        .cloned()
        .unwrap_or(Json::Array(Vec::new()));
    let tools = match payload_tools(&payload) {
        Ok(tools) => tools,
        Err(error) => return failure(error),
    };
    let created = crate::timeutil::now_unix().floor() as i64;
    let completion_id = format!("chatcmpl-{}", random_hex());
    let name = payload.get("model").cloned().unwrap_or(Json::Null);
    if payload.get("stream").is_some_and(Json::truthy) {
        let pieces = match model.stream_chat_tools(&messages, &tools, &options) {
            Ok(pieces) => pieces,
            Err(error) => return failure(error),
        };
        let chunk = {
            let completion_id = completion_id.clone();
            let name = name.clone();
            move |delta: Json, finish: Json| {
                obj!(
                    "id" => completion_id.as_str(),
                    "object" => "chat.completion.chunk",
                    "created" => created,
                    "model" => name.clone(),
                    "choices" => Json::Array(vec![obj!("index" => 0, "delta" => delta, "finish_reason" => finish)]),
                )
            }
        };
        let last_chunk = chunk.clone();
        let calls = Arc::new(AtomicUsize::new(0));
        let seen = calls.clone();
        let events = pieces
            .map_while(Result::ok)
            .map(move |piece| {
                let delta = match piece {
                    ChatPiece::Text(text) => obj!("content" => text),
                    ChatPiece::ToolCall(call) => {
                        let index = obj!("index" => seen.fetch_add(1, Ordering::Relaxed));
                        obj!("tool_calls" => Json::Array(vec![merge(index, &call.to_json())]))
                    }
                };
                let event = chunk(delta, Json::Null);
                format!("data: {}\n\n", event.py_dumps(false)).into_bytes()
            })
            .chain(std::iter::once_with(move || {
                let called = calls.load(Ordering::Relaxed) > 0;
                let last = last_chunk(Json::object(), Json::from(if called { "tool_calls" } else { "stop" }));
                format!("data: {}\n\ndata: [DONE]\n\n", last.py_dumps(true)).into_bytes()
            }));
        return Response::stream(events, "text/event-stream").header("Cache-Control", "no-cache");
    }
    match model.chat_tools(&messages, &tools, &options) {
        Ok(result) => {
            let finish = result
                .finish_reason
                .clone()
                .filter(|f| !f.is_empty())
                .unwrap_or_else(|| "stop".into());
            Response::json(&obj!(
                "id" => completion_id,
                "object" => "chat.completion",
                "created" => created,
                "model" => name,
                "choices" => Json::Array(vec![obj!(
                    "index" => 0,
                    "message" => result.message(),
                    "finish_reason" => finish,
                )]),
                "usage" => result.usage.unwrap_or(Json::Null),
            ))
        }
        Err(error) => failure(error),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn names_and_paths() {
        assert_eq!(slug("Qwen3 8B (Q4_K_M)!"), "qwen3-8b-q4_k_m");
        assert_eq!(slug("..."), "model");
        assert_eq!(slug("--a--"), "a");
        assert!(safe_id("qwen3-8b"));
        assert!(!safe_id(".staging"));
        assert!(!safe_id("Qwen"));
        assert!(!safe_id(&"a".repeat(129)));
        assert_eq!(safe_filename("a/b\\c.gguf").unwrap(), "c.gguf");
        assert_eq!(
            safe_filename("x/.hidden").unwrap_err().to_string(),
            "unsafe file name 'x/.hidden'"
        );
        assert_eq!(split_ext("model.tar.gz"), "model.tar");
        assert_eq!(split_ext("model"), "model");
        assert!(graph_mark(b"{\n \"format\" :\t\"wsbuilder-graph\"}"));
        assert!(!graph_mark(b"{\"format\": \"something-else\"}"));
        assert_eq!(
            join_url("https://hub.example/a/b/file?x=1", "/cdn/f"),
            "https://hub.example/cdn/f"
        );
        assert_eq!(join_url("https://hub.example/a/b", "c"), "https://hub.example/a/c");
        assert_eq!(
            join_url("https://hub.example/a", "//cdn.example/x"),
            "https://cdn.example/x"
        );
        assert_eq!(
            relative_name(Some(&Json::from("../w.ndjson")), "weights")
                .unwrap_err()
                .to_string(),
            "weights '../w.ndjson' must be a plain path inside the model directory"
        );
        assert_eq!(
            relative_name(Some(&Json::from("Model.JSON")), "weights")
                .unwrap_err()
                .to_string(),
            "weights 'Model.JSON' uses a reserved file name"
        );
        assert_eq!(
            relative_name(Some(&Json::from("a\\b.ndjson")), "w").unwrap(),
            "a/b.ndjson"
        );
    }

    #[test]
    fn training_payloads() {
        let limits = DEFAULT_TRAIN_LIMITS;
        let spec = training_spec(&obj!("texts" => "hola"), &limits).unwrap();
        assert_eq!(spec.texts, Some(vec!["hola".to_string()]));
        assert_eq!(
            (spec.context, spec.embedding, spec.hidden.clone(), spec.epochs),
            (24, 12, vec![96], 10)
        );
        let message = |payload: Json| training_spec(&payload, &limits).unwrap_err().to_string();
        assert_eq!(message(obj!()), "send either texts or conversations");
        assert_eq!(message(obj!("texts" => 3)), "texts must be a list of strings");
        assert_eq!(
            message(obj!("texts" => "a", "hidden" => 513)),
            "hidden must list 1 to 4 sizes up to 512"
        );
        assert_eq!(
            message(obj!("texts" => "a", "learning_rate" => true)),
            "learning_rate must be a number in (0, 10]"
        );
        assert_eq!(
            message(obj!("texts" => "a", "context" => 0)),
            "context must be an integer between 1 and 128"
        );
    }

    #[test]
    fn readable_dumps() {
        let value = obj!("content" => "ñ\u{1F600}", "n" => Json::Array(vec![Json::from(1), Json::Null]));
        assert_eq!(value.py_dumps(false), "{\"content\": \"ñ\u{1F600}\", \"n\": [1, null]}");
        assert_eq!(
            value.py_dumps(true),
            "{\"content\": \"\\u00f1\\ud83d\\ude00\", \"n\": [1, null]}"
        );
    }
    #[test]
    fn a_small_stored_model_is_the_draft() {
        /// Un grafo mínimo: la matriz de entrada y la de salida.
        fn add(store: &ModelStore, id: &str, vocab: usize, size: u64, architecture: &str) -> ModelRecord {
            let directory = store.root.join(id);
            fs::create_dir_all(&directory).unwrap();
            let values = vec![0.5f64; vocab * 4];
            let mut weights = ModelWriter::new(Some(architecture), Some(id));
            for name in ["embed", "head"] {
                weights
                    .add_tensor(name, &values, Some(&[vocab, 4]), "F32", "base64")
                    .unwrap();
            }
            weights.write(directory.join("w.ndjson")).unwrap();
            let spec = format!(
                r#"{{"format": "wsbuilder-graph", "version": 1, "name": "{id}", "weights": "w.ndjson",
                "config": {{"context_length": 64}}, "generation": {{}}, "graph": {{"embed": {{"weight": "embed"}},
                "blocks": {{"count": 1, "ops": [{{"op": "silu", "in": ["x"], "out": "x"}}]}},
                "head": {{"ops": [{{"op": "linear", "in": ["x"], "out": "logits", "weight": "head"}}]}}}}}}"#
            );
            fs::write(directory.join("model.json"), spec).unwrap();
            let manifest = obj!(
                "id" => id, "filename" => "model.json", "format" => "graph", "size" => size,
                "summary" => obj!("architecture" => architecture)
            );
            fs::write(directory.join(MANIFEST), manifest.dump()).unwrap();
            store.get(id).unwrap()
        }
        let root = std::env::temp_dir().join(format!("wsbuilder-draft-{}", random_hex()));
        let store = ModelStore::new(Some(&root)).unwrap();
        let big = add(&store, "big", 8, 1000, "tiny");
        let draft = || {
            let model = graph_model(&big.path(), &LoadOptions::default()).unwrap();
            store.find_draft(&big, &model);
            model.draft().map(|draft| draft.name.clone())
        };
        assert_eq!(draft(), None);
        // Otro vocabulario, otra arquitectura o demasiado grande.
        add(&store, "words", 9, 10, "tiny");
        add(&store, "other", 8, 10, "else");
        add(&store, "close", 8, 251, "tiny");
        assert_eq!(draft(), None);
        add(&store, "quarter", 8, 250, "tiny");
        assert_eq!(draft().as_deref(), Some("quarter"));
        add(&store, "tenth", 8, 100, "tiny");
        assert_eq!(draft().as_deref(), Some("tenth"));
        // A mano, el vocabulario distinto es un error.
        let load = |id: &str| graph_model(&store.get(id).unwrap().path(), &LoadOptions::default()).unwrap();
        let error = load("big").set_draft(Some(Arc::new(load("words")))).unwrap_err();
        assert_eq!(error.to_string(), "the draft model 'words' has another vocabulary");
        // Y se carga igual desde fuera.
        let model = store.load("big", &LoadOptions::default()).unwrap();
        assert_eq!(model.name, "big");
        store.close();
        fs::remove_dir_all(&root).unwrap();
    }
}
