//! El formato de modelos de wsbuilder: un modelo y sus pesos en un fichero
//! NDJSON (un objeto JSON por línea).
//!
//! - **Línea 1, el modelo**: `{"format": "wsbuilder-model", "version": 1,
//!   "architecture": ..., "name": ..., "metadata": {...}, "tensor_count": N}`.
//! - **Líneas 2..N+1, los pesos**: un tensor por línea,
//!   `{"tensor": "blk.0.weight", "shape": [2, 3], "dtype": "F32", "data": [...]}`
//!   (valores planos en orden de filas), o en versión 2
//!   `{"tensor": ..., "shape": ..., "dtype": ..., "encoding": "base64", "data": "<base64>"}`
//!   con los bytes little-endian; `"data"` va al final para indexar la línea
//!   sin analizarla.
//! - dtypes: `F64`, `F32`, `F16`, `BF16`, `I32`, `I64` y los bloques de ggml
//!   (`Q8_0`, `Q4_0`, `Q4_1`, `Q5_0`, `Q5_1`, `Q2_K`..`Q6_K` y de IQ1 a IQ4, solo
//!   base64).
//!   NaN e infinitos se escriben como `"NaN"`, `"Infinity"`, `"-Infinity"`.
//!
//! [`ModelReader`] indexa los tensores al abrir y lee cada uno bajo demanda;
//! [`ModelWriter`] escribe de forma atómica.

use std::fmt;
use std::fs::File;
use std::io::{BufRead, BufReader, Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

use crate::crypto::{base64_decode, base64_encode};
use crate::json::Json;
use crate::unicode::py_repr;
use crate::weights::{self, bf16_bits, round_float, FloatKind, TensorArray};

/// Valor de `"format"` en la línea del modelo.
pub const MODEL_FORMAT: &str = "wsbuilder-model";
/// Versión más nueva que se lee y escribe.
pub const MODEL_FORMAT_VERSION: i64 = 2;
/// dtypes admitidos.
pub const MODEL_DTYPES: &[&str] = &[
    "F64", "F32", "F16", "BF16", "I32", "I64", "Q8_0", "Q4_0", "Q4_1", "Q5_0", "Q5_1", "Q2_K", "Q3_K", "Q4_K", "Q5_K",
    "Q6_K", "IQ1_S", "IQ1_M", "IQ2_XXS", "IQ2_XS", "IQ2_S", "IQ3_XXS", "IQ3_S", "IQ4_NL", "IQ4_XS",
];
/// Codificaciones de los datos.
pub const MODEL_ENCODINGS: &[&str] = &["json", "base64"];
/// Las líneas más largas se rechazan.
pub const DEFAULT_MAX_LINE_BYTES: u64 = 4 * 1024 * 1024 * 1024;

const FLOAT_DTYPES: &[&str] = &["F64", "F32", "F16", "BF16"];
const V1_DTYPES: &[&str] = &["F64", "F32", "F16", "I32", "I64"];
const NAME_LIMIT: usize = 1024;
const MAX_DIMS: usize = 8;
const CHECK_CHUNK: usize = 1 << 20;
const DATA_KEY: &[u8] = b"\"data\":\"";

/// Fichero que no es un modelo NDJSON válido (`ModelFormatError`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ModelFormatError(pub String);

impl fmt::Display for ModelFormatError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for ModelFormatError {}

impl From<weights::WeightsError> for ModelFormatError {
    fn from(err: weights::WeightsError) -> Self {
        ModelFormatError(err.0)
    }
}

/// Resultado de este módulo.
pub type ModelResult<T> = Result<T, ModelFormatError>;

fn err<T>(message: impl Into<String>) -> ModelResult<T> {
    Err(ModelFormatError(message.into()))
}

fn io_err(error: std::io::Error) -> ModelFormatError {
    ModelFormatError(error.to_string())
}

fn is_block(dtype: &str) -> bool {
    MODEL_DTYPES.contains(&dtype) && !FLOAT_DTYPES.contains(&dtype) && dtype != "I32" && dtype != "I64"
}

fn float_kind(dtype: &str) -> Option<FloatKind> {
    match dtype {
        "F64" => Some(FloatKind::F64),
        "F32" => Some(FloatKind::F32),
        "F16" => Some(FloatKind::F16),
        "BF16" => Some(FloatKind::BF16),
        _ => None,
    }
}

fn item_size(dtype: &str) -> usize {
    match dtype {
        "F64" | "I64" => 8,
        "F32" | "I32" => 4,
        _ => 2,
    }
}

fn check_dtype(name: &str) -> ModelResult<String> {
    let dtype = name.to_uppercase();
    if MODEL_DTYPES.contains(&dtype.as_str()) {
        Ok(dtype)
    } else {
        err(format!(
            "unknown dtype {}; use one of {}",
            py_repr(name),
            MODEL_DTYPES.join(", ")
        ))
    }
}

fn shape_text(dims: &[usize]) -> String {
    format!(
        "[{}]",
        dims.iter().map(|d| d.to_string()).collect::<Vec<_>>().join(", ")
    )
}

fn check_shape(shape: &[usize]) -> ModelResult<Vec<usize>> {
    if shape.is_empty() || shape.len() > MAX_DIMS {
        return err(format!("bad shape {}", shape_text(shape)));
    }
    Ok(shape.to_vec())
}

fn shape_from_json(value: Option<&Json>) -> ModelResult<Vec<usize>> {
    let bad = || {
        ModelFormatError(format!(
            "bad shape {}",
            value.map(|v| v.dump()).unwrap_or_else(|| "None".into())
        ))
    };
    let dims = match value {
        Some(Json::Int(n)) => vec![*n],
        Some(Json::Array(items)) => items
            .iter()
            .map(|item| match item {
                Json::Int(n) => Ok(*n),
                Json::Float(f) if f.fract() == 0.0 && f.is_finite() => Ok(*f as i64),
                _ => Err(bad()),
            })
            .collect::<Result<Vec<_>, _>>()?,
        _ => return Err(bad()),
    };
    if dims.is_empty() || dims.len() > MAX_DIMS || dims.iter().any(|&d| d < 0) {
        return Err(bad());
    }
    Ok(dims.into_iter().map(|d| d as usize).collect())
}

fn count(dims: &[usize]) -> usize {
    dims.iter().product()
}

fn nbytes(name: &str, dtype: &str, dims: &[usize]) -> ModelResult<usize> {
    let total = count(dims);
    if is_block(dtype) {
        let (block, block_bytes) = weights::ggml_block(dtype).unwrap_or((1, 1));
        if dims[dims.len() - 1] % block != 0 {
            return err(format!(
                "tensor {}: the last dimension of a {dtype} tensor must be a multiple of {block}",
                py_repr(name)
            ));
        }
        return Ok(total / block * block_bytes);
    }
    Ok(total * item_size(dtype))
}

fn int_range(dtype: &str) -> (i64, i64) {
    if dtype == "I32" {
        (i32::MIN as i64, i32::MAX as i64)
    } else {
        (i64::MIN, i64::MAX)
    }
}

fn encode_float(value: f64, dtype: &str) -> Json {
    let number = round_float(value, float_kind(dtype).unwrap_or(FloatKind::F64));
    if number.is_nan() {
        Json::Str("NaN".into())
    } else if number.is_infinite() {
        Json::Str(if number > 0.0 { "Infinity" } else { "-Infinity" }.into())
    } else {
        Json::Float(number)
    }
}

/// Un número de un tensor: real o entero.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Number {
    /// Valor real.
    Float(f64),
    /// Valor entero.
    Int(i64),
}

impl From<f64> for Number {
    fn from(value: f64) -> Self {
        Number::Float(value)
    }
}

impl From<f32> for Number {
    fn from(value: f32) -> Self {
        Number::Float(value as f64)
    }
}

impl From<i64> for Number {
    fn from(value: i64) -> Self {
        Number::Int(value)
    }
}

impl From<i32> for Number {
    fn from(value: i32) -> Self {
        Number::Int(value as i64)
    }
}

fn encode_value(value: Number, dtype: &str) -> ModelResult<Json> {
    if float_kind(dtype).is_some() {
        let number = match value {
            Number::Float(f) => f,
            Number::Int(i) => i as f64,
        };
        return Ok(encode_float(number, dtype));
    }
    let number = match value {
        Number::Int(i) => i,
        Number::Float(f) if f.is_finite() && f.fract() == 0.0 => {
            if !(-9.223372036854776e18..9.223372036854776e18).contains(&f) {
                return err(format!("{} does not fit in {dtype}", f as i128));
            }
            f as i64
        }
        Number::Float(f) => {
            return err(format!(
                "{dtype} tensors hold integers, not {}",
                crate::json::py_float_repr(f)
            ));
        }
    };
    let (low, high) = int_range(dtype);
    if !(low..=high).contains(&number) {
        return err(format!("{number} does not fit in {dtype}"));
    }
    Ok(Json::Int(number))
}

fn decode_value(value: &Json, dtype: &str) -> ModelResult<Number> {
    if float_kind(dtype).is_some() {
        return match value {
            Json::Str(s) => match s.as_str() {
                "NaN" => Ok(Number::Float(f64::NAN)),
                "Infinity" => Ok(Number::Float(f64::INFINITY)),
                "-Infinity" => Ok(Number::Float(f64::NEG_INFINITY)),
                _ => err(format!("bad float value {}", py_repr(s))),
            },
            Json::Int(i) => Ok(Number::Float(*i as f64)),
            Json::Float(f) => Ok(Number::Float(*f)),
            other => err(format!("bad float value {}", other.dump())),
        };
    }
    match value {
        Json::Int(i) => {
            let (low, high) = int_range(dtype);
            if (low..=high).contains(i) {
                Ok(Number::Int(*i))
            } else {
                err(format!("{i} does not fit in {dtype}"))
            }
        }
        other => err(format!("{dtype} tensors hold integers, not {}", other.dump())),
    }
}

fn encode_bytes(values: &[Number], dtype: &str) -> ModelResult<Vec<u8>> {
    if is_block(dtype) {
        return err(format!("{dtype} tensors are written from bytes: use add_tensor_bytes"));
    }
    let mut out = Vec::with_capacity(values.len() * item_size(dtype));
    for &value in values {
        let float = || match value {
            Number::Float(f) => f,
            Number::Int(i) => i as f64,
        };
        match dtype {
            "BF16" => out.extend_from_slice(&bf16_bits(float()).to_le_bytes()),
            "F64" => out.extend_from_slice(&float().to_le_bytes()),
            "F32" => out.extend_from_slice(&(round_float(float(), FloatKind::F32) as f32).to_le_bytes()),
            "F16" => {
                let rounded = round_float(float(), FloatKind::F16);
                let bits = weights::f64_to_f16_bits(rounded).unwrap_or(0x7C00);
                out.extend_from_slice(&bits.to_le_bytes());
            }
            _ => {
                let Json::Int(number) = encode_value(value, dtype)? else {
                    unreachable!()
                };
                if dtype == "I32" {
                    out.extend_from_slice(&(number as i32).to_le_bytes());
                } else {
                    out.extend_from_slice(&number.to_le_bytes());
                }
            }
        }
    }
    Ok(out)
}

fn json_object(raw: &[u8], what: &str) -> ModelResult<Json> {
    let text = std::str::from_utf8(raw).map_err(|_| ModelFormatError(format!("{what} is not valid JSON")))?;
    match Json::parse(text.trim_end_matches(['\n', '\r'])) {
        Ok(value @ Json::Object(_)) => Ok(value),
        Ok(_) => err(format!("{what} is not a JSON object")),
        Err(_) => err(format!("{what} is not valid JSON")),
    }
}

fn check_header(header: Json) -> ModelResult<Json> {
    if header.get("format").and_then(Json::as_str) != Some(MODEL_FORMAT) {
        return err(format!("not a {MODEL_FORMAT} file"));
    }
    let version = match header.get("version") {
        Some(Json::Int(v)) if *v >= 1 => *v,
        _ => return err("the model line has no valid version"),
    };
    if version > MODEL_FORMAT_VERSION {
        return err(format!(
            "format version {version} is newer than this reader ({MODEL_FORMAT_VERSION})"
        ));
    }
    if !matches!(header.get("tensor_count"), Some(Json::Int(c)) if *c >= 0) {
        return err("the model line has no valid tensor_count");
    }
    if !matches!(header.get("metadata"), None | Some(Json::Object(_))) {
        return err("metadata must be a JSON object");
    }
    for key in ["architecture", "name"] {
        if !matches!(header.get(key), None | Some(Json::Null) | Some(Json::Str(_))) {
            return err(format!("{key} must be a string"));
        }
    }
    Ok(header)
}

fn read_line_limited<R: BufRead>(reader: &mut R, limit: u64, out: &mut Vec<u8>) -> std::io::Result<usize> {
    out.clear();
    reader.take(limit + 1).read_until(b'\n', out)
}

/// La primera línea (el modelo) de un fichero, validada.
pub fn read_model_header(path: impl AsRef<Path>) -> ModelResult<Json> {
    read_model_header_with(path, 64 * 1024 * 1024)
}

/// Como [`read_model_header`] con otro límite de línea.
pub fn read_model_header_with(path: impl AsRef<Path>, max_line_bytes: u64) -> ModelResult<Json> {
    let mut reader = BufReader::new(File::open(path).map_err(io_err)?);
    let mut line = Vec::new();
    read_line_limited(&mut reader, max_line_bytes, &mut line).map_err(io_err)?;
    if line.len() as u64 > max_line_bytes {
        return err("the model line is too long");
    }
    if line.iter().all(u8::is_ascii_whitespace) {
        return err("the file is empty");
    }
    check_header(json_object(&line, "the model line")?)
}

/// `true` si `path` empieza por una línea de modelo válida.
pub fn is_model_file(path: impl AsRef<Path>) -> bool {
    let path = path.as_ref();
    let mut first = [0u8; 1];
    match File::open(path).and_then(|mut f| f.read_exact(&mut first)) {
        Ok(()) if first[0] == b'{' => read_model_header(path).is_ok(),
        _ => false,
    }
}

fn b64_value(c: u8) -> bool {
    c.is_ascii_alphanumeric() || c == b'+' || c == b'/'
}

fn check_base64(name: &str, text: &[u8], nbytes: usize) -> ModelResult<()> {
    let padding = (3 - nbytes % 3) % 3;
    if text.len() != 4 * nbytes.div_ceil(3) {
        return err(format!("tensor {} has base64 data of the wrong length", py_repr(name)));
    }
    let body_end = text.len() - padding;
    let invalid = || ModelFormatError(format!("tensor {} has invalid base64 data", py_repr(name)));
    if text[body_end..].iter().any(|&c| c != b'=') {
        return Err(invalid());
    }
    for chunk in text[..body_end].chunks(CHECK_CHUNK) {
        if !chunk.iter().all(|&c| b64_value(c)) {
            return Err(invalid());
        }
    }
    Ok(())
}

fn b64decode(name: &str, text: &[u8]) -> ModelResult<Vec<u8>> {
    std::str::from_utf8(text)
        .ok()
        .and_then(base64_decode)
        .ok_or_else(|| ModelFormatError(format!("tensor {} has invalid base64 data", py_repr(name))))
}

fn is_json_space(c: u8) -> bool {
    matches!(c, b' ' | b'\t' | b'\r' | b'\n')
}

/// Separa una línea base64 canónica sin analizar su cadena de datos:
/// `(entrada sin datos, inicio, longitud)`.
fn fast_base64_entry(line: &[u8]) -> Option<(Json, usize, usize)> {
    let mut end = line.len();
    while end > 0 && is_json_space(line[end - 1]) {
        end -= 1;
    }
    if end < 2 || &line[end - 2..end] != b"\"}" {
        return None;
    }
    let position = line[..end].windows(DATA_KEY.len()).rposition(|w| w == DATA_KEY)?;
    if position < 1 {
        return None;
    }
    let mut before = position as isize - 1;
    while before >= 0 && is_json_space(line[before as usize]) {
        before -= 1;
    }
    if before < 0 || !matches!(line[before as usize], b',' | b'{') {
        return None;
    }
    let start = position + DATA_KEY.len();
    if line[start..end - 2].iter().any(|&c| c == b'"' || c == b'\\') {
        return None;
    }
    let mut head = line[..position].to_vec();
    head.extend_from_slice(b"\"data\":null}");
    let entry = Json::parse(std::str::from_utf8(&head).ok()?).ok()?;
    if entry.get("encoding").and_then(Json::as_str) != Some("base64") {
        return None;
    }
    Some((entry, start, end - 2 - start))
}

struct Shared {
    path: PathBuf,
    file: Mutex<Option<File>>,
}

impl Shared {
    fn read_bytes(&self, offset: u64, length: usize) -> ModelResult<Vec<u8>> {
        let mut guard = self.file.lock().unwrap_or_else(|p| p.into_inner());
        let Some(file) = guard.as_mut() else {
            return err("the reader is closed");
        };
        file.seek(SeekFrom::Start(offset)).map_err(io_err)?;
        let mut data = vec![0u8; length];
        let mut filled = 0;
        while filled < length {
            match file.read(&mut data[filled..]) {
                Ok(0) => break,
                Ok(n) => filled += n,
                Err(e) if e.kind() == std::io::ErrorKind::Interrupted => {}
                Err(e) => return Err(io_err(e)),
            }
        }
        if filled != length {
            return err("the file changed on disk");
        }
        Ok(data)
    }
}

/// Un tensor de un [`ModelReader`]: su forma ahora, sus valores bajo demanda.
#[derive(Clone)]
pub struct ModelTensor {
    /// Nombre (`blk.0.weight`).
    pub name: String,
    /// Dimensiones.
    pub shape: Vec<usize>,
    /// dtype (`F32`, `Q4_K`...).
    pub dtype: String,
    /// `"json"` o `"base64"`.
    pub encoding: String,
    /// Bytes de los datos.
    pub nbytes: usize,
    shared: Arc<Shared>,
    offset: u64,
    length: usize,
    data_start: Option<u64>,
    data_length: usize,
}

impl fmt::Debug for ModelTensor {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "<ModelTensor {} {} {:?}>", self.name, self.dtype, self.shape)
    }
}

impl ModelTensor {
    /// Número de valores.
    pub fn element_count(&self) -> usize {
        count(&self.shape)
    }

    fn entry(&self) -> ModelResult<Json> {
        let raw = self.shared.read_bytes(self.offset, self.length)?;
        let entry = json_object(&raw, &format!("tensor {}", py_repr(&self.name)))?;
        if entry.get("tensor").and_then(Json::as_str) != Some(self.name.as_str()) {
            return err(format!("tensor {} changed on disk", py_repr(&self.name)));
        }
        Ok(entry)
    }

    fn changed(&self) -> ModelFormatError {
        ModelFormatError(format!("tensor {} changed on disk", py_repr(&self.name)))
    }

    fn base64_text(&self) -> ModelResult<Vec<u8>> {
        if let Some(start) = self.data_start {
            return self.shared.read_bytes(start, self.data_length);
        }
        match self.entry()?.get("data") {
            Some(Json::Str(s)) => Ok(s.as_bytes().to_vec()),
            _ => Err(self.changed()),
        }
    }

    /// Los bytes little-endian del tensor (codificados desde los valores en
    /// los tensores JSON).
    pub fn raw(&self) -> ModelResult<Vec<u8>> {
        if self.encoding == "base64" {
            let data = b64decode(&self.name, &self.base64_text()?)?;
            if data.len() != self.nbytes {
                return Err(self.changed());
            }
            return Ok(data);
        }
        encode_bytes(&self.numbers()?, &self.dtype)
    }

    fn numbers(&self) -> ModelResult<Vec<Number>> {
        let entry = self.entry()?;
        let Some(Json::Array(items)) = entry.get("data") else {
            return Err(self.changed());
        };
        items.iter().map(|value| decode_value(value, &self.dtype)).collect()
    }

    /// Los valores convertidos: `F32` para F32/F16/BF16 y bloques, `F64` para
    /// F64 e `I64` para I32/I64 (como `to_array()`).
    pub fn to_array(&self) -> ModelResult<TensorArray> {
        if self.encoding == "base64" {
            return Ok(weights::convert(&self.dtype, &self.raw()?, self.element_count())?);
        }
        let numbers = self.numbers()?;
        let as_f64 = |n: &Number| match *n {
            Number::Float(f) => f,
            Number::Int(i) => i as f64,
        };
        Ok(match self.dtype.as_str() {
            "F64" => TensorArray::F64(numbers.iter().map(as_f64).collect()),
            "F32" | "F16" | "BF16" => TensorArray::F32(numbers.iter().map(|n| as_f64(n) as f32).collect()),
            _ => TensorArray::I64(
                numbers
                    .iter()
                    .map(|n| match *n {
                        Number::Int(i) => i,
                        Number::Float(f) => f as i64,
                    })
                    .collect(),
            ),
        })
    }

    /// Los valores planos como `f64`.
    pub fn values(&self) -> ModelResult<Vec<f64>> {
        Ok(self.to_array()?.to_f64())
    }

    fn check_2d(&self) -> ModelResult<(usize, usize)> {
        if self.shape.len() != 2 {
            return err(format!(
                "{} has shape {}, not 2-D",
                py_repr(&self.name),
                py_tuple(&self.shape)
            ));
        }
        Ok((self.shape[0], self.shape[1]))
    }

    /// Un tensor 2-D como filas.
    pub fn rows(&self) -> ModelResult<Vec<Vec<f64>>> {
        let (_, width) = self.check_2d()?;
        let flat = self.values()?;
        Ok(if width == 0 {
            vec![Vec::new(); self.shape[0]]
        } else {
            flat.chunks(width).map(<[f64]>::to_vec).collect()
        })
    }

    /// `true` si [`row_array`](Self::row_array) lee solo los bytes de la fila.
    pub fn row_reads(&self) -> bool {
        self.encoding == "base64" && self.data_start.is_some()
    }

    fn rows_bytes(&self, first_row: usize, end_row: usize) -> ModelResult<Vec<u8>> {
        let row_bytes = self.nbytes / self.shape[0];
        let start = first_row * row_bytes;
        let end = end_row * row_bytes;
        let first = start - start % 3;
        let last = (end.div_ceil(3) * 3).min(self.nbytes);
        let begin = first / 3 * 4;
        let text = self.shared.read_bytes(
            self.data_start.unwrap_or(0) + begin as u64,
            last.div_ceil(3) * 4 - begin,
        )?;
        let data = b64decode(&self.name, &text)?;
        if data.len() < end - first {
            return Err(self.changed());
        }
        Ok(data[start - first..end - first].to_vec())
    }

    /// Fila `index` de un tensor 2-D (en base64 solo se lee esa fila).
    pub fn row_array(&self, index: usize) -> ModelResult<TensorArray> {
        let (rows, width) = self.check_2d()?;
        if index >= rows {
            return err(format!("row {index} is out of range for {}", py_repr(&self.name)));
        }
        if !self.row_reads() {
            return Ok(self.to_array()?.slice(index * width, (index + 1) * width));
        }
        Ok(weights::convert(
            &self.dtype,
            &self.rows_bytes(index, index + 1)?,
            width,
        )?)
    }

    /// Todas las filas de un tensor 2-D, leídas ~1 MiB cada vez.
    pub fn row_arrays(&self) -> ModelResult<Vec<TensorArray>> {
        let (rows, width) = self.check_2d()?;
        if !self.row_reads() {
            let flat = self.to_array()?;
            return Ok((0..rows).map(|r| flat.slice(r * width, (r + 1) * width)).collect());
        }
        let step = (CHECK_CHUNK / (self.nbytes / rows.max(1)).max(1)).max(1);
        let mut out = Vec::with_capacity(rows);
        let mut first = 0;
        while first < rows {
            let last = rows.min(first + step);
            let flat = weights::convert(&self.dtype, &self.rows_bytes(first, last)?, (last - first) * width)?;
            out.extend((0..last - first).map(|r| flat.slice(r * width, (r + 1) * width)));
            first = last;
        }
        Ok(out)
    }

    /// Los bytes de un tensor 2-D en trozos de filas enteras (~1 MiB).
    pub fn raw_chunks(&self) -> ModelResult<Vec<Vec<u8>>> {
        let (rows, _) = self.check_2d()?;
        if !self.row_reads() {
            return Ok(vec![self.raw()?]);
        }
        let step = (CHECK_CHUNK / (self.nbytes / rows.max(1)).max(1)).max(1);
        let mut out = Vec::new();
        let mut first = 0;
        while first < rows {
            let last = rows.min(first + step);
            out.push(self.rows_bytes(first, last)?);
            first = last;
        }
        Ok(out)
    }
}

fn py_tuple(dims: &[usize]) -> String {
    match dims {
        [one] => format!("({one},)"),
        _ => format!(
            "({})",
            dims.iter().map(|d| d.to_string()).collect::<Vec<_>>().join(", ")
        ),
    }
}

/// Lee un modelo NDJSON: valida la cabecera y cada línea de tensor al abrir
/// y recuerda dónde está cada uno. Las lecturas son seguras entre hilos.
pub struct ModelReader {
    /// Ruta del fichero.
    pub path: PathBuf,
    /// Límite de bytes por línea.
    pub max_line_bytes: u64,
    /// Tamaño del fichero.
    pub file_size: u64,
    /// La línea del modelo.
    pub header: Json,
    /// `metadata` de la cabecera.
    pub metadata: Json,
    /// Los tensores en orden.
    pub tensors: Vec<ModelTensor>,
    shared: Arc<Shared>,
}

impl fmt::Debug for ModelReader {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "<ModelReader {} {} {} tensors>",
            self.path.display(),
            self.architecture().unwrap_or("None"),
            self.tensors.len()
        )
    }
}

impl ModelReader {
    /// Abre e indexa `path`.
    pub fn open(path: impl AsRef<Path>) -> ModelResult<ModelReader> {
        ModelReader::open_with(path, DEFAULT_MAX_LINE_BYTES)
    }

    /// Abre con otro límite de bytes por línea.
    pub fn open_with(path: impl AsRef<Path>, max_line_bytes: u64) -> ModelResult<ModelReader> {
        let path = path.as_ref().to_path_buf();
        let file = File::open(&path).map_err(io_err)?;
        let file_size = file.metadata().map_err(io_err)?.len();
        let mut reader = BufReader::with_capacity(1 << 16, file.try_clone().map_err(io_err)?);
        let mut line = Vec::new();
        read_line_limited(&mut reader, max_line_bytes, &mut line).map_err(io_err)?;
        if line.len() as u64 > max_line_bytes {
            return err("the model line is too long");
        }
        if line.iter().all(u8::is_ascii_whitespace) {
            return err("the file is empty");
        }
        let header = check_header(json_object(&line, "the model line")?)?;
        let metadata = match header.get("metadata") {
            Some(m @ Json::Object(_)) => m.clone(),
            _ => Json::object(),
        };
        let shared = Arc::new(Shared {
            path: path.clone(),
            file: Mutex::new(Some(file)),
        });
        let mut tensors: Vec<ModelTensor> = Vec::new();
        let mut names = std::collections::HashSet::new();
        let mut offset = line.len() as u64;
        let mut line_number = 1;
        loop {
            let read = read_line_limited(&mut reader, max_line_bytes, &mut line).map_err(io_err)?;
            if read == 0 {
                break;
            }
            line_number += 1;
            if line.len() as u64 > max_line_bytes {
                return err(format!("line {line_number} is longer than max_line_bytes"));
            }
            let line_offset = offset;
            offset += line.len() as u64;
            if line.iter().all(u8::is_ascii_whitespace) {
                continue;
            }
            let tensor = match fast_base64_entry(&line) {
                Some((entry, start, length)) => check_tensor(
                    &entry,
                    line_number,
                    line_offset,
                    line.len(),
                    Some((&line[start..start + length], Some(line_offset + start as u64))),
                    &shared,
                )?,
                None => {
                    let entry = json_object(&line, &format!("line {line_number}"))?;
                    check_tensor(&entry, line_number, line_offset, line.len(), None, &shared)?
                }
            };
            if !names.insert(tensor.name.clone()) {
                return err(format!("tensor {} appears twice", py_repr(&tensor.name)));
            }
            tensors.push(tensor);
        }
        let expected = header.get("tensor_count").and_then(Json::as_i64).unwrap_or(0);
        if tensors.len() as i64 != expected {
            return err(format!(
                "the model line announces {expected} tensors but the file has {}",
                tensors.len()
            ));
        }
        Ok(ModelReader {
            path,
            max_line_bytes,
            file_size,
            header,
            metadata,
            tensors,
            shared,
        })
    }

    /// `architecture` de la cabecera.
    pub fn architecture(&self) -> Option<&str> {
        self.header.get("architecture").and_then(Json::as_str)
    }

    /// `name` de la cabecera.
    pub fn name(&self) -> Option<&str> {
        self.header.get("name").and_then(Json::as_str)
    }

    /// Versión del fichero.
    pub fn version(&self) -> i64 {
        self.header.get("version").and_then(Json::as_i64).unwrap_or(1)
    }

    /// Total de valores de todos los tensores.
    pub fn parameter_count(&self) -> usize {
        self.tensors.iter().map(ModelTensor::element_count).sum()
    }

    /// `true` tras [`close`](Self::close).
    pub fn closed(&self) -> bool {
        self.shared.file.lock().unwrap_or_else(|p| p.into_inner()).is_none()
    }

    /// Tensor por nombre (`KeyError: no tensor 'x'`).
    pub fn tensor(&self, name: &str) -> ModelResult<&ModelTensor> {
        self.tensors
            .iter()
            .find(|t| t.name == name)
            .ok_or_else(|| ModelFormatError(format!("no tensor {}", py_repr(name))))
    }

    /// `true` si existe el tensor.
    pub fn contains(&self, name: &str) -> bool {
        self.tensors.iter().any(|t| t.name == name)
    }

    /// Nombres de los tensores en orden.
    pub fn names(&self) -> Vec<&str> {
        self.tensors.iter().map(|t| t.name.as_str()).collect()
    }

    /// Lo que quiere saber quien elige o carga el modelo.
    pub fn summary(&self) -> Json {
        let mut dtypes = Json::object();
        for tensor in &self.tensors {
            let previous = dtypes.get(&tensor.dtype).and_then(Json::as_i64).unwrap_or(0);
            dtypes.set(&tensor.dtype, previous + tensor.element_count() as i64);
        }
        let mut out = Json::object();
        out.set("format", "ndjson");
        out.set("version", self.version());
        out.set("name", self.name().map(Json::from).unwrap_or(Json::Null));
        out.set(
            "architecture",
            self.architecture().map(Json::from).unwrap_or(Json::Null),
        );
        out.set("parameters", self.parameter_count() as i64);
        out.set("tensors", self.tensors.len() as i64);
        out.set("dtypes", dtypes);
        out.set("metadata", self.metadata.clone());
        out.set("file_size", self.file_size as i64);
        out
    }

    /// Cierra el fichero; los tensores dejan de poder leerse.
    pub fn close(&self) {
        self.shared.file.lock().unwrap_or_else(|p| p.into_inner()).take();
    }

    /// Ruta del fichero abierto.
    pub fn file_path(&self) -> &Path {
        &self.shared.path
    }
}

fn check_tensor(
    entry: &Json,
    line_number: usize,
    offset: u64,
    length: usize,
    data: Option<(&[u8], Option<u64>)>,
    shared: &Arc<Shared>,
) -> ModelResult<ModelTensor> {
    let name = match entry.get("tensor") {
        Some(Json::Str(s)) if !s.is_empty() && s.chars().count() <= NAME_LIMIT => s.clone(),
        _ => return err(format!("line {line_number} has no valid tensor name")),
    };
    let dtype = match entry.get("dtype") {
        None => "F64".to_string(),
        Some(Json::Str(s)) => check_dtype(s)?,
        Some(other) => check_dtype(&other.dump())?,
    };
    let shape = shape_from_json(entry.get("shape"))?;
    let encoding = match entry.get("encoding") {
        None => "json".to_string(),
        Some(Json::Str(s)) if MODEL_ENCODINGS.contains(&s.as_str()) => s.clone(),
        Some(other) => {
            let shown = other.as_str().map(py_repr).unwrap_or_else(|| other.dump());
            return err(format!("tensor {} has an unknown encoding {shown}", py_repr(&name)));
        }
    };
    let size = nbytes(&name, &dtype, &shape)?;
    let mut tensor = ModelTensor {
        name,
        shape,
        dtype,
        encoding,
        nbytes: size,
        shared: Arc::clone(shared),
        offset,
        length,
        data_start: None,
        data_length: 0,
    };
    if tensor.encoding == "base64" {
        match data {
            Some((text, start)) => {
                check_base64(&tensor.name, text, size)?;
                tensor.data_start = start;
                tensor.data_length = text.len();
            }
            None => {
                let Some(Json::Str(text)) = entry.get("data") else {
                    return err(format!("tensor {} has no base64 data string", py_repr(&tensor.name)));
                };
                check_base64(&tensor.name, text.as_bytes(), size)?;
            }
        }
        return Ok(tensor);
    }
    if is_block(&tensor.dtype) {
        return err(format!(
            "tensor {}: {} tensors must use base64",
            py_repr(&tensor.name),
            tensor.dtype
        ));
    }
    let Some(Json::Array(values)) = entry.get("data") else {
        return err(format!("tensor {} has no data list", py_repr(&tensor.name)));
    };
    let needed = count(&tensor.shape);
    if values.len() != needed {
        return err(format!(
            "tensor {} has {} values but shape {} needs {needed}",
            py_repr(&tensor.name),
            values.len(),
            shape_text(&tensor.shape)
        ));
    }
    for value in values {
        decode_value(value, &tensor.dtype)?;
    }
    Ok(tensor)
}

/// Origen de los bytes de un tensor base64.
pub type BytesSource = Box<dyn Fn() -> Result<Vec<u8>, String> + Send + Sync>;

enum TensorData {
    Json(Vec<Json>),
    Bytes(Vec<u8>),
    Lazy(BytesSource, usize),
}

struct PendingTensor {
    name: String,
    shape: Vec<usize>,
    dtype: String,
    data: TensorData,
}

/// Construye un modelo NDJSON; [`write`](Self::write) lo escribe de forma
/// atómica y [`to_bytes`](Self::to_bytes) lo devuelve.
#[derive(Default)]
pub struct ModelWriter {
    /// `architecture` de la cabecera.
    pub architecture: Option<String>,
    /// `name` de la cabecera.
    pub name: Option<String>,
    /// Metadatos (objeto JSON en orden de inserción).
    pub metadata: Vec<(String, Json)>,
    tensors: Vec<PendingTensor>,
}

impl fmt::Debug for ModelWriter {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ModelWriter")
            .field("architecture", &self.architecture)
            .field("name", &self.name)
            .field("tensors", &self.tensors.len())
            .finish()
    }
}

fn plain_json(value: &Json) -> bool {
    match value {
        Json::Float(f) => f.is_finite(),
        Json::Array(items) => items.iter().all(plain_json),
        Json::Object(fields) => fields.iter().all(|(_, v)| plain_json(v)),
        _ => true,
    }
}

impl ModelWriter {
    /// Escritor vacío.
    pub fn new(architecture: Option<&str>, name: Option<&str>) -> ModelWriter {
        ModelWriter {
            architecture: architecture.map(str::to_string),
            name: name.map(str::to_string),
            ..ModelWriter::default()
        }
    }

    /// Guarda un metadato (cualquier JSON sin NaN ni infinitos).
    pub fn add_metadata(&mut self, key: &str, value: impl Into<Json>) -> ModelResult<&mut Self> {
        let value = value.into();
        if !plain_json(&value) {
            return err(format!(
                "metadata {} is not plain JSON: Out of range float values are not JSON compliant",
                py_repr(key)
            ));
        }
        match self.metadata.iter_mut().find(|(k, _)| k == key) {
            Some(slot) => slot.1 = value,
            None => self.metadata.push((key.to_string(), value)),
        }
        Ok(self)
    }

    fn check_name(&self, name: &str) -> ModelResult<String> {
        if name.is_empty() || name.chars().count() > NAME_LIMIT {
            return err("tensor names are 1 to 1024 characters");
        }
        if self.tensors.iter().any(|t| t.name == name) {
            return err(format!("tensor {} was already added", py_repr(name)));
        }
        Ok(name.to_string())
    }

    /// Añade un tensor de números (`shape` por defecto: `[len]`).
    pub fn add_tensor<N: Into<Number> + Copy>(
        &mut self,
        name: &str,
        values: &[N],
        shape: Option<&[usize]>,
        dtype: &str,
        encoding: &str,
    ) -> ModelResult<&mut Self> {
        let name = self.check_name(name)?;
        let dtype = check_dtype(dtype)?;
        if !MODEL_ENCODINGS.contains(&encoding) {
            return err(format!(
                "unknown encoding {}; use one of ('json', 'base64')",
                py_repr(encoding)
            ));
        }
        if is_block(&dtype) {
            return err(format!("{dtype} tensors are written from bytes: use add_tensor_bytes"));
        }
        let default_shape = [values.len()];
        let dims = check_shape(shape.unwrap_or(&default_shape))?;
        if values.len() != count(&dims) {
            return err(format!(
                "tensor {} has {} values but shape {} needs {}",
                py_repr(&name),
                values.len(),
                shape_text(&dims),
                count(&dims)
            ));
        }
        let numbers: Vec<Number> = values.iter().map(|&v| v.into()).collect();
        let data = if encoding == "base64" {
            TensorData::Bytes(encode_bytes(&numbers, &dtype)?)
        } else {
            TensorData::Json(
                numbers
                    .iter()
                    .map(|&n| encode_value(n, &dtype))
                    .collect::<ModelResult<_>>()?,
            )
        };
        self.tensors.push(PendingTensor {
            name,
            shape: dims,
            dtype,
            data,
        });
        Ok(self)
    }

    /// Añade un tensor 2-D desde sus filas.
    pub fn add_rows(&mut self, name: &str, rows: &[Vec<f64>], dtype: &str, encoding: &str) -> ModelResult<&mut Self> {
        let width = rows.first().map(Vec::len).unwrap_or(0);
        let flat: Vec<f64> = rows.iter().flatten().copied().collect();
        self.add_tensor(name, &flat, Some(&[rows.len(), width]), dtype, encoding)
    }

    /// Añade un tensor desde sus bytes little-endian (se guarda en base64).
    pub fn add_tensor_bytes(
        &mut self,
        name: &str,
        data: Vec<u8>,
        shape: &[usize],
        dtype: &str,
    ) -> ModelResult<&mut Self> {
        let name = self.check_name(name)?;
        let dtype = check_dtype(dtype)?;
        let dims = check_shape(shape)?;
        let size = nbytes(&name, &dtype, &dims)?;
        if data.len() != size {
            return err(format!(
                "tensor {} has {} bytes but shape {} of {dtype} needs {size}",
                py_repr(&name),
                data.len(),
                shape_text(&dims)
            ));
        }
        self.tensors.push(PendingTensor {
            name,
            shape: dims,
            dtype,
            data: TensorData::Bytes(data),
        });
        Ok(self)
    }

    /// Como [`add_tensor_bytes`](Self::add_tensor_bytes) con los bytes
    /// producidos al escribir (un conversor tiene un tensor en memoria cada vez).
    pub fn add_tensor_lazy(
        &mut self,
        name: &str,
        source: BytesSource,
        shape: &[usize],
        dtype: &str,
    ) -> ModelResult<&mut Self> {
        let name = self.check_name(name)?;
        let dtype = check_dtype(dtype)?;
        let dims = check_shape(shape)?;
        let size = nbytes(&name, &dtype, &dims)?;
        self.tensors.push(PendingTensor {
            name,
            shape: dims,
            dtype,
            data: TensorData::Lazy(source, size),
        });
        Ok(self)
    }

    /// Número de tensores añadidos.
    pub fn tensor_count(&self) -> usize {
        self.tensors.len()
    }

    fn header(&self) -> Json {
        let version = if self
            .tensors
            .iter()
            .any(|t| !matches!(t.data, TensorData::Json(_)) || !V1_DTYPES.contains(&t.dtype.as_str()))
        {
            2
        } else {
            1
        };
        let mut header = Json::object();
        header.set("format", MODEL_FORMAT);
        header.set("version", version as i64);
        if let Some(architecture) = &self.architecture {
            header.set("architecture", architecture.as_str());
        }
        if let Some(name) = &self.name {
            header.set("name", name.as_str());
        }
        header.set("metadata", Json::Object(self.metadata.clone()));
        header.set("tensor_count", self.tensors.len() as i64);
        header
    }

    fn write_parts(&self, out: &mut dyn Write) -> ModelResult<()> {
        let mut line = self.header().dump();
        line.push('\n');
        out.write_all(line.as_bytes()).map_err(io_err)?;
        for tensor in &self.tensors {
            let mut meta = Json::object();
            meta.set("tensor", tensor.name.as_str());
            meta.set(
                "shape",
                Json::Array(tensor.shape.iter().map(|&d| Json::Int(d as i64)).collect()),
            );
            meta.set("dtype", tensor.dtype.as_str());
            let bytes = match &tensor.data {
                TensorData::Json(values) => {
                    meta.set("data", Json::Array(values.clone()));
                    let mut line = meta.dump();
                    line.push('\n');
                    out.write_all(line.as_bytes()).map_err(io_err)?;
                    continue;
                }
                TensorData::Bytes(bytes) => std::borrow::Cow::Borrowed(bytes),
                TensorData::Lazy(source, expected) => {
                    let bytes = source().map_err(ModelFormatError)?;
                    if bytes.len() != *expected {
                        return err(format!(
                            "tensor {} produced {} bytes, not {expected}",
                            py_repr(&tensor.name),
                            bytes.len()
                        ));
                    }
                    std::borrow::Cow::Owned(bytes)
                }
            };
            meta.set("encoding", "base64");
            let mut head = meta.dump();
            head.pop();
            head.push_str(",\"data\":\"");
            out.write_all(head.as_bytes()).map_err(io_err)?;
            for chunk in bytes.chunks(3 << 18) {
                out.write_all(base64_encode(chunk).as_bytes()).map_err(io_err)?;
            }
            out.write_all(b"\"}\n").map_err(io_err)?;
        }
        Ok(())
    }

    /// El fichero completo en memoria.
    pub fn to_bytes(&self) -> ModelResult<Vec<u8>> {
        let mut out = Vec::new();
        self.write_parts(&mut out)?;
        Ok(out)
    }

    /// Escribe el fichero (fichero temporal + `rename`) y devuelve la ruta.
    pub fn write(&self, path: impl AsRef<Path>) -> ModelResult<PathBuf> {
        let path = path.as_ref().to_path_buf();
        let absolute = if path.is_absolute() {
            path.clone()
        } else {
            std::env::current_dir().map_err(io_err)?.join(&path)
        };
        let directory = absolute
            .parent()
            .map(Path::to_path_buf)
            .unwrap_or_else(|| PathBuf::from("."));
        std::fs::create_dir_all(&directory).map_err(io_err)?;
        let base = absolute
            .file_name()
            .map(|n| n.to_string_lossy().into_owned())
            .unwrap_or_default();
        let temporary = directory.join(format!(".{base}.tmp-{}", crate::crypto::uuid4().replace('-', "")));
        let result = (|| {
            let mut file = std::io::BufWriter::new(File::create(&temporary).map_err(io_err)?);
            self.write_parts(&mut file)?;
            let file = file.into_inner().map_err(|e| io_err(e.into_error()))?;
            file.sync_all().map_err(io_err)?;
            std::fs::rename(&temporary, &absolute).map_err(io_err)
        })();
        if result.is_err() {
            let _ = std::fs::remove_file(&temporary);
        }
        result.map(|()| path)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn temp_path(name: &str) -> PathBuf {
        std::env::temp_dir().join(format!("wsb-ndjson-{}-{name}", std::process::id()))
    }

    #[test]
    fn writes_and_reads_json_and_base64_tensors() {
        let mut writer = ModelWriter::new(Some("test.arch"), Some("demo"));
        writer.add_metadata("layers", 2i64).unwrap();
        writer
            .add_tensor(
                "w",
                &[0.1, f64::NAN, 2.0, f64::NEG_INFINITY],
                Some(&[2, 2]),
                "F32",
                "json",
            )
            .unwrap();
        writer.add_tensor("b", &[1i64, -2, 3], None, "I32", "json").unwrap();
        writer
            .add_tensor("e", &[0.5f64; 6], Some(&[3, 2]), "BF16", "base64")
            .unwrap();
        let mut q = vec![0x00, 0x38];
        q.extend((0..32).map(|i| i as u8));
        writer.add_tensor_bytes("q", q, &[1, 32], "Q8_0").unwrap();
        assert!(writer
            .add_tensor("w", &[1.0], None, "F64", "json")
            .unwrap_err()
            .0
            .contains("already added"));
        assert!(writer
            .add_tensor("x", &[1.5], None, "I64", "json")
            .unwrap_err()
            .0
            .contains("hold integers, not 1.5"));
        let text = String::from_utf8(writer.to_bytes().unwrap()).unwrap();
        let mut lines = text.lines();
        assert_eq!(
            lines.next().unwrap(),
            r#"{"format":"wsbuilder-model","version":2,"architecture":"test.arch","name":"demo","metadata":{"layers":2},"tensor_count":4}"#
        );
        assert_eq!(
            lines.next().unwrap(),
            r#"{"tensor":"w","shape":[2,2],"dtype":"F32","data":[0.10000000149011612,"NaN",2.0,"-Infinity"]}"#
        );
        let path = temp_path("model.ndjson");
        writer.write(&path).unwrap();
        assert!(is_model_file(&path));
        let reader = ModelReader::open(&path).unwrap();
        assert_eq!(reader.architecture(), Some("test.arch"));
        assert_eq!(reader.names(), ["w", "b", "e", "q"]);
        let w = reader.tensor("w").unwrap().values().unwrap();
        assert!((w[0] - 0.1).abs() < 1e-7 && w[1].is_nan() && w[3] == f64::NEG_INFINITY);
        assert_eq!(
            reader.tensor("b").unwrap().to_array().unwrap(),
            TensorArray::I64(vec![1, -2, 3])
        );
        let e = reader.tensor("e").unwrap();
        assert!(e.row_reads());
        assert_eq!(e.row_array(2).unwrap(), TensorArray::F32(vec![0.5, 0.5]));
        assert_eq!(reader.tensor("q").unwrap().values().unwrap()[3], 1.5);
        assert_eq!(reader.parameter_count(), 4 + 3 + 6 + 32);
        assert_eq!(reader.tensor("zz").unwrap_err().0, "no tensor 'zz'");
        reader.close();
        assert!(reader.closed());
        std::fs::remove_file(&path).unwrap();
    }

    #[test]
    fn rejects_bad_files() {
        let path = temp_path("bad.ndjson");
        std::fs::write(
            &path,
            "{\"format\":\"wsbuilder-model\",\"version\":1,\"tensor_count\":1}\n",
        )
        .unwrap();
        assert_eq!(
            ModelReader::open(&path).unwrap_err().0,
            "the model line announces 1 tensors but the file has 0"
        );
        std::fs::write(&path, "{\"format\":\"x\"}\n").unwrap();
        assert!(!is_model_file(&path));
        std::fs::write(
            &path,
            "{\"format\":\"wsbuilder-model\",\"version\":2,\"tensor_count\":1}\n\
             {\"tensor\":\"t\",\"shape\":[2],\"dtype\":\"F32\",\"encoding\":\"base64\",\"data\":\"AAAA\"}\n",
        )
        .unwrap();
        assert_eq!(
            ModelReader::open(&path).unwrap_err().0,
            "tensor 't' has base64 data of the wrong length"
        );
        std::fs::remove_file(&path).unwrap();
    }
}
