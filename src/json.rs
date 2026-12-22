//! JSON (RFC 8259) escrito desde cero: valor, parser y serializador.
//!
//! - Los objetos conservan el orden de insercion, asi que una respuesta se
//!   serializa siempre con las claves en el orden en que se dieron.
//! - Enteros (`i64`) y flotantes (`f64`) se distinguen.
//! - El parser limita la profundidad de anidamiento: un cuerpo hostil como
//!   `[[[[...]]]]` no puede agotar la pila del hilo.
//! - La salida es compacta (`separators=(",", ":")`) y sin escapar UTF-8
//!   (`ensure_ascii=False`).

use std::fmt::Write as _;

/// Profundidad maxima de arrays/objetos anidados al parsear.
pub const MAX_DEPTH: usize = 128;

#[derive(Debug, Clone, PartialEq)]
pub enum Json {
    Null,
    Bool(bool),
    Int(i64),
    Float(f64),
    Str(String),
    Array(Vec<Json>),
    Object(Vec<(String, Json)>),
}

impl Json {
    /// Objeto vacio.
    pub fn object() -> Json {
        Json::Object(Vec::new())
    }

    /// Array vacio.
    pub fn array() -> Json {
        Json::Array(Vec::new())
    }

    /// Inserta o reemplaza `key` en un objeto (no hace nada en otros tipos).
    pub fn set(&mut self, key: &str, value: impl Into<Json>) -> &mut Json {
        if let Json::Object(fields) = self {
            let value = value.into();
            if let Some(slot) = fields.iter_mut().find(|(k, _)| k == key) {
                slot.1 = value;
            } else {
                fields.push((key.to_string(), value));
            }
        }
        self
    }

    /// Anade un elemento a un array (no hace nada en otros tipos).
    pub fn push(&mut self, value: impl Into<Json>) -> &mut Json {
        if let Json::Array(items) = self {
            items.push(value.into());
        }
        self
    }

    /// Campo `key` de un objeto.
    pub fn get(&self, key: &str) -> Option<&Json> {
        match self {
            Json::Object(fields) => fields.iter().find(|(k, _)| k == key).map(|(_, v)| v),
            _ => None,
        }
    }

    /// Elemento `index` de un array.
    pub fn at(&self, index: usize) -> Option<&Json> {
        match self {
            Json::Array(items) => items.get(index),
            _ => None,
        }
    }

    pub fn as_str(&self) -> Option<&str> {
        match self {
            Json::Str(s) => Some(s),
            _ => None,
        }
    }

    pub fn as_i64(&self) -> Option<i64> {
        match self {
            Json::Int(n) => Some(*n),
            Json::Float(f) if f.fract() == 0.0 && f.is_finite() => Some(*f as i64),
            _ => None,
        }
    }

    pub fn as_f64(&self) -> Option<f64> {
        match self {
            Json::Int(n) => Some(*n as f64),
            Json::Float(f) => Some(*f),
            _ => None,
        }
    }

    pub fn as_bool(&self) -> Option<bool> {
        match self {
            Json::Bool(b) => Some(*b),
            _ => None,
        }
    }

    pub fn as_array(&self) -> Option<&Vec<Json>> {
        match self {
            Json::Array(items) => Some(items),
            _ => None,
        }
    }

    pub fn is_null(&self) -> bool {
        matches!(self, Json::Null)
    }

    /// Serializa en forma compacta.
    pub fn dump(&self) -> String {
        let mut out = String::new();
        self.write_to(&mut out);
        out
    }

    /// Serializa con sangría de `indent` espacios: un elemento por línea,
    /// `": "` entre clave y valor y UTF-8 sin escapar.
    pub fn dump_indent(&self, indent: usize) -> String {
        let mut out = String::new();
        self.write_indented(&mut out, indent, 0);
        out
    }

    /// Serializa en una línea con separadores legibles:
    /// `", "` y `": "` entre elementos; con `ensure_ascii` lo que no es ASCII
    /// va como `\uXXXX` (pares sustitutos fuera del plano básico).
    pub fn py_dumps(&self, ensure_ascii: bool) -> String {
        let mut out = String::new();
        self.write_py(&mut out, ensure_ascii);
        out
    }

    fn write_py(&self, out: &mut String, ascii: bool) {
        match self {
            Json::Str(s) if ascii => {
                let mut escaped = String::new();
                write_string(s, &mut escaped);
                for c in escaped.chars() {
                    if c.is_ascii() {
                        out.push(c);
                    } else {
                        let mut units = [0u16; 2];
                        for unit in c.encode_utf16(&mut units) {
                            let _ = write!(out, "\\u{:04x}", unit);
                        }
                    }
                }
            }
            Json::Array(items) => {
                out.push('[');
                for (i, item) in items.iter().enumerate() {
                    if i > 0 {
                        out.push_str(", ");
                    }
                    item.write_py(out, ascii);
                }
                out.push(']');
            }
            Json::Object(fields) => {
                out.push('{');
                for (i, (k, v)) in fields.iter().enumerate() {
                    if i > 0 {
                        out.push_str(", ");
                    }
                    Json::Str(k.clone()).write_py(out, ascii);
                    out.push_str(": ");
                    v.write_py(out, ascii);
                }
                out.push('}');
            }
            other => other.write_to(out),
        }
    }

    fn write_indented(&self, out: &mut String, indent: usize, level: usize) {
        let newline = |out: &mut String, level: usize| {
            out.push('\n');
            out.extend(std::iter::repeat(' ').take(indent * level));
        };
        match self {
            Json::Array(items) if !items.is_empty() => {
                out.push('[');
                for (i, item) in items.iter().enumerate() {
                    if i > 0 {
                        out.push(',');
                    }
                    newline(out, level + 1);
                    item.write_indented(out, indent, level + 1);
                }
                newline(out, level);
                out.push(']');
            }
            Json::Object(fields) if !fields.is_empty() => {
                out.push('{');
                for (i, (k, v)) in fields.iter().enumerate() {
                    if i > 0 {
                        out.push(',');
                    }
                    newline(out, level + 1);
                    write_string(k, out);
                    out.push_str(": ");
                    v.write_indented(out, indent, level + 1);
                }
                newline(out, level);
                out.push('}');
            }
            other => other.write_to(out),
        }
    }

    fn write_to(&self, out: &mut String) {
        match self {
            Json::Null => out.push_str("null"),
            Json::Bool(true) => out.push_str("true"),
            Json::Bool(false) => out.push_str("false"),
            Json::Int(n) => {
                let _ = write!(out, "{}", n);
            }
            Json::Float(f) => write_float(*f, out),
            Json::Str(s) => write_string(s, out),
            Json::Array(items) => {
                out.push('[');
                for (i, item) in items.iter().enumerate() {
                    if i > 0 {
                        out.push(',');
                    }
                    item.write_to(out);
                }
                out.push(']');
            }
            Json::Object(fields) => {
                out.push('{');
                for (i, (k, v)) in fields.iter().enumerate() {
                    if i > 0 {
                        out.push(',');
                    }
                    write_string(k, out);
                    out.push(':');
                    v.write_to(out);
                }
                out.push('}');
            }
        }
    }

    /// Representación del valor para mensajes de error (`None`, `True`,
    /// `'texto'`, `[1, 2]`, `{'k': 1}`), para mensajes de error.
    pub fn py_repr(&self) -> String {
        match self {
            Json::Null => "None".to_string(),
            Json::Bool(true) => "True".to_string(),
            Json::Bool(false) => "False".to_string(),
            Json::Int(n) => n.to_string(),
            Json::Float(f) => py_float_repr(*f),
            Json::Str(s) => crate::unicode::py_repr(s),
            Json::Array(items) => {
                let parts: Vec<String> = items.iter().map(Json::py_repr).collect();
                format!("[{}]", parts.join(", "))
            }
            Json::Object(fields) => {
                let parts: Vec<String> = fields
                    .iter()
                    .map(|(k, v)| format!("{}: {}", crate::unicode::py_repr(k), v.py_repr()))
                    .collect();
                format!("{{{}}}", parts.join(", "))
            }
        }
    }

    /// Verdad del valor: `null`, `false`, `0`, `""`, `[]` y `{}` son falsos.
    pub fn truthy(&self) -> bool {
        match self {
            Json::Null => false,
            Json::Bool(b) => *b,
            Json::Int(n) => *n != 0,
            Json::Float(f) => *f != 0.0,
            Json::Str(s) => !s.is_empty(),
            Json::Array(items) => !items.is_empty(),
            Json::Object(fields) => !fields.is_empty(),
        }
    }

    /// Parsea un documento JSON completo.
    pub fn parse(text: &str) -> Result<Json, JsonError> {
        let mut p = Parser {
            s: text.as_bytes(),
            i: 0,
        };
        p.skip_ws();
        let value = p.value(0)?;
        p.skip_ws();
        if p.i != p.s.len() {
            return Err(p.err("trailing characters"));
        }
        Ok(value)
    }
}

impl std::fmt::Display for Json {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.dump())
    }
}

fn write_float(f: f64, out: &mut String) {
    if !f.is_finite() {
        // JSON no tiene NaN ni Infinity: se emite null en vez de un documento invalido.
        out.push_str("null");
        return;
    }
    out.push_str(&py_float_repr(f));
}

/// Digitos y exponente de `{:e}` (`"12345"`, -5 para 1.2345e-5).
fn sci_parts(text: &str) -> (String, i32) {
    let (mantissa, exponent) = text.split_once('e').unwrap_or((text, "0"));
    (
        mantissa.chars().filter(|c| *c != '.').collect(),
        exponent.parse().unwrap_or(0),
    )
}

/// Digitos mas cortos que identifican `x` (>= 0):
/// si el valor exacto queda justo a mitad entre dos candidatos de la misma
/// longitud, gana el de ultimo digito par (dtoa de David Gay), mientras que
/// `{:e}` de Rust puede elegir el otro.
fn shortest_digits(x: f64) -> (String, i32) {
    let (digits, exponent) = sci_parts(&format!("{:e}", x));
    let n = digits.len();
    let last = digits.as_bytes()[n - 1] - b'0';
    if n < 2 || last % 2 == 0 {
        return (digits, exponent);
    }
    // Empate posible solo si el valor exacto termina en el digito n+1 con un 5.
    let (near, _) = sci_parts(&format!("{:.*e}", n + 2, x));
    if near.len() < n + 3 || &near[n..n + 3] != "500" {
        return (digits, exponent);
    }
    let (exact, exact_exponent) = sci_parts(&format!("{:.*e}", 800, x));
    if exact.as_bytes()[n] != b'5' || !exact[n + 1..].bytes().all(|b| b == b'0') {
        return (digits, exponent);
    }
    let down = &exact[..n];
    let mut candidate = down.to_string();
    let mut candidate_exponent = exact_exponent;
    if (down.as_bytes()[n - 1] - b'0') % 2 == 1 {
        // El par es el de arriba: suma uno al ultimo digito con acarreo.
        let mut bytes = down.as_bytes().to_vec();
        let mut i = n;
        loop {
            if i == 0 {
                bytes.insert(0, b'1');
                bytes.pop();
                candidate_exponent += 1;
                break;
            }
            i -= 1;
            if bytes[i] == b'9' {
                bytes[i] = b'0';
            } else {
                bytes[i] += 1;
                break;
            }
        }
        candidate = String::from_utf8(bytes).unwrap();
    }
    let trimmed = candidate.trim_end_matches('0');
    let trimmed = if trimmed.is_empty() { "0" } else { trimmed };
    let text = format!("{}.{}e{}", &trimmed[..1], &trimmed[1..], candidate_exponent);
    if text.parse::<f64>() == Ok(x) {
        (trimmed.to_string(), candidate_exponent)
    } else {
        (digits, exponent)
    }
}

/// Texto mas corto de un flotante: los digitos mas cortos que vuelven al mismo valor,
/// en notacion fija si el exponente decimal esta en `-4..16` y cientifica
/// (`1e-05`, `1.5e+16`) fuera de ese rango; los enteros llevan `.0`.
pub fn py_float_repr(f: f64) -> String {
    if f.is_nan() {
        return "nan".into();
    }
    if f.is_infinite() {
        return if f > 0.0 { "inf".into() } else { "-inf".into() };
    }
    let sign = if f.is_sign_negative() { "-" } else { "" };
    let (digits, exponent) = shortest_digits(f.abs());
    let mut out = String::from(sign);
    if (-4..16).contains(&exponent) {
        if exponent < 0 {
            out.push_str("0.");
            out.extend(std::iter::repeat('0').take((-exponent - 1) as usize));
            out.push_str(&digits);
        } else {
            let point = exponent as usize + 1;
            if digits.len() <= point {
                out.push_str(&digits);
                out.extend(std::iter::repeat('0').take(point - digits.len()));
                out.push_str(".0");
            } else {
                out.push_str(&digits[..point]);
                out.push('.');
                out.push_str(&digits[point..]);
            }
        }
    } else {
        out.push_str(&digits[..1]);
        if digits.len() > 1 {
            out.push('.');
            out.push_str(&digits[1..]);
        }
        let _ = write!(out, "e{}{:02}", if exponent < 0 { '-' } else { '+' }, exponent.abs());
    }
    out
}

fn write_string(s: &str, out: &mut String) {
    out.push('"');
    for c in s.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            '\u{08}' => out.push_str("\\b"),
            '\u{0c}' => out.push_str("\\f"),
            c if (c as u32) < 0x20 => {
                let _ = write!(out, "\\u{:04x}", c as u32);
            }
            c => out.push(c),
        }
    }
    out.push('"');
}

#[derive(Debug, Clone, PartialEq)]
pub struct JsonError {
    pub message: String,
    pub position: usize,
}

impl std::fmt::Display for JsonError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{} at byte {}", self.message, self.position)
    }
}

impl std::error::Error for JsonError {}

struct Parser<'a> {
    s: &'a [u8],
    i: usize,
}

impl<'a> Parser<'a> {
    fn err(&self, msg: &str) -> JsonError {
        JsonError {
            message: msg.to_string(),
            position: self.i,
        }
    }

    fn skip_ws(&mut self) {
        while self.i < self.s.len() && matches!(self.s[self.i], b' ' | b'\t' | b'\n' | b'\r') {
            self.i += 1;
        }
    }

    fn eat(&mut self, lit: &[u8]) -> bool {
        if self.s[self.i..].starts_with(lit) {
            self.i += lit.len();
            true
        } else {
            false
        }
    }

    fn value(&mut self, depth: usize) -> Result<Json, JsonError> {
        if depth > MAX_DEPTH {
            return Err(self.err("nesting too deep"));
        }
        match self.s.get(self.i) {
            None => Err(self.err("unexpected end of input")),
            Some(b'n') if self.eat(b"null") => Ok(Json::Null),
            Some(b't') if self.eat(b"true") => Ok(Json::Bool(true)),
            Some(b'f') if self.eat(b"false") => Ok(Json::Bool(false)),
            Some(b'"') => Ok(Json::Str(self.string()?)),
            Some(b'[') => {
                self.i += 1;
                let mut items = Vec::new();
                self.skip_ws();
                if self.s.get(self.i) == Some(&b']') {
                    self.i += 1;
                    return Ok(Json::Array(items));
                }
                loop {
                    self.skip_ws();
                    items.push(self.value(depth + 1)?);
                    self.skip_ws();
                    match self.s.get(self.i) {
                        Some(b',') => self.i += 1,
                        Some(b']') => {
                            self.i += 1;
                            return Ok(Json::Array(items));
                        }
                        _ => return Err(self.err("expected ',' or ']'")),
                    }
                }
            }
            Some(b'{') => {
                self.i += 1;
                let mut fields: Vec<(String, Json)> = Vec::new();
                // Indice de claves para objetos grandes (vocabularios): evita O(n^2).
                let mut index: Option<std::collections::HashMap<String, usize>> = None;
                self.skip_ws();
                if self.s.get(self.i) == Some(&b'}') {
                    self.i += 1;
                    return Ok(Json::Object(fields));
                }
                loop {
                    self.skip_ws();
                    if self.s.get(self.i) != Some(&b'"') {
                        return Err(self.err("expected string key"));
                    }
                    let key = self.string()?;
                    self.skip_ws();
                    if self.s.get(self.i) != Some(&b':') {
                        return Err(self.err("expected ':'"));
                    }
                    self.i += 1;
                    self.skip_ws();
                    let value = self.value(depth + 1)?;
                    // Una clave repetida gana la ultima aparicion.
                    if index.is_none() && fields.len() >= 32 {
                        index = Some(fields.iter().enumerate().map(|(i, (k, _))| (k.clone(), i)).collect());
                    }
                    let existing = match &index {
                        Some(map) => map.get(&key).copied(),
                        None => fields.iter().position(|(k, _)| *k == key),
                    };
                    if let Some(slot) = existing {
                        fields[slot].1 = value;
                    } else {
                        if let Some(map) = &mut index {
                            map.insert(key.clone(), fields.len());
                        }
                        fields.push((key, value));
                    }
                    self.skip_ws();
                    match self.s.get(self.i) {
                        Some(b',') => self.i += 1,
                        Some(b'}') => {
                            self.i += 1;
                            return Ok(Json::Object(fields));
                        }
                        _ => return Err(self.err("expected ',' or '}'")),
                    }
                }
            }
            Some(c) if *c == b'-' || c.is_ascii_digit() => self.number(),
            _ => Err(self.err("unexpected character")),
        }
    }

    fn number(&mut self) -> Result<Json, JsonError> {
        let start = self.i;
        let mut is_float = false;
        if self.s.get(self.i) == Some(&b'-') {
            self.i += 1;
        }
        match self.s.get(self.i) {
            Some(b'0') => self.i += 1,
            Some(c) if c.is_ascii_digit() => {
                while self.s.get(self.i).is_some_and(|c| c.is_ascii_digit()) {
                    self.i += 1;
                }
            }
            _ => return Err(self.err("invalid number")),
        }
        if self.s.get(self.i) == Some(&b'.') {
            is_float = true;
            self.i += 1;
            let digits = self.i;
            while self.s.get(self.i).is_some_and(|c| c.is_ascii_digit()) {
                self.i += 1;
            }
            if self.i == digits {
                return Err(self.err("invalid fraction"));
            }
        }
        if matches!(self.s.get(self.i), Some(b'e') | Some(b'E')) {
            is_float = true;
            self.i += 1;
            if matches!(self.s.get(self.i), Some(b'+') | Some(b'-')) {
                self.i += 1;
            }
            let digits = self.i;
            while self.s.get(self.i).is_some_and(|c| c.is_ascii_digit()) {
                self.i += 1;
            }
            if self.i == digits {
                return Err(self.err("invalid exponent"));
            }
        }
        let text = std::str::from_utf8(&self.s[start..self.i]).map_err(|_| self.err("invalid number"))?;
        if !is_float {
            if let Ok(n) = text.parse::<i64>() {
                return Ok(Json::Int(n));
            }
        }
        text.parse::<f64>()
            .map(Json::Float)
            .map_err(|_| self.err("invalid number"))
    }

    fn hex4(&mut self) -> Result<u32, JsonError> {
        if self.i + 4 > self.s.len() {
            return Err(self.err("short unicode escape"));
        }
        let text = std::str::from_utf8(&self.s[self.i..self.i + 4]).map_err(|_| self.err("bad escape"))?;
        let v = u32::from_str_radix(text, 16).map_err(|_| self.err("bad unicode escape"))?;
        self.i += 4;
        Ok(v)
    }

    fn string(&mut self) -> Result<String, JsonError> {
        self.i += 1; // comilla de apertura
        let mut out = String::new();
        loop {
            let start = self.i;
            while self.i < self.s.len() && self.s[self.i] != b'"' && self.s[self.i] != b'\\' && self.s[self.i] >= 0x20 {
                self.i += 1;
            }
            out.push_str(std::str::from_utf8(&self.s[start..self.i]).map_err(|_| self.err("invalid UTF-8"))?);
            match self.s.get(self.i) {
                Some(b'"') => {
                    self.i += 1;
                    return Ok(out);
                }
                Some(b'\\') => {
                    self.i += 1;
                    let esc = *self.s.get(self.i).ok_or_else(|| self.err("bad escape"))?;
                    self.i += 1;
                    match esc {
                        b'"' => out.push('"'),
                        b'\\' => out.push('\\'),
                        b'/' => out.push('/'),
                        b'b' => out.push('\u{08}'),
                        b'f' => out.push('\u{0c}'),
                        b'n' => out.push('\n'),
                        b'r' => out.push('\r'),
                        b't' => out.push('\t'),
                        b'u' => {
                            let hi = self.hex4()?;
                            let code = if (0xD800..0xDC00).contains(&hi) {
                                // Par subrogado UTF-16.
                                if self.eat(b"\\u") {
                                    let lo = self.hex4()?;
                                    if !(0xDC00..0xE000).contains(&lo) {
                                        return Err(self.err("invalid surrogate pair"));
                                    }
                                    0x10000 + ((hi - 0xD800) << 10) + (lo - 0xDC00)
                                } else {
                                    return Err(self.err("lone surrogate"));
                                }
                            } else {
                                hi
                            };
                            out.push(char::from_u32(code).ok_or_else(|| self.err("invalid code point"))?);
                        }
                        _ => return Err(self.err("bad escape")),
                    }
                }
                Some(_) => return Err(self.err("control character in string")),
                None => return Err(self.err("unterminated string")),
            }
        }
    }
}

// ------------------------------------------------------------ From impls

impl From<bool> for Json {
    fn from(v: bool) -> Json {
        Json::Bool(v)
    }
}
macro_rules! from_int {
    ($($t:ty),*) => {$(
        impl From<$t> for Json {
            fn from(v: $t) -> Json { Json::Int(v as i64) }
        }
    )*};
}
from_int!(i8, i16, i32, i64, u8, u16, u32, usize, isize);
impl From<u64> for Json {
    fn from(v: u64) -> Json {
        if v <= i64::MAX as u64 {
            Json::Int(v as i64)
        } else {
            Json::Float(v as f64)
        }
    }
}
impl From<f64> for Json {
    fn from(v: f64) -> Json {
        Json::Float(v)
    }
}
impl From<f32> for Json {
    fn from(v: f32) -> Json {
        Json::Float(v as f64)
    }
}
impl From<&str> for Json {
    fn from(v: &str) -> Json {
        Json::Str(v.to_string())
    }
}
impl From<String> for Json {
    fn from(v: String) -> Json {
        Json::Str(v)
    }
}
impl From<&String> for Json {
    fn from(v: &String) -> Json {
        Json::Str(v.clone())
    }
}
impl<T: Into<Json>> From<Vec<T>> for Json {
    fn from(v: Vec<T>) -> Json {
        Json::Array(v.into_iter().map(Into::into).collect())
    }
}
impl<T: Into<Json>> From<Option<T>> for Json {
    fn from(v: Option<T>) -> Json {
        v.map_or(Json::Null, Into::into)
    }
}

/// Construye un objeto JSON conservando el orden de las claves:
///
/// ```
/// use wsbuilder::obj;
/// let v = obj! { "ok" => true, "n" => 3 };
/// assert_eq!(v.dump(), r#"{"ok":true,"n":3}"#);
/// ```
#[macro_export]
macro_rules! obj {
    () => { $crate::json::Json::Object(Vec::new()) };
    ($($key:expr => $value:expr),+ $(,)?) => {
        $crate::json::Json::Object(vec![$((($key).to_string(), $crate::json::Json::from($value))),+])
    };
}

/// Construye un array JSON: `arr![1, "dos", true]`.
#[macro_export]
macro_rules! arr {
    () => { $crate::json::Json::Array(Vec::new()) };
    ($($value:expr),+ $(,)?) => {
        $crate::json::Json::Array(vec![$($crate::json::Json::from($value)),+])
    };
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn roundtrip() {
        let text = r#"{"a":1,"b":[true,false,null],"c":"x\"y\n","d":1.5,"e":-2,"f":{}}"#;
        let v = Json::parse(text).unwrap();
        assert_eq!(v.dump(), text);
        assert_eq!(v.get("a").and_then(Json::as_i64), Some(1));
    }

    #[test]
    fn floats_keep_their_type() {
        assert_eq!(Json::Float(1.0).dump(), "1.0");
        assert_eq!(Json::Float(0.25).dump(), "0.25");
        for (value, text) in [
            (1e-5, "1e-05"),
            (1e16, "1e+16"),
            (1.5e16, "1.5e+16"),
            (123456789012345680.0, "1.2345678901234568e+17"),
            (0.0001, "0.0001"),
            (-0.0, "-0.0"),
            (1e15, "1000000000000000.0"),
            (0.1 + 0.2, "0.30000000000000004"),
            (5e-324, "5e-324"),
            (-1.7976931348623157e308, "-1.7976931348623157e+308"),
        ] {
            assert_eq!(py_float_repr(value), text);
        }
        assert_eq!(Json::Float(f64::NAN).dump(), "null");
    }

    #[test]
    fn unicode_escapes() {
        let v = Json::parse(r#""\u00e1\ud83d\ude00""#).unwrap();
        assert_eq!(v.as_str(), Some("á😀"));
        assert_eq!(v.dump(), "\"á😀\"");
        assert!(Json::parse(r#""\ud83d""#).is_err());
    }

    #[test]
    fn rejects_bad_documents() {
        for bad in ["", "{", "[1,]", "01", "1.", "\"\u{01}\"", "{\"a\" 1}", "nul", "[1] x"] {
            assert!(Json::parse(bad).is_err(), "{bad:?}");
        }
    }

    #[test]
    fn depth_is_bounded() {
        let deep = "[".repeat(MAX_DEPTH + 5) + &"]".repeat(MAX_DEPTH + 5);
        assert!(Json::parse(&deep).is_err());
    }

    #[test]
    fn macros() {
        let v = obj! { "ok" => true, "list" => arr![1, "x"] };
        assert_eq!(v.dump(), r#"{"ok":true,"list":[1,"x"]}"#);
    }
}

#[cfg(test)]
mod repr_ties {
    #[test]
    fn ties_round_to_even() {
        // Valor f32 exacto 0.83173370361328125: el empate va al par, ...812, no ...813.
        assert_eq!(
            super::py_float_repr(f64::from_bits(0x3fea_9d90_0000_0000)),
            "0.8317337036132812"
        );
        assert_eq!(super::py_float_repr(f64::from(0.1f32)), "0.10000000149011612");
        assert_eq!(super::py_float_repr(5e-324), "5e-324");
        assert_eq!(super::py_float_repr(-2.5), "-2.5");
    }
}
