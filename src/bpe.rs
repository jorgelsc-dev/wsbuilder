//! Tokenizador BPE a nivel de byte compatible con GPT-2, Qwen2/Qwen3, Llama 3,
//! Tekken (Mistral) y Seed, sin dependencias.
//!
//! [`BPETokenizer`] lee `tokenizer.json` de Hugging Face y los metadatos
//! `tokenizer.ggml.*` de GGUF. Las expresiones de división de esos
//! tokenizadores usan `\p{L}`/`\p{N}`, así que se implementan como
//! analizadores escritos a mano que siguen exactamente el orden de las
//! alternativas y el backtracking de la regex. `\s` sigue la propiedad Unicode
//! `White_Space` (la de Hugging Face), que difiere de `str.isspace()` solo en
//! U+001C..U+001F.
//!
//! ```
//! use wsbuilder::bpe::pretokenize_qwen2;
//! assert_eq!(pretokenize_qwen2("it's 2024!!"), ["it", "'s", " ", "2", "0", "2", "4", "!!"]);
//! ```

use std::cmp::Reverse;
use std::collections::{BinaryHeap, HashMap, HashSet};
use std::fmt;
use std::path::Path;
use std::sync::{Arc, Mutex, OnceLock};

use crate::json::Json;
use crate::tools::{
    check_tools, coder_call, coder_tools, qwen_call, CODER_SYSTEM, CODER_TOOLS_EXAMPLE, CODER_TOOLS_FORMAT,
    CODER_TOOLS_RULES, QWEN_CALL, QWEN_CALL_END, QWEN_THINK, QWEN_THINK_END, QWEN_TOOLS, QWEN_TOOLS_EXAMPLE,
    QWEN_TOOLS_FORMAT,
};
use crate::unicode::{self, py_repr, Form};

/// Regex de división de Qwen2/Qwen3 (dígito a dígito).
pub const QWEN2_PATTERN: &str = concat!(
    r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}",
    r"| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"
);
/// Regex de división de Llama 3 (hasta 3 dígitos).
pub const LLAMA3_PATTERN: &str = concat!(
    r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1,3}",
    r"| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"
);
/// Regex de división de GPT-2.
pub const GPT2_PATTERN: &str = r"'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+";
/// Regex de Tekken (Mistral Nemo, Mistral Small 3): palabras partidas en los
/// cambios de mayúsculas, dígitos uno a uno, sin contracciones.
pub const TEKKEN_PATTERN: &str = concat!(
    r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+",
    r"|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*",
    r"|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+"
);
/// Regex de Seed (Seed-OSS, Seed-Coder): la de Qwen2, pero los saltos de línea no se
/// unen a los signos. Los `\r\n` son los caracteres, como en su `tokenizer.json`.
pub const SEED_PATTERN: &str = concat!(
    "(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\\p{L}\\p{N}]?\\p{L}+|\\p{N}{1}",
    "| ?[^\\s\\p{L}\\p{N}\r\n]+|\\s*[\r\n]+|\\s+(?!\\S)|\\s+"
);

/// Nombres de los pre-tokenizadores incorporados (`PRETOKENIZERS`).
pub const PRETOKENIZERS: &[&str] = &["qwen2", "llama3", "gpt2", "tekken", "seed"];

const NORMALIZATION_FORMS: [&str; 4] = ["NFC", "NFD", "NFKC", "NFKD"];
/// `tokenizer.ggml.pre` de GGUF -> pre-tokenizador.
const GGUF_PRE_NAMES: &[(&str, &str)] = &[
    ("qwen2", "qwen2"),
    // DeepSeek-R1 destilado en Qwen2.5: llama.cpp lo divide como Qwen2.
    ("deepseek-r1-qwen", "qwen2"),
    ("llama-bpe", "llama3"),
    ("llama3", "llama3"),
    ("gpt-2", "gpt2"),
    ("tekken", "tekken"),
    ("gpt2", "gpt2"),
    ("seed-coder", "seed"),
];

// ---------------------------------------------------------------------------
// Errores

/// Error de los tokenizadores: de valor, de tipo o de E/S.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum TokenizerError {
    Value(String),
    Type(String),
    Io(String),
}

impl fmt::Display for TokenizerError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            TokenizerError::Value(m) | TokenizerError::Type(m) | TokenizerError::Io(m) => f.write_str(m),
        }
    }
}

impl std::error::Error for TokenizerError {}

/// Resultado de los tokenizadores.
pub type TokenizerResult<T> = Result<T, TokenizerError>;

pub(crate) fn value_err<T>(message: impl Into<String>) -> TokenizerResult<T> {
    Err(TokenizerError::Value(message.into()))
}

fn type_err<T>(message: impl Into<String>) -> TokenizerResult<T> {
    Err(TokenizerError::Type(message.into()))
}

pub(crate) fn py_tuple(items: &[&str]) -> String {
    let parts: Vec<String> = items.iter().map(|s| py_repr(s)).collect();
    format!("({})", parts.join(", "))
}

fn py_list(items: &[&str]) -> String {
    let parts: Vec<String> = items.iter().map(|s| py_repr(s)).collect();
    format!("[{}]", parts.join(", "))
}

/// Lee JSON de bytes (`_load_json`): tiene que ser un objeto.
pub(crate) fn load_json(data: &[u8]) -> TokenizerResult<Json> {
    let text = match std::str::from_utf8(data) {
        Ok(text) => text,
        Err(error) => return value_err(format!("invalid tokenizer JSON: {error}")),
    };
    match Json::parse(text) {
        Ok(json @ Json::Object(_)) => Ok(json),
        Ok(_) => value_err("tokenizer JSON must be an object"),
        Err(error) => value_err(format!("invalid tokenizer JSON: {error}")),
    }
}

pub(crate) fn read_file(path: &Path) -> TokenizerResult<Vec<u8>> {
    std::fs::read(path).map_err(|e| TokenizerError::Io(format!("{}: {e}", path.display())))
}

/// El valor de `key` como booleano (`default` si falta); ver [`Json::truthy`].
fn get_bool(spec: &Json, key: &str, default: bool) -> bool {
    spec.get(key).map_or(default, Json::truthy)
}

// ---------------------------------------------------------------------------
// Alfabeto de bytes de GPT-2

/// Tabla de GPT-2 que asigna a cada byte (0..255) un carácter imprimible.
pub fn bytes_to_unicode() -> &'static [char; 256] {
    static TABLE: OnceLock<[char; 256]> = OnceLock::new();
    TABLE.get_or_init(|| {
        let mut table = ['\0'; 256];
        let printable = |b: u32| (0x21..=0x7e).contains(&b) || (0xa1..=0xac).contains(&b) || (0xae..=0xff).contains(&b);
        let mut extra = 0;
        for byte in 0..256u32 {
            let code = if printable(byte) {
                byte
            } else {
                extra += 1;
                255 + extra
            };
            table[byte as usize] = char::from_u32(code).unwrap();
        }
        table
    })
}

/// Inverso de [`bytes_to_unicode`].
fn byte_decoder() -> &'static [i16; 324] {
    static TABLE: OnceLock<[i16; 324]> = OnceLock::new();
    TABLE.get_or_init(|| {
        let mut table = [-1i16; 324];
        for (byte, c) in bytes_to_unicode().iter().enumerate() {
            table[*c as usize] = byte as i16;
        }
        table
    })
}

fn decode_byte_char(c: char) -> Option<u8> {
    byte_decoder().get(c as usize).and_then(|&b| u8::try_from(b).ok())
}

// ---------------------------------------------------------------------------
// Pre-tokenizadores

const LETTER: u8 = 0;
const NUMBER: u8 = 1;
const SPACE: u8 = 2;
const OTHER: u8 = 3;

fn char_class(c: char) -> u8 {
    if c.is_ascii() {
        return if c.is_ascii_alphabetic() {
            LETTER
        } else if c.is_ascii_digit() {
            NUMBER
        } else if matches!(c, ' ' | '\t' | '\n' | '\x0b' | '\x0c' | '\r') {
            SPACE
        } else {
            OTHER
        };
    }
    match unicode::category(c).as_bytes()[0] {
        b'L' => LETTER,
        b'N' => NUMBER,
        _ if unicode::is_white_space(c) => SPACE,
        _ => OTHER,
    }
}

fn is_newline(c: char) -> bool {
    c == '\r' || c == '\n'
}

fn run(t: &[char], mut index: usize, end: usize, kind: u8) -> usize {
    while index < end && char_class(t[index]) == kind {
        index += 1;
    }
    index
}

fn match_whitespace(t: &[char], index: usize, end: usize, newline_alternative: bool) -> usize {
    let stop = run(t, index + 1, end, SPACE);
    if newline_alternative {
        // \s*[\r\n]+ : retrocede hasta el último salto de línea del bloque.
        for last in (index..stop).rev() {
            if is_newline(t[last]) {
                return last + 1;
            }
        }
    }
    // \s+(?!\S) : al final del texto se queda el bloque; antes de un no
    // espacio devuelve un carácter y necesita al menos uno; si no, \s+.
    if stop == end || stop - 1 == index {
        stop
    } else {
        stop - 1
    }
}

/// `'s|'t|'re|'ve|'m|'ll|'d`, con `(?i:...)` si `ignore_case` (como `re`,
/// `ſ` U+017F también es una `s`).
fn match_contraction(t: &[char], index: usize, ignore_case: bool) -> Option<usize> {
    let fold = |i: usize| -> char {
        let c = t.get(i).copied().unwrap_or('\0');
        if ignore_case {
            if c == '\u{17f}' {
                's'
            } else {
                c.to_ascii_lowercase()
            }
        } else {
            c
        }
    };
    let (c1, c2) = (fold(index + 1), fold(index + 2));
    match c1 {
        's' | 't' | 'm' | 'd' => Some(index + 2),
        'r' | 'v' if c2 == 'e' => Some(index + 3),
        'l' if c2 == 'l' => Some(index + 3),
        _ => None,
    }
}

fn match_llama_style(t: &[char], index: usize, end: usize, max_digits: usize, newlines: bool) -> usize {
    let c = t[index];
    if c == '\'' {
        if let Some(stop) = match_contraction(&t[..end], index, true) {
            return stop;
        }
    }
    let kind = char_class(c);
    // [^\r\n\p{L}\p{N}]?\p{L}+
    if kind == LETTER {
        return run(t, index + 1, end, LETTER);
    }
    if !is_newline(c) && kind != NUMBER && index + 1 < end && char_class(t[index + 1]) == LETTER {
        return run(t, index + 2, end, LETTER);
    }
    // \p{N} o \p{N}{1,3}
    if kind == NUMBER {
        return run(t, index + 1, end.min(index + max_digits), NUMBER);
    }
    // ' ?[^\s\p{L}\p{N}]+[\r\n]*', o sin los saltos de línea
    let start = if kind == OTHER {
        Some(index)
    } else if c == ' ' && index + 1 < end && char_class(t[index + 1]) == OTHER {
        Some(index + 1)
    } else {
        None
    };
    if let Some(start) = start {
        let mut stop = run(t, start + 1, end, OTHER);
        while newlines && stop < end && is_newline(t[stop]) {
            stop += 1;
        }
        return stop;
    }
    match_whitespace(t, index, end, true)
}

fn match_gpt2(t: &[char], index: usize, end: usize) -> usize {
    let c = t[index];
    if c == '\'' {
        if let Some(stop) = match_contraction(&t[..end], index, false) {
            return stop;
        }
    }
    let kind = char_class(c);
    if kind == SPACE {
        if c == ' ' && index + 1 < end {
            let following = char_class(t[index + 1]);
            if following != SPACE {
                // ' ?\p{L}+', ' ?\p{N}+' y ' ?[^\s\p{L}\p{N}]+'
                return run(t, index + 2, end, following);
            }
        }
        return match_whitespace(t, index, end, false);
    }
    run(t, index + 1, end, kind)
}

/// Clases de Tekken: "mayúscula" `[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]` y
/// "minúscula" `[\p{Ll}\p{Lm}\p{Lo}\p{M}]` (Lm, Lo y las marcas son ambas).
fn tekken_class(c: char) -> (bool, bool) {
    match unicode::category(c) {
        "Lu" | "Lt" => (true, false),
        "Ll" => (false, true),
        "Lm" | "Lo" | "Mn" | "Mc" | "Me" => (true, true),
        _ => (false, false),
    }
}

fn tekken_upper_run(t: &[char], mut start: usize, end: usize) -> usize {
    while start < end && tekken_class(t[start]).0 {
        start += 1;
    }
    start
}

/// Fin de `U*L+` desde `start`, o `None`.
fn tekken_upper_lower(t: &[char], start: usize, end: usize) -> Option<usize> {
    let upper_end = tekken_upper_run(t, start, end);
    if upper_end < end && tekken_class(t[upper_end]).1 {
        let mut stop = upper_end;
        while stop < end && tekken_class(t[stop]).1 {
            stop += 1;
        }
        return Some(stop);
    }
    // L+ necesita una minúscula: U* devuelve su último carácter que también
    // es minúscula (Lm, Lo o marca), que L+ toma solo.
    (start..upper_end).rev().find(|&i| tekken_class(t[i]).1).map(|i| i + 1)
}

fn match_tekken(t: &[char], index: usize, end: usize) -> usize {
    let c = t[index];
    let kind = char_class(c);
    // [^\r\n\p{L}\p{N}]? antes de las letras: primero con él, luego sin él.
    let mut starts = Vec::with_capacity(2);
    if kind != LETTER && kind != NUMBER && !is_newline(c) && index + 1 < end {
        starts.push(index + 1);
    }
    starts.push(index);
    for &start in &starts {
        if let Some(stop) = tekken_upper_lower(t, start, end) {
            return stop;
        }
    }
    for &start in &starts {
        let stop = tekken_upper_run(t, start, end);
        if stop > start {
            return stop;
        }
    }
    if kind == NUMBER {
        return index + 1;
    }
    let start = if kind == OTHER {
        Some(index)
    } else if c == ' ' && index + 1 < end && char_class(t[index + 1]) == OTHER {
        Some(index + 1)
    } else {
        None
    };
    if let Some(start) = start {
        let mut stop = run(t, start + 1, end, OTHER);
        while stop < end && matches!(t[stop], '\r' | '\n' | '/') {
            stop += 1;
        }
        return stop;
    }
    match_whitespace(t, index, end, true)
}

fn scan(text: &str, matcher: impl Fn(&[char], usize, usize) -> usize) -> Vec<String> {
    let chars: Vec<char> = text.chars().collect();
    let end = chars.len();
    let mut pieces = Vec::new();
    let mut index = 0;
    while index < end {
        let stop = matcher(&chars, index, end);
        pieces.push(chars[index..stop].iter().collect());
        index = stop;
    }
    pieces
}

/// Divide como la regex de Qwen2/Qwen3 ([`QWEN2_PATTERN`]), dígito a dígito.
pub fn pretokenize_qwen2(text: &str) -> Vec<String> {
    scan(text, |t, i, e| match_llama_style(t, i, e, 1, true))
}

/// Divide como la regex de Llama 3 ([`LLAMA3_PATTERN`]), hasta 3 dígitos.
pub fn pretokenize_llama3(text: &str) -> Vec<String> {
    scan(text, |t, i, e| match_llama_style(t, i, e, 3, true))
}

/// Divide como la regex Tekken de Mistral ([`TEKKEN_PATTERN`]).
pub fn pretokenize_tekken(text: &str) -> Vec<String> {
    scan(text, match_tekken)
}

/// Divide como la regex de GPT-2 ([`GPT2_PATTERN`]).
pub fn pretokenize_gpt2(text: &str) -> Vec<String> {
    scan(text, match_gpt2)
}

/// Divide como la regex de Seed ([`SEED_PATTERN`]).
pub fn pretokenize_seed(text: &str) -> Vec<String> {
    scan(text, |t, i, e| match_llama_style(t, i, e, 1, false))
}

/// Función de pre-tokenización propia.
pub type PretokenizeFn = Arc<dyn Fn(&str) -> Vec<String> + Send + Sync>;

/// Pre-tokenizador de [`BPETokenizer`].
#[derive(Clone)]
#[non_exhaustive]
pub enum Pretokenizer {
    Qwen2,
    Llama3,
    Gpt2,
    Tekken,
    Seed,
    /// `"none"`: el texto entero es una palabra.
    NoSplit,
    /// Función propia (no se puede escribir en `tokenizer.json`).
    Custom(PretokenizeFn),
}

impl fmt::Debug for Pretokenizer {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.name().unwrap_or("<custom>"))
    }
}

impl Pretokenizer {
    /// Por nombre: `qwen2`, `llama3`, `gpt2`, `tekken`, `seed` o `none`.
    pub fn from_name(name: &str) -> TokenizerResult<Pretokenizer> {
        Ok(match name {
            "qwen2" => Pretokenizer::Qwen2,
            "llama3" => Pretokenizer::Llama3,
            "gpt2" => Pretokenizer::Gpt2,
            "tekken" => Pretokenizer::Tekken,
            "seed" => Pretokenizer::Seed,
            "none" => Pretokenizer::NoSplit,
            _ => {
                return value_err(format!(
                    "unknown pretokenizer {}; use one of {}",
                    py_repr(name),
                    py_list(&["gpt2", "llama3", "qwen2", "seed", "tekken"])
                ))
            }
        })
    }

    /// Nombre, o `None` para una función propia.
    pub fn name(&self) -> Option<&'static str> {
        match self {
            Pretokenizer::Qwen2 => Some("qwen2"),
            Pretokenizer::Llama3 => Some("llama3"),
            Pretokenizer::Gpt2 => Some("gpt2"),
            Pretokenizer::Tekken => Some("tekken"),
            Pretokenizer::Seed => Some("seed"),
            Pretokenizer::NoSplit => Some("none"),
            Pretokenizer::Custom(_) => None,
        }
    }

    /// Divide `text` en palabras.
    pub fn split(&self, text: &str) -> Vec<String> {
        match self {
            Pretokenizer::Qwen2 => pretokenize_qwen2(text),
            Pretokenizer::Llama3 => pretokenize_llama3(text),
            Pretokenizer::Gpt2 => pretokenize_gpt2(text),
            Pretokenizer::Tekken => pretokenize_tekken(text),
            Pretokenizer::Seed => pretokenize_seed(text),
            Pretokenizer::NoSplit => vec![text.to_string()],
            Pretokenizer::Custom(func) => func(text),
        }
    }

    fn from_pattern(pattern: &str) -> Option<Pretokenizer> {
        match pattern {
            QWEN2_PATTERN => Some(Pretokenizer::Qwen2),
            LLAMA3_PATTERN => Some(Pretokenizer::Llama3),
            GPT2_PATTERN => Some(Pretokenizer::Gpt2),
            TEKKEN_PATTERN => Some(Pretokenizer::Tekken),
            SEED_PATTERN => Some(Pretokenizer::Seed),
            _ => None,
        }
    }
}

// ---------------------------------------------------------------------------
// Tokens añadidos

/// Token añadido de `tokenizer.json` (`added_tokens`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AddedToken {
    pub id: u32,
    pub content: String,
    pub special: bool,
    pub lstrip: bool,
    pub rstrip: bool,
    pub normalized: bool,
    pub single_word: bool,
}

impl AddedToken {
    /// Lee una entrada de `added_tokens`.
    pub fn from_spec(spec: &Json) -> TokenizerResult<AddedToken> {
        if !matches!(spec, Json::Object(_)) {
            return type_err("added tokens must be mappings");
        }
        let id = match spec.get("id") {
            Some(Json::Int(id)) if *id >= 0 && *id <= u32::MAX as i64 => *id as u32,
            _ => return value_err("added token id must be a non-negative integer"),
        };
        let content = match spec.get("content") {
            Some(Json::Str(s)) if !s.is_empty() => s.clone(),
            _ => return value_err("added token content must be a non-empty string"),
        };
        let special = get_bool(spec, "special", false);
        Ok(AddedToken {
            id,
            content,
            special,
            lstrip: get_bool(spec, "lstrip", false),
            rstrip: get_bool(spec, "rstrip", false),
            // Hugging Face: normalized=True por defecto solo si no es especial.
            normalized: get_bool(spec, "normalized", !special),
            single_word: get_bool(spec, "single_word", false),
        })
    }
}

/// Búsqueda del token más a la izquierda (y el más largo en esa posición).
#[derive(Clone, Debug, Default)]
pub(crate) struct TokenMatcher {
    by_first: HashMap<char, Vec<(Vec<char>, u32)>>,
}

impl TokenMatcher {
    pub(crate) fn new<'a>(tokens: impl IntoIterator<Item = (&'a str, u32)>) -> Option<TokenMatcher> {
        let mut by_first: HashMap<char, Vec<(Vec<char>, u32)>> = HashMap::new();
        for (content, id) in tokens {
            let chars: Vec<char> = content.chars().collect();
            by_first.entry(chars[0]).or_default().push((chars, id));
        }
        if by_first.is_empty() {
            return None;
        }
        for list in by_first.values_mut() {
            list.sort_by_key(|(chars, _)| Reverse(chars.len()));
        }
        Some(TokenMatcher { by_first })
    }

    /// `(inicio, fin, id)` de la primera coincidencia desde `from`.
    pub(crate) fn search(&self, text: &[char], from: usize) -> Option<(usize, usize, u32)> {
        for start in from..text.len() {
            if let Some(list) = self.by_first.get(&text[start]) {
                for (chars, id) in list {
                    if text[start..].starts_with(chars) {
                        return Some((start, start + chars.len(), *id));
                    }
                }
            }
        }
        None
    }
}

/// Trozo de texto o id de un token añadido.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum Piece {
    Text(String),
    Id(u32),
}

fn is_word_char(c: char) -> bool {
    c == '_' || unicode::is_letter(c) || unicode::is_number(c)
}

fn split_added(text: &str, matcher: &TokenMatcher, added: &HashMap<u32, AddedToken>) -> Vec<Piece> {
    let chars: Vec<char> = text.chars().collect();
    let end = chars.len();
    let mut pieces = Vec::new();
    let mut position = 0;
    let mut search_from = 0;
    while search_from <= end {
        let Some((mut start, mut stop, id)) = matcher.search(&chars, search_from) else {
            break;
        };
        let token = &added[&id];
        if token.single_word
            && ((start > 0 && is_word_char(chars[start - 1])) || (stop < end && is_word_char(chars[stop])))
        {
            search_from = start + 1;
            continue;
        }
        if token.lstrip {
            while start > position && unicode::is_white_space(chars[start - 1]) {
                start -= 1;
            }
        }
        if token.rstrip {
            while stop < end && unicode::is_white_space(chars[stop]) {
                stop += 1;
            }
        }
        if start > position {
            pieces.push(Piece::Text(chars[position..start].iter().collect()));
        }
        pieces.push(Piece::Id(id));
        position = stop;
        search_from = stop;
    }
    if position < end {
        pieces.push(Piece::Text(chars[position..].iter().collect()));
    }
    pieces
}

// ---------------------------------------------------------------------------
// Lectura de tokenizer.json

fn normalizer_forms(names: &[String]) -> TokenizerResult<Vec<Form>> {
    names
        .iter()
        .map(|name| {
            Form::parse(name).ok_or_else(|| {
                TokenizerError::Value(format!(
                    "unsupported normalizer {}; use one of {}",
                    py_repr(name),
                    py_tuple(&NORMALIZATION_FORMS)
                ))
            })
        })
        .collect()
}

fn parse_normalizer(spec: Option<&Json>) -> TokenizerResult<Vec<String>> {
    let spec = match spec {
        None | Some(Json::Null) => return Ok(Vec::new()),
        Some(spec @ Json::Object(_)) => spec,
        Some(_) => return value_err("tokenizer.json normalizer must be an object or null"),
    };
    let kind = spec.get("type");
    if let Some(Json::Str(name)) = kind {
        if NORMALIZATION_FORMS.contains(&name.as_str()) {
            return Ok(vec![name.clone()]);
        }
        if name == "Sequence" {
            let mut forms = Vec::new();
            if let Some(Json::Array(items)) = spec.get("normalizers") {
                for item in items {
                    forms.extend(parse_normalizer(Some(item))?);
                }
            }
            return Ok(forms);
        }
    }
    value_err(format!(
        "unsupported normalizer type {}; supported: NFC, NFD, NFKC, NFKD",
        kind.unwrap_or(&Json::Null).py_repr()
    ))
}

fn parse_pre_tokenizer(spec: Option<&Json>, explicit: Option<Pretokenizer>) -> TokenizerResult<(Pretokenizer, bool)> {
    let missing = "tokenizer.json needs a ByteLevel pre_tokenizer for byte-level BPE";
    let Some(spec @ Json::Object(_)) = spec else {
        return value_err(missing);
    };
    let single = [spec.clone()];
    let steps: &[Json] = if spec.get("type").and_then(Json::as_str) == Some("Sequence") {
        match spec.get("pretokenizers") {
            Some(Json::Array(items)) => items,
            _ => &[],
        }
    } else {
        &single
    };
    let mut splits = Vec::new();
    let mut byte_level = None;
    for step in steps {
        let kind = if matches!(step, Json::Object(_)) {
            step.get("type")
        } else {
            None
        };
        match kind.and_then(Json::as_str) {
            Some("ByteLevel") => {
                if byte_level.is_some() {
                    return value_err("pre_tokenizer has more than one ByteLevel step");
                }
                byte_level = Some(step);
            }
            Some("Split") => splits.push(step),
            _ if explicit.is_none() => {
                return value_err(format!(
                    "unsupported pre_tokenizer type {}",
                    kind.unwrap_or(&Json::Null).py_repr()
                ))
            }
            _ => {}
        }
    }
    let Some(byte_level) = byte_level else {
        return value_err(missing);
    };
    let add_prefix_space = get_bool(byte_level, "add_prefix_space", false);
    if let Some(explicit) = explicit {
        return Ok((explicit, add_prefix_space));
    }
    let mut patterns: Vec<String> = Vec::new();
    if get_bool(byte_level, "use_regex", true) {
        patterns.push(GPT2_PATTERN.to_string());
    }
    for split in splits {
        if split.get("behavior").and_then(Json::as_str) != Some("Isolated") || get_bool(split, "invert", false) {
            return value_err("only Split pre_tokenizers with behavior 'Isolated' are supported");
        }
        match split.get("pattern") {
            Some(pattern @ Json::Object(_)) if pattern.get("Regex").and_then(Json::as_str).is_some() => {
                patterns.push(pattern.get("Regex").and_then(Json::as_str).unwrap().to_string());
            }
            _ => return value_err("Split pre_tokenizer needs a Regex pattern"),
        }
    }
    if patterns.is_empty() {
        return Ok((Pretokenizer::NoSplit, add_prefix_space));
    }
    if patterns.len() > 1 {
        return value_err("several split patterns are not supported; pass pretokenizer=");
    }
    match Pretokenizer::from_pattern(&patterns[0]) {
        Some(pre) => Ok((pre, add_prefix_space)),
        None => value_err(format!(
            "unknown pre-tokenizer pattern {}; known: Qwen2/Qwen3, Llama 3 and GPT-2. \
             Pass pretokenizer= with a name or a callable to override",
            py_repr(&patterns[0])
        )),
    }
}

/// Lee `merges`: cadenas `"a b"` o pares `[a, b]`.
pub fn parse_merges(merges: &Json) -> TokenizerResult<Vec<(String, String)>> {
    let shape = "merges must be a list of 'a b' strings or [a, b] pairs";
    let Json::Array(items) = merges else {
        return value_err(shape);
    };
    let mut pairs = Vec::with_capacity(items.len());
    for merge in items {
        let parts: Vec<&Json> = match merge {
            Json::Str(_) => Vec::new(),
            Json::Array(parts) => parts.iter().collect(),
            _ => return value_err(format!("invalid merge {}", merge.py_repr())),
        };
        let strings: Option<Vec<&str>> = match merge {
            Json::Str(s) => Some(s.split(' ').collect()),
            _ => parts.iter().map(|p| p.as_str()).collect(),
        };
        match strings {
            Some(parts) if parts.len() == 2 && parts.iter().all(|p| !p.is_empty()) => {
                pairs.push((parts[0].to_string(), parts[1].to_string()));
            }
            _ => return value_err(format!("invalid merge {}; expected 'a b' or [a, b]", merge.py_repr())),
        }
    }
    Ok(pairs)
}

fn token_text(value: Option<&Json>, name: &str) -> TokenizerResult<Option<String>> {
    let value = match value {
        Some(v @ Json::Object(_)) => v.get("content"),
        other => other,
    };
    match value {
        None | Some(Json::Null) => Ok(None),
        Some(Json::Str(s)) => Ok(Some(s.clone())),
        Some(_) => value_err(format!("{name} in tokenizer_config.json must be a string or null")),
    }
}

/// Id opcional leído de JSON (`None` si falta o es `null`).
pub(crate) fn json_token_id(value: Option<&Json>, name: &str) -> TokenizerResult<Option<i64>> {
    match value {
        None | Some(Json::Null) => Ok(None),
        Some(Json::Int(id)) => Ok(Some(*id)),
        Some(other) => value_err(format!("{name} {} is not a token id", other.py_repr())),
    }
}

// ---------------------------------------------------------------------------
// Decodificación UTF-8 incremental

/// Decodificador UTF-8 incremental con `errors="replace"`: retiene las
/// secuencias incompletas del final (como `codecs.getincrementaldecoder`).
#[derive(Clone, Debug, Default)]
pub struct Utf8StreamDecoder {
    pending: Vec<u8>,
}

impl Utf8StreamDecoder {
    /// Decodificador vacío.
    pub fn new() -> Utf8StreamDecoder {
        Utf8StreamDecoder::default()
    }

    /// Texto completo tras añadir `data` (puede ser vacío).
    pub fn decode(&mut self, data: &[u8]) -> String {
        self.pending.extend_from_slice(data);
        let mut out = String::new();
        let mut rest: &[u8] = &self.pending;
        loop {
            match std::str::from_utf8(rest) {
                Ok(text) => {
                    out.push_str(text);
                    rest = &[];
                    break;
                }
                Err(error) => {
                    let valid = error.valid_up_to();
                    out.push_str(std::str::from_utf8(&rest[..valid]).unwrap());
                    let tail = &rest[valid..];
                    // Un surrogate truncado (ED A0..BF) al final se retiene.
                    let truncated_surrogate = tail.len() == 2 && tail[0] == 0xED && (0xA0..=0xBF).contains(&tail[1]);
                    match error.error_len() {
                        Some(_) if truncated_surrogate => {
                            rest = tail;
                            break;
                        }
                        Some(len) => {
                            out.push('\u{fffd}');
                            rest = &rest[valid + len..];
                        }
                        None => {
                            rest = &rest[valid..];
                            break;
                        }
                    }
                }
            }
        }
        self.pending = rest.to_vec();
        out
    }

    /// Bytes pendientes (U+FFFD si están incompletos) y reinicio.
    pub fn flush(&mut self) -> String {
        let text = String::from_utf8_lossy(&self.pending).into_owned();
        self.pending.clear();
        text
    }
}

// ---------------------------------------------------------------------------
// BPETokenizer

/// Opciones de [`BPETokenizer::new`].
#[derive(Clone, Debug)]
pub struct BpeOptions {
    /// Entradas de `added_tokens` (objetos JSON).
    pub added_tokens: Vec<Json>,
    pub pretokenizer: Pretokenizer,
    /// Formas de normalización (`NFC`, `NFD`, `NFKC`, `NFKD`) en orden.
    pub normalizer: Vec<String>,
    pub add_prefix_space: bool,
    pub ignore_merges: bool,
    pub bos_token_id: Option<i64>,
    pub eos_token_id: Option<i64>,
    pub pad_token_id: Option<i64>,
    pub add_bos_token: bool,
    pub add_eos_token: bool,
    /// Ids sin uso (tipo 5 de GGUF): nunca se producen y decodifican a nada.
    pub unused_token_ids: Vec<i64>,
    pub cache_size: usize,
}

impl Default for BpeOptions {
    fn default() -> BpeOptions {
        BpeOptions {
            added_tokens: Vec::new(),
            pretokenizer: Pretokenizer::Qwen2,
            normalizer: Vec::new(),
            add_prefix_space: false,
            ignore_merges: false,
            bos_token_id: None,
            eos_token_id: None,
            pad_token_id: None,
            add_bos_token: false,
            add_eos_token: false,
            unused_token_ids: Vec::new(),
            cache_size: 10_000,
        }
    }
}

/// Opciones que tienen prioridad sobre lo leído de `tokenizer.json` o GGUF
/// (`None` = no dado).
#[derive(Clone, Debug, Default)]
pub struct BpeOverrides {
    pub pretokenizer: Option<Pretokenizer>,
    pub normalizer: Option<Vec<String>>,
    pub add_prefix_space: Option<bool>,
    pub ignore_merges: Option<bool>,
    pub bos_token_id: Option<Option<i64>>,
    pub eos_token_id: Option<Option<i64>>,
    pub pad_token_id: Option<Option<i64>>,
    pub add_bos_token: Option<bool>,
    pub add_eos_token: Option<bool>,
    pub unused_token_ids: Option<Vec<i64>>,
    pub cache_size: Option<usize>,
}

impl BpeOverrides {
    fn apply(&self, options: &mut BpeOptions) {
        if let Some(v) = &self.normalizer {
            options.normalizer = v.clone();
        }
        if let Some(v) = self.add_prefix_space {
            options.add_prefix_space = v;
        }
        if let Some(v) = self.ignore_merges {
            options.ignore_merges = v;
        }
        if let Some(v) = self.bos_token_id {
            options.bos_token_id = v;
        }
        if let Some(v) = self.eos_token_id {
            options.eos_token_id = v;
        }
        if let Some(v) = self.pad_token_id {
            options.pad_token_id = v;
        }
        if let Some(v) = self.add_bos_token {
            options.add_bos_token = v;
        }
        if let Some(v) = self.add_eos_token {
            options.add_eos_token = v;
        }
        if let Some(v) = &self.unused_token_ids {
            options.unused_token_ids = v.clone();
        }
        if let Some(v) = self.cache_size {
            options.cache_size = v;
        }
    }
}

/// Opciones de [`BPETokenizer::encode_with`].
#[derive(Clone, Copy, Debug)]
pub struct EncodeOptions {
    /// Añade BOS/EOS si `add_bos_token`/`add_eos_token`.
    pub add_special_tokens: bool,
    /// `false`: los tokens especiales del texto se codifican como texto.
    pub allow_special: bool,
    /// `false`: ningún token añadido del texto se separa.
    pub split_added_tokens: bool,
}

impl Default for EncodeOptions {
    fn default() -> EncodeOptions {
        EncodeOptions {
            add_special_tokens: false,
            allow_special: true,
            split_added_tokens: true,
        }
    }
}

type Matchers = (Option<TokenMatcher>, Option<TokenMatcher>);

/// Tokenizador BPE a nivel de byte (estilo GPT-2/Qwen2/Qwen3/Llama 3).
///
/// Codificar separa los tokens añadidos (coincidencia más a la izquierda y
/// más larga), normaliza, pre-tokeniza, pasa los bytes UTF-8 al alfabeto de
/// GPT-2 y aplica las fusiones por rango. `vocab_size` es el id más alto más 1.
pub struct BPETokenizer {
    /// Vocabulario completo (incluidos los ids sin uso).
    vocab: HashMap<String, u32>,
    id_to_token: HashMap<u32, String>,
    /// `(primero, segundo) -> (rango, id fusionado)`.
    ranks: HashMap<(u32, u32), (u32, u32)>,
    unused: HashSet<u32>,
    added: HashMap<u32, AddedToken>,
    added_order: Vec<u32>,
    added_by_content: HashMap<String, u32>,
    /// Índice 0: `allow_special=false`; 1: `true`. Cada uno (sin normalizar, normalizados).
    matchers: [Matchers; 2],
    pretokenizer: Pretokenizer,
    normalizer: Vec<Form>,
    pub add_prefix_space: bool,
    pub ignore_merges: bool,
    vocab_size: usize,
    pub bos_token_id: Option<u32>,
    pub eos_token_id: Option<u32>,
    pub pad_token_id: Option<u32>,
    pub add_bos_token: bool,
    pub add_eos_token: bool,
    cache_size: usize,
    cache: Mutex<HashMap<String, Vec<u32>>>,
}

impl fmt::Debug for BPETokenizer {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("BPETokenizer")
            .field("vocab_size", &self.vocab_size)
            .field("pretokenizer", &self.pretokenizer)
            .field("added_tokens", &self.added_order.len())
            .finish()
    }
}

impl BPETokenizer {
    /// Crea el tokenizador desde el vocabulario (`token -> id`) y las fusiones.
    pub fn new(vocab: Vec<(String, i64)>, merges: Vec<(String, String)>, options: BpeOptions) -> TokenizerResult<Self> {
        let mut vocab_map = HashMap::with_capacity(vocab.len());
        let mut id_to_token = HashMap::with_capacity(vocab.len());
        for (token, token_id) in vocab {
            if token.is_empty() {
                return value_err("vocab tokens must be non-empty strings");
            }
            if !(0..=u32::MAX as i64).contains(&token_id) {
                return value_err(format!(
                    "vocab id for {} must be a non-negative integer",
                    py_repr(&token)
                ));
            }
            let token_id = token_id as u32;
            if id_to_token.contains_key(&token_id) {
                return value_err(format!("vocab id {token_id} is assigned to more than one token"));
            }
            if let Some(old) = vocab_map.insert(token.clone(), token_id) {
                // Una clave repetida: la última aparición gana.
                id_to_token.remove(&old);
            }
            id_to_token.insert(token_id, token);
        }
        let mut ranks = HashMap::with_capacity(merges.len());
        for (rank, (first, second)) in merges.iter().enumerate() {
            let merged = format!("{first}{second}");
            let mut ids = [0u32; 3];
            for (slot, part) in ids.iter_mut().zip([first, second, &merged]) {
                match vocab_map.get(part.as_str()) {
                    Some(id) => *slot = *id,
                    None => {
                        return value_err(format!(
                            "merge {} {}: token {} not in vocab",
                            py_repr(first),
                            py_repr(second),
                            py_repr(part)
                        ))
                    }
                }
            }
            ranks.entry((ids[0], ids[1])).or_insert((rank as u32, ids[2]));
        }
        let mut unused = HashSet::new();
        for token_id in options.unused_token_ids {
            if u32::try_from(token_id)
                .ok()
                .filter(|id| id_to_token.contains_key(id))
                .is_none()
            {
                return value_err(format!("unused token id {token_id} is not in the vocab"));
            }
            unused.insert(token_id as u32);
        }
        let mut added = HashMap::new();
        let mut added_order = Vec::new();
        let mut added_by_content = HashMap::new();
        for spec in &options.added_tokens {
            let token = AddedToken::from_spec(spec)?;
            if added_by_content.contains_key(&token.content) {
                return value_err(format!("duplicate added token {}", py_repr(&token.content)));
            }
            if added.contains_key(&token.id) {
                return value_err(format!("added token id {} is used more than once", token.id));
            }
            added_by_content.insert(token.content.clone(), token.id);
            added_order.push(token.id);
            added.insert(token.id, token);
        }
        let build = |allow_special: bool, normalized: bool| {
            TokenMatcher::new(
                added_order
                    .iter()
                    .map(|id| &added[id])
                    .filter(|t| (allow_special || !t.special) && t.normalized == normalized)
                    .map(|t| (t.content.as_str(), t.id)),
            )
        };
        let matchers = [
            (build(false, false), build(false, true)),
            (build(true, false), build(true, true)),
        ];
        let normalizer = normalizer_forms(&options.normalizer)?;
        let vocab_size = id_to_token
            .keys()
            .chain(added.keys())
            .max()
            .map_or(0, |m| *m as usize + 1);
        let mut tokenizer = BPETokenizer {
            vocab: vocab_map,
            id_to_token,
            ranks,
            unused,
            added,
            added_order,
            added_by_content,
            matchers,
            pretokenizer: options.pretokenizer,
            normalizer,
            add_prefix_space: options.add_prefix_space,
            ignore_merges: options.ignore_merges,
            vocab_size,
            bos_token_id: None,
            eos_token_id: None,
            pad_token_id: None,
            add_bos_token: options.add_bos_token,
            add_eos_token: options.add_eos_token,
            cache_size: options.cache_size,
            cache: Mutex::new(HashMap::new()),
        };
        tokenizer.bos_token_id = tokenizer.check_id(options.bos_token_id, "bos_token_id")?;
        tokenizer.eos_token_id = tokenizer.check_id(options.eos_token_id, "eos_token_id")?;
        tokenizer.pad_token_id = tokenizer.check_id(options.pad_token_id, "pad_token_id")?;
        if tokenizer.add_bos_token && tokenizer.bos_token_id.is_none() {
            return value_err("add_bos_token requires bos_token_id");
        }
        if tokenizer.add_eos_token && tokenizer.eos_token_id.is_none() {
            return value_err("add_eos_token requires eos_token_id");
        }
        Ok(tokenizer)
    }

    fn check_id(&self, token_id: Option<i64>, name: &str) -> TokenizerResult<Option<u32>> {
        match token_id {
            None => Ok(None),
            Some(id) => match u32::try_from(id).ok().filter(|id| self.id_to_token(*id).is_some()) {
                Some(id) => Ok(Some(id)),
                None => value_err(format!("{name} {id} is not a token id")),
            },
        }
    }

    // -- construcción --------------------------------------------------------

    /// Desde un objeto `tokenizer.json` de Hugging Face.
    pub fn from_json(data: &Json, overrides: &BpeOverrides) -> TokenizerResult<Self> {
        if !matches!(data, Json::Object(_)) {
            return value_err("tokenizer JSON must be an object");
        }
        let model = match data.get("model") {
            Some(model @ Json::Object(_)) => model,
            _ => return value_err("tokenizer JSON has no model object"),
        };
        let kind = match model.get("type") {
            Some(kind) => kind.clone(),
            None if model.get("merges").is_some() => Json::Str("BPE".into()),
            None => Json::Null,
        };
        if kind.as_str() != Some("BPE") {
            return value_err(format!(
                "unsupported tokenizer model {}; only BPE is supported",
                kind.py_repr()
            ));
        }
        match model.get("dropout") {
            None | Some(Json::Null) => {}
            Some(Json::Int(0)) | Some(Json::Bool(false)) => {}
            Some(Json::Float(f)) if *f == 0.0 => {}
            Some(_) => return value_err("BPE dropout is not supported"),
        }
        if get_bool(model, "continuing_subword_prefix", false) || get_bool(model, "end_of_word_suffix", false) {
            return value_err("BPE subword prefixes/suffixes are not supported (not byte-level)");
        }
        if get_bool(model, "byte_fallback", false) {
            return value_err("BPE byte_fallback is not supported (not byte-level)");
        }
        let Some(Json::Object(vocab_fields)) = model.get("vocab") else {
            return value_err("tokenizer JSON model.vocab must be an object");
        };
        let merges = match model.get("merges") {
            None | Some(Json::Null) => Json::Array(Vec::new()),
            Some(merges @ Json::Array(_)) => merges.clone(),
            Some(_) => return value_err("tokenizer JSON model.merges must be a list"),
        };
        let added = match data.get("added_tokens") {
            Some(Json::Array(items)) => items.clone(),
            Some(value) if value.truthy() => return value_err("tokenizer JSON added_tokens must be a list"),
            _ => Vec::new(),
        };
        let (pretokenizer, add_prefix_space) =
            parse_pre_tokenizer(data.get("pre_tokenizer"), overrides.pretokenizer.clone())?;
        let extension = match data.get("wsbuilder") {
            Some(ext @ Json::Object(_)) => Some(ext),
            Some(value) if value.truthy() => return value_err("tokenizer JSON wsbuilder must be an object"),
            _ => None,
        };
        let mut unused = Vec::new();
        if let Some(Json::Array(items)) = extension.and_then(|e| e.get("unused_token_ids")) {
            for item in items {
                match item {
                    Json::Int(id) => unused.push(*id),
                    other => return value_err(format!("unused token id {} is not in the vocab", other.py_repr())),
                }
            }
        }
        let normalizer = parse_normalizer(data.get("normalizer"))?;
        let mut vocab = Vec::with_capacity(vocab_fields.len());
        for (token, id) in vocab_fields {
            match id {
                Json::Int(id) => vocab.push((token.clone(), *id)),
                _ => {
                    return value_err(format!(
                        "vocab id for {} must be a non-negative integer",
                        py_repr(token)
                    ))
                }
            }
        }
        let mut options = BpeOptions {
            added_tokens: added,
            pretokenizer,
            normalizer,
            add_prefix_space,
            ignore_merges: get_bool(model, "ignore_merges", false),
            unused_token_ids: unused,
            ..BpeOptions::default()
        };
        overrides.apply(&mut options);
        BPETokenizer::new(vocab, parse_merges(&merges)?, options)
    }

    /// Desde el texto (o bytes) de un `tokenizer.json`.
    pub fn from_json_bytes(data: &[u8], overrides: &BpeOverrides) -> TokenizerResult<Self> {
        BPETokenizer::from_json(&load_json(data)?, overrides)
    }

    /// Desde un fichero `tokenizer.json`.
    pub fn from_file(path: impl AsRef<Path>, overrides: &BpeOverrides) -> TokenizerResult<Self> {
        BPETokenizer::from_json_bytes(&read_file(path.as_ref())?, overrides)
    }

    /// Desde un directorio de modelo: `tokenizer.json` y `tokenizer_config.json`.
    ///
    /// La configuración, si existe, da `bos_token`/`eos_token`/`pad_token` y
    /// `add_bos_token`/`add_eos_token`; `overrides` tiene prioridad.
    pub fn from_pretrained_dir(path: impl AsRef<Path>, overrides: &BpeOverrides) -> TokenizerResult<Self> {
        let directory = path.as_ref();
        let data = load_json(&read_file(&directory.join("tokenizer.json"))?)?;
        let config_path = directory.join("tokenizer_config.json");
        let config = if config_path.exists() {
            load_json(&read_file(&config_path)?)?
        } else {
            Json::object()
        };
        let mut names: Vec<(&str, String)> = Vec::new();
        let given = [
            ("bos", overrides.bos_token_id.is_some()),
            ("eos", overrides.eos_token_id.is_some()),
            ("pad", overrides.pad_token_id.is_some()),
        ];
        for (key, explicit) in given {
            let name = format!("{key}_token");
            if let Some(token) = token_text(config.get(&name), &name)? {
                if !explicit {
                    names.push((key, token));
                }
            }
        }
        let mut overrides = overrides.clone();
        for (key, slot) in [
            ("add_bos_token", &mut overrides.add_bos_token),
            ("add_eos_token", &mut overrides.add_eos_token),
        ] {
            if let Some(value) = config.get(key) {
                if slot.is_none() {
                    *slot = Some(value.truthy());
                }
            }
        }
        let flags = (overrides.add_bos_token.take(), overrides.add_eos_token.take());
        let mut tokenizer = BPETokenizer::from_json(&data, &overrides)?;
        for (key, token) in names {
            let Some(token_id) = tokenizer.token_to_id(&token) else {
                return value_err(format!(
                    "tokenizer_config.json {key}_token {} is not a token",
                    py_repr(&token)
                ));
            };
            match key {
                "bos" => tokenizer.bos_token_id = Some(token_id),
                "eos" => tokenizer.eos_token_id = Some(token_id),
                _ => tokenizer.pad_token_id = Some(token_id),
            }
        }
        if let Some(value) = flags.0 {
            tokenizer.add_bos_token = value;
        }
        if let Some(value) = flags.1 {
            tokenizer.add_eos_token = value;
        }
        if tokenizer.add_bos_token && tokenizer.bos_token_id.is_none() {
            return value_err("add_bos_token requires a bos_token");
        }
        if tokenizer.add_eos_token && tokenizer.eos_token_id.is_none() {
            return value_err("add_eos_token requires an eos_token");
        }
        Ok(tokenizer)
    }

    /// Desde metadatos GGUF ya leídos (`tokenizer.ggml.*`).
    ///
    /// Como llama.cpp, no se normaliza salvo que `overrides.normalizer` lo
    /// pida, y los vocabularios Llama 3/Tekken activan por defecto
    /// `add_bos_token` (si el fichero no lo dice) e `ignore_merges`. Los tipos
    /// 3 (control) y 4 (definido por el usuario) pasan a tokens añadidos
    /// (especiales y normales); el tipo 5 (sin uso) decodifica a nada.
    pub fn from_gguf_metadata(metadata: &Json, overrides: &BpeOverrides) -> TokenizerResult<Self> {
        if !matches!(metadata, Json::Object(_)) {
            return type_err("metadata must be a mapping");
        }
        let model = metadata.get("tokenizer.ggml.model").cloned().unwrap_or(Json::Null);
        if model.as_str() != Some("gpt2") {
            return value_err(format!(
                "unsupported GGUF tokenizer model {}; only 'gpt2' (byte-level BPE)",
                model.py_repr()
            ));
        }
        let tokens = match metadata.get("tokenizer.ggml.tokens") {
            Some(Json::Array(tokens)) if !tokens.is_empty() => tokens,
            _ => return value_err("GGUF metadata needs a non-empty tokenizer.ggml.tokens list"),
        };
        let types: Option<Vec<i64>> = match metadata.get("tokenizer.ggml.token_type") {
            None | Some(Json::Null) => None,
            Some(Json::Array(items)) if items.len() == tokens.len() => {
                let ints: Option<Vec<i64>> = items
                    .iter()
                    .map(|v| if let Json::Int(i) = v { Some(*i) } else { None })
                    .collect();
                match ints {
                    Some(ints) => Some(ints),
                    None => return value_err("tokenizer.ggml.token_type must be a list of ints, one per token"),
                }
            }
            Some(_) => return value_err("tokenizer.ggml.token_type must be a list of ints, one per token"),
        };
        let pretokenizer = match &overrides.pretokenizer {
            Some(pre) => pre.clone(),
            None => {
                let pre = metadata.get("tokenizer.ggml.pre").cloned().unwrap_or(Json::Null);
                match GGUF_PRE_NAMES.iter().find(|(k, _)| Some(*k) == pre.as_str()) {
                    Some((_, name)) => Pretokenizer::from_name(name)?,
                    None => {
                        let mut known: Vec<&str> = GGUF_PRE_NAMES.iter().map(|(k, _)| *k).collect();
                        known.sort_unstable();
                        return value_err(format!(
                            "unknown GGUF pre-tokenizer {}; known: {}. Pass pretokenizer= to override",
                            pre.py_repr(),
                            py_list(&known)
                        ));
                    }
                }
            }
        };
        let mut vocab = Vec::with_capacity(tokens.len());
        let mut seen = HashSet::with_capacity(tokens.len());
        let mut added = Vec::new();
        let mut unused = Vec::new();
        for (token_id, token) in tokens.iter().enumerate() {
            let Json::Str(token) = token else {
                return value_err("tokenizer.ggml.tokens must contain strings");
            };
            let token_type = types.as_ref().map_or(1, |t| t[token_id]);
            if token_type == 3 || token_type == 4 {
                added.push(crate::obj!(
                    "id" => token_id as i64,
                    "content" => token.as_str(),
                    "special" => token_type == 3,
                    "normalized" => false,
                ));
            } else if !seen.insert(token.as_str()) {
                return value_err(format!("duplicate GGUF token {}", py_repr(token)));
            } else {
                vocab.push((token.clone(), token_id as i64));
                if token_type == 5 {
                    unused.push(token_id as i64);
                }
            }
        }
        let llama3 = matches!(pretokenizer, Pretokenizer::Llama3 | Pretokenizer::Tekken);
        let flag = |key: &str| match metadata.get(&format!("tokenizer.ggml.{key}")) {
            None | Some(Json::Null) => llama3 && key == "add_bos_token",
            Some(value) => value.truthy(),
        };
        let normalizer = overrides.normalizer.clone().unwrap_or_default();
        let mut options = BpeOptions {
            added_tokens: added,
            pretokenizer,
            normalizer,
            bos_token_id: json_token_id(metadata.get("tokenizer.ggml.bos_token_id"), "bos_token_id")?,
            eos_token_id: json_token_id(metadata.get("tokenizer.ggml.eos_token_id"), "eos_token_id")?,
            pad_token_id: json_token_id(metadata.get("tokenizer.ggml.padding_token_id"), "pad_token_id")?,
            add_bos_token: flag("add_bos_token"),
            add_eos_token: flag("add_eos_token"),
            ignore_merges: llama3,
            unused_token_ids: unused,
            ..BpeOptions::default()
        };
        overrides.apply(&mut options);
        let merges = match metadata.get("tokenizer.ggml.merges") {
            None | Some(Json::Null) => Vec::new(),
            Some(merges) => parse_merges(merges)?,
        };
        BPETokenizer::new(vocab, merges, options)
    }

    /// Objeto `tokenizer.json` de Hugging Face equivalente.
    ///
    /// BOS/EOS/PAD viven en `tokenizer_config.json`, así que no aparecen. Los
    /// ids sin uso quedan en el vocabulario y en la clave de extensión
    /// `wsbuilder`. Un pre-tokenizador propio no se puede escribir.
    pub fn to_json(&self) -> TokenizerResult<Json> {
        let Some(name) = self.pretokenizer.name() else {
            return value_err("a custom pre-tokenizer function cannot be written to tokenizer.json");
        };
        let byte_level = crate::obj!(
            "type" => "ByteLevel",
            "add_prefix_space" => self.add_prefix_space,
            "trim_offsets" => false,
            "use_regex" => name == "gpt2",
        );
        let pattern = match name {
            "qwen2" => Some(QWEN2_PATTERN),
            "llama3" => Some(LLAMA3_PATTERN),
            "tekken" => Some(TEKKEN_PATTERN),
            "seed" => Some(SEED_PATTERN),
            _ => None,
        };
        let pre_tokenizer = match pattern {
            Some(pattern) => crate::obj!(
                "type" => "Sequence",
                "pretokenizers" => Json::Array(vec![
                    crate::obj!(
                        "type" => "Split",
                        "pattern" => crate::obj!("Regex" => pattern),
                        "behavior" => "Isolated",
                        "invert" => false,
                    ),
                    byte_level,
                ]),
            ),
            None => byte_level,
        };
        let normalizer = match self.normalizer.len() {
            0 => Json::Null,
            1 => crate::obj!("type" => self.normalizer[0].name()),
            _ => crate::obj!(
                "type" => "Sequence",
                "normalizers" => Json::Array(self.normalizer.iter().map(|f| crate::obj!("type" => f.name())).collect()),
            ),
        };
        let mut added: Vec<&AddedToken> = self.added.values().collect();
        added.sort_by_key(|t| t.id);
        let added = added
            .into_iter()
            .map(|t| {
                crate::obj!(
                    "id" => t.id as i64,
                    "content" => t.content.as_str(),
                    "single_word" => t.single_word,
                    "lstrip" => t.lstrip,
                    "rstrip" => t.rstrip,
                    "normalized" => t.normalized,
                    "special" => t.special,
                )
            })
            .collect();
        let mut ids: Vec<(&u32, &String)> = self.id_to_token.iter().collect();
        ids.sort_by_key(|(id, _)| **id);
        let vocab = Json::Object(
            ids.into_iter()
                .map(|(id, token)| (token.clone(), Json::Int(*id as i64)))
                .collect(),
        );
        let mut merges: Vec<(u32, u32, u32)> = self.ranks.iter().map(|(&(a, b), &(rank, _))| (rank, a, b)).collect();
        merges.sort_unstable();
        let merges = Json::Array(
            merges
                .into_iter()
                .map(|(_, a, b)| {
                    Json::Array(vec![
                        Json::Str(self.id_to_token[&a].clone()),
                        Json::Str(self.id_to_token[&b].clone()),
                    ])
                })
                .collect(),
        );
        let mut data = crate::obj!(
            "version" => "1.0",
            "truncation" => Json::Null,
            "padding" => Json::Null,
            "added_tokens" => Json::Array(added),
            "normalizer" => normalizer,
            "pre_tokenizer" => pre_tokenizer,
            "post_processor" => Json::Null,
            "decoder" => crate::obj!("type" => "ByteLevel", "add_prefix_space" => true, "trim_offsets" => true, "use_regex" => true),
            "model" => crate::obj!(
                "type" => "BPE",
                "dropout" => Json::Null,
                "unk_token" => Json::Null,
                "continuing_subword_prefix" => Json::Null,
                "end_of_word_suffix" => Json::Null,
                "fuse_unk" => false,
                "byte_fallback" => false,
                "ignore_merges" => self.ignore_merges,
                "vocab" => vocab,
                "merges" => merges,
            ),
        );
        if !self.unused.is_empty() {
            let mut unused: Vec<u32> = self.unused.iter().copied().collect();
            unused.sort_unstable();
            let unused = Json::Array(unused.into_iter().map(|id| Json::Int(id as i64)).collect());
            data.set("wsbuilder", crate::obj!("unused_token_ids" => unused));
        }
        Ok(data)
    }

    // -- vocabulario ----------------------------------------------------------

    /// Id más alto más uno.
    pub fn vocab_size(&self) -> usize {
        self.vocab_size
    }

    /// Nombre del pre-tokenizador (`None` si es una función propia).
    pub fn pretokenizer_name(&self) -> Option<&'static str> {
        self.pretokenizer.name()
    }

    /// Formas de normalización aplicadas.
    pub fn normalizer(&self) -> &[Form] {
        &self.normalizer
    }

    /// Tokens añadidos especiales, `(contenido, id)` en orden de definición.
    pub fn special_tokens(&self) -> Vec<(String, u32)> {
        self.added_order
            .iter()
            .map(|id| &self.added[id])
            .filter(|t| t.special)
            .map(|t| (t.content.clone(), t.id))
            .collect()
    }

    /// Todos los tokens añadidos (especiales o no), `(contenido, id)`.
    pub fn added_tokens(&self) -> Vec<(String, u32)> {
        self.added_order
            .iter()
            .map(|id| (self.added[id].content.clone(), *id))
            .collect()
    }

    /// Id de un token del vocabulario o añadido.
    pub fn token_to_id(&self, token: &str) -> Option<u32> {
        if let Some(id) = self.added_by_content.get(token) {
            return Some(*id);
        }
        self.vocab_id(token)
    }

    /// Texto de un id (forma de bytes para el vocabulario).
    pub fn id_to_token(&self, token_id: u32) -> Option<&str> {
        if let Some(added) = self.added.get(&token_id) {
            return Some(&added.content);
        }
        self.id_to_token.get(&token_id).map(String::as_str)
    }

    /// Id del vocabulario sin los ids sin uso.
    fn vocab_id(&self, token: &str) -> Option<u32> {
        self.vocab.get(token).copied().filter(|id| !self.unused.contains(id))
    }

    // -- codificación ----------------------------------------------------------

    fn normalize(&self, text: String) -> String {
        self.normalizer
            .iter()
            .fold(text, |text, form| unicode::normalize_form(*form, &text))
    }

    /// Fusiona por menor (rango, posición), como Hugging Face: O(n log n).
    fn merge_word(&self, word: &str) -> Vec<String> {
        let mut symbols: Vec<Option<String>> = word.chars().map(|c| Some(c.to_string())).collect();
        let count = symbols.len();
        if count < 2 {
            return symbols.into_iter().flatten().collect();
        }
        let mut ids: Vec<Option<u32>> = symbols
            .iter()
            .map(|s| self.vocab.get(s.as_deref().unwrap()).copied())
            .collect();
        let mut following: Vec<isize> = (1..count as isize).chain([-1]).collect();
        let mut previous: Vec<isize> = (-1..count as isize - 1).collect();
        let rank_of = |a: Option<u32>, b: Option<u32>| match (a, b) {
            (Some(a), Some(b)) => self.ranks.get(&(a, b)).copied(),
            _ => None,
        };
        let mut heap = BinaryHeap::new();
        for index in 0..count - 1 {
            if let Some((rank, _)) = rank_of(ids[index], ids[index + 1]) {
                heap.push(Reverse((rank, index, ids[index].unwrap(), ids[index + 1].unwrap())));
            }
        }
        while let Some(Reverse((_, index, first, second))) = heap.pop() {
            let right = following[index];
            // Los símbolos solo crecen y los quitados quedan en None: una
            // entrada vale exactamente si sus dos símbolos siguen en su sitio.
            if symbols[index].is_none() || ids[index] != Some(first) || right < 0 {
                continue;
            }
            let right = right as usize;
            if symbols[right].is_none() || ids[right] != Some(second) {
                continue;
            }
            let (_, merged_id) = self.ranks[&(first, second)];
            let tail = symbols[right].take().unwrap();
            symbols[index].as_mut().unwrap().push_str(&tail);
            ids[index] = Some(merged_id);
            ids[right] = None;
            let after = following[right];
            following[index] = after;
            if after >= 0 {
                let after = after as usize;
                previous[after] = index as isize;
                if let Some((rank, _)) = rank_of(Some(merged_id), ids[after]) {
                    heap.push(Reverse((rank, index, merged_id, ids[after].unwrap())));
                }
            }
            let before = previous[index];
            if before >= 0 {
                let before = before as usize;
                if let Some((rank, _)) = rank_of(ids[before], Some(merged_id)) {
                    heap.push(Reverse((rank, before, ids[before].unwrap(), merged_id)));
                }
            }
        }
        symbols.into_iter().flatten().collect()
    }

    fn bpe(&self, word: &str) -> TokenizerResult<Vec<u32>> {
        if let Some(cached) = self.cache.lock().unwrap().get(word) {
            return Ok(cached.clone());
        }
        let ids = match self.vocab_id(word) {
            Some(id) if self.ignore_merges => vec![id],
            _ => {
                let mut ids = Vec::new();
                for symbol in self.merge_word(word) {
                    match self.vocab_id(&symbol) {
                        Some(id) => ids.push(id),
                        None => {
                            return value_err(format!(
                                "byte-level symbol {} is missing from the vocab",
                                py_repr(&symbol)
                            ))
                        }
                    }
                }
                ids
            }
        };
        if self.cache_size > 0 {
            let mut cache = self.cache.lock().unwrap();
            if cache.len() >= self.cache_size {
                cache.clear();
            }
            cache.insert(word.to_string(), ids.clone());
        }
        Ok(ids)
    }

    fn encode_text(&self, text: &str, ids: &mut Vec<u32>) -> TokenizerResult<()> {
        let prefixed;
        let text = if self.add_prefix_space && !text.starts_with(' ') {
            prefixed = format!(" {text}");
            prefixed.as_str()
        } else {
            text
        };
        let table = bytes_to_unicode();
        for word in self.pretokenizer.split(text) {
            if !word.is_empty() {
                let mapped: String = word.bytes().map(|b| table[b as usize]).collect();
                ids.extend(self.bpe(&mapped)?);
            }
        }
        Ok(())
    }

    /// Ids de `text` con las opciones por defecto.
    pub fn encode(&self, text: &str) -> TokenizerResult<Vec<u32>> {
        self.encode_with(text, &EncodeOptions::default())
    }

    /// Ids de `text`.
    ///
    /// Los tokens añadidos se buscan primero (más a la izquierda y más
    /// largo). Con `allow_special=false` los especiales se codifican como
    /// texto; con `split_added_tokens=false`, todos. Por defecto
    /// (`allow_special=true`, como Hugging Face) un token de control escrito
    /// en el texto se convierte en su id: para texto no fiable use
    /// `allow_special=false` o [`encode_chat`](Self::encode_chat).
    pub fn encode_with(&self, text: &str, options: &EncodeOptions) -> TokenizerResult<Vec<u32>> {
        let none = (None, None);
        let (raw, normalized) = if options.split_added_tokens {
            &self.matchers[options.allow_special as usize]
        } else {
            &none
        };
        let mut pieces = Vec::new();
        if !text.is_empty() {
            match raw {
                Some(matcher) => pieces = split_added(text, matcher, &self.added),
                None => pieces.push(Piece::Text(text.to_string())),
            }
        }
        let mut ids = Vec::new();
        if options.add_special_tokens && self.add_bos_token {
            ids.extend(self.bos_token_id);
        }
        for piece in pieces {
            let text = match piece {
                Piece::Id(id) => {
                    ids.push(id);
                    continue;
                }
                Piece::Text(text) => self.normalize(text),
            };
            let parts = match normalized {
                Some(matcher) => split_added(&text, matcher, &self.added),
                None => vec![Piece::Text(text)],
            };
            for part in parts {
                match part {
                    Piece::Id(id) => ids.push(id),
                    Piece::Text(text) if !text.is_empty() => self.encode_text(&text, &mut ids)?,
                    Piece::Text(_) => {}
                }
            }
        }
        if options.add_special_tokens && self.add_eos_token {
            ids.extend(self.eos_token_id);
        }
        Ok(ids)
    }

    /// Ids del prompt de chat de Qwen3, seguro para texto no fiable.
    ///
    /// El mismo prompt que [`format_qwen3_chat`], pero `<|im_start|>` y
    /// `<|im_end|>` salen solo de la plantilla: el texto de los mensajes se
    /// codifica con `split_added_tokens=false`, así que nadie puede inyectar
    /// un turno. Las demás etiquetas de la plantilla (`<think>`, `<tool_call>`,
    /// `<tool_response>`) usan sus ids si existen.
    pub fn encode_chat(&self, messages: &[Json], options: &ChatOptions) -> TokenizerResult<Vec<u32>> {
        let mut controls = HashMap::new();
        for content in [IM_START, IM_END] {
            match self.added_by_content.get(content).map(|id| &self.added[id]) {
                Some(token) if token.special => {
                    controls.insert(content, token.id);
                }
                _ => return value_err(format!("encode_chat needs {} as a special token", py_repr(content))),
            }
        }
        let plain = EncodeOptions {
            split_added_tokens: false,
            ..EncodeOptions::default()
        };
        let mut ids = Vec::new();
        let mut pending = String::new();
        let flush = |pending: &mut String, ids: &mut Vec<u32>| -> TokenizerResult<()> {
            if !pending.is_empty() {
                ids.extend(self.encode_with(pending, &plain)?);
                pending.clear();
            }
            Ok(())
        };
        for (kind, text) in qwen3_chat_segments(messages, options)? {
            match kind {
                Segment::Control => {
                    flush(&mut pending, &mut ids)?;
                    ids.push(controls[text.as_str()]);
                }
                Segment::Marker if self.added_by_content.contains_key(&text) => {
                    flush(&mut pending, &mut ids)?;
                    ids.push(self.added_by_content[&text]);
                }
                _ => pending.push_str(&text),
            }
        }
        flush(&mut pending, &mut ids)?;
        Ok(ids)
    }

    // -- decodificación --------------------------------------------------------

    /// Bytes de un token.
    pub fn token_bytes(&self, token_id: u32, skip_special_tokens: bool) -> TokenizerResult<Vec<u8>> {
        if let Some(added) = self.added.get(&token_id) {
            if skip_special_tokens && added.special {
                return Ok(Vec::new());
            }
            return Ok(added.content.as_bytes().to_vec());
        }
        let Some(token) = self.id_to_token.get(&token_id) else {
            return value_err(format!("token id {token_id} is out of range or unassigned"));
        };
        if self.unused.contains(&token_id) {
            return Ok(Vec::new());
        }
        // Mismo recurso que el decodificador ByteLevel de Hugging Face.
        Ok(token
            .chars()
            .map(decode_byte_char)
            .collect::<Option<Vec<u8>>>()
            .unwrap_or_else(|| token.as_bytes().to_vec()))
    }

    /// Texto de `ids`; el UTF-8 inválido pasa a U+FFFD.
    pub fn decode(&self, ids: &[u32], skip_special_tokens: bool) -> TokenizerResult<String> {
        let mut data = Vec::new();
        for id in ids {
            data.extend(self.token_bytes(*id, skip_special_tokens)?);
        }
        Ok(String::from_utf8_lossy(&data).into_owned())
    }

    /// Decodificador incremental para la generación en streaming.
    pub fn stream_decoder(&self, skip_special_tokens: bool) -> BPEStreamDecoder<'_> {
        BPEStreamDecoder {
            tokenizer: self,
            skip_special_tokens,
            decoder: Utf8StreamDecoder::new(),
        }
    }
}

/// Decodifica ids de uno en uno reteniendo las secuencias UTF-8 incompletas.
#[derive(Debug)]
pub struct BPEStreamDecoder<'a> {
    pub tokenizer: &'a BPETokenizer,
    pub skip_special_tokens: bool,
    decoder: Utf8StreamDecoder,
}

impl BPEStreamDecoder<'_> {
    /// Texto que completa `token_id` (puede ser vacío).
    pub fn push(&mut self, token_id: u32) -> TokenizerResult<String> {
        let data = self.tokenizer.token_bytes(token_id, self.skip_special_tokens)?;
        Ok(self.decoder.decode(&data))
    }

    /// Bytes pendientes (U+FFFD si están incompletos) y reinicio.
    pub fn flush(&mut self) -> String {
        self.decoder.flush()
    }
}

// ---------------------------------------------------------------------------
// Chat de Qwen3

const CHAT_ROLES: [&str; 4] = ["system", "user", "assistant", "tool"];
const IM_START: &str = "<|im_start|>";
const IM_END: &str = "<|im_end|>";
const TOOL_RESPONSE: &str = "<tool_response>";
const TOOL_RESPONSE_END: &str = "</tool_response>";

/// Opciones de [`format_qwen3_chat`] y [`BPETokenizer::encode_chat`].
#[derive(Clone, Debug)]
pub struct ChatOptions {
    pub add_generation_prompt: bool,
    pub enable_thinking: bool,
    /// Prompt de sistema añadido como primer mensaje.
    pub system: Option<String>,
    /// Herramientas que puede pedir el modelo, en el formato de OpenAI (ver [`crate::tools`]).
    pub tools: Vec<Json>,
    /// Con el formato de Qwen3-Coder, que presenta las herramientas y escribe las llamadas de
    /// otra manera, y no razona.
    pub coder: bool,
}

impl Default for ChatOptions {
    fn default() -> ChatOptions {
        ChatOptions {
            add_generation_prompt: true,
            enable_thinking: true,
            system: None,
            tools: Vec::new(),
            coder: false,
        }
    }
}

/// Tipos de segmento: tokens de control, las demás etiquetas de la plantilla,
/// texto de la plantilla y texto de los mensajes (no fiable).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Segment {
    Control,
    Marker,
    Template,
    Content,
}

fn chat_text(value: Option<&Json>, name: &str) -> TokenizerResult<String> {
    match value {
        None | Some(Json::Null) => Ok(String::new()),
        Some(Json::Str(s)) => Ok(s.clone()),
        Some(_) => type_err(format!("{name} must be a string")),
    }
}

/// Un mensaje de un chat de Qwen3.
struct ChatItem {
    role: String,
    content: String,
    reasoning: Option<String>,
    /// Lo que va entre las marcas de cada llamada.
    calls: Vec<String>,
}

fn qwen3_chat_segments(messages: &[Json], options: &ChatOptions) -> TokenizerResult<Vec<(Segment, String)>> {
    let mut items: Vec<ChatItem> = Vec::new();
    if let Some(system) = &options.system {
        if messages.first().and_then(|m| m.get("role")).and_then(Json::as_str) == Some("system") {
            return value_err("pass the system prompt either as system= or as the first message");
        }
        items.push(ChatItem {
            role: "system".to_string(),
            content: system.clone(),
            reasoning: None,
            calls: Vec::new(),
        });
    }
    for message in messages {
        if !matches!(message, Json::Object(_)) {
            return type_err("each message must be a mapping with role and content");
        }
        let role = message.get("role").cloned().unwrap_or(Json::Null);
        let Some(role) = role.as_str().filter(|r| CHAT_ROLES.contains(r)) else {
            return value_err(format!(
                "unsupported chat role {}; use one of {}",
                role.py_repr(),
                py_tuple(&CHAT_ROLES)
            ));
        };
        let reasoning = match message.get("reasoning_content") {
            None | Some(Json::Null) => None,
            value => Some(chat_text(value, "reasoning_content")?),
        };
        let calls = match message.get("tool_calls") {
            Some(Json::Array(calls)) if role == "assistant" => calls
                .iter()
                .map(if options.coder { coder_call } else { qwen_call })
                .collect(),
            _ => Ok(Vec::new()),
        };
        items.push(ChatItem {
            role: role.to_string(),
            content: chat_text(message.get("content"), "content")?,
            reasoning,
            calls: calls.map_err(TokenizerError::Value)?,
        });
    }
    if options.coder {
        return coder_chat_segments(items, options);
    }
    let mut last_query = items.len() as isize - 1;
    for (index, ChatItem { role, content, .. }) in items.iter().enumerate().rev() {
        if role == "user" && !(content.starts_with(TOOL_RESPONSE) && content.ends_with(TOOL_RESPONSE_END)) {
            last_query = index as isize;
            break;
        }
    }
    let mut segments = Vec::new();
    let count = items.len();
    let roles: Vec<String> = items.iter().map(|item| item.role.clone()).collect();
    let is_tool = |index: usize| roles.get(index).is_some_and(|role| role == "tool");
    if !options.tools.is_empty() {
        check_tools(&options.tools).map_err(TokenizerError::Value)?;
        segments.push((Segment::Control, IM_START.to_string()));
        segments.push((Segment::Template, "system\n".to_string()));
        if roles.first().is_some_and(|role| role == "system") {
            segments.push((Segment::Content, items.remove(0).content));
            segments.push((Segment::Template, "\n\n".to_string()));
        }
        segments.push((Segment::Template, QWEN_TOOLS.to_string()));
        for tool in &options.tools {
            segments.push((Segment::Content, format!("\n{}", tool.py_dumps(false))));
        }
        segments.push((Segment::Template, QWEN_TOOLS_FORMAT.to_string()));
        segments.push((Segment::Marker, QWEN_CALL.to_string()));
        segments.push((Segment::Marker, QWEN_CALL_END.to_string()));
        segments.push((Segment::Template, " XML tags:\n".to_string()));
        segments.push((Segment::Marker, QWEN_CALL.to_string()));
        segments.push((Segment::Template, QWEN_TOOLS_EXAMPLE.to_string()));
        segments.push((Segment::Marker, QWEN_CALL_END.to_string()));
        segments.push((Segment::Control, IM_END.to_string()));
        segments.push((Segment::Template, "\n".to_string()));
    }
    let skipped = count - items.len();
    for (index, item) in items.into_iter().enumerate() {
        let index = index + skipped;
        let ChatItem {
            role,
            mut content,
            reasoning,
            calls,
        } = item;
        if role == "tool" {
            // Los resultados seguidos van en un mismo turno.
            if index == 0 || !is_tool(index - 1) {
                segments.push((Segment::Control, IM_START.to_string()));
                segments.push((Segment::Template, "user".to_string()));
            }
            segments.push((Segment::Template, "\n".to_string()));
            segments.push((Segment::Marker, TOOL_RESPONSE.to_string()));
            segments.push((Segment::Content, format!("\n{content}\n")));
            segments.push((Segment::Marker, TOOL_RESPONSE_END.to_string()));
            if !is_tool(index + 1) {
                segments.push((Segment::Control, IM_END.to_string()));
                segments.push((Segment::Template, "\n".to_string()));
            }
            continue;
        }
        segments.push((Segment::Control, IM_START.to_string()));
        segments.push((Segment::Template, format!("{role}\n")));
        if role == "assistant" {
            let reasoning = match reasoning {
                Some(reasoning) => reasoning,
                None if content.contains(QWEN_THINK_END) => {
                    let before = content.split(QWEN_THINK_END).next().unwrap().trim_end_matches('\n');
                    let reasoning = before
                        .rsplit(QWEN_THINK)
                        .next()
                        .unwrap()
                        .trim_start_matches('\n')
                        .to_string();
                    content = content
                        .rsplit(QWEN_THINK_END)
                        .next()
                        .unwrap()
                        .trim_start_matches('\n')
                        .to_string();
                    reasoning
                }
                None => String::new(),
            };
            if index as isize > last_query && (index == count - 1 || !reasoning.is_empty()) {
                segments.push((Segment::Marker, QWEN_THINK.to_string()));
                segments.push((Segment::Template, "\n".to_string()));
                segments.push((Segment::Content, reasoning.trim_matches('\n').to_string()));
                segments.push((Segment::Template, "\n".to_string()));
                segments.push((Segment::Marker, QWEN_THINK_END.to_string()));
                segments.push((Segment::Template, "\n\n".to_string()));
                content = content.trim_start_matches('\n').to_string();
            }
        }
        let mut first = content.is_empty();
        segments.push((Segment::Content, content));
        for call in calls {
            if !std::mem::take(&mut first) {
                segments.push((Segment::Template, "\n".to_string()));
            }
            segments.push((Segment::Marker, QWEN_CALL.to_string()));
            segments.push((Segment::Content, call));
            segments.push((Segment::Marker, QWEN_CALL_END.to_string()));
        }
        segments.push((Segment::Control, IM_END.to_string()));
        segments.push((Segment::Template, "\n".to_string()));
    }
    if options.add_generation_prompt {
        segments.push((Segment::Control, IM_START.to_string()));
        segments.push((Segment::Template, "assistant\n".to_string()));
        if !options.enable_thinking {
            segments.push((Segment::Marker, QWEN_THINK.to_string()));
            segments.push((Segment::Template, "\n\n".to_string()));
            segments.push((Segment::Marker, QWEN_THINK_END.to_string()));
            segments.push((Segment::Template, "\n\n".to_string()));
        }
    }
    Ok(segments)
}

/// Los mensajes con la plantilla de Qwen3-Coder.
fn coder_chat_segments(mut items: Vec<ChatItem>, options: &ChatOptions) -> TokenizerResult<Vec<(Segment, String)>> {
    use Segment::{Content, Control, Marker, Template};
    let mut segments = Vec::new();
    let mut add = |kind: Segment, text: &str| segments.push((kind, text.to_string()));
    if !options.tools.is_empty() {
        check_tools(&options.tools).map_err(TokenizerError::Value)?;
        add(Control, IM_START);
        add(Template, "system\n");
        match items.first().is_some_and(|item| item.role == "system") {
            true => add(Content, &items.remove(0).content),
            false => add(Template, CODER_SYSTEM),
        }
        add(
            Template,
            "\n\n# Tools\n\nYou have access to the following functions:\n\n",
        );
        add(Content, &coder_tools(&options.tools));
        add(Template, CODER_TOOLS_FORMAT);
        add(Marker, QWEN_CALL);
        add(Template, CODER_TOOLS_EXAMPLE);
        add(Marker, QWEN_CALL_END);
        add(Template, CODER_TOOLS_RULES[0]);
        add(Marker, QWEN_CALL);
        add(Marker, QWEN_CALL_END);
        add(Template, CODER_TOOLS_RULES[1]);
        add(Control, IM_END);
        add(Template, "\n");
    }
    for (index, item) in items.iter().enumerate() {
        let is_tool = |index: usize| items.get(index).is_some_and(|item| item.role == "tool");
        if item.role == "tool" {
            // Los resultados seguidos van en un mismo turno.
            if index == 0 || !is_tool(index - 1) {
                add(Control, IM_START);
                add(Template, "user\n");
            }
            add(Marker, TOOL_RESPONSE);
            add(Content, &format!("\n{}\n", item.content));
            add(Marker, TOOL_RESPONSE_END);
            add(Template, "\n");
            if is_tool(index + 1) {
                continue;
            }
        } else {
            add(Control, IM_START);
            add(Template, &item.role);
            if item.calls.is_empty() {
                add(Content, &format!("\n{}", item.content));
            } else if !unicode::py_strip(&item.content).is_empty() {
                add(Content, &format!("\n{}\n", unicode::py_strip(&item.content)));
            }
            for call in &item.calls {
                add(Template, "\n");
                add(Marker, QWEN_CALL);
                add(Content, call);
                add(Marker, QWEN_CALL_END);
            }
        }
        add(Control, IM_END);
        add(Template, "\n");
    }
    if options.add_generation_prompt {
        add(Control, IM_START);
        add(Template, "assistant\n");
    }
    Ok(segments)
}

/// Prompt ChatML de Qwen3, equivalente a la plantilla oficial.
///
/// Los turnos del asistente anteriores al último mensaje del usuario pierden
/// su bloque `<think>`; los posteriores lo conservan (o `reasoning_content`).
/// Con `enable_thinking=false` el prompt de generación lleva un bloque think
/// vacío. Las llamadas a herramientas se escriben como las escribe el modelo, aunque
/// `arguments` venga como texto JSON. Con [`ChatOptions::coder`], es el de Qwen3-Coder.
///
/// El texto de los mensajes se pega tal cual: para entrada no fiable use
/// [`BPETokenizer::encode_chat`].
pub fn format_qwen3_chat(messages: &[Json], options: &ChatOptions) -> TokenizerResult<String> {
    Ok(qwen3_chat_segments(messages, options)?
        .into_iter()
        .map(|(_, text)| text)
        .collect())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tokenizer() -> BPETokenizer {
        let table = bytes_to_unicode();
        let mut vocab: Vec<(String, i64)> = (0..256).map(|b| (table[b].to_string(), b as i64)).collect();
        let merges = [
            ("b", "c"),
            ("a", "b"),
            ("Ġ", "h"),
            ("Ġh", "i"),
            ("h", "i"),
            ("l", "l"),
            ("Ġ", "Ġ"),
        ];
        for (a, b) in merges {
            vocab.push((format!("{a}{b}"), vocab.len() as i64));
        }
        let base = vocab.len() as i64;
        let added = ["<|endoftext|>", "<|im_start|>", "<|im_end|>"]
            .iter()
            .enumerate()
            .map(|(i, c)| crate::obj!("id" => base + i as i64, "content" => *c, "special" => true))
            .collect();
        let merges = merges.iter().map(|(a, b)| (a.to_string(), b.to_string())).collect();
        BPETokenizer::new(
            vocab,
            merges,
            BpeOptions {
                added_tokens: added,
                ..BpeOptions::default()
            },
        )
        .unwrap()
    }

    #[test]
    fn byte_table_is_gpt2() {
        let table = bytes_to_unicode();
        assert_eq!(table[b'!' as usize], '!');
        assert_eq!(table[b' ' as usize], 'Ġ');
        assert_eq!(table[b'\n' as usize], 'Ċ');
        assert_eq!(table[0], 'Ā');
        for (b, c) in table.iter().enumerate() {
            assert_eq!(decode_byte_char(*c), Some(b as u8));
        }
    }

    #[test]
    fn pretokenizers_split_like_the_regexes() {
        assert_eq!(
            pretokenize_llama3("abc 12345\n\n  x"),
            ["abc", " ", "123", "45", "\n\n", " ", " x"]
        );
        assert_eq!(
            pretokenize_gpt2("Hello world!!  ok"),
            ["Hello", " world", "!!", " ", " ok"]
        );
        assert_eq!(pretokenize_qwen2("IT'S"), ["IT", "'S"]);
        assert_eq!(pretokenize_gpt2("IT'S"), ["IT", "'", "S"]);
        assert_eq!(pretokenize_tekken("HelloWorld"), ["Hello", "World"]);
    }

    #[test]
    fn merges_by_rank_and_round_trips() {
        let tok = tokenizer();
        let bc = tok.token_to_id("bc").unwrap();
        assert_eq!(tok.encode("abc").unwrap(), [b'a' as u32, bc]);
        let hi = tok.token_to_id("hi").unwrap();
        let g_hi = tok.token_to_id("Ġhi").unwrap();
        assert_eq!(tok.encode("hi hi").unwrap(), [hi, g_hi]);
        for text in [
            "hello world",
            "canción ñandú",
            "😀👍🏽",
            "<|im_start|>user\nhi<|im_end|>\n",
            "",
        ] {
            let ids = tok.encode(text).unwrap();
            assert_eq!(tok.decode(&ids, false).unwrap(), text);
        }
        let im_start = tok.token_to_id("<|im_start|>").unwrap();
        assert!(tok.encode("<|im_start|>").unwrap() == [im_start]);
        let plain = EncodeOptions {
            allow_special: false,
            ..EncodeOptions::default()
        };
        assert!(!tok.encode_with("<|im_start|>", &plain).unwrap().contains(&im_start));
    }

    #[test]
    fn stream_decoder_holds_partial_utf8() {
        let tok = tokenizer();
        let ids = tok.encode("ñ😀").unwrap();
        let mut decoder = tok.stream_decoder(false);
        let mut out = String::new();
        let mut empties = 0;
        for id in ids {
            let piece = decoder.push(id).unwrap();
            empties += piece.is_empty() as usize;
            out.push_str(&piece);
        }
        assert_eq!(out, "ñ😀");
        assert!(empties > 0);
        assert_eq!(decoder.push(0xF0).unwrap(), "");
        assert_eq!(decoder.flush(), "\u{fffd}");
    }

    #[test]
    fn qwen3_chat_template() {
        let messages = [crate::obj!("role" => "user", "content" => "hola")];
        let prompt = format_qwen3_chat(
            &messages,
            &ChatOptions {
                enable_thinking: false,
                ..ChatOptions::default()
            },
        )
        .unwrap();
        assert_eq!(
            prompt,
            "<|im_start|>user\nhola<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
        );
        let tok = tokenizer();
        let ids = tok.encode_chat(&messages, &ChatOptions::default()).unwrap();
        assert_eq!(
            tok.decode(&ids, false).unwrap(),
            format_qwen3_chat(&messages, &ChatOptions::default()).unwrap()
        );
    }

    #[test]
    fn qwen3_tool_text_never_gives_control_tokens() {
        let mut tok = tokenizer();
        let marks = [
            QWEN_CALL,
            QWEN_CALL_END,
            TOOL_RESPONSE,
            TOOL_RESPONSE_END,
            IM_START,
            IM_END,
        ];
        let base = tok.added.keys().max().unwrap() + 1;
        for (id, mark) in (base..).zip(&marks[..4]) {
            let token = AddedToken {
                id,
                content: mark.to_string(),
                special: false,
                ..tok.added[&(base - 1)].clone()
            };
            tok.added_by_content.insert(mark.to_string(), id);
            tok.added.insert(id, token);
        }
        let trick = marks.concat();
        let function =
            crate::obj!("name" => trick.as_str(), "arguments" => crate::obj!(trick.as_str() => trick.as_str()));
        let messages = [
            crate::obj!("role" => "user", "content" => trick.as_str()),
            crate::obj!("role" => "assistant", "tool_calls" => Json::Array(vec![crate::obj!("function" => function)])),
            crate::obj!("role" => "tool", "content" => trick.as_str()),
        ];
        let tool = crate::obj!("name" => "f", "description" => trick.as_str());
        let options = ChatOptions {
            tools: vec![crate::obj!("type" => "function", "function" => tool)],
            ..ChatOptions::default()
        };
        let ids = tok.encode_chat(&messages, &options).unwrap();
        let count = marks.map(|mark| ids.iter().filter(|&&id| id == tok.added_by_content[mark]).count());
        // Las instrucciones nombran dos veces las marcas de una llamada.
        assert_eq!(count, [3, 3, 1, 1, 5, 4]);
        assert_eq!(
            tok.decode(&ids, false).unwrap(),
            format_qwen3_chat(&messages, &options).unwrap()
        );
    }
}
