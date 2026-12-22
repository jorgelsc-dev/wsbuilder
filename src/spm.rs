//! Tokenizador SentencePiece de los GGUF (`tokenizer.ggml.model == "llama"`),
//! sin dependencias.
//!
//! Llama 2, Mistral, Gemma y Phi-3 en GGUF llevan un vocabulario
//! SentencePiece: un texto, una puntuación y un tipo por token.
//! [`SentencePieceTokenizer`] codifica como `llm_tokenizer_spm` de llama.cpp:
//!
//! * el texto se parte alrededor de los tokens especiales (tipos control,
//!   definido por el usuario y desconocido; coincidencia más a la izquierda y
//!   más larga); cada trozo de texto recibe un espacio inicial si
//!   `add_space_prefix`, los espacios pasan a `"▁"` (U+2581) y se corta en
//!   caracteres;
//! * los símbolos vecinos se fusionan mientras su concatenación sea un token,
//!   siempre primero el par de mayor puntuación (empate: el de la izquierda);
//! * un símbolo que no es token se convierte en sus bytes UTF-8 como `<0xXX>`.
//!
//! Decodificar devuelve `"▁"` a espacios y los tokens de byte a sus bytes; no
//! quita el espacio inicial. Los tokens sin uso (tipo 5) decodifican a nada.

use std::cmp::{Ordering, Reverse};
use std::collections::{BinaryHeap, HashMap};
use std::fmt;
use std::path::Path;

use crate::bpe::{
    json_token_id, load_json, read_file, value_err, EncodeOptions, TokenMatcher, TokenizerError, TokenizerResult,
    Utf8StreamDecoder,
};
use crate::json::Json;
use crate::unicode::py_repr;

/// Valor de `format` del JSON del tokenizador.
pub const SPM_FORMAT: &str = "wsbuilder-sentencepiece";
const SPACE: char = '\u{2581}';

/// Tipos de token de GGUF.
pub const NORMAL: i64 = 1;
pub const UNKNOWN: i64 = 2;
pub const CONTROL: i64 = 3;
pub const USER_DEFINED: i64 = 4;
pub const UNUSED: i64 = 5;
pub const BYTE: i64 = 6;

fn is_special_type(token_type: i64) -> bool {
    matches!(token_type, UNKNOWN | CONTROL | USER_DEFINED)
}

/// `<0xXX>` -> byte.
fn parse_byte_token(token: &str) -> Option<u8> {
    let hex = token.strip_prefix("<0x")?.strip_suffix('>')?;
    if hex.len() != 2 || !hex.bytes().all(|b| b.is_ascii_hexdigit()) {
        return None;
    }
    u8::from_str_radix(hex, 16).ok()
}

/// Opciones de [`SentencePieceTokenizer::new`].
#[derive(Clone, Debug)]
pub struct SpmOptions {
    pub add_space_prefix: bool,
    pub bos_token_id: Option<i64>,
    pub eos_token_id: Option<i64>,
    pub unk_token_id: Option<i64>,
    pub pad_token_id: Option<i64>,
    pub add_bos_token: bool,
    pub add_eos_token: bool,
}

impl Default for SpmOptions {
    fn default() -> SpmOptions {
        SpmOptions {
            add_space_prefix: true,
            bos_token_id: None,
            eos_token_id: None,
            unk_token_id: None,
            pad_token_id: None,
            add_bos_token: false,
            add_eos_token: false,
        }
    }
}

/// Opciones con prioridad sobre los metadatos GGUF (`None` = no dado).
#[derive(Clone, Debug, Default)]
pub struct SpmOverrides {
    pub add_space_prefix: Option<bool>,
    pub bos_token_id: Option<Option<i64>>,
    pub eos_token_id: Option<Option<i64>>,
    pub unk_token_id: Option<Option<i64>>,
    pub pad_token_id: Option<Option<i64>>,
    pub add_bos_token: Option<bool>,
    pub add_eos_token: Option<bool>,
}

/// Puntuación negada como clave de montículo (0.0 y -0.0 son iguales).
#[derive(Clone, Copy, Debug, PartialEq)]
struct Key(f64);

impl Eq for Key {}

impl PartialOrd for Key {
    fn partial_cmp(&self, other: &Key) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for Key {
    fn cmp(&self, other: &Key) -> Ordering {
        let norm = |x: f64| if x == 0.0 { 0.0 } else { x };
        norm(self.0).total_cmp(&norm(other.0))
    }
}

/// Tokenizador SentencePiece (SPM) con el orden de fusión de llama.cpp.
pub struct SentencePieceTokenizer {
    tokens: Vec<String>,
    vocab: HashMap<String, u32>,
    scores: Vec<f64>,
    types: Vec<i64>,
    bytes: HashMap<u32, u8>,
    byte_ids: [Option<u32>; 256],
    special: Vec<(String, u32)>,
    /// Índice 0: solo definidos por el usuario; 1: todos los especiales.
    matchers: [Option<TokenMatcher>; 2],
    pub add_space_prefix: bool,
    pub bos_token_id: Option<u32>,
    pub eos_token_id: Option<u32>,
    pub unk_token_id: Option<u32>,
    pub pad_token_id: Option<u32>,
    pub add_bos_token: bool,
    pub add_eos_token: bool,
}

impl fmt::Debug for SentencePieceTokenizer {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("SentencePieceTokenizer")
            .field("vocab_size", &self.tokens.len())
            .finish()
    }
}

fn json_scores(value: Option<&Json>, count: usize) -> TokenizerResult<Option<Vec<f64>>> {
    let message = "scores must be a list of numbers, one per token";
    match value {
        None | Some(Json::Null) => Ok(None),
        Some(Json::Array(items)) if items.len() == count => items
            .iter()
            .map(|v| match v {
                Json::Int(i) => Ok(*i as f64),
                Json::Float(f) => Ok(*f),
                _ => value_err(message),
            })
            .collect::<TokenizerResult<Vec<f64>>>()
            .map(Some),
        Some(_) => value_err(message),
    }
}

fn json_types(value: Option<&Json>, count: usize) -> TokenizerResult<Option<Vec<i64>>> {
    let message = "types must be a list of ints, one per token";
    match value {
        None | Some(Json::Null) => Ok(None),
        Some(Json::Array(items)) if items.len() == count => items
            .iter()
            .map(|v| {
                if let Json::Int(i) = v {
                    Ok(*i)
                } else {
                    value_err(message)
                }
            })
            .collect::<TokenizerResult<Vec<i64>>>()
            .map(Some),
        Some(_) => value_err(message),
    }
}

fn json_tokens(value: Option<&Json>) -> TokenizerResult<Vec<String>> {
    match value {
        Some(Json::Array(items)) if !items.is_empty() => items
            .iter()
            .map(|v| match v {
                Json::Str(s) => Ok(s.clone()),
                _ => value_err("tokens must be strings"),
            })
            .collect(),
        _ => value_err("tokens must be a non-empty list of strings"),
    }
}

impl SentencePieceTokenizer {
    /// Crea el tokenizador: un texto, una puntuación y un tipo por id (tipos
    /// de GGUF: 1 normal, 2 desconocido, 3 control, 4 definido por el usuario,
    /// 5 sin uso, 6 byte).
    pub fn new(
        tokens: Vec<String>,
        scores: Option<Vec<f64>>,
        types: Option<Vec<i64>>,
        options: SpmOptions,
    ) -> TokenizerResult<Self> {
        if tokens.is_empty() {
            return value_err("tokens must be a non-empty list of strings");
        }
        let count = tokens.len();
        let scores = scores.unwrap_or_else(|| vec![0.0; count]);
        if scores.len() != count {
            return value_err("scores must be a list of numbers, one per token");
        }
        let types = types.unwrap_or_else(|| vec![NORMAL; count]);
        if types.len() != count {
            return value_err("types must be a list of ints, one per token");
        }
        let mut vocab = HashMap::with_capacity(count);
        let mut bytes = HashMap::new();
        let mut specials: Vec<(&str, i64)> = Vec::new();
        for (token_id, token) in tokens.iter().enumerate() {
            let token_type = types[token_id];
            // text_to_token de llama.cpp se queda con el primer id de un texto repetido.
            vocab.entry(token.clone()).or_insert(token_id as u32);
            if token_type == BYTE {
                match parse_byte_token(token) {
                    Some(byte) => {
                        bytes.insert(token_id as u32, byte);
                    }
                    None => return value_err(format!("byte token {} is not written <0xXX>", py_repr(token))),
                }
            } else if is_special_type(token_type) && !token.is_empty() {
                specials.push((token, token_type));
            }
        }
        let mut byte_ids = [None; 256];
        for (byte, slot) in byte_ids.iter_mut().enumerate() {
            *slot = vocab.get(&format!("<0x{byte:02X}>")).copied();
            if slot.is_none() && byte < 128 {
                *slot = vocab.get(&(byte as u8 as char).to_string()).copied();
            }
        }
        let mut special: Vec<(String, u32)> = Vec::new();
        for (token, _) in &specials {
            if !special.iter().any(|(t, _)| t == token) {
                special.push((token.to_string(), vocab[*token]));
            }
        }
        // Como llama.cpp, los definidos por el usuario se separan incluso sin parse_special.
        let matchers = [
            TokenMatcher::new(
                specials
                    .iter()
                    .filter(|(_, kind)| *kind == USER_DEFINED)
                    .map(|(t, _)| (*t, vocab[*t])),
            ),
            TokenMatcher::new(specials.iter().map(|(t, _)| (*t, vocab[*t]))),
        ];
        let mut tokenizer = SentencePieceTokenizer {
            tokens,
            vocab,
            scores,
            types,
            bytes,
            byte_ids,
            special,
            matchers,
            add_space_prefix: options.add_space_prefix,
            bos_token_id: None,
            eos_token_id: None,
            unk_token_id: None,
            pad_token_id: None,
            add_bos_token: options.add_bos_token,
            add_eos_token: options.add_eos_token,
        };
        tokenizer.bos_token_id = tokenizer.check_id(options.bos_token_id, "bos_token_id")?;
        tokenizer.eos_token_id = tokenizer.check_id(options.eos_token_id, "eos_token_id")?;
        tokenizer.unk_token_id = tokenizer.check_id(options.unk_token_id, "unk_token_id")?;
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
            Some(id) if (0..self.tokens.len() as i64).contains(&id) => Ok(Some(id as u32)),
            Some(id) => value_err(format!("{name} {id} is not a token id")),
        }
    }

    // -- construcción --------------------------------------------------------

    /// Desde metadatos GGUF (`tokenizer.ggml.*`, modelo `"llama"`).
    pub fn from_gguf_metadata(metadata: &Json, overrides: &SpmOverrides) -> TokenizerResult<Self> {
        if !matches!(metadata, Json::Object(_)) {
            return Err(TokenizerError::Type("metadata must be a mapping".into()));
        }
        let model = metadata.get("tokenizer.ggml.model").cloned().unwrap_or(Json::Null);
        if model.as_str() != Some("llama") {
            return value_err(format!(
                "not a SentencePiece GGUF tokenizer (model {})",
                model.py_repr()
            ));
        }
        let count = match metadata.get("tokenizer.ggml.tokens") {
            Some(Json::Array(tokens)) if !tokens.is_empty() => tokens.len(),
            _ => return value_err("GGUF metadata needs a non-empty tokenizer.ggml.tokens list"),
        };
        let read_id = |name: &str, key: &str| -> TokenizerResult<Option<i64>> {
            let value = json_token_id(metadata.get(&format!("tokenizer.ggml.{name}_token_id")), key)?;
            // Algunos ficheros apuntan el padding fuera del vocabulario.
            Ok(value.filter(|v| (0..count as i64).contains(v)))
        };
        let mut options = SpmOptions {
            bos_token_id: match overrides.bos_token_id {
                Some(v) => v,
                None => read_id("bos", "bos_token_id")?,
            },
            eos_token_id: match overrides.eos_token_id {
                Some(v) => v,
                None => read_id("eos", "eos_token_id")?,
            },
            unk_token_id: match overrides.unk_token_id {
                Some(v) => v,
                None => read_id("unknown", "unk_token_id")?,
            },
            pad_token_id: match overrides.pad_token_id {
                Some(v) => v,
                None => read_id("padding", "pad_token_id")?,
            },
            ..SpmOptions::default()
        };
        let flag = |key: &str, default: bool| {
            metadata
                .get(&format!("tokenizer.ggml.{key}"))
                .map_or(default, Json::truthy)
        };
        // Valores por defecto de llama.cpp para SPM: BOS sí, EOS no, prefijo de espacio sí.
        options.add_bos_token = overrides
            .add_bos_token
            .unwrap_or_else(|| flag("add_bos_token", true) && options.bos_token_id.is_some());
        options.add_eos_token = overrides
            .add_eos_token
            .unwrap_or_else(|| flag("add_eos_token", false) && options.eos_token_id.is_some());
        options.add_space_prefix = overrides
            .add_space_prefix
            .unwrap_or_else(|| flag("add_space_prefix", true));
        let scores = json_scores(metadata.get("tokenizer.ggml.scores"), count)?;
        let types = json_types(metadata.get("tokenizer.ggml.token_type"), count)?;
        let tokens = json_tokens(metadata.get("tokenizer.ggml.tokens"))?;
        SentencePieceTokenizer::new(tokens, scores, types, options)
    }

    /// Desde el documento de [`to_json`](Self::to_json).
    pub fn from_json(data: &Json) -> TokenizerResult<Self> {
        if !matches!(data, Json::Object(_)) || data.get("format").and_then(Json::as_str) != Some(SPM_FORMAT) {
            return value_err(format!("not a {SPM_FORMAT} tokenizer file"));
        }
        let mut options = SpmOptions {
            bos_token_id: json_token_id(data.get("bos_token_id"), "bos_token_id")?,
            eos_token_id: json_token_id(data.get("eos_token_id"), "eos_token_id")?,
            unk_token_id: json_token_id(data.get("unk_token_id"), "unk_token_id")?,
            pad_token_id: json_token_id(data.get("pad_token_id"), "pad_token_id")?,
            ..SpmOptions::default()
        };
        for key in ["add_space_prefix", "add_bos_token", "add_eos_token"] {
            let value = match data.get(key) {
                None => key == "add_space_prefix",
                Some(Json::Bool(b)) => *b,
                Some(_) => return value_err(format!("{key} must be true or false")),
            };
            match key {
                "add_space_prefix" => options.add_space_prefix = value,
                "add_bos_token" => options.add_bos_token = value,
                _ => options.add_eos_token = value,
            }
        }
        let count = match data.get("tokens") {
            Some(Json::Array(items)) if !items.is_empty() => items.len(),
            _ => return value_err("tokens must be a non-empty list of strings"),
        };
        // Puntuaciones y tipos se validan antes que los textos.
        let scores = json_scores(data.get("scores"), count)?;
        let types = json_types(data.get("types"), count)?;
        let tokens = json_tokens(data.get("tokens"))?;
        SentencePieceTokenizer::new(tokens, scores, types, options)
    }

    /// Desde el texto (o bytes) de [`to_json`](Self::to_json).
    pub fn from_json_bytes(data: &[u8]) -> TokenizerResult<Self> {
        let data = load_json(data).or_else(|error| match error {
            // Un JSON que no es objeto no es un fichero de tokenizador.
            TokenizerError::Value(m) if m == "tokenizer JSON must be an object" => Ok(Json::Null),
            other => Err(other),
        })?;
        SentencePieceTokenizer::from_json(&data)
    }

    /// Desde un fichero.
    pub fn from_file(path: impl AsRef<Path>) -> TokenizerResult<Self> {
        SentencePieceTokenizer::from_json_bytes(&read_file(path.as_ref())?)
    }

    /// Documento JSON que [`from_json`](Self::from_json) vuelve a leer.
    pub fn to_json(&self) -> Json {
        let id = |v: Option<u32>| v.map_or(Json::Null, |v| Json::Int(v as i64));
        crate::obj!(
            "format" => SPM_FORMAT,
            "version" => 1,
            "add_space_prefix" => self.add_space_prefix,
            "add_bos_token" => self.add_bos_token,
            "add_eos_token" => self.add_eos_token,
            "bos_token_id" => id(self.bos_token_id),
            "eos_token_id" => id(self.eos_token_id),
            "unk_token_id" => id(self.unk_token_id),
            "pad_token_id" => id(self.pad_token_id),
            "tokens" => Json::Array(self.tokens.iter().map(|t| Json::Str(t.clone())).collect()),
            "scores" => Json::Array(self.scores.iter().map(|s| Json::Float(*s)).collect()),
            "types" => Json::Array(self.types.iter().map(|t| Json::Int(*t)).collect()),
        )
    }

    // -- vocabulario ----------------------------------------------------------

    /// Número de tokens.
    pub fn vocab_size(&self) -> usize {
        self.tokens.len()
    }

    /// Tokens de control, definidos por el usuario y desconocido, `(texto, id)`.
    pub fn special_tokens(&self) -> Vec<(String, u32)> {
        self.special.clone()
    }

    /// Igual que [`special_tokens`](Self::special_tokens).
    pub fn added_tokens(&self) -> Vec<(String, u32)> {
        self.special_tokens()
    }

    /// Id de un token (el primero si el texto se repite).
    pub fn token_to_id(&self, token: &str) -> Option<u32> {
        self.vocab.get(token).copied()
    }

    /// Texto de un id.
    pub fn id_to_token(&self, token_id: u32) -> Option<&str> {
        self.tokens.get(token_id as usize).map(String::as_str)
    }

    /// Tipo GGUF de un id.
    pub fn token_type(&self, token_id: u32) -> Option<i64> {
        self.types.get(token_id as usize).copied()
    }

    /// Puntuación de un id.
    pub fn score(&self, token_id: u32) -> Option<f64> {
        self.scores.get(token_id as usize).copied()
    }

    // -- codificación ----------------------------------------------------------

    /// `llm_tokenizer_spm_session::tokenize` de llama.cpp sobre texto ya escapado.
    fn tokenize(&self, text: &str, ids: &mut Vec<u32>) -> TokenizerResult<()> {
        let mut symbols: Vec<String> = text.chars().map(|c| c.to_string()).collect();
        let count = symbols.len();
        if count == 0 {
            return Ok(());
        }
        let mut lens = vec![1usize; count];
        let mut following: Vec<isize> = (1..count as isize).chain([-1]).collect();
        let mut previous: Vec<isize> = (-1..count as isize - 1).collect();
        let mut heap = BinaryHeap::new();
        let mut merged = String::new();
        let mut add_bigram =
            |heap: &mut BinaryHeap<_>, symbols: &[String], lens: &[usize], left: isize, right: isize| {
                if left < 0 || right < 0 {
                    return;
                }
                let (left, right) = (left as usize, right as usize);
                merged.clear();
                merged.push_str(&symbols[left]);
                merged.push_str(&symbols[right]);
                if let Some(id) = self.vocab.get(&merged) {
                    // Mayor puntuación primero; después el par de la izquierda.
                    heap.push(Reverse((
                        Key(-self.scores[*id as usize]),
                        left,
                        right,
                        lens[left] + lens[right],
                    )));
                }
            };
        for index in 1..count {
            add_bigram(&mut heap, &symbols, &lens, index as isize - 1, index as isize);
        }
        while let Some(Reverse((_, left, right, size))) = heap.pop() {
            if lens[left] == 0 || lens[right] == 0 || lens[left] + lens[right] != size {
                continue;
            }
            let tail = std::mem::take(&mut symbols[right]);
            symbols[left].push_str(&tail);
            lens[left] = size;
            lens[right] = 0;
            let after = following[right];
            following[left] = after;
            if after >= 0 {
                previous[after as usize] = left as isize;
            }
            add_bigram(&mut heap, &symbols, &lens, previous[left], left as isize);
            add_bigram(&mut heap, &symbols, &lens, left as isize, after);
        }
        let mut index: isize = 0;
        while index != -1 {
            let symbol = &symbols[index as usize];
            match self.vocab.get(symbol) {
                Some(id) => ids.push(*id),
                None => {
                    for byte in symbol.bytes() {
                        match self.byte_ids[byte as usize].or(self.unk_token_id) {
                            Some(id) => ids.push(id),
                            None => return value_err(format!("no token for the byte 0x{byte:02X}")),
                        }
                    }
                }
            }
            index = following[index as usize];
        }
        Ok(())
    }

    /// Ids de `text` con las opciones por defecto.
    pub fn encode(&self, text: &str) -> TokenizerResult<Vec<u32>> {
        self.encode_with(text, &EncodeOptions::default())
    }

    /// Ids de `text`.
    ///
    /// Los tokens especiales escritos en el texto pasan a su id; con
    /// `allow_special=false` solo los definidos por el usuario (como llama.cpp
    /// sin `parse_special`) y con `split_added_tokens=false` ninguno.
    pub fn encode_with(&self, text: &str, options: &EncodeOptions) -> TokenizerResult<Vec<u32>> {
        enum Part {
            Text(String),
            Id(u32),
        }
        let mut pieces = Vec::new();
        let matcher = if options.split_added_tokens {
            self.matchers[options.allow_special as usize].as_ref()
        } else {
            None
        };
        match matcher {
            Some(matcher) => {
                let chars: Vec<char> = text.chars().collect();
                let mut position = 0;
                while let Some((start, stop, id)) = matcher.search(&chars, position) {
                    if start > position {
                        pieces.push(Part::Text(chars[position..start].iter().collect()));
                    }
                    pieces.push(Part::Id(id));
                    position = stop;
                }
                if position < chars.len() {
                    pieces.push(Part::Text(chars[position..].iter().collect()));
                }
            }
            None if !text.is_empty() => pieces.push(Part::Text(text.to_string())),
            None => {}
        }
        let mut ids = Vec::new();
        if options.add_special_tokens && self.add_bos_token {
            ids.extend(self.bos_token_id);
        }
        let mut previous_special = true;
        for piece in pieces {
            match piece {
                Part::Id(id) => {
                    ids.push(id);
                    previous_special = true;
                }
                Part::Text(mut text) => {
                    if self.add_space_prefix && previous_special {
                        text.insert(0, ' ');
                    }
                    self.tokenize(&text.replace(' ', "\u{2581}"), &mut ids)?;
                    previous_special = false;
                }
            }
        }
        if options.add_special_tokens && self.add_eos_token {
            ids.extend(self.eos_token_id);
        }
        Ok(ids)
    }

    // -- decodificación --------------------------------------------------------

    /// Bytes de un token.
    pub fn token_bytes(&self, token_id: u32, skip_special_tokens: bool) -> TokenizerResult<Vec<u8>> {
        let Some(token) = self.tokens.get(token_id as usize) else {
            return value_err(format!("token id {token_id} is out of range"));
        };
        let token_type = self.types[token_id as usize];
        Ok(match token_type {
            BYTE => vec![self.bytes[&token_id]],
            UNUSED => Vec::new(),
            CONTROL | UNKNOWN if skip_special_tokens => Vec::new(),
            NORMAL => token.replace(SPACE, " ").into_bytes(),
            _ => token.as_bytes().to_vec(),
        })
    }

    /// Texto de `ids`; el UTF-8 inválido pasa a U+FFFD.
    pub fn decode(&self, ids: &[u32], skip_special_tokens: bool) -> TokenizerResult<String> {
        let mut data = Vec::new();
        for id in ids {
            data.extend(self.token_bytes(*id, skip_special_tokens)?);
        }
        Ok(String::from_utf8_lossy(&data).into_owned())
    }

    /// Decodificador incremental.
    pub fn stream_decoder(&self, skip_special_tokens: bool) -> SentencePieceStreamDecoder<'_> {
        SentencePieceStreamDecoder {
            tokenizer: self,
            skip_special_tokens,
            decoder: Utf8StreamDecoder::new(),
        }
    }
}

/// Decodifica ids de uno en uno reteniendo las secuencias UTF-8 incompletas.
#[derive(Debug)]
pub struct SentencePieceStreamDecoder<'a> {
    pub tokenizer: &'a SentencePieceTokenizer,
    pub skip_special_tokens: bool,
    decoder: Utf8StreamDecoder,
}

impl SentencePieceStreamDecoder<'_> {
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

#[cfg(test)]
mod tests {
    use super::*;

    fn tokenizer() -> SentencePieceTokenizer {
        let mut tokens = vec!["<unk>".to_string(), "<s>".to_string(), "</s>".to_string()];
        let mut types = vec![UNKNOWN, CONTROL, CONTROL];
        for byte in 0..256 {
            tokens.push(format!("<0x{byte:02X}>"));
            types.push(BYTE);
        }
        for piece in ["▁", "h", "o", "l", "a", "▁h", "▁ho", "la", "▁hola"] {
            tokens.push(piece.to_string());
            types.push(NORMAL);
        }
        let scores = (0..tokens.len()).map(|i| -(i as f64)).collect();
        let options = SpmOptions {
            bos_token_id: Some(1),
            eos_token_id: Some(2),
            add_bos_token: true,
            ..SpmOptions::default()
        };
        SentencePieceTokenizer::new(tokens, Some(scores), Some(types), options).unwrap()
    }

    #[test]
    fn encodes_and_decodes() {
        let tok = tokenizer();
        let ids = tok.encode("hola").unwrap();
        assert_eq!(ids, [tok.token_to_id("▁hola").unwrap()]);
        assert_eq!(tok.decode(&ids, false).unwrap(), " hola");
        let ids = tok.encode("ñ").unwrap();
        assert_eq!(tok.decode(&ids, false).unwrap(), " ñ");
        let with = EncodeOptions {
            add_special_tokens: true,
            ..EncodeOptions::default()
        };
        assert_eq!(tok.encode_with("</s>", &with).unwrap(), [1, 2]);
        assert_eq!(tok.decode(&[1, 2], true).unwrap(), "");
        let copy = SentencePieceTokenizer::from_json(&tok.to_json()).unwrap();
        assert_eq!(copy.encode("hola hola").unwrap(), tok.encode("hola hola").unwrap());
    }
}
