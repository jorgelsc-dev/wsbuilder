//! CBOR (RFC 8949): el formato binario compacto de las llamadas RPC.
//!
//! Sin dependencias:
//!
//! * El codificador escribe siempre la forma preferida (la mas corta) y
//!   longitudes definidas: enteros en 1/2/3/5/9 bytes, flotantes en el
//!   tamano mas chico (float16, float32 o float64) que conserva el valor
//!   exacto, NaN como `f9 7e00` y los enteros fuera de 64 bits como
//!   bignums (tags 2 y 3).
//! * El decodificador acepta tambien longitudes indefinidas, comprueba cada
//!   longitud declarada contra lo que queda de entrada *antes* de reservar
//!   memoria, limita el anidamiento (`DEFAULT_MAX_DEPTH`), valida UTF-8 y
//!   rechaza bytes sobrantes.
//!
//! ```
//! use wsbuilder::cbor::{self, Cbor};
//! use wsbuilder::cbor_map;
//!
//! let value = cbor_map! { "id" => 7, "name" => "Ada", "ok" => true };
//! let bytes = cbor::to_vec(&value).unwrap();
//! assert_eq!(cbor::from_slice(&bytes).unwrap(), value);
//! ```

use std::collections::HashMap;
use std::fmt;

use crate::json::Json;

/// Anidamiento maximo por defecto.
pub const DEFAULT_MAX_DEPTH: usize = 256;

const MAJOR_UNSIGNED: u8 = 0;
const MAJOR_NEGATIVE: u8 = 1;
const MAJOR_BYTES: u8 = 2;
const MAJOR_TEXT: u8 = 3;
const MAJOR_ARRAY: u8 = 4;
const MAJOR_MAP: u8 = 5;
const MAJOR_TAG: u8 = 6;
const MAJOR_SIMPLE: u8 = 7;
const BREAK: u8 = 0xFF;
const TAG_POSITIVE_BIGNUM: u64 = 2;
const TAG_NEGATIVE_BIGNUM: u64 = 3;

/// Un item CBOR.
///
/// `Int` cubre todo el rango nativo de CBOR (-2^64 .. 2^64-1) y los bignums
/// que caben en 128 bits; un bignum mas grande se conserva como
/// `Tag(2|3, Bytes)`. `undefined` (simple 23) se decodifica como `Null`.
#[derive(Clone, Debug, PartialEq)]
pub enum Cbor {
    Null,
    Bool(bool),
    Int(i128),
    Float(f64),
    Bytes(Vec<u8>),
    Text(String),
    Array(Vec<Cbor>),
    /// Mapa con el orden de insercion; las claves repetidas al decodificar
    /// se resuelven quedandose con la ultima.
    Map(Vec<(Cbor, Cbor)>),
    Tag(u64, Box<Cbor>),
    /// Valor simple distinto de false/true/null/undefined: 0..19 o 32..255.
    Simple(u8),
}

/// Error al codificar o decodificar.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum CborError {
    Encode(String),
    Decode(String),
}

impl fmt::Display for CborError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            CborError::Encode(m) => write!(f, "CBOR encode error: {m}"),
            CborError::Decode(m) => write!(f, "CBOR decode error: {m}"),
        }
    }
}

impl std::error::Error for CborError {}

fn dec_err<T>(message: &str) -> Result<T, CborError> {
    Err(CborError::Decode(message.to_string()))
}

impl Cbor {
    /// Un mapa vacio.
    pub fn map() -> Cbor {
        Cbor::Map(Vec::new())
    }

    /// Un arreglo vacio.
    pub fn array() -> Cbor {
        Cbor::Array(Vec::new())
    }

    /// Una cadena de bytes (major type 2).
    pub fn bytes(data: impl Into<Vec<u8>>) -> Cbor {
        Cbor::Bytes(data.into())
    }

    /// Un item etiquetado.
    pub fn tag(tag: u64, value: impl Into<Cbor>) -> Cbor {
        Cbor::Tag(tag, Box::new(value.into()))
    }

    /// Un valor simple; entra en panico fuera de 0..19 y 32..255.
    pub fn simple(value: u8) -> Cbor {
        assert!(value <= 19 || value >= 32, "CBOR simple values are 0..19 or 32..255");
        Cbor::Simple(value)
    }

    /// Inserta (o reemplaza) `key` en un mapa. Entra en panico si no es mapa.
    pub fn insert(&mut self, key: impl Into<Cbor>, value: impl Into<Cbor>) -> &mut Cbor {
        let key = key.into();
        let value = value.into();
        match self {
            Cbor::Map(entries) => {
                if let Some(slot) = entries.iter_mut().find(|(k, _)| *k == key) {
                    slot.1 = value;
                } else {
                    entries.push((key, value));
                }
            }
            _ => panic!("Cbor::insert on a value that is not a map"),
        }
        self
    }

    /// Agrega al final de un arreglo. Entra en panico si no es arreglo.
    pub fn push(&mut self, value: impl Into<Cbor>) -> &mut Cbor {
        match self {
            Cbor::Array(items) => items.push(value.into()),
            _ => panic!("Cbor::push on a value that is not an array"),
        }
        self
    }

    /// Valor de una clave de texto en un mapa.
    pub fn get(&self, key: &str) -> Option<&Cbor> {
        match self {
            Cbor::Map(entries) => entries.iter().find(|(k, _)| k.as_str() == Some(key)).map(|(_, v)| v),
            _ => None,
        }
    }

    /// Valor de una clave cualquiera en un mapa.
    pub fn get_key(&self, key: &Cbor) -> Option<&Cbor> {
        match self {
            Cbor::Map(entries) => entries.iter().find(|(k, _)| k == key).map(|(_, v)| v),
            _ => None,
        }
    }

    /// Elemento `index` de un arreglo.
    pub fn at(&self, index: usize) -> Option<&Cbor> {
        match self {
            Cbor::Array(items) => items.get(index),
            _ => None,
        }
    }

    pub fn is_null(&self) -> bool {
        matches!(self, Cbor::Null)
    }

    pub fn as_bool(&self) -> Option<bool> {
        match self {
            Cbor::Bool(b) => Some(*b),
            _ => None,
        }
    }

    pub fn as_i128(&self) -> Option<i128> {
        match self {
            Cbor::Int(i) => Some(*i),
            _ => None,
        }
    }

    pub fn as_i64(&self) -> Option<i64> {
        self.as_i128().and_then(|i| i64::try_from(i).ok())
    }

    pub fn as_u64(&self) -> Option<u64> {
        self.as_i128().and_then(|i| u64::try_from(i).ok())
    }

    /// Flotante, o entero convertido.
    pub fn as_f64(&self) -> Option<f64> {
        match self {
            Cbor::Float(f) => Some(*f),
            Cbor::Int(i) => Some(*i as f64),
            _ => None,
        }
    }

    pub fn as_str(&self) -> Option<&str> {
        match self {
            Cbor::Text(s) => Some(s),
            _ => None,
        }
    }

    pub fn as_bytes(&self) -> Option<&[u8]> {
        match self {
            Cbor::Bytes(b) => Some(b),
            _ => None,
        }
    }

    pub fn as_array(&self) -> Option<&Vec<Cbor>> {
        match self {
            Cbor::Array(items) => Some(items),
            _ => None,
        }
    }

    pub fn as_map(&self) -> Option<&Vec<(Cbor, Cbor)>> {
        match self {
            Cbor::Map(entries) => Some(entries),
            _ => None,
        }
    }

    /// Codifica en CBOR (forma preferida).
    pub fn encode(&self) -> Result<Vec<u8>, CborError> {
        to_vec(self)
    }

    /// Convierte a `Json`. Falla con bytes, tags, valores simples, flotantes
    /// no finitos, claves que no sean escalares y enteros fuera de i64.
    pub fn to_json(&self) -> Result<Json, CborError> {
        fn key_text(key: &Cbor) -> Result<String, CborError> {
            Ok(match key {
                Cbor::Text(s) => s.clone(),
                Cbor::Int(i) => i.to_string(),
                Cbor::Bool(b) => b.to_string(),
                Cbor::Null => "null".into(),
                Cbor::Float(f) if f.is_finite() => Json::Float(*f).dump(),
                other => {
                    return Err(CborError::Encode(format!(
                        "keys must be str, int, float, bool or None, not {}",
                        other.kind()
                    )))
                }
            })
        }
        Ok(match self {
            Cbor::Null => Json::Null,
            Cbor::Bool(b) => Json::Bool(*b),
            Cbor::Int(i) => match i64::try_from(*i) {
                Ok(v) => Json::Int(v),
                Err(_) => return Err(CborError::Encode("integer out of the JSON (i64) range".into())),
            },
            Cbor::Float(f) => {
                if !f.is_finite() {
                    return Err(CborError::Encode(
                        "Out of range float values are not JSON compliant".into(),
                    ));
                }
                Json::Float(*f)
            }
            Cbor::Text(s) => Json::Str(s.clone()),
            Cbor::Array(items) => Json::Array(items.iter().map(Cbor::to_json).collect::<Result<_, _>>()?),
            Cbor::Map(entries) => Json::Object(
                entries
                    .iter()
                    .map(|(k, v)| Ok((key_text(k)?, v.to_json()?)))
                    .collect::<Result<_, CborError>>()?,
            ),
            other => {
                return Err(CborError::Encode(format!(
                    "Object of type {} is not JSON serializable",
                    other.kind()
                )))
            }
        })
    }

    /// Nombre del tipo, para mensajes de error.
    pub fn kind(&self) -> &'static str {
        match self {
            Cbor::Null => "null",
            Cbor::Bool(_) => "bool",
            Cbor::Int(_) => "int",
            Cbor::Float(_) => "float",
            Cbor::Bytes(_) => "bytes",
            Cbor::Text(_) => "text",
            Cbor::Array(_) => "array",
            Cbor::Map(_) => "map",
            Cbor::Tag(..) => "tag",
            Cbor::Simple(_) => "simple",
        }
    }
}

// ------------------------------------------------------------------ encoding

fn write_head(out: &mut Vec<u8>, major: u8, arg: u64) {
    let m = major << 5;
    if arg < 24 {
        out.push(m | arg as u8);
    } else if arg < 0x100 {
        out.extend_from_slice(&[m | 24, arg as u8]);
    } else if arg < 0x10000 {
        out.push(m | 25);
        out.extend_from_slice(&(arg as u16).to_be_bytes());
    } else if arg < 0x1_0000_0000 {
        out.push(m | 26);
        out.extend_from_slice(&(arg as u32).to_be_bytes());
    } else {
        out.push(m | 27);
        out.extend_from_slice(&arg.to_be_bytes());
    }
}

/// float16 (IEEE 754 binary16) a f64.
pub fn half_to_f64(h: u16) -> f64 {
    let sign = if h & 0x8000 != 0 { -1.0 } else { 1.0 };
    let exp = ((h >> 10) & 0x1F) as i32;
    let mant = (h & 0x3FF) as f64;
    let magnitude = match exp {
        0 => mant * 2f64.powi(-24),
        31 => {
            if mant == 0.0 {
                f64::INFINITY
            } else {
                f64::NAN
            }
        }
        _ => (1024.0 + mant) * 2f64.powi(exp - 25),
    };
    sign * magnitude
}

/// Bits de float16 si `v` (finito) se representa exactamente.
fn f64_to_half_exact(v: f64) -> Option<u16> {
    let sign: u16 = if v.is_sign_negative() { 0x8000 } else { 0 };
    if v == 0.0 {
        return Some(sign);
    }
    let a = v.abs();
    if !(2f64.powi(-24)..=65504.0).contains(&a) {
        return None;
    }
    let e = ((a.to_bits() >> 52) & 0x7FF) as i32 - 1023;
    let h = if e >= -14 {
        let m = a / 2f64.powi(e) * 1024.0 - 1024.0;
        if m.fract() != 0.0 || !(0.0..1024.0).contains(&m) {
            return None;
        }
        sign | (((e + 15) as u16) << 10) | m as u16
    } else {
        let m = a * 2f64.powi(24);
        if m.fract() != 0.0 || m >= 1024.0 {
            return None;
        }
        sign | m as u16
    };
    (half_to_f64(h) == v).then_some(h)
}

fn write_float(out: &mut Vec<u8>, v: f64) {
    if v.is_nan() {
        out.extend_from_slice(&[0xF9, 0x7E, 0x00]);
    } else if v.is_infinite() {
        out.extend_from_slice(if v > 0.0 {
            &[0xF9, 0x7C, 0x00]
        } else {
            &[0xF9, 0xFC, 0x00]
        });
    } else if let Some(h) = f64_to_half_exact(v) {
        out.push(0xF9);
        out.extend_from_slice(&h.to_be_bytes());
    } else if (v as f32) as f64 == v {
        out.push(0xFA);
        out.extend_from_slice(&(v as f32).to_be_bytes());
    } else {
        out.push(0xFB);
        out.extend_from_slice(&v.to_be_bytes());
    }
}

fn write_int(out: &mut Vec<u8>, v: i128) {
    if (0..=u64::MAX as i128).contains(&v) {
        write_head(out, MAJOR_UNSIGNED, v as u64);
    } else if (-(1i128 << 64)..0).contains(&v) {
        write_head(out, MAJOR_NEGATIVE, (-1 - v) as u64);
    } else {
        // RFC 8949 3.4.3: bignum = tag sobre los bytes de la magnitud.
        let (tag, magnitude) = if v > 0 {
            (TAG_POSITIVE_BIGNUM, v as u128)
        } else {
            (TAG_NEGATIVE_BIGNUM, (-1 - v) as u128)
        };
        let raw = magnitude.to_be_bytes();
        let skip = raw.iter().take_while(|b| **b == 0).count();
        write_head(out, MAJOR_TAG, tag);
        write_head(out, MAJOR_BYTES, (16 - skip) as u64);
        out.extend_from_slice(&raw[skip..]);
    }
}

fn encode_into(out: &mut Vec<u8>, item: &Cbor, depth: usize, max_depth: usize) -> Result<(), CborError> {
    match item {
        Cbor::Null => out.push(0xF6),
        Cbor::Bool(false) => out.push(0xF4),
        Cbor::Bool(true) => out.push(0xF5),
        Cbor::Int(i) => write_int(out, *i),
        Cbor::Float(f) => write_float(out, *f),
        Cbor::Bytes(b) => {
            write_head(out, MAJOR_BYTES, b.len() as u64);
            out.extend_from_slice(b);
        }
        Cbor::Text(s) => {
            write_head(out, MAJOR_TEXT, s.len() as u64);
            out.extend_from_slice(s.as_bytes());
        }
        Cbor::Array(items) => {
            if depth >= max_depth {
                return Err(CborError::Encode("value nests deeper than max_depth".into()));
            }
            write_head(out, MAJOR_ARRAY, items.len() as u64);
            for child in items {
                encode_into(out, child, depth + 1, max_depth)?;
            }
        }
        Cbor::Map(entries) => {
            if depth >= max_depth {
                return Err(CborError::Encode("value nests deeper than max_depth".into()));
            }
            write_head(out, MAJOR_MAP, entries.len() as u64);
            for (k, v) in entries {
                encode_into(out, k, depth + 1, max_depth)?;
                encode_into(out, v, depth + 1, max_depth)?;
            }
        }
        Cbor::Tag(tag, value) => {
            if depth >= max_depth {
                return Err(CborError::Encode("value nests deeper than max_depth".into()));
            }
            write_head(out, MAJOR_TAG, *tag);
            encode_into(out, value, depth + 1, max_depth)?;
        }
        Cbor::Simple(v) => {
            if (20..32).contains(v) {
                return Err(CborError::Encode(format!("simple value {v} is reserved")));
            }
            if *v < 24 {
                out.push((MAJOR_SIMPLE << 5) | v);
            } else {
                out.extend_from_slice(&[(MAJOR_SIMPLE << 5) | 24, *v]);
            }
        }
    }
    Ok(())
}

/// Codifica `value` con el limite de anidamiento por defecto.
pub fn to_vec(value: &Cbor) -> Result<Vec<u8>, CborError> {
    to_vec_with_depth(value, DEFAULT_MAX_DEPTH)
}

/// Codifica `value` con un limite de anidamiento propio.
pub fn to_vec_with_depth(value: &Cbor, max_depth: usize) -> Result<Vec<u8>, CborError> {
    let mut out = Vec::with_capacity(64);
    encode_into(&mut out, value, 0, max_depth)?;
    Ok(out)
}

// ------------------------------------------------------------------ decoding

struct Decoder<'a> {
    raw: &'a [u8],
    pos: usize,
    max_depth: usize,
}

impl<'a> Decoder<'a> {
    fn remaining(&self) -> usize {
        self.raw.len() - self.pos
    }

    fn take(&mut self, count: u64) -> Result<&'a [u8], CborError> {
        if count > self.remaining() as u64 {
            return dec_err("input ends inside an item");
        }
        let start = self.pos;
        self.pos += count as usize;
        Ok(&self.raw[start..self.pos])
    }

    fn argument(&mut self, info: u8) -> Result<u64, CborError> {
        Ok(match info {
            0..=23 => info as u64,
            24 => self.take(1)?[0] as u64,
            25 => u16::from_be_bytes(self.take(2)?.try_into().unwrap()) as u64,
            26 => u32::from_be_bytes(self.take(4)?.try_into().unwrap()) as u64,
            27 => u64::from_be_bytes(self.take(8)?.try_into().unwrap()),
            _ => return Err(CborError::Decode(format!("reserved additional information {info}"))),
        })
    }

    fn string_chunks(&mut self, major: u8) -> Result<Vec<u8>, CborError> {
        let mut pieces = Vec::new();
        loop {
            if self.pos >= self.raw.len() {
                return dec_err("input ends inside an indefinite string");
            }
            let initial = self.raw[self.pos];
            self.pos += 1;
            if initial == BREAK {
                return Ok(pieces);
            }
            if initial >> 5 != major || initial & 0x1F == 31 {
                return dec_err("indefinite string chunk of the wrong type");
            }
            let n = self.argument(initial & 0x1F)?;
            let chunk = self.take(n)?;
            pieces.extend_from_slice(chunk);
        }
    }

    fn at_break(&mut self) -> Result<bool, CborError> {
        if self.pos >= self.raw.len() {
            return dec_err("input ends before a break");
        }
        if self.raw[self.pos] == BREAK {
            self.pos += 1;
            return Ok(true);
        }
        Ok(false)
    }

    fn key(&mut self, depth: usize) -> Result<Cbor, CborError> {
        let found = self.item(depth)?;
        if matches!(found, Cbor::Map(_)) {
            return dec_err("a map cannot be a map key");
        }
        Ok(found)
    }

    fn item(&mut self, depth: usize) -> Result<Cbor, CborError> {
        if self.pos >= self.raw.len() {
            return dec_err("input ends before an item");
        }
        let initial = self.raw[self.pos];
        self.pos += 1;
        let major = initial >> 5;
        let info = initial & 0x1F;
        match major {
            MAJOR_UNSIGNED => Ok(Cbor::Int(self.argument(info)? as i128)),
            MAJOR_NEGATIVE => Ok(Cbor::Int(-1 - self.argument(info)? as i128)),
            MAJOR_BYTES => {
                if info == 31 {
                    return Ok(Cbor::Bytes(self.string_chunks(major)?));
                }
                let n = self.argument(info)?;
                Ok(Cbor::Bytes(self.take(n)?.to_vec()))
            }
            MAJOR_TEXT => {
                let raw = if info == 31 {
                    self.string_chunks(major)?
                } else {
                    let n = self.argument(info)?;
                    self.take(n)?.to_vec()
                };
                String::from_utf8(raw)
                    .map(Cbor::Text)
                    .or_else(|_| dec_err("text string is not valid UTF-8"))
            }
            MAJOR_ARRAY => {
                if depth >= self.max_depth {
                    return dec_err("input nests deeper than max_depth");
                }
                let mut values = Vec::new();
                if info == 31 {
                    while !self.at_break()? {
                        values.push(self.item(depth + 1)?);
                    }
                    return Ok(Cbor::Array(values));
                }
                let count = self.argument(info)?;
                // Cada item ocupa al menos un byte: una cuenta mayor que lo
                // que queda no puede ser honesta. Se rechaza antes de reservar.
                if count > self.remaining() as u64 {
                    return dec_err("declared length exceeds the input");
                }
                values.reserve(count as usize);
                for _ in 0..count {
                    values.push(self.item(depth + 1)?);
                }
                Ok(Cbor::Array(values))
            }
            MAJOR_MAP => {
                if depth >= self.max_depth {
                    return dec_err("input nests deeper than max_depth");
                }
                let mut map = MapBuilder::default();
                if info == 31 {
                    while !self.at_break()? {
                        let k = self.key(depth + 1)?;
                        let v = self.item(depth + 1)?;
                        map.insert(k, v);
                    }
                    return Ok(map.finish());
                }
                let count = self.argument(info)?;
                if count.saturating_mul(2) > self.remaining() as u64 {
                    return dec_err("declared length exceeds the input");
                }
                map.entries.reserve(count as usize);
                for _ in 0..count {
                    let k = self.key(depth + 1)?;
                    let v = self.item(depth + 1)?;
                    map.insert(k, v);
                }
                Ok(map.finish())
            }
            MAJOR_TAG => {
                if depth >= self.max_depth {
                    return dec_err("input nests deeper than max_depth");
                }
                let tag = self.argument(info)?;
                let value = self.item(depth + 1)?;
                if tag == TAG_POSITIVE_BIGNUM || tag == TAG_NEGATIVE_BIGNUM {
                    let Cbor::Bytes(raw) = &value else {
                        return dec_err("a bignum tag must wrap a byte string");
                    };
                    let digits: &[u8] = {
                        let skip = raw.iter().take_while(|b| **b == 0).count();
                        &raw[skip..]
                    };
                    // Cabe en i128 si la magnitud tiene a lo sumo 127 bits.
                    if digits.len() < 16 || (digits.len() == 16 && digits[0] < 0x80) {
                        let mut buf = [0u8; 16];
                        buf[16 - digits.len()..].copy_from_slice(digits);
                        let magnitude = u128::from_be_bytes(buf) as i128;
                        return Ok(Cbor::Int(if tag == TAG_POSITIVE_BIGNUM {
                            magnitude
                        } else {
                            -1 - magnitude
                        }));
                    }
                }
                Ok(Cbor::Tag(tag, Box::new(value)))
            }
            _ => match info {
                20 => Ok(Cbor::Bool(false)),
                21 => Ok(Cbor::Bool(true)),
                22 | 23 => Ok(Cbor::Null),
                25 => Ok(Cbor::Float(half_to_f64(u16::from_be_bytes(
                    self.take(2)?.try_into().unwrap(),
                )))),
                26 => Ok(Cbor::Float(f32::from_be_bytes(self.take(4)?.try_into().unwrap()) as f64)),
                27 => Ok(Cbor::Float(f64::from_be_bytes(self.take(8)?.try_into().unwrap()))),
                0..=19 => Ok(Cbor::Simple(info)),
                24 => {
                    let v = self.take(1)?[0];
                    if v < 32 {
                        return dec_err("two-byte simple value below 32");
                    }
                    Ok(Cbor::Simple(v))
                }
                31 => dec_err("unexpected break"),
                _ => Err(CborError::Decode(format!("reserved additional information {info}"))),
            },
        }
    }
}

/// Construye un mapa resolviendo claves repetidas (gana la ultima) sin
/// costo cuadratico: los mapas grandes indexan por la codificacion de la
/// clave.
#[derive(Default)]
struct MapBuilder {
    entries: Vec<(Cbor, Cbor)>,
    index: Option<HashMap<Vec<u8>, usize>>,
}

impl MapBuilder {
    fn insert(&mut self, key: Cbor, value: Cbor) {
        if self.entries.len() < 16 && self.index.is_none() {
            if let Some(slot) = self.entries.iter_mut().find(|(k, _)| *k == key) {
                slot.1 = value;
            } else {
                self.entries.push((key, value));
            }
            return;
        }
        let index = self.index.get_or_insert_with(|| {
            let mut index = HashMap::new();
            for (i, (k, _)) in self.entries.iter().enumerate() {
                index.insert(fingerprint(k), i);
            }
            index
        });
        let print = fingerprint(&key);
        if let Some(&i) = index.get(&print) {
            self.entries[i].1 = value;
        } else {
            index.insert(print, self.entries.len());
            self.entries.push((key, value));
        }
    }

    fn finish(self) -> Cbor {
        Cbor::Map(self.entries)
    }
}

fn fingerprint(key: &Cbor) -> Vec<u8> {
    let mut out = Vec::new();
    // La clave ya se decodifico con el limite de profundidad, asi que no
    // puede fallar por anidamiento.
    let _ = encode_into(&mut out, key, 0, usize::MAX);
    out
}

/// Decodifica exactamente un item de `data`.
pub fn from_slice(data: &[u8]) -> Result<Cbor, CborError> {
    from_slice_with_depth(data, DEFAULT_MAX_DEPTH)
}

/// Decodifica exactamente un item con un limite de anidamiento propio.
pub fn from_slice_with_depth(data: &[u8], max_depth: usize) -> Result<Cbor, CborError> {
    let mut decoder = Decoder {
        raw: data,
        pos: 0,
        max_depth,
    };
    let value = decoder.item(0)?;
    if decoder.pos != data.len() {
        return dec_err("trailing bytes after the item");
    }
    Ok(value)
}

// ------------------------------------------------------------ diagnostics

/// Notacion de diagnostico (RFC 8949 seccion 8): `{"a": 1, "b": h'0102'}`.
impl fmt::Display for Cbor {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Cbor::Null => f.write_str("null"),
            Cbor::Bool(b) => write!(f, "{b}"),
            Cbor::Int(i) => write!(f, "{i}"),
            Cbor::Float(v) => {
                if v.is_nan() {
                    f.write_str("NaN")
                } else if v.is_infinite() {
                    f.write_str(if *v > 0.0 { "Infinity" } else { "-Infinity" })
                } else {
                    f.write_str(&Json::Float(*v).dump())
                }
            }
            Cbor::Bytes(b) => write!(f, "h'{}'", crate::crypto::hex(b)),
            Cbor::Text(s) => f.write_str(&Json::Str(s.clone()).dump()),
            Cbor::Array(items) => {
                f.write_str("[")?;
                for (i, item) in items.iter().enumerate() {
                    if i > 0 {
                        f.write_str(", ")?;
                    }
                    write!(f, "{item}")?;
                }
                f.write_str("]")
            }
            Cbor::Map(entries) => {
                f.write_str("{")?;
                for (i, (k, v)) in entries.iter().enumerate() {
                    if i > 0 {
                        f.write_str(", ")?;
                    }
                    write!(f, "{k}: {v}")?;
                }
                f.write_str("}")
            }
            Cbor::Tag(tag, value) => write!(f, "{tag}({value})"),
            Cbor::Simple(v) => write!(f, "simple({v})"),
        }
    }
}

// ------------------------------------------------------------ conversions

impl From<bool> for Cbor {
    fn from(v: bool) -> Cbor {
        Cbor::Bool(v)
    }
}

macro_rules! cbor_from_int {
    ($($t:ty),*) => {$(
        impl From<$t> for Cbor {
            fn from(v: $t) -> Cbor {
                Cbor::Int(v as i128)
            }
        }
    )*};
}
cbor_from_int!(i8, i16, i32, i64, i128, u16, u32, u64, usize, isize);

impl From<u8> for Cbor {
    fn from(v: u8) -> Cbor {
        Cbor::Int(v as i128)
    }
}

impl From<f64> for Cbor {
    fn from(v: f64) -> Cbor {
        Cbor::Float(v)
    }
}

impl From<f32> for Cbor {
    fn from(v: f32) -> Cbor {
        Cbor::Float(v as f64)
    }
}

impl From<&str> for Cbor {
    fn from(v: &str) -> Cbor {
        Cbor::Text(v.to_string())
    }
}

impl From<String> for Cbor {
    fn from(v: String) -> Cbor {
        Cbor::Text(v)
    }
}

impl From<&String> for Cbor {
    fn from(v: &String) -> Cbor {
        Cbor::Text(v.clone())
    }
}

impl From<&[u8]> for Cbor {
    fn from(v: &[u8]) -> Cbor {
        Cbor::Bytes(v.to_vec())
    }
}

impl<T: Into<Cbor>> From<Vec<T>> for Cbor {
    fn from(v: Vec<T>) -> Cbor {
        Cbor::Array(v.into_iter().map(Into::into).collect())
    }
}

impl<T: Into<Cbor>> From<Option<T>> for Cbor {
    fn from(v: Option<T>) -> Cbor {
        v.map_or(Cbor::Null, Into::into)
    }
}

impl From<Json> for Cbor {
    fn from(v: Json) -> Cbor {
        match v {
            Json::Null => Cbor::Null,
            Json::Bool(b) => Cbor::Bool(b),
            Json::Int(i) => Cbor::Int(i as i128),
            Json::Float(f) => Cbor::Float(f),
            Json::Str(s) => Cbor::Text(s),
            Json::Array(items) => Cbor::Array(items.into_iter().map(Cbor::from).collect()),
            Json::Object(entries) => Cbor::Map(
                entries
                    .into_iter()
                    .map(|(k, v)| (Cbor::Text(k), Cbor::from(v)))
                    .collect(),
            ),
        }
    }
}

impl From<&Json> for Cbor {
    fn from(v: &Json) -> Cbor {
        Cbor::from(v.clone())
    }
}

/// Construye un `Cbor::Map` con claves y valores convertibles.
///
/// ```
/// use wsbuilder::cbor_map;
/// let user = cbor_map! { "id" => 7, "tags" => vec!["a", "b"] };
/// assert_eq!(user.get("id").and_then(|v| v.as_i64()), Some(7));
/// ```
#[macro_export]
macro_rules! cbor_map {
    () => { $crate::cbor::Cbor::map() };
    ($($key:expr => $value:expr),+ $(,)?) => {{
        let mut map = $crate::cbor::Cbor::map();
        $( map.insert($key, $value); )+
        map
    }};
}

/// Construye un `Cbor::Array`.
#[macro_export]
macro_rules! cbor_array {
    () => { $crate::cbor::Cbor::array() };
    ($($value:expr),+ $(,)?) => {
        $crate::cbor::Cbor::Array(vec![$($crate::cbor::Cbor::from($value)),+])
    };
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::crypto::hex;

    fn unhex(s: &str) -> Vec<u8> {
        (0..s.len())
            .step_by(2)
            .map(|i| u8::from_str_radix(&s[i..i + 2], 16).unwrap())
            .collect()
    }

    fn vectors() -> Vec<(Cbor, &'static str)> {
        let range: Vec<Cbor> = (1..26).map(Cbor::from).collect();
        vec![
            (0.into(), "00"),
            (1.into(), "01"),
            (10.into(), "0a"),
            (23.into(), "17"),
            (24.into(), "1818"),
            (25.into(), "1819"),
            (100.into(), "1864"),
            (1000.into(), "1903e8"),
            (1000000.into(), "1a000f4240"),
            (1000000000000i64.into(), "1b000000e8d4a51000"),
            (u64::MAX.into(), "1bffffffffffffffff"),
            (Cbor::Int(1i128 << 64), "c249010000000000000000"),
            (Cbor::Int(-(1i128 << 64)), "3bffffffffffffffff"),
            (Cbor::Int(-(1i128 << 64) - 1), "c349010000000000000000"),
            ((-1).into(), "20"),
            ((-10).into(), "29"),
            ((-100).into(), "3863"),
            ((-1000).into(), "3903e7"),
            (0.0.into(), "f90000"),
            ((-0.0).into(), "f98000"),
            (1.0.into(), "f93c00"),
            (1.1.into(), "fb3ff199999999999a"),
            (1.5.into(), "f93e00"),
            (65504.0.into(), "f97bff"),
            (100000.0.into(), "fa47c35000"),
            (3.4028234663852886e38.into(), "fa7f7fffff"),
            (1.0e300.into(), "fb7e37e43c8800759c"),
            (5.960464477539063e-8.into(), "f90001"),
            (0.00006103515625.into(), "f90400"),
            ((-4.0).into(), "f9c400"),
            ((-4.1).into(), "fbc010666666666666"),
            (f64::INFINITY.into(), "f97c00"),
            (f64::NEG_INFINITY.into(), "f9fc00"),
            (false.into(), "f4"),
            (true.into(), "f5"),
            (Cbor::Null, "f6"),
            (Cbor::bytes(vec![]), "40"),
            (Cbor::bytes(vec![1, 2, 3, 4]), "4401020304"),
            ("".into(), "60"),
            ("a".into(), "6161"),
            ("IETF".into(), "6449455446"),
            ("\"\\".into(), "62225c"),
            ("ü".into(), "62c3bc"),
            ("水".into(), "63e6b0b4"),
            ("\u{10151}".into(), "64f0908591"),
            (Cbor::array(), "80"),
            (crate::cbor_array![1, 2, 3], "83010203"),
            (
                crate::cbor_array![1, crate::cbor_array![2, 3], crate::cbor_array![4, 5]],
                "8301820203820405",
            ),
            (
                Cbor::Array(range),
                "98190102030405060708090a0b0c0d0e0f101112131415161718181819",
            ),
            (Cbor::map(), "a0"),
            (crate::cbor_map! { 1 => 2, 3 => 4 }, "a201020304"),
            (
                crate::cbor_map! { "a" => 1, "b" => crate::cbor_array![2, 3] },
                "a26161016162820203",
            ),
            (
                crate::cbor_array!["a", crate::cbor_map! { "b" => "c" }],
                "826161a161626163",
            ),
        ]
    }

    #[test]
    fn rfc_vectors_encode_and_decode() {
        for (value, expected) in vectors() {
            assert_eq!(hex(&to_vec(&value).unwrap()), expected, "encoding {value}");
            assert_eq!(from_slice(&unhex(expected)).unwrap(), value, "decoding {expected}");
        }
        let neg_zero = from_slice(&unhex("f98000")).unwrap().as_f64().unwrap();
        assert!(neg_zero == 0.0 && neg_zero.is_sign_negative());
        assert_eq!(hex(&to_vec(&f64::NAN.into()).unwrap()), "f97e00");
        assert!(from_slice(&unhex("f97e00")).unwrap().as_f64().unwrap().is_nan());
        assert!(from_slice(&unhex("fb7ff8000000000000"))
            .unwrap()
            .as_f64()
            .unwrap()
            .is_nan());
    }

    #[test]
    fn indefinite_lengths_tags_and_simple_values() {
        let d = |s: &str| from_slice(&unhex(s)).unwrap();
        assert_eq!(d("5f42010243030405ff"), Cbor::bytes(vec![1, 2, 3, 4, 5]));
        assert_eq!(d("7f657374726561646d696e67ff"), "streaming".into());
        assert_eq!(d("9fff"), Cbor::array());
        assert_eq!(
            d("9f018202039f0405ffff"),
            crate::cbor_array![1, crate::cbor_array![2, 3], crate::cbor_array![4, 5]]
        );
        assert_eq!(
            d("bf61610161629f0203ffff"),
            crate::cbor_map! { "a" => 1, "b" => crate::cbor_array![2, 3] }
        );
        assert_eq!(
            d("bf6346756ef563416d7421ff"),
            crate::cbor_map! { "Fun" => true, "Amt" => -2 }
        );
        assert_eq!(d("c11a514b67b0"), Cbor::tag(1, 1363896240));
        assert_eq!(d("d74401020304"), Cbor::tag(23, Cbor::bytes(vec![1, 2, 3, 4])));
        assert_eq!(d("f0"), Cbor::Simple(16));
        assert_eq!(d("f8ff"), Cbor::Simple(255));
        assert_eq!(d("f7"), Cbor::Null);
        assert_eq!(hex(&to_vec(&Cbor::tag(1, 1363896240)).unwrap()), "c11a514b67b0");
        assert_eq!(hex(&to_vec(&Cbor::simple(255)).unwrap()), "f8ff");
        assert_eq!(hex(&to_vec(&Cbor::simple(16)).unwrap()), "f0");
        assert_eq!(
            d("a1820102f5"),
            Cbor::Map(vec![(crate::cbor_array![1, 2], Cbor::Bool(true))])
        );
        // Claves repetidas: gana la ultima y conserva la posicion de la primera.
        assert_eq!(d("a2616101616102"), crate::cbor_map! { "a" => 2 });
        // Un bignum que no cabe en 128 bits queda como tag.
        let huge_hex = format!("c25101{}", "00".repeat(16));
        let huge = d(&huge_hex);
        assert!(matches!(huge, Cbor::Tag(2, _)));
        assert_eq!(hex(&to_vec(&huge).unwrap()), huge_hex);
    }

    #[test]
    fn typical_payload_round_trips_and_is_compact() {
        let payload = crate::cbor_map! {
            "user" => crate::cbor_map! { "id" => 42, "name" => "Ada Lovelace", "admin" => false, "score" => 97.25 },
            "tags" => vec!["math", "engines", "ñandú"],
            "avatar" => Cbor::bytes((0..=255u8).collect::<Vec<u8>>()),
            "nothing" => Cbor::Null,
            "big" => Cbor::Int(1i128 << 70),
            "negative_big" => Cbor::Int(-(1i128 << 70)),
        };
        assert_eq!(from_slice(&to_vec(&payload).unwrap()).unwrap(), payload);

        let mut items = Cbor::array();
        for i in 0..100 {
            items.push(crate::cbor_map! {
                "id" => i, "name" => format!("item-{i}"), "price" => i as f64 * 1.25, "stock" => i % 7 == 0
            });
        }
        let payload = crate::cbor_map! { "items" => items };
        let as_json = payload.to_json().unwrap().dump();
        assert!((to_vec(&payload).unwrap().len() as f64) < as_json.len() as f64 * 0.8);
        let blob: Vec<u8> = (0..4096).map(|i| i as u8).collect();
        assert_eq!(to_vec(&Cbor::bytes(blob.clone())).unwrap().len(), blob.len() + 3);

        let text = "x".repeat(70000);
        let many: Vec<Cbor> = (0..300).map(Cbor::from).collect();
        let mut mapping = Cbor::map();
        for i in 0..300 {
            mapping.insert(i.to_string(), i);
        }
        for value in [
            Cbor::from(text),
            Cbor::Array(many),
            mapping,
            Cbor::bytes(vec![b'y'; 70000]),
        ] {
            assert_eq!(from_slice(&to_vec(&value).unwrap()).unwrap(), value);
        }
    }

    #[test]
    fn hostile_input_is_refused() {
        let refused = |s: &str| assert!(from_slice(&unhex(s)).is_err(), "{s} should be refused");
        for s in [
            "", "18", "19", "1a0000", "1b00", "62", "6261", "82", "8201", "a1", "a101", "c1", "fb00",
        ] {
            refused(s);
        }
        refused("0000");
        refused("9bffffffffffffffff");
        refused("bbffffffffffffffff");
        refused("5bffffffffffffffff");
        refused(&"81".repeat(300));
        refused(&"9f".repeat(300));
        refused(&format!("{}00", "c1".repeat(300)));
        let nested = from_slice_with_depth(&unhex(&format!("{}00", "81".repeat(10))), 10).unwrap();
        assert_eq!(to_vec(&nested).unwrap().len(), 11);
        assert!(from_slice_with_depth(&unhex(&format!("{}00", "81".repeat(11))), 10).is_err());
        refused("62c328");
        for s in ["1c", "1f", "ff", "f81f", "fc", "5f01ff", "7f4100ff", "5f5f4100ffff"] {
            refused(s);
        }
        for s in ["9f01", "bf6161", "5f4101", "7f6161"] {
            refused(s);
        }
        refused("a1a00000");
        refused("c201");
    }

    #[test]
    fn encoding_limits_and_json_bridge() {
        let mut value = Cbor::array();
        for _ in 0..300 {
            value = Cbor::Array(vec![value]);
        }
        assert!(to_vec(&value).is_err());
        let bytes = to_vec_with_depth(&value, 400).unwrap();
        assert_eq!(from_slice_with_depth(&bytes, 400).unwrap(), value);

        let json = Json::parse(r#"{"a":[1,2.5,"x",null,true],"b":{"c":-3}}"#).unwrap();
        let cbor = Cbor::from(&json);
        assert_eq!(cbor.to_json().unwrap(), json);
        assert!(Cbor::bytes(vec![1]).to_json().is_err());
        assert!(Cbor::Float(f64::NAN).to_json().is_err());
        assert!(Cbor::Int(1i128 << 70).to_json().is_err());
        assert_eq!(
            crate::cbor_map! { 1 => true }.to_json().unwrap().dump(),
            r#"{"1":true}"#
        );
        assert_eq!(
            format!(
                "{}",
                crate::cbor_map! { "a" => Cbor::bytes(vec![1, 2]), "t" => Cbor::tag(1, 5) }
            ),
            r#"{"a": h'0102', "t": 1(5)}"#
        );
    }
}
