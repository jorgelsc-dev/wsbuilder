//! HPACK (RFC 7541): compresion de cabeceras de HTTP/2.
//!
//! - Enteros con prefijo de N bits (con tope de continuacion anti-overflow).
//! - Cadenas literales con Huffman opcional; el decodificador rechaza EOS
//!   dentro de la cadena y rellenos de mas de 7 bits o que no sean prefijo
//!   de EOS.
//! - Tabla dinamica que ambos extremos mantienen en paralelo: cualquier
//!   desacuerdo es un error de conexion (`HpackError`).
//! - `max_list_size` acota la lista decodificada sin dejar de decodificar el
//!   bloque entero (la tabla sigue sincronizada): `HeaderListTooLarge`.
//! - `authorization`, `cookie`, `set-cookie` y `proxy-authorization` nunca se
//!   indexan (RFC 7541 7.1).
//!
//! Los nombres y valores decodificados se devuelven como `String` en
//! ISO-8859-1 (cada octeto es un caracter), igual que el parser HTTP/1.

use std::collections::VecDeque;
use std::fmt;
use std::sync::OnceLock;

/// Tabla estatica (RFC 7541 apendice A); el indice 0 no se usa.
pub const STATIC_TABLE: [(&str, &str); 62] = [
    ("", ""),
    (":authority", ""),
    (":method", "GET"),
    (":method", "POST"),
    (":path", "/"),
    (":path", "/index.html"),
    (":scheme", "http"),
    (":scheme", "https"),
    (":status", "200"),
    (":status", "204"),
    (":status", "206"),
    (":status", "304"),
    (":status", "400"),
    (":status", "404"),
    (":status", "500"),
    ("accept-charset", ""),
    ("accept-encoding", "gzip, deflate"),
    ("accept-language", ""),
    ("accept-ranges", ""),
    ("accept", ""),
    ("access-control-allow-origin", ""),
    ("age", ""),
    ("allow", ""),
    ("authorization", ""),
    ("cache-control", ""),
    ("content-disposition", ""),
    ("content-encoding", ""),
    ("content-language", ""),
    ("content-length", ""),
    ("content-location", ""),
    ("content-range", ""),
    ("content-type", ""),
    ("cookie", ""),
    ("date", ""),
    ("etag", ""),
    ("expect", ""),
    ("expires", ""),
    ("from", ""),
    ("host", ""),
    ("if-match", ""),
    ("if-modified-since", ""),
    ("if-none-match", ""),
    ("if-range", ""),
    ("if-unmodified-since", ""),
    ("last-modified", ""),
    ("link", ""),
    ("location", ""),
    ("max-forwards", ""),
    ("proxy-authenticate", ""),
    ("proxy-authorization", ""),
    ("range", ""),
    ("referer", ""),
    ("refresh", ""),
    ("retry-after", ""),
    ("server", ""),
    ("set-cookie", ""),
    ("strict-transport-security", ""),
    ("transfer-encoding", ""),
    ("user-agent", ""),
    ("vary", ""),
    ("via", ""),
    ("www-authenticate", ""),
];

/// Codigos Huffman (RFC 7541 apendice B): `(codigo, bits)` por simbolo 0..=256.
const HUFFMAN_CODES: [(u32, u8); 257] = [
    (0x1ff8, 13),
    (0x7fffd8, 23),
    (0xfffffe2, 28),
    (0xfffffe3, 28),
    (0xfffffe4, 28),
    (0xfffffe5, 28),
    (0xfffffe6, 28),
    (0xfffffe7, 28),
    (0xfffffe8, 28),
    (0xffffea, 24),
    (0x3ffffffc, 30),
    (0xfffffe9, 28),
    (0xfffffea, 28),
    (0x3ffffffd, 30),
    (0xfffffeb, 28),
    (0xfffffec, 28),
    (0xfffffed, 28),
    (0xfffffee, 28),
    (0xfffffef, 28),
    (0xffffff0, 28),
    (0xffffff1, 28),
    (0xffffff2, 28),
    (0x3ffffffe, 30),
    (0xffffff3, 28),
    (0xffffff4, 28),
    (0xffffff5, 28),
    (0xffffff6, 28),
    (0xffffff7, 28),
    (0xffffff8, 28),
    (0xffffff9, 28),
    (0xffffffa, 28),
    (0xffffffb, 28),
    (0x14, 6),
    (0x3f8, 10),
    (0x3f9, 10),
    (0xffa, 12),
    (0x1ff9, 13),
    (0x15, 6),
    (0xf8, 8),
    (0x7fa, 11),
    (0x3fa, 10),
    (0x3fb, 10),
    (0xf9, 8),
    (0x7fb, 11),
    (0xfa, 8),
    (0x16, 6),
    (0x17, 6),
    (0x18, 6),
    (0x0, 5),
    (0x1, 5),
    (0x2, 5),
    (0x19, 6),
    (0x1a, 6),
    (0x1b, 6),
    (0x1c, 6),
    (0x1d, 6),
    (0x1e, 6),
    (0x1f, 6),
    (0x5c, 7),
    (0xfb, 8),
    (0x7ffc, 15),
    (0x20, 6),
    (0xffb, 12),
    (0x3fc, 10),
    (0x1ffa, 13),
    (0x21, 6),
    (0x5d, 7),
    (0x5e, 7),
    (0x5f, 7),
    (0x60, 7),
    (0x61, 7),
    (0x62, 7),
    (0x63, 7),
    (0x64, 7),
    (0x65, 7),
    (0x66, 7),
    (0x67, 7),
    (0x68, 7),
    (0x69, 7),
    (0x6a, 7),
    (0x6b, 7),
    (0x6c, 7),
    (0x6d, 7),
    (0x6e, 7),
    (0x6f, 7),
    (0x70, 7),
    (0x71, 7),
    (0x72, 7),
    (0xfc, 8),
    (0x73, 7),
    (0xfd, 8),
    (0x1ffb, 13),
    (0x7fff0, 19),
    (0x1ffc, 13),
    (0x3ffc, 14),
    (0x22, 6),
    (0x7ffd, 15),
    (0x3, 5),
    (0x23, 6),
    (0x4, 5),
    (0x24, 6),
    (0x5, 5),
    (0x25, 6),
    (0x26, 6),
    (0x27, 6),
    (0x6, 5),
    (0x74, 7),
    (0x75, 7),
    (0x28, 6),
    (0x29, 6),
    (0x2a, 6),
    (0x7, 5),
    (0x2b, 6),
    (0x76, 7),
    (0x2c, 6),
    (0x8, 5),
    (0x9, 5),
    (0x2d, 6),
    (0x77, 7),
    (0x78, 7),
    (0x79, 7),
    (0x7a, 7),
    (0x7b, 7),
    (0x7ffe, 15),
    (0x7fc, 11),
    (0x3ffd, 14),
    (0x1ffd, 13),
    (0xffffffc, 28),
    (0xfffe6, 20),
    (0x3fffd2, 22),
    (0xfffe7, 20),
    (0xfffe8, 20),
    (0x3fffd3, 22),
    (0x3fffd4, 22),
    (0x3fffd5, 22),
    (0x7fffd9, 23),
    (0x3fffd6, 22),
    (0x7fffda, 23),
    (0x7fffdb, 23),
    (0x7fffdc, 23),
    (0x7fffdd, 23),
    (0x7fffde, 23),
    (0xffffeb, 24),
    (0x7fffdf, 23),
    (0xffffec, 24),
    (0xffffed, 24),
    (0x3fffd7, 22),
    (0x7fffe0, 23),
    (0xffffee, 24),
    (0x7fffe1, 23),
    (0x7fffe2, 23),
    (0x7fffe3, 23),
    (0x7fffe4, 23),
    (0x1fffdc, 21),
    (0x3fffd8, 22),
    (0x7fffe5, 23),
    (0x3fffd9, 22),
    (0x7fffe6, 23),
    (0x7fffe7, 23),
    (0xffffef, 24),
    (0x3fffda, 22),
    (0x1fffdd, 21),
    (0xfffe9, 20),
    (0x3fffdb, 22),
    (0x3fffdc, 22),
    (0x7fffe8, 23),
    (0x7fffe9, 23),
    (0x1fffde, 21),
    (0x7fffea, 23),
    (0x3fffdd, 22),
    (0x3fffde, 22),
    (0xfffff0, 24),
    (0x1fffdf, 21),
    (0x3fffdf, 22),
    (0x7fffeb, 23),
    (0x7fffec, 23),
    (0x1fffe0, 21),
    (0x1fffe1, 21),
    (0x3fffe0, 22),
    (0x1fffe2, 21),
    (0x7fffed, 23),
    (0x3fffe1, 22),
    (0x7fffee, 23),
    (0x7fffef, 23),
    (0xfffea, 20),
    (0x3fffe2, 22),
    (0x3fffe3, 22),
    (0x3fffe4, 22),
    (0x7ffff0, 23),
    (0x3fffe5, 22),
    (0x3fffe6, 22),
    (0x7ffff1, 23),
    (0x3ffffe0, 26),
    (0x3ffffe1, 26),
    (0xfffeb, 20),
    (0x7fff1, 19),
    (0x3fffe7, 22),
    (0x7ffff2, 23),
    (0x3fffe8, 22),
    (0x1ffffec, 25),
    (0x3ffffe2, 26),
    (0x3ffffe3, 26),
    (0x3ffffe4, 26),
    (0x7ffffde, 27),
    (0x7ffffdf, 27),
    (0x3ffffe5, 26),
    (0xfffff1, 24),
    (0x1ffffed, 25),
    (0x7fff2, 19),
    (0x1fffe3, 21),
    (0x3ffffe6, 26),
    (0x7ffffe0, 27),
    (0x7ffffe1, 27),
    (0x3ffffe7, 26),
    (0x7ffffe2, 27),
    (0xfffff2, 24),
    (0x1fffe4, 21),
    (0x1fffe5, 21),
    (0x3ffffe8, 26),
    (0x3ffffe9, 26),
    (0xffffffd, 28),
    (0x7ffffe3, 27),
    (0x7ffffe4, 27),
    (0x7ffffe5, 27),
    (0xfffec, 20),
    (0xfffff3, 24),
    (0xfffed, 20),
    (0x1fffe6, 21),
    (0x3fffe9, 22),
    (0x1fffe7, 21),
    (0x1fffe8, 21),
    (0x7ffff3, 23),
    (0x3fffea, 22),
    (0x3fffeb, 22),
    (0x1ffffee, 25),
    (0x1ffffef, 25),
    (0xfffff4, 24),
    (0xfffff5, 24),
    (0x3ffffea, 26),
    (0x7ffff4, 23),
    (0x3ffffeb, 26),
    (0x7ffffe6, 27),
    (0x3ffffec, 26),
    (0x3ffffed, 26),
    (0x7ffffe7, 27),
    (0x7ffffe8, 27),
    (0x7ffffe9, 27),
    (0x7ffffea, 27),
    (0x7ffffeb, 27),
    (0xffffffe, 28),
    (0x7ffffec, 27),
    (0x7ffffed, 27),
    (0x7ffffee, 27),
    (0x7ffffef, 27),
    (0x7fffff0, 27),
    (0x3ffffee, 26),
    (0x3fffffff, 30),
];

/// Entradas de la tabla estatica (sin el indice 0).
pub const STATIC_TABLE_SIZE: usize = 61;
pub const EOS_SYMBOL: usize = 256;
pub const DEFAULT_DYNAMIC_TABLE_SIZE: usize = 4096;
/// Cada entrada dinamica cuesta sus octetos mas 32 (RFC 7541 4.1).
pub const ENTRY_OVERHEAD: usize = 32;
/// Cabeceras que un proxy no debe poner en una tabla compartida.
pub const NEVER_INDEXED: &[&str] = &["authorization", "cookie", "set-cookie", "proxy-authorization"];

/// Errores de decodificacion. Siempre son errores de conexion.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum HpackError {
    /// Bloque imposible de decodificar (`HPACKError`).
    Invalid(String),
    /// Lista de cabeceras por encima del limite (`HeaderListTooLarge`); el
    /// bloque se decodifico entero, la tabla sigue en sincronia.
    HeaderListTooLarge(String),
}

impl fmt::Display for HpackError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            HpackError::Invalid(m) | HpackError::HeaderListTooLarge(m) => f.write_str(m),
        }
    }
}

impl std::error::Error for HpackError {}

fn invalid<T>(message: impl Into<String>) -> Result<T, HpackError> {
    Err(HpackError::Invalid(message.into()))
}

// ------------------------------------------------------------------- Huffman

/// Arbol de decodificacion: nodos con dos hijos; `>= 0` es otro nodo,
/// `< 0` es `-(simbolo + 1)`, `i32::MIN` es un hueco.
fn huffman_tree() -> &'static Vec<[i32; 2]> {
    static TREE: OnceLock<Vec<[i32; 2]>> = OnceLock::new();
    TREE.get_or_init(|| {
        let mut nodes: Vec<[i32; 2]> = vec![[i32::MIN, i32::MIN]];
        for (symbol, &(code, length)) in HUFFMAN_CODES.iter().enumerate() {
            let mut node = 0usize;
            for shift in (0..length).rev() {
                let bit = ((code >> shift) & 1) as usize;
                if shift == 0 {
                    nodes[node][bit] = -(symbol as i32 + 1);
                } else {
                    if nodes[node][bit] == i32::MIN {
                        nodes.push([i32::MIN, i32::MIN]);
                        nodes[node][bit] = (nodes.len() - 1) as i32;
                    }
                    node = nodes[node][bit] as usize;
                }
            }
        }
        nodes
    })
}

/// Codifica con Huffman, rellenando la cola con bits de EOS.
pub fn huffman_encode(data: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(data.len());
    let (mut bits, mut length) = (0u64, 0u32);
    for &byte in data {
        let (code, code_length) = HUFFMAN_CODES[byte as usize];
        bits = (bits << code_length) | code as u64;
        length += code_length as u32;
        while length >= 8 {
            length -= 8;
            out.push((bits >> length) as u8);
        }
        bits &= (1u64 << length) - 1;
    }
    if length > 0 {
        let pad = 8 - length;
        out.push(((bits << pad) | ((1 << pad) - 1)) as u8);
    }
    out
}

/// Longitud que tendria `data` codificado con Huffman.
pub fn huffman_encoded_len(data: &[u8]) -> usize {
    let bits: usize = data.iter().map(|&b| HUFFMAN_CODES[b as usize].1 as usize).sum();
    bits.div_ceil(8)
}

/// Decodifica Huffman rechazando los rellenos que prohibe RFC 7541.
pub fn huffman_decode(data: &[u8]) -> Result<Vec<u8>, HpackError> {
    let tree = huffman_tree();
    let mut out = Vec::with_capacity(data.len() * 8 / 5);
    let mut node = 0usize;
    // Bits leidos desde el ultimo simbolo y si todos fueron unos.
    let (mut pending, mut all_ones) = (0u32, true);
    for &byte in data {
        for shift in (0..8).rev() {
            let bit = ((byte >> shift) & 1) as usize;
            let next = tree[node][bit];
            if next == i32::MIN {
                return invalid("invalid Huffman code");
            }
            if next < 0 {
                let symbol = (-next - 1) as usize;
                if symbol == EOS_SYMBOL {
                    return invalid("EOS must not appear in a Huffman string");
                }
                out.push(symbol as u8);
                node = 0;
                pending = 0;
                all_ones = true;
            } else {
                node = next as usize;
                pending += 1;
                all_ones &= bit == 1;
            }
        }
    }
    if pending > 7 {
        return invalid("Huffman padding longer than 7 bits");
    }
    if !all_ones {
        return invalid("Huffman padding is not the EOS prefix");
    }
    Ok(out)
}

// ------------------------------------------------------------------ primitivas

/// Entero con prefijo de `prefix_bits` bits (RFC 7541 5.1).
pub fn encode_integer(mut value: usize, prefix_bits: u8, out: &mut Vec<u8>, first_byte_flags: u8) {
    let limit = (1usize << prefix_bits) - 1;
    if value < limit {
        out.push(first_byte_flags | value as u8);
        return;
    }
    out.push(first_byte_flags | limit as u8);
    value -= limit;
    while value >= 128 {
        out.push((value % 128) as u8 | 0x80);
        value /= 128;
    }
    out.push(value as u8);
}

/// `(valor, siguiente offset)`.
pub fn decode_integer(data: &[u8], mut offset: usize, prefix_bits: u8) -> Result<(usize, usize), HpackError> {
    let Some(&first) = data.get(offset) else {
        return invalid("truncated integer");
    };
    let limit = (1usize << prefix_bits) - 1;
    let mut value = first as usize & limit;
    offset += 1;
    if value < limit {
        return Ok((value, offset));
    }
    let mut shift = 0u32;
    loop {
        let Some(&byte) = data.get(offset) else {
            return invalid("truncated integer continuation");
        };
        offset += 1;
        value += ((byte & 0x7F) as usize) << shift;
        shift += 7;
        if byte & 0x80 == 0 {
            break;
        }
        if shift > 28 {
            // Una continuacion mas larga solo puede buscar un overflow.
            return invalid("integer continuation too long");
        }
    }
    Ok((value, offset))
}

/// Cadena literal (Huffman solo si acorta).
pub fn encode_string(raw: &[u8], huffman: bool, out: &mut Vec<u8>) {
    if huffman && huffman_encoded_len(raw) < raw.len() {
        let coded = huffman_encode(raw);
        encode_integer(coded.len(), 7, out, 0x80);
        out.extend_from_slice(&coded);
    } else {
        encode_integer(raw.len(), 7, out, 0);
        out.extend_from_slice(raw);
    }
}

/// `(octetos, siguiente offset)`.
pub fn decode_string(data: &[u8], offset: usize) -> Result<(Vec<u8>, usize), HpackError> {
    let Some(&first) = data.get(offset) else {
        return invalid("truncated string");
    };
    let (length, start) = decode_integer(data, offset, 7)?;
    let end = start.checked_add(length).filter(|&e| e <= data.len());
    let Some(end) = end else {
        return invalid("string longer than the header block");
    };
    let raw = &data[start..end];
    let raw = if first & 0x80 != 0 {
        huffman_decode(raw)?
    } else {
        raw.to_vec()
    };
    Ok((raw, end))
}

/// Octetos como texto ISO-8859-1 (sin perdida).
pub fn latin1(raw: &[u8]) -> String {
    raw.iter().map(|&b| b as char).collect()
}

// ------------------------------------------------------------- tabla dinamica

/// La mitad de la tabla que ambos extremos modifican en paralelo.
#[derive(Debug, Clone)]
pub struct DynamicTable {
    entries: VecDeque<(Vec<u8>, Vec<u8>)>,
    size: usize,
    max_size: usize,
}

impl DynamicTable {
    pub fn new(max_size: usize) -> DynamicTable {
        DynamicTable {
            entries: VecDeque::new(),
            size: 0,
            max_size,
        }
    }

    pub fn len(&self) -> usize {
        self.entries.len()
    }

    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    pub fn size(&self) -> usize {
        self.size
    }

    pub fn max_size(&self) -> usize {
        self.max_size
    }

    pub fn entry_size(name: &[u8], value: &[u8]) -> usize {
        name.len() + value.len() + ENTRY_OVERHEAD
    }

    pub fn set_max_size(&mut self, value: usize) {
        self.max_size = value;
        self.evict();
    }

    fn evict(&mut self) {
        while self.size > self.max_size {
            match self.entries.pop_back() {
                Some((n, v)) => self.size -= Self::entry_size(&n, &v),
                None => break,
            }
        }
    }

    /// Inserta al frente; una entrada mayor que la tabla la vacia (RFC 7541 4.4).
    pub fn add(&mut self, name: &[u8], value: &[u8]) -> bool {
        let cost = Self::entry_size(name, value);
        if cost > self.max_size {
            self.entries.clear();
            self.size = 0;
            return false;
        }
        self.entries.push_front((name.to_vec(), value.to_vec()));
        self.size += cost;
        self.evict();
        true
    }

    /// Indice 1-based dentro de la mitad dinamica.
    pub fn get(&self, index: usize) -> Result<(&[u8], &[u8]), HpackError> {
        match index.checked_sub(1).and_then(|i| self.entries.get(i)) {
            Some((n, v)) => Ok((n, v)),
            None => invalid(format!("dynamic table index {index} out of range")),
        }
    }

    /// `(indice, coincidencia exacta)`; indice relativo a la mitad dinamica.
    pub fn find(&self, name: &[u8], value: &[u8]) -> (Option<usize>, bool) {
        let mut name_only = None;
        for (position, (n, v)) in self.entries.iter().enumerate() {
            if n != name {
                continue;
            }
            if v == value {
                return (Some(position + 1), true);
            }
            name_only.get_or_insert(position + 1);
        }
        (name_only, false)
    }

    /// Entradas (mas nueva primero) como texto ISO-8859-1.
    pub fn entries(&self) -> Vec<(String, String)> {
        self.entries.iter().map(|(n, v)| (latin1(n), latin1(v))).collect()
    }
}

fn static_exact(name: &str, value: &str) -> Option<usize> {
    STATIC_TABLE
        .iter()
        .skip(1)
        .position(|(n, v)| *n == name && *v == value)
        .map(|i| i + 1)
}

fn static_by_name(name: &str) -> Option<usize> {
    STATIC_TABLE.iter().skip(1).position(|(n, _)| *n == name).map(|i| i + 1)
}

// ------------------------------------------------------------ decodificador

/// Decodifica bloques manteniendo la tabla al paso del par.
#[derive(Debug, Clone)]
pub struct Decoder {
    pub table: DynamicTable,
    /// Techo al que el par puede subir la tabla (nuestro SETTINGS).
    pub max_allowed_size: usize,
}

impl Default for Decoder {
    fn default() -> Self {
        Decoder::new(DEFAULT_DYNAMIC_TABLE_SIZE)
    }
}

impl Decoder {
    pub fn new(max_size: usize) -> Decoder {
        Decoder {
            table: DynamicTable::new(max_size),
            max_allowed_size: max_size,
        }
    }

    fn lookup(&self, index: usize) -> Result<(Vec<u8>, Vec<u8>), HpackError> {
        if index == 0 {
            return invalid("index 0 is not a header field");
        }
        if index <= STATIC_TABLE_SIZE {
            let (n, v) = STATIC_TABLE[index];
            return Ok((n.as_bytes().to_vec(), v.as_bytes().to_vec()));
        }
        let (n, v) = self.table.get(index - STATIC_TABLE_SIZE)?;
        Ok((n.to_vec(), v.to_vec()))
    }

    /// Decodifica un bloque; `max_list_size` acota el tamano RFC 7541 de la lista.
    pub fn decode(&mut self, data: &[u8], max_list_size: Option<usize>) -> Result<Vec<(String, String)>, HpackError> {
        let mut offset = 0;
        let mut headers = Vec::new();
        let mut saw_field = false;
        let mut list_size = 0usize;
        let mut keep = |name: Vec<u8>, value: Vec<u8>, headers: &mut Vec<(String, String)>| match max_list_size {
            None => headers.push((latin1(&name), latin1(&value))),
            Some(limit) => {
                list_size += DynamicTable::entry_size(&name, &value);
                if list_size <= limit {
                    headers.push((latin1(&name), latin1(&value)));
                }
            }
        };
        while offset < data.len() {
            let byte = data[offset];
            if byte & 0x80 != 0 {
                let (index, next) = decode_integer(data, offset, 7)?;
                offset = next;
                let (n, v) = self.lookup(index)?;
                keep(n, v, &mut headers);
                saw_field = true;
            } else if byte & 0x40 != 0 {
                let (n, v, next) = self.decode_literal(data, offset, 6)?;
                offset = next;
                self.table.add(&n, &v);
                keep(n, v, &mut headers);
                saw_field = true;
            } else if byte & 0x20 != 0 {
                let (size, next) = decode_integer(data, offset, 5)?;
                offset = next;
                if size > self.max_allowed_size {
                    return invalid(format!(
                        "table size update {size} exceeds the agreed {}",
                        self.max_allowed_size
                    ));
                }
                if saw_field {
                    return invalid("table size update must precede header fields");
                }
                self.table.set_max_size(size);
            } else {
                // 0000 sin indexar y 0001 nunca indexado comparten forma.
                let (n, v, next) = self.decode_literal(data, offset, 4)?;
                offset = next;
                keep(n, v, &mut headers);
                saw_field = true;
            }
        }
        if let Some(limit) = max_list_size {
            if list_size > limit {
                return Err(HpackError::HeaderListTooLarge(format!(
                    "header list of {list_size} octets over the {limit} limit"
                )));
            }
        }
        Ok(headers)
    }

    fn decode_literal(&self, data: &[u8], offset: usize, prefix: u8) -> Result<(Vec<u8>, Vec<u8>, usize), HpackError> {
        let (index, offset) = decode_integer(data, offset, prefix)?;
        let (name, offset) = if index > 0 {
            (self.lookup(index)?.0, offset)
        } else {
            decode_string(data, offset)?
        };
        let (value, offset) = decode_string(data, offset)?;
        Ok((name, value, offset))
    }
}

// --------------------------------------------------------------- codificador

/// Codifica bloques indexando lo que merece la pena.
#[derive(Debug, Clone)]
pub struct Encoder {
    pub table: DynamicTable,
    pending_size: Option<usize>,
    pub huffman: bool,
}

impl Default for Encoder {
    fn default() -> Self {
        Encoder::new(DEFAULT_DYNAMIC_TABLE_SIZE)
    }
}

impl Encoder {
    pub fn new(max_size: usize) -> Encoder {
        Encoder {
            table: DynamicTable::new(max_size),
            pending_size: None,
            huffman: true,
        }
    }

    /// Encola un cambio de tamano para el siguiente bloque.
    pub fn set_max_size(&mut self, value: usize) {
        self.pending_size = Some(value);
    }

    /// Codifica `(nombre, valor)`; los nombres se pasan a minusculas.
    pub fn encode<N: AsRef<str>, V: AsRef<str>>(&mut self, headers: &[(N, V)]) -> Vec<u8> {
        let mut out = Vec::new();
        if let Some(size) = self.pending_size.take() {
            self.table.set_max_size(size);
            encode_integer(size, 5, &mut out, 0x20);
        }
        for (name, value) in headers {
            let name = name.as_ref().to_ascii_lowercase();
            self.encode_field(&name, value.as_ref(), &mut out);
        }
        out
    }

    fn encode_field(&mut self, name: &str, value: &str, out: &mut Vec<u8>) {
        if let Some(index) = static_exact(name, value) {
            encode_integer(index, 7, out, 0x80);
            return;
        }
        let (dynamic_index, exact) = self.table.find(name.as_bytes(), value.as_bytes());
        if exact {
            encode_integer(dynamic_index.unwrap_or(0) + STATIC_TABLE_SIZE, 7, out, 0x80);
            return;
        }
        let name_index = static_by_name(name).or(dynamic_index.map(|i| i + STATIC_TABLE_SIZE));
        let (pattern, prefix) = if NEVER_INDEXED.contains(&name) {
            (0x10, 4) // nunca indexado: no entra en la tabla
        } else {
            self.table.add(name.as_bytes(), value.as_bytes());
            (0x40, 6)
        };
        match name_index {
            Some(index) => encode_integer(index, prefix, out, pattern),
            None => {
                encode_integer(0, prefix, out, pattern);
                encode_string(name.as_bytes(), self.huffman, out);
            }
        }
        encode_string(value.as_bytes(), self.huffman, out);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn h(text: &str) -> Vec<u8> {
        crate::dns::hex_decode(text).unwrap()
    }

    fn pairs(list: &[(&str, &str)]) -> Vec<(String, String)> {
        list.iter().map(|(n, v)| (n.to_string(), v.to_string())).collect()
    }

    #[test]
    fn huffman_code_is_complete_and_round_trips() {
        assert_eq!(HUFFMAN_CODES.len(), 257);
        // Kraft: un codigo prefijo completo suma exactamente 1.
        let kraft: f64 = HUFFMAN_CODES.iter().map(|&(_, l)| 2f64.powi(-(l as i32))).sum();
        assert!((kraft - 1.0).abs() < 1e-12);
        assert_eq!(huffman_encode(b"www.example.com"), h("f1e3c2e5f23a6ba0ab90f4ff"));
        assert_eq!(
            huffman_decode(&h("f1e3c2e5f23a6ba0ab90f4ff")).unwrap(),
            b"www.example.com"
        );
        let all: Vec<u8> = (0..=255).collect();
        assert_eq!(huffman_decode(&huffman_encode(&all)).unwrap(), all);
        assert_eq!(huffman_decode(b"").unwrap(), b"");
        assert_eq!(huffman_encoded_len(b"no-cache"), huffman_encode(b"no-cache").len());
        // EOS completo (30 unos) dentro de la cadena.
        assert!(huffman_decode(&[0xff, 0xff, 0xff, 0xff]).is_err());
        // Relleno con un cero: no es prefijo de EOS.
        assert!(huffman_decode(&[0x1e]).is_err()); // '0' (00000) + 110 -> relleno no-unos
    }

    #[test]
    fn integers_and_strings() {
        let mut out = Vec::new();
        encode_integer(1337, 5, &mut out, 0);
        assert_eq!(out, vec![31, 154, 10]);
        assert_eq!(decode_integer(&out, 0, 5).unwrap(), (1337, 3));
        assert!(decode_integer(&[0x1f, 0x80], 0, 5).is_err());
        assert!(decode_integer(&[0x1f, 0xff, 0xff, 0xff, 0xff, 0xff, 0x01], 0, 5).is_err());
        let mut s = Vec::new();
        encode_string(b"custom-key", true, &mut s);
        assert_eq!(decode_string(&s, 0).unwrap().0, b"custom-key");
        let mut raw = Vec::new();
        encode_string(&[0xff; 4], true, &mut raw);
        assert_eq!(raw[0], 4, "Huffman mas largo: se envia crudo");
        assert!(
            matches!(decode_string(&h("0f73686f7274"), 0), Err(HpackError::Invalid(m)) if m.contains("longer than the header block"))
        );
    }

    #[test]
    fn rfc_appendix_c3_c4_c6() {
        let expected = [
            pairs(&[
                (":method", "GET"),
                (":scheme", "http"),
                (":path", "/"),
                (":authority", "www.example.com"),
            ]),
            pairs(&[
                (":method", "GET"),
                (":scheme", "http"),
                (":path", "/"),
                (":authority", "www.example.com"),
                ("cache-control", "no-cache"),
            ]),
            pairs(&[
                (":method", "GET"),
                (":scheme", "https"),
                (":path", "/index.html"),
                (":authority", "www.example.com"),
                ("custom-key", "custom-value"),
            ]),
        ];
        for blocks in [
            [
                "8286 8441 0f77 7777 2e65 7861 6d70 6c65 2e63 6f6d",
                "8286 84be 5808 6e6f 2d63 6163 6865",
                "8287 85bf 400a 6375 7374 6f6d 2d6b 6579 0c63 7573 746f 6d2d 7661 6c75 65",
            ],
            [
                "8286 8441 8cf1 e3c2 e5f2 3a6b a0ab 90f4 ff",
                "8286 84be 5886 a8eb 1064 9cbf",
                "8287 85bf 4088 25a8 49e9 5ba9 7d7f 8925 a849 e95b b8e8 b4bf",
            ],
        ] {
            let mut decoder = Decoder::default();
            for (blob, want) in blocks.iter().zip(&expected) {
                assert_eq!(&decoder.decode(&h(blob), None).unwrap(), want);
            }
            assert_eq!((decoder.table.len(), decoder.table.size()), (3, 164));
        }
        let mut decoder = Decoder::new(256);
        let first = decoder
            .decode(&h("4882 6402 5885 aec3 771a 4b61 96d0 7abe 9410 54d4 44a8 2005 9504 0b81 66e0 82a6 2d1b ff6e 919d 29ad 1718 63c7 8f0b 97c8 e9ae 82ae 43d3"), None)
            .unwrap();
        assert_eq!(first[0], (":status".into(), "302".into()));
        assert_eq!(first[3], ("location".into(), "https://www.example.com".into()));
        assert_eq!(decoder.table.size(), 222);
        let second = decoder.decode(&h("4883 640e ffc1 c0bf"), None).unwrap();
        assert_eq!(second[0].1, "307");
        assert_eq!(decoder.table.len(), 4);
        let third = decoder
            .decode(&h("88c1 6196 d07a be94 1054 d444 a820 0595 040b 8166 e084 a62d 1bff c05a 839b d9ab 77ad 94e7 821d d7f2 e6c7 b335 dfdf cd5b 3960 d5af 2708 7f36 72c1 ab27 0fb5 291f 9587 3160 65c0 03ed 4ee5 b106 3d50 07"), None)
            .unwrap();
        assert_eq!(
            third.last().unwrap().1,
            "foo=ASDJKHQKBZXOQWEOPIUAXQWEOIU; max-age=3600; version=1"
        );
        assert_eq!(decoder.table.len(), 3);
        assert!(decoder.table.size() <= 256);
    }

    #[test]
    fn representations_limits_and_updates() {
        let mut d = Decoder::default();
        assert_eq!(
            d.decode(&h("040c 2f73 616d 706c 652f 7061 7468"), None).unwrap(),
            pairs(&[(":path", "/sample/path")])
        );
        assert_eq!(
            d.decode(&h("1008 7061 7373 776f 7264 0673 6563 7265 74"), None)
                .unwrap(),
            pairs(&[("password", "secret")])
        );
        assert!(d.table.is_empty());
        assert!(
            matches!(Decoder::default().decode(&h("80"), None), Err(HpackError::Invalid(m)) if m.contains("index 0"))
        );
        assert!(
            matches!(Decoder::default().decode(&h("ff00"), None), Err(HpackError::Invalid(m)) if m.contains("out of range"))
        );
        // obs-text: los octetos llegan intactos y la tabla cuenta octetos.
        let literal = [&b"\x40\x03x-a\x04caf"[..], &[0xe9]].concat();
        let mut d = Decoder::default();
        assert_eq!(
            d.decode(&literal, None).unwrap(),
            vec![("x-a".to_string(), "caf\u{e9}".to_string())]
        );
        assert_eq!(d.table.size(), 39);
        assert_eq!(d.decode(&[0xbe], Some(39)).unwrap().len(), 1);
        assert!(matches!(
            d.decode(&[0xbe], Some(38)),
            Err(HpackError::HeaderListTooLarge(_))
        ));
        // Actualizaciones de tamano.
        let mut d = Decoder::new(4096);
        d.decode(&h("3fe11f"), None).unwrap();
        assert_eq!(d.table.max_size(), 4096);
        d.decode(&h("20"), None).unwrap();
        assert_eq!(d.table.max_size(), 0);
        assert!(Decoder::new(256).decode(&h("3fe11f"), None).is_err());
        assert!(
            matches!(Decoder::default().decode(&h("8220"), None), Err(HpackError::Invalid(m)) if m.contains("must precede"))
        );
        // Tabla dinamica.
        let mut t = DynamicTable::new(2 * DynamicTable::entry_size(b"k", b"v"));
        for v in ["1", "2", "3"] {
            t.add(b"k", v.as_bytes());
        }
        assert_eq!(t.entries(), pairs(&[("k", "3"), ("k", "2")]));
        let mut t = DynamicTable::new(60);
        t.add(b"k", b"v");
        assert!(!t.add(b"k", &[b'v'; 100]));
        assert_eq!((t.len(), t.size()), (0, 0));
        let mut t = DynamicTable::new(4096);
        t.add(b"x", b"other");
        t.add(b"x", b"wanted");
        assert_eq!(t.find(b"x", b"wanted"), (Some(1), true));
        assert_eq!(t.find(b"x", b"absent"), (Some(1), false));
    }

    #[test]
    fn encoder_round_trips_and_never_indexes_secrets() {
        let (mut e, mut d) = (Encoder::default(), Decoder::default());
        for headers in [
            pairs(&[
                (":method", "GET"),
                (":scheme", "https"),
                (":path", "/"),
                (":authority", "x.test"),
            ]),
            pairs(&[
                (":method", "POST"),
                (":path", "/api"),
                ("content-type", "application/json"),
            ]),
            pairs(&[(":status", "200"), ("content-length", "42")]),
        ] {
            assert_eq!(d.decode(&e.encode(&headers), None).unwrap(), headers);
        }
        assert_eq!(Encoder::default().encode(&[(":method", "GET")]), vec![0x82]);
        let mut e = Encoder::default();
        let first = e.encode(&[("x-custom", "value")]);
        let second = e.encode(&[("x-custom", "value")]);
        assert!(second.len() < first.len() && second.len() == 1);
        let mut e = Encoder::default();
        e.encode(&[("authorization", "Bearer secret")]);
        assert!(e.table.is_empty());
        let (mut e, mut d) = (Encoder::default(), Decoder::default());
        assert_eq!(
            d.decode(&e.encode(&[("Content-Type", "text/plain")]), None).unwrap(),
            pairs(&[("content-type", "text/plain")])
        );
        let mut e = Encoder::default();
        e.set_max_size(0);
        let block = e.encode(&[("x-a", "1")]);
        assert_eq!(block[0], 0x20);
        assert!(e.table.is_empty());
    }
}
