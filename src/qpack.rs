//! Compresion de campos QPACK para HTTP/3 (RFC 9204).
//!
//! HPACK no sirve tal cual: su tabla dinamica depende de que los bloques
//! lleguen en el orden en que se codificaron, y QUIC entrega cada stream por
//! su cuenta. QPACK mueve las inserciones a un stream propio y ordenado y cada
//! bloque declara que estado de la tabla necesita.
//!
//! Este codificador solo referencia entradas que ya empujo por el stream del
//! codificador, asi que un bloque nunca queda bloqueado, y recurre a literales
//! cuando la tabla no ayuda. Capacidad cero (lo que anuncia el servidor por
//! defecto) desactiva la tabla y sigue siendo totalmente valida.

use std::collections::{HashMap, VecDeque};
use std::sync::OnceLock;

use crate::hpack::{decode_integer, encode_integer, huffman_decode, huffman_encode, huffman_encoded_len, latin1};

/// Tabla estatica (RFC 9204 apendice A), 99 entradas.
pub const STATIC_TABLE: [(&str, &str); 99] = [
    (":authority", ""),
    (":path", "/"),
    ("age", "0"),
    ("content-disposition", ""),
    ("content-length", "0"),
    ("cookie", ""),
    ("date", ""),
    ("etag", ""),
    ("if-modified-since", ""),
    ("if-none-match", ""),
    ("last-modified", ""),
    ("link", ""),
    ("location", ""),
    ("referer", ""),
    ("set-cookie", ""),
    (":method", "CONNECT"),
    (":method", "DELETE"),
    (":method", "GET"),
    (":method", "HEAD"),
    (":method", "OPTIONS"),
    (":method", "POST"),
    (":method", "PUT"),
    (":scheme", "http"),
    (":scheme", "https"),
    (":status", "103"),
    (":status", "200"),
    (":status", "304"),
    (":status", "404"),
    (":status", "503"),
    ("accept", "*/*"),
    ("accept", "application/dns-message"),
    ("accept-encoding", "gzip, deflate, br"),
    ("accept-ranges", "bytes"),
    ("access-control-allow-headers", "cache-control"),
    ("access-control-allow-headers", "content-type"),
    ("access-control-allow-origin", "*"),
    ("cache-control", "max-age=0"),
    ("cache-control", "max-age=2592000"),
    ("cache-control", "max-age=604800"),
    ("cache-control", "no-cache"),
    ("cache-control", "no-store"),
    ("cache-control", "public, max-age=31536000"),
    ("content-encoding", "br"),
    ("content-encoding", "gzip"),
    ("content-type", "application/dns-message"),
    ("content-type", "application/javascript"),
    ("content-type", "application/json"),
    ("content-type", "application/x-www-form-urlencoded"),
    ("content-type", "image/gif"),
    ("content-type", "image/jpeg"),
    ("content-type", "image/png"),
    ("content-type", "text/css"),
    ("content-type", "text/html; charset=utf-8"),
    ("content-type", "text/plain"),
    ("content-type", "text/plain;charset=utf-8"),
    ("range", "bytes=0-"),
    ("strict-transport-security", "max-age=31536000"),
    ("strict-transport-security", "max-age=31536000; includesubdomains"),
    (
        "strict-transport-security",
        "max-age=31536000; includesubdomains; preload",
    ),
    ("vary", "accept-encoding"),
    ("vary", "origin"),
    ("x-content-type-options", "nosniff"),
    ("x-xss-protection", "1; mode=block"),
    (":status", "100"),
    (":status", "204"),
    (":status", "206"),
    (":status", "302"),
    (":status", "400"),
    (":status", "403"),
    (":status", "421"),
    (":status", "425"),
    (":status", "500"),
    ("accept-language", ""),
    ("access-control-allow-credentials", "FALSE"),
    ("access-control-allow-credentials", "TRUE"),
    ("access-control-allow-headers", "*"),
    ("access-control-allow-methods", "get"),
    ("access-control-allow-methods", "get, post, options"),
    ("access-control-allow-methods", "options"),
    ("access-control-expose-headers", "content-length"),
    ("access-control-request-headers", "content-type"),
    ("access-control-request-method", "get"),
    ("access-control-request-method", "post"),
    ("alt-svc", "clear"),
    ("authorization", ""),
    (
        "content-security-policy",
        "script-src 'none'; object-src 'none'; base-uri 'none'",
    ),
    ("early-data", "1"),
    ("expect-ct", ""),
    ("forwarded", ""),
    ("if-range", ""),
    ("origin", ""),
    ("purpose", "prefetch"),
    ("server", ""),
    ("timing-allow-origin", "*"),
    ("upgrade-insecure-requests", "1"),
    ("user-agent", ""),
    ("x-forwarded-for", ""),
    ("x-frame-options", "deny"),
    ("x-frame-options", "sameorigin"),
];

pub const STATIC_TABLE_SIZE: usize = STATIC_TABLE.len();
pub const ENTRY_OVERHEAD: usize = 32;
/// Campos que nunca entran en la tabla dinamica.
pub const NEVER_INDEXED: [&str; 4] = ["authorization", "cookie", "set-cookie", "proxy-authorization"];

pub const INSERT_WITH_NAME_REFERENCE: u8 = 0x80;
pub const INSERT_WITH_LITERAL_NAME: u8 = 0x40;
pub const SET_DYNAMIC_TABLE_CAPACITY: u8 = 0x20;
pub const DUPLICATE: u8 = 0x00;
pub const SECTION_ACKNOWLEDGEMENT: u8 = 0x80;
pub const STREAM_CANCELLATION: u8 = 0x40;
pub const INSERT_COUNT_INCREMENT: u8 = 0x00;

/// Bloque de campos que no se puede decodificar.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct QpackError(pub String);

impl std::fmt::Display for QpackError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for QpackError {}

pub type QpackResult<T> = Result<T, QpackError>;

fn err<T>(m: impl Into<String>) -> QpackResult<T> {
    Err(QpackError(m.into()))
}

fn never_index(name: &str) -> bool {
    NEVER_INDEXED.contains(&name)
}

struct StaticIndex {
    by_name: HashMap<&'static str, usize>,
}

fn static_index() -> &'static StaticIndex {
    static INDEX: OnceLock<StaticIndex> = OnceLock::new();
    INDEX.get_or_init(|| {
        let mut by_name = HashMap::new();
        for (i, (n, _)) in STATIC_TABLE.iter().enumerate() {
            by_name.entry(*n).or_insert(i);
        }
        StaticIndex { by_name }
    })
}

fn static_exact(name: &str, value: &str) -> Option<usize> {
    // Las entradas de un mismo nombre van seguidas desde la primera.
    let first = *static_index().by_name.get(name)?;
    STATIC_TABLE[first..]
        .iter()
        .position(|(n, v)| *n == name && *v == value)
        .map(|p| p + first)
}

fn static_name(name: &str) -> Option<usize> {
    static_index().by_name.get(name).copied()
}

fn static_entry(index: usize) -> QpackResult<(String, String)> {
    match STATIC_TABLE.get(index) {
        Some((n, v)) => Ok((n.to_string(), v.to_string())),
        None => err(format!("static table index {index} out of range")),
    }
}

/// Inserciones que ambos pares reproducen en el mismo orden, direccionadas
/// por indice *absoluto* (contado desde la primera insercion).
#[derive(Debug, Clone, Default)]
pub struct DynamicTable {
    entries: VecDeque<(String, String)>,
    size: usize,
    capacity: usize,
    pub insert_count: usize,
}

impl DynamicTable {
    pub fn new(capacity: usize) -> DynamicTable {
        DynamicTable {
            capacity,
            ..DynamicTable::default()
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

    pub fn capacity(&self) -> usize {
        self.capacity
    }

    pub fn set_capacity(&mut self, capacity: usize) {
        self.capacity = capacity;
        self.evict();
    }

    pub fn entry_size(name: &str, value: &str) -> usize {
        name.len() + value.len() + ENTRY_OVERHEAD
    }

    fn evict(&mut self) {
        while self.size > self.capacity {
            let Some((n, v)) = self.entries.pop_front() else {
                break;
            };
            self.size -= DynamicTable::entry_size(&n, &v);
        }
    }

    /// Inserta; devuelve el indice absoluto o `None` si no cabe.
    pub fn add(&mut self, name: &str, value: &str) -> Option<usize> {
        let cost = DynamicTable::entry_size(name, value);
        if cost > self.capacity {
            return None;
        }
        self.entries.push_back((name.to_string(), value.to_string()));
        self.size += cost;
        self.insert_count += 1;
        self.evict();
        Some(self.insert_count - 1)
    }

    /// Inserciones desalojadas: el primer indice absoluto aun presente.
    pub fn dropped(&self) -> usize {
        self.insert_count - self.entries.len()
    }

    pub fn get(&self, absolute_index: usize) -> QpackResult<(String, String)> {
        absolute_index
            .checked_sub(self.dropped())
            .and_then(|p| self.entries.get(p))
            .cloned()
            .ok_or_else(|| QpackError(format!("dynamic table index {absolute_index} is no longer held")))
    }

    /// Indice absoluto de una coincidencia (la mas reciente) y si fue exacta.
    pub fn find(&self, name: &str, value: &str) -> (Option<usize>, bool) {
        let mut named = None;
        for (position, (n, v)) in self.entries.iter().enumerate().rev() {
            if n != name {
                continue;
            }
            let absolute = self.dropped() + position;
            if v == value {
                return (Some(absolute), true);
            }
            named.get_or_insert(absolute);
        }
        (named, false)
    }

    pub fn entries(&self) -> Vec<(String, String)> {
        self.entries.iter().cloned().collect()
    }
}

fn encode_string(value: &[u8], prefix_bits: u8, pattern: u8, huffman: bool, out: &mut Vec<u8>) {
    if huffman && huffman_encoded_len(value) < value.len() {
        let coded = huffman_encode(value);
        encode_integer(coded.len(), prefix_bits, out, pattern | (1 << prefix_bits));
        out.extend_from_slice(&coded);
    } else {
        encode_integer(value.len(), prefix_bits, out, pattern);
        out.extend_from_slice(value);
    }
}

fn decode_string(data: &[u8], offset: usize, prefix_bits: u8) -> QpackResult<(String, usize)> {
    let Some(&first) = data.get(offset) else {
        return err("truncated string");
    };
    let huffman = first & (1 << prefix_bits) != 0;
    let (length, start) = decode_integer(data, offset, prefix_bits).map_err(|e| QpackError(e.to_string()))?;
    let Some(end) = start.checked_add(length).filter(|e| *e <= data.len()) else {
        return err("string runs past the field section");
    };
    let raw = &data[start..end];
    let raw = if huffman {
        huffman_decode(raw).map_err(|e| QpackError(e.to_string()))?
    } else {
        raw.to_vec()
    };
    Ok((latin1(&raw), end))
}

fn integer(data: &[u8], offset: usize, prefix_bits: u8) -> QpackResult<(usize, usize)> {
    decode_integer(data, offset, prefix_bits).map_err(|e| QpackError(e.to_string()))
}

pub fn encode_capacity_instruction(capacity: usize) -> Vec<u8> {
    let mut out = Vec::new();
    encode_integer(capacity, 5, &mut out, SET_DYNAMIC_TABLE_CAPACITY);
    out
}

pub fn encode_insert_with_name_reference(index: usize, value: &str, is_static: bool, huffman: bool) -> Vec<u8> {
    let mut out = Vec::new();
    encode_integer(
        index,
        6,
        &mut out,
        INSERT_WITH_NAME_REFERENCE | if is_static { 0x40 } else { 0 },
    );
    encode_string(value.as_bytes(), 7, 0, huffman, &mut out);
    out
}

pub fn encode_insert_with_literal_name(name: &str, value: &str, huffman: bool) -> Vec<u8> {
    let mut out = Vec::new();
    encode_string(name.as_bytes(), 5, INSERT_WITH_LITERAL_NAME, huffman, &mut out);
    encode_string(value.as_bytes(), 7, 0, huffman, &mut out);
    out
}

pub fn encode_duplicate(relative_index: usize) -> Vec<u8> {
    let mut out = Vec::new();
    encode_integer(relative_index, 5, &mut out, DUPLICATE);
    out
}

/// Aplica las instrucciones del stream del codificador del par a `table`.
/// Devuelve cuantas inserciones hubo.
pub fn decode_encoder_stream(data: &[u8], table: &mut DynamicTable) -> QpackResult<usize> {
    let mut offset = 0;
    let mut applied = 0;
    while offset < data.len() {
        let byte = data[offset];
        if byte & 0x80 != 0 {
            let is_static = byte & 0x40 != 0;
            let (index, o) = integer(data, offset, 6)?;
            let (value, o) = decode_string(data, o, 7)?;
            let name = if is_static {
                static_entry(index)?.0
            } else {
                let relative = table
                    .insert_count
                    .checked_sub(1 + index)
                    .ok_or_else(|| QpackError("dynamic name reference out of range".into()))?;
                table.get(relative)?.0
            };
            table.add(&name, &value);
            applied += 1;
            offset = o;
        } else if byte & 0x40 != 0 {
            let (name, o) = decode_string(data, offset, 5)?;
            let (value, o) = decode_string(data, o, 7)?;
            table.add(&name.to_ascii_lowercase(), &value);
            applied += 1;
            offset = o;
        } else if byte & 0x20 != 0 {
            let (capacity, o) = integer(data, offset, 5)?;
            table.set_capacity(capacity);
            offset = o;
        } else {
            let (relative, o) = integer(data, offset, 5)?;
            let absolute = table
                .insert_count
                .checked_sub(1 + relative)
                .ok_or_else(|| QpackError("duplicate index out of range".into()))?;
            let (n, v) = table.get(absolute)?;
            table.add(&n, &v);
            applied += 1;
            offset = o;
        }
    }
    Ok(applied)
}

/// Prefijo del bloque: que estado de la tabla necesita.
pub fn encode_prefix(required_insert_count: usize, base: usize) -> Vec<u8> {
    let mut out = Vec::new();
    encode_integer(required_insert_count, 8, &mut out, 0);
    encode_integer(base, 7, &mut out, 0);
    out
}

/// `(required, delta, signo, offset)`.
pub fn decode_prefix(data: &[u8]) -> QpackResult<(usize, usize, bool, usize)> {
    let (required, offset) = integer(data, 0, 8)?;
    let Some(&b) = data.get(offset) else {
        return err("truncated field section prefix");
    };
    let sign = b & 0x80 != 0;
    let (delta, offset) = integer(data, offset, 7)?;
    Ok((required, delta, sign, offset))
}

/// El prefijo lleva la cuenta modulo la tabla, no la cuenta.
pub fn encode_required_insert_count(count: usize, max_entries: usize) -> usize {
    if count == 0 || max_entries == 0 {
        return 0;
    }
    count % (2 * max_entries) + 1
}

pub fn decode_required_insert_count(encoded: usize, max_entries: usize, total_inserted: usize) -> QpackResult<usize> {
    if encoded == 0 {
        return Ok(0);
    }
    if max_entries == 0 {
        return err("insert count given for a table of no capacity");
    }
    let full_range = 2 * max_entries;
    if encoded > full_range {
        return err("encoded insert count out of range");
    }
    let max_value = total_inserted + max_entries;
    let mut wrapped = max_value - (max_value % full_range) + encoded - 1;
    if wrapped > max_value {
        if wrapped <= full_range {
            return err("encoded insert count out of range");
        }
        wrapped -= full_range;
    }
    if wrapped == 0 {
        return err("encoded insert count out of range");
    }
    Ok(wrapped)
}

fn normalize<N: AsRef<str>, V: AsRef<str>>(headers: &[(N, V)]) -> Vec<(String, String)> {
    headers
        .iter()
        .map(|(n, v)| (n.as_ref().to_ascii_lowercase(), v.as_ref().to_string()))
        .collect()
}

/// Codifica un bloque solo con la tabla estatica y literales.
pub fn encode_field_section<N: AsRef<str>, V: AsRef<str>>(headers: &[(N, V)], huffman: bool) -> Vec<u8> {
    let mut out = encode_prefix(0, 0);
    for (name, value) in normalize(headers) {
        if let Some(exact) = static_exact(&name, &value) {
            encode_integer(exact, 6, &mut out, 0xc0);
        } else if let Some(named) = static_name(&name) {
            encode_integer(named, 4, &mut out, 0x50);
            encode_string(value.as_bytes(), 7, 0, huffman, &mut out);
        } else {
            encode_string(name.as_bytes(), 3, 0x20, huffman, &mut out);
            encode_string(value.as_bytes(), 7, 0, huffman, &mut out);
        }
    }
    out
}

fn dynamic(table: Option<&DynamicTable>, absolute: Option<usize>) -> QpackResult<(String, String)> {
    let Some(table) = table else {
        return err("dynamic table reference without a table");
    };
    let Some(absolute) = absolute else {
        return err("dynamic table index out of range");
    };
    table.get(absolute)
}

/// Decodifica un bloque, resolviendo referencias dinamicas contra `table`.
pub fn decode_field_section(data: &[u8], table: Option<&DynamicTable>) -> QpackResult<Vec<(String, String)>> {
    let (required_encoded, delta, sign, mut offset) = decode_prefix(data)?;
    let max_entries = table.map_or(0, |t| t.capacity() / ENTRY_OVERHEAD);
    let total = table.map_or(0, |t| t.insert_count);
    let required = decode_required_insert_count(required_encoded, max_entries, total)?;
    if required > 0 && table.map_or(true, |t| required > t.insert_count) {
        return err("field section requires dynamic table entries");
    }
    let base = if sign {
        required
            .checked_sub(delta + 1)
            .ok_or_else(|| QpackError("negative base".into()))?
    } else {
        required + delta
    };
    let mut headers = Vec::new();
    while offset < data.len() {
        let byte = data[offset];
        if byte & 0x80 != 0 {
            let is_static = byte & 0x40 != 0;
            let (index, o) = integer(data, offset, 6)?;
            offset = o;
            headers.push(if is_static {
                static_entry(index)?
            } else {
                dynamic(table, base.checked_sub(index + 1))?
            });
        } else if byte & 0x40 != 0 {
            let is_static = byte & 0x10 != 0;
            let (index, o) = integer(data, offset, 4)?;
            let name = if is_static {
                static_entry(index)?.0
            } else {
                dynamic(table, base.checked_sub(index + 1))?.0
            };
            let (value, o) = decode_string(data, o, 7)?;
            offset = o;
            headers.push((name, value));
        } else if byte & 0x20 != 0 {
            let (name, o) = decode_string(data, offset, 3)?;
            let (value, o) = decode_string(data, o, 7)?;
            offset = o;
            headers.push((name.to_ascii_lowercase(), value));
        } else if byte & 0x10 != 0 {
            // Post-base indexado: indice relativo desde la base hacia delante.
            let (index, o) = integer(data, offset, 4)?;
            offset = o;
            headers.push(dynamic(table, Some(base + index))?);
        } else {
            let (index, o) = integer(data, offset, 3)?;
            let (value, o) = decode_string(data, o, 7)?;
            offset = o;
            headers.push((dynamic(table, Some(base + index))?.0, value));
        }
    }
    Ok(headers)
}

/// Codifica bloques e inserta en la tabla dinamica cuando conviene.
#[derive(Debug, Clone, Default)]
pub struct Encoder {
    pub table: DynamicTable,
    pending_instructions: Vec<u8>,
}

enum Plan {
    Static(usize),
    Dynamic(usize),
    StaticName(usize, String),
    Literal(String, String),
}

impl Encoder {
    pub fn new(capacity: usize) -> Encoder {
        let mut e = Encoder {
            table: DynamicTable::new(capacity),
            pending_instructions: Vec::new(),
        };
        if capacity > 0 {
            e.pending_instructions = encode_capacity_instruction(capacity);
        }
        e
    }

    pub fn set_capacity(&mut self, capacity: usize) {
        self.table.set_capacity(capacity);
        self.pending_instructions.extend(encode_capacity_instruction(capacity));
    }

    /// Instrucciones a enviar antes de los bloques que las referencian.
    pub fn take_encoder_stream(&mut self) -> Vec<u8> {
        std::mem::take(&mut self.pending_instructions)
    }

    pub fn encode<N: AsRef<str>, V: AsRef<str>>(&mut self, headers: &[(N, V)], huffman: bool) -> Vec<u8> {
        let mut plan = Vec::new();
        let mut required = 0;
        for (name, value) in normalize(headers) {
            if let Some(exact) = static_exact(&name, &value) {
                plan.push(Plan::Static(exact));
                continue;
            }
            let (mut absolute, mut is_exact) = self.table.find(&name, &value);
            if !is_exact && self.table.capacity() > 0 && !never_index(&name) {
                if let Some(inserted) = self.insert(&name, &value) {
                    absolute = Some(inserted);
                    is_exact = true;
                }
            }
            if let (true, Some(a)) = (is_exact, absolute) {
                required = required.max(a + 1);
                plan.push(Plan::Dynamic(a));
                continue;
            }
            match static_name(&name) {
                Some(n) => plan.push(Plan::StaticName(n, value)),
                None => plan.push(Plan::Literal(name, value)),
            }
        }
        let base = self.table.insert_count;
        let mut body = Vec::new();
        for item in plan {
            match item {
                Plan::Static(i) => encode_integer(i, 6, &mut body, 0xc0),
                Plan::Dynamic(a) => encode_integer(base - a - 1, 6, &mut body, 0x80),
                Plan::StaticName(i, value) => {
                    encode_integer(i, 4, &mut body, 0x50);
                    encode_string(value.as_bytes(), 7, 0, huffman, &mut body);
                }
                Plan::Literal(name, value) => {
                    let pattern = if never_index(&name) { 0x30 } else { 0x20 };
                    encode_string(name.as_bytes(), 3, pattern, huffman, &mut body);
                    encode_string(value.as_bytes(), 7, 0, huffman, &mut body);
                }
            }
        }
        let max_entries = self.table.capacity() / ENTRY_OVERHEAD;
        let mut out = if required > 0 {
            let mut p = Vec::new();
            encode_integer(encode_required_insert_count(required, max_entries), 8, &mut p, 0);
            encode_integer(base - required, 7, &mut p, 0);
            p
        } else {
            encode_prefix(0, 0)
        };
        out.extend(body);
        out
    }

    fn insert(&mut self, name: &str, value: &str) -> Option<usize> {
        let instruction = match static_name(name) {
            Some(n) => encode_insert_with_name_reference(n, value, true, true),
            None => encode_insert_with_literal_name(name, value, true),
        };
        let absolute = self.table.add(name, value)?;
        self.pending_instructions.extend(instruction);
        Some(absolute)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn h(pairs: &[(&str, &str)]) -> Vec<(String, String)> {
        pairs.iter().map(|(n, v)| (n.to_string(), v.to_string())).collect()
    }

    #[test]
    fn static_and_literal_roundtrip() {
        let headers = h(&[
            (":method", "GET"),
            (":path", "/index.html"),
            (":scheme", "https"),
            (":authority", "example.com"),
            ("x-custom", "valor ñ"),
            ("content-type", "application/json"),
        ]);
        for huffman in [true, false] {
            let block = encode_field_section(&headers, huffman);
            let decoded = decode_field_section(&block, None).unwrap();
            assert_eq!(decoded[..4], headers[..4]);
            // Los valores no ASCII viajan en UTF-8 y se leen en ISO-8859-1.
            assert_eq!(decoded[4].1, latin1("valor ñ".as_bytes()));
            assert_eq!(decoded[5], headers[5]);
        }
        // RFC 9204 B.1: ":path=/index.html" con referencia estatica de nombre.
        let block = encode_field_section(&[(":path", "/index.html")], false);
        assert_eq!(crate::crypto::hex(&block), "0000510b2f696e6465782e68746d6c");
        assert!(decode_field_section(&[0, 0, 0xff, 0x7f], None).is_err());
        assert!(decode_field_section(&[0x02, 0x00, 0x80], None).is_err());
    }

    #[test]
    fn dynamic_table_with_encoder_stream() {
        let mut encoder = Encoder::new(220);
        let mut decoder = DynamicTable::new(0);
        let first = h(&[(":authority", "www.example.com"), ("x-token", "abc"), ("cookie", "s=1")]);
        let block = encoder.encode(&first, true);
        let instructions = encoder.take_encoder_stream();
        assert!(decode_field_section(&block, Some(&decoder)).is_err());
        decode_encoder_stream(&instructions, &mut decoder).unwrap();
        assert_eq!(decoder.insert_count, 2);
        assert_eq!(decode_field_section(&block, Some(&decoder)).unwrap(), first);
        // Segunda vez: referencias dinamicas sin nuevas inserciones.
        let again = encoder.encode(&first, true);
        assert!(encoder.take_encoder_stream().is_empty());
        assert!(again.len() <= block.len());
        assert_eq!(decode_field_section(&again, Some(&decoder)).unwrap(), first);
        // Muchas inserciones: desalojo y cuenta modulo la tabla.
        for i in 0..40 {
            let hs = h(&[("x-n", &i.to_string())]);
            let b = encoder.encode(&hs, false);
            decode_encoder_stream(&encoder.take_encoder_stream(), &mut decoder).unwrap();
            assert_eq!(decode_field_section(&b, Some(&decoder)).unwrap(), hs);
        }
        assert!(decoder.len() < 40);
    }

    #[test]
    fn required_insert_count_wraps() {
        // RFC 9204 4.5.1.1
        for total in [0usize, 5, 100, 1000] {
            for count in total.saturating_sub(5)..=total {
                if count == 0 {
                    continue;
                }
                let e = encode_required_insert_count(count, 10);
                assert_eq!(decode_required_insert_count(e, 10, total).unwrap(), count);
            }
        }
        assert!(decode_required_insert_count(25, 10, 0).is_err());
    }
}
