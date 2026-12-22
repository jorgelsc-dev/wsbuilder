//! Servidor DNS autoritativo sobre UDP con reenvio opcional a upstreams,
//! escrito desde cero sobre `std::net::UdpSocket`.
//!
//! - Formato de mensaje RFC 1035: cabecera, preguntas, registros, compresion
//!   de nombres al leer (con limite de saltos para evitar bucles).
//! - Registros desde `Json` como mapas nombre -> tipo -> valor
//!   (`{"ejemplo.local": {"A": "10.0.0.1", "MX": {...}}}`) o con
//!   [`LocalDNSServer::add_record`].
//! - Comodines (`*.dev.local`), cadenas CNAME (hasta 4 saltos), clases.
//! - EDNS(0): respeta el tamano UDP anunciado (hasta `max_udp_payload`) y
//!   trunca con el bit TC cuando no cabe.
//! - Endurecimiento: una sola pregunta por consulta (FORMERR si no), nunca
//!   responde a respuestas, opcodes distintos de QUERY -> NOTIMP.
//! - Reenvio a upstreams en un pool acotado de hilos: una consulta lenta no
//!   bloquea las respuestas locales y con el pool lleno se responde SERVFAIL.
//!   Solo se acepta una respuesta del mismo endpoint, con el mismo id y la
//!   misma pregunta (anti-spoofing basico).

use std::collections::HashMap;
use std::fmt;
use std::net::{IpAddr, Ipv4Addr, Ipv6Addr, SocketAddr, ToSocketAddrs, UdpSocket};
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::sync::atomic::{AtomicBool, AtomicU16, Ordering};
use std::sync::mpsc;
use std::sync::{Arc, Mutex, OnceLock, RwLock};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

use crate::crypto::{base64_decode, random_bytes};
use crate::json::Json;
use crate::logs::{Level, Logger};
use crate::obj;

pub const QTYPE_A: u16 = 1;
pub const QTYPE_NS: u16 = 2;
pub const QTYPE_CNAME: u16 = 5;
pub const QTYPE_SOA: u16 = 6;
pub const QTYPE_PTR: u16 = 12;
pub const QTYPE_MX: u16 = 15;
pub const QTYPE_TXT: u16 = 16;
pub const QTYPE_AAAA: u16 = 28;
pub const QTYPE_SRV: u16 = 33;
pub const QTYPE_NAPTR: u16 = 35;
pub const QTYPE_OPT: u16 = 41;
pub const QTYPE_DS: u16 = 43;
pub const QTYPE_SSHFP: u16 = 44;
pub const QTYPE_RRSIG: u16 = 46;
pub const QTYPE_NSEC: u16 = 47;
pub const QTYPE_DNSKEY: u16 = 48;
pub const QTYPE_TLSA: u16 = 52;
pub const QTYPE_SVCB: u16 = 64;
pub const QTYPE_HTTPS: u16 = 65;
pub const QTYPE_ANY: u16 = 255;
pub const QTYPE_URI: u16 = 256;
pub const QTYPE_CAA: u16 = 257;

pub const QCLASS_IN: u16 = 1;
pub const QCLASS_CH: u16 = 3;
pub const QCLASS_HS: u16 = 4;
pub const QCLASS_NONE: u16 = 254;
pub const QCLASS_ANY: u16 = 255;

pub const RCODE_NOERROR: u16 = 0;
pub const RCODE_FORMERR: u16 = 1;
pub const RCODE_SERVFAIL: u16 = 2;
pub const RCODE_NXDOMAIN: u16 = 3;
pub const RCODE_NOTIMP: u16 = 4;
pub const RCODE_REFUSED: u16 = 5;

/// Preguntas aceptadas por consulta; cualquier otro numero recibe FORMERR.
pub const MAX_QUESTIONS: u16 = 1;
/// Limite clasico de una respuesta DNS sobre UDP (RFC 1035 4.2.1).
pub const DNS_UDP_MIN_PAYLOAD: usize = 512;
/// Mayor payload UDP respetado de un registro OPT de EDNS(0) (RFC 6891).
pub const DEFAULT_MAX_UDP_PAYLOAD: usize = 1232;
/// Bit TC (truncado) de la cabecera.
pub const FLAG_TC: u16 = 0x0200;
/// Bit QR (respuesta) de la cabecera.
pub const FLAG_QR: u16 = 0x8000;

/// Nombres de tipo -> codigo (mismo orden y contenido que `TYPE_CODES`).
pub const TYPE_CODES: &[(&str, u16)] = &[
    ("A", 1),
    ("NS", 2),
    ("MD", 3),
    ("MF", 4),
    ("CNAME", 5),
    ("SOA", 6),
    ("MB", 7),
    ("MG", 8),
    ("MR", 9),
    ("NULL", 10),
    ("WKS", 11),
    ("PTR", 12),
    ("HINFO", 13),
    ("MINFO", 14),
    ("MX", 15),
    ("TXT", 16),
    ("RP", 17),
    ("AFSDB", 18),
    ("X25", 19),
    ("ISDN", 20),
    ("RT", 21),
    ("NSAP", 22),
    ("NSAP-PTR", 23),
    ("SIG", 24),
    ("KEY", 25),
    ("PX", 26),
    ("GPOS", 27),
    ("AAAA", 28),
    ("LOC", 29),
    ("NXT", 30),
    ("EID", 31),
    ("NIMLOC", 32),
    ("SRV", 33),
    ("ATMA", 34),
    ("NAPTR", 35),
    ("KX", 36),
    ("CERT", 37),
    ("A6", 38),
    ("DNAME", 39),
    ("SINK", 40),
    ("OPT", 41),
    ("APL", 42),
    ("DS", 43),
    ("SSHFP", 44),
    ("IPSECKEY", 45),
    ("RRSIG", 46),
    ("NSEC", 47),
    ("DNSKEY", 48),
    ("DHCID", 49),
    ("NSEC3", 50),
    ("NSEC3PARAM", 51),
    ("TLSA", 52),
    ("SMIMEA", 53),
    ("HIP", 55),
    ("NINFO", 56),
    ("RKEY", 57),
    ("TALINK", 58),
    ("CDS", 59),
    ("CDNSKEY", 60),
    ("OPENPGPKEY", 61),
    ("CSYNC", 62),
    ("ZONEMD", 63),
    ("SVCB", 64),
    ("HTTPS", 65),
    ("SPF", 99),
    ("UINFO", 100),
    ("UID", 101),
    ("GID", 102),
    ("UNSPEC", 103),
    ("NID", 104),
    ("L32", 105),
    ("L64", 106),
    ("LP", 107),
    ("EUI48", 108),
    ("EUI64", 109),
    ("TKEY", 249),
    ("TSIG", 250),
    ("IXFR", 251),
    ("AXFR", 252),
    ("MAILB", 253),
    ("MAILA", 254),
    ("ANY", 255),
    ("URI", 256),
    ("CAA", 257),
    ("AVC", 258),
    ("DOA", 259),
    ("AMTRELAY", 260),
];

/// Clases por nombre.
pub const CLASS_CODES: &[(&str, u16)] = &[
    ("IN", QCLASS_IN),
    ("CH", QCLASS_CH),
    ("HS", QCLASS_HS),
    ("NONE", QCLASS_NONE),
    ("ANY", QCLASS_ANY),
];

/// Tipos cuyo RDATA es un unico nombre de dominio.
const NAME_RDATA_TYPES: &[u16] = &[2, 3, 4, 5, 7, 8, 9, 12, 39];

// ------------------------------------------------------------------ errores

/// Error de validacion o de formato.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DnsError(pub String);

impl fmt::Display for DnsError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for DnsError {}

fn err<T>(message: impl Into<String>) -> Result<T, DnsError> {
    Err(DnsError(message.into()))
}

// ------------------------------------------------------------ tipos y clases

/// Codigo de un nombre de tipo (`"MX"` -> 15).
pub fn type_code(name: &str) -> Option<u16> {
    let upper = name.trim().to_ascii_uppercase();
    TYPE_CODES.iter().find(|(n, _)| *n == upper).map(|(_, c)| *c)
}

/// Nombre de un tipo (`15` -> `"MX"`, desconocidos como `"TYPE65280"`).
pub fn type_name(code: u16) -> String {
    match TYPE_CODES.iter().find(|(_, c)| *c == code) {
        Some((n, _)) => (*n).to_string(),
        None => format!("TYPE{code}"),
    }
}

/// `"A"`, `"TYPE65280"` o `"28"` -> codigo de tipo.
pub fn parse_dns_type(value: &str) -> Result<u16, DnsError> {
    let text = value.trim().to_ascii_uppercase();
    if text.is_empty() {
        return err("invalid rtype: empty");
    }
    if let Some(code) = type_code(&text) {
        return Ok(code);
    }
    let digits = text.strip_prefix("TYPE").unwrap_or(&text);
    if !digits.is_empty() && digits.bytes().all(|b| b.is_ascii_digit()) {
        return parse_u16_text(digits, "rtype");
    }
    err(format!("invalid DNS type: {value}"))
}

/// `"IN"` o `"1"` -> codigo de clase.
pub fn parse_dns_class(value: &str) -> Result<u16, DnsError> {
    let text = value.trim().to_ascii_uppercase();
    if text.is_empty() {
        return err("invalid rclass: empty");
    }
    if let Some((_, code)) = CLASS_CODES.iter().find(|(n, _)| *n == text) {
        return Ok(*code);
    }
    if text.bytes().all(|b| b.is_ascii_digit()) {
        return parse_u16_text(&text, "rclass");
    }
    err(format!("invalid DNS class: {value}"))
}

fn parse_u16_text(text: &str, field: &str) -> Result<u16, DnsError> {
    match text.parse::<u64>() {
        Ok(n) if n <= 0xFFFF => Ok(n as u16),
        _ => err(format!("invalid {field}: {text}")),
    }
}

// -------------------------------------------------------------------- nombres

/// Minusculas, sin espacios ni puntos en los extremos.
pub fn normalize_name(name: &str) -> String {
    name.trim().trim_matches('.').to_lowercase()
}

/// Etiqueta en ASCII (IDNA simplificado: Punycode `xn--` para no ASCII).
pub fn to_ascii_label(label: &str) -> Result<String, DnsError> {
    if label.is_ascii() {
        return Ok(label.to_string());
    }
    let lower = label.to_lowercase();
    Ok(format!("xn--{}", punycode_encode(&lower)?))
}

/// Punycode (RFC 3492) de una etiqueta Unicode.
pub fn punycode_encode(input: &str) -> Result<String, DnsError> {
    const BASE: u32 = 36;
    const TMIN: u32 = 1;
    const TMAX: u32 = 26;
    const SKEW: u32 = 38;
    const DAMP: u32 = 700;
    fn adapt(mut delta: u32, points: u32, first: bool) -> u32 {
        delta /= if first { DAMP } else { 2 };
        delta += delta / points;
        let mut k = 0;
        while delta > ((BASE - TMIN) * TMAX) / 2 {
            delta /= BASE - TMIN;
            k += BASE;
        }
        k + (((BASE - TMIN + 1) * delta) / (delta + SKEW))
    }
    fn digit(d: u32) -> char {
        (if d < 26 { b'a' + d as u8 } else { b'0' + (d - 26) as u8 }) as char
    }
    let chars: Vec<u32> = input.chars().map(|c| c as u32).collect();
    let mut out: String = input.chars().filter(char::is_ascii).collect();
    let basic = out.len() as u32;
    let mut handled = basic;
    if basic > 0 {
        out.push('-');
    }
    let (mut n, mut delta, mut bias) = (128u32, 0u32, 72u32);
    let overflow = || DnsError("invalid DNS label: punycode overflow".into());
    while (handled as usize) < chars.len() {
        let m = chars.iter().copied().filter(|&c| c >= n).min().unwrap_or(n);
        delta = delta
            .checked_add((m - n).checked_mul(handled + 1).ok_or_else(overflow)?)
            .ok_or_else(overflow)?;
        n = m;
        for &c in &chars {
            if c < n {
                delta = delta.checked_add(1).ok_or_else(overflow)?;
            }
            if c == n {
                let mut q = delta;
                let mut k = BASE;
                loop {
                    let t = if k <= bias {
                        TMIN
                    } else if k >= bias + TMAX {
                        TMAX
                    } else {
                        k - bias
                    };
                    if q < t {
                        break;
                    }
                    out.push(digit(t + (q - t) % (BASE - t)));
                    q = (q - t) / (BASE - t);
                    k += BASE;
                }
                out.push(digit(q));
                bias = adapt(delta, handled + 1, handled == basic);
                delta = 0;
                handled += 1;
            }
        }
        delta += 1;
        n += 1;
    }
    Ok(out)
}

/// Codifica un nombre en formato de etiquetas (sin compresion).
pub fn encode_name(name: &str) -> Result<Vec<u8>, DnsError> {
    let normalized = normalize_name(name);
    let mut out = Vec::with_capacity(normalized.len() + 2);
    for label in normalized.split('.') {
        if label.is_empty() {
            continue;
        }
        let raw = to_ascii_label(label)?;
        if raw.len() > 63 {
            return err(format!("invalid DNS label length for '{label}'"));
        }
        out.push(raw.len() as u8);
        out.extend_from_slice(raw.as_bytes());
    }
    out.push(0);
    if out.len() > 255 {
        return err(format!("invalid DNS name length: {name}"));
    }
    Ok(out)
}

/// Lee un nombre (con punteros de compresion) desde `offset`.
///
/// Devuelve el nombre en minusculas y el offset tras el nombre en el
/// mensaje original.
pub fn decode_name(data: &[u8], mut offset: usize) -> Result<(String, usize), DnsError> {
    let mut labels: Vec<String> = Vec::new();
    let mut jumped = false;
    let mut next_offset = offset;
    let mut hops = 0;
    let mut expanded = 1usize;
    loop {
        let Some(&length) = data.get(offset) else {
            return err("invalid DNS name: out of bounds");
        };
        if length == 0 {
            if !jumped {
                next_offset = offset + 1;
            }
            break;
        }
        if length & 0xC0 == 0xC0 {
            let Some(&low) = data.get(offset + 1) else {
                return err("invalid DNS name: truncated pointer");
            };
            let pointer = (((length & 0x3F) as usize) << 8) | low as usize;
            if pointer >= data.len() {
                return err("invalid DNS name: bad pointer target");
            }
            if !jumped {
                next_offset = offset + 2;
            }
            offset = pointer;
            jumped = true;
            hops += 1;
            if hops > 20 {
                return err("invalid DNS name: pointer loop");
            }
            continue;
        }
        if length & 0xC0 != 0 {
            return err("invalid DNS name: reserved label type");
        }
        offset += 1;
        let end = offset + length as usize;
        if end > data.len() {
            return err("invalid DNS name: truncated label");
        }
        expanded += length as usize + 1;
        if expanded > 255 {
            return err("invalid DNS name: name too long");
        }
        let raw = &data[offset..end];
        if !raw.is_ascii() {
            return err("invalid DNS name: non-ASCII label");
        }
        labels.push(String::from_utf8_lossy(raw).to_ascii_lowercase());
        offset = end;
        if !jumped {
            next_offset = offset;
        }
    }
    Ok((labels.join("."), next_offset))
}

// -------------------------------------------------------------------- mensajes

fn read_u16(data: &[u8], offset: usize) -> Result<(u16, usize), DnsError> {
    match data.get(offset..offset + 2) {
        Some(b) => Ok((u16::from_be_bytes([b[0], b[1]]), offset + 2)),
        None => err("invalid DNS packet: short u16"),
    }
}

fn read_u32(data: &[u8], offset: usize) -> Result<(u32, usize), DnsError> {
    match data.get(offset..offset + 4) {
        Some(b) => Ok((u32::from_be_bytes([b[0], b[1], b[2], b[3]]), offset + 4)),
        None => err("invalid DNS packet: short u32"),
    }
}

/// Cabecera de 12 bytes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Header {
    pub id: u16,
    pub flags: u16,
    pub qdcount: u16,
    pub ancount: u16,
    pub nscount: u16,
    pub arcount: u16,
}

impl Header {
    pub fn parse(data: &[u8]) -> Result<Header, DnsError> {
        if data.len() < 12 {
            return err("invalid DNS packet: header too short");
        }
        let u = |i: usize| u16::from_be_bytes([data[i], data[i + 1]]);
        Ok(Header {
            id: u(0),
            flags: u(2),
            qdcount: u(4),
            ancount: u(6),
            nscount: u(8),
            arcount: u(10),
        })
    }

    pub fn is_response(&self) -> bool {
        self.flags & FLAG_QR != 0
    }

    pub fn rcode(&self) -> u16 {
        self.flags & 0x000F
    }

    pub fn encode(&self) -> [u8; 12] {
        let mut out = [0u8; 12];
        for (i, v) in [
            self.id,
            self.flags,
            self.qdcount,
            self.ancount,
            self.nscount,
            self.arcount,
        ]
        .iter()
        .enumerate()
        {
            out[i * 2..i * 2 + 2].copy_from_slice(&v.to_be_bytes());
        }
        out
    }
}

/// Una pregunta.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct Question {
    pub name: String,
    pub qtype: u16,
    pub qclass: u16,
}

impl Question {
    pub fn new(name: &str, qtype: u16, qclass: u16) -> Question {
        Question {
            name: normalize_name(name),
            qtype,
            qclass,
        }
    }
}

/// Lee `count` preguntas desde `offset`.
pub fn parse_questions(data: &[u8], count: u16, mut offset: usize) -> Result<(Vec<Question>, usize), DnsError> {
    let mut out = Vec::with_capacity(count.min(16) as usize);
    for _ in 0..count {
        let (name, next) = decode_name(data, offset)?;
        let (qtype, next) = read_u16(data, next)?;
        let (qclass, next) = read_u16(data, next)?;
        offset = next;
        out.push(Question { name, qtype, qclass });
    }
    Ok((out, offset))
}

/// `(id, flags, preguntas)` de una consulta.
pub fn parse_query(data: &[u8]) -> Result<(u16, u16, Vec<Question>), DnsError> {
    let header = Header::parse(data)?;
    let (questions, _) = parse_questions(data, header.qdcount, 12)?;
    Ok((header.id, header.flags, questions))
}

/// Registro de recurso (lo que se guarda y se responde).
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct Record {
    pub name: String,
    pub rtype: u16,
    pub rclass: u16,
    pub ttl: u32,
    pub rdata: Vec<u8>,
}

impl Record {
    /// Bytes en el formato del mensaje (nombre sin comprimir).
    pub fn encode_into(&self, out: &mut Vec<u8>) {
        out.extend_from_slice(&encode_name(&self.name).unwrap_or_else(|_| vec![0]));
        out.extend_from_slice(&self.rtype.to_be_bytes());
        out.extend_from_slice(&self.rclass.to_be_bytes());
        out.extend_from_slice(&self.ttl.to_be_bytes());
        out.extend_from_slice(&(self.rdata.len() as u16).to_be_bytes());
        out.extend_from_slice(&self.rdata);
    }

    pub fn to_json(&self) -> Json {
        obj! {
            "name" => self.name.as_str(),
            "type" => type_name(self.rtype),
            "class" => self.rclass as i64,
            "ttl" => self.ttl as i64,
            "rdata" => crate::crypto::hex(&self.rdata),
        }
    }
}

/// Registro leido de un mensaje; `rdata_offset` permite descomprimir nombres
/// dentro del RDATA con [`decode_name`] sobre el mensaje completo.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ResourceRecord {
    pub name: String,
    pub rtype: u16,
    pub rclass: u16,
    pub ttl: u32,
    pub rdata: Vec<u8>,
    pub rdata_offset: usize,
}

/// Mensaje DNS completo leido.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Message {
    pub header: Header,
    pub questions: Vec<Question>,
    pub answers: Vec<ResourceRecord>,
    pub authorities: Vec<ResourceRecord>,
    pub additionals: Vec<ResourceRecord>,
}

impl Message {
    /// Analiza un mensaje (consulta o respuesta).
    pub fn parse(data: &[u8]) -> Result<Message, DnsError> {
        let header = Header::parse(data)?;
        let (questions, mut offset) = parse_questions(data, header.qdcount, 12)?;
        let mut sections: [Vec<ResourceRecord>; 3] = Default::default();
        for (index, count) in [header.ancount, header.nscount, header.arcount].into_iter().enumerate() {
            for _ in 0..count {
                let (name, next) = decode_name(data, offset)?;
                let (rtype, next) = read_u16(data, next)?;
                let (rclass, next) = read_u16(data, next)?;
                let (ttl, next) = read_u32(data, next)?;
                let (rdlength, next) = read_u16(data, next)?;
                let end = next + rdlength as usize;
                if end > data.len() {
                    return err("invalid DNS packet: truncated rdata");
                }
                sections[index].push(ResourceRecord {
                    name,
                    rtype,
                    rclass,
                    ttl,
                    rdata: data[next..end].to_vec(),
                    rdata_offset: next,
                });
                offset = end;
            }
        }
        let [answers, authorities, additionals] = sections;
        Ok(Message {
            header,
            questions,
            answers,
            authorities,
            additionals,
        })
    }

    pub fn rcode(&self) -> u16 {
        self.header.rcode()
    }

    pub fn truncated(&self) -> bool {
        self.header.flags & FLAG_TC != 0
    }
}

/// Tamano UDP anunciado por un registro OPT, o `None` sin el.
fn edns_payload_size(data: &[u8], mut offset: usize, header: &Header) -> Option<u16> {
    let (an, ns, ar) = (
        header.ancount as usize,
        header.nscount as usize,
        header.arcount as usize,
    );
    for index in 0..an + ns + ar {
        let (_, next) = decode_name(data, offset).ok()?;
        let (rtype, next) = read_u16(data, next).ok()?;
        let (rclass, next) = read_u16(data, next).ok()?;
        let (rdlength, next) = read_u16(data, next + 4).ok()?;
        offset = next + rdlength as usize;
        if offset > data.len() {
            return None;
        }
        if index >= an + ns && rtype == QTYPE_OPT {
            return Some(rclass);
        }
    }
    None
}

/// Ajusta `response` a `limit` bytes dejando solo la pregunta y el bit TC.
pub fn truncate_response(response: &[u8], limit: usize) -> Vec<u8> {
    if response.len() <= limit {
        return response.to_vec();
    }
    let (flags, qdcount, offset) = match Header::parse(response) {
        Ok(h) => match parse_questions(response, h.qdcount, 12) {
            Ok((_, offset)) => (h.flags, h.qdcount, offset),
            Err(_) => (h.flags, 0, 12),
        },
        Err(_) => (0, 0, 12),
    };
    let question = if offset <= limit && offset <= response.len() {
        &response[12..offset]
    } else {
        &[][..]
    };
    let qdcount = if question.is_empty() { 0 } else { qdcount };
    let header = Header {
        id: response
            .get(0..2)
            .map(|b| u16::from_be_bytes([b[0], b[1]]))
            .unwrap_or(0),
        flags: flags | FLAG_TC,
        qdcount,
        ancount: 0,
        nscount: 0,
        arcount: 0,
    };
    let mut out = header.encode().to_vec();
    out.extend_from_slice(question);
    out
}

/// Construye una respuesta (QR, AA, y opcode y RD copiados de la consulta).
pub fn build_response(
    txid: u16,
    request_flags: u16,
    questions: &[Question],
    answers: &[Record],
    rcode: u16,
    authoritative: bool,
    recursion_available: bool,
) -> Vec<u8> {
    let flags = FLAG_QR
        | if authoritative { 0x0400 } else { 0 }
        | (request_flags & 0x7800)
        | (request_flags & 0x0100)
        | if recursion_available { 0x0080 } else { 0 }
        | (rcode & 0x000F);
    let header = Header {
        id: txid,
        flags,
        qdcount: questions.len() as u16,
        ancount: answers.len() as u16,
        nscount: 0,
        arcount: 0,
    };
    let mut out = header.encode().to_vec();
    for q in questions {
        out.extend_from_slice(&encode_name(&q.name).unwrap_or_else(|_| vec![0]));
        out.extend_from_slice(&q.qtype.to_be_bytes());
        out.extend_from_slice(&q.qclass.to_be_bytes());
    }
    for row in answers {
        row.encode_into(&mut out);
    }
    out
}

/// Consulta con una pregunta (y RD si `recursion_desired`).
pub fn build_query(name: &str, qtype: u16, txid: u16, recursion_desired: bool) -> Result<Vec<u8>, DnsError> {
    let header = Header {
        id: txid,
        flags: if recursion_desired { 0x0100 } else { 0 },
        qdcount: 1,
        ancount: 0,
        nscount: 0,
        arcount: 0,
    };
    let mut out = header.encode().to_vec();
    out.extend_from_slice(&encode_name(name)?);
    out.extend_from_slice(&qtype.to_be_bytes());
    out.extend_from_slice(&QCLASS_IN.to_be_bytes());
    Ok(out)
}

// ------------------------------------------------------------ valores (Json)

fn json_int(value: &Json, field: &str) -> Result<i64, DnsError> {
    match value {
        Json::Int(n) => Ok(*n),
        Json::Bool(b) => Ok(*b as i64),
        Json::Float(f) if f.is_finite() => Ok(f.trunc() as i64),
        Json::Str(s) => s
            .trim()
            .parse::<i64>()
            .or_else(|_| err(format!("invalid {field}: {s}"))),
        other => err(format!("invalid {field}: {}", other.dump())),
    }
}

fn json_range(value: &Json, field: &str, max: i64) -> Result<i64, DnsError> {
    let n = json_int(value, field)?;
    if n < 0 || n > max {
        return err(format!("invalid {field}: {n}"));
    }
    Ok(n)
}

fn json_u8(value: &Json, field: &str) -> Result<u8, DnsError> {
    json_range(value, field, 0xFF).map(|n| n as u8)
}

fn json_u16(value: &Json, field: &str) -> Result<u16, DnsError> {
    json_range(value, field, 0xFFFF).map(|n| n as u16)
}

fn json_u32(value: &Json, field: &str) -> Result<u32, DnsError> {
    json_range(value, field, 0xFFFF_FFFF).map(|n| n as u32)
}

/// Texto de un escalar (`true`/`false` como `True`/`False`).
fn json_text(value: &Json) -> Result<String, DnsError> {
    match value {
        Json::Str(s) => Ok(s.clone()),
        Json::Int(n) => Ok(n.to_string()),
        Json::Float(f) => Ok(f.to_string()),
        Json::Bool(b) => Ok(if *b { "True" } else { "False" }.to_string()),
        Json::Null => Ok("None".to_string()),
        other => err(format!("unsupported text value: {}", other.dump())),
    }
}

/// `_as_bytes`: texto UTF-8, `null` vacio, o array de enteros 0..=255.
fn json_bytes(value: &Json) -> Result<Vec<u8>, DnsError> {
    match value {
        Json::Str(s) => Ok(s.as_bytes().to_vec()),
        Json::Null => Ok(Vec::new()),
        Json::Array(items) => items.iter().map(|v| json_u8(v, "byte")).collect(),
        other => err(format!("unsupported bytes value: {}", other.dump())),
    }
}

/// Hex tolerante a espacios (`bytes.fromhex`).
pub fn hex_decode(text: &str) -> Result<Vec<u8>, DnsError> {
    let clean: Vec<u8> = text.bytes().filter(|b| !b.is_ascii_whitespace()).collect();
    if clean.len() % 2 != 0 {
        return err(format!("invalid hex value: {text}"));
    }
    let nibble = |c: u8| match c {
        b'0'..=b'9' => Some(c - b'0'),
        b'a'..=b'f' => Some(c - b'a' + 10),
        b'A'..=b'F' => Some(c - b'A' + 10),
        _ => None,
    };
    clean
        .chunks(2)
        .map(|p| match (nibble(p[0]), nibble(p[1])) {
            (Some(h), Some(l)) => Ok(h << 4 | l),
            _ => err(format!("invalid hex value: {text}")),
        })
        .collect()
}

fn hex_field(value: Option<&Json>) -> Result<Vec<u8>, DnsError> {
    match value {
        None => Ok(Vec::new()),
        Some(Json::Str(s)) => hex_decode(s),
        Some(other) => json_bytes(other),
    }
}

fn hex_or_base64(text: &str) -> Result<Vec<u8>, DnsError> {
    let text = text.trim();
    if let Some(hex) = text.strip_prefix("0x").or_else(|| text.strip_prefix("0X")) {
        return hex_decode(hex);
    }
    base64_decode(text).ok_or_else(|| DnsError(format!("invalid base64 value: {text}")))
}

fn obj_get<'a>(value: &'a Json, keys: &[&str]) -> Option<&'a Json> {
    keys.iter().find_map(|k| value.get(k))
}

fn is_object(value: &Json) -> bool {
    matches!(value, Json::Object(_))
}

fn encode_txt(value: &Json) -> Result<Vec<u8>, DnsError> {
    let chunks: Vec<&Json> = match value {
        Json::Array(items) if items.iter().all(|i| !matches!(i, Json::Int(_))) || items.is_empty() => {
            items.iter().collect()
        }
        other => vec![other],
    };
    let mut out = Vec::new();
    for row in chunks {
        let raw = json_bytes(row)?;
        if raw.len() > 255 {
            return err("TXT segment too long (>255 bytes)");
        }
        out.push(raw.len() as u8);
        out.extend_from_slice(&raw);
    }
    Ok(out)
}

fn encode_name_rdata(value: &Json) -> Result<Vec<u8>, DnsError> {
    encode_name(&json_text(value)?)
}

fn encode_mx(value: &Json) -> Result<Vec<u8>, DnsError> {
    let ten = Json::Int(10);
    let (preference, exchange) = match value {
        Json::Object(_) => (
            obj_get(value, &["preference", "priority"]).unwrap_or(&ten),
            obj_get(value, &["exchange", "host"]),
        ),
        Json::Array(items) if items.len() == 2 => (&items[0], Some(&items[1])),
        other => (&ten, Some(other)),
    };
    let Some(exchange) = exchange.filter(|e| !e.is_null()) else {
        return err("MX requires 'exchange'");
    };
    let mut out = json_u16(preference, "mx.preference")?.to_be_bytes().to_vec();
    out.extend_from_slice(&encode_name(&json_text(exchange)?)?);
    Ok(out)
}

fn encode_srv(value: &Json) -> Result<Vec<u8>, DnsError> {
    let zero = Json::Int(0);
    let (priority, weight, port, target) = match value {
        Json::Object(_) => (
            value.get("priority").unwrap_or(&zero),
            value.get("weight").unwrap_or(&zero),
            value.get("port"),
            value.get("target"),
        ),
        Json::Array(items) if items.len() == 4 => (&items[0], &items[1], Some(&items[2]), Some(&items[3])),
        _ => return err("SRV value must be dict or 4-item tuple/list"),
    };
    let (Some(port), Some(target)) = (port.filter(|p| !p.is_null()), target.filter(|t| !t.is_null())) else {
        return err("SRV requires 'target' and 'port'");
    };
    let mut out = Vec::new();
    out.extend_from_slice(&json_u16(priority, "srv.priority")?.to_be_bytes());
    out.extend_from_slice(&json_u16(weight, "srv.weight")?.to_be_bytes());
    out.extend_from_slice(&json_u16(port, "srv.port")?.to_be_bytes());
    out.extend_from_slice(&encode_name(&json_text(target)?)?);
    Ok(out)
}

fn encode_soa(value: &Json) -> Result<Vec<u8>, DnsError> {
    if !is_object(value) {
        return err("SOA value must be a dict");
    }
    let text = |k: &str| value.get(k).filter(|v| !v.is_null() && v.as_str() != Some(""));
    let (Some(mname), Some(rname)) = (text("mname"), text("rname")) else {
        return err("SOA requires 'mname' and 'rname'");
    };
    let mut out = encode_name(&json_text(mname)?)?;
    out.extend_from_slice(&encode_name(&json_text(rname)?)?);
    for (key, default) in [
        ("serial", 1),
        ("refresh", 3600),
        ("retry", 600),
        ("expire", 1_209_600),
        ("minimum", 60),
    ] {
        let fallback = Json::Int(default);
        let v = json_u32(value.get(key).unwrap_or(&fallback), &format!("soa.{key}"))?;
        out.extend_from_slice(&v.to_be_bytes());
    }
    Ok(out)
}

fn encode_caa(value: &Json) -> Result<Vec<u8>, DnsError> {
    let (flags, tag, text) = if is_object(value) {
        let zero = Json::Int(0);
        (
            json_u8(value.get("flags").unwrap_or(&zero), "caa.flags")?,
            value
                .get("tag")
                .map(json_text)
                .transpose()?
                .unwrap_or_else(|| "issue".into()),
            value.get("value").map(json_text).transpose()?.unwrap_or_default(),
        )
    } else {
        (0, "issue".to_string(), json_text(value)?)
    };
    if !tag.is_ascii() {
        return err("CAA tag must be ASCII");
    }
    if tag.len() > 255 {
        return err("CAA tag too long");
    }
    let mut out = vec![flags, tag.len() as u8];
    out.extend_from_slice(tag.as_bytes());
    out.extend_from_slice(text.as_bytes());
    Ok(out)
}

fn encode_naptr(value: &Json) -> Result<Vec<u8>, DnsError> {
    if !is_object(value) {
        return err("NAPTR value must be a dict");
    }
    let zero = Json::Int(0);
    let empty = Json::Str(String::new());
    let mut out = json_u16(value.get("order").unwrap_or(&zero), "naptr.order")?
        .to_be_bytes()
        .to_vec();
    out.extend_from_slice(&json_u16(value.get("preference").unwrap_or(&zero), "naptr.preference")?.to_be_bytes());
    for key in ["flags", "services", "regexp"] {
        out.extend_from_slice(&encode_txt(value.get(key).unwrap_or(&empty))?);
    }
    let replacement = value.get("replacement").map(json_text).transpose()?;
    out.extend_from_slice(&encode_name(replacement.as_deref().unwrap_or("."))?);
    Ok(out)
}

fn encode_uri(value: &Json) -> Result<Vec<u8>, DnsError> {
    let zero = Json::Int(0);
    let empty = Json::Str(String::new());
    let (priority, weight, target) = match value {
        Json::Object(_) => (
            value.get("priority").unwrap_or(&zero),
            value.get("weight").unwrap_or(&zero),
            value.get("target").unwrap_or(&empty),
        ),
        Json::Array(items) if items.len() == 3 => (&items[0], &items[1], &items[2]),
        other => (&zero, &zero, other),
    };
    let mut out = json_u16(priority, "uri.priority")?.to_be_bytes().to_vec();
    out.extend_from_slice(&json_u16(weight, "uri.weight")?.to_be_bytes());
    out.extend_from_slice(&json_bytes(target)?);
    Ok(out)
}

fn encode_dnskey(value: &Json) -> Result<Vec<u8>, DnsError> {
    if !is_object(value) {
        return err("DNSKEY value must be a dict");
    }
    let mut out = json_u16(value.get("flags").unwrap_or(&Json::Int(256)), "dnskey.flags")?
        .to_be_bytes()
        .to_vec();
    out.push(json_u8(
        value.get("protocol").unwrap_or(&Json::Int(3)),
        "dnskey.protocol",
    )?);
    out.push(json_u8(
        value.get("algorithm").unwrap_or(&Json::Int(8)),
        "dnskey.algorithm",
    )?);
    match value.get("public_key") {
        Some(Json::Str(s)) => out.extend_from_slice(&hex_or_base64(s)?),
        Some(other) => out.extend_from_slice(&json_bytes(other)?),
        None => {}
    }
    Ok(out)
}

fn encode_ds(value: &Json) -> Result<Vec<u8>, DnsError> {
    if !is_object(value) {
        return err("DS value must be a dict");
    }
    let mut out = json_u16(value.get("key_tag").unwrap_or(&Json::Int(0)), "ds.key_tag")?
        .to_be_bytes()
        .to_vec();
    out.push(json_u8(
        value.get("algorithm").unwrap_or(&Json::Int(8)),
        "ds.algorithm",
    )?);
    out.push(json_u8(
        value.get("digest_type").unwrap_or(&Json::Int(2)),
        "ds.digest_type",
    )?);
    out.extend_from_slice(&hex_field(value.get("digest"))?);
    Ok(out)
}

fn encode_tlsa(value: &Json) -> Result<Vec<u8>, DnsError> {
    if !is_object(value) {
        return err("TLSA value must be a dict");
    }
    let mut out = vec![
        json_u8(value.get("usage").unwrap_or(&Json::Int(3)), "tlsa.usage")?,
        json_u8(value.get("selector").unwrap_or(&Json::Int(1)), "tlsa.selector")?,
        json_u8(
            value.get("matching_type").unwrap_or(&Json::Int(1)),
            "tlsa.matching_type",
        )?,
    ];
    out.extend_from_slice(&hex_field(value.get("cert_data"))?);
    Ok(out)
}

fn encode_sshfp(value: &Json) -> Result<Vec<u8>, DnsError> {
    if !is_object(value) {
        return err("SSHFP value must be a dict");
    }
    let mut out = vec![
        json_u8(value.get("algorithm").unwrap_or(&Json::Int(1)), "sshfp.algorithm")?,
        json_u8(value.get("fp_type").unwrap_or(&Json::Int(2)), "sshfp.fp_type")?,
    ];
    out.extend_from_slice(&hex_field(value.get("fingerprint"))?);
    Ok(out)
}

fn encode_raw(value: &Json) -> Result<Vec<u8>, DnsError> {
    if is_object(value) {
        if let Some(hex) = value.get("hex") {
            return hex_decode(&json_text(hex)?);
        }
        if let Some(b64) = value.get("base64") {
            let text = json_text(b64)?;
            return base64_decode(text.trim()).ok_or_else(|| DnsError(format!("invalid base64 value: {text}")));
        }
        if let Some(raw) = value.get("bytes").or_else(|| value.get("value")) {
            return json_bytes(raw);
        }
    }
    json_bytes(value)
}

/// RDATA de `value` para el tipo `rtype`.
pub fn encode_rdata(rtype: u16, value: &Json) -> Result<Vec<u8>, DnsError> {
    if is_object(value) {
        if let Some(rdata) = value.get("rdata") {
            return encode_raw(rdata);
        }
    }
    let invalid = || DnsError(format!("invalid value for type {rtype}: {}", value.dump()));
    match rtype {
        QTYPE_A => {
            let text = json_text(value)?;
            let ip: Ipv4Addr = text.trim().parse().map_err(|_| invalid())?;
            Ok(ip.octets().to_vec())
        }
        QTYPE_AAAA => {
            let text = json_text(value)?;
            let ip: Ipv6Addr = text.trim().parse().map_err(|_| invalid())?;
            Ok(ip.octets().to_vec())
        }
        QTYPE_TXT => encode_txt(value),
        t if NAME_RDATA_TYPES.contains(&t) => encode_name_rdata(value),
        QTYPE_MX => encode_mx(value),
        QTYPE_SRV => encode_srv(value),
        QTYPE_SOA => encode_soa(value),
        QTYPE_CAA => encode_caa(value),
        QTYPE_NAPTR => encode_naptr(value),
        QTYPE_URI => encode_uri(value),
        QTYPE_DNSKEY => encode_dnskey(value),
        QTYPE_DS => encode_ds(value),
        QTYPE_TLSA => encode_tlsa(value),
        QTYPE_SSHFP => encode_sshfp(value),
        _ => encode_raw(value),
    }
}

/// Tipo A o AAAA segun la IP (`_pack_ip`).
fn guess_ip_type(value: &Json) -> Result<&'static str, DnsError> {
    let text = json_text(value)?;
    match text.trim().parse::<IpAddr>() {
        Ok(IpAddr::V4(_)) => Ok("A"),
        Ok(IpAddr::V6(_)) => Ok("AAAA"),
        Err(_) => err(format!("invalid IP address: {text}")),
    }
}

// ----------------------------------------------------------------- upstreams

/// Resolvedor upstream ya resuelto a una direccion.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Upstream {
    pub host: String,
    pub port: u16,
    pub addr: SocketAddr,
}

/// `"1.1.1.1"`, `"1.1.1.1:5353"`, `"[::1]:53"` o `"dns.example"` -> upstream.
pub fn normalize_upstream(entry: &str) -> Result<Upstream, DnsError> {
    let text = entry.trim();
    let mut port = 53u16;
    let host: &str;
    if let Some(rest) = text.strip_prefix('[') {
        let Some(end) = rest.find(']') else {
            return err(format!("invalid upstream entry: {entry:?}"));
        };
        host = &rest[..end];
        let tail = rest[end + 1..].trim();
        if let Some(p) = tail.strip_prefix(':') {
            if !p.is_empty() && p.bytes().all(|b| b.is_ascii_digit()) {
                port = parse_u16_text(p, "upstream.port")?;
            }
        }
    } else if text.matches(':').count() == 1
        && text
            .rsplit(':')
            .next()
            .is_some_and(|p| p.bytes().all(|b| b.is_ascii_digit()) && !p.is_empty())
    {
        let (h, p) = text.rsplit_once(':').unwrap_or((text, "53"));
        host = h;
        port = parse_u16_text(p, "upstream.port")?;
    } else {
        host = text;
    }
    let host = host.trim();
    if host.is_empty() {
        return err(format!("invalid upstream host: {entry:?}"));
    }
    let addr = (host, port)
        .to_socket_addrs()
        .ok()
        .and_then(|mut it| it.next())
        .ok_or_else(|| DnsError(format!("cannot resolve upstream: {entry:?}")))?;
    Ok(Upstream {
        host: host.to_string(),
        port,
        addr,
    })
}

fn canonical_ip(ip: IpAddr) -> IpAddr {
    match ip {
        IpAddr::V6(v6) => match v6.to_ipv4_mapped() {
            Some(v4) => IpAddr::V4(v4),
            None => IpAddr::V6(v6),
        },
        v4 => v4,
    }
}

/// La respuesta viene del mismo IP y puerto al que se pregunto.
pub fn same_upstream_endpoint(expected: SocketAddr, received: SocketAddr) -> bool {
    expected.port() == received.port() && canonical_ip(expected.ip()) == canonical_ip(received.ip())
}

/// Endpoint, bit QR, id y pregunta deben coincidir con la consulta.
pub fn is_valid_upstream_response(
    response: &[u8],
    received: SocketAddr,
    upstream: &Upstream,
    expected_txid: u16,
    expected_questions: &[Question],
) -> bool {
    if !same_upstream_endpoint(upstream.addr, received) {
        return false;
    }
    match parse_query(response) {
        Ok((txid, flags, questions)) => {
            flags & FLAG_QR != 0 && txid == expected_txid && questions == expected_questions
        }
        Err(_) => false,
    }
}

// ------------------------------------------------------------------ servidor

/// Consulta que debe ir a un upstream.
#[derive(Debug, Clone)]
struct Forward {
    txid: u16,
    flags: u16,
    questions: Vec<Question>,
    limit: usize,
}

struct Job {
    data: Vec<u8>,
    addr: SocketAddr,
    forward: Forward,
}

#[derive(Default)]
struct PoolState {
    pending: usize,
    closed: bool,
    sender: Option<mpsc::Sender<Job>>,
}

struct Inner {
    host: String,
    port: AtomicU16,
    ttl: u32,
    upstream_timeout: Duration,
    upstream_workers: usize,
    max_pending_upstream: usize,
    max_udp_payload: usize,
    fallback_to_upstream: Option<bool>,
    upstreams: Vec<Upstream>,
    logger: Option<Arc<Logger>>,
    records: RwLock<HashMap<String, Vec<Record>>>,
    socket: RwLock<Option<Arc<UdpSocket>>>,
    running: AtomicBool,
    pool: Mutex<PoolState>,
}

/// Servidor DNS autoritativo UDP con reenvio opcional a upstreams.
///
/// ```no_run
/// use wsbuilder::{dns::LocalDNSServer, obj};
///
/// let dns = LocalDNSServer::new("127.0.0.1", 5533)
///     .ttl(120)
///     .records(&obj! { "api.dev.local" => obj! { "A" => "10.0.0.7" } })
///     .unwrap();
/// dns.start().unwrap();
/// // dig @127.0.0.1 -p 5533 api.dev.local
/// ```
pub struct LocalDNSServer {
    inner: Arc<Inner>,
    thread: Mutex<Option<JoinHandle<()>>>,
}

impl LocalDNSServer {
    /// Puerto `0` elige uno libre (ver [`LocalDNSServer::port`] tras `start`).
    pub fn new(host: &str, port: u16) -> LocalDNSServer {
        let server = LocalDNSServer {
            inner: Arc::new(Inner {
                host: host.to_string(),
                port: AtomicU16::new(port),
                ttl: 60,
                upstream_timeout: Duration::from_secs_f64(1.2),
                upstream_workers: 4,
                max_pending_upstream: 64,
                max_udp_payload: DEFAULT_MAX_UDP_PAYLOAD,
                fallback_to_upstream: None,
                upstreams: Vec::new(),
                logger: None,
                records: RwLock::new(HashMap::new()),
                socket: RwLock::new(None),
                running: AtomicBool::new(false),
                pool: Mutex::new(PoolState::default()),
            }),
            thread: Mutex::new(None),
        };
        server.install_default_records();
        server
    }

    fn config(&mut self) -> &mut Inner {
        Arc::get_mut(&mut self.inner).expect("configure the DNS server before start()")
    }

    /// TTL por defecto de los registros anadidos despues.
    pub fn ttl(mut self, ttl: u32) -> Self {
        let previous = std::mem::replace(&mut self.config().ttl, ttl);
        // Los `localhost` por defecto usan el TTL configurado.
        if let Some(rows) = self.inner.records_mut().get_mut("localhost") {
            for row in rows.iter_mut().filter(|r| r.ttl == previous) {
                let default = (row.rtype == QTYPE_A && row.rdata == [127, 0, 0, 1])
                    || (row.rtype == QTYPE_AAAA && row.rdata == Ipv6Addr::LOCALHOST.octets());
                if default {
                    row.ttl = ttl;
                }
            }
        }
        self
    }

    /// Anade un upstream (`"1.1.1.1"`, `"host:5353"`, `"[::1]:53"`).
    pub fn upstream(mut self, entry: &str) -> Result<Self, DnsError> {
        let upstream = normalize_upstream(entry)?;
        self.config().upstreams.push(upstream);
        Ok(self)
    }

    /// Espera maxima por upstream (minimo 50 ms).
    pub fn upstream_timeout(mut self, seconds: f64) -> Self {
        let seconds = if seconds.is_finite() { seconds.max(0.05) } else { 1.2 };
        self.config().upstream_timeout = Duration::from_secs_f64(seconds);
        self
    }

    /// Reenviar lo que no se conoce (por defecto: si hay upstreams).
    pub fn fallback_to_upstream(mut self, enabled: bool) -> Self {
        self.config().fallback_to_upstream = Some(enabled);
        self
    }

    /// Hilos del pool de reenvio (minimo 1).
    pub fn upstream_workers(mut self, workers: usize) -> Self {
        self.config().upstream_workers = workers.max(1);
        self
    }

    /// Consultas en vuelo hacia upstreams antes de responder SERVFAIL.
    pub fn max_pending_upstream(mut self, pending: usize) -> Self {
        self.config().max_pending_upstream = pending.max(1);
        self
    }

    /// Mayor respuesta UDP con EDNS(0) (entre 512 y 65535).
    pub fn max_udp_payload(mut self, bytes: usize) -> Self {
        self.config().max_udp_payload = bytes.clamp(DNS_UDP_MIN_PAYLOAD, 65535);
        self
    }

    /// Logger para `dns.recv_error`, `dns.send_error`, `dns.upstream_error`.
    pub fn logger(mut self, logger: Arc<Logger>) -> Self {
        self.config().logger = Some(logger);
        self
    }

    /// Carga registros (`dict` por nombre o lista de `{"name", "type", "value"}`).
    pub fn records(self, records: &Json) -> Result<Self, DnsError> {
        self.load_records(records)?;
        Ok(self)
    }

    pub fn host(&self) -> &str {
        &self.inner.host
    }

    /// Puerto real (tras `start` si se pidio el 0).
    pub fn port(&self) -> u16 {
        self.inner.port.load(Ordering::Relaxed)
    }

    pub fn local_addr(&self) -> Option<SocketAddr> {
        self.inner.socket.read().ok()?.as_ref()?.local_addr().ok()
    }

    pub fn upstreams(&self) -> &[Upstream] {
        &self.inner.upstreams
    }

    /// Si las consultas sin respuesta local van a los upstreams.
    pub fn falls_back_to_upstream(&self) -> bool {
        self.inner.falls_back()
    }

    pub fn is_running(&self) -> bool {
        self.inner.running.load(Ordering::SeqCst)
    }

    // ---------------------------------------------------------- registros

    fn install_default_records(&self) {
        let _ = self.add_record("localhost", "A", "127.0.0.1");
        let _ = self.add_record("localhost", "AAAA", "::1");
    }

    /// Borra todo (y reinstala `localhost` si `keep_defaults`).
    pub fn clear_records(&self, keep_defaults: bool) {
        self.inner.records_mut().clear();
        if keep_defaults {
            self.install_default_records();
        }
    }

    /// Anade un registro con el TTL por defecto y clase IN.
    pub fn add_record(&self, name: &str, rtype: &str, value: impl Into<Json>) -> Result<Record, DnsError> {
        self.add_record_with(name, rtype, &value.into(), None, "IN")
    }

    /// Anade un registro con TTL y clase explicitos.
    pub fn add_record_with(
        &self,
        name: &str,
        rtype: &str,
        value: &Json,
        ttl: Option<u32>,
        rclass: &str,
    ) -> Result<Record, DnsError> {
        let rtype = parse_dns_type(rtype)?;
        let rdata = encode_rdata(rtype, value)?;
        self.insert(name, rtype, rdata, ttl, rclass)
    }

    /// Anade un registro con RDATA ya codificado.
    pub fn add_raw_record(
        &self,
        name: &str,
        rtype: &str,
        rdata: &[u8],
        ttl: Option<u32>,
        rclass: &str,
    ) -> Result<Record, DnsError> {
        let rtype = parse_dns_type(rtype)?;
        self.insert(name, rtype, rdata.to_vec(), ttl, rclass)
    }

    fn insert(
        &self,
        name: &str,
        rtype: u16,
        rdata: Vec<u8>,
        ttl: Option<u32>,
        rclass: &str,
    ) -> Result<Record, DnsError> {
        let normalized = normalize_name(name);
        if normalized.is_empty() {
            return err("record name cannot be empty");
        }
        encode_name(&normalized)?;
        let row = Record {
            name: normalized.clone(),
            rtype,
            rclass: parse_dns_class(rclass)?,
            ttl: ttl.unwrap_or(self.inner.ttl),
            rdata,
        };
        let mut records = self.inner.records_mut();
        let rows = records.entry(normalized).or_default();
        if !rows.contains(&row) {
            rows.push(row.clone());
        }
        Ok(row)
    }

    /// Quita registros por nombre y, opcionalmente, tipo/valor/clase.
    /// Devuelve cuantos se quitaron.
    pub fn remove_record(
        &self,
        name: &str,
        rtype: Option<&str>,
        value: Option<&Json>,
        rclass: Option<&str>,
    ) -> Result<usize, DnsError> {
        let normalized = normalize_name(name);
        let type_code = rtype.map(parse_dns_type).transpose()?;
        let class_code = rclass.map(parse_dns_class).transpose()?;
        let value_bytes = match (value, type_code) {
            (Some(v), Some(t)) => Some(encode_rdata(t, v)?),
            _ => None,
        };
        let mut records = self.inner.records_mut();
        let Some(rows) = records.get_mut(&normalized) else {
            return Ok(0);
        };
        let before = rows.len();
        rows.retain(|row| {
            type_code.is_some_and(|t| row.rtype != t)
                || class_code.is_some_and(|c| row.rclass != c)
                || value_bytes.as_ref().is_some_and(|v| &row.rdata != v)
        });
        let removed = before - rows.len();
        if rows.is_empty() {
            records.remove(&normalized);
        }
        Ok(removed)
    }

    /// Todos los registros, ordenados por nombre.
    pub fn list_records(&self) -> Vec<Record> {
        let records = self.inner.records.read().unwrap_or_else(|p| p.into_inner());
        let mut names: Vec<&String> = records.keys().collect();
        names.sort();
        names.into_iter().flat_map(|n| records[n].iter().cloned()).collect()
    }

    /// Carga registros desde un mapa `{nombre: {tipo: valor}}`.
    pub fn load_records(&self, records: &Json) -> Result<(), DnsError> {
        match records {
            Json::Null => Ok(()),
            Json::Object(entries) => {
                for (name, value) in entries {
                    self.load_named_records(name, value)?;
                }
                Ok(())
            }
            Json::Array(rows) => {
                for row in rows {
                    if !is_object(row) {
                        return err("list-style records must contain dict entries");
                    }
                    self.load_flat_record(row, None)?;
                }
                Ok(())
            }
            _ => err("records must be dict or list"),
        }
    }

    fn load_named_records(&self, name: &str, value: &Json) -> Result<(), DnsError> {
        let normalized = normalize_name(name);
        if normalized.is_empty() {
            return Ok(());
        }
        let has_type = |v: &Json| is_object(v) && (v.get("type").is_some() || v.get("rtype").is_some());
        if let Json::Object(entries) = value {
            if has_type(value) {
                return self.load_flat_record(value, Some(&normalized));
            }
            let default_ttl = value.get("ttl").filter(|t| !t.is_null());
            let default_class = obj_get(value, &["class", "rclass"])
                .cloned()
                .unwrap_or(Json::from("IN"));
            for (key, row_value) in entries {
                let type_text = key.to_ascii_uppercase();
                if matches!(type_text.as_str(), "TTL" | "CLASS" | "RCLASS" | "NAME") {
                    continue;
                }
                let known = type_code(&type_text).is_some()
                    || type_text.bytes().all(|b| b.is_ascii_digit())
                    || type_text.starts_with("TYPE");
                if !known {
                    continue;
                }
                let rows: Vec<&Json> = match row_value {
                    Json::Array(items) => items.iter().collect(),
                    other => vec![other],
                };
                for item in rows {
                    if has_type(item) {
                        self.load_flat_record(item, Some(&normalized))?;
                        continue;
                    }
                    let (mut ttl, mut class, mut payload) = (default_ttl, default_class.clone(), item);
                    if is_object(item) {
                        ttl = item.get("ttl").filter(|t| !t.is_null()).or(default_ttl);
                        if let Some(c) = obj_get(item, &["class", "rclass"]) {
                            class = c.clone();
                        }
                        payload = obj_get(item, &["value", "rdata"]).unwrap_or(item);
                        if item.get("value").is_none() && item.get("rdata").is_some() {
                            // `{"rdata": ...}` se trata como RDATA crudo.
                            payload = item;
                        }
                    }
                    let ttl = ttl.map(|t| json_u32(t, "ttl")).transpose()?;
                    self.add_record_with(&normalized, &type_text, payload, ttl, &json_text(&class)?)?;
                }
            }
            return Ok(());
        }
        let values: Vec<&Json> = match value {
            Json::Array(items) => items.iter().collect(),
            other => vec![other],
        };
        for item in values {
            if has_type(item) {
                self.load_flat_record(item, Some(&normalized))?;
                continue;
            }
            let guessed = guess_ip_type(item)?;
            self.add_record_with(&normalized, guessed, item, None, "IN")?;
        }
        Ok(())
    }

    fn load_flat_record(&self, row: &Json, default_name: Option<&str>) -> Result<(), DnsError> {
        let name = match row.get("name").filter(|n| !n.is_null()) {
            Some(n) => json_text(n)?,
            None => match default_name {
                Some(n) => n.to_string(),
                None => return err("record entry requires 'name'"),
            },
        };
        if name.is_empty() {
            return err("record entry requires 'name'");
        }
        let rtype = match obj_get(row, &["type", "rtype"]) {
            Some(Json::Int(n)) => n.to_string(),
            Some(other) => json_text(other)?,
            None => "A".to_string(),
        };
        let value = match row.get("value").filter(|v| !v.is_null()) {
            Some(v) => v.clone(),
            None => {
                if let Some(rdata) = row.get("rdata") {
                    obj! { "rdata" => rdata.clone() }
                } else if let Some(hex) = row.get("hex") {
                    obj! { "hex" => hex.clone() }
                } else if let Some(b64) = row.get("base64") {
                    obj! { "base64" => b64.clone() }
                } else {
                    return err(format!("record entry for '{name}' requires 'value' or 'rdata'"));
                }
            }
        };
        let ttl = row
            .get("ttl")
            .filter(|t| !t.is_null())
            .map(|t| json_u32(t, "ttl"))
            .transpose()?;
        let class = match obj_get(row, &["class", "rclass"]) {
            Some(Json::Int(n)) => n.to_string(),
            Some(other) => json_text(other)?,
            None => "IN".to_string(),
        };
        self.add_record_with(&name, &rtype, &value, ttl, &class)?;
        Ok(())
    }

    // ------------------------------------------------------------ consultas

    /// Responde un datagrama de forma sincrona (incluido el reenvio).
    /// `None` = no se responde (respuestas, basura).
    pub fn handle_packet(&self, data: &[u8]) -> Option<Vec<u8>> {
        self.inner.handle_packet(data)
    }

    /// Resuelve localmente una pregunta: `(rcode, respuestas)`.
    pub fn resolve(&self, name: &str, qtype: u16) -> (u16, Vec<Record>) {
        self.inner.resolve_questions(&[Question::new(name, qtype, QCLASS_IN)])
    }

    // -------------------------------------------------------------- servicio

    /// Abre el socket y atiende en un hilo propio.
    pub fn start(&self) -> std::io::Result<()> {
        let mut slot = self.thread.lock().unwrap_or_else(|p| p.into_inner());
        if slot.as_ref().is_some_and(|t| !t.is_finished()) {
            return Ok(());
        }
        let socket = self.inner.open_socket()?;
        self.inner.prepare_run();
        let inner = Arc::clone(&self.inner);
        let name = format!("wsbuilder-dns-{}:{}", self.inner.host, self.port());
        *slot = Some(thread::Builder::new().name(name).spawn(move || inner.serve(socket))?);
        Ok(())
    }

    /// Atiende en el hilo actual hasta `close()` desde otro hilo.
    pub fn serve_forever(&self) -> std::io::Result<()> {
        let socket = self.inner.open_socket()?;
        self.inner.prepare_run();
        Arc::clone(&self.inner).serve(socket);
        Ok(())
    }

    /// Para el servicio, cancela reenvios pendientes y cierra el socket.
    pub fn close(&self) {
        self.inner.running.store(false, Ordering::SeqCst);
        {
            let mut pool = self.inner.pool.lock().unwrap_or_else(|p| p.into_inner());
            pool.closed = true;
            pool.sender = None;
        }
        *self.inner.socket.write().unwrap_or_else(|p| p.into_inner()) = None;
        let handle = self.thread.lock().unwrap_or_else(|p| p.into_inner()).take();
        if let Some(handle) = handle {
            if handle.thread().id() != thread::current().id() {
                let _ = handle.join();
            }
        }
    }

    /// Consultas reenviadas en vuelo.
    pub fn pending_upstream(&self) -> usize {
        self.inner.pool.lock().map(|p| p.pending).unwrap_or(0)
    }
}

impl Drop for LocalDNSServer {
    fn drop(&mut self) {
        self.close();
    }
}

fn default_logger() -> &'static Logger {
    static LOGGER: OnceLock<Logger> = OnceLock::new();
    LOGGER.get_or_init(|| Logger::console(Level::Info))
}

impl Inner {
    fn records_mut(&self) -> std::sync::RwLockWriteGuard<'_, HashMap<String, Vec<Record>>> {
        self.records.write().unwrap_or_else(|p| p.into_inner())
    }

    fn falls_back(&self) -> bool {
        self.fallback_to_upstream.unwrap_or(!self.upstreams.is_empty())
    }

    fn warn(&self, event: &str, message: &str) {
        match &self.logger {
            Some(logger) => logger.warning(event, message),
            None => default_logger().warning(event, message),
        }
    }

    fn find_records(&self, name: &str) -> (String, Vec<Record>) {
        let normalized = normalize_name(name);
        let records = self.records.read().unwrap_or_else(|p| p.into_inner());
        if let Some(rows) = records.get(&normalized) {
            return (normalized, rows.clone());
        }
        let labels: Vec<&str> = normalized.split('.').collect();
        for index in 1..labels.len() {
            let wildcard = format!("*.{}", labels[index..].join("."));
            if let Some(rows) = records.get(&wildcard) {
                return (wildcard, rows.clone());
            }
        }
        (normalized, Vec::new())
    }

    fn resolve_single(&self, qname: &str, qtype: u16, qclass: u16, depth: u32) -> (bool, Vec<Record>) {
        let (name, mut rows) = self.find_records(qname);
        if rows.is_empty() {
            return (false, Vec::new());
        }
        if qclass != QCLASS_ANY {
            rows.retain(|r| r.rclass == qclass || r.rclass == QCLASS_ANY);
        }
        if rows.is_empty() {
            return (true, Vec::new());
        }
        let any = qtype == QTYPE_ANY;
        let mut matches: Vec<Record> = rows.iter().filter(|r| any || r.rtype == qtype).cloned().collect();
        let cnames: Vec<&Record> = rows.iter().filter(|r| r.rtype == QTYPE_CNAME).collect();
        if !any && qtype != QTYPE_CNAME && !cnames.is_empty() {
            matches.extend(cnames.iter().map(|r| (*r).clone()));
            if depth < 4 {
                for cname in &cnames {
                    let mut rdata = cname.rdata.clone();
                    rdata.push(0);
                    if let Ok((target, _)) = decode_name(&rdata, 0) {
                        let (_, chain) = self.resolve_single(&target, qtype, qclass, depth + 1);
                        matches.extend(chain);
                    }
                }
            }
        }
        let wildcard = name.starts_with("*.");
        let mut unique: Vec<Record> = Vec::with_capacity(matches.len());
        for mut row in matches {
            if wildcard && row.name == name {
                row.name = normalize_name(qname);
            }
            if !unique.contains(&row) {
                unique.push(row);
            }
        }
        (true, unique)
    }

    fn resolve_questions(&self, questions: &[Question]) -> (u16, Vec<Record>) {
        let mut answers = Vec::new();
        let (mut exists, mut unknown) = (false, false);
        for q in questions {
            let (found, rows) = self.resolve_single(&q.name, q.qtype, q.qclass, 0);
            if found {
                exists = true;
                answers.extend(rows);
            } else {
                unknown = true;
            }
        }
        if !answers.is_empty() {
            return (RCODE_NOERROR, answers);
        }
        if unknown && !exists {
            return (RCODE_NXDOMAIN, answers);
        }
        (RCODE_NOERROR, answers)
    }

    fn response_limit(&self, data: &[u8], offset: usize, header: &Header) -> usize {
        match edns_payload_size(data, offset, header) {
            None => DNS_UDP_MIN_PAYLOAD,
            Some(advertised) => (advertised as usize).min(self.max_udp_payload).max(DNS_UDP_MIN_PAYLOAD),
        }
    }

    fn servfail(&self, forward: &Forward) -> Vec<u8> {
        build_response(
            forward.txid,
            forward.flags,
            &forward.questions,
            &[],
            RCODE_SERVFAIL,
            false,
            true,
        )
    }

    /// `(respuesta, reenvio)`: una de las dos (o ninguna).
    fn prepare_response(&self, data: &[u8]) -> (Option<Vec<u8>>, Option<Forward>) {
        let Ok(header) = Header::parse(data) else {
            return (None, None);
        };
        if header.is_response() {
            return (None, None);
        }
        if header.qdcount != MAX_QUESTIONS {
            let formerr = build_response(header.id, header.flags, &[], &[], RCODE_FORMERR, false, false);
            return (Some(formerr), None);
        }
        let Ok((questions, offset)) = parse_questions(data, header.qdcount, 12) else {
            return (None, None);
        };
        let limit = self.response_limit(data, offset, &header);
        if header.flags & 0x7800 != 0 {
            let notimp = build_response(header.id, header.flags, &questions, &[], RCODE_NOTIMP, false, false);
            return (Some(truncate_response(&notimp, limit)), None);
        }
        let (rcode, answers) = self.resolve_questions(&questions);
        if answers.is_empty() && self.falls_back() {
            let forward = Forward {
                txid: header.id,
                flags: header.flags,
                questions,
                limit,
            };
            return (None, Some(forward));
        }
        let response = build_response(header.id, header.flags, &questions, &answers, rcode, true, false);
        (Some(truncate_response(&response, limit)), None)
    }

    fn forward_to_upstream(&self, data: &[u8]) -> Option<Vec<u8>> {
        if self.upstreams.is_empty() {
            return None;
        }
        let (txid, _, questions) = parse_query(data).ok()?;
        let mut buf = vec![0u8; 65535];
        for upstream in &self.upstreams {
            let bind: SocketAddr = if upstream.addr.is_ipv4() {
                (Ipv4Addr::UNSPECIFIED, 0).into()
            } else {
                (Ipv6Addr::UNSPECIFIED, 0).into()
            };
            let Ok(sock) = UdpSocket::bind(bind) else { continue };
            if sock.send_to(data, upstream.addr).is_err() {
                continue;
            }
            // Se descartan datagramas ajenos hasta agotar el plazo: un
            // paquete falsificado no hace perder la respuesta legitima.
            let deadline = Instant::now() + self.upstream_timeout;
            loop {
                let remaining = deadline.saturating_duration_since(Instant::now());
                if remaining.is_zero() || sock.set_read_timeout(Some(remaining)).is_err() {
                    break;
                }
                match sock.recv_from(&mut buf) {
                    Ok((n, from)) => {
                        if is_valid_upstream_response(&buf[..n], from, upstream, txid, &questions) {
                            return Some(buf[..n].to_vec());
                        }
                    }
                    Err(_) => break,
                }
            }
        }
        None
    }

    fn forward_response(&self, data: &[u8], forward: &Forward) -> Vec<u8> {
        let response = self.forward_to_upstream(data).unwrap_or_else(|| self.servfail(forward));
        truncate_response(&response, forward.limit)
    }

    fn handle_packet(&self, data: &[u8]) -> Option<Vec<u8>> {
        match self.prepare_response(data) {
            (_, Some(forward)) => Some(self.forward_response(data, &forward)),
            (response, None) => response,
        }
    }

    fn send(&self, response: &[u8], addr: SocketAddr) {
        let socket = self.socket.read().ok().and_then(|s| s.clone());
        let Some(socket) = socket else { return };
        if response.is_empty() {
            return;
        }
        if let Err(e) = socket.send_to(response, addr) {
            if self.running.load(Ordering::SeqCst) {
                self.warn("dns.send_error", &format!("DNS response to {addr} not sent: {e}"));
            }
        }
    }

    fn release(&self) {
        let mut pool = self.pool.lock().unwrap_or_else(|p| p.into_inner());
        pool.pending = pool.pending.saturating_sub(1);
    }

    fn forward_in_background(self: &Arc<Self>, data: Vec<u8>, addr: SocketAddr, forward: Forward) {
        let mut pool = self.pool.lock().unwrap_or_else(|p| p.into_inner());
        if pool.closed {
            return;
        }
        if pool.pending >= self.max_pending_upstream {
            drop(pool);
            self.send(&truncate_response(&self.servfail(&forward), forward.limit), addr);
            return;
        }
        if pool.sender.is_none() {
            pool.sender = Some(self.spawn_pool());
        }
        pool.pending += 1;
        let sent = pool
            .sender
            .as_ref()
            .is_some_and(|tx| tx.send(Job { data, addr, forward }).is_ok());
        if !sent {
            pool.pending -= 1;
        }
    }

    fn spawn_pool(self: &Arc<Self>) -> mpsc::Sender<Job> {
        let (tx, rx) = mpsc::channel::<Job>();
        let rx = Arc::new(Mutex::new(rx));
        for index in 0..self.upstream_workers {
            let inner = Arc::clone(self);
            let rx = Arc::clone(&rx);
            let name = format!("wsbuilder-dns-upstream-{}-{index}", self.port.load(Ordering::Relaxed));
            let spawned = thread::Builder::new().name(name).spawn(move || loop {
                let job = match rx.lock() {
                    Ok(guard) => guard.recv(),
                    Err(_) => break,
                };
                let Ok(job) = job else { break };
                let cancelled = inner.pool.lock().map(|p| p.closed).unwrap_or(true);
                if !cancelled {
                    let outcome = catch_unwind(AssertUnwindSafe(|| inner.forward_response(&job.data, &job.forward)));
                    match outcome {
                        Ok(response) => inner.send(&response, job.addr),
                        Err(_) => inner.warn("dns.upstream_error", "DNS upstream forward failed"),
                    }
                }
                inner.release();
            });
            if spawned.is_err() {
                self.warn("dns.upstream_error", "cannot start DNS upstream worker");
            }
        }
        tx
    }

    fn open_socket(&self) -> std::io::Result<Arc<UdpSocket>> {
        if let Some(existing) = self.socket.read().ok().and_then(|s| s.clone()) {
            return Ok(existing);
        }
        let port = self.port.load(Ordering::Relaxed);
        let socket = UdpSocket::bind((self.host.as_str(), port))?;
        socket.set_read_timeout(Some(Duration::from_millis(200)))?;
        if let Ok(addr) = socket.local_addr() {
            self.port.store(addr.port(), Ordering::Relaxed);
        }
        let socket = Arc::new(socket);
        *self.socket.write().unwrap_or_else(|p| p.into_inner()) = Some(Arc::clone(&socket));
        Ok(socket)
    }

    fn prepare_run(&self) {
        self.pool.lock().unwrap_or_else(|p| p.into_inner()).closed = false;
        self.running.store(true, Ordering::SeqCst);
    }

    fn serve(self: Arc<Self>, socket: Arc<UdpSocket>) {
        let mut buf = vec![0u8; 4096];
        while self.running.load(Ordering::SeqCst) {
            let (n, addr) = match socket.recv_from(&mut buf) {
                Ok(pair) => pair,
                Err(e) if matches!(e.kind(), std::io::ErrorKind::WouldBlock | std::io::ErrorKind::TimedOut) => continue,
                Err(e) => {
                    if !self.running.load(Ordering::SeqCst) {
                        break;
                    }
                    // Errores por datagrama (ICMP, etc.) no paran el servicio.
                    self.warn("dns.recv_error", &format!("DNS receive failed: {e}"));
                    continue;
                }
            };
            let data = buf[..n].to_vec();
            let prepared = catch_unwind(AssertUnwindSafe(|| self.prepare_response(&data)));
            match prepared {
                Ok((_, Some(forward))) => self.forward_in_background(data, addr, forward),
                Ok((Some(response), None)) => self.send(&response, addr),
                // Un datagrama malformado nunca termina el bucle.
                _ => {}
            }
        }
        self.running.store(false, Ordering::SeqCst);
    }
}

// -------------------------------------------------------------------- cliente

/// Pregunta `name`/`qtype` a un servidor DNS por UDP (cliente minimo).
pub fn query(server: SocketAddr, name: &str, qtype: u16, timeout: Duration) -> Result<Message, DnsError> {
    let mut id = [0u8; 2];
    random_bytes(&mut id);
    let txid = u16::from_be_bytes(id);
    let packet = build_query(name, qtype, txid, true)?;
    let bind: SocketAddr = if server.is_ipv4() {
        (Ipv4Addr::UNSPECIFIED, 0).into()
    } else {
        (Ipv6Addr::UNSPECIFIED, 0).into()
    };
    let io = |e: std::io::Error| DnsError(format!("DNS query failed: {e}"));
    let sock = UdpSocket::bind(bind).map_err(io)?;
    sock.send_to(&packet, server).map_err(io)?;
    let deadline = Instant::now() + timeout;
    let expected = vec![Question::new(name, qtype, QCLASS_IN)];
    let mut buf = vec![0u8; 65535];
    loop {
        let remaining = deadline.saturating_duration_since(Instant::now());
        if remaining.is_zero() {
            return err("DNS query timed out");
        }
        sock.set_read_timeout(Some(remaining)).map_err(io)?;
        let (n, from) = match sock.recv_from(&mut buf) {
            Ok(pair) => pair,
            Err(e) if matches!(e.kind(), std::io::ErrorKind::WouldBlock | std::io::ErrorKind::TimedOut) => {
                return err("DNS query timed out")
            }
            Err(e) => return Err(io(e)),
        };
        if !same_upstream_endpoint(server, from) {
            continue;
        }
        if let Ok(message) = Message::parse(&buf[..n]) {
            if message.header.id == txid && message.header.is_response() && message.questions == expected {
                return Ok(message);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn query_packet(name: &str, qtype: u16, txid: u16) -> Vec<u8> {
        build_query(name, qtype, txid, true).unwrap()
    }

    fn ask(dns: &LocalDNSServer, name: &str, qtype: u16, txid: u16) -> (Vec<u8>, Message) {
        let raw = dns.handle_packet(&query_packet(name, qtype, txid)).unwrap();
        let msg = Message::parse(&raw).unwrap();
        (raw, msg)
    }

    fn with_counts(mut packet: Vec<u8>, qdcount: Option<u16>, arcount: Option<u16>) -> Vec<u8> {
        if let Some(q) = qdcount {
            packet[4..6].copy_from_slice(&q.to_be_bytes());
        }
        if let Some(a) = arcount {
            packet[10..12].copy_from_slice(&a.to_be_bytes());
        }
        packet
    }

    fn as_response(mut packet: Vec<u8>) -> Vec<u8> {
        packet[2] |= 0x80;
        packet
    }

    fn txt_values(letters: &str) -> Json {
        Json::Array(letters.chars().map(|c| Json::from(c.to_string().repeat(250))).collect())
    }

    fn opt_record(size: u16) -> Vec<u8> {
        let mut out = vec![0u8];
        out.extend_from_slice(&QTYPE_OPT.to_be_bytes());
        out.extend_from_slice(&size.to_be_bytes());
        out.extend_from_slice(&[0; 6]);
        out
    }

    #[test]
    fn localhost_records_and_nxdomain() {
        let dns = LocalDNSServer::new("127.0.0.1", 0);
        let (_, msg) = ask(&dns, "localhost", QTYPE_A, 0x1234);
        assert_eq!(msg.header.id, 0x1234);
        assert_eq!(msg.rcode(), RCODE_NOERROR);
        assert_eq!(msg.answers.len(), 1);
        assert_eq!(msg.answers[0].rdata, vec![127, 0, 0, 1]);
        assert_eq!(msg.answers[0].ttl, 60);
        assert!(msg.header.flags & 0x0400 != 0, "authoritative");
        let (_, msg) = ask(&dns, "LOCALHOST.", QTYPE_AAAA, 1);
        assert_eq!(msg.answers[0].rdata, Ipv6Addr::LOCALHOST.octets().to_vec());
        let (_, msg) = ask(&dns, "unknown.local", QTYPE_A, 2);
        assert_eq!(msg.rcode(), RCODE_NXDOMAIN);
        assert!(msg.answers.is_empty());
    }

    #[test]
    fn structured_numeric_wildcard_and_cname_records() {
        let dns = LocalDNSServer::new("127.0.0.1", 0)
            .ttl(120)
            .records(&obj! {
                "example.local" => obj! {
                    "A" => "10.10.0.10",
                    "TXT" => "hello",
                    "MX" => obj! { "preference" => 5, "exchange" => "mail.example.local" },
                    "SRV" => obj! { "priority" => 1, "weight" => 10, "port" => 8080, "target" => "svc.example.local" },
                },
                "*.dev.local" => obj! { "A" => "127.0.0.2" },
                "api.dev.local" => obj! { "CNAME" => "target.dev.local" },
                "target.dev.local" => obj! { "A" => "10.20.30.40" },
            })
            .unwrap()
            .records(&Json::Array(vec![
                obj! { "name" => "bin.local", "type" => "TYPE65280", "hex" => "a1b2c3d4" },
            ]))
            .unwrap();
        let (_, mx) = ask(&dns, "example.local", QTYPE_MX, 1);
        assert_eq!((mx.answers.len(), mx.answers[0].ttl), (1, 120));
        assert_eq!(&mx.answers[0].rdata[..2], b"\x00\x05");
        let (_, txt) = ask(&dns, "example.local", QTYPE_TXT, 2);
        assert_eq!(txt.answers[0].rdata, b"\x05hello");
        let (_, srv) = ask(&dns, "example.local", QTYPE_SRV, 3);
        assert_eq!(&srv.answers[0].rdata[..6], b"\x00\x01\x00\x0a\x1f\x90");
        let (_, raw) = ask(&dns, "bin.local", 65280, 4);
        assert_eq!(raw.answers[0].rdata, vec![0xa1, 0xb2, 0xc3, 0xd4]);
        let (_, wild) = ask(&dns, "x.dev.local", QTYPE_A, 5);
        assert_eq!(wild.answers.len(), 1);
        assert_eq!(wild.answers[0].name, "x.dev.local");
        assert_eq!(wild.answers[0].rdata, vec![127, 0, 0, 2]);
        let (_, cname) = ask(&dns, "api.dev.local", QTYPE_A, 6);
        let types: Vec<u16> = cname.answers.iter().map(|a| a.rtype).collect();
        assert!(types.contains(&QTYPE_CNAME) && types.contains(&QTYPE_A));
        let (_, any) = ask(&dns, "example.local", QTYPE_ANY, 7);
        assert_eq!(any.answers.len(), 4);

        assert_eq!(dns.remove_record("example.local", Some("TXT"), None, None).unwrap(), 1);
        assert_eq!(
            dns.remove_record("example.local", Some("A"), Some(&Json::from("1.1.1.1")), None)
                .unwrap(),
            0
        );
        let (_, gone) = ask(&dns, "example.local", QTYPE_TXT, 8);
        assert_eq!((gone.rcode(), gone.answers.len()), (RCODE_NOERROR, 0));
        dns.clear_records(true);
        assert_eq!(dns.list_records().len(), 2);
    }

    #[test]
    fn rdata_encoders_match_expected_bytes() {
        let soa = encode_rdata(QTYPE_SOA, &obj! { "mname" => "ns.a", "rname" => "h.a" }).unwrap();
        assert_eq!(soa.len(), 6 + 5 + 20);
        assert_eq!(&soa[soa.len() - 4..], &60u32.to_be_bytes());
        let caa = encode_rdata(QTYPE_CAA, &Json::from("letsencrypt.org")).unwrap();
        assert_eq!(&caa[..7], b"\x00\x05issue");
        let mx = encode_rdata(QTYPE_MX, &Json::from("mail.a")).unwrap();
        assert_eq!(&mx[..2], &10u16.to_be_bytes());
        let ds = encode_rdata(QTYPE_DS, &obj! { "key_tag" => 1, "digest" => "ab cd" }).unwrap();
        assert_eq!(ds, vec![0, 1, 8, 2, 0xab, 0xcd]);
        let key = encode_rdata(QTYPE_DNSKEY, &obj! { "public_key" => "0xff00" }).unwrap();
        assert_eq!(key, vec![1, 0, 3, 8, 0xff, 0]);
        let uri = encode_rdata(
            QTYPE_URI,
            &Json::Array(vec![Json::from(1), Json::from(2), Json::from("x")]),
        )
        .unwrap();
        assert_eq!(uri, vec![0, 1, 0, 2, b'x']);
        let naptr = encode_rdata(QTYPE_NAPTR, &obj! { "order" => 1, "flags" => "U" }).unwrap();
        assert_eq!(naptr, vec![0, 1, 0, 0, 1, b'U', 0, 0, 0]);
        assert!(encode_rdata(QTYPE_A, &Json::from("300.1.1.1")).is_err());
        assert!(encode_rdata(QTYPE_SRV, &obj! { "port" => 1 }).is_err());
        assert!(encode_rdata(QTYPE_MX, &obj! { "preference" => 70000, "exchange" => "a" }).is_err());
        assert!(encode_rdata(QTYPE_TXT, &Json::from("x".repeat(256))).is_err());
        assert_eq!(parse_dns_type("type65280").unwrap(), 65280);
        assert!(parse_dns_type("TYPE70000").is_err());
        assert_eq!(parse_dns_class("ch").unwrap(), QCLASS_CH);
    }

    #[test]
    fn names_punycode_and_malformed_packets() {
        assert_eq!(punycode_encode("bücher").unwrap(), "bcher-kva");
        assert_eq!(punycode_encode("münchen").unwrap(), "mnchen-3ya");
        assert_eq!(
            encode_name("Bücher.Example.").unwrap(),
            b"\x0dxn--bcher-kva\x07example\x00"
        );
        assert!(encode_name(&"a".repeat(64)).is_err());
        let dns = LocalDNSServer::new("127.0.0.1", 0);
        let header = query_packet("x.local", 1, 0x8888)[..12].to_vec();
        let mut reserved = header.clone();
        reserved.push(0x40);
        reserved.extend_from_slice(&[b'a'; 64]);
        reserved.extend_from_slice(b"\x00\x00\x01\x00\x01");
        assert!(dns.handle_packet(&reserved).is_none());
        let mut oversized = header.clone();
        for letter in b"abcd" {
            oversized.push(63);
            oversized.extend_from_slice(&[*letter; 63]);
        }
        oversized.extend_from_slice(b"\x00\x00\x01\x00\x01");
        assert!(dns.handle_packet(&oversized).is_none());
        let mut looped = header;
        looped.extend_from_slice(b"\xc0\x0c\x00\x01\x00\x01");
        assert!(dns.handle_packet(&looped).is_none());
        assert!(dns.handle_packet(b"short").is_none());
    }

    #[test]
    fn hardening_formerr_truncation_and_edns() {
        let dns = LocalDNSServer::new("127.0.0.1", 0);
        let query = query_packet("localhost", 1, 0x1201);
        let mut many = query[..12].to_vec();
        for _ in 0..600 {
            many.extend_from_slice(&query[12..]);
        }
        for packet in [
            with_counts(many, Some(600), None),
            with_counts(query[..12].to_vec(), Some(0), None),
        ] {
            let raw = dns.handle_packet(&packet).unwrap();
            let msg = Message::parse(&raw).unwrap();
            assert_eq!((msg.rcode(), raw.len(), msg.header.id), (RCODE_FORMERR, 12, 0x1201));
        }
        let response = as_response(with_counts(query_packet("localhost", 1, 0x1202), Some(2), None));
        assert!(dns.handle_packet(&response).is_none());
        let mut notimp = query_packet("localhost", 1, 3);
        notimp[2] |= 0x10; // opcode 2 (STATUS)
        assert_eq!(
            Message::parse(&dns.handle_packet(&notimp).unwrap()).unwrap().rcode(),
            RCODE_NOTIMP
        );

        let big = LocalDNSServer::new("127.0.0.1", 0)
            .records(&obj! { "big.local" => obj! { "TXT" => txt_values("abcde") } })
            .unwrap();
        let (raw, msg) = ask(&big, "big.local", QTYPE_TXT, 0x1203);
        assert!(raw.len() <= 512 && msg.truncated());
        assert_eq!((msg.answers.len(), msg.questions.len()), (0, 1));
        let (_, small) = ask(&big, "localhost", 1, 0x1204);
        assert!(!small.truncated() && small.answers.len() == 1);

        let four = LocalDNSServer::new("127.0.0.1", 0)
            .records(&obj! { "big.local" => obj! { "TXT" => txt_values("abcd") } })
            .unwrap();
        let mut edns = with_counts(query_packet("big.local", 16, 0x1205), None, Some(1));
        edns.extend_from_slice(&opt_record(4096));
        let raw = four.handle_packet(&edns).unwrap();
        let msg = Message::parse(&raw).unwrap();
        assert!(!msg.truncated() && msg.answers.len() == 4 && raw.len() <= 1232);
        let capped = LocalDNSServer::new("127.0.0.1", 0)
            .max_udp_payload(512)
            .records(&obj! { "big.local" => obj! { "TXT" => txt_values("abcd") } })
            .unwrap();
        let raw = capped.handle_packet(&edns).unwrap();
        assert!(raw.len() <= 512 && Message::parse(&raw).unwrap().truncated());
    }

    #[test]
    fn upstream_validation_and_unreachable_servfail() {
        let upstream = normalize_upstream("192.0.2.53").unwrap();
        assert_eq!(upstream.addr, "192.0.2.53:53".parse().unwrap());
        assert_eq!(normalize_upstream("[::1]:5353").unwrap().port, 5353);
        assert_eq!(normalize_upstream("127.0.0.1:5300").unwrap().port, 5300);
        assert!(normalize_upstream("  ").is_err());
        let query = query_packet("example.local", 1, 0x9090);
        let (txid, _, questions) = parse_query(&query).unwrap();
        let ok_from: SocketAddr = "192.0.2.53:53".parse().unwrap();
        let valid = as_response(query.clone());
        assert!(is_valid_upstream_response(&valid, ok_from, &upstream, txid, &questions));
        assert!(!is_valid_upstream_response(
            &valid,
            "198.51.100.53:53".parse().unwrap(),
            &upstream,
            txid,
            &questions
        ));
        assert!(!is_valid_upstream_response(
            &query, ok_from, &upstream, txid, &questions
        ));
        let wrong_id = as_response(query_packet("example.local", 1, 0x9191));
        assert!(!is_valid_upstream_response(
            &wrong_id, ok_from, &upstream, txid, &questions
        ));
        let wrong_q = as_response(query_packet("other.local", 1, 0x9090));
        assert!(!is_valid_upstream_response(
            &wrong_q, ok_from, &upstream, txid, &questions
        ));
        let mapped: SocketAddr = "[::ffff:192.0.2.53]:53".parse().unwrap();
        assert!(same_upstream_endpoint(upstream.addr, mapped));

        let dns = LocalDNSServer::new("127.0.0.1", 0)
            .upstream("127.0.0.1:1")
            .unwrap()
            .upstream_timeout(0.05);
        assert!(dns.falls_back_to_upstream());
        let (_, msg) = ask(&dns, "unknown.upstream.local", 1, 0x7777);
        assert_eq!((msg.rcode(), msg.answers.len()), (RCODE_SERVFAIL, 0));
        assert!(msg.header.flags & 0x0080 != 0, "RA");
        let (_, local) = ask(&dns, "localhost", 1, 0x7778);
        assert_eq!(local.rcode(), RCODE_NOERROR);
    }
}
