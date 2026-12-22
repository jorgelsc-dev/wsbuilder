//! mDNS / DNS-SD (RFC 6762 / RFC 6763) escrito desde cero (probado contra
//! zeroconf en ambos sentidos).
//!
//! - Sockets multicast `224.0.0.251:5353` y `[ff02::fb]:5353` compartidos con
//!   otros responders del host (`SO_REUSEADDR` + `SO_REUSEPORT`, por FFI a
//!   la libc que ya enlaza `std`; sin crates).
//! - Publicacion: probing (3 sondas cada 250 ms), deteccion de conflictos
//!   (error o renombrado `nombre-2`, como zeroconf), anuncios (2, separados
//!   1 s) y despedidas con TTL 0 al retirar o cerrar.
//! - Respuestas: PTR del tipo, SRV/TXT de la instancia, A/AAAA del host,
//!   enumeracion `_services._dns-sd._udp.local.`, registros adicionales,
//!   supresion por respuestas conocidas y limite de 1 s por registro.
//!   Consultas "legacy" (puerto origen distinto de 5353) reciben unicast.
//! - Cache con TTL y bit cache-flush; resolucion y descubrimiento leen de
//!   ella y despiertan con cada respuesta (Condvar).

use std::collections::HashMap;
use std::fmt;
use std::hash::{Hash, Hasher};
use std::net::{IpAddr, Ipv4Addr, Ipv6Addr, SocketAddr, SocketAddrV6, UdpSocket};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Condvar, Mutex, MutexGuard};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

use crate::crypto::random_bytes;
use crate::dns::{
    to_ascii_label, Header, FLAG_QR, QCLASS_ANY, QCLASS_IN, QTYPE_A, QTYPE_AAAA, QTYPE_ANY, QTYPE_PTR, QTYPE_SRV,
    QTYPE_TXT,
};
use crate::json::Json;
use crate::obj;

pub const MDNS_PORT: u16 = 5353;
pub const MDNS_ADDR_V4: Ipv4Addr = Ipv4Addr::new(224, 0, 0, 251);
pub const MDNS_ADDR_V6: Ipv6Addr = Ipv6Addr::new(0xff02, 0, 0, 0, 0, 0, 0, 0xfb);
pub const DEFAULT_SERVICE_TYPE: &str = "_http._tcp.local.";
/// Nombre para enumerar tipos de servicio (RFC 6763 9).
pub const SERVICES_META_QUERY: &str = "_services._dns-sd._udp.local.";

/// TTL de registros de host (A/AAAA/SRV), como zeroconf.
const HOST_TTL: u32 = 120;
/// TTL del resto (PTR/TXT).
const OTHER_TTL: u32 = 4500;
const CACHE_FLUSH: u16 = 0x8000;
const PROBE_INTERVAL: Duration = Duration::from_millis(250);
const MIN_MULTICAST_INTERVAL: Duration = Duration::from_secs(1);
const PROBE_DEFENSE_INTERVAL: Duration = Duration::from_millis(250);
const MAX_PACKET: usize = 9000;

// ------------------------------------------------------------------ errores

/// Errores de mDNS.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum MdnsError {
    /// Argumento invalido.
    Invalid(String),
    /// Otro equipo ya usa el nombre (`NonUniqueNameException`).
    NonUniqueName(String),
    /// Fallo de sockets.
    Io(String),
}

impl fmt::Display for MdnsError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            MdnsError::Invalid(m) | MdnsError::Io(m) => f.write_str(m),
            MdnsError::NonUniqueName(n) => write!(f, "name already in use on the network: {n}"),
        }
    }
}

impl std::error::Error for MdnsError {}

fn invalid<T>(message: impl Into<String>) -> Result<T, MdnsError> {
    Err(MdnsError::Invalid(message.into()))
}

// ---------------------------------------------------------------- validacion

fn is_dns_label(label: &str) -> bool {
    let b = label.as_bytes();
    !b.is_empty()
        && b.len() <= 63
        && b.iter()
            .all(|c| c.is_ascii_lowercase() || c.is_ascii_digit() || *c == b'-')
        && b[0] != b'-'
        && b[b.len() - 1] != b'-'
}

/// `_http._tcp` -> `_http._tcp.local.` (validado).
pub fn normalize_service_type(value: &str) -> Result<String, MdnsError> {
    let mut value = value.trim().to_lowercase().trim_end_matches('.').to_string();
    if value.matches('.').count() == 1 {
        value.push_str(".local");
    }
    let parts: Vec<&str> = value.split('.').collect();
    let shape_ok = parts.len() == 3
        && parts[0].len() > 1
        && parts[0].starts_with('_')
        && parts[0][1..]
            .bytes()
            .all(|c| c.is_ascii_lowercase() || c.is_ascii_digit() || c == b'-')
        && (parts[1] == "_tcp" || parts[1] == "_udp")
        && parts[2] == "local";
    if !shape_ok {
        return invalid("service_type must be _service._tcp.local. or _service._udp.local.");
    }
    let label = &parts[0][1..];
    if label.len() > 15
        || !label.bytes().any(|c| c.is_ascii_lowercase())
        || label.starts_with('-')
        || label.ends_with('-')
        || label.contains("--")
    {
        return invalid("invalid DNS-SD service label");
    }
    Ok(value + ".")
}

/// Instancia (sin el tipo) de un nombre corto o completo.
fn instance_of(name: &str, service_type: &str) -> Result<String, MdnsError> {
    let mut name = name.trim().to_string();
    let suffix = format!(".{service_type}");
    if name.to_lowercase().ends_with(&suffix) {
        name.truncate(name.len() - suffix.len());
    }
    if name.is_empty() || name.len() > 63 {
        return invalid("service instance name must contain 1 to 63 UTF-8 bytes");
    }
    Ok(name)
}

/// Nombre completo `Instancia._http._tcp.local.`.
pub fn normalize_service_name(name: &str, service_type: &str) -> Result<String, MdnsError> {
    Ok(format!("{}.{service_type}", instance_of(name, service_type)?))
}

/// Nombre de host `.local.` (por defecto el del sistema).
pub fn normalize_hostname(value: Option<&str>) -> Result<String, MdnsError> {
    let raw = match value {
        Some(v) => v.to_string(),
        None => sys::hostname().split('.').next().unwrap_or("localhost").to_string(),
    };
    let mut value = raw.trim().trim_end_matches('.').to_lowercase();
    if !value.contains('.') {
        value.push_str(".local");
    }
    if !value.ends_with(".local") {
        return invalid("hostname must belong to .local");
    }
    let mut encoded = Vec::new();
    for label in value.split('.') {
        match to_ascii_label(label) {
            Ok(l) if is_dns_label(&l) => encoded.push(l),
            _ => return invalid("invalid mDNS hostname"),
        }
    }
    if encoded.iter().map(|l| l.len() + 1).sum::<usize>() + 1 > 255 {
        return invalid("invalid mDNS hostname");
    }
    Ok(encoded.join(".") + ".")
}

/// IPs unicast concretas, sin duplicados (acepta `fe80::1%eth0`).
pub fn parse_addresses(values: &[&str]) -> Result<Vec<IpAddr>, MdnsError> {
    let mut out: Vec<IpAddr> = Vec::new();
    for value in values {
        let text = value.trim();
        let text = text.split('%').next().unwrap_or(text);
        let Ok(ip) = text.parse::<IpAddr>() else {
            return invalid(format!("'{value}' does not appear to be an IPv4 or IPv6 address"));
        };
        if ip.is_unspecified() || ip.is_multicast() {
            return invalid("advertised addresses must be concrete unicast IP addresses");
        }
        if !out.contains(&ip) {
            out.push(ip);
        }
    }
    if out.is_empty() {
        return invalid("at least one advertised IP address is required");
    }
    Ok(out)
}

/// Propiedades TXT: claves ASCII imprimibles sin `=`, unicas sin mayusculas.
pub type Properties = Vec<(Vec<u8>, Option<Vec<u8>>)>;

fn validate_properties(values: &Properties) -> Result<(), MdnsError> {
    let mut seen: Vec<Vec<u8>> = Vec::new();
    for (key, value) in values {
        if key.is_empty() || key.contains(&b'=') || key.iter().any(|b| !(0x20..=0x7E).contains(b)) {
            return invalid("TXT keys must be nonempty printable ASCII without '='");
        }
        if key.len() + value.as_ref().map_or(0, |v| 1 + v.len()) > 255 {
            return invalid("TXT segment too long (>255 bytes)");
        }
        let lower = key.to_ascii_lowercase();
        if seen.contains(&lower) {
            return invalid("TXT keys must be unique ignoring case");
        }
        seen.push(lower);
    }
    Ok(())
}

fn validate_timeout(seconds: f64) -> Result<Duration, MdnsError> {
    if !seconds.is_finite() || seconds <= 0.0 {
        return invalid("timeout must be a positive finite number of seconds");
    }
    Ok(Duration::from_secs_f64(seconds))
}

// -------------------------------------------------------------------- nombres

/// Nombre DNS como etiquetas crudas (las instancias DNS-SD admiten puntos y
/// UTF-8); compara sin distinguir mayusculas ASCII.
#[derive(Debug, Clone)]
struct Name(Vec<Vec<u8>>);

impl Name {
    fn dotted(text: &str) -> Name {
        Name(
            text.split('.')
                .filter(|l| !l.is_empty())
                .map(|l| l.as_bytes().to_vec())
                .collect(),
        )
    }

    fn instance(instance: &str, service_type: &str) -> Name {
        let mut labels = vec![instance.as_bytes().to_vec()];
        labels.extend(Name::dotted(service_type).0);
        Name(labels)
    }

    fn display(&self) -> String {
        let mut out = self
            .0
            .iter()
            .map(|l| String::from_utf8_lossy(l))
            .collect::<Vec<_>>()
            .join(".");
        out.push('.');
        out
    }

    fn encode(&self, out: &mut Vec<u8>) {
        for label in &self.0 {
            out.push(label.len().min(63) as u8);
            out.extend_from_slice(&label[..label.len().min(63)]);
        }
        out.push(0);
    }

    fn read(data: &[u8], mut offset: usize) -> Option<(Name, usize)> {
        let (mut labels, mut next, mut jumped, mut hops, mut size) = (Vec::new(), offset, false, 0, 1);
        loop {
            let length = *data.get(offset)? as usize;
            if length == 0 {
                if !jumped {
                    next = offset + 1;
                }
                return Some((Name(labels), next));
            }
            if length & 0xC0 == 0xC0 {
                let pointer = ((length & 0x3F) << 8) | *data.get(offset + 1)? as usize;
                if pointer >= data.len() || hops >= 20 {
                    return None;
                }
                if !jumped {
                    next = offset + 2;
                }
                jumped = true;
                hops += 1;
                offset = pointer;
                continue;
            }
            if length & 0xC0 != 0 {
                return None;
            }
            let label = data.get(offset + 1..offset + 1 + length)?;
            size += length + 1;
            if size > 255 {
                return None;
            }
            labels.push(label.to_vec());
            offset += 1 + length;
            if !jumped {
                next = offset;
            }
        }
    }
}

impl PartialEq for Name {
    fn eq(&self, other: &Name) -> bool {
        self.0.len() == other.0.len() && self.0.iter().zip(&other.0).all(|(a, b)| a.eq_ignore_ascii_case(b))
    }
}

impl Eq for Name {}

impl Hash for Name {
    fn hash<H: Hasher>(&self, state: &mut H) {
        for label in &self.0 {
            label.to_ascii_lowercase().hash(state);
        }
    }
}

// ----------------------------------------------------------------- registros

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
enum RData {
    Ptr(Name),
    Srv {
        priority: u16,
        weight: u16,
        port: u16,
        target: Name,
    },
    Txt(Vec<Vec<u8>>),
    A(Ipv4Addr),
    Aaaa(Ipv6Addr),
    Other(Vec<u8>),
}

impl RData {
    fn encode(&self, out: &mut Vec<u8>) {
        match self {
            RData::Ptr(name) => name.encode(out),
            RData::Srv {
                priority,
                weight,
                port,
                target,
            } => {
                out.extend_from_slice(&priority.to_be_bytes());
                out.extend_from_slice(&weight.to_be_bytes());
                out.extend_from_slice(&port.to_be_bytes());
                target.encode(out);
            }
            RData::Txt(segments) => {
                for s in segments {
                    out.push(s.len().min(255) as u8);
                    out.extend_from_slice(&s[..s.len().min(255)]);
                }
            }
            RData::A(ip) => out.extend_from_slice(&ip.octets()),
            RData::Aaaa(ip) => out.extend_from_slice(&ip.octets()),
            RData::Other(raw) => out.extend_from_slice(raw),
        }
    }

    fn parse(data: &[u8], rtype: u16, start: usize, len: usize) -> Option<RData> {
        let raw = data.get(start..start + len)?;
        Some(match rtype {
            QTYPE_PTR => RData::Ptr(Name::read(data, start)?.0),
            QTYPE_SRV if len >= 7 => RData::Srv {
                priority: u16::from_be_bytes([raw[0], raw[1]]),
                weight: u16::from_be_bytes([raw[2], raw[3]]),
                port: u16::from_be_bytes([raw[4], raw[5]]),
                target: Name::read(data, start + 6)?.0,
            },
            QTYPE_TXT => {
                let (mut segments, mut i) = (Vec::new(), 0);
                while i < raw.len() {
                    let n = raw[i] as usize;
                    segments.push(raw.get(i + 1..i + 1 + n)?.to_vec());
                    i += 1 + n;
                }
                RData::Txt(segments)
            }
            QTYPE_A if len == 4 => RData::A(Ipv4Addr::new(raw[0], raw[1], raw[2], raw[3])),
            QTYPE_AAAA if len == 16 => {
                let mut o = [0u8; 16];
                o.copy_from_slice(raw);
                RData::Aaaa(Ipv6Addr::from(o))
            }
            _ => RData::Other(raw.to_vec()),
        })
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct MdnsRecord {
    name: Name,
    rtype: u16,
    unique: bool,
    ttl: u32,
    rdata: RData,
}

type RecordKey = (Name, u16, RData);

impl MdnsRecord {
    fn key(&self) -> RecordKey {
        (self.name.clone(), self.rtype, self.rdata.clone())
    }

    fn encode(&self, out: &mut Vec<u8>, ttl: u32, flush: bool) {
        self.name.encode(out);
        out.extend_from_slice(&self.rtype.to_be_bytes());
        let class = QCLASS_IN | if flush && self.unique { CACHE_FLUSH } else { 0 };
        out.extend_from_slice(&class.to_be_bytes());
        out.extend_from_slice(&ttl.to_be_bytes());
        let mut rdata = Vec::new();
        self.rdata.encode(&mut rdata);
        out.extend_from_slice(&(rdata.len() as u16).to_be_bytes());
        out.extend_from_slice(&rdata);
    }
}

struct Packet {
    header: Header,
    questions: Vec<(Name, u16, u16)>,
    answers: Vec<MdnsRecord>,
    authorities: Vec<MdnsRecord>,
    additionals: Vec<MdnsRecord>,
}

fn parse_packet(data: &[u8]) -> Option<Packet> {
    let header = Header::parse(data).ok()?;
    let mut offset = 12;
    let mut questions = Vec::new();
    for _ in 0..header.qdcount {
        let (name, next) = Name::read(data, offset)?;
        let qtype = u16::from_be_bytes([*data.get(next)?, *data.get(next + 1)?]);
        let qclass = u16::from_be_bytes([*data.get(next + 2)?, *data.get(next + 3)?]);
        questions.push((name, qtype, qclass));
        offset = next + 4;
    }
    let mut sections: [Vec<MdnsRecord>; 3] = Default::default();
    for (index, count) in [header.ancount, header.nscount, header.arcount].into_iter().enumerate() {
        for _ in 0..count {
            let (name, next) = Name::read(data, offset)?;
            let fixed = data.get(next..next + 10)?;
            let rtype = u16::from_be_bytes([fixed[0], fixed[1]]);
            let class = u16::from_be_bytes([fixed[2], fixed[3]]);
            let ttl = u32::from_be_bytes([fixed[4], fixed[5], fixed[6], fixed[7]]);
            let len = u16::from_be_bytes([fixed[8], fixed[9]]) as usize;
            let start = next + 10;
            let rdata = RData::parse(data, rtype, start, len)?;
            offset = start + len;
            sections[index].push(MdnsRecord {
                name,
                rtype,
                unique: class & CACHE_FLUSH != 0,
                ttl,
                rdata,
            });
        }
    }
    let [answers, authorities, additionals] = sections;
    Some(Packet {
        header,
        questions,
        answers,
        authorities,
        additionals,
    })
}

struct Outgoing<'a> {
    id: u16,
    flags: u16,
    questions: Vec<(Name, u16, u16)>,
    answers: Vec<&'a MdnsRecord>,
    authorities: Vec<&'a MdnsRecord>,
    additionals: Vec<&'a MdnsRecord>,
    ttl_override: Option<u32>,
    ttl_cap: Option<u32>,
    flush: bool,
}

impl<'a> Outgoing<'a> {
    fn new(id: u16, flags: u16) -> Outgoing<'a> {
        Outgoing {
            id,
            flags,
            questions: Vec::new(),
            answers: Vec::new(),
            authorities: Vec::new(),
            additionals: Vec::new(),
            ttl_override: None,
            ttl_cap: None,
            flush: true,
        }
    }

    fn encode(&self) -> Vec<u8> {
        let mut additionals = self.additionals.clone();
        loop {
            let header = Header {
                id: self.id,
                flags: self.flags,
                qdcount: self.questions.len() as u16,
                ancount: self.answers.len() as u16,
                nscount: self.authorities.len() as u16,
                arcount: additionals.len() as u16,
            };
            let mut out = header.encode().to_vec();
            for (name, qtype, qclass) in &self.questions {
                name.encode(&mut out);
                out.extend_from_slice(&qtype.to_be_bytes());
                out.extend_from_slice(&qclass.to_be_bytes());
            }
            for (records, flush) in [
                (&self.answers, self.flush),
                (&self.authorities, false),
                (&additionals, self.flush),
            ] {
                for r in records.iter() {
                    let mut ttl = self.ttl_override.unwrap_or(r.ttl);
                    if let Some(cap) = self.ttl_cap {
                        ttl = ttl.min(cap);
                    }
                    r.encode(&mut out, ttl, flush);
                }
            }
            // Los adicionales son opcionales: se recortan antes que exceder.
            if out.len() <= MAX_PACKET || additionals.is_empty() {
                return out;
            }
            additionals.pop();
        }
    }
}

// ------------------------------------------------------------- instantaneas

/// Servicio publicado o descubierto (TXT en bytes).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MDNSService {
    pub name: String,
    pub service_type: String,
    pub hostname: String,
    pub port: u16,
    pub addresses: Vec<String>,
    pub properties: Properties,
    pub interface_index: Option<u32>,
}

impl MDNSService {
    /// Valor de una propiedad TXT: `Some(None)` = clave sin `=`.
    pub fn property(&self, key: &[u8]) -> Option<Option<&[u8]>> {
        self.properties
            .iter()
            .find(|(k, _)| k.eq_ignore_ascii_case(key))
            .map(|(_, v)| v.as_deref())
    }

    /// Nombre de instancia sin el tipo.
    pub fn instance_name(&self) -> &str {
        let suffix = format!(".{}", self.service_type);
        self.name.strip_suffix(&suffix).unwrap_or(&self.name)
    }

    pub fn to_json(&self) -> Json {
        let props: Vec<(String, Json)> = self
            .properties
            .iter()
            .map(|(k, v)| {
                let value = v
                    .as_ref()
                    .map(|v| Json::from(String::from_utf8_lossy(v).into_owned()))
                    .unwrap_or(Json::Null);
                (String::from_utf8_lossy(k).into_owned(), value)
            })
            .collect();
        obj! {
            "name" => self.name.as_str(),
            "service_type" => self.service_type.as_str(),
            "hostname" => self.hostname.as_str(),
            "port" => self.port as i64,
            "addresses" => Json::Array(self.addresses.iter().map(|a| Json::from(a.as_str())).collect()),
            "properties" => Json::Object(props),
            "interface_index" => self.interface_index.map(|i| i as i64),
        }
    }
}

fn txt_segments(properties: &Properties) -> Vec<Vec<u8>> {
    if properties.is_empty() {
        return vec![Vec::new()];
    }
    properties
        .iter()
        .map(|(k, v)| {
            let mut seg = k.clone();
            if let Some(v) = v {
                seg.push(b'=');
                seg.extend_from_slice(v);
            }
            seg
        })
        .collect()
}

fn txt_properties(segments: &[Vec<u8>]) -> Properties {
    let mut out: Properties = Vec::new();
    for seg in segments {
        if seg.is_empty() {
            continue;
        }
        let (key, value) = match seg.iter().position(|b| *b == b'=') {
            Some(i) => (seg[..i].to_vec(), Some(seg[i + 1..].to_vec())),
            None => (seg.clone(), None),
        };
        if key.is_empty() || out.iter().any(|(k, _)| k.eq_ignore_ascii_case(&key)) {
            continue; // RFC 6763 6.4: solo cuenta la primera aparicion.
        }
        out.push((key, value));
    }
    out
}

fn format_address(ip: IpAddr, scope: Option<u32>) -> String {
    match (ip, scope) {
        (IpAddr::V6(v6), Some(s)) if s != 0 && (v6.segments()[0] & 0xffc0) == 0xfe80 => format!("{v6}%{s}"),
        _ => ip.to_string(),
    }
}

// ------------------------------------------------------------------- opciones

/// Version de IP del transporte multicast.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum IpVersion {
    V4,
    V6,
    All,
}

impl IpVersion {
    pub fn parse(text: &str) -> Result<IpVersion, MdnsError> {
        match text {
            "v4" => Ok(IpVersion::V4),
            "v6" => Ok(IpVersion::V6),
            "all" => Ok(IpVersion::All),
            _ => invalid("ip_version must be 'v4', 'v6' or 'all'"),
        }
    }

    fn v4(self) -> bool {
        self != IpVersion::V6
    }

    fn v6(self) -> bool {
        self != IpVersion::V4
    }
}

/// Opciones de [`LocalMDNSServer::register_service`].
#[derive(Debug, Clone)]
pub struct ServiceOptions {
    pub service_type: String,
    pub hostname: Option<String>,
    pub properties: Properties,
    pub allow_name_change: bool,
}

impl Default for ServiceOptions {
    fn default() -> Self {
        ServiceOptions {
            service_type: DEFAULT_SERVICE_TYPE.to_string(),
            hostname: None,
            properties: Vec::new(),
            allow_name_change: false,
        }
    }
}

impl ServiceOptions {
    pub fn new() -> ServiceOptions {
        ServiceOptions::default()
    }

    pub fn service_type(mut self, value: &str) -> Self {
        self.service_type = value.to_string();
        self
    }

    pub fn hostname(mut self, value: &str) -> Self {
        self.hostname = Some(value.to_string());
        self
    }

    /// Propiedad `clave=valor`.
    pub fn property(mut self, key: &str, value: impl AsRef<[u8]>) -> Self {
        self.properties
            .push((key.as_bytes().to_vec(), Some(value.as_ref().to_vec())));
        self
    }

    /// Propiedad booleana (clave sin `=`).
    pub fn flag(mut self, key: &str) -> Self {
        self.properties.push((key.as_bytes().to_vec(), None));
        self
    }

    pub fn allow_name_change(mut self, allow: bool) -> Self {
        self.allow_name_change = allow;
        self
    }
}

// --------------------------------------------------------------------- motor

struct Registered {
    snapshot: MDNSService,
    instance: Name,
    host: Name,
    records: Vec<MdnsRecord>,
}

struct CacheEntry {
    record: MdnsRecord,
    created: Instant,
    expires: Instant,
    scope: Option<u32>,
}

#[derive(Default)]
struct State {
    services: HashMap<String, Registered>,
    cache: HashMap<RecordKey, CacheEntry>,
    last_multicast: HashMap<RecordKey, Instant>,
    generation: u64,
}

impl State {
    fn live(&self, now: Instant) -> impl Iterator<Item = &CacheEntry> {
        self.cache.values().filter(move |e| e.expires > now)
    }

    fn insert(&mut self, record: MdnsRecord, scope: Option<u32>, now: Instant) {
        if record.unique {
            // Cache-flush: lo antiguo del mismo nombre y tipo deja de valer.
            let stale: Vec<RecordKey> = self
                .cache
                .iter()
                .filter(|(k, e)| {
                    k.0 == record.name
                        && k.1 == record.rtype
                        && e.record.rdata != record.rdata
                        && now.duration_since(e.created) > Duration::from_secs(1)
                })
                .map(|(k, _)| k.clone())
                .collect();
            for key in stale {
                self.cache.remove(&key);
            }
        }
        let key = record.key();
        if record.ttl == 0 {
            self.cache.remove(&key);
            return;
        }
        let expires = now + Duration::from_secs(record.ttl as u64);
        self.cache.insert(
            key,
            CacheEntry {
                record,
                created: now,
                expires,
                scope,
            },
        );
    }

    fn purge(&mut self, now: Instant) {
        self.cache.retain(|_, e| e.expires > now);
        self.last_multicast
            .retain(|_, t| now.duration_since(*t) < Duration::from_secs(5));
    }

    /// Algun otro responder anuncia ese nombre (como `current_entry_with_name_and_alias`).
    fn name_in_use(&self, instance: &Name, type_name: &Name, now: Instant) -> bool {
        self.live(now).any(|e| {
            e.record.name == *instance
                || (e.record.name == *type_name && matches!(&e.record.rdata, RData::Ptr(t) if t == instance))
        })
    }

    /// Instantanea desde la cache: SRV, TXT y al menos una direccion.
    fn snapshot(&self, instance: &Name, service_type: &str, now: Instant) -> Option<MDNSService> {
        let latest = |rtype: u16, name: &Name| {
            self.live(now)
                .filter(|e| e.record.rtype == rtype && e.record.name == *name)
                .max_by_key(|e| e.created)
        };
        let srv = latest(QTYPE_SRV, instance)?;
        let RData::Srv { port, target, .. } = &srv.record.rdata else {
            return None;
        };
        let txt = latest(QTYPE_TXT, instance)?;
        let RData::Txt(segments) = &txt.record.rdata else {
            return None;
        };
        let mut v4: Vec<(IpAddr, Option<u32>, Instant)> = Vec::new();
        let mut v6: Vec<(IpAddr, Option<u32>, Instant)> = Vec::new();
        for e in self.live(now).filter(|e| e.record.name == *target) {
            match e.record.rdata {
                RData::A(ip) => v4.push((IpAddr::V4(ip), e.scope, e.created)),
                RData::Aaaa(ip) => v6.push((IpAddr::V6(ip), e.scope, e.created)),
                _ => {}
            }
        }
        if v4.is_empty() && v6.is_empty() {
            return None;
        }
        v4.sort_by_key(|a| a.2);
        v6.sort_by_key(|a| a.2);
        let mut addresses: Vec<String> = Vec::new();
        let mut interface_index = None;
        for (ip, scope, _) in v4.into_iter().chain(v6) {
            let text = format_address(ip, scope);
            if text.contains('%') {
                interface_index = interface_index.or(scope);
            }
            if !addresses.contains(&text) {
                addresses.push(text);
            }
        }
        Some(MDNSService {
            name: instance.display(),
            service_type: service_type.to_string(),
            hostname: target.display(),
            port: *port,
            addresses,
            properties: txt_properties(segments),
            interface_index,
        })
    }
}

struct Transport {
    v4: Option<Arc<UdpSocket>>,
    v6: Option<Arc<UdpSocket>>,
    v4_interfaces: Vec<Ipv4Addr>,
    v6_interfaces: Vec<u32>,
    threads: Vec<JoinHandle<()>>,
}

struct Engine {
    ip_version: IpVersion,
    interfaces: Option<Vec<String>>,
    transport: Mutex<Option<Transport>>,
    send_lock: Mutex<()>,
    running: AtomicBool,
    state: Mutex<State>,
    changed: Condvar,
}

fn lock<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    m.lock().unwrap_or_else(|p| p.into_inner())
}

impl Engine {
    fn state(&self) -> MutexGuard<'_, State> {
        lock(&self.state)
    }

    fn open(self: &Arc<Self>) -> Result<(), MdnsError> {
        let mut transport = lock(&self.transport);
        if transport.is_some() {
            return Ok(());
        }
        let io = |e: std::io::Error| MdnsError::Io(format!("cannot open mDNS socket: {e}"));
        let mut t = Transport {
            v4: None,
            v6: None,
            v4_interfaces: Vec::new(),
            v6_interfaces: Vec::new(),
            threads: Vec::new(),
        };
        let system = sys::interfaces();
        if self.ip_version.v4() {
            let sock = sys::bind_reuse((Ipv4Addr::UNSPECIFIED, MDNS_PORT).into()).map_err(io)?;
            let wanted: Vec<Ipv4Addr> = match &self.interfaces {
                Some(list) => list.iter().filter_map(|i| i.parse().ok()).collect(),
                None => system
                    .iter()
                    .filter(|i| i.flags & sys::IFF_UP != 0)
                    .filter_map(|i| match i.addr {
                        IpAddr::V4(v4) => Some(v4),
                        _ => None,
                    })
                    .collect(),
            };
            for ip in wanted {
                if sock.join_multicast_v4(&MDNS_ADDR_V4, &ip).is_ok() && !t.v4_interfaces.contains(&ip) {
                    t.v4_interfaces.push(ip);
                }
            }
            if t.v4_interfaces.is_empty() {
                if self
                    .interfaces
                    .as_ref()
                    .is_some_and(|l| l.iter().any(|i| i.parse::<Ipv4Addr>().is_ok()))
                {
                    return Err(MdnsError::Io(
                        "cannot join mDNS group on the requested interfaces".into(),
                    ));
                }
                sock.join_multicast_v4(&MDNS_ADDR_V4, &Ipv4Addr::UNSPECIFIED)
                    .map_err(io)?;
            }
            sock.set_multicast_loop_v4(true).map_err(io)?;
            sock.set_multicast_ttl_v4(255).map_err(io)?;
            sock.set_read_timeout(Some(Duration::from_millis(200))).map_err(io)?;
            t.v4 = Some(Arc::new(sock));
        }
        if self.ip_version.v6() {
            let sock = sys::bind_reuse((Ipv6Addr::UNSPECIFIED, MDNS_PORT).into()).map_err(io)?;
            let wanted: Vec<u32> = match &self.interfaces {
                Some(list) => list
                    .iter()
                    .filter_map(|i| {
                        i.parse::<u32>().ok().or_else(|| {
                            let ip: Ipv6Addr = i.split('%').next()?.parse().ok()?;
                            system.iter().find(|s| s.addr == IpAddr::V6(ip)).map(|s| s.index)
                        })
                    })
                    .collect(),
                None => system
                    .iter()
                    .filter(|i| i.flags & sys::IFF_UP != 0 && i.addr.is_ipv6())
                    .map(|i| i.index)
                    .collect(),
            };
            for index in wanted {
                if !t.v6_interfaces.contains(&index) && sock.join_multicast_v6(&MDNS_ADDR_V6, index).is_ok() {
                    t.v6_interfaces.push(index);
                }
            }
            if t.v6_interfaces.is_empty() {
                sock.join_multicast_v6(&MDNS_ADDR_V6, 0).map_err(io)?;
            }
            sock.set_multicast_loop_v6(true).map_err(io)?;
            let _ = sys::set_multicast_hops_v6(&sock, 255);
            sock.set_read_timeout(Some(Duration::from_millis(200))).map_err(io)?;
            t.v6 = Some(Arc::new(sock));
        }
        self.running.store(true, Ordering::SeqCst);
        for sock in [t.v4.clone(), t.v6.clone()].into_iter().flatten() {
            let engine = Arc::clone(self);
            let handle = thread::Builder::new()
                .name("wsbuilder-mdns".into())
                .spawn(move || engine.receive_loop(sock))
                .map_err(io)?;
            t.threads.push(handle);
        }
        *transport = Some(t);
        Ok(())
    }

    fn receive_loop(&self, sock: Arc<UdpSocket>) {
        let mut buf = vec![0u8; MAX_PACKET + 1024];
        while self.running.load(Ordering::SeqCst) {
            match sock.recv_from(&mut buf) {
                Ok((n, from)) => {
                    let data = buf[..n].to_vec();
                    let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| self.handle(&data, from)));
                }
                Err(e) if matches!(e.kind(), std::io::ErrorKind::WouldBlock | std::io::ErrorKind::TimedOut) => {}
                Err(_) => {
                    if !self.running.load(Ordering::SeqCst) {
                        break;
                    }
                }
            }
        }
    }

    fn handle(&self, data: &[u8], from: SocketAddr) {
        let Some(packet) = parse_packet(data) else { return };
        if packet.header.flags & 0x7800 != 0 {
            return; // opcode distinto de QUERY: se ignora (RFC 6762 18.3)
        }
        if packet.header.flags & FLAG_QR != 0 {
            if from.port() != MDNS_PORT || packet.header.rcode() != 0 {
                return;
            }
            let scope = match from {
                SocketAddr::V6(v6) if v6.scope_id() != 0 => Some(v6.scope_id()),
                _ => None,
            };
            let now = Instant::now();
            let mut state = self.state();
            for record in packet.answers.into_iter().chain(packet.additionals) {
                state.insert(record, scope, now);
            }
            state.generation += 1;
            drop(state);
            self.changed.notify_all();
        } else {
            self.answer(&packet, from);
        }
    }

    /// Registros propios que responden a una pregunta.
    fn matching<'a>(state: &'a State, name: &Name, qtype: u16, out: &mut Vec<&'a MdnsRecord>) {
        let meta = Name::dotted(SERVICES_META_QUERY);
        let any = qtype == QTYPE_ANY;
        for service in state.services.values() {
            for record in &service.records {
                let hit = if *name == meta {
                    record.name == meta && (any || qtype == QTYPE_PTR)
                } else {
                    record.name == *name && record.name != meta && (any || record.rtype == qtype)
                };
                if hit && !out.contains(&record) {
                    out.push(record);
                }
            }
        }
    }

    fn additionals<'a>(state: &'a State, answers: &[&'a MdnsRecord]) -> Vec<&'a MdnsRecord> {
        let mut extra: Vec<&MdnsRecord> = Vec::new();
        for service in state.services.values() {
            for answer in answers {
                let wanted: Vec<&MdnsRecord> = match (&answer.rdata, answer.rtype) {
                    (RData::Ptr(target), QTYPE_PTR) if *target == service.instance => service
                        .records
                        .iter()
                        .filter(|r| r.name == service.instance || r.name == service.host)
                        .collect(),
                    (RData::Srv { target, .. }, _) if *target == service.host => {
                        service.records.iter().filter(|r| r.name == service.host).collect()
                    }
                    _ => Vec::new(),
                };
                for r in wanted {
                    if !answers.contains(&r) && !extra.contains(&r) {
                        extra.push(r);
                    }
                }
            }
        }
        extra
    }

    fn answer(&self, packet: &Packet, from: SocketAddr) {
        let now = Instant::now();
        let mut state = self.state();
        if state.services.is_empty() {
            return;
        }
        let mut answers: Vec<&MdnsRecord> = Vec::new();
        for (name, qtype, qclass) in &packet.questions {
            let class = qclass & 0x7FFF;
            if class == QCLASS_IN || class == QCLASS_ANY {
                Self::matching(&state, name, *qtype, &mut answers);
            }
        }
        // Supresion por respuestas conocidas (RFC 6762 7.1).
        answers.retain(|r| {
            !packet
                .answers
                .iter()
                .any(|k| k.name == r.name && k.rtype == r.rtype && k.rdata == r.rdata && k.ttl >= r.ttl / 2)
        });
        let legacy = from.port() != MDNS_PORT;
        let probe = !packet.authorities.is_empty();
        if !legacy {
            let limit = if probe {
                PROBE_DEFENSE_INTERVAL
            } else {
                MIN_MULTICAST_INTERVAL
            };
            answers.retain(|r| {
                state
                    .last_multicast
                    .get(&r.key())
                    .map_or(true, |t| now.duration_since(*t) >= limit)
            });
        }
        if answers.is_empty() {
            return;
        }
        let additionals = Self::additionals(&state, &answers);
        let mut message = Outgoing::new(0, 0x8400);
        message.answers = answers.clone();
        message.additionals = additionals.clone();
        if legacy {
            // Unicast "legacy" (RFC 6762 6.7): id y preguntas, TTL <= 10 s.
            message.id = packet.header.id;
            message.questions = packet.questions.clone();
            message.ttl_cap = Some(10);
            message.flush = false;
        }
        let bytes = message.encode();
        let keys: Vec<RecordKey> = answers.iter().chain(&additionals).map(|r| r.key()).collect();
        if !legacy {
            for key in keys {
                state.last_multicast.insert(key, now);
            }
        }
        state.purge(now);
        drop(state);
        if legacy {
            self.send_unicast(&bytes, from);
        } else {
            self.send_multicast(&bytes);
        }
    }

    fn send_unicast(&self, bytes: &[u8], to: SocketAddr) {
        let transport = lock(&self.transport);
        let Some(t) = transport.as_ref() else { return };
        let sock = if to.is_ipv4() { &t.v4 } else { &t.v6 };
        if let Some(sock) = sock {
            let _ = sock.send_to(bytes, to);
        }
    }

    fn send_multicast(&self, bytes: &[u8]) {
        let transport = lock(&self.transport);
        let Some(t) = transport.as_ref() else { return };
        let _guard = lock(&self.send_lock);
        if let Some(sock) = &t.v4 {
            let dest = SocketAddr::from((MDNS_ADDR_V4, MDNS_PORT));
            if t.v4_interfaces.is_empty() {
                let _ = sock.send_to(bytes, dest);
            }
            for ip in &t.v4_interfaces {
                if sys::set_multicast_if_v4(sock, *ip).is_ok() {
                    let _ = sock.send_to(bytes, dest);
                }
            }
        }
        if let Some(sock) = &t.v6 {
            let indexes = if t.v6_interfaces.is_empty() {
                vec![0]
            } else {
                t.v6_interfaces.clone()
            };
            for index in indexes {
                let _ = sys::set_multicast_if_v6(sock, index);
                let _ = sock.send_to(
                    bytes,
                    SocketAddr::V6(SocketAddrV6::new(MDNS_ADDR_V6, MDNS_PORT, 0, index)),
                );
            }
        }
    }

    fn send_query(&self, questions: Vec<(Name, u16, u16)>, known: Vec<MdnsRecord>, authorities: &[MdnsRecord]) {
        let mut message = Outgoing::new(0, 0);
        message.questions = questions;
        message.answers = known.iter().collect();
        message.authorities = authorities.iter().collect();
        message.flush = false;
        let bytes = message.encode();
        self.send_multicast(&bytes);
    }

    fn announce(&self, records: &[MdnsRecord], goodbye: bool) {
        let mut message = Outgoing::new(0, 0x8400);
        message.answers = records.iter().collect();
        if goodbye {
            message.ttl_override = Some(0);
        }
        let bytes = message.encode();
        if !goodbye {
            let now = Instant::now();
            let mut state = self.state();
            for r in records {
                state.last_multicast.insert(r.key(), now);
            }
        }
        self.send_multicast(&bytes);
    }

    /// Espera cambios en la cache hasta `until`.
    fn wait_until(&self, until: Instant) {
        let state = self.state();
        let generation = state.generation;
        let timeout = until.saturating_duration_since(Instant::now());
        if timeout.is_zero() {
            return;
        }
        let _ = self
            .changed
            .wait_timeout_while(state, timeout, |s| s.generation == generation);
    }

    fn shutdown(&self) {
        let transport = lock(&self.transport).take();
        self.running.store(false, Ordering::SeqCst);
        if let Some(t) = transport {
            for handle in t.threads {
                if handle.thread().id() != thread::current().id() {
                    let _ = handle.join();
                }
            }
        }
        let mut state = self.state();
        state.services.clear();
        state.cache.clear();
        state.last_multicast.clear();
    }
}

fn random_millis(max: u64) -> Duration {
    let mut b = [0u8; 2];
    random_bytes(&mut b);
    Duration::from_millis(u16::from_be_bytes(b) as u64 % (max + 1))
}

// ------------------------------------------------------------------- servidor

/// Publica y resuelve servicios DNS-SD en el enlace local.
///
/// ```no_run
/// use wsbuilder::mdns::{LocalMDNSServer, ServiceOptions};
///
/// let mdns = LocalMDNSServer::new();
/// let svc = mdns
///     .register_service("Mi API", 8080, &["192.168.1.20"], &ServiceOptions::new().property("path", "/api"))
///     .unwrap();
/// println!("publicado como {}", svc.name);
/// ```
pub struct LocalMDNSServer {
    engine: Arc<Engine>,
    register_lock: Mutex<()>,
}

impl Default for LocalMDNSServer {
    fn default() -> Self {
        LocalMDNSServer::new()
    }
}

impl LocalMDNSServer {
    /// IPv4 en todas las interfaces.
    pub fn new() -> LocalMDNSServer {
        LocalMDNSServer::with_options(None, "v4").expect("valid defaults")
    }

    /// `interfaces`: IPs locales (o indices IPv6); `ip_version`: `v4`, `v6`, `all`.
    pub fn with_options(interfaces: Option<&[&str]>, ip_version: &str) -> Result<LocalMDNSServer, MdnsError> {
        let ip_version = IpVersion::parse(ip_version)?;
        if interfaces.is_some_and(|i| i.is_empty()) {
            return invalid("interfaces cannot be empty");
        }
        Ok(LocalMDNSServer {
            engine: Arc::new(Engine {
                ip_version,
                interfaces: interfaces.map(|i| i.iter().map(|s| s.to_string()).collect()),
                transport: Mutex::new(None),
                send_lock: Mutex::new(()),
                running: AtomicBool::new(false),
                state: Mutex::new(State::default()),
                changed: Condvar::new(),
            }),
            register_lock: Mutex::new(()),
        })
    }

    pub fn ip_version(&self) -> IpVersion {
        self.engine.ip_version
    }

    /// Abre los sockets multicast una vez (idempotente; reintentable si falla).
    pub fn start(&self) -> Result<&Self, MdnsError> {
        self.engine.open()?;
        Ok(self)
    }

    pub fn is_started(&self) -> bool {
        lock(&self.engine.transport).is_some()
    }

    /// Servicios publicados por esta instancia.
    pub fn services(&self) -> Vec<MDNSService> {
        let state = self.engine.state();
        let mut out: Vec<MDNSService> = state.services.values().map(|s| s.snapshot.clone()).collect();
        out.sort_by(|a, b| a.name.cmp(&b.name));
        out
    }

    /// Sondea y anuncia PTR, SRV, TXT y A/AAAA. Devuelve el nombre real
    /// (renombrado `nombre-2` si `allow_name_change` y hubo conflicto).
    pub fn register_service(
        &self,
        name: &str,
        port: u32,
        addresses: &[&str],
        options: &ServiceOptions,
    ) -> Result<MDNSService, MdnsError> {
        let service_type = normalize_service_type(&options.service_type)?;
        let instance = instance_of(name, &service_type)?;
        if !(1..=65535).contains(&port) {
            return invalid("port must be between 1 and 65535");
        }
        let hostname = normalize_hostname(options.hostname.as_deref())?;
        let addresses = parse_addresses(addresses)?;
        validate_properties(&options.properties)?;

        let _serial = lock(&self.register_lock);
        let full = format!("{instance}.{service_type}");
        if self.engine.state().services.contains_key(&full.to_lowercase()) {
            return invalid(format!("service already registered: {full}"));
        }
        self.start()?;

        let type_name = Name::dotted(&service_type);
        let mut candidate = instance.clone();
        let mut next_number = 2;
        thread::sleep(random_millis(250));
        let registered = 'probing: loop {
            let reg = build_registration(
                &candidate,
                &service_type,
                &hostname,
                port as u16,
                &addresses,
                &options.properties,
            );
            let probe_records: Vec<MdnsRecord> =
                reg.records.iter().filter(|r| r.name == reg.instance).cloned().collect();
            let mut next_probe = Instant::now();
            let mut sent = 0;
            loop {
                let now = Instant::now();
                let conflict = {
                    let state = self.engine.state();
                    state.name_in_use(&reg.instance, &type_name, now)
                        || state.services.contains_key(&reg.snapshot.name.to_lowercase())
                };
                if conflict {
                    if !options.allow_name_change {
                        return Err(MdnsError::NonUniqueName(reg.snapshot.name));
                    }
                    candidate = format!("{instance}-{next_number}");
                    next_number += 1;
                    instance_of(&candidate, &service_type)?;
                    continue 'probing;
                }
                if sent == 3 && now >= next_probe {
                    break 'probing reg;
                }
                if now >= next_probe {
                    self.engine.send_query(
                        vec![(reg.instance.clone(), QTYPE_ANY, QCLASS_IN)],
                        Vec::new(),
                        &probe_records,
                    );
                    sent += 1;
                    next_probe = now + PROBE_INTERVAL;
                }
                self.engine.wait_until(next_probe);
            }
        };

        let snapshot = registered.snapshot.clone();
        let records = registered.records.clone();
        self.engine
            .state()
            .services
            .insert(snapshot.name.to_lowercase(), registered);
        self.engine.announce(&records, false);
        // Segundo anuncio un segundo despues (RFC 6762 8.3).
        let engine = Arc::downgrade(&self.engine);
        let key = snapshot.name.to_lowercase();
        let _ = thread::Builder::new()
            .name("wsbuilder-mdns-announce".into())
            .spawn(move || {
                thread::sleep(Duration::from_secs(1));
                if let Some(engine) = engine.upgrade() {
                    let records = engine.state().services.get(&key).map(|s| s.records.clone());
                    if let Some(records) = records {
                        if engine.running.load(Ordering::SeqCst) {
                            engine.announce(&records, false);
                        }
                    }
                }
            });
        Ok(snapshot)
    }

    /// Retira una instancia con despedidas (TTL 0); `false` si no existia.
    pub fn unregister_service(&self, service: &str, service_type: &str) -> Result<bool, MdnsError> {
        let service_type = normalize_service_type(service_type)?;
        let full = normalize_service_name(service, &service_type)?;
        let _serial = lock(&self.register_lock);
        let removed = self.engine.state().services.remove(&full.to_lowercase());
        match removed {
            Some(reg) => {
                let others: Vec<MdnsRecord> = {
                    let state = self.engine.state();
                    state.services.values().flat_map(|s| s.records.clone()).collect()
                };
                // Direcciones o meta-PTR compartidos con otros servicios no se despiden.
                let goodbye: Vec<MdnsRecord> = reg.records.into_iter().filter(|r| !others.contains(r)).collect();
                self.engine.announce(&goodbye, true);
                Ok(true)
            }
            None => Ok(false),
        }
    }

    /// Retira un servicio a partir de su instantanea.
    pub fn unregister(&self, service: &MDNSService) -> Result<bool, MdnsError> {
        self.unregister_service(&service.name, &service.service_type)
    }

    /// Resuelve una instancia; `None` si no responde a tiempo.
    pub fn resolve_service(
        &self,
        name: &str,
        service_type: &str,
        timeout: f64,
    ) -> Result<Option<MDNSService>, MdnsError> {
        let service_type = normalize_service_type(service_type)?;
        let instance = instance_of(name, &service_type)?;
        let timeout = validate_timeout(timeout)?;
        self.start()?;
        let target = Name::instance(&instance, &service_type);
        let deadline = Instant::now() + timeout;
        let mut next_query = Instant::now();
        let mut interval = Duration::from_millis(200);
        loop {
            let now = Instant::now();
            if let Some(found) = self.engine.state().snapshot(&target, &service_type, now) {
                return Ok(Some(found));
            }
            if now >= deadline {
                return Ok(None);
            }
            if now >= next_query {
                self.engine
                    .send_query(resolve_questions(&self.engine, &target), Vec::new(), &[]);
                next_query = now + interval;
                interval = (interval * 2).min(Duration::from_secs(2));
            }
            self.engine.wait_until(next_query.min(deadline));
        }
    }

    /// Despide todos los servicios y libera sockets e hilos (permite `start` de nuevo).
    pub fn close(&self) {
        let _serial = lock(&self.register_lock);
        let records: Vec<MdnsRecord> = {
            let state = self.engine.state();
            let mut all: Vec<MdnsRecord> = Vec::new();
            for r in state.services.values().flat_map(|s| s.records.iter()) {
                if !all.contains(r) {
                    all.push(r.clone());
                }
            }
            all
        };
        if !records.is_empty() {
            self.engine.announce(&records, true);
        }
        self.engine.shutdown();
    }
}

impl Drop for LocalMDNSServer {
    fn drop(&mut self) {
        self.close();
    }
}

fn build_registration(
    instance: &str,
    service_type: &str,
    hostname: &str,
    port: u16,
    addresses: &[IpAddr],
    properties: &Properties,
) -> Registered {
    let instance_name = Name::instance(instance, service_type);
    let type_name = Name::dotted(service_type);
    let host = Name::dotted(hostname);
    let mut records = vec![
        MdnsRecord {
            name: type_name.clone(),
            rtype: QTYPE_PTR,
            unique: false,
            ttl: OTHER_TTL,
            rdata: RData::Ptr(instance_name.clone()),
        },
        MdnsRecord {
            name: instance_name.clone(),
            rtype: QTYPE_SRV,
            unique: true,
            ttl: HOST_TTL,
            rdata: RData::Srv {
                priority: 0,
                weight: 0,
                port,
                target: host.clone(),
            },
        },
        MdnsRecord {
            name: instance_name.clone(),
            rtype: QTYPE_TXT,
            unique: true,
            ttl: OTHER_TTL,
            rdata: RData::Txt(txt_segments(properties)),
        },
    ];
    for ip in addresses {
        let (rtype, rdata) = match ip {
            IpAddr::V4(v4) => (QTYPE_A, RData::A(*v4)),
            IpAddr::V6(v6) => (QTYPE_AAAA, RData::Aaaa(*v6)),
        };
        records.push(MdnsRecord {
            name: host.clone(),
            rtype,
            unique: true,
            ttl: HOST_TTL,
            rdata,
        });
    }
    records.push(MdnsRecord {
        name: Name::dotted(SERVICES_META_QUERY),
        rtype: QTYPE_PTR,
        unique: false,
        ttl: OTHER_TTL,
        rdata: RData::Ptr(type_name.clone()),
    });
    let snapshot = MDNSService {
        name: instance_name.display(),
        service_type: service_type.to_string(),
        hostname: hostname.to_string(),
        port,
        addresses: addresses.iter().map(|a| a.to_string()).collect(),
        properties: properties.clone(),
        interface_index: None,
    };
    Registered {
        snapshot,
        instance: instance_name,
        host,
        records,
    }
}

/// SRV y TXT de la instancia, y A/AAAA del host si ya se conoce el SRV.
fn resolve_questions(engine: &Engine, target: &Name) -> Vec<(Name, u16, u16)> {
    let mut questions = vec![
        (target.clone(), QTYPE_SRV, QCLASS_IN),
        (target.clone(), QTYPE_TXT, QCLASS_IN),
    ];
    let now = Instant::now();
    let state = engine.state();
    let host = state
        .live(now)
        .filter(|e| e.record.rtype == QTYPE_SRV && e.record.name == *target)
        .find_map(|e| match &e.record.rdata {
            RData::Srv { target, .. } => Some(target.clone()),
            _ => None,
        });
    if let Some(host) = host {
        questions.push((host.clone(), QTYPE_A, QCLASS_IN));
        questions.push((host, QTYPE_AAAA, QCLASS_IN));
    }
    questions
}

/// Busca servicios de un tipo durante `timeout` segundos y devuelve los
/// resueltos (ordenados por nombre). Los sockets temporales se cierran
/// siempre.
pub fn discover_mdns_services(
    service_type: &str,
    timeout: f64,
    interfaces: Option<&[&str]>,
    ip_version: &str,
) -> Result<Vec<MDNSService>, MdnsError> {
    let service_type = normalize_service_type(service_type)?;
    let timeout = validate_timeout(timeout)?;
    let server = LocalMDNSServer::with_options(interfaces, ip_version)?;
    let result = browse(&server, &service_type, timeout);
    server.close();
    result
}

fn browse(server: &LocalMDNSServer, service_type: &str, timeout: Duration) -> Result<Vec<MDNSService>, MdnsError> {
    server.start()?;
    let engine = &server.engine;
    let type_name = Name::dotted(service_type);
    let deadline = Instant::now() + timeout;
    let mut next_browse = Instant::now();
    let mut browse_interval = Duration::from_secs(1);
    let mut asked: HashMap<Name, (Instant, Duration)> = HashMap::new();
    loop {
        let now = Instant::now();
        if now >= deadline {
            break;
        }
        let (instances, known_ptrs) = {
            let state = engine.state();
            let mut instances = Vec::new();
            let mut known = Vec::new();
            for e in state
                .live(now)
                .filter(|e| e.record.rtype == QTYPE_PTR && e.record.name == type_name)
            {
                if let RData::Ptr(instance) = &e.record.rdata {
                    if state.snapshot(instance, service_type, now).is_none() {
                        instances.push(instance.clone());
                    }
                    let mut record = e.record.clone();
                    record.ttl = e.expires.saturating_duration_since(now).as_secs() as u32;
                    known.push(record);
                }
            }
            (instances, known)
        };
        if now >= next_browse {
            engine.send_query(vec![(type_name.clone(), QTYPE_PTR, QCLASS_IN)], known_ptrs, &[]);
            next_browse = now + browse_interval;
            browse_interval = (browse_interval * 2).min(Duration::from_secs(60));
        }
        let mut wake = next_browse.min(deadline);
        for instance in instances {
            let entry = asked
                .entry(instance.clone())
                .or_insert((now, Duration::from_millis(200)));
            if now >= entry.0 {
                engine.send_query(resolve_questions(engine, &instance), Vec::new(), &[]);
                entry.0 = now + entry.1;
                entry.1 = (entry.1 * 2).min(Duration::from_secs(1));
            }
            wake = wake.min(entry.0);
        }
        engine.wait_until(wake);
    }
    let now = Instant::now();
    let state = engine.state();
    let mut found: Vec<MDNSService> = Vec::new();
    for e in state
        .live(now)
        .filter(|e| e.record.rtype == QTYPE_PTR && e.record.name == type_name)
    {
        if let RData::Ptr(instance) = &e.record.rdata {
            if let Some(service) = state.snapshot(instance, service_type, now) {
                if !found.iter().any(|f| f.name.eq_ignore_ascii_case(&service.name)) {
                    found.push(service);
                }
            }
        }
    }
    found.sort_by(|a, b| a.name.cmp(&b.name));
    Ok(found)
}

// ------------------------------------------------------------- llamadas al SO

/// Interfaz de red local.
#[derive(Debug, Clone)]
pub struct Interface {
    pub name: String,
    pub index: u32,
    pub addr: IpAddr,
    pub flags: u32,
}

/// Interfaces con direccion IP (`getifaddrs`).
pub fn local_interfaces() -> Vec<Interface> {
    sys::interfaces()
}

#[cfg(target_os = "linux")]
mod sys {
    //! FFI minima a la libc (ya enlazada por `std`): `std` no expone
    //! `SO_REUSEPORT`, `IP_MULTICAST_IF` ni `getifaddrs`.

    use super::Interface;
    use std::ffi::{c_char, c_int, c_uint, c_void, CStr};
    use std::io;
    use std::net::{IpAddr, Ipv4Addr, Ipv6Addr, SocketAddr, UdpSocket};
    use std::os::fd::{AsRawFd, FromRawFd};

    pub const IFF_UP: u32 = 0x1;

    const AF_INET: c_int = 2;
    const AF_INET6: c_int = 10;
    const SOCK_DGRAM: c_int = 2;
    const SOCK_CLOEXEC: c_int = 0o2000000;
    const SOL_SOCKET: c_int = 1;
    const SO_REUSEADDR: c_int = 2;
    const SO_REUSEPORT: c_int = 15;
    const IPPROTO_IP: c_int = 0;
    const IP_MULTICAST_IF: c_int = 32;
    const IPPROTO_IPV6: c_int = 41;
    const IPV6_V6ONLY: c_int = 26;
    const IPV6_MULTICAST_IF: c_int = 17;
    const IPV6_MULTICAST_HOPS: c_int = 18;

    #[repr(C)]
    struct SockaddrIn {
        family: u16,
        port: u16,
        addr: [u8; 4],
        zero: [u8; 8],
    }

    #[repr(C)]
    struct SockaddrIn6 {
        family: u16,
        port: u16,
        flowinfo: u32,
        addr: [u8; 16],
        scope_id: u32,
    }

    #[repr(C)]
    struct IfAddrs {
        next: *mut IfAddrs,
        name: *const c_char,
        flags: c_uint,
        addr: *const u16,
        netmask: *const c_void,
        ifu: *const c_void,
        data: *mut c_void,
    }

    extern "C" {
        fn socket(domain: c_int, ty: c_int, protocol: c_int) -> c_int;
        fn setsockopt(fd: c_int, level: c_int, name: c_int, value: *const c_void, len: u32) -> c_int;
        fn bind(fd: c_int, addr: *const c_void, len: u32) -> c_int;
        fn close(fd: c_int) -> c_int;
        fn getifaddrs(out: *mut *mut IfAddrs) -> c_int;
        fn freeifaddrs(ifa: *mut IfAddrs);
        fn if_nametoindex(name: *const c_char) -> c_uint;
        fn gethostname(name: *mut c_char, len: usize) -> c_int;
    }

    fn check(rc: c_int) -> io::Result<c_int> {
        if rc < 0 {
            Err(io::Error::last_os_error())
        } else {
            Ok(rc)
        }
    }

    fn set_int(fd: c_int, level: c_int, name: c_int, value: c_int) -> io::Result<()> {
        // SAFETY: puntero a un c_int vivo durante la llamada y su tamano.
        let rc = unsafe { setsockopt(fd, level, name, &value as *const c_int as *const c_void, 4) };
        check(rc).map(|_| ())
    }

    /// Socket UDP con `SO_REUSEADDR` + `SO_REUSEPORT` (compartir 5353).
    pub fn bind_reuse(addr: SocketAddr) -> io::Result<UdpSocket> {
        let domain = if addr.is_ipv4() { AF_INET } else { AF_INET6 };
        // SAFETY: llamada sin punteros; el descriptor se cierra en error.
        let fd = check(unsafe { socket(domain, SOCK_DGRAM | SOCK_CLOEXEC, 0) })?;
        let setup = || -> io::Result<()> {
            set_int(fd, SOL_SOCKET, SO_REUSEADDR, 1)?;
            let _ = set_int(fd, SOL_SOCKET, SO_REUSEPORT, 1);
            let rc = match addr {
                SocketAddr::V4(v4) => {
                    let sa = SockaddrIn {
                        family: AF_INET as u16,
                        port: v4.port().to_be(),
                        addr: v4.ip().octets(),
                        zero: [0; 8],
                    };
                    // SAFETY: estructura sockaddr_in valida durante la llamada.
                    unsafe {
                        bind(
                            fd,
                            &sa as *const SockaddrIn as *const c_void,
                            std::mem::size_of::<SockaddrIn>() as u32,
                        )
                    }
                }
                SocketAddr::V6(v6) => {
                    set_int(fd, IPPROTO_IPV6, IPV6_V6ONLY, 1)?;
                    let sa = SockaddrIn6 {
                        family: AF_INET6 as u16,
                        port: v6.port().to_be(),
                        flowinfo: 0,
                        addr: v6.ip().octets(),
                        scope_id: v6.scope_id(),
                    };
                    // SAFETY: estructura sockaddr_in6 valida durante la llamada.
                    unsafe {
                        bind(
                            fd,
                            &sa as *const SockaddrIn6 as *const c_void,
                            std::mem::size_of::<SockaddrIn6>() as u32,
                        )
                    }
                }
            };
            check(rc).map(|_| ())
        };
        if let Err(e) = setup() {
            // SAFETY: fd es nuestro y aun no pertenece a ningun UdpSocket.
            unsafe { close(fd) };
            return Err(e);
        }
        // SAFETY: fd es un socket UDP valido cuya propiedad se transfiere.
        Ok(unsafe { UdpSocket::from_raw_fd(fd) })
    }

    pub fn set_multicast_if_v4(sock: &UdpSocket, ip: Ipv4Addr) -> io::Result<()> {
        let octets = ip.octets();
        // SAFETY: in_addr de 4 bytes vivo durante la llamada.
        let rc = unsafe {
            setsockopt(
                sock.as_raw_fd(),
                IPPROTO_IP,
                IP_MULTICAST_IF,
                octets.as_ptr() as *const c_void,
                4,
            )
        };
        check(rc).map(|_| ())
    }

    pub fn set_multicast_if_v6(sock: &UdpSocket, index: u32) -> io::Result<()> {
        set_int(sock.as_raw_fd(), IPPROTO_IPV6, IPV6_MULTICAST_IF, index as c_int)
    }

    pub fn set_multicast_hops_v6(sock: &UdpSocket, hops: u32) -> io::Result<()> {
        set_int(sock.as_raw_fd(), IPPROTO_IPV6, IPV6_MULTICAST_HOPS, hops as c_int)
    }

    pub fn interfaces() -> Vec<Interface> {
        let mut out = Vec::new();
        let mut head: *mut IfAddrs = std::ptr::null_mut();
        // SAFETY: getifaddrs rellena `head`; se libera con freeifaddrs.
        if unsafe { getifaddrs(&mut head) } != 0 {
            return out;
        }
        let mut cursor = head;
        while !cursor.is_null() {
            // SAFETY: nodo de la lista devuelta por getifaddrs, valido hasta freeifaddrs.
            let ifa = unsafe { &*cursor };
            cursor = ifa.next;
            if ifa.addr.is_null() || ifa.name.is_null() {
                continue;
            }
            // SAFETY: ifa_addr apunta a un sockaddr cuyo primer campo es la familia.
            let family = unsafe { *ifa.addr } as c_int;
            let addr = match family {
                AF_INET => {
                    // SAFETY: familia AF_INET => sockaddr_in.
                    let sa = unsafe { &*(ifa.addr as *const SockaddrIn) };
                    IpAddr::V4(Ipv4Addr::from(sa.addr))
                }
                AF_INET6 => {
                    // SAFETY: familia AF_INET6 => sockaddr_in6.
                    let sa = unsafe { &*(ifa.addr as *const SockaddrIn6) };
                    IpAddr::V6(Ipv6Addr::from(sa.addr))
                }
                _ => continue,
            };
            // SAFETY: nombre terminado en NUL propiedad de la lista.
            let name = unsafe { CStr::from_ptr(ifa.name) };
            // SAFETY: mismo puntero valido.
            let index = unsafe { if_nametoindex(ifa.name) };
            out.push(Interface {
                name: name.to_string_lossy().into_owned(),
                index,
                addr,
                flags: ifa.flags,
            });
        }
        // SAFETY: lista obtenida de getifaddrs, liberada una sola vez.
        unsafe { freeifaddrs(head) };
        out
    }

    pub fn hostname() -> String {
        let mut buf = [0 as c_char; 256];
        // SAFETY: buffer de 256 bytes; se fuerza el NUL final.
        if unsafe { gethostname(buf.as_mut_ptr(), buf.len() - 1) } != 0 {
            return "localhost".into();
        }
        buf[255] = 0;
        // SAFETY: buffer terminado en NUL.
        unsafe { CStr::from_ptr(buf.as_ptr()) }.to_string_lossy().into_owned()
    }
}

#[cfg(not(target_os = "linux"))]
mod sys {
    //! Fuera de Linux: sin `SO_REUSEPORT` ni enumeracion de interfaces
    //! (se usa la interfaz multicast por defecto).

    use super::Interface;
    use std::io;
    use std::net::{Ipv4Addr, SocketAddr, UdpSocket};

    pub const IFF_UP: u32 = 0x1;

    pub fn bind_reuse(addr: SocketAddr) -> io::Result<UdpSocket> {
        UdpSocket::bind(addr)
    }

    pub fn set_multicast_if_v4(_sock: &UdpSocket, _ip: Ipv4Addr) -> io::Result<()> {
        Ok(())
    }

    pub fn set_multicast_if_v6(_sock: &UdpSocket, _index: u32) -> io::Result<()> {
        Ok(())
    }

    pub fn set_multicast_hops_v6(_sock: &UdpSocket, _hops: u32) -> io::Result<()> {
        Ok(())
    }

    pub fn interfaces() -> Vec<Interface> {
        Vec::new()
    }

    pub fn hostname() -> String {
        std::env::var("HOSTNAME").unwrap_or_else(|_| "localhost".into())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn validation_rules() {
        assert_eq!(normalize_service_type("_HTTP._tcp").unwrap(), "_http._tcp.local.");
        assert_eq!(normalize_service_type("_ipp._udp.local.").unwrap(), "_ipp._udp.local.");
        for bad in ["http._tcp", "_http._sctp", "_x._tcp.lan", "_a.b._tcp"] {
            assert!(normalize_service_type(bad).is_err(), "{bad}");
        }
        for bad in ["_1234._tcp", "_-ab._tcp", "_a--b._tcp", "_abcdefghijklmnop._tcp"] {
            assert_eq!(
                normalize_service_type(bad),
                invalid("invalid DNS-SD service label"),
                "{bad}"
            );
        }
        let t = DEFAULT_SERVICE_TYPE;
        assert_eq!(
            normalize_service_name("Web.Server", t).unwrap(),
            "Web.Server._http._tcp.local."
        );
        assert_eq!(
            normalize_service_name("x._HTTP._tcp.local.", t).unwrap(),
            "x._http._tcp.local."
        );
        assert!(normalize_service_name(&"é".repeat(32), t).is_err());
        assert!(normalize_service_name("   ", t).is_err());
        assert_eq!(normalize_hostname(Some("Printer")).unwrap(), "printer.local.");
        assert_eq!(normalize_hostname(Some("café.local.")).unwrap(), "xn--caf-dma.local.");
        assert!(normalize_hostname(Some("host.lan")).is_err());
        assert!(normalize_hostname(Some("bad_host")).is_err());
        assert!(normalize_hostname(None).unwrap().ends_with(".local."));
        assert_eq!(
            parse_addresses(&["10.0.0.1", "10.0.0.1", "fe80::1%eth0"])
                .unwrap()
                .len(),
            2
        );
        assert!(parse_addresses(&["0.0.0.0"]).is_err());
        assert!(parse_addresses(&["224.0.0.251"]).is_err());
        assert!(parse_addresses(&[]).is_err());
        assert!(validate_properties(&vec![(b"a=b".to_vec(), None)]).is_err());
        assert!(validate_properties(&vec![(b"K".to_vec(), None), (b"k".to_vec(), None)]).is_err());
        assert!(validate_properties(&vec![(b"k".to_vec(), Some(vec![b'x'; 254]))]).is_err());
        assert!(validate_timeout(0.0).is_err() && validate_timeout(f64::NAN).is_err());
        assert!(LocalMDNSServer::with_options(None, "v5").is_err());
        assert!(LocalMDNSServer::with_options(Some(&[]), "v4").is_err());
    }

    #[test]
    fn records_roundtrip_through_the_wire_format() {
        let props: Properties = vec![(b"path".to_vec(), Some(b"/api".to_vec())), (b"secure".to_vec(), None)];
        let addrs = parse_addresses(&["192.168.1.20", "fd00::20"]).unwrap();
        let reg = build_registration("Mi API v1.0", DEFAULT_SERVICE_TYPE, "box.local.", 8080, &addrs, &props);
        let mut message = Outgoing::new(0, 0x8400);
        message.answers = reg.records.iter().collect();
        let bytes = message.encode();
        let packet = parse_packet(&bytes).unwrap();
        assert_eq!(packet.answers.len(), reg.records.len());
        assert_eq!(packet.answers[1].name.0[0], b"Mi API v1.0".to_vec());
        assert!(packet.answers[1].unique && !packet.answers[0].unique);
        let mut state = State::default();
        let now = Instant::now();
        for r in packet.answers {
            state.insert(r, None, now);
        }
        let snap = state.snapshot(&reg.instance, DEFAULT_SERVICE_TYPE, now).unwrap();
        assert_eq!(snap.name, "Mi API v1.0._http._tcp.local.");
        assert_eq!(snap.hostname, "box.local.");
        assert_eq!(snap.port, 8080);
        assert_eq!(snap.addresses, vec!["192.168.1.20", "fd00::20"]);
        assert_eq!(snap.property(b"PATH"), Some(Some(&b"/api"[..])));
        assert_eq!(snap.property(b"secure"), Some(None));
        assert_eq!(snap.instance_name(), "Mi API v1.0");
        assert!(state.name_in_use(&reg.instance, &Name::dotted(DEFAULT_SERVICE_TYPE), now));

        // Despedida: TTL 0 borra de la cache.
        let mut goodbye = Outgoing::new(0, 0x8400);
        goodbye.answers = reg.records.iter().filter(|r| r.rtype == QTYPE_SRV).collect();
        goodbye.ttl_override = Some(0);
        for r in parse_packet(&goodbye.encode()).unwrap().answers {
            state.insert(r, None, now);
        }
        assert!(state.snapshot(&reg.instance, DEFAULT_SERVICE_TYPE, now).is_none());
        assert_eq!(txt_segments(&Vec::new()), vec![Vec::<u8>::new()]);
        assert_eq!(
            txt_properties(&[b"a=1".to_vec(), b"A=2".to_vec(), Vec::new(), b"b".to_vec()]),
            vec![(b"a".to_vec(), Some(b"1".to_vec())), (b"b".to_vec(), None)]
        );
    }

    #[test]
    fn hostile_names_are_rejected() {
        let mut data = Header {
            id: 0,
            flags: 0,
            qdcount: 1,
            ancount: 0,
            nscount: 0,
            arcount: 0,
        }
        .encode()
        .to_vec();
        data.extend_from_slice(b"\xc0\x0c\x00\x01\x00\x01");
        assert!(parse_packet(&data).is_none(), "pointer loop");
        assert!(parse_packet(&data[..13]).is_none(), "truncated question");
        data[5] = 0;
        assert!(parse_packet(&data[..12]).is_some(), "empty message");
    }
}
