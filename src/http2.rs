//! HTTP/2 (RFC 9113) sin TLS ("h2c" con conocimiento previo) y sobre TLS
//! ("h2" por ALPN).
//!
//! - Marcos binarios multiplexados; HPACK compartido por toda la conexion,
//!   asi que un bloque de cabeceras se decodifica incluso en un stream que se
//!   descarta (saltarlo desincronizaria la tabla).
//! - Control de flujo por stream y por conexion en ambos sentidos; lo que no
//!   cabe en la ventana del par espera un WINDOW_UPDATE sin bloquear otros
//!   streams.
//! - Los handlers corren en un pool acotado por conexion (y por servidor) y
//!   los cuerpos `Response::stream` en un hilo productor propio: el bucle de
//!   marcos sigue leyendo (PING, WINDOW_UPDATE, otros streams) mientras tanto.
//! - Defensas: Rapid Reset (CVE-2023-44487), inundacion de PING/SETTINGS/
//!   marcos vacios (CVE-2019-9512/9515/9518), CONTINUATION sin fin
//!   (CVE-2024-27316), limites de cabeceras (431) y cuerpo (413 temprano).
//! - Un stream rechazado por MAX_CONCURRENT_STREAMS tambien decodifica su
//!   bloque HPACK antes del RST_STREAM.

use std::collections::{HashMap, HashSet, VecDeque};
use std::io::{self, Read, Write};
use std::net::SocketAddr;
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex, MutexGuard};
use std::thread;
use std::time::{Duration, Instant};

use crate::app::App;
use crate::hpack::{Decoder, Encoder, HpackError};
use crate::http::{Body, ChunkStream, Headers, Request, Response};
use crate::http1::{status_allows_body, ReadError, Reader};
use crate::workers::panic_message;

/// RFC 9113 3.4: el cliente abre con esta secuencia exacta.
pub const CONNECTION_PREFACE: &[u8] = b"PRI * HTTP/2.0\r\n\r\nSM\r\n\r\n";
pub const FRAME_HEADER_SIZE: usize = 9;

pub const FRAME_DATA: u8 = 0x0;
pub const FRAME_HEADERS: u8 = 0x1;
pub const FRAME_PRIORITY: u8 = 0x2;
pub const FRAME_RST_STREAM: u8 = 0x3;
pub const FRAME_SETTINGS: u8 = 0x4;
pub const FRAME_PUSH_PROMISE: u8 = 0x5;
pub const FRAME_PING: u8 = 0x6;
pub const FRAME_GOAWAY: u8 = 0x7;
pub const FRAME_WINDOW_UPDATE: u8 = 0x8;
pub const FRAME_CONTINUATION: u8 = 0x9;

pub const FLAG_END_STREAM: u8 = 0x1;
pub const FLAG_ACK: u8 = 0x1;
pub const FLAG_END_HEADERS: u8 = 0x4;
pub const FLAG_PADDED: u8 = 0x8;
pub const FLAG_PRIORITY: u8 = 0x20;

pub const SETTINGS_HEADER_TABLE_SIZE: u16 = 0x1;
pub const SETTINGS_ENABLE_PUSH: u16 = 0x2;
pub const SETTINGS_MAX_CONCURRENT_STREAMS: u16 = 0x3;
pub const SETTINGS_INITIAL_WINDOW_SIZE: u16 = 0x4;
pub const SETTINGS_MAX_FRAME_SIZE: u16 = 0x5;
pub const SETTINGS_MAX_HEADER_LIST_SIZE: u16 = 0x6;

pub const ERROR_NO_ERROR: u32 = 0x0;
pub const ERROR_PROTOCOL_ERROR: u32 = 0x1;
pub const ERROR_INTERNAL_ERROR: u32 = 0x2;
pub const ERROR_FLOW_CONTROL_ERROR: u32 = 0x3;
pub const ERROR_SETTINGS_TIMEOUT: u32 = 0x4;
pub const ERROR_STREAM_CLOSED: u32 = 0x5;
pub const ERROR_FRAME_SIZE_ERROR: u32 = 0x6;
pub const ERROR_REFUSED_STREAM: u32 = 0x7;
pub const ERROR_CANCEL: u32 = 0x8;
pub const ERROR_COMPRESSION_ERROR: u32 = 0x9;
pub const ERROR_CONNECT_ERROR: u32 = 0xA;
pub const ERROR_ENHANCE_YOUR_CALM: u32 = 0xB;
pub const ERROR_INADEQUATE_SECURITY: u32 = 0xC;
pub const ERROR_HTTP_1_1_REQUIRED: u32 = 0xD;

pub const DEFAULT_MAX_FRAME_SIZE: u32 = 16384;
pub const MAX_ALLOWED_FRAME_SIZE: u32 = 16_777_215;
pub const DEFAULT_INITIAL_WINDOW_SIZE: u32 = 65535;
pub const MAX_WINDOW_SIZE: i64 = (1 << 31) - 1;

/// Campos de conexion prohibidos en HTTP/2 (RFC 9113 8.2.2).
pub const FORBIDDEN_HEADERS: &[&str] = &[
    "connection",
    "proxy-connection",
    "keep-alive",
    "transfer-encoding",
    "upgrade",
];
const PSEUDO_REQUEST_HEADERS: &[&str] = &[":method", ":scheme", ":authority", ":path"];

/// Streams reseteados que se recuerdan para ignorar sus marcos en vuelo.
const RECENTLY_RESET_STREAMS: usize = 256;
/// Cuerpo que un productor puede adelantar a las ventanas del par.
const MAX_PENDING_STREAM_BYTES: usize = 64 * 1024;
/// Espera a handlers y productores al cerrar.
const PRODUCER_GRACE: Duration = Duration::from_secs(5);
/// Hilos de handler por conexion.
pub const MAX_HANDLER_THREADS: usize = 16;
const MAX_EARLY_RESETS: usize = 200;
const MAX_CONTROL_FRAMES: usize = 1000;
const MAX_CONTINUATION_FRAMES: u32 = 64;
const ABUSE_WINDOW: Duration = Duration::from_secs(10);

// --------------------------------------------------------------------- errores

/// Fallo de protocolo: de conexion (GOAWAY) o de un stream (RST_STREAM).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum H2Error {
    Connection { code: u32, message: String },
    Stream { id: u32, code: u32, message: String },
}

impl std::fmt::Display for H2Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            H2Error::Connection { code, message } => write!(f, "connection error {code}: {message}"),
            H2Error::Stream { id, code, message } => write!(f, "stream {id} error {code}: {message}"),
        }
    }
}

impl std::error::Error for H2Error {}

fn conn_err(message: impl Into<String>, code: u32) -> H2Error {
    H2Error::Connection {
        code,
        message: message.into(),
    }
}

fn stream_err(id: u32, message: impl Into<String>, code: u32) -> H2Error {
    H2Error::Stream {
        id,
        code,
        message: message.into(),
    }
}

type H2Result<T> = Result<T, H2Error>;

// ---------------------------------------------------------------------- marcos

/// Un marco HTTP/2.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Frame {
    pub kind: u8,
    pub flags: u8,
    pub stream_id: u32,
    pub payload: Vec<u8>,
}

impl Frame {
    pub fn new(kind: u8, flags: u8, stream_id: u32, payload: impl Into<Vec<u8>>) -> Frame {
        Frame {
            kind,
            flags,
            stream_id,
            payload: payload.into(),
        }
    }

    pub fn has(&self, flag: u8) -> bool {
        self.flags & flag != 0
    }

    pub fn name(&self) -> String {
        match self.kind {
            FRAME_DATA => "DATA".into(),
            FRAME_HEADERS => "HEADERS".into(),
            FRAME_PRIORITY => "PRIORITY".into(),
            FRAME_RST_STREAM => "RST_STREAM".into(),
            FRAME_SETTINGS => "SETTINGS".into(),
            FRAME_PUSH_PROMISE => "PUSH_PROMISE".into(),
            FRAME_PING => "PING".into(),
            FRAME_GOAWAY => "GOAWAY".into(),
            FRAME_WINDOW_UPDATE => "WINDOW_UPDATE".into(),
            FRAME_CONTINUATION => "CONTINUATION".into(),
            other => format!("UNKNOWN(0x{other:x})"),
        }
    }

    /// Cabecera de 9 octetos + carga.
    pub fn serialize(&self) -> Vec<u8> {
        let len = self.payload.len().min(MAX_ALLOWED_FRAME_SIZE as usize) as u32;
        let mut out = Vec::with_capacity(FRAME_HEADER_SIZE + self.payload.len());
        out.extend_from_slice(&len.to_be_bytes()[1..]);
        out.push(self.kind);
        out.push(self.flags);
        out.extend_from_slice(&(self.stream_id & 0x7FFF_FFFF).to_be_bytes());
        out.extend_from_slice(&self.payload);
        out
    }
}

/// `(longitud, tipo, flags, stream)`; el bit reservado se ignora.
pub fn parse_frame_header(data: &[u8]) -> Option<(usize, u8, u8, u32)> {
    if data.len() < FRAME_HEADER_SIZE {
        return None;
    }
    let length = (data[0] as usize) << 16 | (data[1] as usize) << 8 | data[2] as usize;
    let stream = u32::from_be_bytes([data[5], data[6], data[7], data[8]]) & 0x7FFF_FFFF;
    Some((length, data[3], data[4], stream))
}

/// Quita la longitud de relleno y el relleno de un marco PADDED.
pub fn strip_padding(payload: &[u8], flags: u8) -> H2Result<&[u8]> {
    if flags & FLAG_PADDED == 0 {
        return Ok(payload);
    }
    let Some((&pad, body)) = payload.split_first() else {
        return Err(conn_err("padded frame without a pad length", ERROR_PROTOCOL_ERROR));
    };
    if pad as usize > body.len() {
        return Err(conn_err("padding longer than the frame payload", ERROR_PROTOCOL_ERROR));
    }
    Ok(&body[..body.len() - pad as usize])
}

pub fn encode_settings(values: &[(u16, u32)]) -> Vec<u8> {
    let mut out = Vec::with_capacity(values.len() * 6);
    for (key, value) in values {
        out.extend_from_slice(&key.to_be_bytes());
        out.extend_from_slice(&value.to_be_bytes());
    }
    out
}

pub fn decode_settings(payload: &[u8]) -> H2Result<Vec<(u16, u32)>> {
    if payload.len() % 6 != 0 {
        return Err(conn_err(
            "SETTINGS payload is not a multiple of 6",
            ERROR_FRAME_SIZE_ERROR,
        ));
    }
    Ok(payload
        .chunks(6)
        .map(|c| {
            (
                u16::from_be_bytes([c[0], c[1]]),
                u32::from_be_bytes([c[2], c[3], c[4], c[5]]),
            )
        })
        .collect())
}

/// Rechaza los valores fuera de rango de RFC 9113 6.5.2.
pub fn validate_settings(settings: &[(u16, u32)]) -> H2Result<()> {
    for &(key, value) in settings {
        match key {
            SETTINGS_ENABLE_PUSH if value > 1 => {
                return Err(conn_err("ENABLE_PUSH must be 0 or 1", ERROR_PROTOCOL_ERROR));
            }
            SETTINGS_INITIAL_WINDOW_SIZE if value as i64 > MAX_WINDOW_SIZE => {
                return Err(conn_err("INITIAL_WINDOW_SIZE above 2^31-1", ERROR_FLOW_CONTROL_ERROR));
            }
            SETTINGS_MAX_FRAME_SIZE if !(DEFAULT_MAX_FRAME_SIZE..=MAX_ALLOWED_FRAME_SIZE).contains(&value) => {
                return Err(conn_err("MAX_FRAME_SIZE out of range", ERROR_PROTOCOL_ERROR));
            }
            _ => {}
        }
    }
    Ok(())
}

/// Una direccion de una ventana (de conexion o de stream).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FlowControlWindow {
    pub available: i64,
}

impl FlowControlWindow {
    pub fn new(initial: u32) -> FlowControlWindow {
        FlowControlWindow {
            available: initial as i64,
        }
    }

    pub fn consume(&mut self, amount: usize) -> H2Result<()> {
        if amount as i64 > self.available {
            return Err(conn_err(
                format!("peer sent {amount} octets with {} of window", self.available),
                ERROR_FLOW_CONTROL_ERROR,
            ));
        }
        self.available -= amount as i64;
        Ok(())
    }

    pub fn credit(&mut self, amount: u32) -> H2Result<()> {
        if amount == 0 {
            return Err(conn_err("WINDOW_UPDATE of 0", ERROR_PROTOCOL_ERROR));
        }
        if self.available + amount as i64 > MAX_WINDOW_SIZE {
            return Err(conn_err("window grew past 2^31-1", ERROR_FLOW_CONTROL_ERROR));
        }
        self.available += amount as i64;
        Ok(())
    }

    /// Aplica un cambio de SETTINGS_INITIAL_WINDOW_SIZE a una ventana viva.
    pub fn adjust_initial(&mut self, delta: i64) -> H2Result<()> {
        self.available += delta;
        if self.available > MAX_WINDOW_SIZE {
            return Err(conn_err("window grew past 2^31-1", ERROR_FLOW_CONTROL_ERROR));
        }
        Ok(())
    }
}

// --------------------------------------------------------------------- streams

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StreamState {
    Idle,
    Open,
    HalfClosedRemote,
    HalfClosedLocal,
    Closed,
}

impl StreamState {
    pub fn as_str(self) -> &'static str {
        match self {
            StreamState::Idle => "idle",
            StreamState::Open => "open",
            StreamState::HalfClosedRemote => "half-closed(remote)",
            StreamState::HalfClosedLocal => "half-closed(local)",
            StreamState::Closed => "closed",
        }
    }
}

struct Stream {
    id: u32,
    state: StreamState,
    headers: Option<Vec<(String, String)>>,
    body: Vec<u8>,
    trailers: Vec<(String, String)>,
    inbound: FlowControlWindow,
    outbound: FlowControlWindow,
    reset_code: Option<u32>,
    pending_output: VecDeque<u8>,
    pending_end_stream: bool,
    body_rejected: bool,
}

impl Stream {
    fn new(id: u32, initial_window: u32) -> Stream {
        Stream {
            id,
            state: StreamState::Idle,
            headers: None,
            body: Vec::new(),
            trailers: Vec::new(),
            inbound: FlowControlWindow::new(DEFAULT_INITIAL_WINDOW_SIZE),
            outbound: FlowControlWindow::new(initial_window),
            reset_code: None,
            pending_output: VecDeque::new(),
            pending_end_stream: false,
            body_rejected: false,
        }
    }

    fn closed(&self) -> bool {
        self.state == StreamState::Closed
    }

    fn open_remote(&mut self, end_stream: bool) {
        self.state = if end_stream {
            StreamState::HalfClosedRemote
        } else {
            StreamState::Open
        };
    }

    fn end_remote(&mut self) {
        self.state = match self.state {
            StreamState::Open => StreamState::HalfClosedRemote,
            StreamState::HalfClosedLocal => StreamState::Closed,
            other => other,
        };
    }

    fn end_local(&mut self) {
        self.state = match self.state {
            StreamState::Open | StreamState::Idle => StreamState::HalfClosedLocal,
            StreamState::HalfClosedRemote => StreamState::Closed,
            other => other,
        };
    }
}

// ---------------------------------------------------------- validacion campos

fn is_lower_tchar(b: u8) -> bool {
    b.is_ascii_lowercase() || b.is_ascii_digit() || b"!#$%&'*+-.^_`|~".contains(&b)
}

/// Por que `name` no es un nombre de campo HTTP/2 valido.
pub fn field_name_problem(name: &str) -> Option<String> {
    if name.is_empty() || !name.bytes().all(is_lower_tchar) {
        return Some(format!("invalid header name {name:?}"));
    }
    None
}

/// Por que `value` no es un valor valido (RFC 9113 8.2.1).
pub fn field_value_problem(value: &str) -> Option<&'static str> {
    if value.bytes().any(|b| b == b'\r' || b == b'\n' || b == 0) {
        return Some("header value contains CR, LF or NUL");
    }
    if value.starts_with([' ', '\t']) || value.ends_with([' ', '\t']) {
        return Some("header value has leading or trailing whitespace");
    }
    None
}

/// Une campos repetidos como HTTP/1 (`cookie` con `"; "`, el resto `", "`).
pub fn combine_field_values(fields: &[(String, String)]) -> Result<Vec<(String, String)>, String> {
    let mut out: Vec<(String, String)> = Vec::new();
    for (name, value) in fields {
        match out.iter_mut().find(|(n, _)| n == name) {
            Some((_, existing)) => {
                if name == "content-length" || name == "host" {
                    if existing != value {
                        return Err(format!("conflicting duplicate {name} field"));
                    }
                    continue;
                }
                existing.push_str(if name == "cookie" { "; " } else { ", " });
                existing.push_str(value);
            }
            None => out.push((name.clone(), value.clone())),
        }
    }
    Ok(out)
}

/// Pseudo-cabeceras y campos normales de una peticion (RFC 9113 8.3.1).
#[allow(clippy::type_complexity)]
pub fn validate_request_headers(
    headers: &[(String, String)],
    stream_id: u32,
) -> H2Result<(HashMap<String, String>, Vec<(String, String)>)> {
    let bad = |m: String| stream_err(stream_id, m, ERROR_PROTOCOL_ERROR);
    let mut seen_regular = false;
    let mut pseudo: HashMap<String, String> = HashMap::new();
    let mut regular = Vec::new();
    for (name, value) in headers {
        if let Some(problem) = field_value_problem(value) {
            return Err(bad(format!("{problem} in {name:?}")));
        }
        if name.starts_with(':') {
            if seen_regular {
                return Err(bad("pseudo-header after a regular field".into()));
            }
            if !PSEUDO_REQUEST_HEADERS.contains(&name.as_str()) {
                return Err(bad(format!("unknown request pseudo-header {name}")));
            }
            if pseudo.contains_key(name) {
                return Err(bad(format!("duplicate pseudo-header {name}")));
            }
            pseudo.insert(name.clone(), value.clone());
            continue;
        }
        seen_regular = true;
        if name.to_ascii_lowercase() != *name {
            return Err(bad(format!("header name {name:?} is not lowercase")));
        }
        if let Some(problem) = field_name_problem(name) {
            return Err(bad(problem));
        }
        if FORBIDDEN_HEADERS.contains(&name.as_str()) {
            return Err(bad(format!("connection-specific header {name:?}")));
        }
        if name == "te" && !value.eq_ignore_ascii_case("trailers") {
            return Err(bad("te may only carry 'trailers'".into()));
        }
        regular.push((name.clone(), value.clone()));
    }
    if pseudo.get(":method").map(String::as_str) == Some("CONNECT") {
        if pseudo.contains_key(":scheme") || pseudo.contains_key(":path") {
            return Err(bad("CONNECT takes neither :scheme nor :path".into()));
        }
        if !pseudo.contains_key(":authority") {
            return Err(bad("CONNECT requires :authority".into()));
        }
    } else {
        for required in [":method", ":scheme", ":path"] {
            if !pseudo.contains_key(required) {
                return Err(bad(format!("missing {required}")));
            }
        }
        if pseudo.get(":path").is_some_and(|p| p.is_empty()) {
            return Err(bad(":path must not be empty".into()));
        }
    }
    Ok((pseudo, regular))
}

// ------------------------------------------------------------------- conexion

/// Limites de una conexion HTTP/2.
#[derive(Debug, Clone)]
pub struct H2Config {
    pub max_streams: u32,
    pub max_body_bytes: Option<usize>,
    pub max_header_bytes: Option<usize>,
    /// Tope de hilos de handler de todo el servidor.
    pub max_handler_threads: usize,
}

impl Default for H2Config {
    fn default() -> Self {
        H2Config {
            max_streams: 100,
            max_body_bytes: None,
            max_header_bytes: None,
            max_handler_threads: 64,
        }
    }
}

struct PendingHeaders {
    stream_id: u32,
    buffer: Vec<u8>,
    end_stream: bool,
    /// Stream ya reseteado: se decodifica y se ignora.
    ignored: bool,
    /// Stream rechazado por concurrencia: tras decodificar, RST REFUSED.
    refused: bool,
}

struct Job {
    stream_id: u32,
    request: Request,
}

struct ConnState {
    writer: Box<dyn Write + Send>,
    broken: bool,
    streams: HashMap<u32, Stream>,
    recently_reset: VecDeque<u32>,
    recently_reset_set: HashSet<u32>,
    /// Streams rechazados por el limite de concurrencia (subconjunto de
    /// `recently_reset`): un RST_STREAM del par sobre ellos tambien cuenta
    /// como Rapid Reset, o un atacante que llena el limite escaparia al contador.
    refused: HashSet<u32>,
    decoder: Decoder,
    encoder: Encoder,
    inbound: FlowControlWindow,
    outbound: FlowControlWindow,
    local_settings: Vec<(u16, u32)>,
    peer_initial_window: u32,
    peer_max_frame_size: u32,
    last_stream_id: u32,
    goaway_sent: bool,
    pending_headers: Option<PendingHeaders>,
    closed: bool,
    reading: bool,
    abandoned: bool,
    inflight: HashSet<u32>,
    early_resets: VecDeque<Instant>,
    control_frames: VecDeque<Instant>,
    continuations: u32,
    queue: VecDeque<Job>,
    active_handlers: usize,
    idle_handlers: usize,
    workers_to_spawn: usize,
    producers: usize,
    streams_to_produce: Vec<(u32, ChunkStream)>,
    /// Streams con la peticion completa, pendientes de validar y encolar.
    ready: Vec<u32>,
    max_header: Option<usize>,
    max_body: Option<usize>,
}

struct Shared {
    state: Mutex<ConnState>,
    output_ready: Condvar,
    /// Despierta a handlers ociosos cuando llega trabajo o se cierra.
    work_ready: Condvar,
    app: Arc<App>,
    config: H2Config,
    client: SocketAddr,
    tls: Option<Arc<crate::tls::TlsInfo>>,
    max_handlers: usize,
    global_handlers: Arc<AtomicUsize>,
}

impl Shared {
    fn lock(&self) -> MutexGuard<'_, ConnState> {
        self.state.lock().unwrap_or_else(|p| p.into_inner())
    }
}

impl ConnState {
    fn send(&mut self, frame: Frame) {
        if self.broken {
            return;
        }
        if self.writer.write_all(&frame.serialize()).is_err() || self.writer.flush().is_err() {
            // El par se fue: nada mas puede enviarse.
            self.broken = true;
            self.abandoned = true;
        }
    }

    fn send_settings(&mut self, ack: bool) {
        if ack {
            self.send(Frame::new(FRAME_SETTINGS, FLAG_ACK, 0, Vec::new()));
        } else {
            let payload = encode_settings(&self.local_settings);
            self.send(Frame::new(FRAME_SETTINGS, 0, 0, payload));
        }
    }

    fn send_goaway(&mut self, code: u32, debug: &[u8]) {
        if self.goaway_sent {
            return;
        }
        self.goaway_sent = true;
        let mut payload = (self.last_stream_id & 0x7FFF_FFFF).to_be_bytes().to_vec();
        payload.extend_from_slice(&code.to_be_bytes());
        payload.extend_from_slice(debug);
        self.send(Frame::new(FRAME_GOAWAY, 0, 0, payload));
    }

    fn send_rst_stream(&mut self, stream_id: u32, code: u32) {
        self.send(Frame::new(FRAME_RST_STREAM, 0, stream_id, code.to_be_bytes().to_vec()));
    }

    fn local(&self, key: u16) -> Option<u32> {
        self.local_settings.iter().find(|(k, _)| *k == key).map(|(_, v)| *v)
    }

    fn remember_reset(&mut self, stream_id: u32) {
        if self.recently_reset_set.insert(stream_id) {
            self.recently_reset.push_back(stream_id);
        }
        while self.recently_reset.len() > RECENTLY_RESET_STREAMS {
            if let Some(old) = self.recently_reset.pop_front() {
                self.recently_reset_set.remove(&old);
                self.refused.remove(&old);
            }
        }
    }

    /// Olvida los streams cerrados para liberar cuerpos y cabeceras.
    fn release_closed_streams(&mut self) {
        let closed: Vec<(u32, bool)> = self
            .streams
            .values()
            .filter(|s| s.closed())
            .map(|s| (s.id, s.reset_code.is_some()))
            .collect();
        for (id, reset) in closed {
            self.streams.remove(&id);
            if reset {
                self.remember_reset(id);
            }
        }
    }

    fn count_abuse(events: &mut VecDeque<Instant>, limit: usize, what: &str) -> H2Result<()> {
        let now = Instant::now();
        events.push_back(now);
        while events.front().is_some_and(|t| now.duration_since(*t) > ABUSE_WINDOW) {
            events.pop_front();
        }
        if events.len() > limit {
            return Err(conn_err(format!("too many {what}"), ERROR_ENHANCE_YOUR_CALM));
        }
        Ok(())
    }

    fn stream_closed(&self, id: u32) -> bool {
        self.streams.get(&id).map_or(true, Stream::closed)
    }

    fn reset_stream(&mut self, id: u32, code: u32) {
        if let Some(stream) = self.streams.get_mut(&id) {
            stream.state = StreamState::Closed;
            stream.reset_code = Some(code);
        }
        self.send_rst_stream(id, code);
    }

    // -------------------------------------------------------------- salida

    fn send_header_block(&mut self, stream_id: u32, block: Vec<u8>, end_stream: bool) {
        let limit = self.peer_max_frame_size as usize;
        let mut chunks = block.chunks(limit.max(1)).map(<[u8]>::to_vec).collect::<VecDeque<_>>();
        if chunks.is_empty() {
            chunks.push_back(Vec::new());
        }
        let first = chunks.pop_front().unwrap_or_default();
        let mut flags = if chunks.is_empty() { FLAG_END_HEADERS } else { 0 };
        if end_stream {
            flags |= FLAG_END_STREAM;
        }
        self.send(Frame::new(FRAME_HEADERS, flags, stream_id, first));
        while let Some(piece) = chunks.pop_front() {
            let flags = if chunks.is_empty() { FLAG_END_HEADERS } else { 0 };
            self.send(Frame::new(FRAME_CONTINUATION, flags, stream_id, piece));
        }
    }

    /// Envia lo que las ventanas permiten; el resto espera un WINDOW_UPDATE.
    fn flush_stream(&mut self, id: u32) -> bool {
        let limit = self.peer_max_frame_size as i64;
        loop {
            let Some(stream) = self.streams.get_mut(&id) else {
                return false;
            };
            if stream.pending_output.is_empty() {
                break;
            }
            let allowed = limit.min(stream.outbound.available).min(self.outbound.available);
            if allowed <= 0 {
                return false;
            }
            let take = (allowed as usize).min(stream.pending_output.len());
            let chunk: Vec<u8> = stream.pending_output.drain(..take).collect();
            stream.outbound.available -= take as i64;
            self.outbound.available -= take as i64;
            let last = stream.pending_output.is_empty() && stream.pending_end_stream;
            self.send(Frame::new(
                FRAME_DATA,
                if last { FLAG_END_STREAM } else { 0 },
                id,
                chunk,
            ));
        }
        if let Some(stream) = self.streams.get_mut(&id) {
            if stream.pending_end_stream {
                stream.pending_end_stream = false;
                stream.end_local();
            }
        }
        true
    }

    fn flush_all(&mut self) {
        let ids: Vec<u32> = self
            .streams
            .values()
            .filter(|s| !s.pending_output.is_empty() && !s.closed())
            .map(|s| s.id)
            .collect();
        for id in ids {
            self.flush_stream(id);
        }
    }

    /// Envia una respuesta; un cuerpo `Stream` queda en `streams_to_produce`.
    fn send_response(&mut self, id: u32, response: Response, send_body: bool) {
        let status = response.status;
        let allows_body = status_allows_body(status);
        let streaming = matches!(response.body, Body::Stream(_));
        let send_body = send_body && allows_body;
        let mut fields: Vec<(String, String)> = vec![(":status".into(), status.to_string())];
        let mut has_content_length = false;
        for (name, value) in response.headers.iter() {
            let lowered = name.to_ascii_lowercase();
            if FORBIDDEN_HEADERS.contains(&lowered.as_str())
                || field_name_problem(&lowered).is_some()
                || field_value_problem(value).is_some()
            {
                continue;
            }
            if lowered == "content-length" {
                if (100..200).contains(&status) || status == 204 {
                    continue;
                }
                if send_body && !streaming {
                    continue; // el DATA real decide la longitud
                }
                has_content_length = true;
            }
            fields.push((lowered, value.to_string()));
        }
        match response.body {
            Body::Stream(chunks) if send_body => {
                let block = self.encoder.encode(&fields);
                self.send_header_block(id, block, false);
                self.streams_to_produce.push((id, chunks));
            }
            body => {
                let full = match body {
                    Body::Full(b) => b,
                    Body::Stream(_) => Vec::new(),
                };
                if allows_body && !streaming && !has_content_length {
                    // HEAD describe la representacion aunque omita el DATA.
                    fields.push(("content-length".into(), full.len().to_string()));
                }
                let body = if send_body { full } else { Vec::new() };
                let block = self.encoder.encode(&fields);
                self.send_header_block(id, block, body.is_empty());
                if let Some(stream) = self.streams.get_mut(&id) {
                    if body.is_empty() {
                        stream.end_local();
                    } else {
                        stream.pending_output.extend(body);
                        stream.pending_end_stream = true;
                    }
                }
                self.flush_stream(id);
            }
        }
    }

    /// Responde sin despachar (413/431) y corta la subida (RFC 9113 8.1).
    fn refuse_early(&mut self, id: u32, response: Response) {
        if let Some(stream) = self.streams.get_mut(&id) {
            stream.body_rejected = true;
            stream.body = Vec::new();
        }
        self.send_response(id, response, true);
        let Some(stream) = self.streams.get_mut(&id) else {
            return;
        };
        if stream.closed() {
            return;
        }
        if stream.pending_output.is_empty() {
            stream.state = StreamState::Closed;
            stream.reset_code = Some(ERROR_NO_ERROR);
            self.send_rst_stream(id, ERROR_NO_ERROR);
        }
    }

    // ------------------------------------------------------------- entrada

    fn handle_frame(&mut self, shared: &Shared, frame: Frame) -> H2Result<()> {
        if self.pending_headers.is_some() && frame.kind != FRAME_CONTINUATION {
            return Err(conn_err(
                "expected CONTINUATION after an unfinished header block",
                ERROR_PROTOCOL_ERROR,
            ));
        }
        let outcome = match frame.kind {
            FRAME_DATA => self.on_data(frame),
            FRAME_HEADERS => self.on_headers(shared, frame),
            FRAME_PRIORITY => self.on_priority(frame),
            FRAME_RST_STREAM => self.on_rst_stream(frame),
            FRAME_SETTINGS => self.on_settings(frame),
            FRAME_PUSH_PROMISE => Err(conn_err(
                "server push is disabled by our SETTINGS",
                ERROR_PROTOCOL_ERROR,
            )),
            FRAME_PING => self.on_ping(frame),
            FRAME_GOAWAY => self.on_goaway(frame),
            FRAME_WINDOW_UPDATE => self.on_window_update(frame),
            FRAME_CONTINUATION => self.on_continuation(shared, frame),
            // RFC 9113 4.1: tipos desconocidos se descartan.
            _ => Ok(()),
        };
        match outcome {
            Err(H2Error::Stream { id, code, .. }) => self.reset_stream(id, code),
            Err(e) => return Err(e),
            Ok(()) => {}
        }
        self.release_closed_streams();
        Ok(())
    }

    fn require_stream_id(frame: &Frame, zero: bool) -> H2Result<()> {
        if zero && frame.stream_id != 0 {
            return Err(conn_err(
                format!("{} must use stream 0", frame.name()),
                ERROR_PROTOCOL_ERROR,
            ));
        }
        if !zero && frame.stream_id == 0 {
            return Err(conn_err(
                format!("{} must not use stream 0", frame.name()),
                ERROR_PROTOCOL_ERROR,
            ));
        }
        Ok(())
    }

    fn on_settings(&mut self, frame: Frame) -> H2Result<()> {
        Self::require_stream_id(&frame, true)?;
        if frame.has(FLAG_ACK) {
            if !frame.payload.is_empty() {
                return Err(conn_err("SETTINGS ack carries a payload", ERROR_FRAME_SIZE_ERROR));
            }
            return Ok(());
        }
        Self::count_abuse(&mut self.control_frames, MAX_CONTROL_FRAMES, "control frames")?;
        let settings = decode_settings(&frame.payload)?;
        validate_settings(&settings)?;
        for (key, value) in settings {
            match key {
                SETTINGS_INITIAL_WINDOW_SIZE => {
                    let delta = value as i64 - self.peer_initial_window as i64;
                    // RFC 9113 6.9.2: el cambio se aplica a todos los streams vivos.
                    for stream in self.streams.values_mut() {
                        stream.outbound.adjust_initial(delta)?;
                    }
                    self.peer_initial_window = value;
                    if delta > 0 {
                        self.flush_all();
                    }
                }
                SETTINGS_HEADER_TABLE_SIZE => self.encoder.set_max_size(value as usize),
                SETTINGS_MAX_FRAME_SIZE => self.peer_max_frame_size = value,
                _ => {}
            }
        }
        self.send_settings(true);
        Ok(())
    }

    fn on_ping(&mut self, frame: Frame) -> H2Result<()> {
        Self::require_stream_id(&frame, true)?;
        if frame.payload.len() != 8 {
            return Err(conn_err("PING payload must be 8 octets", ERROR_FRAME_SIZE_ERROR));
        }
        if !frame.has(FLAG_ACK) {
            Self::count_abuse(&mut self.control_frames, MAX_CONTROL_FRAMES, "control frames")?;
            self.send(Frame::new(FRAME_PING, FLAG_ACK, 0, frame.payload));
        }
        Ok(())
    }

    fn on_goaway(&mut self, frame: Frame) -> H2Result<()> {
        Self::require_stream_id(&frame, true)?;
        self.closed = true;
        Ok(())
    }

    fn on_priority(&mut self, frame: Frame) -> H2Result<()> {
        Self::require_stream_id(&frame, false)?;
        if frame.payload.len() != 5 {
            return Err(stream_err(
                frame.stream_id,
                "PRIORITY payload must be 5 octets",
                ERROR_FRAME_SIZE_ERROR,
            ));
        }
        Ok(()) // consultiva y obsoleta en RFC 9113: se lee y no se usa
    }

    fn on_rst_stream(&mut self, frame: Frame) -> H2Result<()> {
        Self::require_stream_id(&frame, false)?;
        if frame.payload.len() != 4 {
            return Err(conn_err("RST_STREAM payload must be 4 octets", ERROR_FRAME_SIZE_ERROR));
        }
        let id = frame.stream_id;
        let code = u32::from_be_bytes([frame.payload[0], frame.payload[1], frame.payload[2], frame.payload[3]]);
        let inflight = self.inflight.contains(&id);
        match self.streams.get_mut(&id) {
            None => {
                if id > self.last_stream_id {
                    return Err(conn_err("RST_STREAM on an idle stream", ERROR_PROTOCOL_ERROR));
                }
                if inflight || self.refused.remove(&id) {
                    Self::count_abuse(&mut self.early_resets, MAX_EARLY_RESETS, "stream resets")?;
                }
            }
            Some(stream) => {
                let early = !stream.closed() && inflight;
                stream.state = StreamState::Closed;
                stream.reset_code = Some(code);
                if early {
                    // Cancelado antes de responder: barato para el par, caro aqui.
                    Self::count_abuse(&mut self.early_resets, MAX_EARLY_RESETS, "stream resets")?;
                }
            }
        }
        Ok(())
    }

    fn on_window_update(&mut self, frame: Frame) -> H2Result<()> {
        if frame.payload.len() != 4 {
            return Err(conn_err(
                "WINDOW_UPDATE payload must be 4 octets",
                ERROR_FRAME_SIZE_ERROR,
            ));
        }
        let increment =
            u32::from_be_bytes([frame.payload[0], frame.payload[1], frame.payload[2], frame.payload[3]]) & 0x7FFF_FFFF;
        if frame.stream_id == 0 {
            self.outbound.credit(increment)?;
            self.flush_all();
            return Ok(());
        }
        let Some(stream) = self.streams.get_mut(&frame.stream_id) else {
            return Ok(());
        };
        if let Err(e) = stream.outbound.credit(increment) {
            return Err(stream_err(frame.stream_id, e.to_string(), ERROR_FLOW_CONTROL_ERROR));
        }
        self.flush_stream(frame.stream_id);
        Ok(())
    }

    fn on_headers(&mut self, shared: &Shared, frame: Frame) -> H2Result<()> {
        Self::require_stream_id(&frame, false)?;
        let id = frame.stream_id;
        if id % 2 == 0 {
            return Err(conn_err("clients open odd-numbered streams only", ERROR_PROTOCOL_ERROR));
        }
        let mut ignored = false;
        let mut refused = false;
        if !self.streams.contains_key(&id) && id <= self.last_stream_id {
            if !self.recently_reset_set.contains(&id) {
                return Err(conn_err("stream identifiers must increase", ERROR_PROTOCOL_ERROR));
            }
            // RFC 9113 5.4.2: se ignora, pero el bloque se decodifica igual.
            ignored = true;
        }
        let mut payload = strip_padding(&frame.payload, frame.flags)?;
        if frame.has(FLAG_PRIORITY) {
            if payload.len() < 5 {
                return Err(conn_err("HEADERS priority block truncated", ERROR_FRAME_SIZE_ERROR));
            }
            payload = &payload[5..];
        }
        if !ignored && !self.streams.contains_key(&id) {
            let limit = self.local(SETTINGS_MAX_CONCURRENT_STREAMS).unwrap_or(u32::MAX) as usize;
            let mut live: HashSet<u32> = self.streams.values().filter(|s| !s.closed()).map(|s| s.id).collect();
            live.extend(self.inflight.iter().copied());
            self.last_stream_id = self.last_stream_id.max(id);
            if live.len() >= limit {
                // Un stream rechazado consume su identificador (RFC 9113 5.1.1).
                self.remember_reset(id);
                self.refused.insert(id);
                ignored = true;
                refused = true;
            } else {
                self.streams.insert(id, Stream::new(id, self.peer_initial_window));
            }
        }
        self.pending_headers = Some(PendingHeaders {
            stream_id: id,
            buffer: payload.to_vec(),
            end_stream: frame.has(FLAG_END_STREAM),
            ignored,
            refused,
        });
        self.continuations = 0;
        self.check_header_block_size()?;
        if frame.has(FLAG_END_HEADERS) {
            self.finish_header_block(shared)?;
        }
        Ok(())
    }

    fn on_continuation(&mut self, shared: &Shared, frame: Frame) -> H2Result<()> {
        let Some(pending) = self.pending_headers.as_mut() else {
            return Err(conn_err(
                "CONTINUATION without an open header block",
                ERROR_PROTOCOL_ERROR,
            ));
        };
        if frame.stream_id != pending.stream_id {
            return Err(conn_err("CONTINUATION on a different stream", ERROR_PROTOCOL_ERROR));
        }
        pending.buffer.extend_from_slice(&frame.payload);
        self.continuations += 1;
        if frame.payload.is_empty() && !frame.has(FLAG_END_HEADERS) {
            Self::count_abuse(&mut self.control_frames, MAX_CONTROL_FRAMES, "empty frames")?;
        }
        if self.continuations > MAX_CONTINUATION_FRAMES {
            return Err(conn_err("too many CONTINUATION frames", ERROR_ENHANCE_YOUR_CALM));
        }
        self.check_header_block_size()?;
        if frame.has(FLAG_END_HEADERS) {
            self.finish_header_block(shared)?;
        }
        Ok(())
    }

    fn check_header_block_size(&self) -> H2Result<()> {
        // Un bloque cortado no se puede decodificar y la tabla es compartida:
        // un bloque excesivo solo puede terminar la conexion.
        if let (Some(limit), Some(p)) = (self.max_header, self.pending_headers.as_ref()) {
            if p.buffer.len() > limit {
                return Err(conn_err(
                    format!("header block over the {limit} octet limit"),
                    ERROR_ENHANCE_YOUR_CALM,
                ));
            }
        }
        Ok(())
    }

    fn finish_header_block(&mut self, shared: &Shared) -> H2Result<()> {
        let Some(p) = self.pending_headers.take() else {
            return Ok(());
        };
        let id = p.stream_id;
        let decoded = self.decoder.decode(&p.buffer, shared.config.max_header_bytes);
        let headers = match decoded {
            Ok(h) => h,
            Err(HpackError::HeaderListTooLarge(_)) => {
                if p.refused {
                    self.send_rst_stream(id, ERROR_REFUSED_STREAM);
                }
                if p.ignored || self.stream_closed(id) {
                    return Ok(());
                }
                if let Some(stream) = self.streams.get_mut(&id) {
                    if stream.headers.is_none() {
                        stream.open_remote(p.end_stream);
                    }
                }
                self.refuse_early(id, Response::text("Request Header Fields Too Large").status(431));
                return Ok(());
            }
            Err(HpackError::Invalid(m)) => return Err(conn_err(m, ERROR_COMPRESSION_ERROR)),
        };
        if p.refused {
            return Err(stream_err(id, "too many concurrent streams", ERROR_REFUSED_STREAM));
        }
        if p.ignored || self.stream_closed(id) {
            return Ok(());
        }
        let Some(stream) = self.streams.get_mut(&id) else {
            return Ok(());
        };
        if stream.headers.is_some() {
            if !p.end_stream {
                return Err(stream_err(id, "trailers without END_STREAM", ERROR_PROTOCOL_ERROR));
            }
            stream.trailers = headers;
            stream.end_remote();
            return self.dispatch_pending(id);
        }
        let declared_too_large = shared.config.max_body_bytes.is_some_and(|limit| {
            headers
                .iter()
                .find(|(n, _)| n == "content-length")
                .and_then(|(_, v)| v.parse::<u64>().ok())
                .is_some_and(|n| n > limit as u64)
        });
        stream.headers = Some(headers);
        stream.open_remote(p.end_stream);
        if p.end_stream {
            return self.dispatch_pending(id);
        }
        if declared_too_large {
            self.refuse_early(id, Response::text("Payload Too Large").status(413));
        }
        Ok(())
    }

    fn on_data(&mut self, frame: Frame) -> H2Result<()> {
        Self::require_stream_id(&frame, false)?;
        let id = frame.stream_id;
        let payload = strip_padding(&frame.payload, frame.flags)?.to_vec();
        // La ventana de conexion consume el marco entero, relleno incluido.
        let received = frame.payload.len();
        self.inbound.consume(received)?;
        if received > 0 {
            self.send(Frame::new(
                FRAME_WINDOW_UPDATE,
                0,
                0,
                (received as u32).to_be_bytes().to_vec(),
            ));
            self.inbound.credit(received as u32)?;
        }
        if payload.is_empty() && !frame.has(FLAG_END_STREAM) {
            Self::count_abuse(&mut self.control_frames, MAX_CONTROL_FRAMES, "empty frames")?;
        }
        let max_body = self.max_body;
        let Some(stream) = self.streams.get_mut(&id) else {
            return Ok(());
        };
        if stream.closed() {
            return Ok(());
        }
        if !matches!(stream.state, StreamState::Open | StreamState::HalfClosedLocal) {
            return Err(stream_err(id, "DATA on a stream that is not open", ERROR_STREAM_CLOSED));
        }
        if let Err(e) = stream.inbound.consume(received) {
            return Err(stream_err(id, e.to_string(), ERROR_FLOW_CONTROL_ERROR));
        }
        if stream.body_rejected {
            // El 413 ya salio; el resto se descarta sin devolver ventana.
            if frame.has(FLAG_END_STREAM) {
                stream.end_remote();
            }
            return Ok(());
        }
        if max_body.is_some_and(|limit| stream.body.len() + payload.len() > limit) {
            self.refuse_early(id, Response::text("Payload Too Large").status(413));
            return Ok(());
        }
        stream.body.extend_from_slice(&payload);
        if received > 0 {
            stream.inbound.credit(received as u32).ok();
            self.send(Frame::new(
                FRAME_WINDOW_UPDATE,
                0,
                id,
                (received as u32).to_be_bytes().to_vec(),
            ));
        }
        if frame.has(FLAG_END_STREAM) {
            if let Some(stream) = self.streams.get_mut(&id) {
                stream.end_remote();
            }
            return self.dispatch_pending(id);
        }
        Ok(())
    }

    /// Marca el stream para despacho (el `Shared` no esta disponible aqui).
    fn dispatch_pending(&mut self, id: u32) -> H2Result<()> {
        self.ready.push(id);
        Ok(())
    }

    /// Construye la `Request` y la encola para el pool de handlers.
    fn build_and_queue(&mut self, shared: &Shared, id: u32) -> H2Result<()> {
        let Some(stream) = self.streams.get_mut(&id) else {
            return Ok(());
        };
        let headers = stream.headers.clone().unwrap_or_default();
        let (pseudo, regular) = validate_request_headers(&headers, id)?;
        let target = pseudo.get(":path").cloned().unwrap_or_else(|| "*".into());
        let (path, query) = match target.split_once('?') {
            Some((p, q)) => (p.to_string(), q.to_string()),
            None => (target.clone(), String::new()),
        };
        let mut combined = combine_field_values(&regular).map_err(|m| stream_err(id, m, ERROR_PROTOCOL_ERROR))?;
        if let Some(authority) = pseudo.get(":authority") {
            if !combined.iter().any(|(n, _)| n == "host") {
                combined.push(("host".into(), authority.clone()));
            }
        }
        if let Some((_, declared)) = combined.iter().find(|(n, _)| n == "content-length") {
            let matches = !declared.is_empty()
                && declared.bytes().all(|b| b.is_ascii_digit())
                && declared.parse::<usize>().ok() == Some(stream.body.len());
            if !matches {
                // RFC 9113 8.1.1: el DATA debe coincidir con lo declarado.
                return Err(stream_err(
                    id,
                    "content-length does not match the DATA received",
                    ERROR_PROTOCOL_ERROR,
                ));
            }
        }
        let mut trailer_headers = Headers::new();
        for (name, value) in &stream.trailers {
            if let Some(problem) = field_name_problem(name).or_else(|| field_value_problem(value).map(String::from)) {
                return Err(stream_err(id, format!("trailer: {problem}"), ERROR_PROTOCOL_ERROR));
            }
        }
        let trailers = combine_field_values(&stream.trailers)
            .map_err(|m| stream_err(id, format!("trailer: {m}"), ERROR_PROTOCOL_ERROR))?;
        for (n, v) in trailers {
            trailer_headers.append(&n, v);
        }
        let method = pseudo.get(":method").cloned().unwrap_or_else(|| "GET".into());
        let mut request = Request::new(&method, "/");
        request.path = if path.is_empty() { "/".into() } else { path };
        request.query = crate::http::parse_query_pairs(&query);
        request.query_string = query;
        let mut header_map = Headers::new();
        for (n, v) in combined {
            header_map.append(&n, v);
        }
        request.headers = header_map;
        request.body = std::mem::take(&mut stream.body);
        request.client = shared.client;
        request.version = "HTTP/2".into();
        request.trailers = trailer_headers;
        request.tls = shared.tls.is_some();
        request.tls_info = shared.tls.clone();
        self.inflight.insert(id);
        self.queue.push_back(Job { stream_id: id, request });
        if self.idle_handlers >= self.queue.len() {
            shared.work_ready.notify_one();
            return Ok(());
        }
        let global = shared.global_handlers.load(Ordering::SeqCst);
        if self.active_handlers + self.workers_to_spawn < shared.max_handlers
            && (global < shared.config.max_handler_threads || self.active_handlers + self.workers_to_spawn == 0)
        {
            self.workers_to_spawn += 1;
        }
        Ok(())
    }
}

impl ConnState {
    fn take_ready(&mut self) -> Vec<u32> {
        std::mem::take(&mut self.ready)
    }
}

/// Atiende una conexion HTTP/2 hasta que el par se va o un fallo la cierra.
///
/// `reader` ya puede contener el preface leido al detectar el protocolo;
/// `writer` escribe en el mismo socket.
#[allow(clippy::too_many_arguments)]
pub fn serve_connection<R: Read>(
    mut reader: Reader<R>,
    writer: Box<dyn Write + Send>,
    app: Arc<App>,
    config: H2Config,
    client: SocketAddr,
    tls: Option<Arc<crate::tls::TlsInfo>>,
    global_handlers: Arc<AtomicUsize>,
) -> io::Result<()> {
    let mut local_settings = vec![
        (SETTINGS_ENABLE_PUSH, 0),
        (SETTINGS_MAX_CONCURRENT_STREAMS, config.max_streams),
        (SETTINGS_INITIAL_WINDOW_SIZE, DEFAULT_INITIAL_WINDOW_SIZE),
        (SETTINGS_MAX_FRAME_SIZE, DEFAULT_MAX_FRAME_SIZE),
    ];
    if let Some(limit) = config.max_header_bytes {
        local_settings.push((SETTINGS_MAX_HEADER_LIST_SIZE, limit.min(u32::MAX as usize) as u32));
    }
    let max_handlers = (config.max_streams as usize).clamp(1, MAX_HANDLER_THREADS);
    let shared = Arc::new(Shared {
        state: Mutex::new(ConnState {
            writer,
            broken: false,
            streams: HashMap::new(),
            recently_reset: VecDeque::new(),
            recently_reset_set: HashSet::new(),
            refused: HashSet::new(),
            decoder: Decoder::default(),
            encoder: Encoder::default(),
            inbound: FlowControlWindow::new(DEFAULT_INITIAL_WINDOW_SIZE),
            outbound: FlowControlWindow::new(DEFAULT_INITIAL_WINDOW_SIZE),
            local_settings,
            peer_initial_window: DEFAULT_INITIAL_WINDOW_SIZE,
            peer_max_frame_size: DEFAULT_MAX_FRAME_SIZE,
            last_stream_id: 0,
            goaway_sent: false,
            pending_headers: None,
            closed: false,
            reading: true,
            abandoned: false,
            inflight: HashSet::new(),
            early_resets: VecDeque::new(),
            control_frames: VecDeque::new(),
            continuations: 0,
            queue: VecDeque::new(),
            active_handlers: 0,
            idle_handlers: 0,
            workers_to_spawn: 0,
            producers: 0,
            streams_to_produce: Vec::new(),
            ready: Vec::new(),
            max_header: config.max_header_bytes,
            max_body: config.max_body_bytes,
        }),
        output_ready: Condvar::new(),
        work_ready: Condvar::new(),
        app,
        config,
        client,
        tls,
        max_handlers,
        global_handlers,
    });

    let result = run(&shared, &mut reader);
    {
        let mut state = shared.lock();
        match &result {
            Err(H2Error::Connection { code, message }) => {
                state.abandoned = true;
                let debug: Vec<u8> = message.as_bytes().iter().take(128).copied().collect();
                state.send_goaway(*code, &debug);
            }
            _ => state.send_goaway(ERROR_NO_ERROR, b""),
        }
    }
    finish(&shared);
    Ok(())
}

fn read_frame<R: Read>(reader: &mut Reader<R>, max_frame: usize) -> Result<Option<Frame>, ReadError> {
    let head = reader.read_exact_vec(FRAME_HEADER_SIZE)?;
    let Some((length, kind, flags, stream_id)) = parse_frame_header(&head) else {
        return Err(ReadError::Closed);
    };
    if length > max_frame {
        return Ok(None);
    }
    let payload = if length > 0 {
        reader.read_exact_vec(length)?
    } else {
        Vec::new()
    };
    Ok(Some(Frame {
        kind,
        flags,
        stream_id,
        payload,
    }))
}

fn run<R: Read>(shared: &Arc<Shared>, reader: &mut Reader<R>) -> H2Result<()> {
    match reader.read_exact_vec(CONNECTION_PREFACE.len()) {
        Ok(p) if p == CONNECTION_PREFACE => {}
        Ok(_) => return Err(conn_err("client preface missing or malformed", ERROR_PROTOCOL_ERROR)),
        Err(_) => return Ok(()),
    }
    shared.lock().send_settings(false);
    loop {
        if shared.lock().closed {
            return Ok(());
        }
        let frame = match read_frame(reader, DEFAULT_MAX_FRAME_SIZE as usize) {
            Ok(Some(f)) => f,
            Ok(None) => {
                return Err(conn_err(
                    format!("frame over the {DEFAULT_MAX_FRAME_SIZE} limit"),
                    ERROR_FRAME_SIZE_ERROR,
                ))
            }
            Err(ReadError::Timeout) => {
                // Un cliente que lee un cuerpo largo o espera un handler lento
                // puede no enviar nada; lo leido a medias sigue en el buffer.
                let state = shared.lock();
                if state.producers > 0 || state.active_handlers > 0 || !state.queue.is_empty() {
                    continue;
                }
                return Ok(());
            }
            Err(_) => return Ok(()),
        };
        let mut state = shared.lock();
        state.handle_frame(shared, frame)?;
        // Streams completos: se validan y encolan.
        for id in state.take_ready() {
            if let Err(e) = state.build_and_queue(shared, id) {
                match e {
                    H2Error::Stream { id, code, .. } => state.reset_stream(id, code),
                    other => return Err(other),
                }
            }
        }
        state.release_closed_streams();
        spawn_pending(shared, &mut state);
        if state.producers > 0 {
            shared.output_ready.notify_all();
        }
        if state.broken {
            return Ok(());
        }
    }
}

/// Lanza los workers y productores que el estado pidio.
fn spawn_pending(shared: &Arc<Shared>, state: &mut ConnState) {
    while state.workers_to_spawn > 0 {
        state.workers_to_spawn -= 1;
        state.active_handlers += 1;
        shared.global_handlers.fetch_add(1, Ordering::SeqCst);
        let worker = Arc::clone(shared);
        let spawned = thread::Builder::new()
            .name("wsbuilder-h2-handler".into())
            .spawn(move || handler_loop(worker));
        if spawned.is_err() {
            state.active_handlers -= 1;
            shared.global_handlers.fetch_sub(1, Ordering::SeqCst);
        }
    }
    for (id, chunks) in std::mem::take(&mut state.streams_to_produce) {
        state.producers += 1;
        let producer = Arc::clone(shared);
        let spawned = thread::Builder::new()
            .name(format!("wsbuilder-h2-stream-{id}"))
            .spawn(move || produce(producer, id, chunks));
        if spawned.is_err() {
            state.producers -= 1;
            state.reset_stream(id, ERROR_INTERNAL_ERROR);
        }
    }
}

fn record(app: &App, request: &Request, status: u16, body_size: usize, started: Instant) {
    if let Some(m) = &app.metrics {
        m.http_response_sent(status, body_size, started.elapsed().as_secs_f64() * 1000.0);
    }
    if let Some(s) = &app.security {
        s.observe_response(request, status);
    }
}

/// Un handler sin trabajo espera un poco antes de terminar: en rafagas
/// sucesivas se reutiliza el hilo en vez de crear otro por peticion.
const HANDLER_IDLE: Duration = Duration::from_secs(2);

fn handler_loop(shared: Arc<Shared>) {
    loop {
        let job = {
            let mut state = shared.lock();
            let mut idle_since: Option<Instant> = None;
            loop {
                if let Some(job) = state.queue.pop_front() {
                    break Some(job);
                }
                let waited = idle_since.get_or_insert_with(Instant::now).elapsed();
                if !state.reading || state.abandoned || waited >= HANDLER_IDLE {
                    break None;
                }
                state.idle_handlers += 1;
                state = shared
                    .work_ready
                    .wait_timeout(state, HANDLER_IDLE - waited)
                    .map(|(g, _)| g)
                    .unwrap_or_else(|p| p.into_inner().0);
                state.idle_handlers -= 1;
            }
        };
        match job {
            Some(job) => run_job(&shared, job),
            None => {
                let mut state = shared.lock();
                state.active_handlers -= 1;
                shared.global_handlers.fetch_sub(1, Ordering::SeqCst);
                shared.output_ready.notify_all();
                return;
            }
        }
    }
}

fn run_job(shared: &Arc<Shared>, job: Job) {
    let Job {
        stream_id: id,
        mut request,
    } = job;
    {
        let mut state = shared.lock();
        if state.abandoned || state.stream_closed(id) {
            // Reseteado mientras esperaba en la cola: la respuesta no tiene destino.
            state.inflight.remove(&id);
            state.release_closed_streams();
            return;
        }
    }
    let started = Instant::now();
    if let Some(m) = &shared.app.metrics {
        m.http_request_started(&request.method, &request.path, request.body.len());
    }
    let outcome = catch_unwind(AssertUnwindSafe(|| shared.app.dispatch(&mut request, false)));
    let mut state = shared.lock();
    state.inflight.remove(&id);
    match outcome {
        Err(p) => {
            shared.app.logs.error(
                "http2",
                &format!("handler error on stream {id}: {}", panic_message(&*p)),
            );
            if !state.abandoned && !state.stream_closed(id) {
                state.reset_stream(id, ERROR_INTERNAL_ERROR);
            }
        }
        Ok(response) => {
            if state.abandoned || state.stream_closed(id) {
                if let Some(m) = &shared.app.metrics {
                    m.http_request_aborted();
                }
            } else {
                let status = response.status;
                let size = response.body_bytes().map_or(0, <[u8]>::len);
                state.send_response(id, response, request.method != "HEAD");
                record(&shared.app, &request, status, size, started);
                spawn_pending(shared, &mut state);
            }
        }
    }
    state.release_closed_streams();
}

/// Envia un cuerpo en streaming trozo a trozo dentro de las ventanas del par.
fn produce(shared: Arc<Shared>, id: u32, chunks: ChunkStream) {
    let outcome = catch_unwind(AssertUnwindSafe(|| {
        for chunk in chunks {
            if chunk.is_empty() {
                continue;
            }
            let mut state = shared.lock();
            if state.abandoned || state.stream_closed(id) {
                return;
            }
            if let Some(stream) = state.streams.get_mut(&id) {
                stream.pending_output.extend(chunk);
            }
            state.flush_stream(id);
            while state
                .streams
                .get(&id)
                .is_some_and(|s| s.pending_output.len() >= MAX_PENDING_STREAM_BYTES)
            {
                if state.abandoned || state.stream_closed(id) || !state.reading {
                    return; // ya no puede llegar credito de ventana
                }
                state = shared
                    .output_ready
                    .wait_timeout(state, Duration::from_millis(500))
                    .map(|(g, _)| g)
                    .unwrap_or_else(|p| p.into_inner().0);
            }
        }
        let mut state = shared.lock();
        if state.abandoned || state.stream_closed(id) {
            return;
        }
        let pending = state.streams.get(&id).is_some_and(|s| !s.pending_output.is_empty());
        if pending {
            if let Some(stream) = state.streams.get_mut(&id) {
                stream.pending_end_stream = true;
            }
            state.flush_stream(id);
        } else {
            state.send(Frame::new(FRAME_DATA, FLAG_END_STREAM, id, Vec::new()));
            if let Some(stream) = state.streams.get_mut(&id) {
                stream.end_local();
            }
        }
    }));
    let mut state = shared.lock();
    if let Err(p) = outcome {
        shared
            .app
            .logs
            .error("http2", &format!("stream {id} body failed: {}", panic_message(&*p)));
        if !state.stream_closed(id) {
            state.reset_stream(id, ERROR_INTERNAL_ERROR);
        }
    }
    state.producers -= 1;
    state.release_closed_streams();
    shared.output_ready.notify_all();
}

/// Deja terminar handlers y cuerpos en curso; despues corta lo que quede.
fn finish(shared: &Arc<Shared>) {
    let deadline = Instant::now() + PRODUCER_GRACE;
    let mut state = shared.lock();
    state.reading = false;
    shared.output_ready.notify_all();
    shared.work_ready.notify_all();
    while state.active_handlers > 0 || state.producers > 0 {
        let left = deadline.saturating_duration_since(Instant::now());
        if left.is_zero() {
            break;
        }
        state = shared
            .output_ready
            .wait_timeout(state, left.min(Duration::from_millis(100)))
            .map(|(g, _)| g)
            .unwrap_or_else(|p| p.into_inner().0);
    }
    state.abandoned = true;
    state.queue.clear();
    shared.output_ready.notify_all();
}

/// `true` si `buffered` empieza (o puede empezar) por el preface.
pub fn could_be_preface(buffered: &[u8]) -> bool {
    let n = buffered.len().min(CONNECTION_PREFACE.len());
    buffered[..n] == CONNECTION_PREFACE[..n]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn frames_settings_and_padding() {
        let frame = Frame::new(FRAME_HEADERS, FLAG_END_HEADERS, 3, b"abc".to_vec());
        let raw = frame.serialize();
        assert_eq!(&raw[..9], &[0, 0, 3, 1, 4, 0, 0, 0, 3]);
        assert_eq!(parse_frame_header(&raw), Some((3, 1, 4, 3)));
        let mut reserved = raw.clone();
        reserved[5] |= 0x80;
        assert_eq!(parse_frame_header(&reserved).unwrap().3, 3, "reserved bit ignored");
        assert_eq!(frame.name(), "HEADERS");
        assert_eq!(Frame::new(0x42, 0, 0, Vec::new()).name(), "UNKNOWN(0x42)");

        let settings = [(SETTINGS_MAX_FRAME_SIZE, 20000), (SETTINGS_ENABLE_PUSH, 0)];
        assert_eq!(decode_settings(&encode_settings(&settings)).unwrap(), settings.to_vec());
        assert!(decode_settings(&[0; 5]).is_err());
        assert!(validate_settings(&[(SETTINGS_ENABLE_PUSH, 2)]).is_err());
        assert!(validate_settings(&[(SETTINGS_MAX_FRAME_SIZE, 100)]).is_err());
        assert!(matches!(
            validate_settings(&[(SETTINGS_INITIAL_WINDOW_SIZE, 1 << 31)]),
            Err(H2Error::Connection {
                code: ERROR_FLOW_CONTROL_ERROR,
                ..
            })
        ));

        assert_eq!(strip_padding(b"\x02abcXX", FLAG_PADDED).unwrap(), b"abc");
        assert_eq!(strip_padding(b"abc", 0).unwrap(), b"abc");
        assert!(strip_padding(b"", FLAG_PADDED).is_err());
        assert!(strip_padding(b"\x09ab", FLAG_PADDED).is_err());
    }

    #[test]
    fn flow_control_windows() {
        let mut w = FlowControlWindow::new(10);
        w.consume(4).unwrap();
        assert!(w.consume(7).is_err());
        assert!(w.credit(0).is_err());
        w.credit(100).unwrap();
        assert_eq!(w.available, 106);
        assert!(w.credit(u32::MAX >> 1).is_err());
        w.adjust_initial(-200).unwrap();
        assert_eq!(w.available, -94);
    }

    fn fields(list: &[(&str, &str)]) -> Vec<(String, String)> {
        list.iter().map(|(n, v)| (n.to_string(), v.to_string())).collect()
    }

    #[test]
    fn request_header_rules() {
        let ok = fields(&[
            (":method", "GET"),
            (":scheme", "http"),
            (":path", "/x"),
            ("accept", "*/*"),
        ]);
        let (pseudo, regular) = validate_request_headers(&ok, 1).unwrap();
        assert_eq!(pseudo[":path"], "/x");
        assert_eq!(regular, fields(&[("accept", "*/*")]));
        for bad in [
            fields(&[(":method", "GET"), (":scheme", "http")]),
            fields(&[(":method", "GET"), (":scheme", "http"), (":path", "")]),
            fields(&[(":method", "GET"), ("a", "b"), (":scheme", "http"), (":path", "/")]),
            fields(&[
                (":method", "GET"),
                (":method", "GET"),
                (":scheme", "http"),
                (":path", "/"),
            ]),
            fields(&[
                (":method", "GET"),
                (":scheme", "http"),
                (":path", "/"),
                (":status", "200"),
            ]),
            fields(&[(":method", "GET"), (":scheme", "http"), (":path", "/"), ("Accept", "x")]),
            fields(&[
                (":method", "GET"),
                (":scheme", "http"),
                (":path", "/"),
                ("connection", "close"),
            ]),
            fields(&[(":method", "GET"), (":scheme", "http"), (":path", "/"), ("te", "gzip")]),
            fields(&[(":method", "GET"), (":scheme", "http"), (":path", "/"), ("x", " pad")]),
            fields(&[(":method", "GET"), (":scheme", "http"), (":path", "/"), ("x", "a\r\nb")]),
            fields(&[(":method", "CONNECT"), (":path", "/")]),
        ] {
            assert!(
                matches!(validate_request_headers(&bad, 5), Err(H2Error::Stream { id: 5, .. })),
                "{bad:?}"
            );
        }
        let connect = fields(&[(":method", "CONNECT"), (":authority", "a:443")]);
        assert!(validate_request_headers(&connect, 1).is_ok());
        let combined =
            combine_field_values(&fields(&[("cookie", "a=1"), ("cookie", "b=2"), ("x", "1"), ("x", "2")])).unwrap();
        assert_eq!(combined, fields(&[("cookie", "a=1; b=2"), ("x", "1, 2")]));
        assert!(combine_field_values(&fields(&[("content-length", "1"), ("content-length", "2")])).is_err());
        assert!(could_be_preface(b"PRI * HT"));
        assert!(!could_be_preface(b"GET / HTTP/1.1"));
    }
}
