//! WebSocket (RFC 6455) desde cero: handshake, frames, fragmentacion,
//! ping/pong automatico, keepalive, timeouts, limites y control de `Origin`.
//!
//! [`WsSender`] se puede clonar y mover a otros hilos para difundir mensajes (chat, pub/sub)
//! mientras el hilo del handler sigue leyendo.

use std::io::{self, Write};
use std::net::{Shutdown, SocketAddr};

use crate::conn::Conn;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use crate::crypto::{base64_decode, base64_encode, sha1};
use crate::http::{is_tchar, Headers, Request, Response};
use crate::http1::{ReadError, Reader};
use crate::metrics::AppMetrics;

pub const MAGIC_WS: &str = "258EAFA5-E914-47DA-95CA-C5AB0DC85B11";
pub const MAX_WS_FRAME_PAYLOAD_BYTES: usize = 2 * 1024 * 1024;
pub const MAX_WS_MESSAGE_PAYLOAD_BYTES: usize = 2 * 1024 * 1024;

pub const OP_CONT: u8 = 0x0;
pub const OP_TEXT: u8 = 0x1;
pub const OP_BINARY: u8 = 0x2;
pub const OP_CLOSE: u8 = 0x8;
pub const OP_PING: u8 = 0x9;
pub const OP_PONG: u8 = 0xA;

/// Frame recibido (ya desenmascarado y, si venia fragmentado, reensamblado).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Frame {
    pub fin: bool,
    pub opcode: u8,
    pub payload: Vec<u8>,
}

impl Frame {
    pub fn is_text(&self) -> bool {
        self.opcode == OP_TEXT
    }
    pub fn is_binary(&self) -> bool {
        self.opcode == OP_BINARY
    }
    pub fn is_close(&self) -> bool {
        self.opcode == OP_CLOSE
    }
    /// Texto del payload (valido: los frames de texto se validan como UTF-8).
    pub fn text(&self) -> String {
        String::from_utf8_lossy(&self.payload).into_owned()
    }
}

/// Error de WebSocket.
#[derive(Debug, Clone, PartialEq)]
pub enum WsError {
    /// Violacion del protocolo; ya se envio un Close con `code`.
    Protocol { code: u16, reason: String, message: String },
    /// Conexion cerrada (por el par o por error de E/S).
    Closed(String),
    /// Timeout de lectura, de inactividad o de pong.
    Timeout(String),
    /// Argumento invalido al enviar (opcode, codigo de cierre, tamano).
    Invalid(String),
}

impl std::fmt::Display for WsError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            WsError::Protocol { message, .. } => write!(f, "protocol error: {message}"),
            WsError::Closed(m) => write!(f, "closed: {m}"),
            WsError::Timeout(m) => write!(f, "timeout: {m}"),
            WsError::Invalid(m) => write!(f, "invalid: {m}"),
        }
    }
}

impl std::error::Error for WsError {}

fn protocol(code: u16, reason: &str, message: &str) -> WsError {
    WsError::Protocol {
        code,
        reason: reason.into(),
        message: message.into(),
    }
}

/// Codigos de cierre que se pueden enviar (RFC 6455 7.4).
pub fn is_valid_close_code(code: u16) -> bool {
    ((1000..=1014).contains(&code) && ![1004, 1005, 1006, 1015].contains(&code)) || (3000..=4999).contains(&code)
}

/// `(codigo, motivo)` de un payload de Close.
pub fn parse_close_payload(payload: &[u8]) -> Result<(Option<u16>, String), WsError> {
    if payload.is_empty() {
        return Ok((None, String::new()));
    }
    if payload.len() == 1 {
        return Err(protocol(
            1002,
            "Protocol Error",
            "Close payload must be empty or at least 2 bytes",
        ));
    }
    let code = u16::from_be_bytes([payload[0], payload[1]]);
    if !is_valid_close_code(code) {
        return Err(protocol(
            1002,
            "Protocol Error",
            &format!("Invalid WebSocket close code: {code}"),
        ));
    }
    let reason = std::str::from_utf8(&payload[2..])
        .map_err(|_| protocol(1007, "Invalid UTF-8", "WebSocket close reason must be valid UTF-8"))?;
    Ok((Some(code), reason.to_string()))
}

/// Bytes de un frame de servidor (sin mascara).
pub fn make_frame(opcode: u8, payload: &[u8]) -> Result<Vec<u8>, WsError> {
    if ![OP_CONT, OP_TEXT, OP_BINARY, OP_CLOSE, OP_PING, OP_PONG].contains(&opcode) {
        return Err(WsError::Invalid(format!("Unsupported WebSocket opcode: {opcode}")));
    }
    if opcode >= 0x8 && payload.len() > 125 {
        return Err(WsError::Invalid(
            "WebSocket control frame payload must be at most 125 bytes".into(),
        ));
    }
    if opcode == OP_CLOSE {
        parse_close_payload(payload).map_err(|e| WsError::Invalid(e.to_string()))?;
    }
    let len = payload.len();
    let mut out = Vec::with_capacity(len + 10);
    out.push(0x80 | opcode);
    if len <= 125 {
        out.push(len as u8);
    } else if len <= 65535 {
        out.push(126);
        out.extend_from_slice(&(len as u16).to_be_bytes());
    } else {
        out.push(127);
        out.extend_from_slice(&(len as u64).to_be_bytes());
    }
    out.extend_from_slice(payload);
    Ok(out)
}

/// XOR con la mascara del cliente, 8 bytes por iteracion.
pub fn unmask(payload: &mut [u8], mask: [u8; 4]) {
    let wide = u64::from_ne_bytes([mask[0], mask[1], mask[2], mask[3], mask[0], mask[1], mask[2], mask[3]]);
    let mut chunks = payload.chunks_exact_mut(8);
    for chunk in &mut chunks {
        let v = u64::from_ne_bytes(chunk.try_into().unwrap()) ^ wide;
        chunk.copy_from_slice(&v.to_ne_bytes());
    }
    for (i, b) in chunks.into_remainder().iter_mut().enumerate() {
        *b ^= mask[i % 4];
    }
}

/// Intenta leer un frame completo de `buf`. `Ok(None)` si faltan bytes; en
/// ese caso no se consume nada (el frame parcial se conserva entre timeouts).
pub fn parse_frame(buf: &[u8], max_payload: usize) -> Result<Option<(Frame, usize)>, WsError> {
    if buf.len() < 2 {
        return Ok(None);
    }
    let (b1, b2) = (buf[0], buf[1]);
    let fin = b1 & 0x80 != 0;
    let rsv = (b1 >> 4) & 0x07;
    let opcode = b1 & 0x0F;
    let masked = b2 & 0x80 != 0;
    let mut len = (b2 & 0x7F) as u64;
    if rsv != 0 {
        return Err(protocol(
            1002,
            "Protocol Error",
            "RSV bits must be zero without negotiated extensions",
        ));
    }
    if ![OP_CONT, OP_TEXT, OP_BINARY, OP_CLOSE, OP_PING, OP_PONG].contains(&opcode) {
        return Err(protocol(
            1002,
            "Protocol Error",
            &format!("Reserved/unsupported opcode: {opcode}"),
        ));
    }
    if !masked {
        return Err(protocol(
            1002,
            "Protocol Error",
            "Client-to-server frames must be masked",
        ));
    }
    let mut pos = 2;
    if len == 126 {
        if buf.len() < 4 {
            return Ok(None);
        }
        len = u16::from_be_bytes([buf[2], buf[3]]) as u64;
        if len < 126 {
            return Err(protocol(1002, "Protocol Error", "Non-minimal WebSocket payload length"));
        }
        pos = 4;
    } else if len == 127 {
        if buf.len() < 10 {
            return Ok(None);
        }
        if buf[2] & 0x80 != 0 {
            return Err(protocol(
                1002,
                "Protocol Error",
                "WebSocket payload length exceeds 63 bits",
            ));
        }
        len = u64::from_be_bytes(buf[2..10].try_into().unwrap());
        if len < 65536 {
            return Err(protocol(1002, "Protocol Error", "Non-minimal WebSocket payload length"));
        }
        pos = 10;
    }
    if opcode >= 0x8 {
        if !fin {
            return Err(protocol(
                1002,
                "Protocol Error",
                "Control frames must not be fragmented",
            ));
        }
        if len > 125 {
            return Err(protocol(1002, "Protocol Error", "Control frame payload too large"));
        }
    }
    if len > max_payload as u64 {
        return Err(protocol(1009, "Message Too Big", "Frame payload exceeds server limit"));
    }
    let len = len as usize;
    if buf.len() < pos + 4 + len {
        return Ok(None);
    }
    let mask = [buf[pos], buf[pos + 1], buf[pos + 2], buf[pos + 3]];
    pos += 4;
    let mut payload = buf[pos..pos + len].to_vec();
    unmask(&mut payload, mask);
    Ok(Some((Frame { fin, opcode, payload }, pos + len)))
}

// ------------------------------------------------------------- origen

/// Politica de `Origin` para el handshake (anti Cross-Site WebSocket Hijacking).
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub enum AllowedOrigins {
    /// Solo mismo origen (`Origin` == `Host`) o clientes sin `Origin`.
    #[default]
    SameOrigin,
    /// Cualquier origen.
    Any,
    /// Lista exacta de origenes normalizados.
    List(Vec<String>),
}

impl AllowedOrigins {
    /// Lista validada; `"*"` dentro de ella acepta todo.
    pub fn list(items: &[&str]) -> Result<AllowedOrigins, String> {
        let mut out = Vec::new();
        for item in items {
            if *item == "*" {
                return Ok(AllowedOrigins::Any);
            }
            let n = normalize_origin(item);
            if n.is_empty() || n == "null" {
                return Err(format!("invalid WebSocket origin: {item:?}"));
            }
            out.push(n);
        }
        Ok(AllowedOrigins::List(out))
    }
}

fn default_port(scheme: &str) -> Option<&'static str> {
    match scheme {
        "http" | "ws" => Some("80"),
        "https" | "wss" => Some("443"),
        _ => None,
    }
}

/// `scheme://host[:port]` en minusculas sin el puerto por defecto, o `""`.
pub fn normalize_origin(value: &str) -> String {
    let text = value.trim().trim_end_matches('/').to_ascii_lowercase();
    if text.is_empty() || text == "null" {
        return text;
    }
    let Some((scheme, rest)) = text.split_once("://") else {
        return String::new();
    };
    if scheme.is_empty() || !scheme.chars().all(|c| c.is_ascii_alphanumeric() || "+-.".contains(c)) {
        return String::new();
    }
    let netloc = rest.split(['/', '?', '#']).next().unwrap_or("");
    let hostport = netloc.rsplit('@').next().unwrap_or("");
    let (host, port) = if let Some(stripped) = hostport.strip_prefix('[') {
        let Some(end) = stripped.find(']') else {
            return String::new();
        };
        let host = format!("[{}]", &stripped[..end]);
        let after = &stripped[end + 1..];
        let port = after.strip_prefix(':').map(str::to_string);
        (host, port)
    } else {
        match hostport.rsplit_once(':') {
            Some((h, p)) => (h.to_string(), Some(p.to_string())),
            None => (hostport.to_string(), None),
        }
    };
    if host.is_empty() || host == "[]" {
        return String::new();
    }
    let mut out = format!("{scheme}://{host}");
    if let Some(p) = port {
        if p.is_empty() {
            // "http://h:" se trata como sin puerto, igual que urllib.
        } else {
            let Ok(n) = p.parse::<u16>() else { return String::new() };
            if Some(n.to_string().as_str()) != default_port(scheme) {
                out.push_str(&format!(":{n}"));
            }
        }
    }
    out
}

fn origin_matches_host(origin: &str, host: &str) -> bool {
    let Some((scheme, netloc)) = origin.split_once("://") else {
        return false;
    };
    let mut host = host.trim().to_ascii_lowercase();
    if let Some(d) = default_port(scheme) {
        let suffix = format!(":{d}");
        if host.ends_with(&suffix) {
            host.truncate(host.len() - suffix.len());
        }
    }
    !host.is_empty() && host == netloc
}

/// Funcion de decision propia: `(origin, request) -> bool`.
pub type OriginCheck = Arc<dyn Fn(&str, &Request) -> bool + Send + Sync>;

/// Decide si el handshake puede seguir segun su `Origin`.
pub fn websocket_origin_allowed(
    headers: &Headers,
    allowed: &AllowedOrigins,
    check: Option<&OriginCheck>,
    request: &Request,
) -> bool {
    let origin = headers.get("origin").unwrap_or("").trim();
    if let Some(check) = check {
        return check(origin, request);
    }
    if *allowed == AllowedOrigins::Any || origin.is_empty() {
        return true;
    }
    let normalized = normalize_origin(origin);
    match allowed {
        AllowedOrigins::SameOrigin => {
            !normalized.is_empty() && origin_matches_host(&normalized, headers.get("host").unwrap_or(""))
        }
        AllowedOrigins::List(list) => !normalized.is_empty() && list.contains(&normalized),
        AllowedOrigins::Any => true,
    }
}

// ---------------------------------------------------------- handshake

/// `true` si la peticion pide un upgrade a WebSocket.
pub fn is_ws_request(headers: &Headers) -> bool {
    headers
        .get("upgrade")
        .is_some_and(|v| v.trim().eq_ignore_ascii_case("websocket"))
        && headers.has_token("connection", "upgrade")
}

fn is_valid_key(value: &str) -> bool {
    base64_decode(value.trim()).is_some_and(|d| d.len() == 16)
}

/// Respuesta de error si el handshake es invalido, o `None`.
pub fn handshake_error(headers: &Headers) -> Option<Response> {
    let key = headers.get("sec-websocket-key").unwrap_or("");
    if key.is_empty() {
        return Some(Response::text("Missing Sec-WebSocket-Key").status(400));
    }
    if !is_valid_key(key) {
        return Some(Response::text("Invalid Sec-WebSocket-Key").status(400));
    }
    if !headers.has_token("connection", "upgrade") {
        return Some(Response::text("Missing/invalid Connection: Upgrade").status(400));
    }
    if !headers
        .get("upgrade")
        .is_some_and(|v| v.trim().eq_ignore_ascii_case("websocket"))
    {
        return Some(Response::text("Missing/invalid Upgrade: websocket").status(400));
    }
    if headers.get("sec-websocket-version").map(str::trim) != Some("13") {
        return Some(
            Response::text("Unsupported WebSocket Version")
                .status(426)
                .header("Sec-WebSocket-Version", "13"),
        );
    }
    None
}

/// Token `Sec-WebSocket-Accept` para `key`.
pub fn accept_key(key: &str) -> String {
    base64_encode(&sha1(format!("{}{}", key.trim(), MAGIC_WS).as_bytes()))
}

/// Normaliza una lista de subprotocolos (tokens, sin repetir).
pub fn normalize_protocols(value: &str) -> Result<Vec<String>, String> {
    let mut out: Vec<String> = Vec::new();
    for p in value.split(',').map(str::trim).filter(|p| !p.is_empty()) {
        if !p.bytes().all(is_tchar) {
            return Err(format!("Invalid WebSocket subprotocol: {p:?}"));
        }
        if !out.iter().any(|x| x == p) {
            out.push(p.to_string());
        }
    }
    Ok(out)
}

// ---------------------------------------------------------- opciones

/// Callback de cierre: `(codigo, motivo)`.
pub type CloseCallback = Arc<dyn Fn(u16, &str) + Send + Sync>;
/// Callback de error o timeout con un mensaje.
pub type MessageCallback = Arc<dyn Fn(&str) + Send + Sync>;

/// Opciones de una ruta WebSocket (`App::ws`).
#[derive(Clone)]
pub struct WsOptions {
    pub subprotocols: Vec<String>,
    /// Cierra con 1001 si no llega nada en este tiempo (0 = desactivado).
    pub idle_timeout: f64,
    /// Envia ping tras este tiempo sin enviar nada (0 = desactivado).
    pub keepalive_interval: f64,
    /// Cierra si el pong no llega en este tiempo tras un ping.
    pub pong_timeout: f64,
    pub auto_pong: bool,
    pub io_poll_interval: f64,
    pub ping_payload: Vec<u8>,
    pub max_frame_bytes: Option<usize>,
    pub max_message_bytes: Option<usize>,
    pub allowed_origins: Option<AllowedOrigins>,
    pub check_origin: Option<OriginCheck>,
    pub on_close: Option<CloseCallback>,
    pub on_error: Option<MessageCallback>,
    pub on_timeout: Option<MessageCallback>,
}

impl Default for WsOptions {
    fn default() -> Self {
        WsOptions {
            subprotocols: Vec::new(),
            idle_timeout: 0.0,
            keepalive_interval: 0.0,
            pong_timeout: 0.0,
            auto_pong: true,
            io_poll_interval: 1.0,
            ping_payload: Vec::new(),
            max_frame_bytes: None,
            max_message_bytes: None,
            allowed_origins: None,
            check_origin: None,
            on_close: None,
            on_error: None,
            on_timeout: None,
        }
    }
}

// ----------------------------------------------------------- sender

/// Extremo de escritura clonable: se puede mover a otros hilos.
#[derive(Clone)]
pub struct WsSender {
    stream: Arc<Mutex<Conn>>,
    closed: Arc<AtomicBool>,
    metrics: Option<Arc<AppMetrics>>,
    last_tx: Arc<Mutex<Instant>>,
}

impl WsSender {
    pub fn send_frame(&self, opcode: u8, payload: &[u8]) -> Result<(), WsError> {
        if self.closed.load(Ordering::SeqCst) {
            return Err(WsError::Closed("WebSocket is closed".into()));
        }
        let data = make_frame(opcode, payload)?;
        {
            let mut s = self.stream.lock().unwrap_or_else(|p| p.into_inner());
            if let Err(e) = s.write_all(&data).and_then(|_| s.flush()) {
                self.closed.store(true, Ordering::SeqCst);
                return Err(WsError::Closed(format!("WebSocket send failed: {e}")));
            }
        }
        *self.last_tx.lock().unwrap_or_else(|p| p.into_inner()) = Instant::now();
        if opcode == OP_TEXT || opcode == OP_BINARY {
            if let Some(m) = &self.metrics {
                m.ws_message_out(payload.len());
            }
        }
        if opcode == OP_CLOSE {
            self.closed.store(true, Ordering::SeqCst);
        }
        Ok(())
    }

    pub fn send_text(&self, text: &str) -> Result<(), WsError> {
        self.send_frame(OP_TEXT, text.as_bytes())
    }

    pub fn send_binary(&self, data: &[u8]) -> Result<(), WsError> {
        self.send_frame(OP_BINARY, data)
    }

    pub fn is_closed(&self) -> bool {
        self.closed.load(Ordering::SeqCst)
    }
}

// --------------------------------------------------------- WebSocket

/// Conexion WebSocket abierta.
pub struct WebSocket {
    reader: Reader<Conn>,
    sender: WsSender,
    pub peer: SocketAddr,
    pub subprotocol: String,
    pub headers: Headers,
    opts: WsOptions,
    max_frame: usize,
    max_message: usize,
    close_reported: bool,
    awaiting_pong: bool,
    last_rx: Instant,
    last_ping: Instant,
    fragment_opcode: Option<u8>,
    fragment: Vec<u8>,
}

impl WebSocket {
    /// Completa el handshake (ya validado) y devuelve la conexion abierta.
    pub(crate) fn accept(
        reader: Reader<Conn>,
        peer: SocketAddr,
        headers: Headers,
        opts: WsOptions,
        default_max_frame: Option<usize>,
        default_max_message: Option<usize>,
        metrics: Option<Arc<AppMetrics>>,
    ) -> io::Result<WebSocket> {
        let key = headers.get("sec-websocket-key").unwrap_or("").to_string();
        let mut subprotocol = String::new();
        if let Some(offered) = headers.get("sec-websocket-protocol") {
            if let Ok(parts) = normalize_protocols(offered) {
                if let Some(p) = parts.iter().find(|p| opts.subprotocols.contains(p)) {
                    subprotocol = p.clone();
                }
            }
        }
        let mut head = format!(
            "HTTP/1.1 101 Switching Protocols\r\nUpgrade: websocket\r\nConnection: Upgrade\r\nSec-WebSocket-Accept: {}\r\n",
            accept_key(&key)
        );
        if !subprotocol.is_empty() {
            head.push_str(&format!("Sec-WebSocket-Protocol: {subprotocol}\r\n"));
        }
        head.push_str("\r\n");
        {
            let mut w = reader.get_ref();
            w.write_all(head.as_bytes())?;
        }
        WebSocket::open(
            reader,
            peer,
            headers,
            subprotocol,
            opts,
            default_max_frame,
            default_max_message,
            metrics,
        )
    }

    /// Abre la conexion sobre un transporte cuyo handshake ya se completo
    /// (HTTP/3 responde 200 al CONNECT extendido en vez de 101).
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn open(
        reader: Reader<Conn>,
        peer: SocketAddr,
        headers: Headers,
        subprotocol: String,
        opts: WsOptions,
        default_max_frame: Option<usize>,
        default_max_message: Option<usize>,
        metrics: Option<Arc<AppMetrics>>,
    ) -> io::Result<WebSocket> {
        let write_half = reader.get_ref().try_clone()?;
        let max_message = opts
            .max_message_bytes
            .or(default_max_message)
            .unwrap_or(MAX_WS_MESSAGE_PAYLOAD_BYTES)
            .max(1);
        let max_frame = opts
            .max_frame_bytes
            .or(default_max_frame)
            .unwrap_or(MAX_WS_FRAME_PAYLOAD_BYTES)
            .max(1)
            .min(max_message);
        let managed = opts.idle_timeout > 0.0 || opts.keepalive_interval > 0.0 || opts.pong_timeout > 0.0;
        let poll = if managed {
            Some(Duration::from_secs_f64(opts.io_poll_interval.max(0.1)))
        } else {
            None
        };
        reader.get_ref().set_read_timeout(poll)?;
        let now = Instant::now();
        Ok(WebSocket {
            reader,
            sender: WsSender {
                stream: Arc::new(Mutex::new(write_half)),
                closed: Arc::new(AtomicBool::new(false)),
                metrics,
                last_tx: Arc::new(Mutex::new(now)),
            },
            peer,
            subprotocol,
            headers,
            opts,
            max_frame,
            max_message,
            close_reported: false,
            awaiting_pong: false,
            last_rx: now,
            last_ping: now,
            fragment_opcode: None,
            fragment: Vec::new(),
        })
    }

    /// Extremo de escritura clonable para otros hilos.
    pub fn sender(&self) -> WsSender {
        self.sender.clone()
    }

    pub fn is_closed(&self) -> bool {
        self.sender.is_closed()
    }

    fn report_close(&mut self, code: u16, reason: &str) {
        if self.close_reported {
            return;
        }
        self.close_reported = true;
        if let Some(cb) = &self.opts.on_close {
            cb(code, reason);
        }
    }

    fn report_error(&self, msg: &str) {
        if let Some(cb) = &self.opts.on_error {
            cb(msg);
        }
    }

    fn report_timeout(&self, msg: &str) {
        if let Some(cb) = &self.opts.on_timeout {
            cb(msg);
        }
    }

    fn mark_closed(&mut self, code: u16, reason: &str) {
        self.sender.closed.store(true, Ordering::SeqCst);
        self.report_close(code, reason);
    }

    fn fail(&mut self, err: WsError) -> WsError {
        if let WsError::Protocol { code, reason, message } = &err {
            let _ = self.close(*code, reason);
            self.report_error(message);
        }
        err
    }

    fn idle_tick(&mut self) -> Result<(), WsError> {
        let now = Instant::now();
        let o = &self.opts;
        if o.keepalive_interval > 0.0 {
            if self.awaiting_pong
                && o.pong_timeout > 0.0
                && now.duration_since(self.last_ping).as_secs_f64() >= o.pong_timeout
            {
                self.report_timeout("pong timeout");
                self.mark_closed(1001, "Ping timeout");
                return Err(WsError::Timeout("WebSocket pong timeout".into()));
            }
            let last_tx = *self.sender.last_tx.lock().unwrap_or_else(|p| p.into_inner());
            if !self.awaiting_pong && now.duration_since(last_tx).as_secs_f64() >= o.keepalive_interval {
                let payload = o.ping_payload.clone();
                if let Err(e) = self.send_ping(&payload) {
                    self.report_error(&e.to_string());
                    self.mark_closed(1006, "Keepalive ping failed");
                    return Err(WsError::Closed("WebSocket keepalive ping failed".into()));
                }
                self.awaiting_pong = true;
                self.last_ping = now;
                return Ok(());
            }
        }
        if self.opts.idle_timeout > 0.0 && now.duration_since(self.last_rx).as_secs_f64() >= self.opts.idle_timeout {
            self.report_timeout("idle timeout");
            self.mark_closed(1001, "Idle timeout");
            return Err(WsError::Timeout("WebSocket idle timeout".into()));
        }
        Ok(())
    }

    fn read_raw_frame(&mut self) -> Result<Frame, WsError> {
        loop {
            match parse_frame(self.reader.buffered(), self.max_frame) {
                Ok(Some((frame, used))) => {
                    self.reader.consume(used);
                    return Ok(frame);
                }
                Ok(None) => {}
                Err(e) => return Err(self.fail(e)),
            }
            let before = self.reader.buffered().len();
            match self.reader.fill_more() {
                Ok(0) => {
                    self.mark_closed(1006, "Connection closed");
                    return Err(WsError::Closed("WebSocket connection closed".into()));
                }
                Ok(_) => {}
                Err(ReadError::Timeout) => {
                    if self.is_closed() {
                        return Err(WsError::Closed("WebSocket already closed".into()));
                    }
                    if self.reader.buffered().len() > before {
                        self.last_rx = Instant::now();
                    }
                    if self.opts.idle_timeout > 0.0 || self.opts.keepalive_interval > 0.0 {
                        self.idle_tick()?;
                        continue;
                    }
                    self.report_timeout("read timeout");
                    return Err(WsError::Timeout("WebSocket read timed out".into()));
                }
                Err(_) => {
                    self.mark_closed(1006, "Connection closed");
                    return Err(WsError::Closed("WebSocket connection error".into()));
                }
            }
        }
    }

    /// Lee el siguiente frame de datos o de control.
    ///
    /// - Los pings se contestan solos (si `auto_pong`) y tambien se devuelven.
    /// - Un Close se responde y se devuelve: el handler debe terminar.
    /// - Los mensajes fragmentados se devuelven ya reensamblados.
    /// - Los textos se validan como UTF-8 (1007 si no lo son).
    pub fn recv_frame(&mut self) -> Result<Frame, WsError> {
        loop {
            let frame = self.read_raw_frame()?;
            self.last_rx = Instant::now();
            match frame.opcode {
                OP_CLOSE => {
                    let (code, reason) = match parse_close_payload(&frame.payload) {
                        Ok(v) => v,
                        Err(e) => return Err(self.fail(e)),
                    };
                    let code = code.unwrap_or(1000);
                    self.report_close(code, &reason);
                    if !self.is_closed() {
                        let _ = self.close(code, &reason);
                    }
                    return Ok(frame);
                }
                OP_PING => {
                    if self.opts.auto_pong {
                        if let Err(e) = self.send_pong(&frame.payload) {
                            self.report_error(&e.to_string());
                            return Err(e);
                        }
                    }
                    return Ok(frame);
                }
                OP_PONG => {
                    self.awaiting_pong = false;
                    return Ok(frame);
                }
                OP_TEXT | OP_BINARY => {
                    if self.fragment_opcode.is_some() {
                        return Err(self.fail(protocol(
                            1002,
                            "Protocol Error",
                            "New data frame received before fragmented message completed",
                        )));
                    }
                    if !frame.fin {
                        self.fragment_opcode = Some(frame.opcode);
                        self.fragment = frame.payload;
                        continue;
                    }
                    return self.finish_data(frame);
                }
                _ => {
                    let Some(opcode) = self.fragment_opcode else {
                        return Err(self.fail(protocol(
                            1002,
                            "Protocol Error",
                            "Continuation frame received without fragmented message",
                        )));
                    };
                    self.fragment.extend_from_slice(&frame.payload);
                    if self.fragment.len() > self.max_message {
                        return Err(self.fail(protocol(
                            1009,
                            "Message Too Big",
                            "Fragmented message exceeds server limit",
                        )));
                    }
                    if !frame.fin {
                        continue;
                    }
                    self.fragment_opcode = None;
                    let payload = std::mem::take(&mut self.fragment);
                    return self.finish_data(Frame {
                        fin: true,
                        opcode,
                        payload,
                    });
                }
            }
        }
    }

    fn finish_data(&mut self, frame: Frame) -> Result<Frame, WsError> {
        if frame.opcode == OP_TEXT && std::str::from_utf8(&frame.payload).is_err() {
            return Err(self.fail(protocol(
                1007,
                "Invalid UTF-8",
                "Text frame payload must be valid UTF-8",
            )));
        }
        if let Some(m) = &self.sender.metrics {
            m.ws_message_in(frame.payload.len());
        }
        Ok(frame)
    }

    pub fn send_frame(&mut self, opcode: u8, payload: &[u8]) -> Result<(), WsError> {
        let result = self.sender.send_frame(opcode, payload);
        if let Err(e) = &result {
            if matches!(e, WsError::Closed(_)) {
                self.report_error(&e.to_string());
                self.report_close(1006, "Connection closed");
            }
        }
        result
    }

    pub fn send_text(&mut self, text: &str) -> Result<(), WsError> {
        self.send_frame(OP_TEXT, text.as_bytes())
    }

    pub fn send_binary(&mut self, data: &[u8]) -> Result<(), WsError> {
        self.send_frame(OP_BINARY, data)
    }

    pub fn send_ping(&mut self, payload: &[u8]) -> Result<(), WsError> {
        self.send_frame(OP_PING, payload)
    }

    pub fn send_pong(&mut self, payload: &[u8]) -> Result<(), WsError> {
        self.send_frame(OP_PONG, payload)
    }

    /// Envia Close con `code` y `reason` (como mucho 123 bytes).
    pub fn close(&mut self, code: u16, reason: &str) -> Result<(), WsError> {
        if self.is_closed() {
            return Ok(());
        }
        if !is_valid_close_code(code) {
            return Err(WsError::Invalid(format!("Invalid WebSocket close code: {code}")));
        }
        if reason.len() > 123 {
            return Err(WsError::Invalid(
                "WebSocket close reason must be at most 123 bytes".into(),
            ));
        }
        let mut payload = code.to_be_bytes().to_vec();
        payload.extend_from_slice(reason.as_bytes());
        let result = self.sender.send_frame(OP_CLOSE, &payload);
        self.sender.closed.store(true, Ordering::SeqCst);
        self.report_close(code, reason);
        result
    }
}

impl Drop for WebSocket {
    fn drop(&mut self) {
        let _ = self.reader.get_ref().shutdown(Shutdown::Both);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn masked(opcode: u8, fin: bool, payload: &[u8]) -> Vec<u8> {
        let mask = [1u8, 2, 3, 4];
        let mut out = vec![(if fin { 0x80 } else { 0 }) | opcode];
        let len = payload.len();
        if len <= 125 {
            out.push(0x80 | len as u8);
        } else if len <= 65535 {
            out.push(0x80 | 126);
            out.extend_from_slice(&(len as u16).to_be_bytes());
        } else {
            out.push(0x80 | 127);
            out.extend_from_slice(&(len as u64).to_be_bytes());
        }
        out.extend_from_slice(&mask);
        let mut p = payload.to_vec();
        unmask(&mut p, mask);
        out.extend_from_slice(&p);
        out
    }

    #[test]
    fn frame_roundtrip_and_partial() {
        let raw = masked(OP_TEXT, true, b"hola mundo");
        for cut in 0..raw.len() {
            assert!(parse_frame(&raw[..cut], 1024).unwrap().is_none());
        }
        let (f, used) = parse_frame(&raw, 1024).unwrap().unwrap();
        assert_eq!(used, raw.len());
        assert_eq!(f.payload, b"hola mundo");
        let big = vec![7u8; 70_000];
        let (f, _) = parse_frame(&masked(OP_BINARY, true, &big), 100_000).unwrap().unwrap();
        assert_eq!(f.payload, big);
    }

    #[test]
    fn frame_errors() {
        let mut unmasked = make_frame(OP_TEXT, b"x").unwrap();
        assert!(matches!(
            parse_frame(&unmasked, 10),
            Err(WsError::Protocol { code: 1002, .. })
        ));
        unmasked[0] |= 0x40;
        let mut rsv = masked(OP_TEXT, true, b"x");
        rsv[0] |= 0x40;
        assert!(matches!(
            parse_frame(&rsv, 10),
            Err(WsError::Protocol { code: 1002, .. })
        ));
        assert!(matches!(
            parse_frame(&masked(OP_TEXT, true, &[0; 20]), 10),
            Err(WsError::Protocol { code: 1009, .. })
        ));
        assert!(matches!(
            parse_frame(&masked(OP_PING, false, b""), 10),
            Err(WsError::Protocol { code: 1002, .. })
        ));
        assert!(matches!(
            parse_frame(&masked(0x3, true, b""), 10),
            Err(WsError::Protocol { code: 1002, .. })
        ));
    }

    #[test]
    fn close_payloads() {
        assert_eq!(parse_close_payload(b"").unwrap(), (None, String::new()));
        assert_eq!(
            parse_close_payload(&[0x03, 0xE8, b'o', b'k']).unwrap(),
            (Some(1000), "ok".into())
        );
        assert!(parse_close_payload(&[0x03]).is_err());
        assert!(parse_close_payload(&1005u16.to_be_bytes()).is_err());
        assert!(make_frame(OP_PING, &[0; 126]).is_err());
    }

    #[test]
    fn origins() {
        assert_eq!(normalize_origin("HTTPS://Example.com:443/"), "https://example.com");
        assert_eq!(normalize_origin("http://example.com:8080"), "http://example.com:8080");
        assert_eq!(normalize_origin("http://[::1]:80"), "http://[::1]");
        assert_eq!(normalize_origin("nope"), "");
        let req = Request::new("GET", "/ws");
        let mut h = Headers::new();
        h.set("host", "app.local:8000");
        h.set("origin", "http://app.local:8000");
        assert!(websocket_origin_allowed(&h, &AllowedOrigins::SameOrigin, None, &req));
        h.set("origin", "http://evil.example");
        assert!(!websocket_origin_allowed(&h, &AllowedOrigins::SameOrigin, None, &req));
        let list = AllowedOrigins::list(&["http://evil.example"]).unwrap();
        assert!(websocket_origin_allowed(&h, &list, None, &req));
        h.remove("origin");
        assert!(websocket_origin_allowed(&h, &AllowedOrigins::SameOrigin, None, &req));
    }

    #[test]
    fn handshake_validation() {
        let mut h = Headers::new();
        assert_eq!(handshake_error(&h).unwrap().status, 400);
        h.set("sec-websocket-key", "dGhlIHNhbXBsZSBub25jZQ==");
        h.set("connection", "Upgrade");
        h.set("upgrade", "websocket");
        assert_eq!(handshake_error(&h).unwrap().status, 426);
        h.set("sec-websocket-version", "13");
        assert!(handshake_error(&h).is_none());
        assert_eq!(accept_key("dGhlIHNhbXBsZSBub25jZQ=="), "s3pPLMBiTxaQ9kYGzzhZRbK+xOo=");
    }
}
