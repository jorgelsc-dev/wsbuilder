//! Cliente HTTP/3 para llamar a otros servicios sobre QUIC.
//!
//! Un [`Http3Client`] mantiene abierta una conexion QUIC y manda cada
//! peticion en un stream nuevo: tras la primera no hay handshake TCP ni TLS, y
//! una respuesta lenta no frena a las demas (sin bloqueo de cabeza de linea
//! entre streams). El certificado del servidor siempre se verifica y se puede
//! presentar un certificado de cliente (mTLS) con
//! [`TlsClientConfig::client_certificate`].
//!
//! Un hilo por conexion posee el socket UDP y el estado QUIC; los llamadores
//! de cualquier hilo encolan peticiones y esperan su propio stream. Cuando se
//! agotan los streams que permite el servidor, la conexion queda ociosa o
//! falla, la siguiente peticion abre otra conexion de forma transparente.
//!
//! ```no_run
//! use std::time::Duration;
//! use wsbuilder::http3_client::Http3Client;
//! use wsbuilder::tls::TlsClientConfig;
//! use wsbuilder::x509::CertificateTrust;
//!
//! let trust = CertificateTrust::from_pem(&std::fs::read_to_string("ca.pem").unwrap());
//! let client = Http3Client::new("localhost", 8443, TlsClientConfig::with_trust(trust));
//! let response = client.get("/health").unwrap();
//! assert_eq!(response.status, 200);
//! ```

use std::collections::HashMap;
use std::io::{self, ErrorKind};
use std::net::{IpAddr, Ipv4Addr, Ipv6Addr, SocketAddr, ToSocketAddrs, UdpSocket};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex, MutexGuard};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

use crate::http::Headers;
use crate::http3::{
    build_control_stream, encode_frame, parse_frames, H3Error, FRAME_DATA, FRAME_HEADERS, H3_NO_ERROR,
    H3_REQUEST_CANCELLED,
};
use crate::json::Json;
use crate::qpack::{decode_field_section, encode_field_section};
use crate::quic::connection::{QuicConnection, StreamEvent};
use crate::tls::TlsClientConfig;

/// Techo por defecto del cuerpo de una respuesta.
pub const DEFAULT_MAX_RESPONSE_BYTES: usize = 64 * 1024 * 1024;
pub const DEFAULT_TIMEOUT: Duration = Duration::from_secs(10);
/// El servidor cierra conexiones ociosas a los 30 s; se reconecta antes.
pub const DEFAULT_IDLE_RECONNECT: Duration = Duration::from_secs(20);
/// Cuanto duerme como mucho el hilo de E/S sin mirar los temporizadores.
const POLL: Duration = Duration::from_millis(50);

/// Una peticion que no se pudo completar sobre HTTP/3.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Http3Error(pub String);

impl std::fmt::Display for Http3Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for Http3Error {}

impl From<io::Error> for Http3Error {
    fn from(e: io::Error) -> Self {
        Http3Error(e.to_string())
    }
}

/// Una respuesta completa: estado, cabeceras en minusculas y cuerpo.
#[derive(Debug, Clone)]
pub struct Http3Response {
    pub status: u16,
    pub headers: Headers,
    pub body: Vec<u8>,
    pub trailers: Headers,
}

impl Http3Response {
    pub fn header(&self, name: &str) -> Option<&str> {
        self.headers.get(name)
    }

    pub fn text(&self) -> String {
        String::from_utf8_lossy(&self.body).into_owned()
    }
}

/// Analiza los frames de un stream de respuesta ya completo.
pub fn parse_response(data: &[u8]) -> Result<Http3Response, H3Error> {
    let (frames, used) = parse_frames(data, false)?;
    if used != data.len() {
        return Err(H3Error::new(
            "trailing bytes after the last frame",
            crate::http3::H3_FRAME_ERROR,
        ));
    }
    let malformed = |m: &str| H3Error::new(m, crate::http3::H3_MESSAGE_ERROR);
    let mut headers: Option<Vec<(String, String)>> = None;
    let mut trailers = Headers::new();
    let mut body = Vec::new();
    for (frame_type, payload) in frames {
        match frame_type {
            FRAME_HEADERS => {
                let fields = decode_field_section(&payload, None).map_err(|e| malformed(&e.0))?;
                if headers.is_none() {
                    let mut section: Vec<(String, String)> = Vec::new();
                    for (name, value) in fields {
                        match section.iter_mut().find(|(n, _)| *n == name) {
                            Some(entry) if !name.starts_with(':') => entry.1 = format!("{}, {value}", entry.1),
                            _ => section.push((name, value)),
                        }
                    }
                    let status = section.iter().find(|(n, _)| n == ":status").map(|(_, v)| v.as_str());
                    if status.is_some_and(|s| s.starts_with('1') && s.bytes().all(|b| b.is_ascii_digit())) {
                        continue; // Respuesta provisional; la real viene despues.
                    }
                    headers = Some(section);
                } else {
                    for (name, value) in fields {
                        trailers.append(&name, value);
                    }
                }
            }
            FRAME_DATA => {
                if headers.is_none() {
                    return Err(H3Error::new("DATA before HEADERS", crate::http3::H3_FRAME_UNEXPECTED));
                }
                body.extend_from_slice(&payload);
            }
            _ => {} // Tipos desconocidos o reservados se ignoran (RFC 9114 9).
        }
    }
    let section = headers.ok_or_else(|| malformed("no response HEADERS"))?;
    let mut status = None;
    let mut out = Headers::new();
    for (name, value) in section {
        if name == ":status" {
            status = value
                .parse::<u16>()
                .ok()
                .filter(|_| value.bytes().all(|b| b.is_ascii_digit()));
        } else if !name.starts_with(':') {
            out.append(&name, value);
        }
    }
    let status = status.ok_or_else(|| malformed("response without a valid :status"))?;
    Ok(Http3Response {
        status,
        headers: out,
        body,
        trailers,
    })
}

// --------------------------------------------------------------- sesion

#[derive(Default)]
struct PendingState {
    data: Vec<u8>,
    result: Option<Result<Http3Response, String>>,
}

struct Pending {
    state: Mutex<PendingState>,
    cond: Condvar,
    limit: usize,
}

impl Pending {
    fn finish(&self, result: Result<Http3Response, String>) {
        let mut st = self.state.lock().unwrap_or_else(|p| p.into_inner());
        if st.result.is_none() {
            st.result = Some(result);
        }
        drop(st);
        self.cond.notify_all();
    }

    fn wait(&self, deadline: Instant) -> Option<Result<Http3Response, String>> {
        let mut st = self.state.lock().unwrap_or_else(|p| p.into_inner());
        loop {
            if let Some(r) = st.result.take() {
                return Some(r);
            }
            let now = Instant::now();
            if now >= deadline {
                return None;
            }
            st = self
                .cond
                .wait_timeout(st, deadline - now)
                .unwrap_or_else(|p| p.into_inner())
                .0;
        }
    }
}

struct SessionState {
    conn: QuicConnection,
    pending: HashMap<u64, Arc<Pending>>,
    settled: bool,
    stopped: bool,
}

/// Una conexion QUIC y el hilo que la mueve.
struct Session {
    state: Mutex<SessionState>,
    cond: Condvar,
    socket: UdpSocket,
    server: SocketAddr,
    wake_socket: UdpSocket,
    wake_from: SocketAddr,
    wake_target: SocketAddr,
    wake_pending: AtomicBool,
    stop: AtomicBool,
    draining: AtomicBool,
    last_used: Mutex<Instant>,
    max_response_bytes: usize,
    thread: Mutex<Option<JoinHandle<()>>>,
}

fn loopback(ip: IpAddr) -> IpAddr {
    if ip.is_ipv4() {
        IpAddr::V4(Ipv4Addr::LOCALHOST)
    } else {
        IpAddr::V6(Ipv6Addr::LOCALHOST)
    }
}

impl Session {
    fn open(
        server: SocketAddr,
        server_name: &str,
        tls: TlsClientConfig,
        max_response_bytes: usize,
    ) -> io::Result<Arc<Session>> {
        let unspecified = if server.is_ipv4() {
            IpAddr::V4(Ipv4Addr::UNSPECIFIED)
        } else {
            IpAddr::V6(Ipv6Addr::UNSPECIFIED)
        };
        let socket = UdpSocket::bind(SocketAddr::new(unspecified, 0))?;
        let local = socket.local_addr()?;
        let wake_target = SocketAddr::new(loopback(server.ip()), local.port());
        let wake_socket = UdpSocket::bind(SocketAddr::new(loopback(server.ip()), 0))?;
        wake_socket.set_nonblocking(true)?;
        let wake_from = wake_socket.local_addr()?;
        let mut conn = QuicConnection::client(tls, server_name, server);
        let control = conn.open_uni_stream();
        conn.sender()
            .queue_stream_data(control, &build_control_stream(&[], false), false);
        Ok(Arc::new(Session {
            state: Mutex::new(SessionState {
                conn,
                pending: HashMap::new(),
                settled: false,
                stopped: false,
            }),
            cond: Condvar::new(),
            socket,
            server,
            wake_socket,
            wake_from,
            wake_target,
            wake_pending: AtomicBool::new(false),
            stop: AtomicBool::new(false),
            draining: AtomicBool::new(false),
            last_used: Mutex::new(Instant::now()),
            max_response_bytes,
            thread: Mutex::new(None),
        }))
    }

    fn lock(&self) -> MutexGuard<'_, SessionState> {
        self.state.lock().unwrap_or_else(|p| p.into_inner())
    }

    fn connect(self: &Arc<Self>, timeout: Duration) -> Result<(), Http3Error> {
        let hello = self.lock().conn.start();
        self.send(hello);
        let me = Arc::clone(self);
        let handle = thread::Builder::new()
            .name(format!("http3-client-{}", self.server))
            .spawn(move || me.run())?;
        *self.thread.lock().unwrap_or_else(|p| p.into_inner()) = Some(handle);
        let deadline = Instant::now() + timeout;
        let mut st = self.lock();
        while !st.settled {
            let now = Instant::now();
            if now >= deadline {
                drop(st);
                self.close();
                return Err(Http3Error("QUIC handshake timed out".into()));
            }
            st = self
                .cond
                .wait_timeout(st, deadline - now)
                .unwrap_or_else(|p| p.into_inner())
                .0;
        }
        if st.conn.is_closed() || !st.conn.handshake_complete {
            let reason = st.conn.error.clone().unwrap_or_else(|| "QUIC handshake failed".into());
            drop(st);
            self.close();
            return Err(Http3Error(reason));
        }
        Ok(())
    }

    /// Para el hilo de E/S tras enviar CONNECTION_CLOSE.
    fn close(&self) {
        self.stop.store(true, Ordering::SeqCst);
        self.wake();
        let handle = self.thread.lock().unwrap_or_else(|p| p.into_inner()).take();
        if let Some(handle) = handle {
            if handle.thread().id() != thread::current().id() {
                let _ = handle.join();
            }
        }
    }

    fn usable(&self) -> bool {
        if self.draining.load(Ordering::SeqCst) || self.stop.load(Ordering::SeqCst) {
            return false;
        }
        let st = self.lock();
        !st.stopped && !st.conn.is_closed() && st.conn.handshake_complete && st.conn.streams_left() > 0
    }

    fn idle(&self) -> bool {
        self.lock().pending.is_empty()
    }

    fn submit(&self, payload: &[u8]) -> (u64, Arc<Pending>) {
        let pending = Arc::new(Pending {
            state: Mutex::new(PendingState::default()),
            cond: Condvar::new(),
            limit: self.max_response_bytes,
        });
        let mut st = self.lock();
        let stream_id = st.conn.open_bidi_stream();
        st.pending.insert(stream_id, Arc::clone(&pending));
        if st.conn.streams_left() == 0 {
            self.draining.store(true, Ordering::SeqCst);
        }
        let sender = st.conn.sender();
        drop(st);
        sender.queue_stream_data(stream_id, payload, true);
        *self.last_used.lock().unwrap_or_else(|p| p.into_inner()) = Instant::now();
        self.wake();
        (stream_id, pending)
    }

    /// Abandona un stream: avisa al servidor y lo olvida.
    fn cancel(&self, stream_id: u64) {
        let mut st = self.lock();
        st.pending.remove(&stream_id);
        if !st.conn.is_closed() {
            st.conn.sender().reset_stream(stream_id, H3_REQUEST_CANCELLED);
        }
        drop(st);
        self.wake();
    }

    fn wake(&self) {
        if !self.wake_pending.swap(true, Ordering::SeqCst) {
            let _ = self.wake_socket.send_to(&[0], self.wake_target);
        }
    }

    fn send(&self, datagrams: Vec<Vec<u8>>) {
        for d in datagrams {
            if self.socket.send_to(&d, self.server).is_err() {
                break; // La recuperacion de perdidas lo reenviara.
            }
        }
    }

    fn run(self: Arc<Self>) {
        let mut buf = vec![0u8; 65535];
        loop {
            if self.stop.load(Ordering::SeqCst) {
                break;
            }
            let mut wait = POLL;
            if let Some(deadline) = self.lock().conn.loss_timer() {
                let left = deadline - crate::quic::now();
                wait = wait.min(Duration::from_secs_f64(left.max(0.0)));
            }
            let _ = self.socket.set_read_timeout(Some(wait.max(Duration::from_millis(1))));
            let mut outgoing = Vec::new();
            match self.socket.recv_from(&mut buf) {
                Ok((n, from)) if from == self.wake_from => {
                    let _ = n;
                    self.wake_pending.store(false, Ordering::SeqCst);
                }
                Ok((n, from)) if from == self.server => {
                    let mut st = self.lock();
                    outgoing.extend(st.conn.receive_datagram(&buf[..n], Some(from)));
                }
                Ok(_) => {} // Ni el servidor ni el despertador: se ignora.
                Err(e) if matches!(e.kind(), ErrorKind::WouldBlock | ErrorKind::TimedOut) => {}
                Err(e) => {
                    // ICMP "puerto inalcanzable" y similares llegan aqui.
                    let mut st = self.lock();
                    if st.conn.error.is_none() {
                        st.conn.error = Some(format!("socket error: {e}"));
                    }
                    st.conn.mark_closed();
                }
            }
            let mut st = self.lock();
            let now = crate::quic::now();
            if st.conn.loss_timer().is_some_and(|t| t <= now) {
                outgoing.extend(st.conn.on_timeout(now));
            }
            self.on_events(&mut st);
            outgoing.extend(st.conn.drain_outbound());
            if (st.conn.handshake_complete || st.conn.is_closed()) && !st.settled {
                st.settled = true;
                self.cond.notify_all();
            }
            let closed = st.conn.is_closed();
            let done = self.draining.load(Ordering::SeqCst) && st.pending.is_empty();
            drop(st);
            self.send(outgoing);
            if closed || done {
                break;
            }
        }
        let mut st = self.lock();
        if !st.conn.is_closed() {
            let bye = st.conn.close(H3_NO_ERROR, "");
            self.send(bye);
        }
        let reason = st.conn.error.clone().unwrap_or_else(|| "connection closed".into());
        st.settled = true;
        st.stopped = true;
        let pending: Vec<Arc<Pending>> = st.pending.drain().map(|(_, p)| p).collect();
        drop(st);
        self.cond.notify_all();
        self.stop.store(true, Ordering::SeqCst);
        for p in pending {
            p.finish(Err(reason.clone()));
        }
    }

    fn on_events(&self, st: &mut SessionState) {
        for event in st.conn.take_events() {
            match event {
                StreamEvent::Data { stream_id, data, fin } => {
                    // Control y QPACK del servidor, o una peticion abandonada.
                    let Some(entry) = st.pending.get(&stream_id).cloned() else {
                        continue;
                    };
                    let mut ps = entry.state.lock().unwrap_or_else(|p| p.into_inner());
                    ps.data.extend_from_slice(&data);
                    if ps.data.len() > entry.limit {
                        drop(ps);
                        st.pending.remove(&stream_id);
                        st.conn.sender().reset_stream(stream_id, H3_REQUEST_CANCELLED);
                        entry.finish(Err("response exceeds max_response_bytes".into()));
                        continue;
                    }
                    if fin {
                        let data = std::mem::take(&mut ps.data);
                        drop(ps);
                        st.pending.remove(&stream_id);
                        entry.finish(parse_response(&data).map_err(|e| format!("malformed response: {e}")));
                    }
                }
                StreamEvent::Reset { stream_id, error_code } => {
                    if let Some(entry) = st.pending.remove(&stream_id) {
                        entry.finish(Err(format!("stream reset by the server (0x{error_code:x})")));
                    }
                }
            }
        }
    }
}

// --------------------------------------------------------------- cliente

struct ClientInner {
    session: Option<Arc<Session>>,
    retired: Vec<Arc<Session>>,
    closed: bool,
}

/// Peticiones a un servicio sobre una conexion QUIC reutilizada.
pub struct Http3Client {
    pub host: String,
    pub port: u16,
    pub server_name: String,
    pub authority: String,
    pub timeout: Duration,
    pub max_response_bytes: usize,
    pub idle_reconnect: Duration,
    tls: TlsClientConfig,
    inner: Mutex<ClientInner>,
    connections_opened: AtomicU64,
}

impl Http3Client {
    /// `tls` decide en que autoridades confiar, los grupos (hibrido
    /// post-cuantico por defecto) y el certificado de cliente; el ALPN se
    /// fija a `h3`.
    pub fn new(host: &str, port: u16, tls: TlsClientConfig) -> Http3Client {
        let mut tls = tls;
        tls.alpn = vec![b"h3".to_vec()];
        let mut client = Http3Client {
            host: host.to_string(),
            port,
            server_name: String::new(),
            authority: String::new(),
            timeout: DEFAULT_TIMEOUT,
            max_response_bytes: DEFAULT_MAX_RESPONSE_BYTES,
            idle_reconnect: DEFAULT_IDLE_RECONNECT,
            tls,
            inner: Mutex::new(ClientInner {
                session: None,
                retired: Vec::new(),
                closed: false,
            }),
            connections_opened: AtomicU64::new(0),
        };
        client.set_server_name(host);
        client
    }

    /// Nombre verificado en el certificado (SNI), si no es el host.
    pub fn with_server_name(mut self, name: &str) -> Http3Client {
        self.set_server_name(name);
        self
    }

    fn set_server_name(&mut self, name: &str) {
        self.server_name = name.to_string();
        self.authority = if self.port == 443 {
            name.to_string()
        } else {
            format!("{name}:{}", self.port)
        };
    }

    pub fn with_timeout(mut self, timeout: Duration) -> Http3Client {
        self.timeout = timeout;
        self
    }

    pub fn with_max_response_bytes(mut self, limit: usize) -> Http3Client {
        self.max_response_bytes = limit;
        self
    }

    pub fn with_idle_reconnect(mut self, after: Duration) -> Http3Client {
        self.idle_reconnect = after;
        self
    }

    pub fn connections_opened(&self) -> u64 {
        self.connections_opened.load(Ordering::SeqCst)
    }

    fn inner(&self) -> MutexGuard<'_, ClientInner> {
        self.inner.lock().unwrap_or_else(|p| p.into_inner())
    }

    fn resolve(&self) -> Result<SocketAddr, Http3Error> {
        (self.host.as_str(), self.port)
            .to_socket_addrs()?
            .next()
            .ok_or_else(|| Http3Error(format!("cannot resolve {}", self.host)))
    }

    fn current_session(&self, timeout: Duration) -> Result<Arc<Session>, Http3Error> {
        let mut inner = self.inner();
        if inner.closed {
            return Err(Http3Error("client is closed".into()));
        }
        if let Some(session) = inner.session.clone() {
            let last_used = *session.last_used.lock().unwrap_or_else(|p| p.into_inner());
            let stale = session.idle() && last_used.elapsed() > self.idle_reconnect;
            if session.usable() && !stale {
                return Ok(session);
            }
            // Termina sus peticiones en curso y luego cierra.
            session.draining.store(true, Ordering::SeqCst);
            session.wake();
            inner.retired.retain(|s| !s.stop.load(Ordering::SeqCst));
            inner.retired.push(session);
            inner.session = None;
        }
        let address = self.resolve()?;
        let session = Session::open(address, &self.server_name, self.tls.clone(), self.max_response_bytes)?;
        // Conecta con el candado: los llamadores concurrentes esperan este
        // handshake en vez de abrir cada uno su conexion.
        session.connect(timeout)?;
        self.connections_opened.fetch_add(1, Ordering::SeqCst);
        inner.session = Some(Arc::clone(&session));
        Ok(session)
    }

    /// Codifica HEADERS (y DATA) de una peticion.
    pub fn encode_request(
        &self,
        method: &str,
        path: &str,
        headers: &[(&str, &str)],
        body: &[u8],
    ) -> Result<Vec<u8>, Http3Error> {
        let path = if path.is_empty() { "/" } else { path };
        if !path.starts_with('/') {
            return Err(Http3Error("path must start with '/'".into()));
        }
        let mut fields: Vec<(String, String)> = vec![
            (":method".into(), method.to_ascii_uppercase()),
            (":scheme".into(), "https".into()),
            (":authority".into(), self.authority.clone()),
            (":path".into(), path.into()),
        ];
        let mut has_length = false;
        for (name, value) in headers {
            let lowered = name.to_ascii_lowercase();
            if matches!(
                lowered.as_str(),
                "host" | "connection" | "transfer-encoding" | "keep-alive" | "upgrade"
            ) {
                continue; // Prohibidas en HTTP/3.
            }
            has_length |= lowered == "content-length";
            fields.push((lowered, (*value).to_string()));
        }
        if !body.is_empty() && !has_length {
            fields.push(("content-length".into(), body.len().to_string()));
        }
        let mut payload = encode_frame(FRAME_HEADERS, &encode_field_section(&fields, true));
        if !body.is_empty() {
            payload.extend(encode_frame(FRAME_DATA, body));
        }
        Ok(payload)
    }

    /// Envia una peticion y espera la respuesta completa.
    pub fn request(
        &self,
        method: &str,
        path: &str,
        headers: &[(&str, &str)],
        body: &[u8],
        timeout: Option<Duration>,
    ) -> Result<Http3Response, Http3Error> {
        let wait = timeout.unwrap_or(self.timeout);
        let deadline = Instant::now() + wait;
        let payload = self.encode_request(method, path, headers, body)?;
        let session = self.current_session(wait)?;
        let (stream_id, pending) = session.submit(&payload);
        match pending.wait(deadline) {
            Some(Ok(response)) => Ok(response),
            Some(Err(e)) => Err(Http3Error(e)),
            None => {
                session.cancel(stream_id);
                Err(Http3Error(format!(
                    "{method} {path} timed out after {:.3}s",
                    wait.as_secs_f64()
                )))
            }
        }
    }

    pub fn get(&self, path: &str) -> Result<Http3Response, Http3Error> {
        self.request("GET", path, &[], &[], None)
    }

    pub fn post(&self, path: &str, content_type: &str, body: &[u8]) -> Result<Http3Response, Http3Error> {
        self.request("POST", path, &[("content-type", content_type)], body, None)
    }

    /// Cierra todas las conexiones; las peticiones posteriores fallan.
    pub fn close(&self) {
        let sessions: Vec<Arc<Session>> = {
            let mut inner = self.inner();
            inner.closed = true;
            let mut all: Vec<Arc<Session>> = inner.session.take().into_iter().collect();
            all.append(&mut inner.retired);
            all
        };
        for s in sessions {
            s.close();
        }
    }

    /// `true` si la conexion actual negocio ML-KEM.
    pub fn post_quantum(&self) -> bool {
        self.inner()
            .session
            .as_ref()
            .is_some_and(|s| s.lock().conn.post_quantum())
    }

    pub fn describe(&self) -> Json {
        let connection = self
            .inner()
            .session
            .as_ref()
            .map_or(Json::Null, |s| s.lock().conn.describe());
        crate::obj! {
            "protocol" => "HTTP/3",
            "authority" => self.authority.clone(),
            "connections_opened" => self.connections_opened(),
            "connection" => connection,
            "pid" => std::process::id(),
        }
    }
}

impl Drop for Http3Client {
    fn drop(&mut self) {
        self.close();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::http::Response;
    use crate::http3::build_response_frames;

    #[test]
    fn parses_responses_and_skips_interim() {
        let mut data = crate::http3::encode_headers_frame(&[(":status".into(), "103".into())]);
        data.extend(build_response_frames(Response::text("hola").header("x-a", "1"), true));
        let response = parse_response(&data).unwrap();
        assert_eq!(response.status, 200);
        assert_eq!(response.text(), "hola");
        assert_eq!(response.header("x-a"), Some("1"));
        assert!(parse_response(&encode_frame(FRAME_DATA, b"x")).is_err());
        assert!(parse_response(b"").is_err());
    }

    #[test]
    fn encodes_requests() {
        let client = Http3Client::new("localhost", 8443, TlsClientConfig::default());
        assert_eq!(client.authority, "localhost:8443");
        let payload = client
            .encode_request("post", "/x", &[("Host", "evil"), ("X-Y", "z")], b"abc")
            .unwrap();
        let (frames, _) = parse_frames(&payload, false).unwrap();
        let fields = decode_field_section(&frames[0].1, None).unwrap();
        assert!(fields.contains(&(":method".into(), "POST".into())));
        assert!(fields.contains(&("content-length".into(), "3".into())));
        assert!(!fields.iter().any(|(n, _)| n == "host"));
        assert_eq!(frames[1].1, b"abc");
        assert!(client.encode_request("GET", "x", &[], b"").is_err());
    }
}
