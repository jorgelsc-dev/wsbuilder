//! Listener UDP que sirve HTTP/3 sobre QUIC, con WebSocket sobre HTTP/3
//! (RFC 9220).
//!
//! HTTP/3 no comparte el listener TCP: QUIC va sobre UDP, asi que es otro
//! socket en el mismo numero de puerto. El cliente lo descubre por la cabecera
//! `Alt-Svc` que anuncian las respuestas HTTP/1 y HTTP/2 ([`alt_svc_header`]).
//!
//! Las conexiones se indexan por el id de conexion de destino, que es lo que
//! permite que una conexion sobreviva a un cambio de direccion (migracion).
//!
//! Un hilo posee el socket y todas las conexiones; los handlers corren en un
//! pool y solo encolan bytes con un [`QuicSender`]. Un datagrama de un socket
//! propio despierta al hilo del socket para que los envie enseguida.

use std::collections::{HashMap, VecDeque};
use std::io::{self, ErrorKind};
use std::net::{IpAddr, Ipv4Addr, Ipv6Addr, SocketAddr, ToSocketAddrs, UdpSocket};
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

use crate::app::App;
use crate::conn::Conn;
use crate::http::{Body, Request, Response};
use crate::http1::{status_allows_body, Reader};
use crate::http3::{
    self, build_control_stream, build_request, build_response_frames, build_response_head, encode_frame,
    encode_headers_frame, H3Error, RequestStream, FRAME_DATA, H3_INTERNAL_ERROR,
};
use crate::json::Json;
use crate::quic::address::AddressValidator;
use crate::quic::connection::{QuicConnection, QuicSender, StreamEvent};
use crate::quic::crypto::retry_integrity_tag;
use crate::quic::packet::{build_retry, is_long_header, new_connection_id, parse_long_header, PACKET_INITIAL};
use crate::tls::{CipherSuite, NamedGroup, TlsInfo, TlsProvider, TlsServerConfig};
use crate::workers::{panic_message, ThreadPool};
use crate::ws::{normalize_protocols, websocket_origin_allowed, WebSocket};

pub const DEFAULT_MAX_CONNECTIONS: usize = 256;
pub const DEFAULT_MAX_REQUEST_BODY_BYTES: usize = 2 * 1024 * 1024;
/// El stream unidireccional de control del servidor.
pub const CONTROL_STREAM_ID: u64 = 3;
pub const ACCEPT_TIMEOUT: Duration = Duration::from_millis(20);
pub const IDLE_TIMEOUT_SECONDS: f64 = 30.0;
pub const MAX_DISPATCH_WORKERS: usize = 32;
pub const MAX_PENDING_STREAM_BYTES: usize = 256 * 1024;
pub const STREAM_STALL_TIMEOUT: Duration = Duration::from_secs(30);

/// Valor de `Alt-Svc` que apunta a este listener.
pub fn alt_svc_header(port: u16, max_age: u64) -> String {
    format!("h3=\":{port}\"; ma={max_age}")
}

/// Opciones del servidor HTTP/3.
#[derive(Debug, Clone)]
pub struct Http3Options {
    pub max_connections: usize,
    /// Contesta a cada Initial sin token con un Retry (valida la direccion).
    pub require_address_validation: bool,
    pub max_request_body_bytes: usize,
    /// Grupos TLS; `None` usa los del certificado (X25519MLKEM768 primero).
    pub groups: Option<Vec<NamedGroup>>,
    pub cipher_suites: Option<Vec<CipherSuite>>,
}

impl Default for Http3Options {
    fn default() -> Self {
        Http3Options {
            max_connections: DEFAULT_MAX_CONNECTIONS,
            require_address_validation: false,
            max_request_body_bytes: DEFAULT_MAX_REQUEST_BODY_BYTES,
            groups: None,
            cipher_suites: None,
        }
    }
}

// ------------------------------------------------- WebSocket sobre HTTP/3

struct WsBuf {
    buffer: VecDeque<u8>,
    eof: bool,
    closed: bool,
    timeout: Option<Duration>,
}

struct WsShared {
    state: Mutex<WsBuf>,
    cond: Condvar,
}

/// Vista con forma de socket de un stream WebSocket de RFC 9220.
///
/// Tras responder 200 al `CONNECT` con `:protocol: websocket`, el stream
/// sigue abierto en ambos sentidos y lleva bytes WebSocket dentro de frames
/// DATA. El hilo del socket empuja lo recibido; lo enviado se encola.
#[derive(Clone)]
pub struct Http3WebSocketStream {
    shared: Arc<WsShared>,
    sender: QuicSender,
    stream_id: u64,
    peer: SocketAddr,
    tls: Option<Arc<TlsInfo>>,
}

impl std::fmt::Debug for Http3WebSocketStream {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Http3WebSocketStream")
            .field("stream_id", &self.stream_id)
            .field("peer", &self.peer)
            .finish()
    }
}

impl Http3WebSocketStream {
    pub fn new(sender: QuicSender, stream_id: u64, peer: SocketAddr, tls: Option<Arc<TlsInfo>>) -> Self {
        Http3WebSocketStream {
            shared: Arc::new(WsShared {
                state: Mutex::new(WsBuf {
                    buffer: VecDeque::new(),
                    eof: false,
                    closed: false,
                    timeout: None,
                }),
                cond: Condvar::new(),
            }),
            sender,
            stream_id,
            peer,
            tls,
        }
    }

    fn lock(&self) -> std::sync::MutexGuard<'_, WsBuf> {
        self.shared.state.lock().unwrap_or_else(|p| p.into_inner())
    }

    /// Anade bytes WebSocket llegados en frames DATA.
    pub fn push(&self, data: &[u8]) {
        if data.is_empty() {
            return;
        }
        self.lock().buffer.extend(data);
        self.shared.cond.notify_all();
    }

    /// El par termino su lado del stream.
    pub fn push_eof(&self) {
        self.lock().eof = true;
        self.shared.cond.notify_all();
    }

    pub fn set_read_timeout(&self, timeout: Option<Duration>) {
        self.lock().timeout = timeout;
    }

    pub fn peer_addr(&self) -> SocketAddr {
        self.peer
    }

    pub fn tls_info(&self) -> Option<Arc<TlsInfo>> {
        self.tls.clone()
    }

    pub fn stream_id(&self) -> u64 {
        self.stream_id
    }

    /// Hasta `buf.len()` bytes; 0 al final del stream; `WouldBlock` al vencer
    /// el plazo de lectura.
    pub fn read_into(&self, buf: &mut [u8]) -> io::Result<usize> {
        let mut st = self.lock();
        let deadline = st.timeout.map(|t| Instant::now() + t);
        while st.buffer.is_empty() && !st.eof && !st.closed {
            match deadline {
                Some(d) => {
                    let now = Instant::now();
                    if now >= d {
                        return Err(io::Error::new(ErrorKind::WouldBlock, "timed out"));
                    }
                    st = self
                        .shared
                        .cond
                        .wait_timeout(st, d - now)
                        .unwrap_or_else(|p| p.into_inner())
                        .0;
                }
                None => st = self.shared.cond.wait(st).unwrap_or_else(|p| p.into_inner()),
            }
        }
        let n = buf.len().min(st.buffer.len());
        for (slot, b) in buf.iter_mut().zip(st.buffer.drain(..n)) {
            *slot = b;
        }
        Ok(n)
    }

    /// Envia bytes en un frame DATA (con contrapresion si el par no lee).
    pub fn write_all_data(&self, data: &[u8]) -> io::Result<()> {
        if self.lock().closed {
            return Err(io::Error::new(ErrorKind::BrokenPipe, "WebSocket stream is closed"));
        }
        if !self
            .sender
            .wait_for_send_room(self.stream_id, MAX_PENDING_STREAM_BYTES, Some(STREAM_STALL_TIMEOUT))
        {
            return Err(io::Error::new(
                ErrorKind::ConnectionReset,
                "QUIC connection closed or stalled",
            ));
        }
        self.sender
            .queue_stream_data(self.stream_id, &encode_frame(FRAME_DATA, data), false);
        Ok(())
    }

    /// Termina el stream: el par ve el fin tras lo ya encolado.
    pub fn close(&self) {
        {
            let mut st = self.lock();
            if st.closed {
                return;
            }
            st.closed = true;
        }
        self.shared.cond.notify_all();
        if !self.sender.is_closed() {
            self.sender.queue_stream_data(self.stream_id, &[], true);
        }
    }
}

// ----------------------------------------------------------------- servidor

struct ConnEntry {
    conn: QuicConnection,
    streams: HashMap<u64, RequestStream>,
    tls_info: Option<Arc<TlsInfo>>,
}

#[derive(Default)]
struct Table {
    entries: HashMap<u64, ConnEntry>,
    by_cid: HashMap<Vec<u8>, u64>,
    next_id: u64,
    recent_retries: HashMap<(SocketAddr, Vec<u8>), Instant>,
    tls_cache: Option<(Arc<TlsServerConfig>, Arc<TlsServerConfig>)>,
}

/// Sirve una [`App`] sobre QUIC en un socket UDP.
pub struct Http3Server {
    app: Arc<App>,
    tls: Arc<dyn TlsProvider>,
    pub options: Http3Options,
    socket: UdpSocket,
    addr: SocketAddr,
    wake_socket: UdpSocket,
    wake_target: SocketAddr,
    wake_pending: Arc<AtomicBool>,
    stop: AtomicBool,
    serving: (Mutex<bool>, Condvar),
    table: Mutex<Table>,
    addresses: AddressValidator,
    retries_sent: AtomicU64,
    pool: ThreadPool,
}

fn loopback_for(ip: IpAddr) -> IpAddr {
    match ip {
        IpAddr::V4(v) if v.is_unspecified() => IpAddr::V4(Ipv4Addr::LOCALHOST),
        IpAddr::V6(v) if v.is_unspecified() => IpAddr::V6(Ipv6Addr::LOCALHOST),
        other => other,
    }
}

impl Http3Server {
    /// Liga el socket UDP. Sin `tls` usa el de la app (`App::enable_tls`).
    pub fn bind(
        app: Arc<App>,
        addr: impl ToSocketAddrs,
        tls: Option<Arc<dyn TlsProvider>>,
        options: Http3Options,
    ) -> io::Result<Arc<Http3Server>> {
        let tls = tls
            .or_else(|| app.tls.clone())
            .ok_or_else(|| io::Error::new(ErrorKind::InvalidInput, "HTTP/3 needs TLS: call App::enable_tls"))?;
        let socket = UdpSocket::bind(addr)?;
        let addr = socket.local_addr()?;
        socket.set_read_timeout(Some(ACCEPT_TIMEOUT))?;
        let target_ip = loopback_for(addr.ip());
        let wake_socket = UdpSocket::bind(SocketAddr::new(target_ip, 0))?;
        wake_socket.set_nonblocking(true)?;
        Ok(Arc::new(Http3Server {
            app,
            tls,
            options,
            socket,
            addr,
            wake_socket,
            wake_target: SocketAddr::new(target_ip, addr.port()),
            wake_pending: Arc::new(AtomicBool::new(false)),
            stop: AtomicBool::new(false),
            serving: (Mutex::new(false), Condvar::new()),
            table: Mutex::new(Table::default()),
            addresses: AddressValidator::default(),
            retries_sent: AtomicU64::new(0),
            pool: ThreadPool::new("http3-dispatch", MAX_DISPATCH_WORKERS, 1024),
        }))
    }

    pub fn local_addr(&self) -> SocketAddr {
        self.addr
    }

    /// `Alt-Svc` para anunciar este listener.
    pub fn alt_svc(&self) -> String {
        alt_svc_header(self.addr.port(), 86400)
    }

    /// Arranca el bucle en un hilo propio.
    pub fn start(self: &Arc<Self>) -> io::Result<JoinHandle<()>> {
        let me = Arc::clone(self);
        thread::Builder::new()
            .name("http3-server".into())
            .spawn(move || me.serve_forever())
    }

    pub fn stop(&self) {
        self.stop.store(true, Ordering::SeqCst);
        self.wake();
    }

    pub fn wait_until_serving(&self, timeout: Duration) -> bool {
        let (lock, cond) = &self.serving;
        let guard = lock.lock().unwrap_or_else(|p| p.into_inner());
        let (guard, _) = cond
            .wait_timeout_while(guard, timeout, |s| !*s)
            .unwrap_or_else(|p| p.into_inner());
        *guard
    }

    fn set_serving(&self, value: bool) {
        let (lock, cond) = &self.serving;
        *lock.lock().unwrap_or_else(|p| p.into_inner()) = value;
        cond.notify_all();
    }

    /// Pide al hilo del socket que envie lo que encolaron los handlers.
    fn wake(&self) {
        if !self.wake_pending.swap(true, Ordering::SeqCst) {
            let _ = self.wake_socket.send_to(&[0], self.wake_target);
        }
    }

    fn table(&self) -> std::sync::MutexGuard<'_, Table> {
        self.table.lock().unwrap_or_else(|p| p.into_inner())
    }

    /// Atiende datagramas hasta [`stop`](Self::stop).
    pub fn serve_forever(self: Arc<Self>) {
        self.app
            .logs
            .info("http3", &format!("listening on udp://{}/", self.addr));
        self.set_serving(true);
        let wake_from = self.wake_socket.local_addr().ok();
        let mut buf = vec![0u8; 65535];
        let mut last_tick = Instant::now();
        while !self.stop.load(Ordering::SeqCst) {
            match self.socket.recv_from(&mut buf) {
                Ok((n, from)) => {
                    if Some(from) == wake_from {
                        self.wake_pending.store(false, Ordering::SeqCst);
                    } else {
                        let replies = self.handle_datagram(&buf[..n], from);
                        for reply in replies {
                            let _ = self.socket.send_to(&reply, from);
                        }
                    }
                    self.send_outbound();
                }
                Err(e) if matches!(e.kind(), ErrorKind::WouldBlock | ErrorKind::TimedOut) => {}
                Err(e) => {
                    if self.stop.load(Ordering::SeqCst) {
                        break;
                    }
                    // ICMP "puerto inalcanzable" y similares llegan como error.
                    if e.kind() != ErrorKind::ConnectionReset && e.kind() != ErrorKind::ConnectionRefused {
                        self.app.logs.warning("http3", &format!("receive error: {e}"));
                    }
                }
            }
            if last_tick.elapsed() >= ACCEPT_TIMEOUT {
                last_tick = Instant::now();
                self.tick();
            }
        }
        self.set_serving(false);
        let mut table = self.table();
        let ids: Vec<u64> = table.entries.keys().copied().collect();
        for id in ids {
            if let Some(mut entry) = table.entries.remove(&id) {
                for d in entry.conn.close(0, "server shutting down") {
                    let _ = self.socket.send_to(&d, entry.conn.peer_address);
                }
                drop_entry(&mut entry);
            }
        }
        table.by_cid.clear();
    }

    /// Temporizadores de perdida, conexiones ociosas y bytes encolados.
    fn tick(&self) {
        let now = crate::quic::now();
        let mut table = self.table();
        let mut dead = Vec::new();
        for (id, entry) in table.entries.iter_mut() {
            if entry.conn.is_closed() || entry.conn.last_activity < now - IDLE_TIMEOUT_SECONDS {
                dead.push(*id);
                continue;
            }
            if entry.conn.loss_timer().is_some_and(|t| t <= now) {
                for d in entry.conn.on_timeout(now) {
                    let _ = self.socket.send_to(&d, entry.conn.peer_address);
                }
            }
        }
        for id in dead {
            remove_entry(&mut table, id);
        }
        let cutoff = Instant::now() - Duration::from_secs(10);
        if table.recent_retries.len() > 4096 {
            table.recent_retries.retain(|_, t| *t >= cutoff);
        }
    }

    /// Envia lo que encolaron los handlers. Corre en el hilo del socket.
    fn send_outbound(&self) -> usize {
        let mut sent = 0;
        let mut table = self.table();
        for entry in table.entries.values_mut() {
            for d in entry.conn.drain_outbound() {
                if self.socket.send_to(&d, entry.conn.peer_address).is_ok() {
                    sent += 1;
                }
            }
        }
        sent
    }

    /// Conexiones distintas (cada una es accesible por varios ids).
    pub fn connection_count(&self) -> usize {
        self.table().entries.len()
    }

    fn destination_cid(datagram: &[u8]) -> Option<Vec<u8>> {
        let first = *datagram.first()?;
        if is_long_header(first) {
            parse_long_header(datagram, 0).ok().map(|h| h.destination_cid)
        } else {
            datagram.get(1..9).map(<[u8]>::to_vec)
        }
    }

    fn quic_config(&self, table: &mut Table) -> Result<Arc<TlsServerConfig>, String> {
        let base = self.tls.server_config()?;
        if let Some((source, derived)) = &table.tls_cache {
            if Arc::ptr_eq(source, &base) {
                return Ok(Arc::clone(derived));
            }
        }
        let mut cfg = (*base).clone();
        cfg.alpn = vec![b"h3".to_vec()];
        if let Some(groups) = &self.options.groups {
            cfg.groups = groups.clone();
        }
        if let Some(suites) = &self.options.cipher_suites {
            cfg.cipher_suites = suites.clone();
        }
        let derived = Arc::new(cfg);
        table.tls_cache = Some((base, Arc::clone(&derived)));
        Ok(derived)
    }

    /// Procesa un datagrama y devuelve las respuestas para `from`.
    pub fn handle_datagram(&self, datagram: &[u8], from: SocketAddr) -> Vec<Vec<u8>> {
        let Some(key) = Http3Server::destination_cid(datagram) else {
            return Vec::new();
        };
        let mut table = self.table();
        let id = match table.by_cid.get(&key).copied() {
            Some(id) => id,
            None => {
                if !is_long_header(datagram[0]) {
                    return Vec::new();
                }
                if table.entries.len() >= self.options.max_connections {
                    self.expire_idle(&mut table);
                    if table.entries.len() >= self.options.max_connections {
                        return Vec::new();
                    }
                }
                let mut retry_context = None;
                match self.maybe_retry(&mut table, datagram, from) {
                    RetryDecision::Proceed => {}
                    RetryDecision::Validated(ctx) => retry_context = Some(ctx),
                    RetryDecision::Reply(packet) => return packet.into_iter().collect(),
                }
                let cfg = match self.quic_config(&mut table) {
                    Ok(c) => c,
                    Err(e) => {
                        self.app
                            .logs
                            .error("http3", &format!("TLS configuration unavailable: {e}"));
                        return Vec::new();
                    }
                };
                let mut conn = QuicConnection::server(cfg, from);
                if let Some(ctx) = retry_context {
                    conn.retry_context = Some(ctx);
                    conn.amplification.validate();
                }
                let pending = Arc::clone(&self.wake_pending);
                let wake_socket = self.wake_socket.try_clone().ok();
                let target = self.wake_target;
                conn.sender().set_on_outbound(Some(Arc::new(move || {
                    if !pending.swap(true, Ordering::SeqCst) {
                        if let Some(s) = &wake_socket {
                            let _ = s.send_to(&[0], target);
                        }
                    }
                })));
                conn.sender()
                    .queue_stream_data(CONTROL_STREAM_ID, &build_control_stream(&[], true), false);
                let replies = conn.receive_datagram(datagram, Some(from));
                if !conn.initial_received() {
                    return Vec::new();
                }
                let id = table.next_id;
                table.next_id += 1;
                table.by_cid.insert(key, id);
                table.by_cid.insert(conn.host_cid.clone(), id);
                table.entries.insert(
                    id,
                    ConnEntry {
                        conn,
                        streams: HashMap::new(),
                        tls_info: None,
                    },
                );
                let mut replies = replies;
                replies.extend(self.after_receive(&mut table, id));
                return replies;
            }
        };
        let Some(entry) = table.entries.get_mut(&id) else {
            return Vec::new();
        };
        let mut replies = entry.conn.receive_datagram(datagram, Some(from));
        replies.extend(self.after_receive(&mut table, id));
        replies
    }

    /// Eventos de stream, bytes encolados y limpieza tras recibir.
    fn after_receive(&self, table: &mut Table, id: u64) -> Vec<Vec<u8>> {
        let Some(entry) = table.entries.get_mut(&id) else {
            return Vec::new();
        };
        if entry.tls_info.is_none() && entry.conn.handshake_complete {
            entry.tls_info = Some(Arc::new(entry.conn.tls_info()));
        }
        for event in entry.conn.take_events() {
            match event {
                StreamEvent::Data { stream_id, data, fin } => self.on_stream_data(entry, stream_id, &data, fin),
                StreamEvent::Reset { stream_id, .. } => {
                    if let Some(stream) = entry.streams.get_mut(&stream_id) {
                        stream.answered = true;
                        if let Some(ws) = &stream.websocket {
                            ws.push_eof();
                        }
                    }
                }
            }
        }
        let replies = entry.conn.drain_outbound();
        if entry.conn.is_closed() {
            remove_entry(table, id);
        }
        replies
    }

    fn expire_idle(&self, table: &mut Table) {
        let cutoff = crate::quic::now() - IDLE_TIMEOUT_SECONDS;
        let stale: Vec<u64> = table
            .entries
            .iter()
            .filter(|(_, e)| e.conn.last_activity < cutoff || e.conn.is_closed())
            .map(|(id, _)| *id)
            .collect();
        for id in stale {
            remove_entry(table, id);
        }
    }

    fn maybe_retry(&self, table: &mut Table, datagram: &[u8], from: SocketAddr) -> RetryDecision {
        if !self.options.require_address_validation {
            return RetryDecision::Proceed;
        }
        let Ok(header) = parse_long_header(datagram, 0) else {
            return RetryDecision::Proceed; // Malformado: se descartara despues.
        };
        if header.packet_type != PACKET_INITIAL {
            return RetryDecision::Proceed;
        }
        if !header.token.is_empty() {
            if let Some(original) = self.addresses.validate(&header.token, &from) {
                return RetryDecision::Validated((original, header.destination_cid.clone()));
            }
        }
        let marker = (from, header.destination_cid.clone());
        let now = Instant::now();
        if table
            .recent_retries
            .get(&marker)
            .is_some_and(|t| now.duration_since(*t) < Duration::from_secs(10))
        {
            return RetryDecision::Reply(None);
        }
        table.recent_retries.insert(marker, now);
        let token = self.addresses.issue(&from, &header.destination_cid);
        let new_cid = new_connection_id(8);
        let mut packet = build_retry(header.version, &header.source_cid, &new_cid, &token, &[]);
        packet.extend(retry_integrity_tag(&header.destination_cid, &packet));
        self.retries_sent.fetch_add(1, Ordering::SeqCst);
        RetryDecision::Reply(Some(packet))
    }

    /// Bytes de peticion hacia HTTP/3; responde cuando el stream termina.
    fn on_stream_data(&self, entry: &mut ConnEntry, stream_id: u64, data: &[u8], fin: bool) {
        if stream_id % 4 == 2 || stream_id % 4 == 3 {
            return; // Streams unidireccionales del cliente (control, QPACK).
        }
        let sender = entry.conn.sender();
        let peer = entry.conn.peer_address;
        let tls_info = entry.tls_info.clone();
        let max_body = self.options.max_request_body_bytes;
        let stream = entry
            .streams
            .entry(stream_id)
            .or_insert_with(|| RequestStream::new(stream_id, Some(max_body)));
        if stream.answered && stream.websocket.is_none() {
            return;
        }
        let ready = match stream.feed(data, fin) {
            Ok(r) => r,
            Err(e) => {
                self.app.logs.warning("http3", &format!("stream {stream_id}: {e}"));
                if let Some(ws) = &stream.websocket {
                    ws.push_eof();
                }
                reject_request_stream(&sender, stream, &e);
                return;
            }
        };
        if stream.body_rejected {
            if !stream.answered {
                stream.answered = true;
                send_response(
                    &self.app,
                    &sender,
                    stream_id,
                    Response::text("Payload Too Large").status(413),
                    true,
                );
            }
            return;
        }
        if stream.websocket.is_some() {
            pump_websocket(stream);
            return;
        }
        if !stream.answered && stream.headers.is_some() {
            match stream.is_extended_connect() {
                Ok(true) => {
                    stream.answered = true;
                    self.open_websocket(&sender, stream, peer, tls_info);
                    return;
                }
                Ok(false) => {}
                Err(e) => {
                    self.app
                        .logs
                        .warning("http3", &format!("malformed request on stream {stream_id}: {e}"));
                    reject_request_stream(&sender, stream, &e);
                    return;
                }
            }
        }
        if !ready || stream.answered {
            return;
        }
        stream.answered = true;
        let request = match build_request(stream, peer, tls_info) {
            Ok(r) => r,
            Err(e) => {
                self.app
                    .logs
                    .warning("http3", &format!("malformed request on stream {stream_id}: {e}"));
                reject_request_stream(&sender, stream, &e);
                return;
            }
        };
        let app = Arc::clone(&self.app);
        let job_sender = sender.clone();
        let queued = self
            .pool
            .try_execute(move || dispatch(&app, &job_sender, stream_id, request));
        if queued.is_err() {
            send_response(
                &self.app,
                &sender,
                stream_id,
                Response::text("Service Unavailable").status(503),
                true,
            );
        }
    }

    /// Responde a un CONNECT extendido: lo acepta en una ruta o lo rechaza.
    fn open_websocket(
        &self,
        sender: &QuicSender,
        stream: &mut RequestStream,
        peer: SocketAddr,
        tls_info: Option<Arc<TlsInfo>>,
    ) {
        let stream_id = stream.id;
        let refuse = |status: u16, text: &str| {
            let frames = build_response_frames(Response::text(text).status(status), true);
            sender.queue_stream_data(stream_id, &frames, true);
        };
        // Los bytes que llegaron con el CONNECT ya son del WebSocket.
        let early = std::mem::take(&mut stream.body);
        let built = build_request(stream, peer, tls_info.clone());
        stream.body = early;
        let request = match built {
            Ok(r) => r,
            Err(e) => {
                self.app.logs.warning(
                    "http3",
                    &format!("malformed WebSocket request on stream {}: {e}", stream.id),
                );
                refuse(400, "Bad Request");
                return;
            }
        };
        let Some(route) = self.app.ws_routes.get(&request.path) else {
            refuse(404, "Not Found");
            return;
        };
        if request.headers.get("sec-websocket-version").unwrap_or("") != "13" {
            let mut headers = crate::http::Headers::new();
            headers.set("sec-websocket-version", "13");
            sender.queue_stream_data(
                stream.id,
                &encode_headers_frame(&build_response_head(426, &headers)),
                true,
            );
            return;
        }
        let allowed = route
            .options
            .allowed_origins
            .as_ref()
            .unwrap_or(&self.app.ws_allowed_origins);
        if !websocket_origin_allowed(&request.headers, allowed, route.options.check_origin.as_ref(), &request) {
            self.app.logs.warning(
                "http3",
                &format!(
                    "refused cross-origin WebSocket: {:?}",
                    request.headers.get("origin").unwrap_or("")
                ),
            );
            refuse(403, "Forbidden");
            return;
        }
        if let Some(denied) = self.app.security_response(&request) {
            if let Some(s) = &self.app.security {
                s.observe_response(&request, denied.status);
            }
            send_response(&self.app, sender, stream.id, denied, true);
            return;
        }
        let subprotocol = request
            .headers
            .get("sec-websocket-protocol")
            .and_then(|offered| normalize_protocols(offered).ok())
            .and_then(|offered| offered.into_iter().find(|p| route.options.subprotocols.contains(p)))
            .unwrap_or_default();
        let mut headers = crate::http::Headers::new();
        if !subprotocol.is_empty() {
            headers.set("sec-websocket-protocol", subprotocol.clone());
        }
        sender.queue_stream_data(
            stream.id,
            &encode_headers_frame(&build_response_head(200, &headers)),
            false,
        );
        let transport = Http3WebSocketStream::new(sender.clone(), stream.id, peer, tls_info);
        stream.websocket = Some(transport.clone());
        pump_websocket(stream);
        let app = Arc::clone(&self.app);
        let spawned = thread::Builder::new()
            .name(format!("http3-ws-{}", stream.id))
            .spawn(move || run_websocket(&app, transport, request, subprotocol));
        if spawned.is_err() {
            sender.reset_stream(stream.id, H3_INTERNAL_ERROR);
        }
    }

    pub fn describe(&self) -> Json {
        let table = self.table();
        let recovery: Vec<Json> = table.entries.values().map(|e| e.conn.recovery.describe()).collect();
        let pq = table.entries.values().filter(|e| e.conn.post_quantum()).count();
        let groups: Vec<Json> = match &self.options.groups {
            Some(g) => g.iter().map(|g| Json::from(g.name())).collect(),
            None => table
                .tls_cache
                .as_ref()
                .map(|(_, c)| c.groups.iter().map(|g| Json::from(g.name())).collect())
                .unwrap_or_default(),
        };
        crate::obj! {
            "protocol" => "HTTP/3",
            "address" => self.addr.to_string(),
            "connections" => table.entries.len(),
            "alt_svc" => self.alt_svc(),
            "address_validation" => self.options.require_address_validation,
            "key_exchange" => Json::Array(groups),
            "post_quantum_connections" => pq,
            "retries_sent" => self.retries_sent.load(Ordering::SeqCst),
            "recovery" => Json::Array(recovery),
        }
    }
}

enum RetryDecision {
    Proceed,
    Validated((Vec<u8>, Vec<u8>)),
    Reply(Option<Vec<u8>>),
}

fn drop_entry(entry: &mut ConnEntry) {
    entry.conn.mark_closed();
    for stream in entry.streams.values() {
        if let Some(ws) = &stream.websocket {
            ws.push_eof();
        }
    }
}

fn remove_entry(table: &mut Table, id: u64) {
    if let Some(mut entry) = table.entries.remove(&id) {
        drop_entry(&mut entry);
    }
    table.by_cid.retain(|_, v| *v != id);
}

fn reject_request_stream(sender: &QuicSender, stream: &mut RequestStream, error: &H3Error) {
    stream.answered = true;
    stream.buffer.clear();
    stream.body.clear();
    sender.reset_stream(stream.id, error.code);
}

/// Pasa al transporte los bytes WebSocket que acaban de llegar.
fn pump_websocket(stream: &mut RequestStream) {
    let Some(transport) = &stream.websocket else {
        return;
    };
    transport.push(&std::mem::take(&mut stream.body));
    if stream.finished {
        transport.push_eof();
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

/// Ejecuta la app para una peticion en un hilo del pool y encola la respuesta.
fn dispatch(app: &Arc<App>, sender: &QuicSender, stream_id: u64, mut request: Request) {
    let started = Instant::now();
    let response = match catch_unwind(AssertUnwindSafe(|| app.dispatch(&mut request, false))) {
        Ok(r) => r,
        Err(p) => {
            let msg = panic_message(&*p);
            app.logs
                .error("http3", &format!("dispatch failed on stream {stream_id}: {msg}"));
            Response::text("Internal Server Error").status(500)
        }
    };
    let size = response.body_bytes().map_or(0, <[u8]>::len);
    record(app, &request, response.status, size, started);
    if sender.is_closed() {
        return;
    }
    send_response(app, sender, stream_id, response, request.method != "HEAD");
}

/// Encola una respuesta; un cuerpo en streaming sale trozo a trozo.
fn send_response(app: &Arc<App>, sender: &QuicSender, stream_id: u64, response: Response, send_body: bool) {
    if !response.is_stream() || !send_body || !status_allows_body(response.status) {
        sender.queue_stream_data(stream_id, &build_response_frames(response, send_body), true);
        return;
    }
    let head = build_response_head(response.status, &response.headers);
    sender.queue_stream_data(stream_id, &encode_headers_frame(&head), false);
    let Body::Stream(chunks) = response.body else {
        return;
    };
    let sender = sender.clone();
    let logs = Arc::clone(&app.logs);
    let pump = move || {
        let mut completed = true;
        let result = catch_unwind(AssertUnwindSafe(|| {
            for chunk in chunks {
                if sender.is_closed() {
                    return false;
                }
                if !sender.wait_for_send_room(stream_id, MAX_PENDING_STREAM_BYTES, Some(STREAM_STALL_TIMEOUT)) {
                    logs.warning(
                        "http3",
                        &format!("streaming response on stream {stream_id} stalled; stopping"),
                    );
                    return false;
                }
                if !chunk.is_empty() {
                    sender.queue_stream_data(stream_id, &encode_frame(FRAME_DATA, &chunk), false);
                }
            }
            true
        }));
        match result {
            Ok(done) => completed = completed && done,
            Err(p) => {
                completed = false;
                logs.error(
                    "http3",
                    &format!(
                        "streaming response on stream {stream_id} failed: {}",
                        panic_message(&*p)
                    ),
                );
            }
        }
        if completed {
            sender.queue_stream_data(stream_id, &[], true);
        } else if !sender.is_closed() {
            // El par ve una respuesta incompleta, no un fin limpio.
            sender.reset_stream(stream_id, H3_INTERNAL_ERROR);
        }
    };
    if thread::Builder::new()
        .name(format!("http3-stream-{stream_id}"))
        .spawn(pump)
        .is_err()
    {
        app.logs.error("http3", "cannot spawn streaming thread");
    }
}

/// Ejecuta el handler de la ruta sobre el stream, como en HTTP/1.
fn run_websocket(app: &Arc<App>, transport: Http3WebSocketStream, request: Request, subprotocol: String) {
    let Some(route) = app.ws_routes.get(&request.path) else {
        transport.close();
        return;
    };
    let reader = Reader::new(Conn::H3(transport.clone()));
    let ws = WebSocket::open(
        reader,
        transport.peer_addr(),
        request.headers.clone(),
        subprotocol,
        route.options.clone(),
        None,
        None,
        app.metrics.clone(),
    );
    let mut ws = match ws {
        Ok(ws) => ws,
        Err(e) => {
            app.logs.warning("ws", &format!("HTTP/3 WebSocket setup failed: {e}"));
            transport.close();
            return;
        }
    };
    if let Some(m) = &app.metrics {
        m.ws_opened(&request.path);
    }
    let handler = Arc::clone(&route.handler);
    if let Err(p) = catch_unwind(AssertUnwindSafe(|| handler(&mut ws, &request))) {
        let msg = panic_message(&*p);
        app.logs.error("ws", &format!("handler error over HTTP/3: {msg}"));
        let _ = ws.close(1011, "Internal Error");
    }
    if let Some(m) = &app.metrics {
        m.ws_closed();
    }
    drop(ws);
    transport.close();
}

#[allow(dead_code)]
fn _assert_send() {
    fn is_send<T: Send + Sync>() {}
    is_send::<Http3Server>();
    is_send::<Http3WebSocketStream>();
    let _ = http3::H3_NO_ERROR;
}
