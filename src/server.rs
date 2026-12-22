//! Servidor HTTP/1.1 + WebSocket sobre `std::net::TcpListener`.
//!
//! Caracteristicas:
//! - pool de hilos acotado; con todo ocupado responde 503 + `Retry-After`;
//! - keep-alive con limite de peticiones y timeout entre peticiones;
//! - plazo por peticion (anti slowloris), limites de cabeceras y cuerpo;
//! - `Expect: 100-continue` despues de la evaluacion de seguridad;
//! - cierre "linger" para que el cliente reciba el error antes del RST;
//! - un WebSocket devuelve su hilo al pool y vive en un hilo propio,
//!   acotado por `max_ws_connections`;
//! - apagado ordenado con SIGINT/SIGTERM.

use std::io::{self, Read, Write};
use std::net::{Shutdown, SocketAddr, TcpListener, TcpStream, ToSocketAddrs};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::Arc;
use std::thread;
use std::time::{Duration, Instant};

use crate::app::App;
use crate::conn::Conn;
use crate::http::{Headers, Request, Response, HTTP_1_1};
use crate::http1::{
    connection_header_value, read_chunked_body, read_request_head, should_keep_alive, write_response, ReadError, Reader,
};
use crate::http2::{could_be_preface, serve_connection, H2Config, CONNECTION_PREFACE as HTTP2_PREFACE};
use crate::tls::TlsProvider;
use crate::workers::{panic_message, ThreadPool};
use crate::ws::{handshake_error, is_ws_request, websocket_origin_allowed, WebSocket};

/// Limites del servidor.
#[derive(Debug, Clone)]
pub struct ServerConfig {
    /// Hilos que atienden conexiones.
    pub max_connection_workers: usize,
    /// Conexiones aceptadas esperando hilo antes de responder 503.
    pub connection_queue: usize,
    pub max_request_header_bytes: usize,
    pub max_request_body_bytes: usize,
    pub request_read_timeout: Duration,
    pub keepalive_timeout: Duration,
    /// Peticiones por conexion (0 = sin limite, 1 = sin reutilizacion).
    pub max_keepalive_requests: usize,
    pub graceful_shutdown_timeout: Duration,
    pub max_ws_connections: usize,
    pub max_ws_frame_bytes: Option<usize>,
    pub max_ws_message_bytes: Option<usize>,
    pub overload_retry_after_seconds: u64,
    pub linger_timeout: Duration,
    pub write_timeout: Duration,
    /// HTTP/2 en claro con conocimiento previo (el cliente abre con el preface).
    pub enable_http2: bool,
    /// SETTINGS_MAX_CONCURRENT_STREAMS de cada conexion HTTP/2.
    pub max_concurrent_streams: u32,
    /// Hilos de handler HTTP/2 de todo el servidor.
    pub max_http2_handler_threads: usize,
    /// TLS 1.3 propio: con `Some` el puerto sirve HTTPS (y h2 por ALPN). Se
    /// consulta en cada conexion, asi un certificado rotado entra sin reinicio.
    pub tls: Option<Arc<dyn TlsProvider>>,
}

impl Default for ServerConfig {
    fn default() -> Self {
        ServerConfig {
            max_connection_workers: 64,
            connection_queue: 64,
            max_request_header_bytes: 64 * 1024,
            max_request_body_bytes: 2 * 1024 * 1024,
            request_read_timeout: Duration::from_secs(10),
            keepalive_timeout: Duration::from_secs(5),
            max_keepalive_requests: 100,
            graceful_shutdown_timeout: Duration::from_secs(10),
            max_ws_connections: 1024,
            max_ws_frame_bytes: None,
            max_ws_message_bytes: None,
            overload_retry_after_seconds: 1,
            linger_timeout: Duration::from_secs(2),
            write_timeout: Duration::from_secs(30),
            enable_http2: true,
            max_concurrent_streams: 100,
            max_http2_handler_threads: 64,
            tls: None,
        }
    }
}

/// Permite parar el servidor desde otro hilo.
#[derive(Clone)]
pub struct StopHandle {
    stop: Arc<AtomicBool>,
    addr: SocketAddr,
}

impl StopHandle {
    pub fn stop(&self) {
        if !self.stop.swap(true, Ordering::SeqCst) {
            // Despierta al `accept()` bloqueado con una conexion propia.
            let mut wake = self.addr;
            if wake.ip().is_unspecified() {
                wake.set_ip(if wake.is_ipv4() {
                    [127, 0, 0, 1].into()
                } else {
                    std::net::Ipv6Addr::LOCALHOST.into()
                });
            }
            let _ = TcpStream::connect_timeout(&wake, Duration::from_millis(500));
        }
    }

    pub fn is_stopped(&self) -> bool {
        self.stop.load(Ordering::SeqCst)
    }
}

/// Servidor ligado a un puerto.
pub struct Server {
    app: Arc<App>,
    listener: TcpListener,
    config: ServerConfig,
    stop: Arc<AtomicBool>,
    addr: SocketAddr,
}

// --------------------------------------------------------- senales

#[cfg(unix)]
mod signals {
    use std::sync::atomic::{AtomicBool, Ordering};

    pub static RECEIVED: AtomicBool = AtomicBool::new(false);

    // `signal(2)` de la libc del sistema (la misma que ya enlaza std): no es
    // una dependencia, es la interfaz del sistema operativo.
    extern "C" {
        fn signal(signum: i32, handler: usize) -> usize;
    }

    extern "C" fn on_signal(_signum: i32) {
        // Solo operaciones async-signal-safe: un store atomico.
        RECEIVED.store(true, Ordering::SeqCst);
    }

    pub fn install() {
        const SIGINT: i32 = 2;
        const SIGTERM: i32 = 15;
        unsafe {
            signal(SIGINT, on_signal as extern "C" fn(i32) as usize);
            signal(SIGTERM, on_signal as extern "C" fn(i32) as usize);
        }
    }

    pub fn received() -> bool {
        RECEIVED.load(Ordering::SeqCst)
    }
}

#[cfg(not(unix))]
mod signals {
    pub fn install() {}
    pub fn received() -> bool {
        false
    }
}

// ------------------------------------------------------- servidor

enum Outcome {
    KeepAlive,
    Close,
    Upgrade(Box<Request>),
}

impl Server {
    /// Liga el socket (usa el puerto 0 para que el sistema elija uno libre).
    /// Sin `config.tls` usa el de la app (`App::enable_tls`).
    pub fn bind(app: Arc<App>, addr: impl ToSocketAddrs, mut config: ServerConfig) -> io::Result<Server> {
        if config.tls.is_none() {
            config.tls = app.tls.clone();
        }
        let listener = TcpListener::bind(addr)?;
        let addr = listener.local_addr()?;
        Ok(Server {
            app,
            listener,
            config,
            stop: Arc::new(AtomicBool::new(false)),
            addr,
        })
    }

    pub fn local_addr(&self) -> SocketAddr {
        self.addr
    }

    pub fn stop_handle(&self) -> StopHandle {
        StopHandle {
            stop: Arc::clone(&self.stop),
            addr: self.addr,
        }
    }

    /// SIGINT (Ctrl+C) y SIGTERM paran el servidor de forma ordenada.
    pub fn install_signal_handlers(&self) {
        signals::install();
        let handle = self.stop_handle();
        thread::Builder::new()
            .name("wsbuilder-signals".into())
            .spawn(move || {
                while !handle.is_stopped() {
                    if signals::received() {
                        eprintln!("[shutdown] signal received, stopping server...");
                        handle.stop();
                        break;
                    }
                    thread::sleep(Duration::from_millis(100));
                }
            })
            .ok();
    }

    /// Acepta conexiones hasta que se pida parar.
    pub fn serve_forever(self) -> io::Result<()> {
        self.app.run_startup_hooks();
        self.app.logs.info(
            "server",
            &format!(
                "listening on {}://{}/",
                if self.config.tls.is_some() { "https" } else { "http" },
                self.addr
            ),
        );
        let cfg = Arc::new(self.config.clone());
        let mut pool = ThreadPool::new("wsbuilder-http", cfg.max_connection_workers, cfg.connection_queue);
        let ws_active = Arc::new(AtomicUsize::new(0));
        let h2_handlers = Arc::new(AtomicUsize::new(0));

        for conn in self.listener.incoming() {
            if self.stop.load(Ordering::SeqCst) {
                break;
            }
            let stream = match conn {
                Ok(s) => s,
                Err(e) => {
                    // Un fallo de accept (descriptores agotados...) no tumba el servidor.
                    self.app.logs.warning("accept", &format!("error: {e}"));
                    thread::sleep(Duration::from_millis(50));
                    continue;
                }
            };
            let peer = match stream.peer_addr() {
                Ok(p) => p,
                Err(_) => continue,
            };
            let app = Arc::clone(&self.app);
            let c = Arc::clone(&cfg);
            let ws = Arc::clone(&ws_active);
            let stop = Arc::clone(&self.stop);
            let h2 = Arc::clone(&h2_handlers);
            let refused = match stream.try_clone() {
                Ok(spare) => {
                    if pool
                        .try_execute(move || handle_conn(app, c, stream, peer, ws, stop, h2))
                        .is_err()
                    {
                        Some(spare)
                    } else {
                        None
                    }
                }
                Err(_) => None,
            };
            if let Some(stream) = refused {
                refuse_overloaded(
                    &self.app,
                    stream,
                    peer,
                    cfg.overload_retry_after_seconds,
                    cfg.tls.is_some(),
                );
            }
        }

        let remaining = pool.shutdown(self.config.graceful_shutdown_timeout);
        if remaining > 0 {
            self.app.logs.warning(
                "shutdown",
                &format!("{remaining} connection(s) still open after timeout"),
            );
        }
        self.app.close();
        self.app.logs.info("shutdown", "server stopped.");
        Ok(())
    }

    /// Arranca el servidor en un hilo de fondo (util en tests y en apps embebidas).
    pub fn spawn(self) -> (StopHandle, SocketAddr, thread::JoinHandle<io::Result<()>>) {
        let handle = self.stop_handle();
        let addr = self.addr;
        let join = thread::Builder::new()
            .name("wsbuilder-accept".into())
            .spawn(move || self.serve_forever())
            .expect("spawn server");
        (handle, addr, join)
    }
}

fn refuse_overloaded(app: &App, stream: TcpStream, peer: SocketAddr, retry_after: u64, tls: bool) {
    if let Some(m) = &app.metrics {
        m.error("server", "connection refused: no worker available");
    }
    app.logs.warning("server", &format!("over capacity, refusing {peer}"));
    if tls {
        // Un 503 en claro no lo entiende un cliente TLS: solo se cierra.
        let _ = stream.shutdown(Shutdown::Both);
        return;
    }
    let _ = stream.set_write_timeout(Some(Duration::from_millis(500)));
    let body = "Service Unavailable";
    let msg = format!(
        "HTTP/1.1 503 Service Unavailable\r\nContent-Type: text/plain; charset=utf-8\r\nRetry-After: {retry_after}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
        body.len()
    );
    let mut s = &stream;
    let _ = s.write_all(msg.as_bytes());
    let _ = stream.shutdown(Shutdown::Write);
}

fn handle_conn(
    app: Arc<App>,
    cfg: Arc<ServerConfig>,
    stream: TcpStream,
    peer: SocketAddr,
    ws_active: Arc<AtomicUsize>,
    stop: Arc<AtomicBool>,
    h2_handlers: Arc<AtomicUsize>,
) {
    if let Some(m) = &app.metrics {
        m.tcp_connection_open();
    }
    // Las respuestas se escriben enteras: Nagle solo anadiria latencia.
    let _ = stream.set_nodelay(true);
    let _ = stream.set_write_timeout(Some(cfg.write_timeout));
    let Some(conn) = establish(&app, &cfg, stream, peer) else {
        if let Some(m) = &app.metrics {
            m.tcp_connection_close();
        }
        return;
    };
    let mut reader = Reader::new(conn);
    if cfg.enable_http2 {
        let sniffed = sniff_http2(&mut reader, &cfg);
        if sniffed != Sniff::Http1 {
            if sniffed == Sniff::Http2 {
                serve_http2(&app, &cfg, reader, peer, h2_handlers);
            }
            if let Some(m) = &app.metrics {
                m.tcp_connection_close();
            }
            return;
        }
    }
    let mut served = 0usize;
    loop {
        if served > 0 {
            // Entre peticiones se espera menos: una conexion ociosa se cierra sin 408.
            let _ = reader.get_ref().set_read_timeout(Some(cfg.keepalive_timeout));
            reader.set_deadline(None);
            match reader.wait_for_data() {
                Ok(true) => {}
                _ => break,
            }
        }
        let _ = reader.get_ref().set_read_timeout(Some(cfg.request_read_timeout));
        reader.set_deadline(Some(Instant::now() + cfg.request_read_timeout));
        let outcome = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            serve_one(&app, &cfg, &mut reader, peer, &ws_active)
        }));
        match outcome {
            Ok(Outcome::KeepAlive) => {}
            Ok(Outcome::Close) => break,
            Ok(Outcome::Upgrade(boxed)) => {
                let request = *boxed;
                if let Some(m) = &app.metrics {
                    m.tcp_connection_close();
                }
                // El WebSocket deja libre el hilo del pool y sigue en uno propio.
                let app2 = Arc::clone(&app);
                let cfg2 = Arc::clone(&cfg);
                let ws2 = Arc::clone(&ws_active);
                let spawned = thread::Builder::new()
                    .name(format!("wsbuilder-ws-{peer}"))
                    .spawn(move || {
                        serve_websocket(&app2, &cfg2, reader, peer, request);
                        ws2.fetch_sub(1, Ordering::SeqCst);
                    });
                if spawned.is_err() {
                    ws_active.fetch_sub(1, Ordering::SeqCst);
                }
                return;
            }
            Err(p) => {
                app.logs
                    .error("http", &format!("connection error: {}", panic_message(&*p)));
                break;
            }
        }
        served += 1;
        if cfg.max_keepalive_requests > 0 && served >= cfg.max_keepalive_requests {
            break;
        }
        if stop.load(Ordering::SeqCst) {
            break;
        }
    }
    let _ = reader.get_ref().shutdown(Shutdown::Both);
    if let Some(m) = &app.metrics {
        m.tcp_connection_close();
    }
}

#[derive(PartialEq, Eq)]
enum Sniff {
    Http1,
    Http2,
    Closed,
}

/// Completa TLS si esta configurado; `None` si el handshake fallo.
fn establish(app: &App, cfg: &ServerConfig, stream: TcpStream, peer: SocketAddr) -> Option<Conn> {
    let Some(provider) = &cfg.tls else {
        return Some(Conn::Tcp(stream));
    };
    let config = match provider.server_config() {
        Ok(c) => c,
        Err(e) => {
            // Una rotacion fallida rechaza la conexion, no tumba el hilo.
            app.logs
                .warning("tls", &format!("could not resolve a context for {peer}: {e}"));
            if let Some(m) = &app.metrics {
                m.error("tls_context", &e);
            }
            return None;
        }
    };
    // El handshake tiene el mismo plazo que la primera peticion.
    let _ = stream.set_read_timeout(Some(cfg.request_read_timeout));
    match crate::tls::accept(stream, config) {
        Ok(tls) => Some(Conn::Tls(tls)),
        Err(e) => {
            app.logs.warning("tls", &format!("handshake error from {peer}: {e}"));
            if let Some(m) = &app.metrics {
                m.error("tls_handshake", &e.to_string());
            }
            None
        }
    }
}

/// En claro no hay negociacion: RFC 9113 3.3 hace que el cliente abra con el
/// preface. Mirarlo cuesta una lectura que el `Reader` conserva.
fn sniff_http2(reader: &mut Reader<Conn>, cfg: &ServerConfig) -> Sniff {
    let _ = reader.get_ref().set_read_timeout(Some(cfg.request_read_timeout));
    reader.set_deadline(Some(Instant::now() + cfg.request_read_timeout));
    let verdict = loop {
        let buffered = reader.buffered();
        if buffered.len() >= HTTP2_PREFACE.len() {
            break if buffered.starts_with(HTTP2_PREFACE) {
                Sniff::Http2
            } else {
                Sniff::Http1
            };
        }
        if !could_be_preface(buffered) {
            break Sniff::Http1;
        }
        match reader.fill_more() {
            Ok(n) if n > 0 => {}
            // Sin un solo byte no hay peticion que contestar: se cierra en silencio.
            _ if reader.buffered().is_empty() => break Sniff::Closed,
            _ => break Sniff::Http1,
        }
    };
    reader.set_deadline(None);
    verdict
}

fn serve_http2(app: &Arc<App>, cfg: &ServerConfig, reader: Reader<Conn>, peer: SocketAddr, handlers: Arc<AtomicUsize>) {
    let tls = reader.get_ref().tls_info();
    let writer = match reader.get_ref().try_clone() {
        Ok(w) => w,
        Err(_) => return,
    };
    // Entre marcos se espera lo mismo que a una peticion HTTP/1.
    let _ = reader.get_ref().set_read_timeout(Some(cfg.request_read_timeout));
    let config = H2Config {
        max_streams: cfg.max_concurrent_streams.max(1),
        max_body_bytes: Some(cfg.max_request_body_bytes),
        max_header_bytes: Some(cfg.max_request_header_bytes),
        max_handler_threads: cfg.max_http2_handler_threads.max(1),
    };
    let stream = reader.get_ref().try_clone().ok();
    if let Err(e) = serve_connection(reader, Box::new(writer), Arc::clone(app), config, peer, tls, handlers) {
        app.logs.warning("http2", &format!("connection error from {peer}: {e}"));
    }
    if let Some(s) = stream {
        let _ = s.shutdown(Shutdown::Both);
    }
}

/// Cierra la escritura y descarta lo que el cliente siga enviando, para que
/// el kernel no conteste con RST y destruya la respuesta de error.
fn linger_close(reader: &mut Reader<Conn>, cfg: &ServerConfig) {
    let stream = reader.get_mut();
    let _ = stream.shutdown(Shutdown::Write);
    let deadline = Instant::now() + cfg.linger_timeout;
    let budget = cfg.max_request_body_bytes + cfg.max_request_header_bytes;
    let mut drained = 0usize;
    let mut buf = [0u8; 65536];
    let s = stream;
    while drained <= budget {
        let left = deadline.saturating_duration_since(Instant::now());
        if left.is_zero() {
            return;
        }
        let _ = s.set_read_timeout(Some(left));
        match s.read(&mut buf) {
            Ok(0) | Err(_) => return,
            Ok(n) => drained += n,
        }
    }
}

fn send(
    reader: &Reader<Conn>,
    resp: &mut Response,
    send_body: bool,
    keep_alive: bool,
    version: &str,
) -> io::Result<crate::http1::WriteOutcome> {
    let mut w: &Conn = reader.get_ref();
    write_response(&mut w, resp, send_body, keep_alive, version)
}

fn early_error(reader: &mut Reader<Conn>, cfg: &ServerConfig, status: u16, message: &str, linger: bool) -> Outcome {
    let mut r = Response::text(message.to_string()).status(status);
    let _ = send(reader, &mut r, true, false, HTTP_1_1);
    if linger {
        linger_close(reader, cfg);
    }
    Outcome::Close
}

fn record(app: &App, request: &Request, status: u16, body_size: usize, started: Instant) {
    if let Some(m) = &app.metrics {
        m.http_response_sent(status, body_size, started.elapsed().as_secs_f64() * 1000.0);
    }
    if let Some(s) = &app.security {
        s.observe_response(request, status);
    }
}

fn serve_one(
    app: &App,
    cfg: &ServerConfig,
    reader: &mut Reader<Conn>,
    peer: SocketAddr,
    ws_active: &AtomicUsize,
) -> Outcome {
    let head = match read_request_head(reader, cfg.max_request_header_bytes) {
        Ok(Some(h)) => h,
        Ok(None) | Err(ReadError::Closed) | Err(ReadError::Io(_)) => return Outcome::Close,
        Err(ReadError::Timeout) => return early_error(reader, cfg, 408, "Request Timeout", true),
        Err(ReadError::Bad(status, msg)) => return early_error(reader, cfg, status, &msg, true),
    };
    let headers: Headers = head.headers;
    let te = headers
        .get("transfer-encoding")
        .map(|v| v.trim().to_string())
        .filter(|v| !v.is_empty());
    let cl = headers.get("content-length").map(str::to_string);
    let expect = headers
        .get("expect")
        .map(|v| v.trim().to_ascii_lowercase())
        .filter(|v| !v.is_empty());

    if te.is_some() && cl.is_some() {
        return early_error(
            reader,
            cfg,
            400,
            "Content-Length and Transfer-Encoding cannot be combined",
            false,
        );
    }
    let chunked = match &te {
        Some(te) => {
            let codings: Vec<String> = te
                .split(',')
                .map(|c| c.trim().to_ascii_lowercase())
                .filter(|c| !c.is_empty())
                .collect();
            if codings != ["chunked"] {
                return early_error(reader, cfg, 501, &format!("Unsupported Transfer-Encoding: {te}"), false);
            }
            true
        }
        None => false,
    };
    if let Some(e) = &expect {
        if e != "100-continue" {
            return early_error(reader, cfg, 417, "Expectation Failed", false);
        }
        if cl.is_none() && !chunked {
            return early_error(reader, cfg, 417, "100-continue requires Content-Length", false);
        }
    }

    let (path, query) = match head.target.split_once('?') {
        Some((p, q)) => (p.to_string(), q.to_string()),
        None => (head.target.clone(), String::new()),
    };
    let started = Instant::now();
    let mut request = Request::new(&head.method, "/");
    request.path = path;
    request.query = crate::http::parse_query_pairs(&query);
    request.query_string = query;
    request.headers = headers;
    request.client = peer;
    request.version = head.version.clone();
    request.tls_info = reader.get_ref().tls_info();
    request.tls = request.tls_info.is_some();

    // La seguridad se decide con las cabeceras, antes de 100 Continue y del cuerpo.
    let mut security_checked = false;
    if app.security.is_some() {
        security_checked = true;
        if let Some(mut denied) = app.security_response(&request) {
            if let Some(m) = &app.metrics {
                m.http_request_started(&request.method, &request.path, 0);
            }
            let out = send(reader, &mut denied, request.method != "HEAD", false, &request.version);
            record(
                app,
                &request,
                denied.status,
                out.map(|o| o.body_bytes).unwrap_or(0),
                started,
            );
            let pending_body = chunked || cl.as_deref().is_some_and(|v| !v.trim_start_matches('0').is_empty());
            if pending_body {
                linger_close(reader, cfg);
            }
            return Outcome::Close;
        }
    }

    let mut body = Vec::new();
    if chunked {
        if expect.is_some() && reader.get_ref().write_all(b"HTTP/1.1 100 Continue\r\n\r\n").is_err() {
            return Outcome::Close;
        }
        match read_chunked_body(reader, cfg.max_request_body_bytes) {
            Ok((b, t)) => {
                body = b;
                request.trailers = t;
            }
            Err(ReadError::Timeout) => return early_error(reader, cfg, 408, "Request Timeout", true),
            Err(ReadError::Bad(413, m)) => return early_error(reader, cfg, 413, &m, true),
            Err(ReadError::Bad(s, m)) => return early_error(reader, cfg, s, &m, false),
            Err(_) => return early_error(reader, cfg, 400, "Incomplete Request Body", false),
        }
    } else if let Some(cl) = &cl {
        if cl.is_empty() || !cl.bytes().all(|c| c.is_ascii_digit()) {
            return early_error(reader, cfg, 400, "Invalid Content-Length", false);
        }
        let significant = cl.trim_start_matches('0');
        if significant.len() > cfg.max_request_body_bytes.to_string().len() {
            return early_error(reader, cfg, 413, "Payload Too Large", true);
        }
        let n: usize = if significant.is_empty() {
            0
        } else {
            significant.parse().unwrap_or(usize::MAX)
        };
        if n > cfg.max_request_body_bytes {
            return early_error(reader, cfg, 413, "Payload Too Large", true);
        }
        if expect.is_some() && n > 0 && reader.get_ref().write_all(b"HTTP/1.1 100 Continue\r\n\r\n").is_err() {
            return Outcome::Close;
        }
        match reader.read_exact_vec(n) {
            Ok(b) => body = b,
            Err(ReadError::Timeout) => return early_error(reader, cfg, 408, "Request Timeout", true),
            Err(_) => return early_error(reader, cfg, 400, "Incomplete Request Body", false),
        }
    }
    request.body = body;
    // La peticion esta completa: lecturas posteriores (WebSocket) ya no usan el plazo.
    reader.set_deadline(None);
    if let Some(m) = &app.metrics {
        m.http_request_started(&request.method, &request.path, request.body.len());
    }

    if is_ws_request(&request.headers) {
        return upgrade(app, cfg, reader, request, started, ws_active);
    }

    let send_body = request.method != "HEAD";
    let mut response = app.dispatch(&mut request, security_checked);
    let keep_alive = should_keep_alive(&request.version, &request.headers, &response, true);
    if let Some(v) = connection_header_value(&request.version, keep_alive) {
        response.headers.set_default("Connection", v);
    }
    match send(reader, &mut response, send_body, keep_alive, &request.version) {
        Ok(out) => {
            record(app, &request, response.status, out.body_bytes, started);
            if out.keep_alive {
                Outcome::KeepAlive
            } else {
                Outcome::Close
            }
        }
        Err(_) => {
            // Una respuesta a medias no puede enmarcar la siguiente.
            if let Some(m) = &app.metrics {
                m.error("http_response", "response write failed");
                m.http_request_aborted();
            }
            Outcome::Close
        }
    }
}

fn upgrade(
    app: &App,
    cfg: &ServerConfig,
    reader: &mut Reader<Conn>,
    request: Request,
    started: Instant,
    ws_active: &AtomicUsize,
) -> Outcome {
    let refuse = |reader: &mut Reader<Conn>, mut resp: Response| {
        let send_body = request.method != "HEAD";
        let out = send(reader, &mut resp, send_body, false, HTTP_1_1);
        if let Some(m) = &app.metrics {
            m.error("ws_handshake", &resp.status.to_string());
        }
        record(
            app,
            &request,
            resp.status,
            out.map(|o| o.body_bytes).unwrap_or(0),
            started,
        );
        Outcome::Close
    };
    if request.method != "GET" || request.version != HTTP_1_1 {
        return refuse(
            reader,
            Response::text("WebSocket upgrade requires GET over HTTP/1.1")
                .status(405)
                .header("Allow", "GET"),
        );
    }
    let Some(route) = app.ws_routes.get(&request.path) else {
        return refuse(reader, Response::text("Not Found").status(404));
    };
    if let Some(err) = handshake_error(&request.headers) {
        return refuse(reader, err);
    }
    let allowed = route
        .options
        .allowed_origins
        .as_ref()
        .unwrap_or(&app.ws_allowed_origins);
    if !websocket_origin_allowed(&request.headers, allowed, route.options.check_origin.as_ref(), &request) {
        app.logs.warning(
            "ws",
            &format!(
                "refused cross-origin WebSocket from {}: {:?}",
                request.client,
                request.headers.get("origin").unwrap_or("")
            ),
        );
        return refuse(
            reader,
            Response::text("Forbidden: WebSocket origin not allowed").status(403),
        );
    }
    let reserved = crate::atomic::try_update(ws_active, |n| (n < cfg.max_ws_connections).then_some(n + 1)).is_ok();
    if !reserved {
        return refuse(
            reader,
            Response::text("Service Unavailable: too many WebSocket connections")
                .status(503)
                .header("Retry-After", &cfg.overload_retry_after_seconds.to_string()),
        );
    }
    record(app, &request, 101, 0, started);
    Outcome::Upgrade(Box::new(request))
}

fn serve_websocket(app: &App, cfg: &ServerConfig, reader: Reader<Conn>, peer: SocketAddr, request: Request) {
    let Some(route) = app.ws_routes.get(&request.path) else {
        return;
    };
    let ws = WebSocket::accept(
        reader,
        peer,
        request.headers.clone(),
        route.options.clone(),
        cfg.max_ws_frame_bytes,
        cfg.max_ws_message_bytes,
        app.metrics.clone(),
    );
    let mut ws = match ws {
        Ok(ws) => ws,
        Err(e) => {
            app.logs
                .warning("ws", &format!("handshake write failed for {peer}: {e}"));
            return;
        }
    };
    if let Some(m) = &app.metrics {
        m.ws_opened(&request.path);
    }
    let handler = Arc::clone(&route.handler);
    if let Err(p) = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| handler(&mut ws, &request))) {
        let msg = panic_message(&*p);
        app.logs.error("ws", &format!("handler error: {msg}"));
        if let Some(m) = &app.metrics {
            m.error("ws_handler", &msg);
        }
        let _ = ws.close(1011, "Internal Error");
    }
    if let Some(m) = &app.metrics {
        m.ws_closed();
    }
}
