//! Cliente HTTP/1.1 propio, con pool de conexiones keep-alive.
//!
//! Lo usan [`crate::rpc::RpcClient`] y el proxy inverso:
//!
//! * Las conexiones vivas se guardan en un pool compartido entre hilos
//!   (LIFO, con tope de inactivas y de antiguedad).
//! * Si una conexion reutilizada resulta cerrada por el servidor mientras
//!   estaba inactiva, la peticion se reintenta una vez en una conexion nueva
//!   (la peticion no llego al servidor).
//! * Las respuestas se delimitan por `Content-Length`, `chunked` o cierre,
//!   con limite de tamano y plazo total por peticion.
//! * `https://` usa el TLS 1.3 propio ([`crate::tls`]) con las raices del
//!   sistema; [`HttpClient::with_tls`] cambia raices, ALPN o certificado de
//!   cliente, y [`HttpClient::with_connector`] permite cualquier otro flujo.

use std::fmt;
use std::io::{self, Read, Write};
use std::net::{TcpStream, ToSocketAddrs};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use crate::http::{is_tchar, is_valid_header_value, Headers};
use crate::http1::{read_chunked_body, status_allows_body, ReadError, Reader};

/// Limite por defecto del cuerpo de una respuesta.
pub const DEFAULT_MAX_RESPONSE_BYTES: usize = 64 * 1024 * 1024;
/// Limite de la seccion de cabeceras de una respuesta.
pub const MAX_RESPONSE_HEADER_BYTES: usize = 64 * 1024;

/// Un flujo de bytes hacia el servidor: TCP o TLS.
pub trait ClientStream: Read + Write + Send {
    /// Aplica el plazo de lectura y escritura del socket subyacente.
    fn set_io_timeout(&mut self, timeout: Option<Duration>) -> io::Result<()>;
}

impl ClientStream for TcpStream {
    fn set_io_timeout(&mut self, timeout: Option<Duration>) -> io::Result<()> {
        self.set_read_timeout(timeout)?;
        self.set_write_timeout(timeout)
    }
}

impl ClientStream for crate::tls::TlsStream {
    fn set_io_timeout(&mut self, timeout: Option<Duration>) -> io::Result<()> {
        self.set_read_timeout(timeout)?;
        self.set_write_timeout(timeout)
    }
}

impl ClientStream for Box<dyn ClientStream> {
    fn set_io_timeout(&mut self, timeout: Option<Duration>) -> io::Result<()> {
        (**self).set_io_timeout(timeout)
    }
}

/// Abre un flujo hacia `(host, port)` en `timeout`; `server_name` es el
/// nombre a verificar en TLS.
pub type Connector = Arc<dyn Fn(&str, u16, &str, Duration) -> io::Result<Box<dyn ClientStream>> + Send + Sync>;

/// Conecta por TCP a la primera direccion de `(host, port)` que responda.
pub fn tcp_connect(host: &str, port: u16, timeout: Duration) -> io::Result<TcpStream> {
    let mut last = io::Error::new(io::ErrorKind::NotFound, "no address");
    for addr in (host, port).to_socket_addrs()? {
        match TcpStream::connect_timeout(&addr, timeout) {
            Ok(stream) => {
                let _ = stream.set_nodelay(true);
                return Ok(stream);
            }
            Err(e) => last = e,
        }
    }
    Err(last)
}

/// Conector TLS 1.3: TCP, handshake con `config` verificando `server_name`.
pub fn tls_connector(config: crate::tls::TlsClientConfig) -> Connector {
    Arc::new(move |host: &str, port: u16, server_name: &str, timeout: Duration| {
        let tcp = tcp_connect(host, port, timeout)?;
        // El handshake tambien respeta el plazo.
        tcp.set_read_timeout(Some(timeout))?;
        tcp.set_write_timeout(Some(timeout))?;
        let stream = crate::tls::connect(tcp, server_name, config.clone())?;
        Ok(Box::new(stream) as Box<dyn ClientStream>)
    })
}

/// Por que no se completo una peticion.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ClientError {
    /// URL o argumentos invalidos.
    Invalid(String),
    /// No se pudo conectar.
    Connect(String),
    /// Vencio el plazo.
    Timeout(String),
    /// La conexion se corto.
    ConnectionLost(String),
    /// El servidor respondio algo que no es HTTP/1.x valido.
    Protocol(String),
    /// La respuesta supera `max_response_bytes`.
    TooLarge,
    /// La cabecera llego pero el cuerpo no se completo a tiempo.
    BodyTimeout(String),
    /// La cabecera llego pero la conexion se corto antes del final del cuerpo.
    Incomplete(String),
    /// El cliente ya se cerro.
    Closed,
}

impl fmt::Display for ClientError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            ClientError::Invalid(m) => write!(f, "invalid request: {m}"),
            ClientError::Connect(m) => write!(f, "cannot connect: {m}"),
            ClientError::Timeout(m) => write!(f, "{m}"),
            ClientError::ConnectionLost(m) => write!(f, "connection lost: {m}"),
            ClientError::Protocol(m) => write!(f, "broken response: {m}"),
            ClientError::TooLarge => f.write_str("response exceeds max_response_bytes"),
            ClientError::BodyTimeout(m) => write!(f, "{m}"),
            ClientError::Incomplete(m) => write!(f, "incomplete response: {m}"),
            ClientError::Closed => f.write_str("client is closed"),
        }
    }
}

impl std::error::Error for ClientError {}

/// URL `scheme://host[:port][/prefix]` ya separada.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Url {
    pub scheme: String,
    pub host: String,
    pub port: u16,
    /// Ruta (y query) tras el host, sin barra final; vacia si no hay.
    pub path: String,
}

impl Url {
    /// Separa una URL `http://` o `https://`.
    pub fn parse(text: &str) -> Result<Url, ClientError> {
        let bad = |m: &str| Err(ClientError::Invalid(m.to_string()));
        let Some((scheme, rest)) = text.split_once("://") else {
            return bad("base_url must start with http:// or https://");
        };
        let scheme = scheme.to_ascii_lowercase();
        if scheme != "http" && scheme != "https" {
            return bad("base_url must start with http:// or https://");
        }
        let (authority, path) = match rest.find(['/', '?']) {
            Some(i) => (&rest[..i], &rest[i..]),
            None => (rest, ""),
        };
        if authority.contains('@') {
            return bad("credentials in the URL are not supported");
        }
        let default_port = if scheme == "https" { 443 } else { 80 };
        let (host, port) = if let Some(stripped) = authority.strip_prefix('[') {
            let Some((host, tail)) = stripped.split_once(']') else {
                return bad("unterminated IPv6 address");
            };
            let port = match tail.strip_prefix(':') {
                Some(p) => p.parse().map_err(|_| ClientError::Invalid("invalid port".into()))?,
                None if tail.is_empty() => default_port,
                None => return bad("invalid authority"),
            };
            (host.to_string(), port)
        } else {
            match authority.rsplit_once(':') {
                Some((h, p)) => (
                    h.to_string(),
                    p.parse().map_err(|_| ClientError::Invalid("invalid port".into()))?,
                ),
                None => (authority.to_string(), default_port),
            }
        };
        if host.is_empty() {
            return bad("base_url needs a host");
        }
        if host.bytes().any(|c| c <= b' ' || c == 0x7F) || path.bytes().any(|c| c <= b' ' || c == 0x7F) {
            return bad("the URL contains spaces or control characters");
        }
        Ok(Url {
            scheme,
            host: host.to_ascii_lowercase(),
            port,
            path: path.trim_end_matches('/').to_string(),
        })
    }

    /// Valor de la cabecera `Host`.
    pub fn host_header(&self) -> String {
        let default = if self.scheme == "https" { 443 } else { 80 };
        let host = if self.host.contains(':') {
            format!("[{}]", self.host)
        } else {
            self.host.clone()
        };
        if self.port == default {
            host
        } else {
            format!("{host}:{}", self.port)
        }
    }
}

/// Una respuesta completa.
#[derive(Debug, Clone)]
pub struct ClientResponse {
    pub status: u16,
    pub reason: String,
    /// `HTTP/1.1` o `HTTP/1.0`.
    pub version: String,
    pub headers: Headers,
    pub body: Vec<u8>,
}

impl ClientResponse {
    /// Cuerpo como texto (UTF-8 con reemplazo).
    pub fn text(&self) -> String {
        String::from_utf8_lossy(&self.body).into_owned()
    }
}

struct Conn {
    reader: Reader<Box<dyn ClientStream>>,
    idle_since: Instant,
}

/// Cliente HTTP/1.1 hacia un origen (`scheme://host:port`).
pub struct HttpClient {
    url: Url,
    server_name: String,
    connector: Option<Connector>,
    idle: Mutex<Vec<Conn>>,
    closed: AtomicBool,
    /// Conexiones inactivas que se conservan.
    pub max_idle: usize,
    /// Antiguedad maxima de una conexion inactiva antes de descartarla.
    pub idle_timeout: Duration,
    pub max_response_bytes: usize,
    pub user_agent: String,
}

impl HttpClient {
    /// Cliente para `base_url` (`http://host:port` o `https://host:port`).
    pub fn new(base_url: &str) -> Result<HttpClient, ClientError> {
        let url = Url::parse(base_url)?;
        Ok(HttpClient {
            server_name: url.host.clone(),
            url,
            connector: None,
            idle: Mutex::new(Vec::new()),
            closed: AtomicBool::new(false),
            max_idle: 16,
            idle_timeout: Duration::from_secs(30),
            max_response_bytes: DEFAULT_MAX_RESPONSE_BYTES,
            user_agent: format!("wsbuilder/{}", crate::VERSION),
        })
    }

    /// Usa `connector` para abrir cada conexion (TLS, tuneles, pruebas).
    pub fn with_connector(mut self, connector: Connector) -> HttpClient {
        self.connector = Some(connector);
        self
    }

    /// `https://` con esta configuracion TLS (raices propias, mTLS, ALPN).
    pub fn with_tls(self, config: crate::tls::TlsClientConfig) -> HttpClient {
        self.with_connector(tls_connector(config))
    }

    /// Nombre a verificar en TLS cuando difiere del host.
    pub fn with_server_name(mut self, name: &str) -> HttpClient {
        self.server_name = name.to_string();
        self
    }

    pub fn url(&self) -> &Url {
        &self.url
    }

    /// Conexiones inactivas en el pool.
    pub fn idle_connections(&self) -> usize {
        self.idle.lock().unwrap_or_else(|e| e.into_inner()).len()
    }

    fn connect(&self, timeout: Duration) -> Result<Box<dyn ClientStream>, ClientError> {
        if let Some(connector) = &self.connector {
            return connector(&self.url.host, self.url.port, &self.server_name, timeout)
                .map_err(|e| connect_error(&self.url, e));
        }
        if self.url.scheme == "https" {
            static DEFAULT_TLS: std::sync::OnceLock<Connector> = std::sync::OnceLock::new();
            let connector = DEFAULT_TLS.get_or_init(|| tls_connector(crate::tls::TlsClientConfig::default()));
            return connector(&self.url.host, self.url.port, &self.server_name, timeout)
                .map_err(|e| connect_error(&self.url, e));
        }
        match tcp_connect(&self.url.host, self.url.port, timeout) {
            Ok(stream) => Ok(Box::new(stream)),
            Err(e) => Err(connect_error(&self.url, e)),
        }
    }

    fn checkout(&self) -> Option<Conn> {
        let mut idle = self.idle.lock().unwrap_or_else(|e| e.into_inner());
        while let Some(conn) = idle.pop() {
            if conn.idle_since.elapsed() < self.idle_timeout {
                return Some(conn);
            }
        }
        None
    }

    fn checkin(&self, mut conn: Conn) {
        if self.closed.load(Ordering::SeqCst) || !conn.reader.buffered().is_empty() {
            return;
        }
        conn.idle_since = Instant::now();
        let mut idle = self.idle.lock().unwrap_or_else(|e| e.into_inner());
        if idle.len() < self.max_idle {
            idle.push(conn);
        }
    }

    /// Envia una peticion y lee la respuesta completa.
    ///
    /// `target` es la ruta con query (`/users?id=1`); se le antepone la ruta
    /// de la URL base. `Host`, `User-Agent` y `Content-Length` se agregan si
    /// faltan.
    pub fn request(
        &self,
        method: &str,
        target: &str,
        headers: &Headers,
        body: &[u8],
        timeout: Duration,
    ) -> Result<ClientResponse, ClientError> {
        if self.closed.load(Ordering::SeqCst) {
            return Err(ClientError::Closed);
        }
        let head = self.build_head(method, target, headers, body)?;
        let deadline = Instant::now() + timeout;
        for attempt in 1..=2 {
            // El reintento usa siempre una conexion nueva: las demas del pool
            // pueden estar igual de muertas (por ejemplo, si el upstream se reinicio).
            let pooled = if attempt == 1 { self.checkout() } else { None };
            let (mut conn, reused) = match pooled {
                Some(conn) => (conn, true),
                None => {
                    let left = deadline.saturating_duration_since(Instant::now());
                    if left.is_zero() {
                        return Err(self.timeout_error(method, target, timeout));
                    }
                    let stream = self.connect(left)?;
                    (
                        Conn {
                            reader: Reader::new(stream),
                            idle_since: Instant::now(),
                        },
                        false,
                    )
                }
            };
            match exchange(&mut conn, method, &head, body, deadline, self.max_response_bytes) {
                Ok((response, keep)) => {
                    if keep {
                        self.checkin(conn);
                    }
                    return Ok(response);
                }
                Err(Failure::Stale(e)) => {
                    // Una conexion reutilizada que el servidor cerro mientras
                    // estaba inactiva falla antes de que la peticion llegue:
                    // un intento nuevo es seguro.
                    if reused && attempt == 1 {
                        continue;
                    }
                    return Err(ClientError::ConnectionLost(e));
                }
                Err(Failure::Timeout) => return Err(self.timeout_error(method, target, timeout)),
                Err(Failure::Error(e)) => return Err(e),
            }
        }
        Err(ClientError::ConnectionLost("unreachable".into()))
    }

    fn timeout_error(&self, method: &str, target: &str, timeout: Duration) -> ClientError {
        ClientError::Timeout(format!(
            "{method} {target} timed out after {:.3}s",
            timeout.as_secs_f64()
        ))
    }

    /// `GET` sin cabeceras extra.
    pub fn get(&self, target: &str, timeout: Duration) -> Result<ClientResponse, ClientError> {
        self.request("GET", target, &Headers::new(), b"", timeout)
    }

    /// `POST` con un cuerpo y su `Content-Type`.
    pub fn post(
        &self,
        target: &str,
        content_type: &str,
        body: &[u8],
        timeout: Duration,
    ) -> Result<ClientResponse, ClientError> {
        let mut headers = Headers::new();
        headers.set("Content-Type", content_type);
        self.request("POST", target, &headers, body, timeout)
    }

    fn build_head(&self, method: &str, target: &str, headers: &Headers, body: &[u8]) -> Result<Vec<u8>, ClientError> {
        if method.is_empty() || !method.bytes().all(is_tchar) {
            return Err(ClientError::Invalid(format!("invalid method {method:?}")));
        }
        let mut path = String::from(&self.url.path);
        if !target.starts_with('/') && target != "*" {
            path.push('/');
        }
        path.push_str(target);
        if path.bytes().any(|c| c <= b' ' || c == 0x7F) {
            return Err(ClientError::Invalid(
                "the target contains spaces or control characters".into(),
            ));
        }
        let mut out = format!("{method} {path} HTTP/1.1\r\n");
        if !headers.contains("host") {
            out.push_str(&format!("Host: {}\r\n", self.url.host_header()));
        }
        if !headers.contains("user-agent") {
            out.push_str(&format!("User-Agent: {}\r\n", self.user_agent));
        }
        for (name, value) in headers.iter() {
            if name.is_empty() || !name.bytes().all(is_tchar) || !is_valid_header_value(value) {
                return Err(ClientError::Invalid(format!("invalid header {name:?}")));
            }
            let lower = name.to_ascii_lowercase();
            if lower == "content-length" || lower == "transfer-encoding" {
                continue;
            }
            out.push_str(&format!("{name}: {value}\r\n"));
        }
        if !body.is_empty() || matches!(method, "POST" | "PUT" | "PATCH") {
            out.push_str(&format!("Content-Length: {}\r\n", body.len()));
        }
        out.push_str("\r\n");
        Ok(out.into_bytes())
    }

    /// Cierra el cliente y sus conexiones inactivas.
    pub fn close(&self) {
        self.closed.store(true, Ordering::SeqCst);
        self.idle.lock().unwrap_or_else(|e| e.into_inner()).clear();
    }
}

impl Drop for HttpClient {
    fn drop(&mut self) {
        self.close();
    }
}

fn connect_error(url: &Url, e: io::Error) -> ClientError {
    if matches!(e.kind(), io::ErrorKind::TimedOut | io::ErrorKind::WouldBlock) {
        ClientError::Timeout(format!("connecting to {}:{} timed out", url.host, url.port))
    } else {
        ClientError::Connect(format!("{}:{}: {e}", url.host, url.port))
    }
}

enum Failure {
    /// La conexion estaba muerta antes de recibir un solo byte.
    Stale(String),
    Timeout,
    Error(ClientError),
}

fn read_failure(e: ReadError, got_bytes: bool) -> Failure {
    match e {
        ReadError::Timeout => Failure::Timeout,
        ReadError::Closed if !got_bytes => Failure::Stale("the server closed the connection".into()),
        ReadError::Closed => Failure::Error(ClientError::ConnectionLost("the response was cut short".into())),
        ReadError::Io(e) if !got_bytes => Failure::Stale(e.to_string()),
        ReadError::Io(e) => Failure::Error(ClientError::ConnectionLost(e.to_string())),
        ReadError::Bad(413, _) => Failure::Error(ClientError::TooLarge),
        ReadError::Bad(_, m) => Failure::Error(ClientError::Protocol(m)),
    }
}

/// Escribe la peticion y lee una respuesta; devuelve si la conexion sigue
/// sirviendo para otra peticion.
fn exchange(
    conn: &mut Conn,
    method: &str,
    head: &[u8],
    body: &[u8],
    deadline: Instant,
    max_body: usize,
) -> Result<(ClientResponse, bool), Failure> {
    let left = deadline.saturating_duration_since(Instant::now());
    if left.is_zero() {
        return Err(Failure::Timeout);
    }
    let stream = conn.reader.get_mut();
    stream
        .set_io_timeout(Some(left))
        .map_err(|e| Failure::Stale(e.to_string()))?;
    let write = |stream: &mut Box<dyn ClientStream>| -> io::Result<()> {
        if body.len() <= 64 * 1024 {
            let mut all = Vec::with_capacity(head.len() + body.len());
            all.extend_from_slice(head);
            all.extend_from_slice(body);
            stream.write_all(&all)?;
        } else {
            stream.write_all(head)?;
            stream.write_all(body)?;
        }
        stream.flush()
    };
    if let Err(e) = write(stream) {
        return Err(match e.kind() {
            io::ErrorKind::TimedOut | io::ErrorKind::WouldBlock => Failure::Timeout,
            _ => Failure::Stale(e.to_string()),
        });
    }
    conn.reader.set_deadline(Some(deadline));
    let result = read_response(&mut conn.reader, method, max_body);
    conn.reader.set_deadline(None);
    result
}

/// Linea de estado y cabeceras de una respuesta.
struct Head {
    status: u16,
    reason: String,
    version: String,
    headers: Headers,
}

impl Head {
    fn close_requested(&self) -> bool {
        self.headers.has_token("connection", "close")
            || (self.version == "HTTP/1.0" && !self.headers.has_token("connection", "keep-alive"))
    }

    fn has_body(&self, method: &str) -> bool {
        method != "HEAD" && status_allows_body(self.status)
    }
}

/// Lee la cabecera de la respuesta final (salta las 1xx provisionales).
fn read_head<R: Read>(reader: &mut Reader<R>) -> Result<Head, Failure> {
    let mut got_bytes = false;
    loop {
        let line = reader.read_line(8192).map_err(|e| read_failure(e, got_bytes))?;
        got_bytes = true;
        let line = String::from_utf8(line).map_err(|_| proto("status line is not ASCII"))?;
        let mut parts = line.splitn(3, ' ');
        let version = parts.next().unwrap_or("").to_string();
        let code = parts.next().unwrap_or("");
        let reason = parts.next().unwrap_or("").to_string();
        if version != "HTTP/1.1" && version != "HTTP/1.0" {
            return Err(proto(&format!("unexpected status line {line:?}")));
        }
        if code.len() != 3 || !code.bytes().all(|c| c.is_ascii_digit()) {
            return Err(proto(&format!("invalid status code {code:?}")));
        }
        let status: u16 = code.parse().unwrap_or(0);
        let mut headers = Headers::new();
        let mut header_bytes = 0usize;
        loop {
            let raw = reader.read_line(8192).map_err(|e| read_failure(e, true))?;
            if raw.is_empty() {
                break;
            }
            header_bytes += raw.len() + 2;
            if header_bytes > MAX_RESPONSE_HEADER_BYTES {
                return Err(proto("response headers too large"));
            }
            let text = String::from_utf8_lossy(&raw).into_owned();
            let Some((name, value)) = text.split_once(':') else {
                return Err(proto("malformed header line"));
            };
            if name.is_empty() || !name.bytes().all(is_tchar) {
                return Err(proto("invalid header name"));
            }
            headers.append(name, value.trim());
        }
        // Las respuestas 1xx (100 Continue, 103 Early Hints) son provisionales.
        if (100..200).contains(&status) && status != 101 {
            continue;
        }
        return Ok(Head {
            status,
            reason,
            version,
            headers,
        });
    }
}

/// Lee el cuerpo entero; devuelve si estaba delimitado (la conexion sirve).
fn read_body<R: Read>(
    reader: &mut Reader<R>,
    method: &str,
    head: &mut Head,
    max_body: usize,
) -> Result<(Vec<u8>, bool), Failure> {
    if !head.has_body(method) {
        return Ok((Vec::new(), true));
    }
    if head.headers.has_token("transfer-encoding", "chunked") {
        let (body, trailers) = read_chunked_body(reader, max_body).map_err(|e| read_failure(e, true))?;
        for (k, v) in trailers.iter() {
            head.headers.append(k, v);
        }
        return Ok((body, true));
    }
    if let Some(length) = content_length(&head.headers)? {
        if length > max_body as u64 {
            return Err(Failure::Error(ClientError::TooLarge));
        }
        let body = reader
            .read_exact_vec(length as usize)
            .map_err(|e| read_failure(e, true))?;
        return Ok((body, true));
    }
    // Sin delimitador: el cuerpo termina cuando el servidor cierra.
    let mut body = Vec::new();
    loop {
        let available = reader.buffered().len();
        if available > 0 {
            if body.len() + available > max_body {
                return Err(Failure::Error(ClientError::TooLarge));
            }
            body.extend_from_slice(reader.buffered());
            reader.consume(available);
        }
        match reader.fill_more() {
            Ok(0) => break,
            Ok(_) => {}
            Err(e) => return Err(read_failure(e, true)),
        }
    }
    Ok((body, false))
}

fn read_response<R: Read>(
    reader: &mut Reader<R>,
    method: &str,
    max_body: usize,
) -> Result<(ClientResponse, bool), Failure> {
    let mut head = read_head(reader)?;
    let (body, delimited) = read_body(reader, method, &mut head, max_body)?;
    let keep = delimited && !head.close_requested() && head.status != 101;
    Ok((
        ClientResponse {
            status: head.status,
            reason: head.reason,
            version: head.version,
            headers: head.headers,
            body,
        },
        keep,
    ))
}

// ------------------------------------------------------------ streaming

/// Plazos de [`HttpClient::send`].
#[derive(Clone, Debug)]
pub struct SendOptions {
    /// Plazo de cada operacion de red: conectar, escribir, recibir la
    /// cabecera y cada lectura de un cuerpo en streaming.
    pub io_timeout: Duration,
    /// Plazo total para leer un cuerpo con buffer.
    pub body_timeout: Duration,
    /// Retransmite en vez de bufferizar los cuerpos sin longitud, `chunked`
    /// o `text/event-stream` (como `_should_stream_upstream` de ProxyI).
    pub stream_unbounded: bool,
    /// Limite de un cuerpo con buffer.
    pub max_body: usize,
    /// Con `stream_unbounded`, retransmite también los cuerpos con
    /// `Content-Length` (descargas de ficheros grandes).
    pub stream_all: bool,
}

impl Default for SendOptions {
    fn default() -> Self {
        SendOptions {
            io_timeout: Duration::from_secs(5),
            body_timeout: Duration::from_secs(30),
            stream_unbounded: true,
            max_body: DEFAULT_MAX_RESPONSE_BYTES,
            stream_all: false,
        }
    }
}

/// Cuerpo de una respuesta de [`HttpClient::send`].
pub enum ResponseBody {
    Full(Vec<u8>),
    /// Partes del cuerpo segun llegan (ya sin el framing `chunked`).
    Stream(crate::http::ChunkStream),
}

/// Respuesta de [`HttpClient::send`].
pub struct StreamedResponse {
    pub status: u16,
    pub reason: String,
    pub version: String,
    pub headers: Headers,
    pub body: ResponseBody,
}

impl StreamedResponse {
    pub fn is_stream(&self) -> bool {
        matches!(self.body, ResponseBody::Stream(_))
    }
}

enum StreamKind {
    /// Bytes que faltan del trozo actual (0 = leer la siguiente cabecera).
    Chunked(usize),
    Length(u64),
    UntilClose,
}

struct BodyStream {
    reader: Reader<Box<dyn ClientStream>>,
    kind: StreamKind,
    done: bool,
}

const STREAM_READ_CHUNK: usize = 64 * 1024;

impl BodyStream {
    fn read_some(&mut self, limit: usize) -> Option<Vec<u8>> {
        let mut buf = vec![0u8; limit.clamp(1, STREAM_READ_CHUNK)];
        loop {
            match self.reader.read(&mut buf) {
                Ok(0) => return None,
                Ok(n) => {
                    buf.truncate(n);
                    return Some(buf);
                }
                Err(e) if e.kind() == io::ErrorKind::Interrupted => continue,
                Err(_) => return None,
            }
        }
    }

    fn next_chunk(&mut self) -> Option<Vec<u8>> {
        match self.kind {
            StreamKind::UntilClose => self.read_some(STREAM_READ_CHUNK),
            StreamKind::Length(0) => None,
            StreamKind::Length(left) => {
                let data = self.read_some(left.min(STREAM_READ_CHUNK as u64) as usize)?;
                self.kind = StreamKind::Length(left - data.len() as u64);
                Some(data)
            }
            StreamKind::Chunked(0) => {
                let line = self.reader.read_line(4096).ok()?;
                let line = String::from_utf8_lossy(&line).into_owned();
                let size_text = line.split(';').next().unwrap_or("").trim();
                if size_text.is_empty() || size_text.len() > 16 {
                    return None;
                }
                let size = usize::from_str_radix(size_text, 16).ok()?;
                if size == 0 {
                    // Trailers hasta la linea vacia.
                    while !self.reader.read_line(8192).ok()?.is_empty() {}
                    return None;
                }
                self.kind = StreamKind::Chunked(size);
                self.next_chunk()
            }
            StreamKind::Chunked(left) => {
                let data = self.read_some(left)?;
                let left = left - data.len();
                if left == 0 && self.reader.read_exact_vec(2).ok()? != b"\r\n" {
                    return None;
                }
                self.kind = StreamKind::Chunked(left);
                Some(data)
            }
        }
    }
}

impl Iterator for BodyStream {
    type Item = Vec<u8>;

    fn next(&mut self) -> Option<Vec<u8>> {
        if self.done {
            return None;
        }
        let chunk = self.next_chunk();
        if chunk.is_none() {
            self.done = true;
        }
        chunk
    }
}

fn should_stream(head: &Head) -> bool {
    let content_type = head.headers.get_or_empty("content-type").to_ascii_lowercase();
    content_type.contains("text/event-stream")
        || head.headers.has_token("transfer-encoding", "chunked")
        || !head.headers.contains("content-length")
}

impl HttpClient {
    /// Envia una peticion con plazos por operacion y, si
    /// `stream_unbounded`, devuelve los cuerpos sin longitud, `chunked` o
    /// SSE como un stream que se lee segun llega (la conexion no vuelve al
    /// pool). Es el modo del proxy inverso.
    pub fn send(
        &self,
        method: &str,
        target: &str,
        headers: &Headers,
        body: &[u8],
        options: &SendOptions,
    ) -> Result<StreamedResponse, ClientError> {
        if self.closed.load(Ordering::SeqCst) {
            return Err(ClientError::Closed);
        }
        let request_head = self.build_head(method, target, headers, body)?;
        let timeout_error = || self.timeout_error(method, target, options.io_timeout);
        for attempt in 1..=2 {
            let head_deadline = Instant::now() + options.io_timeout;
            // El reintento usa siempre una conexion nueva: las demas del pool
            // pueden estar igual de muertas (por ejemplo, si el upstream se reinicio).
            let pooled = if attempt == 1 { self.checkout() } else { None };
            let (mut conn, reused) = match pooled {
                Some(conn) => (conn, true),
                None => (
                    Conn {
                        reader: Reader::new(self.connect(options.io_timeout)?),
                        idle_since: Instant::now(),
                    },
                    false,
                ),
            };
            let stream = conn.reader.get_mut();
            let write = stream.set_io_timeout(Some(options.io_timeout)).and_then(|_| {
                let mut all = Vec::with_capacity(request_head.len() + body.len());
                all.extend_from_slice(&request_head);
                all.extend_from_slice(body);
                stream.write_all(&all)?;
                stream.flush()
            });
            let head = match write {
                Ok(()) => {
                    conn.reader.set_deadline(Some(head_deadline));
                    read_head(&mut conn.reader)
                }
                Err(e) if matches!(e.kind(), io::ErrorKind::TimedOut | io::ErrorKind::WouldBlock) => {
                    Err(Failure::Timeout)
                }
                Err(e) => Err(Failure::Stale(e.to_string())),
            };
            let mut head = match head {
                Ok(head) => head,
                Err(Failure::Stale(_)) if reused && attempt == 1 => continue,
                Err(Failure::Stale(e)) => return Err(ClientError::ConnectionLost(e)),
                Err(Failure::Timeout) => return Err(timeout_error()),
                Err(Failure::Error(e)) => return Err(e),
            };
            if options.stream_unbounded && head.has_body(method) && (options.stream_all || should_stream(&head)) {
                conn.reader.set_deadline(None);
                let kind = if head.headers.has_token("transfer-encoding", "chunked") {
                    StreamKind::Chunked(0)
                } else if let Some(length) = content_length(&head.headers).map_err(|f| match f {
                    Failure::Error(e) => e,
                    _ => ClientError::Protocol("invalid Content-Length".into()),
                })? {
                    StreamKind::Length(length)
                } else {
                    StreamKind::UntilClose
                };
                let stream = BodyStream {
                    reader: conn.reader,
                    kind,
                    done: false,
                };
                return Ok(StreamedResponse {
                    status: head.status,
                    reason: head.reason,
                    version: head.version,
                    headers: head.headers,
                    body: ResponseBody::Stream(Box::new(stream)),
                });
            }
            conn.reader.set_deadline(Some(Instant::now() + options.body_timeout));
            let (data, delimited) = match read_body(&mut conn.reader, method, &mut head, options.max_body) {
                Ok(result) => result,
                Err(Failure::Timeout) => {
                    return Err(ClientError::BodyTimeout("response body deadline exceeded".into()))
                }
                Err(Failure::Stale(e)) | Err(Failure::Error(ClientError::ConnectionLost(e))) => {
                    return Err(ClientError::Incomplete(e))
                }
                Err(Failure::Error(e)) => return Err(e),
            };
            conn.reader.set_deadline(None);
            if delimited && !head.close_requested() && head.status != 101 {
                self.checkin(conn);
            }
            return Ok(StreamedResponse {
                status: head.status,
                reason: head.reason,
                version: head.version,
                headers: head.headers,
                body: ResponseBody::Full(data),
            });
        }
        Err(ClientError::ConnectionLost("unreachable".into()))
    }
}

fn proto(message: &str) -> Failure {
    Failure::Error(ClientError::Protocol(message.to_string()))
}

fn content_length(headers: &Headers) -> Result<Option<u64>, Failure> {
    let values = headers.get_all("content-length");
    let mut found: Option<u64> = None;
    for value in values {
        for piece in value.split(',') {
            let piece = piece.trim();
            if piece.is_empty() || piece.len() > 19 || !piece.bytes().all(|c| c.is_ascii_digit()) {
                return Err(proto("invalid Content-Length"));
            }
            let n: u64 = piece.parse().map_err(|_| proto("invalid Content-Length"))?;
            if found.is_some_and(|f| f != n) {
                return Err(proto("conflicting Content-Length values"));
            }
            found = Some(n);
        }
    }
    Ok(found)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::net::TcpListener;
    use std::thread;

    #[test]
    fn parses_urls() {
        let u = Url::parse("http://Example.com:8080/api/").unwrap();
        assert_eq!(
            (u.host.as_str(), u.port, u.path.as_str()),
            ("example.com", 8080, "/api")
        );
        assert_eq!(u.host_header(), "example.com:8080");
        let u = Url::parse("https://[::1]/").unwrap();
        assert_eq!((u.host.as_str(), u.port), ("::1", 443));
        assert_eq!(u.host_header(), "[::1]");
        assert!(Url::parse("ftp://x").is_err());
        assert!(Url::parse("http://").is_err());
        assert!(Url::parse("http://a b").is_err());
        assert!(Url::parse("http://u:p@host").is_err());
    }

    fn serve(responses: Vec<&'static [u8]>, close_after: bool) -> (String, thread::JoinHandle<Vec<String>>) {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let handle = thread::spawn(move || {
            let (mut stream, _) = listener.accept().unwrap();
            let mut seen = Vec::new();
            let mut reader = Reader::new(stream.try_clone().unwrap());
            for response in responses {
                let mut head = String::new();
                loop {
                    let line = reader.read_line(8192).unwrap();
                    if line.is_empty() {
                        break;
                    }
                    head.push_str(&String::from_utf8_lossy(&line));
                    head.push('\n');
                }
                if let Some(len) = head
                    .lines()
                    .find_map(|l| l.strip_prefix("Content-Length: "))
                    .map(|v| v.parse::<usize>().unwrap())
                {
                    head.push_str(&String::from_utf8_lossy(&reader.read_exact_vec(len).unwrap()));
                }
                seen.push(head);
                stream.write_all(response).unwrap();
            }
            if !close_after {
                // Mantiene la conexion abierta para provocar el plazo.
                thread::sleep(Duration::from_secs(1));
            }
            drop(stream);
            seen
        });
        (format!("http://{addr}"), handle)
    }

    #[test]
    fn keep_alive_chunked_and_until_close() {
        let (base, server) = serve(
            vec![
                b"HTTP/1.1 100 Continue\r\n\r\nHTTP/1.1 200 OK\r\nContent-Length: 2\r\n\r\nhi",
                b"HTTP/1.1 201 Created\r\nTransfer-Encoding: chunked\r\n\r\n3\r\nabc\r\n0\r\nX-T: 1\r\n\r\n",
                b"HTTP/1.0 200 OK\r\n\r\nuntil close",
            ],
            true,
        );
        let client = HttpClient::new(&format!("{base}/p")).unwrap();
        let t = Duration::from_secs(5);
        let r = client.post("/a", "text/plain", b"xyz", t).unwrap();
        assert_eq!((r.status, r.text().as_str()), (200, "hi"));
        assert_eq!(client.idle_connections(), 1);
        let r = client.get("/b?q=1", t).unwrap();
        assert_eq!(
            (r.status, r.text().as_str(), r.headers.get("x-t")),
            (201, "abc", Some("1"))
        );
        let r = client.get("/c", t).unwrap();
        assert_eq!(r.text(), "until close");
        assert_eq!(client.idle_connections(), 0);
        let seen = server.join().unwrap();
        assert!(seen[0].starts_with("POST /p/a HTTP/1.1\nHost: 127.0.0.1:"));
        assert!(seen[0].contains("Content-Length: 3") && seen[0].ends_with("xyz"));
        assert!(seen[1].starts_with("GET /p/b?q=1 HTTP/1.1"));
    }

    #[test]
    fn limits_and_errors() {
        let (base, _server) = serve(vec![b"HTTP/1.1 200 OK\r\nContent-Length: 100\r\n\r\n"], false);
        let mut client = HttpClient::new(&base).unwrap();
        client.max_response_bytes = 10;
        assert_eq!(
            client.get("/", Duration::from_secs(5)).unwrap_err(),
            ClientError::TooLarge
        );

        let (base, _server) = serve(vec![b"HTTP/1.1 200 OK\r\nContent-Length: 5\r\n\r\nab"], false);
        let client = HttpClient::new(&base).unwrap();
        assert!(matches!(
            client.get("/", Duration::from_millis(300)),
            Err(ClientError::Timeout(_))
        ));

        let (base, _server) = serve(vec![b"SSH-2.0-nope\r\n\r\n"], false);
        let client = HttpClient::new(&base).unwrap();
        assert!(matches!(
            client.get("/", Duration::from_secs(5)),
            Err(ClientError::Protocol(_))
        ));

        let client = HttpClient::new("http://127.0.0.1:1").unwrap();
        assert!(matches!(
            client.get("/", Duration::from_secs(2)),
            Err(ClientError::Connect(_))
        ));
        let mut h = Headers::new();
        h.set("X-Bad", "a\r\nb");
        assert!(matches!(
            client.request("GET", "/", &h, b"", Duration::from_secs(1)),
            Err(ClientError::Invalid(_))
        ));
        client.close();
        assert_eq!(
            client.get("/", Duration::from_secs(1)).unwrap_err(),
            ClientError::Closed
        );
    }

    #[test]
    fn send_streams_unbounded_bodies() {
        let (base, _server) = serve(
            vec![
                b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nTransfer-Encoding: chunked\r\n\r\n5\r\ndata:\r\n3\r\n 1\n\r\n0\r\n\r\n",
            ],
            true,
        );
        let client = HttpClient::new(&base).unwrap();
        let r = client
            .send("GET", "/events", &Headers::new(), b"", &SendOptions::default())
            .unwrap();
        assert!(r.is_stream());
        let ResponseBody::Stream(chunks) = r.body else {
            unreachable!()
        };
        assert_eq!(chunks.collect::<Vec<_>>().concat(), b"data: 1\n");

        let (base, _server) = serve(vec![b"HTTP/1.1 200 OK\r\nContent-Length: 3\r\n\r\nabc"], false);
        let client = HttpClient::new(&base).unwrap();
        let r = client
            .send("GET", "/", &Headers::new(), b"", &SendOptions::default())
            .unwrap();
        assert!(matches!(&r.body, ResponseBody::Full(b) if b == b"abc"));
        assert_eq!(client.idle_connections(), 1);

        let (base, _server) = serve(vec![b"HTTP/1.0 200 OK\r\n\r\nuntil close"], true);
        let client = HttpClient::new(&base).unwrap();
        let options = SendOptions {
            stream_unbounded: false,
            ..SendOptions::default()
        };
        let r = client.send("GET", "/", &Headers::new(), b"", &options).unwrap();
        assert!(matches!(&r.body, ResponseBody::Full(b) if b == b"until close"));
    }

    #[test]
    fn retries_once_when_an_idle_connection_was_closed() {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let server = thread::spawn(move || {
            for i in 0..2 {
                let (stream, _) = listener.accept().unwrap();
                let mut reader = Reader::new(stream.try_clone().unwrap());
                while !reader.read_line(8192).unwrap().is_empty() {}
                let mut stream = stream;
                let body = format!("conn{i}");
                write!(
                    stream,
                    "HTTP/1.1 200 OK\r\nContent-Length: {}\r\n\r\n{body}",
                    body.len()
                )
                .unwrap();
                // Cierra como si venciera el keep-alive del servidor.
            }
        });
        let client = HttpClient::new(&format!("http://{addr}")).unwrap();
        let t = Duration::from_secs(5);
        assert_eq!(client.get("/", t).unwrap().text(), "conn0");
        thread::sleep(Duration::from_millis(100));
        assert_eq!(client.get("/", t).unwrap().text(), "conn1");
        server.join().unwrap();
    }
}
