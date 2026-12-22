//! HTTP/1.x en el cable: lector con buffer, parser de peticiones, cuerpos
//! `Content-Length` y `chunked`, y escritura de respuestas.
//!
//! Con defensas contra request smuggling (LF sin CR, `Content-Length`
//! duplicado, CL + TE...).

use std::io::{self, ErrorKind, Read, Write};
use std::time::{Duration, Instant};

use crate::http::{
    is_tchar, is_valid_header_value, status_reason, Body, Headers, Response, HTTP_0_9, HTTP_1_0, HTTP_1_1,
};

/// Metodos de RFC 9110/5789: su version en minusculas es otro metodo.
const STANDARD_METHODS: [&str; 9] = [
    "GET", "HEAD", "POST", "PUT", "DELETE", "CONNECT", "OPTIONS", "TRACE", "PATCH",
];

/// Error al leer una peticion.
#[derive(Debug)]
pub enum ReadError {
    /// Peticion mal formada: se responde con `status` y se cierra.
    Bad(u16, String),
    /// Vencio el plazo de lectura (408).
    Timeout,
    /// El cliente cerro la conexion.
    Closed,
    Io(io::Error),
}

impl From<io::Error> for ReadError {
    fn from(e: io::Error) -> ReadError {
        match e.kind() {
            ErrorKind::WouldBlock | ErrorKind::TimedOut => ReadError::Timeout,
            ErrorKind::UnexpectedEof
            | ErrorKind::ConnectionReset
            | ErrorKind::ConnectionAborted
            | ErrorKind::BrokenPipe => ReadError::Closed,
            _ => ReadError::Io(e),
        }
    }
}

/// Lector con buffer propio sobre cualquier `Read`.
///
/// Guarda lo leido de mas (el cuerpo o la siguiente peticion en pipeline) y
/// lo entrega antes de volver al socket; un WebSocket hereda ese buffer.
pub struct Reader<R: Read> {
    inner: R,
    buf: Vec<u8>,
    pos: usize,
    /// Plazo absoluto para completar la peticion en curso (anti slowloris).
    deadline: Option<Instant>,
}

impl<R: Read> Reader<R> {
    pub fn new(inner: R) -> Reader<R> {
        Reader {
            inner,
            buf: Vec::with_capacity(8192),
            pos: 0,
            deadline: None,
        }
    }

    pub fn get_ref(&self) -> &R {
        &self.inner
    }

    pub fn get_mut(&mut self) -> &mut R {
        &mut self.inner
    }

    pub fn set_deadline(&mut self, deadline: Option<Instant>) {
        self.deadline = deadline;
    }

    /// Bytes ya leidos y aun sin consumir.
    pub fn buffered(&self) -> &[u8] {
        &self.buf[self.pos..]
    }

    fn compact(&mut self) {
        if self.pos > 0 {
            self.buf.drain(..self.pos);
            self.pos = 0;
        }
    }

    /// Lee mas datos del socket; devuelve cuantos bytes llegaron (0 = EOF).
    fn fill(&mut self) -> Result<usize, ReadError> {
        if let Some(deadline) = self.deadline {
            if Instant::now() >= deadline {
                return Err(ReadError::Timeout);
            }
        }
        self.compact();
        let mut chunk = [0u8; 16384];
        let n = loop {
            match self.inner.read(&mut chunk) {
                Ok(n) => break n,
                Err(e) if e.kind() == ErrorKind::Interrupted => continue,
                Err(e) => return Err(e.into()),
            }
        };
        self.buf.extend_from_slice(&chunk[..n]);
        Ok(n)
    }

    /// Lee una vez mas del socket y acumula en el buffer (0 = EOF).
    pub fn fill_more(&mut self) -> Result<usize, ReadError> {
        self.fill()
    }

    /// Marca como consumidos `n` bytes del buffer.
    pub fn consume(&mut self, n: usize) {
        self.pos = (self.pos + n).min(self.buf.len());
    }

    /// Espera a que haya al menos un byte; `false` si el par cerro.
    pub fn wait_for_data(&mut self) -> Result<bool, ReadError> {
        if self.pos < self.buf.len() {
            return Ok(true);
        }
        Ok(self.fill()? > 0)
    }

    /// Lee exactamente `n` bytes.
    pub fn read_exact_vec(&mut self, n: usize) -> Result<Vec<u8>, ReadError> {
        while self.buf.len() - self.pos < n {
            if self.fill()? == 0 {
                return Err(ReadError::Closed);
            }
        }
        let out = self.buf[self.pos..self.pos + n].to_vec();
        self.pos += n;
        Ok(out)
    }

    /// Lee hasta CRLF (sin incluirlo), con un maximo de `max` bytes.
    pub fn read_line(&mut self, max: usize) -> Result<Vec<u8>, ReadError> {
        loop {
            let avail = &self.buf[self.pos..];
            if let Some(i) = avail.windows(2).position(|w| w == b"\r\n") {
                let line = avail[..i].to_vec();
                if line.contains(&b'\n') {
                    return Err(ReadError::Bad(400, "Bare LF in chunked framing".into()));
                }
                self.pos += i + 2;
                return Ok(line);
            }
            if avail.len() > max {
                return Err(ReadError::Bad(400, "Line too long".into()));
            }
            if self.fill()? == 0 {
                return Err(ReadError::Closed);
            }
        }
    }
}

impl<R: Read> Read for Reader<R> {
    fn read(&mut self, out: &mut [u8]) -> io::Result<usize> {
        if self.pos < self.buf.len() {
            let n = out.len().min(self.buf.len() - self.pos);
            out[..n].copy_from_slice(&self.buf[self.pos..self.pos + n]);
            self.pos += n;
            return Ok(n);
        }
        self.inner.read(out)
    }
}

/// Cabecera de peticion ya parseada.
#[derive(Debug, Clone)]
pub struct RequestHead {
    pub method: String,
    /// Destino tal cual (con query).
    pub target: String,
    pub version: String,
    pub headers: Headers,
}

fn validate_method(method: &str) -> Result<(), ReadError> {
    if method.is_empty() || !method.bytes().all(is_tchar) {
        return Err(ReadError::Bad(400, "Invalid HTTP method".into()));
    }
    let upper = method.to_ascii_uppercase();
    if !STANDARD_METHODS.contains(&method) && STANDARD_METHODS.contains(&upper.as_str()) {
        return Err(ReadError::Bad(400, "HTTP methods are case-sensitive".into()));
    }
    Ok(())
}

/// Lee y valida la linea de peticion y las cabeceras.
///
/// Devuelve `Ok(None)` si el cliente cerro antes de enviar nada.
pub fn read_request_head<R: Read>(
    reader: &mut Reader<R>,
    max_header_bytes: usize,
) -> Result<Option<RequestHead>, ReadError> {
    // Busca el final del bloque de cabeceras sin consumir nada todavia.
    let end;
    let mut scanned = 0usize;
    loop {
        let avail = &reader.buf[reader.pos..];
        // HTTP/0.9: una sola linea "GET /ruta" sin bloque de cabeceras.
        if let Some(first) = avail.windows(2).position(|w| w == b"\r\n") {
            let line = &avail[..first];
            if !line.contains(&b'\n') {
                let parts: Vec<&[u8]> = line.split(|c| *c == b' ').filter(|p| !p.is_empty()).collect();
                if parts.len() == 2 {
                    let method = String::from_utf8_lossy(parts[0]).into_owned();
                    let target = String::from_utf8_lossy(parts[1]).into_owned();
                    reader.pos += first + 2;
                    if method != "GET" {
                        return Err(ReadError::Bad(400, "HTTP/0.9 only supports GET".into()));
                    }
                    if target.bytes().any(|c| c < 32) {
                        return Err(ReadError::Bad(400, "Invalid HTTP request target".into()));
                    }
                    return Ok(Some(RequestHead {
                        method,
                        target,
                        version: HTTP_0_9.into(),
                        headers: Headers::new(),
                    }));
                }
            }
        }
        let start = scanned.saturating_sub(3);
        if let Some(i) = avail[start..].windows(4).position(|w| w == b"\r\n\r\n") {
            end = start + i;
            break;
        }
        scanned = avail.len();
        // Un LF sin CR delante es como discrepan los parsers: se rechaza.
        if avail
            .iter()
            .enumerate()
            .any(|(i, &c)| c == b'\n' && (i == 0 || avail[i - 1] != b'\r'))
        {
            return Err(ReadError::Bad(400, "Request headers must end lines with CRLF".into()));
        }
        if avail.len() > max_header_bytes {
            return Err(ReadError::Bad(431, "Request headers too large".into()));
        }
        match reader.fill() {
            Ok(0) => {
                if reader.buf.len() == reader.pos {
                    return Ok(None);
                }
                return Err(ReadError::Bad(400, "Incomplete request headers".into()));
            }
            Ok(_) => {}
            Err(e) => return Err(e),
        }
    }
    if end > max_header_bytes {
        return Err(ReadError::Bad(431, "Request headers too large".into()));
    }
    let block = reader.buf[reader.pos..reader.pos + end].to_vec();
    reader.pos += end + 4;

    if block.contains(&0) {
        return Err(ReadError::Bad(400, "Request headers contain NUL".into()));
    }
    if block
        .iter()
        .enumerate()
        .any(|(i, &c)| c == b'\n' && (i == 0 || block[i - 1] != b'\r'))
    {
        return Err(ReadError::Bad(400, "Request headers must end lines with CRLF".into()));
    }
    // ISO-8859-1: cada byte es un caracter.
    let text: String = block.iter().map(|&b| b as char).collect();
    let mut lines = text.split("\r\n");
    let request_line = lines.next().unwrap_or("");
    if request_line.is_empty() {
        return Err(ReadError::Bad(400, "Missing HTTP request line".into()));
    }
    let parts: Vec<&str> = request_line.split(' ').filter(|p| !p.is_empty()).collect();
    let (method, mut target, version) = match parts.as_slice() {
        [m, t, v] => (m.to_string(), t.to_string(), v.to_string()),
        _ => return Err(ReadError::Bad(400, "Invalid HTTP request line".into())),
    };
    validate_method(&method)?;
    if target.is_empty() || target.bytes().any(|c| c < 32 || c == 127) {
        return Err(ReadError::Bad(400, "Invalid HTTP request target".into()));
    }
    if version != HTTP_1_0 && version != HTTP_1_1 {
        if version.starts_with("HTTP/") {
            return Err(ReadError::Bad(505, "Unsupported HTTP version".into()));
        }
        return Err(ReadError::Bad(400, "Invalid HTTP request line".into()));
    }

    let mut headers = Headers::new();
    for line in lines {
        if line.is_empty() || line.starts_with(' ') || line.starts_with('\t') {
            return Err(ReadError::Bad(400, "Invalid HTTP header line".into()));
        }
        let (name, value) = line
            .split_once(':')
            .ok_or_else(|| ReadError::Bad(400, "Invalid HTTP header line".into()))?;
        if name.is_empty() || !name.bytes().all(is_tchar) {
            return Err(ReadError::Bad(400, "Invalid HTTP header name".into()));
        }
        let value = value.trim_matches(|c| c == ' ' || c == '\t');
        if !is_valid_header_value(value) || value.bytes().any(|c| c < 32 && c != b'\t') {
            return Err(ReadError::Bad(400, "Invalid HTTP header value".into()));
        }
        let lower = name.to_ascii_lowercase();
        if (lower == "content-length" || lower == "host") && headers.contains(&lower) {
            return Err(ReadError::Bad(400, format!("Duplicate {} header", name)));
        }
        if headers.contains(&lower) {
            // Los repetidos se combinan (Cookie con "; ").
            let sep = if lower == "cookie" { "; " } else { ", " };
            let joined = format!("{}{}{}", headers.get(&lower).unwrap_or(""), sep, value);
            headers.set(&lower, joined);
        } else {
            headers.append(&lower, value);
        }
    }

    let lower_target = target.to_ascii_lowercase();
    if lower_target.starts_with("http://") || lower_target.starts_with("https://") {
        // Forma absoluta (RFC 9112 3.2.2): su autoridad reemplaza a Host.
        let rest = &target[target.find("://").unwrap() + 3..];
        let (authority, path) = match rest.find(['/', '?']) {
            Some(i) => (&rest[..i], &rest[i..]),
            None => (rest, ""),
        };
        if authority.is_empty() {
            return Err(ReadError::Bad(400, "Invalid HTTP request target".into()));
        }
        headers.set("host", authority);
        let path = if path.starts_with('?') {
            format!("/{}", path)
        } else if path.is_empty() {
            "/".into()
        } else {
            path.to_string()
        };
        target = path;
    } else if target == "*" && method != "OPTIONS" {
        return Err(ReadError::Bad(400, "Only OPTIONS may target '*'".into()));
    } else if target != "*" && !target.starts_with('/') {
        return Err(ReadError::Bad(400, "Invalid HTTP request target".into()));
    }
    if version == HTTP_1_1 && headers.get("host").map_or(true, |h| h.is_empty()) {
        return Err(ReadError::Bad(400, "Missing Host header".into()));
    }
    Ok(Some(RequestHead {
        method,
        target,
        version,
        headers,
    }))
}

/// Lee un cuerpo `chunked` (RFC 9112 7.1) y su trailer.
pub fn read_chunked_body<R: Read>(
    reader: &mut Reader<R>,
    max_body_bytes: usize,
) -> Result<(Vec<u8>, Headers), ReadError> {
    let mut body = Vec::new();
    loop {
        let line = reader.read_line(4096)?;
        let line = String::from_utf8_lossy(&line).into_owned();
        let size_text = line.split(';').next().unwrap_or("").trim();
        if size_text.is_empty() || !size_text.bytes().all(|c| c.is_ascii_hexdigit()) || size_text.len() > 16 {
            return Err(ReadError::Bad(400, "Invalid chunk size".into()));
        }
        let size =
            usize::from_str_radix(size_text, 16).map_err(|_| ReadError::Bad(400, "Invalid chunk size".into()))?;
        if size == 0 {
            break;
        }
        if body.len() + size > max_body_bytes {
            return Err(ReadError::Bad(413, "Payload Too Large".into()));
        }
        let data = reader.read_exact_vec(size)?;
        body.extend_from_slice(&data);
        if reader.read_exact_vec(2)? != b"\r\n" {
            return Err(ReadError::Bad(400, "Chunk data must end with CRLF".into()));
        }
    }
    let mut trailers = Headers::new();
    let mut trailer_bytes = 0usize;
    loop {
        let line = reader.read_line(8192)?;
        if line.is_empty() {
            break;
        }
        trailer_bytes += line.len();
        if trailer_bytes > 65536 {
            return Err(ReadError::Bad(431, "Trailer section too large".into()));
        }
        let text = String::from_utf8_lossy(&line).into_owned();
        if let Some((k, v)) = text.split_once(':') {
            if k.bytes().all(is_tchar) && !k.is_empty() {
                trailers.append(&k.to_ascii_lowercase(), v.trim());
            }
        }
    }
    Ok((body, trailers))
}

/// Si el estado permite cuerpo (no 1xx, 204 ni 304).
pub fn status_allows_body(status: u16) -> bool {
    !((100..200).contains(&status) || status == 204 || status == 304)
}

/// Codifica una parte `chunked`.
pub fn encode_chunk(data: &[u8]) -> Vec<u8> {
    let mut out = format!("{:X}\r\n", data.len()).into_bytes();
    out.extend_from_slice(data);
    out.extend_from_slice(b"\r\n");
    out
}

/// Resultado de escribir una respuesta.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct WriteOutcome {
    /// Bytes de cuerpo enviados.
    pub body_bytes: usize,
    /// La conexion puede reutilizarse.
    pub keep_alive: bool,
}

/// Escribe `response` en `out`.
///
/// Cabecera y cuerpo van en una sola escritura cuando el cuerpo esta en
/// memoria: dos escrituras pequenas chocan con Nagle y el ACK retrasado del
/// cliente y anaden ~40 ms a cada respuesta reutilizada.
pub fn write_response<W: Write>(
    out: &mut W,
    response: &mut Response,
    send_body: bool,
    mut keep_alive: bool,
    version: &str,
) -> io::Result<WriteOutcome> {
    let status = response.status;
    if version == HTTP_0_9 {
        // HTTP/0.9: sin linea de estado ni cabeceras; el cierre marca el final.
        let mut sent = 0;
        if send_body {
            match &mut response.body {
                Body::Full(b) => {
                    out.write_all(b)?;
                    sent = b.len();
                }
                Body::Stream(s) => {
                    for chunk in s {
                        out.write_all(&chunk)?;
                        sent += chunk.len();
                    }
                }
            }
        }
        out.flush()?;
        return Ok(WriteOutcome {
            body_bytes: sent,
            keep_alive: false,
        });
    }

    let allows_body = status_allows_body(status);
    let should_send_body = send_body && allows_body;
    let mut headers = Headers::new();
    for (k, v) in response.headers.iter() {
        // Ultima defensa: una cabecera invalida nunca llega al cable.
        if k.bytes().all(is_tchar) && !k.is_empty() && is_valid_header_value(v) {
            headers.append(k, v);
        }
    }
    let mut chunked = false;
    if !allows_body {
        headers.remove("transfer-encoding");
        if status != 304 {
            headers.remove("content-length");
        }
    } else {
        match &response.body {
            Body::Stream(_) => {
                if version == HTTP_1_0 {
                    headers.remove("transfer-encoding");
                    if !headers.contains("content-length") {
                        keep_alive = false;
                    }
                } else if !headers.contains("transfer-encoding") && !headers.contains("content-length") {
                    headers.set("Transfer-Encoding", "chunked");
                }
                chunked = headers
                    .get("transfer-encoding")
                    .is_some_and(|v| v.to_ascii_lowercase().contains("chunked"));
            }
            Body::Full(b) => {
                if !headers.contains("content-length") {
                    headers.set("Content-Length", b.len().to_string());
                }
            }
        }
    }
    if headers
        .get("connection")
        .is_some_and(|v| v.eq_ignore_ascii_case("close"))
    {
        keep_alive = false;
    }
    if !headers.contains("connection") && !keep_alive {
        headers.set("Connection", "close");
    }

    let reason = response
        .reason
        .as_deref()
        .filter(|r| is_valid_header_value(r))
        .unwrap_or_else(|| status_reason(status));
    let mut head = Vec::with_capacity(256);
    head.extend_from_slice(format!("HTTP/1.1 {} {}\r\n", status, reason).as_bytes());
    for (k, v) in headers.iter() {
        head.extend_from_slice(k.as_bytes());
        head.extend_from_slice(b": ");
        head.extend_from_slice(v.as_bytes());
        head.extend_from_slice(b"\r\n");
    }
    head.extend_from_slice(b"\r\n");

    let mut sent = 0;
    if !should_send_body {
        out.write_all(&head)?;
    } else {
        match &mut response.body {
            Body::Full(b) => {
                head.extend_from_slice(b);
                out.write_all(&head)?;
                sent = b.len();
            }
            Body::Stream(stream) => {
                out.write_all(&head)?;
                out.flush()?;
                for chunk in stream {
                    if chunk.is_empty() {
                        continue;
                    }
                    sent += chunk.len();
                    if chunked {
                        out.write_all(&encode_chunk(&chunk))?;
                    } else {
                        out.write_all(&chunk)?;
                    }
                    out.flush()?;
                }
                if chunked {
                    out.write_all(b"0\r\n\r\n")?;
                }
            }
        }
    }
    out.flush()?;
    Ok(WriteOutcome {
        body_bytes: sent,
        keep_alive,
    })
}

/// Decide si la conexion se reutiliza tras esta respuesta.
pub fn should_keep_alive(version: &str, headers: &Headers, response: &Response, server_allows: bool) -> bool {
    if !server_allows || version == HTTP_0_9 {
        return false;
    }
    if headers.has_token("connection", "close") {
        return false;
    }
    if response
        .headers
        .get("connection")
        .is_some_and(|v| v.eq_ignore_ascii_case("close"))
    {
        return false;
    }
    if version == HTTP_1_0 {
        // HTTP/1.0 solo reutiliza si lo pide y la respuesta tiene longitud.
        return headers.has_token("connection", "keep-alive") && !response.is_stream();
    }
    true
}

/// Valor explicito de `Connection` que conviene anunciar, si alguno.
pub fn connection_header_value(version: &str, keep_alive: bool) -> Option<&'static str> {
    if version == HTTP_1_0 && keep_alive {
        Some("keep-alive")
    } else if !keep_alive {
        Some("close")
    } else {
        None
    }
}

/// Escribe una respuesta de texto simple y cierra el ciclo de la peticion.
pub fn write_simple<W: Write>(out: &mut W, status: u16, message: &str) -> io::Result<()> {
    let mut r = Response::text(message.to_string()).status(status);
    write_response(out, &mut r, true, false, HTTP_1_1).map(|_| ())
}

/// Tiempo restante hasta `deadline` (minimo 1 ms).
pub fn remaining(deadline: Instant) -> Duration {
    deadline
        .saturating_duration_since(Instant::now())
        .max(Duration::from_millis(1))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Cursor;

    fn head(raw: &str) -> Result<Option<RequestHead>, ReadError> {
        let mut r = Reader::new(Cursor::new(raw.as_bytes().to_vec()));
        read_request_head(&mut r, 65536)
    }

    #[test]
    fn parses_simple_request() {
        let h = head("GET /a?b=1 HTTP/1.1\r\nHost: x\r\nX-A: 1\r\nX-A: 2\r\n\r\n")
            .unwrap()
            .unwrap();
        assert_eq!(h.method, "GET");
        assert_eq!(h.target, "/a?b=1");
        assert_eq!(h.headers.get("x-a"), Some("1, 2"));
    }

    #[test]
    fn rejects_smuggling_vectors() {
        assert!(matches!(
            head("GET / HTTP/1.1\nHost: x\n\n"),
            Err(ReadError::Bad(400, _))
        ));
        assert!(matches!(
            head("GET / HTTP/1.1\r\nHost: x\r\nContent-Length: 1\r\nContent-Length: 2\r\n\r\n"),
            Err(ReadError::Bad(400, _))
        ));
        assert!(matches!(head("GET / HTTP/1.1\r\n\r\n"), Err(ReadError::Bad(400, _))));
        assert!(matches!(
            head("get / HTTP/1.1\r\nHost: x\r\n\r\n"),
            Err(ReadError::Bad(400, _))
        ));
        assert!(matches!(
            head("GET / HTTP/2.0\r\nHost: x\r\n\r\n"),
            Err(ReadError::Bad(505, _))
        ));
        assert!(matches!(
            head("GET * HTTP/1.1\r\nHost: x\r\n\r\n"),
            Err(ReadError::Bad(400, _))
        ));
    }

    #[test]
    fn absolute_form_and_http09() {
        let h = head("GET http://example.com/p?q=1 HTTP/1.1\r\nHost: other\r\n\r\n")
            .unwrap()
            .unwrap();
        assert_eq!(h.target, "/p?q=1");
        assert_eq!(h.headers.get("host"), Some("example.com"));
        let h = head("GET /old\r\n").unwrap().unwrap();
        assert_eq!(h.version, HTTP_0_9);
    }

    #[test]
    fn header_limit() {
        let big = format!("GET / HTTP/1.1\r\nHost: x\r\nX: {}\r\n\r\n", "a".repeat(100));
        let mut r = Reader::new(Cursor::new(big.into_bytes()));
        assert!(matches!(read_request_head(&mut r, 50), Err(ReadError::Bad(431, _))));
    }

    #[test]
    fn chunked_body() {
        let raw = b"4\r\nWiki\r\n5;ext=1\r\npedia\r\n0\r\nX-Check: ok\r\n\r\n".to_vec();
        let mut r = Reader::new(Cursor::new(raw));
        let (body, trailers) = read_chunked_body(&mut r, 1024).unwrap();
        assert_eq!(body, b"Wikipedia");
        assert_eq!(trailers.get("x-check"), Some("ok"));
        let mut r = Reader::new(Cursor::new(b"10\r\n0123456789abcdef\r\n0\r\n\r\n".to_vec()));
        assert!(matches!(read_chunked_body(&mut r, 8), Err(ReadError::Bad(413, _))));
    }

    #[test]
    fn writes_response() {
        let mut out = Vec::new();
        let mut r = Response::text("hola");
        write_response(&mut out, &mut r, true, true, HTTP_1_1).unwrap();
        let text = String::from_utf8(out).unwrap();
        assert!(text.starts_with("HTTP/1.1 200 OK\r\n"));
        assert!(text.contains("Content-Length: 4\r\n"));
        assert!(text.ends_with("\r\n\r\nhola"));
        assert!(!text.contains("Connection"));
    }

    #[test]
    fn writes_chunked_stream() {
        let mut out = Vec::new();
        let mut r = Response::stream(vec![b"ab".to_vec(), b"cde".to_vec()].into_iter(), "text/plain");
        write_response(&mut out, &mut r, true, true, HTTP_1_1).unwrap();
        let text = String::from_utf8(out).unwrap();
        assert!(text.contains("Transfer-Encoding: chunked"));
        assert!(text.ends_with("2\r\nab\r\n3\r\ncde\r\n0\r\n\r\n"));
    }
}
