//! Framing HTTP/3 y manejo de peticiones (RFC 9114).
//!
//! Con QUIC debajo, HTTP/3 es la mas pequena de las tres versiones: QUIC ya
//! da streams, orden dentro de cada stream, control de flujo y cifrado. Cada
//! peticion ocupa un stream bidireccional: HEADERS, DATA opcional y fin.

use std::collections::HashMap;
use std::net::SocketAddr;
use std::sync::Arc;

use crate::http::{Body, Headers, Request, Response};
use crate::http1::status_allows_body;
use crate::http2::{combine_field_values, field_name_problem, field_value_problem, FORBIDDEN_HEADERS};
use crate::qpack::{decode_field_section, encode_field_section};
use crate::quic::varint::{decode_varint, encode_varint};
use crate::tls::TlsInfo;

pub const FRAME_DATA: u64 = 0x00;
pub const FRAME_HEADERS: u64 = 0x01;
pub const FRAME_CANCEL_PUSH: u64 = 0x03;
pub const FRAME_SETTINGS: u64 = 0x04;
pub const FRAME_PUSH_PROMISE: u64 = 0x05;
pub const FRAME_GOAWAY: u64 = 0x07;
pub const FRAME_MAX_PUSH_ID: u64 = 0x0d;

pub const STREAM_CONTROL: u64 = 0x00;
pub const STREAM_PUSH: u64 = 0x01;
pub const STREAM_QPACK_ENCODER: u64 = 0x02;
pub const STREAM_QPACK_DECODER: u64 = 0x03;

pub const SETTINGS_QPACK_MAX_TABLE_CAPACITY: u64 = 0x01;
pub const SETTINGS_MAX_FIELD_SECTION_SIZE: u64 = 0x06;
pub const SETTINGS_QPACK_BLOCKED_STREAMS: u64 = 0x07;
pub const SETTINGS_ENABLE_CONNECT_PROTOCOL: u64 = 0x08;
pub const MAX_FIELD_SECTION_SIZE: u64 = 65_536;

pub const H3_NO_ERROR: u64 = 0x0100;
pub const H3_GENERAL_PROTOCOL_ERROR: u64 = 0x0101;
pub const H3_INTERNAL_ERROR: u64 = 0x0102;
pub const H3_STREAM_CREATION_ERROR: u64 = 0x0103;
pub const H3_CLOSED_CRITICAL_STREAM: u64 = 0x0104;
pub const H3_FRAME_UNEXPECTED: u64 = 0x0105;
pub const H3_FRAME_ERROR: u64 = 0x0106;
pub const H3_EXCESSIVE_LOAD: u64 = 0x0107;
pub const H3_ID_ERROR: u64 = 0x0108;
pub const H3_SETTINGS_ERROR: u64 = 0x0109;
pub const H3_MISSING_SETTINGS: u64 = 0x010a;
pub const H3_REQUEST_REJECTED: u64 = 0x010b;
pub const H3_REQUEST_CANCELLED: u64 = 0x010c;
pub const H3_MESSAGE_ERROR: u64 = 0x010e;

pub fn frame_name(frame_type: u64) -> &'static str {
    match frame_type {
        FRAME_DATA => "DATA",
        FRAME_HEADERS => "HEADERS",
        FRAME_CANCEL_PUSH => "CANCEL_PUSH",
        FRAME_SETTINGS => "SETTINGS",
        FRAME_PUSH_PROMISE => "PUSH_PROMISE",
        FRAME_GOAWAY => "GOAWAY",
        FRAME_MAX_PUSH_ID => "MAX_PUSH_ID",
        _ => "UNKNOWN",
    }
}

/// Error de HTTP/3 con su codigo.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct H3Error {
    pub message: String,
    pub code: u64,
}

impl H3Error {
    pub fn new(message: impl Into<String>, code: u64) -> H3Error {
        H3Error {
            message: message.into(),
            code,
        }
    }
}

impl std::fmt::Display for H3Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.message)
    }
}

impl std::error::Error for H3Error {}

pub type H3Result<T> = Result<T, H3Error>;

pub fn encode_frame(frame_type: u64, payload: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(payload.len() + 9);
    encode_varint(frame_type, &mut out);
    encode_varint(payload.len() as u64, &mut out);
    out.extend_from_slice(payload);
    out
}

/// Frames completos y la cola sin consumir. Con `allow_partial = false` un
/// frame cortado es un error.
#[allow(clippy::type_complexity)]
pub fn parse_frames(data: &[u8], allow_partial: bool) -> H3Result<(Vec<(u64, Vec<u8>)>, usize)> {
    let mut offset = 0;
    let mut frames = Vec::new();
    while offset < data.len() {
        let header = decode_varint(data, offset).and_then(|(t, o)| decode_varint(data, o).map(|(l, o)| (t, l, o)));
        let (frame_type, length, cursor) = match header {
            Ok(h) => h,
            Err(_) if allow_partial => break,
            Err(_) => return Err(H3Error::new("truncated frame header", H3_FRAME_ERROR)),
        };
        let end = usize::try_from(length)
            .ok()
            .and_then(|l| cursor.checked_add(l))
            .filter(|e| *e <= data.len());
        let Some(end) = end else {
            if allow_partial {
                break;
            }
            return Err(H3Error::new("frame runs past the stream", H3_FRAME_ERROR));
        };
        frames.push((frame_type, data[cursor..end].to_vec()));
        offset = end;
    }
    Ok((frames, offset))
}

pub fn encode_settings(values: &[(u64, u64)]) -> Vec<u8> {
    let mut out = Vec::new();
    for (k, v) in values {
        encode_varint(*k, &mut out);
        encode_varint(*v, &mut out);
    }
    out
}

pub fn decode_settings(payload: &[u8]) -> H3Result<Vec<(u64, u64)>> {
    let mut offset = 0;
    let mut settings: Vec<(u64, u64)> = Vec::new();
    while offset < payload.len() {
        let bad = |_| H3Error::new("malformed SETTINGS", H3_SETTINGS_ERROR);
        let (key, o) = decode_varint(payload, offset).map_err(bad)?;
        let (value, o) = decode_varint(payload, o).map_err(bad)?;
        if settings.iter().any(|(k, _)| *k == key) {
            return Err(H3Error::new(format!("duplicate setting 0x{key:x}"), H3_SETTINGS_ERROR));
        }
        settings.push((key, value));
        offset = o;
    }
    Ok(settings)
}

/// Los tipos reservados existen para probar que se ignora lo desconocido.
pub fn is_reserved_frame_type(frame_type: u64) -> bool {
    frame_type >= 0x21 && (frame_type - 0x21) % 0x1f == 0
}

/// Reglas de pseudo-cabeceras de RFC 9114 4.3.1 (y CONNECT extendido, RFC 9220).
#[allow(clippy::type_complexity)]
pub fn validate_request_headers(
    headers: &[(String, String)],
) -> H3Result<(HashMap<String, String>, Vec<(String, String)>)> {
    let bad = |m: String| H3Error::new(m, H3_MESSAGE_ERROR);
    let mut pseudo: HashMap<String, String> = HashMap::new();
    let mut regular = Vec::new();
    let mut seen_regular = false;
    for (name, value) in headers {
        if let Some(problem) = field_value_problem(value) {
            return Err(bad(format!("{problem} in {name:?}")));
        }
        if name.starts_with(':') {
            if seen_regular {
                return Err(bad("pseudo-header after a regular field".into()));
            }
            if ![":method", ":scheme", ":authority", ":path", ":protocol"].contains(&name.as_str()) {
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
        regular.push((name.clone(), value.clone()));
    }
    let method = pseudo.get(":method").map(String::as_str);
    if method == Some("CONNECT") && !pseudo.contains_key(":protocol") {
        if !pseudo.contains_key(":authority") {
            return Err(bad("CONNECT requires :authority".into()));
        }
    } else if method == Some("CONNECT") {
        if pseudo.get(":protocol").map(String::as_str) != Some("websocket") {
            return Err(bad(format!("unsupported :protocol {:?}", pseudo[":protocol"])));
        }
        for required in [":scheme", ":authority", ":path"] {
            if !pseudo.contains_key(required) {
                return Err(bad(format!("extended CONNECT requires {required}")));
            }
        }
        if pseudo[":path"].is_empty() {
            return Err(bad(":path must not be empty".into()));
        }
    } else {
        if pseudo.contains_key(":protocol") {
            return Err(bad(":protocol is only valid with CONNECT".into()));
        }
        for required in [":method", ":scheme", ":path"] {
            if !pseudo.contains_key(required) {
                return Err(bad(format!("missing {required}")));
            }
        }
        if pseudo[":path"].is_empty() {
            return Err(bad(":path must not be empty".into()));
        }
    }
    Ok((pseudo, regular))
}

/// Un intercambio peticion/respuesta en un stream bidireccional.
///
/// Con `max_body_bytes`, un cuerpo (o un frame a medias) que lo supere se
/// descarta y `body_rejected` queda activo para responder 413.
#[derive(Debug, Default)]
pub struct RequestStream {
    pub id: u64,
    pub max_body_bytes: Option<usize>,
    pub body_rejected: bool,
    pub buffer: Vec<u8>,
    pub headers: Option<Vec<(String, String)>>,
    pub body: Vec<u8>,
    pub trailers: Option<Vec<(String, String)>>,
    pub finished: bool,
    pub answered: bool,
    /// Transporte WebSocket cuando el stream es un CONNECT extendido aceptado.
    pub websocket: Option<crate::http3_server::Http3WebSocketStream>,
}

impl RequestStream {
    pub fn new(stream_id: u64, max_body_bytes: Option<usize>) -> RequestStream {
        RequestStream {
            id: stream_id,
            max_body_bytes,
            ..RequestStream::default()
        }
    }

    fn buffer_limit(&self) -> Option<usize> {
        self.max_body_bytes.map(|m| m.max(MAX_FIELD_SECTION_SIZE as usize) + 16)
    }

    fn reject_body(&mut self) {
        self.body_rejected = true;
        self.body = Vec::new();
        self.buffer = Vec::new();
    }

    /// Anade bytes del stream; `true` cuando la peticion esta completa.
    pub fn feed(&mut self, data: &[u8], fin: bool) -> H3Result<bool> {
        if self.body_rejected {
            self.finished |= fin;
            return Ok(false);
        }
        self.buffer.extend_from_slice(data);
        let (frames, used) = parse_frames(&self.buffer, true)?;
        self.buffer.drain(..used);
        for (frame_type, payload) in frames {
            self.on_frame(frame_type, payload)?;
            if self.body_rejected {
                return Ok(false);
            }
        }
        if self.buffer_limit().is_some_and(|l| self.buffer.len() > l) {
            self.reject_body();
            return Ok(false);
        }
        if fin {
            self.finished = true;
            if !self.buffer.is_empty() {
                return Err(H3Error::new("stream ended mid-frame", H3_FRAME_ERROR));
            }
        }
        Ok(self.finished && self.headers.is_some())
    }

    fn on_frame(&mut self, frame_type: u64, payload: Vec<u8>) -> H3Result<()> {
        match frame_type {
            FRAME_HEADERS => {
                let fields =
                    decode_field_section(&payload, None).map_err(|e| H3Error::new(e.0, H3_GENERAL_PROTOCOL_ERROR))?;
                if self.headers.is_none() {
                    self.headers = Some(fields);
                } else {
                    self.trailers = Some(fields);
                }
            }
            FRAME_DATA => {
                if self.headers.is_none() {
                    return Err(H3Error::new("DATA before HEADERS", H3_FRAME_UNEXPECTED));
                }
                if let Some(max) = self.max_body_bytes {
                    if self.websocket.is_none() && self.body.len() + payload.len() > max {
                        self.reject_body();
                        return Ok(());
                    }
                }
                self.body.extend(payload);
            }
            FRAME_SETTINGS | FRAME_GOAWAY | FRAME_MAX_PUSH_ID | FRAME_CANCEL_PUSH => {
                return Err(H3Error::new(
                    format!("{} does not belong on a request stream", frame_name(frame_type)),
                    H3_FRAME_UNEXPECTED,
                ));
            }
            FRAME_PUSH_PROMISE => return Err(H3Error::new("a client must not push", H3_FRAME_UNEXPECTED)),
            _ => {} // Tipos desconocidos y reservados se ignoran.
        }
        Ok(())
    }

    /// `true` para un CONNECT de WebSocket (RFC 9220), que deja el stream abierto.
    pub fn is_extended_connect(&self) -> H3Result<bool> {
        let Some(headers) = &self.headers else {
            return Ok(false);
        };
        let (pseudo, _) = validate_request_headers(headers)?;
        Ok(pseudo.get(":method").map(String::as_str) == Some("CONNECT") && pseudo.contains_key(":protocol"))
    }

    pub fn describe(&self) -> crate::json::Json {
        crate::obj! {
            "id" => self.id,
            "has_headers" => self.headers.is_some(),
            "body_bytes" => self.body.len(),
            "finished" => self.finished,
        }
    }
}

fn validated_trailers(fields: &[(String, String)]) -> H3Result<Headers> {
    for (name, value) in fields {
        if let Some(p) = field_name_problem(name).or_else(|| field_value_problem(value).map(String::from)) {
            return Err(H3Error::new(format!("trailer: {p}"), H3_MESSAGE_ERROR));
        }
    }
    let combined = combine_field_values(fields).map_err(|m| H3Error::new(format!("trailer: {m}"), H3_MESSAGE_ERROR))?;
    let mut out = Headers::new();
    for (n, v) in combined {
        out.append(&n, v);
    }
    Ok(out)
}

/// Convierte un stream completo en una `Request`.
pub fn build_request(
    stream: &mut RequestStream,
    client: SocketAddr,
    tls_info: Option<Arc<TlsInfo>>,
) -> H3Result<Request> {
    let headers = stream.headers.clone().unwrap_or_default();
    let (pseudo, regular) = validate_request_headers(&headers)?;
    let target = pseudo.get(":path").cloned().unwrap_or_else(|| "*".into());
    let (path, query) = match target.split_once('?') {
        Some((p, q)) => (p.to_string(), q.to_string()),
        None => (target.clone(), String::new()),
    };
    let mut combined = combine_field_values(&regular).map_err(|m| H3Error::new(m, H3_MESSAGE_ERROR))?;
    if let Some(authority) = pseudo.get(":authority") {
        if !combined.iter().any(|(n, _)| n == "host") {
            combined.push(("host".into(), authority.clone()));
        }
    }
    if let Some((_, declared)) = combined.iter().find(|(n, _)| n == "content-length") {
        if declared.is_empty() || !declared.bytes().all(|b| b.is_ascii_digit()) {
            return Err(H3Error::new("invalid content-length", H3_MESSAGE_ERROR));
        }
        let normalized = declared.trim_start_matches('0');
        let normalized = if normalized.is_empty() { "0" } else { normalized };
        if stream.finished && normalized != stream.body.len().to_string() {
            return Err(H3Error::new(
                "content-length does not match the DATA received",
                H3_MESSAGE_ERROR,
            ));
        }
    }
    let trailers = validated_trailers(stream.trailers.as_deref().unwrap_or(&[]))?;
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
    request.client = client;
    request.version = "HTTP/3".into();
    request.trailers = trailers;
    request.tls = true;
    request.tls_info = tls_info;
    Ok(request)
}

/// Campos del HEADERS que abre una respuesta.
pub fn build_response_head(status: u16, headers: &Headers) -> Vec<(String, String)> {
    let mut fields = vec![(":status".to_string(), status.to_string())];
    for (name, value) in headers.iter() {
        let lowered = name.to_ascii_lowercase();
        if FORBIDDEN_HEADERS.contains(&lowered.as_str())
            || field_name_problem(&lowered).is_some()
            || field_value_problem(value).is_some()
        {
            continue;
        }
        fields.push((lowered, value.to_string()));
    }
    fields
}

pub fn encode_headers_frame(fields: &[(String, String)]) -> Vec<u8> {
    encode_frame(FRAME_HEADERS, &encode_field_section(fields, true))
}

/// Serializa una respuesta como los frames HEADERS y DATA de un stream. Un
/// cuerpo en streaming se lee entero (el servidor transmite los suyos aparte).
pub fn build_response_frames(response: Response, send_body: bool) -> Vec<u8> {
    let status = response.status;
    let mut fields = build_response_head(status, &response.headers);
    let allows_body = status_allows_body(status);
    let is_stream = response.is_stream();
    let mut body = Vec::new();
    if send_body && allows_body {
        body = match response.body {
            Body::Full(b) => b,
            Body::Stream(chunks) => chunks.flatten().collect(),
        };
        fields.retain(|(n, _)| n != "content-length");
        fields.push(("content-length".into(), body.len().to_string()));
    } else if (100..200).contains(&status) || status == 204 {
        fields.retain(|(n, _)| n != "content-length");
    } else if allows_body && !is_stream && !fields.iter().any(|(n, _)| n == "content-length") {
        let len = response.body_bytes().map_or(0, <[u8]>::len);
        fields.push(("content-length".into(), len.to_string()));
    }
    let mut out = encode_headers_frame(&fields);
    if !body.is_empty() {
        out.extend(encode_frame(FRAME_DATA, &body));
    }
    out
}

/// Apertura del stream de control: su tipo y SETTINGS.
pub fn build_control_stream(extra: &[(u64, u64)], server: bool) -> Vec<u8> {
    let mut values = vec![
        (SETTINGS_QPACK_MAX_TABLE_CAPACITY, 0),
        (SETTINGS_QPACK_BLOCKED_STREAMS, 0),
        (SETTINGS_MAX_FIELD_SECTION_SIZE, MAX_FIELD_SECTION_SIZE),
    ];
    if server {
        values.push((SETTINGS_ENABLE_CONNECT_PROTOCOL, 1));
    }
    for (k, v) in extra {
        match values.iter_mut().find(|(key, _)| key == k) {
            Some(entry) => entry.1 = *v,
            None => values.push((*k, *v)),
        }
    }
    let mut out = Vec::new();
    encode_varint(STREAM_CONTROL, &mut out);
    out.extend(encode_frame(FRAME_SETTINGS, &encode_settings(&values)));
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn fields(pairs: &[(&str, &str)]) -> Vec<(String, String)> {
        pairs.iter().map(|(n, v)| (n.to_string(), v.to_string())).collect()
    }

    fn request_bytes(pairs: &[(&str, &str)], body: &[u8]) -> Vec<u8> {
        let mut out = encode_headers_frame(&fields(pairs));
        if !body.is_empty() {
            out.extend(encode_frame(FRAME_DATA, body));
        }
        out
    }

    #[test]
    fn request_stream_and_build_request() {
        let bytes = request_bytes(
            &[
                (":method", "POST"),
                (":scheme", "https"),
                (":authority", "example.com"),
                (":path", "/api?x=1"),
                ("content-length", "5"),
                ("cookie", "a=1"),
                ("cookie", "b=2"),
            ],
            b"hello",
        );
        let mut stream = RequestStream::new(0, Some(1024));
        // Entregado de a un octeto: el parser tolera frames partidos.
        let (last, head) = bytes.split_last().unwrap();
        for b in head {
            assert!(!stream.feed(std::slice::from_ref(b), false).unwrap());
        }
        assert!(stream.feed(std::slice::from_ref(last), true).unwrap());
        let request = build_request(&mut stream, "127.0.0.1:1".parse().unwrap(), None).unwrap();
        assert_eq!(request.method, "POST");
        assert_eq!(request.path, "/api");
        assert_eq!(request.query_string, "x=1");
        assert_eq!(request.version, "HTTP/3");
        assert_eq!(request.headers.get("host"), Some("example.com"));
        assert_eq!(request.headers.get("cookie"), Some("a=1; b=2"));
        assert_eq!(request.body, b"hello");
    }

    #[test]
    fn invalid_requests() {
        let bad = [
            vec![(":method", "GET"), (":path", "/")],
            vec![(":method", "GET"), (":scheme", "https"), (":path", "")],
            vec![
                (":method", "GET"),
                (":scheme", "https"),
                (":path", "/"),
                ("connection", "x"),
            ],
            vec![(":method", "GET"), ("x", "1"), (":scheme", "https"), (":path", "/")],
            vec![
                (":method", "GET"),
                (":scheme", "https"),
                (":path", "/"),
                (":protocol", "websocket"),
            ],
            vec![
                (":method", "CONNECT"),
                (":protocol", "chat"),
                (":scheme", "https"),
                (":path", "/"),
                (":authority", "a"),
            ],
        ];
        for pairs in bad {
            assert!(validate_request_headers(&fields(&pairs)).is_err(), "{pairs:?}");
        }
        let ws = fields(&[
            (":method", "CONNECT"),
            (":protocol", "websocket"),
            (":scheme", "https"),
            (":path", "/ws"),
            (":authority", "a"),
        ]);
        let mut stream = RequestStream::new(0, None);
        stream.feed(&encode_headers_frame(&ws), false).unwrap();
        assert!(stream.is_extended_connect().unwrap());

        // Cuerpo demasiado grande: 413 sin acumular.
        let mut stream = RequestStream::new(0, Some(4));
        let bytes = request_bytes(
            &[(":method", "POST"), (":scheme", "https"), (":path", "/")],
            b"too long",
        );
        assert!(!stream.feed(&bytes, true).unwrap());
        assert!(stream.body_rejected);
        // DATA antes de HEADERS.
        let mut stream = RequestStream::new(0, None);
        assert_eq!(
            stream.feed(&encode_frame(FRAME_DATA, b"x"), false).unwrap_err().code,
            H3_FRAME_UNEXPECTED
        );
        // content-length que no cuadra.
        let mut stream = RequestStream::new(0, None);
        let bytes = request_bytes(
            &[
                (":method", "POST"),
                (":scheme", "https"),
                (":path", "/"),
                ("content-length", "9"),
            ],
            b"abc",
        );
        assert!(stream.feed(&bytes, true).unwrap());
        assert!(build_request(&mut stream, "127.0.0.1:1".parse().unwrap(), None).is_err());
    }

    #[test]
    fn responses_settings_and_frames() {
        let response = Response::text("hola").header("Connection", "close");
        let bytes = build_response_frames(response, true);
        let (frames, used) = parse_frames(&bytes, false).unwrap();
        assert_eq!(used, bytes.len());
        assert_eq!(frames.len(), 2);
        let head = decode_field_section(&frames[0].1, None).unwrap();
        assert_eq!(head[0], (":status".to_string(), "200".to_string()));
        assert!(head.iter().any(|(n, v)| n == "content-length" && v == "4"));
        assert!(!head.iter().any(|(n, _)| n == "connection"));
        assert_eq!(frames[1], (FRAME_DATA, b"hola".to_vec()));
        // HEAD: content-length del cuerpo, sin DATA.
        let bytes = build_response_frames(Response::text("hola"), false);
        let (frames, _) = parse_frames(&bytes, false).unwrap();
        assert_eq!(frames.len(), 1);
        let control = build_control_stream(&[], true);
        assert_eq!(control[0], STREAM_CONTROL as u8);
        let (frames, _) = parse_frames(&control[1..], false).unwrap();
        let settings = decode_settings(&frames[0].1).unwrap();
        assert!(settings.contains(&(SETTINGS_ENABLE_CONNECT_PROTOCOL, 1)));
        assert!(decode_settings(&encode_settings(&[(1, 0), (1, 0)])).is_err());
        assert!(is_reserved_frame_type(0x21 + 0x1f * 3));
        assert!(parse_frames(&[0x00, 0x05, 1], false).is_err());
        assert_eq!(parse_frames(&[0x00, 0x05, 1], true).unwrap().1, 0);
    }
}
