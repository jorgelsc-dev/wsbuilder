//! Tipos HTTP: cabeceras, `Request`, `Response`, query strings y cookies.

use std::collections::HashMap;
use std::fmt;
use std::net::SocketAddr;

use crate::json::Json;

pub const HTTP_0_9: &str = "HTTP/0.9";
pub const HTTP_1_0: &str = "HTTP/1.0";
pub const HTTP_1_1: &str = "HTTP/1.1";

/// Campos de query aceptados como maximo.
pub const MAX_QUERY_FIELDS: usize = 1024;

// ------------------------------------------------------------- cabeceras

/// `true` si `c` es un caracter `tchar` de RFC 9110 (nombres de cabecera y metodos).
pub fn is_tchar(c: u8) -> bool {
    c.is_ascii_alphanumeric() || b"!#$%&'*+-.^_`|~".contains(&c)
}

/// `true` si `name` es un token valido (no vacio, solo `tchar`).
pub fn is_token(name: &str) -> bool {
    !name.is_empty() && name.bytes().all(is_tchar)
}

/// Un valor de cabecera no puede contener CR, LF ni NUL: es lo que evita la
/// division de respuestas (response splitting).
pub fn is_valid_header_value(value: &str) -> bool {
    !value.bytes().any(|c| c == b'\r' || c == b'\n' || c == 0)
}

/// Lista ordenada de cabeceras con busqueda insensible a mayusculas.
///
/// Admite nombres repetidos (varios `Set-Cookie`).
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Headers {
    fields: Vec<(String, String)>,
}

impl Headers {
    pub fn new() -> Headers {
        Headers { fields: Vec::new() }
    }

    /// Primer valor de `name`.
    pub fn get(&self, name: &str) -> Option<&str> {
        self.fields
            .iter()
            .find(|(k, _)| k.eq_ignore_ascii_case(name))
            .map(|(_, v)| v.as_str())
    }

    /// Valor de `name` o `""`.
    pub fn get_or_empty(&self, name: &str) -> &str {
        self.get(name).unwrap_or("")
    }

    /// Todos los valores de `name`, en orden.
    pub fn get_all(&self, name: &str) -> Vec<&str> {
        self.fields
            .iter()
            .filter(|(k, _)| k.eq_ignore_ascii_case(name))
            .map(|(_, v)| v.as_str())
            .collect()
    }

    pub fn contains(&self, name: &str) -> bool {
        self.get(name).is_some()
    }

    /// Reemplaza todos los valores de `name` por `value`.
    pub fn set(&mut self, name: &str, value: impl Into<String>) {
        let value = value.into();
        self.remove(name);
        self.fields.push((name.to_string(), value));
    }

    /// Anade un valor mas para `name` (repite el campo).
    pub fn append(&mut self, name: &str, value: impl Into<String>) {
        self.fields.push((name.to_string(), value.into()));
    }

    /// Fija `name` solo si todavia no existe (como `dict.setdefault`).
    pub fn set_default(&mut self, name: &str, value: impl Into<String>) {
        if !self.contains(name) {
            self.fields.push((name.to_string(), value.into()));
        }
    }

    pub fn remove(&mut self, name: &str) {
        self.fields.retain(|(k, _)| !k.eq_ignore_ascii_case(name));
    }

    pub fn iter(&self) -> impl Iterator<Item = (&str, &str)> {
        self.fields.iter().map(|(k, v)| (k.as_str(), v.as_str()))
    }

    pub fn len(&self) -> usize {
        self.fields.len()
    }

    pub fn is_empty(&self) -> bool {
        self.fields.is_empty()
    }

    /// `true` si la cabecera `name` contiene el token `token` en su lista
    /// separada por comas (por ejemplo `Connection: keep-alive, Upgrade`).
    pub fn has_token(&self, name: &str, token: &str) -> bool {
        self.get_all(name)
            .iter()
            .flat_map(|v| v.split(','))
            .any(|part| part.trim().eq_ignore_ascii_case(token))
    }
}

impl<K: Into<String>, V: Into<String>> FromIterator<(K, V)> for Headers {
    fn from_iter<I: IntoIterator<Item = (K, V)>>(iter: I) -> Self {
        Headers {
            fields: iter.into_iter().map(|(k, v)| (k.into(), v.into())).collect(),
        }
    }
}

// ------------------------------------------------------- query y url

fn hex_val(c: u8) -> Option<u8> {
    match c {
        b'0'..=b'9' => Some(c - b'0'),
        b'a'..=b'f' => Some(c - b'a' + 10),
        b'A'..=b'F' => Some(c - b'A' + 10),
        _ => None,
    }
}

/// Decodifica `%XX` (y `+` como espacio si `plus_as_space`). Las secuencias
/// invalidas se dejan tal cual y el UTF-8 roto se reemplaza por U+FFFD, igual
/// que `urllib.parse.unquote_plus`.
pub fn percent_decode(text: &str, plus_as_space: bool) -> String {
    let bytes = text.as_bytes();
    let mut out = Vec::with_capacity(bytes.len());
    let mut i = 0;
    while i < bytes.len() {
        match bytes[i] {
            b'%' if i + 2 < bytes.len() => match (hex_val(bytes[i + 1]), hex_val(bytes[i + 2])) {
                (Some(h), Some(l)) => {
                    out.push(h * 16 + l);
                    i += 3;
                }
                _ => {
                    out.push(b'%');
                    i += 1;
                }
            },
            b'+' if plus_as_space => {
                out.push(b' ');
                i += 1;
            }
            c => {
                out.push(c);
                i += 1;
            }
        }
    }
    String::from_utf8_lossy(&out).into_owned()
}

/// Codifica para URL todo lo que no sea "unreserved" (RFC 3986).
pub fn percent_encode(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    for b in text.bytes() {
        if b.is_ascii_alphanumeric() || b"-._~".contains(&b) {
            out.push(b as char);
        } else {
            out.push_str(&format!("%{:02X}", b));
        }
    }
    out
}

/// Pares `(clave, valor)` de una query string, en orden y con valores vacios.
pub fn parse_query_pairs(qs: &str) -> Vec<(String, String)> {
    let mut out = Vec::new();
    for part in qs.split(['&', ';']) {
        if part.is_empty() {
            continue;
        }
        if out.len() >= MAX_QUERY_FIELDS {
            break;
        }
        let (k, v) = match part.split_once('=') {
            Some((k, v)) => (k, v),
            None => (part, ""),
        };
        out.push((percent_decode(k, true), percent_decode(v, true)));
    }
    out
}

/// Query como mapa; si una clave se repite gana el ultimo valor.
pub fn parse_query_string(qs: &str) -> HashMap<String, String> {
    parse_query_pairs(qs).into_iter().collect()
}

// ------------------------------------------------------------- cookies

/// Mapa de cookies de una cabecera `Cookie`.
pub fn parse_cookie_header(header: &str) -> HashMap<String, String> {
    let mut out = HashMap::new();
    for part in header.split(';') {
        let part = part.trim();
        if let Some((k, v)) = part.split_once('=') {
            let k = k.trim();
            let mut v = v.trim();
            if v.len() >= 2 && v.starts_with('"') && v.ends_with('"') {
                v = &v[1..v.len() - 1];
            }
            if is_token(k) {
                out.entry(k.to_string()).or_insert_with(|| v.to_string());
            }
        }
    }
    out
}

/// Atributo `SameSite` de una cookie.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SameSite {
    Strict,
    Lax,
    None,
}

/// Opciones de `Set-Cookie`.
#[derive(Debug, Clone, Default)]
pub struct CookieOptions {
    pub path: Option<String>,
    pub domain: Option<String>,
    pub max_age: Option<i64>,
    pub http_only: bool,
    pub secure: bool,
    pub same_site: Option<SameSite>,
}

/// Texto de una cabecera `Set-Cookie`. Devuelve `None` si el nombre o algun
/// valor contiene caracteres que romperian la cabecera.
pub fn build_set_cookie(name: &str, value: &str, opts: &CookieOptions) -> Option<String> {
    let bad = |s: &str| {
        s.bytes()
            .any(|c| c < 0x21 || c == b';' || c == b',' || c == 0x7f || c == b'"' || c == b'\\')
    };
    if !is_token(name) || bad(value) {
        return None;
    }
    let mut out = format!("{}={}", name, value);
    if let Some(path) = &opts.path {
        if bad(path) {
            return None;
        }
        out.push_str(&format!("; Path={}", path));
    }
    if let Some(domain) = &opts.domain {
        if bad(domain) {
            return None;
        }
        out.push_str(&format!("; Domain={}", domain));
    }
    if let Some(max_age) = opts.max_age {
        out.push_str(&format!("; Max-Age={}", max_age));
    }
    if opts.secure {
        out.push_str("; Secure");
    }
    if opts.http_only {
        out.push_str("; HttpOnly");
    }
    match opts.same_site {
        Some(SameSite::Strict) => out.push_str("; SameSite=Strict"),
        Some(SameSite::Lax) => out.push_str("; SameSite=Lax"),
        Some(SameSite::None) => out.push_str("; SameSite=None"),
        None => {}
    }
    Some(out)
}

// -------------------------------------------------------------- Request

/// Valor capturado por un segmento `{nombre}` de la ruta.
#[derive(Debug, Clone, PartialEq)]
pub enum Param {
    Str(String),
    Int(i64),
}

impl Param {
    pub fn as_str(&self) -> String {
        match self {
            Param::Str(s) => s.clone(),
            Param::Int(n) => n.to_string(),
        }
    }
}

impl From<&Param> for Json {
    fn from(p: &Param) -> Json {
        match p {
            Param::Str(s) => Json::Str(s.clone()),
            Param::Int(n) => Json::Int(*n),
        }
    }
}

/// Peticion HTTP recibida.
#[derive(Debug, Clone)]
pub struct Request {
    /// Metodo tal como llego (`GET`, `POST`...).
    pub method: String,
    /// Ruta sin query (`/api/users/7`).
    pub path: String,
    pub query_string: String,
    /// Pares de la query en orden.
    pub query: Vec<(String, String)>,
    pub headers: Headers,
    pub body: Vec<u8>,
    pub client: SocketAddr,
    /// `HTTP/1.1`, `HTTP/1.0` o `HTTP/0.9`.
    pub version: String,
    /// Campos del trailer de un cuerpo `chunked`.
    pub trailers: Headers,
    /// Valores de los segmentos `{nombre}` de la ruta que coincidio.
    pub path_params: HashMap<String, Param>,
    /// `true` cuando la conexion llego cifrada con TLS.
    pub tls: bool,
    /// Lo negociado en TLS (suite, grupo, ALPN, SNI, certificado del cliente).
    pub tls_info: Option<std::sync::Arc<crate::tls::TlsInfo>>,
}

impl Request {
    /// Construye una peticion (util en tests y para llamar a `App::dispatch`).
    pub fn new(method: &str, target: &str) -> Request {
        let (path, query) = match target.split_once('?') {
            Some((p, q)) => (p, q),
            None => (target, ""),
        };
        Request {
            method: method.to_string(),
            path: if path.is_empty() { "/".into() } else { path.to_string() },
            query_string: query.to_string(),
            query: parse_query_pairs(query),
            headers: Headers::new(),
            body: Vec::new(),
            client: SocketAddr::from(([127, 0, 0, 1], 0)),
            version: HTTP_1_1.to_string(),
            trailers: Headers::new(),
            path_params: HashMap::new(),
            tls: false,
            tls_info: None,
        }
    }

    pub fn with_header(mut self, name: &str, value: &str) -> Request {
        self.headers.append(name, value);
        self
    }

    pub fn with_body(mut self, body: impl Into<Vec<u8>>) -> Request {
        self.body = body.into();
        self
    }

    pub fn with_client(mut self, client: SocketAddr) -> Request {
        self.client = client;
        self
    }

    /// Ultimo valor del parametro de query `name`.
    pub fn query_param(&self, name: &str) -> Option<&str> {
        self.query
            .iter()
            .rev()
            .find(|(k, _)| k == name)
            .map(|(_, v)| v.as_str())
    }

    pub fn header(&self, name: &str) -> Option<&str> {
        self.headers.get(name)
    }

    /// Parametro de ruta como texto.
    pub fn param(&self, name: &str) -> Option<String> {
        self.path_params.get(name).map(Param::as_str)
    }

    /// Parametro de ruta `{name:int}` como entero.
    pub fn param_int(&self, name: &str) -> Option<i64> {
        match self.path_params.get(name)? {
            Param::Int(n) => Some(*n),
            Param::Str(s) => s.parse().ok(),
        }
    }

    /// Cuerpo como texto UTF-8 (los bytes invalidos se reemplazan).
    pub fn text(&self) -> String {
        String::from_utf8_lossy(&self.body).into_owned()
    }

    /// Cuerpo como JSON, o `None` si no es JSON valido.
    pub fn json(&self) -> Option<Json> {
        Json::parse(std::str::from_utf8(&self.body).ok()?).ok()
    }

    /// Cookie `name` de la cabecera `Cookie`.
    pub fn cookie(&self, name: &str) -> Option<String> {
        let joined = self.headers.get_all("cookie").join("; ");
        parse_cookie_header(&joined).remove(name)
    }

    /// IP del cliente en texto.
    pub fn client_ip(&self) -> String {
        self.client.ip().to_string()
    }
}

// ------------------------------------------------------------- Response

/// Fuente de un cuerpo transmitido por partes (NDJSON, SSE, ficheros...).
pub type ChunkStream = Box<dyn Iterator<Item = Vec<u8>> + Send>;

/// Cuerpo de la respuesta: completo en memoria o en streaming.
pub enum Body {
    Full(Vec<u8>),
    Stream(ChunkStream),
}

impl fmt::Debug for Body {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Body::Full(b) => write!(f, "Body::Full({} bytes)", b.len()),
            Body::Stream(_) => write!(f, "Body::Stream(..)"),
        }
    }
}

/// Respuesta HTTP.
#[derive(Debug)]
pub struct Response {
    pub status: u16,
    pub reason: Option<String>,
    pub headers: Headers,
    pub body: Body,
}

impl Response {
    /// Respuesta vacia con `status`. Entra en panico si el estado no esta en
    /// 100..=599: dentro de un handler eso se convierte en un 500.
    pub fn new(status: u16) -> Response {
        assert!(
            (100..=599).contains(&status),
            "HTTP response status must be between 100 and 599"
        );
        Response {
            status,
            reason: None,
            headers: Headers::new(),
            body: Body::Full(Vec::new()),
        }
    }

    pub fn bytes(status: u16, body: impl Into<Vec<u8>>, content_type: &str) -> Response {
        let mut r = Response::new(status);
        r.headers.set("Content-Type", content_type);
        r.body = Body::Full(body.into());
        r
    }

    pub fn text(text: impl Into<String>) -> Response {
        Response::bytes(200, text.into().into_bytes(), "text/plain; charset=utf-8")
    }

    pub fn html(html: impl Into<String>) -> Response {
        Response::bytes(200, html.into().into_bytes(), "text/html; charset=utf-8")
    }

    pub fn json(value: &Json) -> Response {
        Response::bytes(200, value.dump().into_bytes(), "application/json; charset=utf-8")
    }

    /// Cuerpo transmitido por partes; HTTP/1.1 usa `Transfer-Encoding: chunked`.
    pub fn stream<I>(chunks: I, content_type: &str) -> Response
    where
        I: Iterator<Item = Vec<u8>> + Send + 'static,
    {
        let mut r = Response::new(200);
        if !content_type.is_empty() {
            r.headers.set("Content-Type", content_type);
        }
        r.body = Body::Stream(Box::new(chunks));
        r
    }

    /// Redireccion con `Location`.
    pub fn redirect(location: &str, status: u16) -> Response {
        let reason = crate::http::status_reason(status);
        Response::text(reason).status(status).header("Location", location)
    }

    /// Cambia el estado (encadenable).
    pub fn status(mut self, status: u16) -> Response {
        assert!(
            (100..=599).contains(&status),
            "HTTP response status must be between 100 and 599"
        );
        self.status = status;
        self
    }

    /// Fija una cabecera (encadenable). Entra en panico si el nombre no es un
    /// token o el valor contiene CR/LF/NUL.
    pub fn header(mut self, name: &str, value: &str) -> Response {
        assert!(is_token(name), "invalid header name: {name:?}");
        assert!(is_valid_header_value(value), "invalid header value for {name}");
        self.headers.set(name, value);
        self
    }

    /// Anade un `Set-Cookie` (encadenable).
    pub fn cookie(mut self, name: &str, value: &str, opts: &CookieOptions) -> Response {
        let cookie = build_set_cookie(name, value, opts).expect("invalid cookie");
        self.headers.append("Set-Cookie", cookie);
        self
    }

    /// Bytes del cuerpo si no es streaming.
    pub fn body_bytes(&self) -> Option<&[u8]> {
        match &self.body {
            Body::Full(b) => Some(b),
            Body::Stream(_) => None,
        }
    }

    /// Cuerpo como texto (vacio si es streaming).
    pub fn body_text(&self) -> String {
        self.body_bytes()
            .map(|b| String::from_utf8_lossy(b).into_owned())
            .unwrap_or_default()
    }

    pub fn is_stream(&self) -> bool {
        matches!(self.body, Body::Stream(_))
    }
}

/// Lo que puede devolver un handler: se convierte en `Response`.
pub trait IntoResponse {
    fn into_response(self) -> Response;
}

impl IntoResponse for Response {
    fn into_response(self) -> Response {
        self
    }
}
impl IntoResponse for Json {
    fn into_response(self) -> Response {
        Response::json(&self)
    }
}
impl IntoResponse for String {
    fn into_response(self) -> Response {
        Response::text(self)
    }
}
impl IntoResponse for &'static str {
    fn into_response(self) -> Response {
        Response::text(self)
    }
}
impl IntoResponse for () {
    fn into_response(self) -> Response {
        Response::text("")
    }
}
impl<T: IntoResponse> IntoResponse for (u16, T) {
    fn into_response(self) -> Response {
        let mut r = self.1.into_response();
        r.status = self.0;
        r
    }
}
impl<T: IntoResponse, E: IntoResponse> IntoResponse for Result<T, E> {
    fn into_response(self) -> Response {
        match self {
            Ok(v) => v.into_response(),
            Err(e) => e.into_response(),
        }
    }
}

/// Frase de estado estandar.
pub fn status_reason(code: u16) -> &'static str {
    match code {
        100 => "Continue",
        101 => "Switching Protocols",
        102 => "Processing",
        103 => "Early Hints",
        200 => "OK",
        201 => "Created",
        202 => "Accepted",
        203 => "Non-Authoritative Information",
        204 => "No Content",
        205 => "Reset Content",
        206 => "Partial Content",
        207 => "Multi-Status",
        208 => "Already Reported",
        226 => "IM Used",
        300 => "Multiple Choices",
        301 => "Moved Permanently",
        302 => "Found",
        303 => "See Other",
        304 => "Not Modified",
        305 => "Use Proxy",
        307 => "Temporary Redirect",
        308 => "Permanent Redirect",
        400 => "Bad Request",
        401 => "Unauthorized",
        402 => "Payment Required",
        403 => "Forbidden",
        404 => "Not Found",
        405 => "Method Not Allowed",
        406 => "Not Acceptable",
        407 => "Proxy Authentication Required",
        408 => "Request Timeout",
        409 => "Conflict",
        410 => "Gone",
        411 => "Length Required",
        412 => "Precondition Failed",
        413 => "Payload Too Large",
        414 => "URI Too Long",
        415 => "Unsupported Media Type",
        416 => "Range Not Satisfiable",
        417 => "Expectation Failed",
        418 => "I'm a teapot",
        421 => "Misdirected Request",
        422 => "Unprocessable Entity",
        423 => "Locked",
        424 => "Failed Dependency",
        425 => "Too Early",
        426 => "Upgrade Required",
        428 => "Precondition Required",
        429 => "Too Many Requests",
        431 => "Request Header Fields Too Large",
        451 => "Unavailable For Legal Reasons",
        500 => "Internal Server Error",
        501 => "Not Implemented",
        502 => "Bad Gateway",
        503 => "Service Unavailable",
        504 => "Gateway Timeout",
        505 => "HTTP Version Not Supported",
        506 => "Variant Also Negotiates",
        507 => "Insufficient Storage",
        508 => "Loop Detected",
        510 => "Not Extended",
        511 => "Network Authentication Required",
        _ => "Unknown",
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn query_parsing() {
        let q = parse_query_pairs("a=1&b=x+y&c=%C3%A1&d&a=2&e=%ZZ");
        assert_eq!(q[1], ("b".into(), "x y".into()));
        assert_eq!(q[2], ("c".into(), "á".into()));
        assert_eq!(q[3], ("d".into(), "".into()));
        assert_eq!(q[5], ("e".into(), "%ZZ".into()));
        let r = Request::new("GET", "/x?a=1&a=2");
        assert_eq!(r.query_param("a"), Some("2"));
        assert_eq!(percent_decode("100%", false), "100%");
    }

    #[test]
    fn headers_case_insensitive() {
        let mut h = Headers::new();
        h.set("Content-Type", "a");
        h.set("content-type", "b");
        assert_eq!(h.get("CONTENT-TYPE"), Some("b"));
        assert_eq!(h.len(), 1);
        h.append("Set-Cookie", "x=1");
        h.append("Set-Cookie", "y=2");
        assert_eq!(h.get_all("set-cookie").len(), 2);
        h.set("Connection", "keep-alive, Upgrade");
        assert!(h.has_token("connection", "upgrade"));
    }

    #[test]
    fn cookies() {
        let c = parse_cookie_header("a=1; b=\"two\"; bad name=3");
        assert_eq!(c.get("b").map(String::as_str), Some("two"));
        assert!(!c.contains_key("bad name"));
        let opts = CookieOptions {
            path: Some("/".into()),
            max_age: Some(60),
            http_only: true,
            same_site: Some(SameSite::Lax),
            ..Default::default()
        };
        assert_eq!(
            build_set_cookie("s", "v", &opts).unwrap(),
            "s=v; Path=/; Max-Age=60; HttpOnly; SameSite=Lax"
        );
        assert!(build_set_cookie("s", "a;b", &opts).is_none());
    }

    #[test]
    #[should_panic]
    fn header_injection_panics() {
        let _ = Response::text("x").header("X-A", "a\r\nInjected: 1");
    }
}
