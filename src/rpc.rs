//! Llamadas servicio a servicio con cuerpo binario compacto (CBOR).
//!
//! Entre servicios nadie lee el payload, asi que
//! no hace falta escribirlo como texto: la llamada viaja como CBOR
//! (RFC 8949), el handler recibe el valor ya decodificado y su resultado se
//! codifica igual. JSON sigue disponible como codec para depurar.
//!
//! Servidor:
//!
//! ```no_run
//! use wsbuilder::{cbor_map, App, Request, RpcError};
//! use wsbuilder::cbor::Cbor;
//!
//! let mut app = App::new();
//! app.rpc("/users.get", |_req: &Request, payload: Cbor| {
//!     let id = payload.get("id").and_then(Cbor::as_i64).ok_or_else(|| RpcError::new("id is required"))?;
//!     Ok(cbor_map! { "id" => id, "name" => "Ada" })
//! });
//! ```
//!
//! Cliente:
//!
//! ```no_run
//! use wsbuilder::{cbor_map, RpcClient};
//! let users = RpcClient::new("http://127.0.0.1:8765").unwrap();
//! let user = users.call("/users.get", cbor_map! { "id" => 7 }).unwrap();
//! ```
//!
//! Un handler devuelve [`RpcError`] para responder con un error
//! estructurado (`{"error": {"code", "message", "details"}}`), que el cliente
//! vuelve a levantar con el mismo codigo y detalles.
//!
//! Transporte: con `https://` el cliente va por HTTP/3 sobre QUIC
//! ([`crate::http3_client::Http3Client`]); con `http://`,
//! o forzandolo con [`RpcClient::with_transport`], por HTTP/1.1 keep-alive
//! con el cliente propio ([`crate::client::HttpClient`]).

use std::fmt;
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, OnceLock};
use std::time::Duration;

use crate::cbor::{self, Cbor, CborError};
use crate::client::{ClientError, Connector, HttpClient};
use crate::http::{Headers, Request, Response};
use crate::json::Json;
use crate::logs::Logger;
use crate::workers::panic_message;

pub const CBOR_MEDIA_TYPE: &str = "application/cbor";
pub const JSON_MEDIA_TYPE: &str = "application/json";
pub const DEFAULT_TIMEOUT_SECONDS: f64 = 10.0;
pub const DEFAULT_MAX_RESPONSE_BYTES: usize = 64 * 1024 * 1024;
pub const TRANSPORT_HTTP1: &str = "http1";
pub const TRANSPORT_HTTP3: &str = "http3";

/// Como un payload se vuelve bytes y vuelta.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Codec {
    Cbor,
    Json,
}

impl Codec {
    /// Por nombre (`"cbor"`, `"json"`) o por media type.
    pub fn get(name: &str) -> Option<Codec> {
        let key = name.split(';').next().unwrap_or("").trim().to_ascii_lowercase();
        match key.as_str() {
            "cbor" | CBOR_MEDIA_TYPE => Some(Codec::Cbor),
            "json" | JSON_MEDIA_TYPE => Some(Codec::Json),
            _ => None,
        }
    }

    /// Solo por media type (para `Content-Type`).
    pub fn for_media_type(value: &str) -> Option<Codec> {
        let key = value.split(';').next().unwrap_or("").trim().to_ascii_lowercase();
        match key.as_str() {
            CBOR_MEDIA_TYPE => Some(Codec::Cbor),
            JSON_MEDIA_TYPE => Some(Codec::Json),
            _ => None,
        }
    }

    pub fn name(&self) -> &'static str {
        match self {
            Codec::Cbor => "cbor",
            Codec::Json => "json",
        }
    }

    pub fn media_type(&self) -> &'static str {
        match self {
            Codec::Cbor => CBOR_MEDIA_TYPE,
            Codec::Json => JSON_MEDIA_TYPE,
        }
    }

    pub fn content_type(&self) -> &'static str {
        match self {
            Codec::Cbor => CBOR_MEDIA_TYPE,
            Codec::Json => "application/json; charset=utf-8",
        }
    }

    pub fn encode(&self, value: &Cbor) -> Result<Vec<u8>, CborError> {
        match self {
            Codec::Cbor => cbor::to_vec(value),
            Codec::Json => Ok(value.to_json()?.dump().into_bytes()),
        }
    }

    pub fn decode(&self, data: &[u8]) -> Result<Cbor, CborError> {
        match self {
            Codec::Cbor => cbor::from_slice(data),
            Codec::Json => {
                let text = std::str::from_utf8(data).map_err(|e| CborError::Decode(format!("invalid JSON: {e}")))?;
                Json::parse(text)
                    .map(Cbor::from)
                    .map_err(|e| CborError::Decode(format!("invalid JSON: {e}")))
            }
        }
    }
}

/// Una llamada que fallo de un modo que el llamador debe conocer.
///
/// Devuelta por un handler, se vuelve una respuesta con `status` y cuerpo
/// `{"error": {"code", "message", "details"}}`; en el cliente se reconstruye
/// desde ese cuerpo.
#[derive(Clone, Debug, PartialEq)]
pub struct RpcError {
    pub message: String,
    pub code: String,
    pub status: u16,
    pub details: Option<Cbor>,
}

impl RpcError {
    /// Error con codigo `"error"` y estado 400.
    pub fn new(message: impl Into<String>) -> RpcError {
        RpcError {
            message: message.into(),
            code: "error".into(),
            status: 400,
            details: None,
        }
    }

    pub fn code(mut self, code: impl Into<String>) -> RpcError {
        self.code = code.into();
        self
    }

    /// Estado HTTP del error; entra en panico fuera de 400..=599.
    pub fn status(mut self, status: u16) -> RpcError {
        assert!(
            (400..=599).contains(&status),
            "an RPC error status must be between 400 and 599"
        );
        self.status = status;
        self
    }

    pub fn details(mut self, details: impl Into<Cbor>) -> RpcError {
        self.details = Some(details.into());
        self
    }

    /// `{"error": {"code", "message", "details"?}}`.
    pub fn to_payload(&self) -> Cbor {
        let mut error = crate::cbor_map! { "code" => self.code.as_str(), "message" => self.message.as_str() };
        if let Some(details) = &self.details {
            error.insert("details", details.clone());
        }
        crate::cbor_map! { "error" => error }
    }
}

impl fmt::Display for RpcError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{} ({}, HTTP {})", self.message, self.code, self.status)
    }
}

impl std::error::Error for RpcError {}

/// Lo que puede devolver un handler RPC: un valor a codificar o una
/// `Response` que pasa intacta.
pub enum RpcReply {
    Value(Cbor),
    Response(Response),
}

/// Conversion a [`RpcReply`].
pub trait IntoRpcReply {
    fn into_rpc_reply(self) -> RpcReply;
}

impl IntoRpcReply for Cbor {
    fn into_rpc_reply(self) -> RpcReply {
        RpcReply::Value(self)
    }
}

impl IntoRpcReply for Json {
    fn into_rpc_reply(self) -> RpcReply {
        RpcReply::Value(Cbor::from(self))
    }
}

impl IntoRpcReply for Response {
    fn into_rpc_reply(self) -> RpcReply {
        RpcReply::Response(self)
    }
}

impl IntoRpcReply for () {
    fn into_rpc_reply(self) -> RpcReply {
        RpcReply::Value(Cbor::Null)
    }
}

/// Logger que la app asigna al congelarse (las rutas RPC se registran antes
/// de `enable_logs`).
pub type LoggerSlot = Arc<OnceLock<Arc<Logger>>>;

fn reply_codec(request: &Request, request_codec: Option<Codec>, default: Codec) -> Codec {
    let accept = request.headers.get_or_empty("accept").to_ascii_lowercase();
    if accept.contains(CBOR_MEDIA_TYPE) {
        Codec::Cbor
    } else if accept.contains(JSON_MEDIA_TYPE) {
        Codec::Json
    } else {
        request_codec.unwrap_or(default)
    }
}

fn encoded(codec: Codec, payload: &Cbor, status: u16) -> Result<Response, CborError> {
    let body = codec.encode(payload)?;
    Ok(Response::bytes(status, body, codec.content_type()))
}

fn error_response(codec: Codec, error: &RpcError) -> Response {
    encoded(codec, &error.to_payload(), error.status).unwrap_or_else(|_| {
        // Los detalles no se pudieron codificar con este codec: sin ellos.
        let bare = RpcError {
            details: None,
            ..error.clone()
        };
        encoded(codec, &bare.to_payload(), error.status).expect("a plain error payload always encodes")
    })
}

/// Envuelve `handler(request, payload)` como handler de ruta.
///
/// El cuerpo se decodifica con el codec que nombra su `Content-Type` (CBOR
/// o JSON); un cuerpo vacio es `Null`. La respuesta usa el codec que pide
/// `Accept`, si no el de la peticion, si no `default_codec`. Un panico del
/// handler se vuelve un error `internal` (500) codificado.
pub fn rpc_endpoint<F, R>(
    handler: F,
    default_codec: Codec,
    logger: LoggerSlot,
) -> impl Fn(&Request) -> Response + Send + Sync + 'static
where
    F: Fn(&Request, Cbor) -> Result<R, RpcError> + Send + Sync + 'static,
    R: IntoRpcReply,
{
    move |request: &Request| {
        let log_error = |event: &str, message: String| match logger.get() {
            Some(l) => l.error(event, &message),
            None => eprintln!("[rpc] {message}"),
        };
        let content_type = request.headers.get_or_empty("content-type");
        let request_codec = Codec::for_media_type(content_type);
        let codec = reply_codec(request, request_codec, default_codec);
        let payload = if request.body.is_empty() {
            Cbor::Null
        } else {
            let Some(request_codec) = request_codec else {
                let shown = if content_type.is_empty() {
                    "(none)"
                } else {
                    content_type
                };
                return error_response(
                    codec,
                    &RpcError::new(format!(
                        "unsupported Content-Type '{shown}'; send {CBOR_MEDIA_TYPE} or {JSON_MEDIA_TYPE}"
                    ))
                    .code("unsupported_media_type")
                    .status(415),
                );
            };
            match request_codec.decode(&request.body) {
                Ok(value) => value,
                Err(e) => {
                    let detail = match e {
                        CborError::Decode(m) | CborError::Encode(m) => m,
                    };
                    return error_response(
                        codec,
                        &RpcError::new(format!("undecodable payload: {detail}")).code("bad_payload"),
                    );
                }
            }
        };
        let internal = || RpcError::new("Internal Server Error").code("internal").status(500);
        let result = match catch_unwind(AssertUnwindSafe(|| handler(request, payload))) {
            Ok(Ok(reply)) => reply.into_rpc_reply(),
            Ok(Err(error)) => return error_response(codec, &error),
            Err(p) => {
                log_error("rpc", format!("handler error {}: {}", request.path, panic_message(&*p)));
                return error_response(codec, &internal());
            }
        };
        match result {
            RpcReply::Response(response) => response,
            RpcReply::Value(value) => match encoded(codec, &value, 200) {
                Ok(response) => response,
                Err(e) => {
                    log_error("rpc", format!("cannot encode the result of {}: {e}", request.path));
                    error_response(
                        codec,
                        &RpcError::new("the result could not be encoded")
                            .code("internal")
                            .status(500),
                    )
                }
            },
        }
    }
}

// ------------------------------------------------------------------ client

/// Por que fallo una llamada desde el cliente.
#[derive(Clone, Debug, PartialEq)]
pub enum CallError {
    /// El servicio respondio con un error estructurado (o un estado >= 400).
    Rpc(RpcError),
    /// No llego respuesta: conexion, plazo o respuesta rota.
    Transport(String),
}

impl fmt::Display for CallError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            CallError::Rpc(e) => write!(f, "{e}"),
            CallError::Transport(m) => write!(f, "transport error: {m}"),
        }
    }
}

impl std::error::Error for CallError {}

impl From<ClientError> for CallError {
    fn from(e: ClientError) -> CallError {
        CallError::Transport(e.to_string())
    }
}

/// Llamadas a los endpoints RPC de un servicio.
pub struct RpcClient {
    pub base_url: String,
    pub codec: Codec,
    pub timeout: Duration,
    /// Cabeceras extra en cada llamada.
    pub headers: Headers,
    http: HttpClient,
    h3: Option<crate::http3_client::Http3Client>,
    h3_tls: crate::tls::TlsClientConfig,
    server_name: Option<String>,
    max_response_bytes: usize,
    calls: AtomicU64,
    bytes_sent: AtomicU64,
    bytes_received: AtomicU64,
}

impl RpcClient {
    /// Cliente para `base_url` (`http://host:port[/prefijo]` o `https://`)
    /// con CBOR. `https://` va por HTTP/3 con el almacen de CA del sistema;
    /// [`RpcClient::with_tls`] cambia las raices o anade mTLS.
    pub fn new(base_url: &str) -> Result<RpcClient, CallError> {
        let http = HttpClient::new(base_url)?;
        let mut http = http;
        http.max_response_bytes = DEFAULT_MAX_RESPONSE_BYTES;
        http.user_agent = "wsbuilder-rpc".into();
        let https = http.url().scheme == "https";
        let mut client = RpcClient {
            base_url: base_url.trim_end_matches('/').to_string(),
            codec: Codec::Cbor,
            timeout: Duration::from_secs_f64(DEFAULT_TIMEOUT_SECONDS),
            headers: Headers::new(),
            http,
            h3: None,
            h3_tls: crate::tls::TlsClientConfig::default(),
            server_name: None,
            max_response_bytes: DEFAULT_MAX_RESPONSE_BYTES,
            calls: AtomicU64::new(0),
            bytes_sent: AtomicU64::new(0),
            bytes_received: AtomicU64::new(0),
        };
        if https {
            client.rebuild_h3();
        }
        Ok(client)
    }

    fn rebuild_h3(&mut self) {
        let url = self.http.url();
        let mut client = crate::http3_client::Http3Client::new(&url.host, url.port, self.h3_tls.clone())
            .with_max_response_bytes(self.max_response_bytes);
        if let Some(name) = &self.server_name {
            client = client.with_server_name(name);
        }
        self.h3 = Some(client);
    }

    /// `"http1"` o `"http3"`; HTTP/3 exige `https://`.
    pub fn with_transport(mut self, transport: &str) -> Result<RpcClient, CallError> {
        match transport.to_ascii_lowercase().as_str() {
            TRANSPORT_HTTP1 => self.h3 = None,
            TRANSPORT_HTTP3 => {
                if self.http.url().scheme != "https" {
                    return Err(CallError::Transport(
                        "HTTP/3 is always encrypted: use an https:// base_url".into(),
                    ));
                }
                self.rebuild_h3();
            }
            _ => return Err(CallError::Transport("transport must be 'http1' or 'http3'".into())),
        }
        Ok(self)
    }

    /// Configuracion TLS (raices, mTLS, grupos) para cualquier transporte.
    pub fn with_tls(mut self, config: crate::tls::TlsClientConfig) -> RpcClient {
        self.h3_tls = config.clone();
        self.http = self.http.with_tls(config);
        if self.h3.is_some() {
            self.rebuild_h3();
        }
        self
    }

    /// Nombre a verificar en el certificado cuando difiere del host.
    pub fn with_server_name(mut self, name: &str) -> RpcClient {
        self.server_name = Some(name.to_string());
        self.http = self.http.with_server_name(name);
        if self.h3.is_some() {
            self.rebuild_h3();
        }
        self
    }

    pub fn transport(&self) -> &'static str {
        if self.h3.is_some() {
            TRANSPORT_HTTP3
        } else {
            TRANSPORT_HTTP1
        }
    }

    pub fn with_codec(mut self, codec: Codec) -> RpcClient {
        self.codec = codec;
        self
    }

    pub fn with_timeout(mut self, timeout: Duration) -> RpcClient {
        self.timeout = timeout;
        self
    }

    pub fn with_header(mut self, name: &str, value: &str) -> RpcClient {
        self.headers.set(name, value);
        self
    }

    pub fn with_max_response_bytes(mut self, limit: usize) -> RpcClient {
        self.http.max_response_bytes = limit;
        self.max_response_bytes = limit;
        if self.h3.is_some() {
            self.rebuild_h3();
        }
        self
    }

    /// Conector TCP propio (TLS, pruebas); fuerza HTTP/1.1.
    pub fn with_connector(mut self, connector: Connector) -> RpcClient {
        self.http = self.http.with_connector(connector);
        self.h3 = None;
        self
    }

    /// Llama a `path` con `payload` y devuelve el resultado decodificado.
    pub fn call(&self, path: &str, payload: impl Into<Cbor>) -> Result<Cbor, CallError> {
        self.call_with(path, payload.into(), &Headers::new(), None)
    }

    /// Como [`RpcClient::call`], con cabeceras y plazo propios.
    pub fn call_with(
        &self,
        path: &str,
        payload: Cbor,
        headers: &Headers,
        timeout: Option<Duration>,
    ) -> Result<Cbor, CallError> {
        let target = if path.starts_with('/') {
            path.to_string()
        } else {
            format!("/{path}")
        };
        let body = if payload.is_null() {
            Vec::new()
        } else {
            self.codec
                .encode(&payload)
                .map_err(|e| CallError::Transport(format!("cannot encode the payload: {e}")))?
        };
        let mut request_headers = Headers::new();
        request_headers.set("Accept", self.codec.media_type());
        if !body.is_empty() {
            request_headers.set("Content-Type", self.codec.content_type());
        }
        for (k, v) in self.headers.iter().chain(headers.iter()) {
            request_headers.set(k, v);
        }
        let wait = timeout.unwrap_or(self.timeout);
        let (status, response_headers, response_body) = match &self.h3 {
            Some(h3) => {
                let path = format!("{}{target}", self.http.url().path);
                let fields: Vec<(&str, &str)> = request_headers.iter().collect();
                let r = h3
                    .request("POST", &path, &fields, &body, Some(wait))
                    .map_err(|e| CallError::Transport(e.0))?;
                (r.status, r.headers, r.body)
            }
            None => {
                let r = self.http.request("POST", &target, &request_headers, &body, wait)?;
                (r.status, r.headers, r.body)
            }
        };
        self.calls.fetch_add(1, Ordering::Relaxed);
        self.bytes_sent.fetch_add(body.len() as u64, Ordering::Relaxed);
        self.bytes_received
            .fetch_add(response_body.len() as u64, Ordering::Relaxed);
        decode_reply(status, response_headers.get("content-type"), &response_body, &target)
    }

    /// Cierra las conexiones.
    pub fn close(&self) {
        self.http.close();
        if let Some(h3) = &self.h3 {
            h3.close();
        }
    }

    pub fn describe(&self) -> Json {
        crate::obj! {
            "base_url" => self.base_url.as_str(),
            "transport" => self.transport(),
            "codec" => self.codec.name(),
            "calls" => self.calls.load(Ordering::Relaxed),
            "bytes_sent" => self.bytes_sent.load(Ordering::Relaxed),
            "bytes_received" => self.bytes_received.load(Ordering::Relaxed),
        }
    }
}

fn error_status(status: u16) -> u16 {
    if (400..=599).contains(&status) {
        status
    } else {
        502
    }
}

fn decode_reply(status: u16, content_type: Option<&str>, data: &[u8], target: &str) -> Result<Cbor, CallError> {
    let codec = content_type.and_then(Codec::for_media_type);
    let mut result = Cbor::Null;
    if !data.is_empty() {
        let Some(codec) = codec else {
            if status >= 400 {
                let text: String = String::from_utf8_lossy(data).chars().take(500).collect();
                return Err(CallError::Rpc(RpcError {
                    message: if text.is_empty() {
                        format!("HTTP {status}")
                    } else {
                        text
                    },
                    code: "http_error".into(),
                    status: error_status(status),
                    details: None,
                }));
            }
            return Err(CallError::Transport(format!(
                "{target}: unexpected Content-Type {:?}",
                content_type.unwrap_or("")
            )));
        };
        result = codec
            .decode(data)
            .map_err(|e| CallError::Transport(format!("{target}: undecodable response: {e}")))?;
    }
    if status >= 400 {
        if let Some(error @ Cbor::Map(_)) = result.get("error") {
            return Err(CallError::Rpc(RpcError {
                message: error
                    .get("message")
                    .map(|m| m.as_str().map(str::to_string).unwrap_or_else(|| m.to_string()))
                    .unwrap_or_else(|| format!("HTTP {status}")),
                code: error
                    .get("code")
                    .map(|c| c.as_str().map(str::to_string).unwrap_or_else(|| c.to_string()))
                    .unwrap_or_else(|| "error".into()),
                status: error_status(status),
                details: error.get("details").cloned(),
            }));
        }
        return Err(CallError::Rpc(RpcError {
            message: format!("HTTP {status}"),
            code: "http_error".into(),
            status: error_status(status),
            details: None,
        }));
    }
    if !(200..300).contains(&status) {
        return Err(CallError::Transport(format!("{target}: unexpected status {status}")));
    }
    Ok(result)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn endpoint() -> impl Fn(&Request) -> Response {
        rpc_endpoint(
            |_r: &Request, payload: Cbor| -> Result<Cbor, RpcError> {
                match payload.get("op").and_then(Cbor::as_str) {
                    Some("echo") => Ok(payload),
                    Some("fail") => Err(RpcError::new("nope").code("denied").status(403).details(vec![1, 2])),
                    Some("boom") => panic!("explota"),
                    Some("bytes") => Ok(Cbor::bytes(vec![1, 2, 3])),
                    _ => Ok(Cbor::Null),
                }
            },
            Codec::Cbor,
            Arc::new(OnceLock::new()),
        )
    }

    fn post(body: Vec<u8>, content_type: &str, accept: &str) -> Request {
        let mut r = Request::new("POST", "/rpc").with_body(body);
        if !content_type.is_empty() {
            r = r.with_header("Content-Type", content_type);
        }
        if !accept.is_empty() {
            r = r.with_header("Accept", accept);
        }
        r
    }

    fn reply(response: &Response) -> Result<Cbor, CallError> {
        let crate::http::Body::Full(body) = &response.body else {
            panic!("stream body")
        };
        decode_reply(response.status, response.headers.get("content-type"), body, "/rpc")
    }

    #[test]
    fn negotiates_codecs_and_maps_errors() {
        let ep = endpoint();
        let payload = crate::cbor_map! { "op" => "echo", "n" => 5 };
        let r = ep(&post(cbor::to_vec(&payload).unwrap(), CBOR_MEDIA_TYPE, ""));
        assert_eq!(r.headers.get("content-type"), Some(CBOR_MEDIA_TYPE));
        assert_eq!(reply(&r).unwrap(), payload);

        // JSON in, CBOR out because Accept asks for it.
        let r = ep(&post(
            br#"{"op":"echo","n":5}"#.to_vec(),
            "application/json",
            CBOR_MEDIA_TYPE,
        ));
        assert_eq!(r.headers.get("content-type"), Some(CBOR_MEDIA_TYPE));
        assert_eq!(reply(&r).unwrap(), payload);

        // JSON in, JSON out.
        let r = ep(&post(
            br#"{"op":"echo"}"#.to_vec(),
            "application/json; charset=utf-8",
            "",
        ));
        assert_eq!(r.headers.get("content-type"), Some("application/json; charset=utf-8"));

        let r = ep(&post(br#"{"op":"fail"}"#.to_vec(), "application/json", ""));
        assert_eq!(r.status, 403);
        assert_eq!(
            reply(&r).unwrap_err(),
            CallError::Rpc(RpcError::new("nope").code("denied").status(403).details(vec![1, 2]))
        );

        let r = ep(&post(
            cbor::to_vec(&crate::cbor_map! { "op" => "boom" }).unwrap(),
            CBOR_MEDIA_TYPE,
            "",
        ));
        assert_eq!(r.status, 500);
        let CallError::Rpc(e) = reply(&r).unwrap_err() else {
            panic!()
        };
        assert_eq!(e.code, "internal");

        // Bytes cannot be JSON: a 500 instead of a broken body.
        let r = ep(&post(br#"{"op":"bytes"}"#.to_vec(), "application/json", ""));
        assert_eq!(r.status, 500);

        let r = ep(&post(b"hola".to_vec(), "text/plain", ""));
        assert_eq!(r.status, 415);
        assert_eq!(r.headers.get("content-type"), Some(CBOR_MEDIA_TYPE));
        let r = ep(&post(vec![0x82, 0x01], CBOR_MEDIA_TYPE, ""));
        assert_eq!(r.status, 400);
        let CallError::Rpc(e) = reply(&r).unwrap_err() else {
            panic!()
        };
        assert_eq!(e.code, "bad_payload");

        // Empty body is Null.
        let r = ep(&post(Vec::new(), "", ""));
        assert_eq!((r.status, reply(&r).unwrap()), (200, Cbor::Null));
    }

    #[test]
    fn client_side_decoding() {
        assert!(matches!(
            decode_reply(502, Some("text/html"), b"<h1>bad gateway</h1>", "/x"),
            Err(CallError::Rpc(RpcError { status: 502, .. }))
        ));
        assert!(matches!(
            decode_reply(200, Some("text/html"), b"x", "/x"),
            Err(CallError::Transport(_))
        ));
        assert!(matches!(
            decode_reply(302, None, b"", "/x"),
            Err(CallError::Transport(_))
        ));
        assert_eq!(decode_reply(204, None, b"", "/x").unwrap(), Cbor::Null);
        assert_eq!(Codec::get("application/cbor; x=1"), Some(Codec::Cbor));
        assert_eq!(Codec::get("JSON"), Some(Codec::Json));
        assert_eq!(Codec::get("xml"), None);
    }
}
