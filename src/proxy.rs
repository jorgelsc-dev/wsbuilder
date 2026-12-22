//! ProxyI: proxy inverso con reglas tipo vhost/location y balanceo.
//!
//! * Reglas por host (glob, contiene, regex), ruta (exacta, prefijo con
//!   limite de segmento, contiene, regex), metodos y cabeceras, ordenadas por
//!   prioridad y especificidad, con una regla por defecto.
//! * 13 estrategias de balanceo (round robin, ponderado suave, menos
//!   conexiones/latencia/peticiones/bytes, hash de IP o de clave, primero
//!   disponible, dos opciones aleatorias, "best"...).
//! * Metricas por proxy, regla y destino con media, desviacion,
//!   incertidumbre e intervalo al 95 % (Welford), snapshot JSON, stream
//!   NDJSON y dashboard HTML protegidos por [`EndpointGuard`].
//! * Reenvio seguro: quita cabeceras hop-by-hop (y las nombradas en
//!   `Connection`), reconstruye `X-Forwarded-*` desde el par real, rechaza
//!   segmentos `.`/`..` (tambien codificados), limita cuerpos y tiempos, y
//!   retransmite en streaming los cuerpos sin longitud o SSE.
//!
//! ```no_run
//! use std::sync::Arc;
//! use wsbuilder::proxy::ProxyI;
//! use wsbuilder::{App, Request};
//!
//! let proxy = Arc::new(ProxyI::new("edge"));
//! proxy.vhost(&["api.example.local"]).name("api").location("/api")
//!     .upstream("http://127.0.0.1:9001").upstream("http://127.0.0.1:9002")
//!     .build().unwrap();
//! let mut app = App::new();
//! proxy.install(&mut app);
//! let p = Arc::clone(&proxy);
//! app.fallback(move |r: &Request| p.dispatch(r));
//! ```

use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, RwLock};
use std::thread;
use std::time::{Duration, Instant};

use crate::access::{stream_query, EndpointGuard};
use crate::app::App;
use crate::client::{ClientError, HttpClient, ResponseBody, SendOptions};
use crate::crypto::{random_bytes, sha256};
use crate::http::{Body, Headers, Request, Response};
use crate::json::Json;
use crate::obj;
use crate::regex::Regex;
use crate::security::{canonical_ip, glob_match};
use crate::timeutil::{now_unix, round_to};

pub const DEFAULT_STREAM_POINTS: usize = 5;
pub const DEFAULT_MAX_REQUEST_BODY_BYTES: usize = 8 * 1024 * 1024;
/// Cuerpo con buffer mas grande; uno mayor se responde 502.
pub const DEFAULT_MAX_RESPONSE_BYTES: usize = 16 * 1024 * 1024;
/// Tiempo total para leer un cuerpo con buffer.
pub const DEFAULT_RESPONSE_TIMEOUT_SECONDS: f64 = 30.0;
pub const DEFAULT_DASHBOARD_PATH: &str = "/__proxyi__";
pub const DEFAULT_METRICS_PATH: &str = "/__proxyi__/metrics";
pub const DEFAULT_STREAM_PATH: &str = "/__proxyi__/metrics/stream";

const HOP_BY_HOP_HEADERS: [&str; 10] = [
    "connection",
    "keep-alive",
    "proxy-connection",
    "proxy-authenticate",
    "proxy-authorization",
    "te",
    "trailer",
    "trailers",
    "transfer-encoding",
    "upgrade",
];
const FORWARDED_REQUEST_HEADERS: [&str; 5] = [
    "forwarded",
    "x-forwarded-for",
    "x-forwarded-host",
    "x-forwarded-port",
    "x-forwarded-proto",
];
const SENSITIVE_HEADER_NAMES: [&str; 6] = [
    "authorization",
    "cookie",
    "proxy-authorization",
    "set-cookie",
    "x-api-key",
    "x-auth-token",
];
const REDACTED_HEADER_VALUE: &str = "[REDACTED]";

// ---------------------------------------------------------------- balance

/// Estrategia de balanceo de una regla.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Balance {
    RoundRobin,
    WeightedRoundRobin,
    Random,
    LeastConnections,
    LeastResponseTime,
    LeastRequests,
    LeastBytesIn,
    LeastBytesOut,
    IpHash,
    ConsistentHash,
    FirstAvailable,
    PowerOfTwoChoices,
    Best,
}

impl Balance {
    pub const ALL: [Balance; 13] = [
        Balance::RoundRobin,
        Balance::WeightedRoundRobin,
        Balance::Random,
        Balance::LeastConnections,
        Balance::LeastResponseTime,
        Balance::LeastRequests,
        Balance::LeastBytesIn,
        Balance::LeastBytesOut,
        Balance::IpHash,
        Balance::ConsistentHash,
        Balance::FirstAvailable,
        Balance::PowerOfTwoChoices,
        Balance::Best,
    ];

    pub fn as_str(&self) -> &'static str {
        match self {
            Balance::RoundRobin => "round_robin",
            Balance::WeightedRoundRobin => "weighted_round_robin",
            Balance::Random => "random",
            Balance::LeastConnections => "least_connections",
            Balance::LeastResponseTime => "least_response_time",
            Balance::LeastRequests => "least_requests",
            Balance::LeastBytesIn => "least_bytes_in",
            Balance::LeastBytesOut => "least_bytes_out",
            Balance::IpHash => "ip_hash",
            Balance::ConsistentHash => "consistent_hash",
            Balance::FirstAvailable => "first_available",
            Balance::PowerOfTwoChoices => "power_of_two_choices",
            Balance::Best => "best",
        }
    }

    /// Nombre o alias (`rr`, `wrr`, `least-conn`...); lo desconocido es
    /// round robin.
    pub fn parse(value: &str) -> Balance {
        let text = value.trim().to_ascii_lowercase().replace('-', "_");
        if let Some(b) = Balance::ALL.iter().find(|b| b.as_str() == text) {
            return *b;
        }
        let alias = |key: &str| -> Option<Balance> {
            Some(match key {
                "rr" | "roundrobin" => Balance::RoundRobin,
                "weightedrr" | "wrr" => Balance::WeightedRoundRobin,
                "least_conn" | "leastconnections" => Balance::LeastConnections,
                "least_response" | "least_resptime" => Balance::LeastResponseTime,
                "leastreq" => Balance::LeastRequests,
                "least_bytes_in" => Balance::LeastBytesIn,
                "least_bytes_out" => Balance::LeastBytesOut,
                "consistenthash" => Balance::ConsistentHash,
                "first" => Balance::FirstAvailable,
                "power_of_two" => Balance::PowerOfTwoChoices,
                "best_effort" => Balance::Best,
                _ => return None,
            })
        };
        alias(&text)
            .or_else(|| alias(&text.replace('_', "")))
            .unwrap_or(Balance::RoundRobin)
    }
}

/// Nombre canonico de una estrategia (`"wrr"` -> `"weighted_round_robin"`).
pub fn normalize_balance_mode(value: &str) -> &'static str {
    Balance::parse(value).as_str()
}

// ------------------------------------------------------------------ stats

/// Media y varianza en linea (Welford), minimo, maximo y ultimo valor.
#[derive(Clone, Debug, Default)]
pub struct RunningStats {
    pub count: u64,
    pub total: f64,
    pub mean: f64,
    m2: f64,
    pub min: Option<f64>,
    pub max: Option<f64>,
    pub last: f64,
}

impl RunningStats {
    pub fn observe(&mut self, value: f64) {
        let x = if value.is_finite() { value } else { 0.0 };
        self.count += 1;
        let delta = x - self.mean;
        self.mean += delta / self.count as f64;
        self.m2 += delta * (x - self.mean);
        self.total += x;
        self.last = x;
        self.min = Some(self.min.map_or(x, |m| m.min(x)));
        self.max = Some(self.max.map_or(x, |m| m.max(x)));
    }

    pub fn variance(&self) -> f64 {
        if self.count > 1 {
            (self.m2 / (self.count - 1) as f64).max(0.0)
        } else {
            0.0
        }
    }

    pub fn snapshot(&self) -> Json {
        let variance = self.variance();
        let stddev = variance.sqrt();
        let stderr = if self.count > 0 {
            stddev / (self.count as f64).sqrt()
        } else {
            0.0
        };
        let uncertainty = 1.96 * stderr;
        let mean = if self.count > 0 { self.mean } else { 0.0 };
        let r = |v: f64| round_to(v, 6);
        obj! {
            "count" => self.count,
            "sum" => r(self.total),
            "mean" => r(mean),
            "min" => r(self.min.unwrap_or(0.0)),
            "max" => r(self.max.unwrap_or(0.0)),
            "variance" => r(variance),
            "stddev" => r(stddev),
            "stderr" => r(stderr),
            "uncertainty_95" => r(uncertainty),
            "lower_95" => r(mean - uncertainty),
            "upper_95" => r(mean + uncertainty),
            "last" => r(self.last),
        }
    }
}

#[derive(Default)]
struct BucketState {
    requests_total: u64,
    responses_total: u64,
    errors_total: u64,
    active_requests: u64,
    bytes_in_total: u64,
    bytes_out_total: u64,
    last_status: u16,
    last_error: String,
    last_request_at: f64,
    last_response_at: f64,
    last_selected_at: f64,
    status_counts: Vec<(String, u64)>,
    request_bytes: RunningStats,
    response_bytes: RunningStats,
    latency_ms: RunningStats,
}

/// Contadores y estadisticas de un proxy, regla o destino.
pub struct MetricsBucket {
    pub label: String,
    pub started_at: f64,
    state: Mutex<BucketState>,
}

/// Valores que usan las estrategias de balanceo, sin construir JSON.
#[derive(Clone, Copy, Debug, Default)]
pub struct LoadFigures {
    pub active: u64,
    pub requests: u64,
    pub errors: u64,
    pub latency_mean: f64,
    pub request_mean: f64,
    pub response_mean: f64,
}

impl MetricsBucket {
    pub fn new(label: &str) -> MetricsBucket {
        MetricsBucket {
            label: label.trim().to_string(),
            started_at: now_unix(),
            state: Mutex::new(BucketState::default()),
        }
    }

    fn lock(&self) -> std::sync::MutexGuard<'_, BucketState> {
        self.state.lock().unwrap_or_else(|e| e.into_inner())
    }

    pub fn mark_selected(&self) {
        self.lock().last_selected_at = now_unix();
    }

    pub fn begin_request(&self, request_size: usize) {
        let mut s = self.lock();
        s.requests_total += 1;
        s.active_requests += 1;
        s.bytes_in_total += request_size as u64;
        s.request_bytes.observe(request_size as f64);
        s.last_request_at = now_unix();
    }

    pub fn finish_request(&self, status: u16, response_size: usize, latency_ms: f64, error: Option<&str>) {
        let mut s = self.lock();
        s.active_requests = s.active_requests.saturating_sub(1);
        s.responses_total += 1;
        s.bytes_out_total += response_size as u64;
        s.response_bytes.observe(response_size as f64);
        s.latency_ms.observe(latency_ms.max(0.0));
        s.last_status = status;
        s.last_response_at = now_unix();
        let key = status.to_string();
        match s.status_counts.iter_mut().find(|(k, _)| *k == key) {
            Some(slot) => slot.1 += 1,
            None => s.status_counts.push((key, 1)),
        }
        if let Some(error) = error {
            s.errors_total += 1;
            s.last_error = error.trim().to_string();
        } else if status >= 500 {
            s.last_error = format!("status {status}");
        }
    }

    pub fn figures(&self) -> LoadFigures {
        let s = self.lock();
        LoadFigures {
            active: s.active_requests,
            requests: s.requests_total,
            errors: s.errors_total,
            latency_mean: s.latency_ms.mean,
            request_mean: s.request_bytes.mean,
            response_mean: s.response_bytes.mean,
        }
    }

    pub fn snapshot(&self) -> Json {
        let s = self.lock();
        let now = now_unix();
        obj! {
            "label" => self.label.as_str(),
            "started_at_unix" => self.started_at,
            "uptime_seconds" => round_to(now - self.started_at, 3),
            "requests_total" => s.requests_total,
            "responses_total" => s.responses_total,
            "errors_total" => s.errors_total,
            "active_requests" => s.active_requests,
            "current_load" => s.active_requests,
            "bytes_in_total" => s.bytes_in_total,
            "bytes_out_total" => s.bytes_out_total,
            "last_status" => s.last_status,
            "last_error" => s.last_error.as_str(),
            "last_request_at" => s.last_request_at,
            "last_response_at" => s.last_response_at,
            "last_selected_at" => s.last_selected_at,
            "status_counts" => Json::Object(s.status_counts.iter().map(|(k, v)| (k.clone(), Json::from(*v))).collect()),
            "request_bytes" => s.request_bytes.snapshot(),
            "response_bytes" => s.response_bytes.snapshot(),
            "latency_ms" => s.latency_ms.snapshot(),
        }
    }
}

// ---------------------------------------------------------------- helpers

fn redact_headers(pairs: &[(String, String)]) -> Json {
    Json::Object(
        pairs
            .iter()
            .map(|(name, value)| {
                let normalized = name.to_ascii_lowercase().replace('_', "-");
                let sensitive = SENSITIVE_HEADER_NAMES.contains(&normalized.as_str())
                    || ["api-key", "password", "secret", "token"]
                        .iter()
                        .any(|m| normalized.contains(m));
                let shown = if sensitive {
                    REDACTED_HEADER_VALUE
                } else {
                    value.as_str()
                };
                (name.clone(), Json::from(shown))
            })
            .collect(),
    )
}

/// Host sin puerto y en minusculas (`[::1]:8080` -> `::1`).
pub fn normalize_host_header(value: &str) -> String {
    let text = value.trim();
    if let Some(rest) = text.strip_prefix('[') {
        if let Some((host, _)) = rest.split_once(']') {
            return host.to_ascii_lowercase();
        }
    }
    text.split(':').next().unwrap_or("").to_ascii_lowercase()
}

fn request_host(request: &Request) -> String {
    match request.headers.get("host").map(str::trim).filter(|h| !h.is_empty()) {
        Some(host) => normalize_host_header(host),
        None => canonical_ip(request.client.ip()).to_string(),
    }
}

fn request_path(request: &Request) -> String {
    let path = request.path.trim();
    if path.is_empty() {
        "/".into()
    } else if path.starts_with('/') {
        path.to_string()
    } else {
        format!("/{path}")
    }
}

/// `/api` cubre `/api` y `/api/x`, no `/apix`.
pub fn path_has_prefix(path: &str, prefix: &str) -> bool {
    let path = if path.is_empty() { "/" } else { path };
    let prefix = prefix.trim();
    if prefix.is_empty() {
        return true;
    }
    if prefix == "/" {
        return path.starts_with('/');
    }
    let prefix = prefix.trim_end_matches('/');
    path == prefix || path.strip_prefix(prefix).is_some_and(|rest| rest.starts_with('/'))
}

/// Quita `prefix` de `path` respetando limites de segmento.
pub fn strip_prefix(path: &str, prefix: &str) -> String {
    let path = if path.is_empty() { "/" } else { path };
    let prefix = prefix.trim();
    if prefix.is_empty() || !path_has_prefix(path, prefix) {
        return path.to_string();
    }
    let prefix = if prefix == "/" {
        prefix
    } else {
        prefix.trim_end_matches('/')
    };
    let rest = &path[prefix.len()..];
    if rest.is_empty() {
        "/".into()
    } else if rest.starts_with('/') {
        rest.to_string()
    } else {
        format!("/{rest}")
    }
}

fn join_paths(base: &str, path: &str) -> String {
    let path = if path.starts_with('/') {
        path.to_string()
    } else {
        format!("/{path}")
    };
    if base.is_empty() || base == "/" {
        return path;
    }
    format!("{}/{}", base.trim_end_matches('/'), path.trim_start_matches('/'))
}

/// `true` si la ruta tiene un segmento `.` o `..`, literal o codificado
/// (`%2e`, `%2f`, `%5c`, `\`), incluso con parametros (`..;x`).
pub fn has_dot_segments(path: &str) -> bool {
    let lower = path.to_ascii_lowercase();
    let decoded = lower
        .replace("%2e", ".")
        .replace("%2f", "/")
        .replace("%5c", "/")
        .replace('\\', "/");
    decoded
        .split('/')
        .any(|segment| matches!(segment.split(';').next().unwrap_or(""), "." | ".."))
}

fn connection_tokens(headers: &Headers) -> Vec<String> {
    headers
        .get_all("connection")
        .iter()
        .flat_map(|v| v.split(','))
        .map(|t| t.trim().to_ascii_lowercase())
        .filter(|t| !t.is_empty())
        .collect()
}

/// Cabeceras de la peticion sin hop-by-hop, sin `X-Forwarded-*`/`Forwarded`
/// del cliente y sin las nombradas en `Connection`.
pub fn clean_request_headers(headers: &Headers) -> Headers {
    let tokens = connection_tokens(headers);
    let mut clean = Headers::new();
    for (name, value) in headers.iter() {
        let lower = name.to_ascii_lowercase();
        if name.trim().is_empty()
            || HOP_BY_HOP_HEADERS.contains(&lower.as_str())
            || FORWARDED_REQUEST_HEADERS.contains(&lower.as_str())
            || tokens.contains(&lower)
        {
            continue;
        }
        clean.append(name, value.trim());
    }
    clean
}

/// Cabeceras de la respuesta sin hop-by-hop ni las nombradas en `Connection`.
pub fn clean_response_headers(headers: &Headers) -> Headers {
    let tokens = connection_tokens(headers);
    let mut clean = Headers::new();
    for (name, value) in headers.iter() {
        let lower = name.to_ascii_lowercase();
        if name.trim().is_empty() || HOP_BY_HOP_HEADERS.contains(&lower.as_str()) || tokens.contains(&lower) {
            continue;
        }
        clean.append(name, value.trim());
    }
    clean
}

fn forwarded_port(request: &Request) -> String {
    let host = request.headers.get_or_empty("host").trim();
    let mut port_text = "";
    if host.starts_with('[') {
        if let Some(close) = host.find(']') {
            if let Some(p) = host[close + 1..].strip_prefix(':') {
                port_text = p;
            }
        }
    } else if host.matches(':').count() == 1 {
        port_text = host.rsplit(':').next().unwrap_or("");
    }
    if !port_text.is_empty() && port_text.bytes().all(|b| b.is_ascii_digit()) {
        if let Ok(port) = port_text.parse::<u32>() {
            if (1..=65535).contains(&port) {
                return port.to_string();
            }
        }
    }
    if request.tls { "443" } else { "80" }.to_string()
}

fn random_index(n: usize) -> usize {
    let mut b = [0u8; 8];
    random_bytes(&mut b);
    (u64::from_le_bytes(b) % n.max(1) as u64) as usize
}

fn text_response(status: u16, text: &str) -> Response {
    Response::text(text.to_string()).status(status)
}

fn html_escape(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    for c in text.chars() {
        match c {
            '&' => out.push_str("&amp;"),
            '<' => out.push_str("&lt;"),
            '>' => out.push_str("&gt;"),
            '"' => out.push_str("&quot;"),
            '\'' => out.push_str("&#x27;"),
            c => out.push(c),
        }
    }
    out
}

// ----------------------------------------------------------------- target

/// Un upstream: `scheme://host:port[/base]` con su peso, prioridad y metricas.
pub struct ProxyTarget {
    pub url: String,
    pub name: String,
    pub scheme: String,
    pub host: String,
    pub port: u16,
    pub base_path: String,
    pub authority: String,
    pub weight: u32,
    pub priority: i64,
    pub timeout_seconds: f64,
    pub preserve_host: bool,
    pub verify_tls: bool,
    enabled: AtomicBool,
    pub extra_headers: Vec<(String, String)>,
    pub metrics: MetricsBucket,
    client: HttpClient,
}

impl std::fmt::Debug for ProxyTarget {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "ProxyTarget(name={:?}, url={:?})", self.name, self.url)
    }
}

impl ProxyTarget {
    /// Destino para `url` (`http://` si no trae esquema).
    pub fn new(url: &str) -> Result<ProxyTarget, String> {
        let text = url.trim();
        if text.is_empty() {
            return Err("upstream url is required".into());
        }
        let text = if text.contains("://") {
            text.to_string()
        } else {
            format!("http://{}", text.trim_start_matches('/'))
        };
        let parsed = crate::client::Url::parse(&text).map_err(|e| e.to_string())?;
        let host_part = if parsed.host.contains(':') {
            format!("[{}]", parsed.host)
        } else {
            parsed.host.clone()
        };
        let authority = format!("{host_part}:{}", parsed.port);
        let base_path = if parsed.path.is_empty() {
            "/".to_string()
        } else {
            parsed.path.clone()
        };
        let normalized = if base_path == "/" {
            format!("{}://{authority}", parsed.scheme)
        } else {
            format!("{}://{authority}{base_path}", parsed.scheme)
        };
        let client = HttpClient::new(&format!("{}://{authority}", parsed.scheme)).map_err(|e| e.to_string())?;
        Ok(ProxyTarget {
            name: authority.clone(),
            url: normalized,
            scheme: parsed.scheme,
            host: parsed.host,
            port: parsed.port,
            base_path,
            metrics: MetricsBucket::new(&authority),
            authority,
            weight: 1,
            priority: 0,
            timeout_seconds: 5.0,
            preserve_host: true,
            verify_tls: true,
            enabled: AtomicBool::new(true),
            extra_headers: Vec::new(),
            client,
        })
    }

    pub fn name(mut self, name: &str) -> ProxyTarget {
        if !name.trim().is_empty() {
            self.name = name.trim().to_string();
            self.metrics = MetricsBucket::new(&self.name);
        }
        self
    }

    pub fn weight(mut self, weight: u32) -> ProxyTarget {
        self.weight = weight.max(1);
        self
    }

    pub fn priority(mut self, priority: i64) -> ProxyTarget {
        self.priority = priority;
        self
    }

    /// Plazo de conexion y de cada operacion de red (minimo 0,1 s).
    pub fn timeout(mut self, seconds: f64) -> ProxyTarget {
        self.timeout_seconds = if seconds.is_finite() { seconds.max(0.1) } else { 5.0 };
        self
    }

    pub fn preserve_host(mut self, preserve: bool) -> ProxyTarget {
        self.preserve_host = preserve;
        self
    }

    pub fn enabled(self, enabled: bool) -> ProxyTarget {
        self.enabled.store(enabled, Ordering::SeqCst);
        self
    }

    pub fn verify_tls(mut self, verify: bool) -> ProxyTarget {
        self.verify_tls = verify;
        self
    }

    /// Cabecera que se agrega a cada peticion reenviada.
    pub fn header(mut self, name: &str, value: &str) -> ProxyTarget {
        if !name.trim().is_empty() {
            self.extra_headers
                .push((name.trim().to_string(), value.trim().to_string()));
        }
        self
    }

    /// Conector propio (TLS, pruebas) para las conexiones al upstream.
    pub fn connector(mut self, connector: crate::client::Connector) -> ProxyTarget {
        self.client = self.client.with_connector(connector);
        self
    }

    pub fn is_enabled(&self) -> bool {
        self.enabled.load(Ordering::SeqCst)
    }

    /// Activa o desactiva el destino en caliente.
    pub fn set_enabled(&self, enabled: bool) {
        self.enabled.store(enabled, Ordering::SeqCst);
    }

    /// Puntuacion (menor es mejor): latencia + carga + errores + tamanos,
    /// dividida por la raiz del peso.
    pub fn score(&self) -> f64 {
        let f = self.metrics.figures();
        let error_rate = f.errors as f64 / (f.requests.max(1)) as f64;
        let mut base = f.latency_mean + f.active as f64 * 50.0 + error_rate * 800.0;
        base += (f.request_mean / 1024.0) * 0.15;
        base += (f.response_mean / 1024.0) * 0.10;
        if self.weight > 1 {
            base /= (self.weight as f64).sqrt();
        }
        base
    }

    /// Ruta hacia el upstream: quita el prefijo, une la base y la query.
    pub fn build_forward_path(&self, request_path: &str, query_string: &str, strip: &str) -> String {
        let mut path = if request_path.is_empty() {
            "/".to_string()
        } else {
            request_path.to_string()
        };
        if !strip.is_empty() {
            path = strip_prefix(&path, strip);
        }
        let path = join_paths(&self.base_path, &path);
        if query_string.is_empty() {
            path
        } else {
            format!("{path}?{query_string}")
        }
    }

    pub fn snapshot(&self, include_metrics: bool) -> Json {
        let mut data = obj! {
            "name" => self.name.as_str(),
            "url" => self.url.as_str(),
            "scheme" => self.scheme.as_str(),
            "host" => self.host.as_str(),
            "port" => self.port,
            "base_path" => self.base_path.as_str(),
            "authority" => self.authority.as_str(),
            "weight" => self.weight,
            "priority" => self.priority,
            "timeout_seconds" => self.timeout_seconds,
            "preserve_host" => self.preserve_host,
            "enabled" => self.is_enabled(),
            "verify_tls" => self.verify_tls,
            "extra_headers" => redact_headers(&self.extra_headers),
        };
        if include_metrics {
            let metrics = self.metrics.snapshot();
            let load = metrics.get("current_load").cloned().unwrap_or(Json::Int(0));
            data.set("metrics", metrics);
            data.set("score", round_to(self.score(), 6));
            data.set("current_load", load);
        }
        data
    }
}

// ------------------------------------------------------------------- rule

/// Configuracion de una regla (la arma [`ProxyRouteBuilder`]).
#[derive(Clone, Debug, Default)]
struct RuleConfig {
    name: String,
    hosts: Vec<String>,
    host_contains: Vec<String>,
    host_regex: Vec<String>,
    path: String,
    path_prefix: String,
    path_contains: Vec<String>,
    path_regex: Vec<String>,
    methods: Vec<String>,
    header_equals: Vec<(String, String)>,
    header_contains: Vec<(String, String)>,
    header_regex: Vec<(String, String)>,
    balance: Option<Balance>,
    priority: i64,
    strip_prefix: bool,
    preserve_host: bool,
    hash_key: String,
    default: bool,
}

/// Una regla: a que peticiones responde y entre que destinos balancea.
pub struct ProxyRule {
    pub name: String,
    pub hosts: Vec<String>,
    pub host_contains: Vec<String>,
    pub host_regex: Vec<Regex>,
    pub path: String,
    pub path_prefix: String,
    pub path_contains: Vec<String>,
    pub path_regex: Vec<Regex>,
    pub methods: Vec<String>,
    pub header_equals: Vec<(String, String)>,
    pub header_contains: Vec<(String, String)>,
    pub header_regex: Vec<(String, Regex)>,
    pub balance: Balance,
    pub priority: i64,
    pub strip_prefix: bool,
    pub preserve_host: bool,
    pub hash_key: String,
    pub default: bool,
    pub order: u64,
    targets: RwLock<Vec<Arc<ProxyTarget>>>,
    pub metrics: MetricsBucket,
    rr_index: AtomicUsize,
    weighted_state: Mutex<HashMap<usize, i64>>,
}

impl std::fmt::Debug for ProxyRule {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "ProxyRule(name={:?}, balance={:?}, targets={})",
            self.name,
            self.balance.as_str(),
            self.target_count()
        )
    }
}

fn dedupe(values: Vec<String>, lower: bool) -> Vec<String> {
    let mut out: Vec<String> = Vec::new();
    for v in values {
        let v = v.trim();
        let v = if lower { v.to_ascii_lowercase() } else { v.to_string() };
        if !v.is_empty() && !out.contains(&v) {
            out.push(v);
        }
    }
    out
}

impl ProxyRule {
    fn from_config(config: RuleConfig, default_balance: Balance, order: u64) -> Result<ProxyRule, String> {
        let compile = |pattern: &str, ci: bool| {
            if ci {
                Regex::case_insensitive(pattern)
            } else {
                Regex::new(pattern)
            }
            .map_err(|e| format!("invalid regex {pattern:?}: {e}"))
        };
        let host_regex_text = dedupe(config.host_regex, false);
        let path_regex_text = dedupe(config.path_regex, false);
        let lower_pairs = |pairs: Vec<(String, String)>, lower_values: bool| -> Vec<(String, String)> {
            let mut out: Vec<(String, String)> = Vec::new();
            for (k, v) in pairs {
                let k = k.trim().to_ascii_lowercase();
                if k.is_empty() {
                    continue;
                }
                let v = if lower_values {
                    v.trim().to_ascii_lowercase()
                } else {
                    v.trim().to_string()
                };
                out.retain(|(name, _)| *name != k);
                out.push((k, v));
            }
            out
        };
        let name = config.name.trim().to_string();
        Ok(ProxyRule {
            metrics: MetricsBucket::new(if name.is_empty() { "rule" } else { &name }),
            name,
            hosts: dedupe(config.hosts, true),
            host_contains: dedupe(config.host_contains, true),
            host_regex: host_regex_text
                .iter()
                .map(|p| compile(p, true))
                .collect::<Result<_, _>>()?,
            path: config.path.trim().to_string(),
            path_prefix: config.path_prefix.trim().to_string(),
            path_contains: dedupe(config.path_contains, false),
            path_regex: path_regex_text
                .iter()
                .map(|p| compile(p, false))
                .collect::<Result<_, _>>()?,
            methods: dedupe(config.methods, true)
                .into_iter()
                .map(|m| m.to_ascii_uppercase())
                .collect(),
            header_equals: lower_pairs(config.header_equals, true),
            header_contains: lower_pairs(config.header_contains, true),
            header_regex: lower_pairs(config.header_regex, false)
                .into_iter()
                .filter(|(_, p)| !p.is_empty())
                .map(|(k, p)| Ok((k, compile(&p, true)?)))
                .collect::<Result<_, String>>()?,
            balance: config.balance.unwrap_or(default_balance),
            priority: config.priority,
            strip_prefix: config.strip_prefix,
            preserve_host: config.preserve_host,
            hash_key: config.hash_key.trim().to_string(),
            default: config.default,
            order,
            targets: RwLock::new(Vec::new()),
            rr_index: AtomicUsize::new(0),
            weighted_state: Mutex::new(HashMap::new()),
        })
    }

    /// Agrega un destino a la regla.
    pub fn add_target(&self, target: ProxyTarget) -> Arc<ProxyTarget> {
        let target = Arc::new(target);
        self.targets
            .write()
            .unwrap_or_else(|e| e.into_inner())
            .push(Arc::clone(&target));
        target
    }

    pub fn targets(&self) -> Vec<Arc<ProxyTarget>> {
        self.targets.read().unwrap_or_else(|e| e.into_inner()).clone()
    }

    pub fn target_count(&self) -> usize {
        self.targets.read().unwrap_or_else(|e| e.into_inner()).len()
    }

    pub fn enabled_targets(&self) -> Vec<Arc<ProxyTarget>> {
        self.targets().into_iter().filter(|t| t.is_enabled()).collect()
    }

    fn match_host(&self, host: &str) -> bool {
        if host.is_empty() {
            return self.hosts.is_empty() && self.host_contains.is_empty() && self.host_regex.is_empty();
        }
        (self.hosts.is_empty() || self.hosts.iter().any(|p| glob_match(p, host)))
            && (self.host_contains.is_empty() || self.host_contains.iter().any(|t| host.contains(t.as_str())))
            && (self.host_regex.is_empty() || self.host_regex.iter().any(|r| r.is_match(host)))
    }

    fn match_path(&self, path: &str) -> bool {
        (self.path.is_empty() || path == self.path)
            && (self.path_prefix.is_empty() || path_has_prefix(path, &self.path_prefix))
            && (self.path_contains.is_empty() || self.path_contains.iter().any(|t| path.contains(t.as_str())))
            && (self.path_regex.is_empty() || self.path_regex.iter().any(|r| r.is_match(path)))
    }

    fn match_headers(&self, headers: &Headers) -> bool {
        let value = |name: &str| headers.get(name).unwrap_or("").trim().to_ascii_lowercase();
        self.header_equals.iter().all(|(k, v)| value(k) == *v)
            && self.header_contains.iter().all(|(k, v)| value(k).contains(v.as_str()))
            && self.header_regex.iter().all(|(k, r)| r.is_match(&value(k)))
    }

    /// `true` si la regla responde a `request`.
    pub fn matches(&self, request: &Request) -> bool {
        if !self.methods.is_empty() && !self.methods.iter().any(|m| m.eq_ignore_ascii_case(&request.method)) {
            return false;
        }
        self.match_host(&request_host(request))
            && self.match_path(&request_path(request))
            && self.match_headers(&request.headers)
    }

    /// Cuanto concreta la regla: desempata entre reglas que coinciden.
    pub fn specificity(&self) -> i64 {
        let mut score = 0i64;
        if self.default {
            score -= 10_000;
        }
        score += self.hosts.len() as i64 * 120;
        score += self.host_contains.len() as i64 * 80;
        score += self.host_regex.len() as i64 * 60;
        if !self.path.is_empty() {
            score += 180 + self.path.len() as i64;
        }
        if !self.path_prefix.is_empty() {
            score += 120 + self.path_prefix.len() as i64;
        }
        score += self.path_contains.len() as i64 * 35;
        score += self.path_regex.len() as i64 * 45;
        score += self.header_equals.len() as i64 * 20;
        score += self.header_contains.len() as i64 * 12;
        score += self.header_regex.len() as i64 * 15;
        score += self.methods.len() as i64 * 5;
        score
    }

    fn round_robin(&self, targets: &[Arc<ProxyTarget>]) -> Arc<ProxyTarget> {
        let i = self.rr_index.fetch_add(1, Ordering::SeqCst) % targets.len();
        Arc::clone(&targets[i])
    }

    /// Round robin ponderado "suave" (el de nginx): 3:1 da A A B A.
    fn weighted_round_robin(&self, targets: &[Arc<ProxyTarget>]) -> Arc<ProxyTarget> {
        let mut state = self.weighted_state.lock().unwrap_or_else(|e| e.into_inner());
        let mut total = 0i64;
        let mut best: Option<(usize, i64)> = None;
        for (i, t) in targets.iter().enumerate() {
            let weight = t.weight.max(1) as i64;
            total += weight;
            let current = state.entry(Arc::as_ptr(t) as usize).or_insert(0);
            *current += weight;
            if best.map_or(true, |(_, b)| *current > b) {
                best = Some((i, *current));
            }
        }
        let (index, score) = best.unwrap_or((0, 0));
        state.insert(Arc::as_ptr(&targets[index]) as usize, score - total);
        Arc::clone(&targets[index])
    }

    fn least_by<F: Fn(&LoadFigures) -> f64>(&self, targets: &[Arc<ProxyTarget>], key: F) -> Arc<ProxyTarget> {
        let mut rows: Vec<(f64, u64, i64, usize)> = targets
            .iter()
            .enumerate()
            .map(|(i, t)| {
                let f = t.metrics.figures();
                (key(&f), f.active, t.priority, i)
            })
            .collect();
        rows.sort_by(|a, b| {
            a.0.total_cmp(&b.0)
                .then(a.1.cmp(&b.1))
                .then(a.2.cmp(&b.2))
                .then(a.3.cmp(&b.3))
        });
        Arc::clone(&targets[rows[0].3])
    }

    fn least_connections(&self, targets: &[Arc<ProxyTarget>]) -> Arc<ProxyTarget> {
        let mut rows: Vec<(u64, f64, i64, usize)> = targets
            .iter()
            .enumerate()
            .map(|(i, t)| (t.metrics.figures().active, t.score(), t.priority, i))
            .collect();
        rows.sort_by(|a, b| {
            a.0.cmp(&b.0)
                .then(a.1.total_cmp(&b.1))
                .then(a.2.cmp(&b.2))
                .then(a.3.cmp(&b.3))
        });
        Arc::clone(&targets[rows[0].3])
    }

    fn hash_score(key: &str, target: &ProxyTarget) -> f64 {
        let digest = sha256(format!("{key}|{}|{}", target.url, target.name).as_bytes());
        let value = u64::from_be_bytes(digest[..8].try_into().unwrap());
        value as f64 / target.weight.max(1) as f64
    }

    /// Rendezvous hashing: la misma clave cae siempre en el mismo destino.
    fn consistent_hash(&self, targets: &[Arc<ProxyTarget>], key: &str) -> Arc<ProxyTarget> {
        let mut rows: Vec<(f64, i64, usize)> = targets
            .iter()
            .enumerate()
            .map(|(i, t)| (Self::hash_score(key, t), t.priority, i))
            .collect();
        rows.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)).then(a.2.cmp(&b.2)));
        Arc::clone(&targets[rows[0].2])
    }

    fn power_of_two(&self, targets: &[Arc<ProxyTarget>]) -> Arc<ProxyTarget> {
        if targets.len() == 1 {
            return Arc::clone(&targets[0]);
        }
        let a = random_index(targets.len());
        let mut b = random_index(targets.len() - 1);
        if b >= a {
            b += 1;
        }
        let (ta, tb) = (&targets[a], &targets[b]);
        let key = |t: &ProxyTarget| (t.score(), t.priority);
        let (sa, sb) = (key(ta), key(tb));
        if sb.0 < sa.0 || (sb.0 == sa.0 && sb.1 < sa.1) {
            Arc::clone(tb)
        } else {
            Arc::clone(ta)
        }
    }

    fn best(&self, targets: &[Arc<ProxyTarget>]) -> Option<Arc<ProxyTarget>> {
        let mut rows: Vec<(f64, i64, usize)> = targets
            .iter()
            .enumerate()
            .map(|(i, t)| {
                let f = t.metrics.figures();
                let error_rate = f.errors as f64 / f.requests.max(1) as f64;
                (
                    t.score() + error_rate * 1000.0 + t.priority as f64 * 0.001,
                    t.priority,
                    i,
                )
            })
            .collect();
        rows.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)).then(a.2.cmp(&b.2)));
        rows.first().map(|r| Arc::clone(&targets[r.2]))
    }

    /// Elige un destino segun la estrategia; `None` sin destinos activos.
    pub fn choose_target(&self, request: &Request) -> Option<Arc<ProxyTarget>> {
        let targets = self.enabled_targets();
        if targets.is_empty() {
            return None;
        }
        let fallback_key = || {
            let host = request_host(request);
            if host.is_empty() {
                request_path(request)
            } else {
                host
            }
        };
        Some(match self.balance {
            Balance::RoundRobin => self.round_robin(&targets),
            Balance::WeightedRoundRobin => self.weighted_round_robin(&targets),
            Balance::Random => Arc::clone(&targets[random_index(targets.len())]),
            Balance::LeastConnections => self.least_connections(&targets),
            Balance::LeastResponseTime => self.least_by(&targets, |f| f.latency_mean),
            Balance::LeastRequests => self.least_by(&targets, |f| f.requests as f64),
            Balance::LeastBytesIn => self.least_by(&targets, |f| f.request_mean),
            Balance::LeastBytesOut => self.least_by(&targets, |f| f.response_mean),
            Balance::IpHash => {
                let key = canonical_ip(request.client.ip()).to_string();
                self.consistent_hash(&targets, &key)
            }
            Balance::ConsistentHash => {
                let key = if self.hash_key.is_empty() {
                    fallback_key()
                } else {
                    request.headers.get(&self.hash_key).unwrap_or("").trim().to_string()
                };
                self.consistent_hash(&targets, &key)
            }
            Balance::FirstAvailable => Arc::clone(&targets[0]),
            Balance::PowerOfTwoChoices => self.power_of_two(&targets),
            Balance::Best => self.best(&targets)?,
        })
    }

    /// El destino que elegiria `best` ahora (sin avanzar ningun turno).
    pub fn best_target(&self) -> Option<Arc<ProxyTarget>> {
        self.best(&self.enabled_targets())
    }

    pub fn snapshot(&self, include_metrics: bool) -> Json {
        let list = |v: &[String]| Json::Array(v.iter().map(|s| Json::from(s.as_str())).collect());
        let regex_list = |v: &[Regex]| Json::Array(v.iter().map(|r| Json::from(r.as_str())).collect());
        let regex_pairs: Vec<(String, String)> = self
            .header_regex
            .iter()
            .map(|(k, r)| (k.clone(), r.as_str().to_string()))
            .collect();
        let mut data = obj! {
            "name" => self.name.as_str(),
            "hosts" => list(&self.hosts),
            "host_contains" => list(&self.host_contains),
            "host_regex" => regex_list(&self.host_regex),
            "path" => self.path.as_str(),
            "path_prefix" => self.path_prefix.as_str(),
            "path_contains" => list(&self.path_contains),
            "path_regex" => regex_list(&self.path_regex),
            "methods" => list(&self.methods),
            "header_equals" => redact_headers(&self.header_equals),
            "header_contains" => redact_headers(&self.header_contains),
            "header_regex" => redact_headers(&regex_pairs),
            "balance" => self.balance.as_str(),
            "priority" => self.priority,
            "strip_prefix" => self.strip_prefix,
            "preserve_host" => self.preserve_host,
            "hash_key" => self.hash_key.as_str(),
            "default" => self.default,
            "order" => self.order,
            "targets_total" => self.target_count(),
            "specificity" => self.specificity(),
        };
        let targets = self.targets();
        if include_metrics {
            data.set("metrics", self.metrics.snapshot());
            data.set(
                "targets",
                Json::Array(targets.iter().map(|t| t.snapshot(true)).collect()),
            );
            data.set(
                "best_target",
                self.best_target().map(|t| t.snapshot(true)).unwrap_or(Json::Null),
            );
        } else {
            data.set(
                "targets",
                Json::Array(targets.iter().map(|t| t.snapshot(false)).collect()),
            );
        }
        data
    }

    fn label(&self) -> &str {
        [&self.name, &self.path_prefix, &self.path]
            .into_iter()
            .find(|s| !s.is_empty())
            .map(String::as_str)
            .unwrap_or("default")
    }
}

// ---------------------------------------------------------------- builder

/// Arma una regla con una API fluida; [`ProxyRouteBuilder::build`] la registra.
#[must_use = "a route does nothing until .build() registers it"]
pub struct ProxyRouteBuilder<'a> {
    proxy: &'a ProxyI,
    config: RuleConfig,
    targets: Vec<ProxyTarget>,
    error: Option<String>,
}

impl ProxyRouteBuilder<'_> {
    pub fn name(mut self, name: &str) -> Self {
        self.config.name = name.to_string();
        self
    }

    /// Un host (o patron glob `*.example.com`); reemplaza los filtros de host.
    pub fn host(self, host: &str) -> Self {
        self.vhost(&[host])
    }

    /// Varios hosts; reemplaza los filtros de host.
    pub fn vhost(mut self, hosts: &[&str]) -> Self {
        self.config.hosts = hosts.iter().map(|h| h.to_string()).collect();
        self.config.host_contains.clear();
        self.config.host_regex.clear();
        self
    }

    pub fn host_contains(mut self, text: &str) -> Self {
        self.config.host_contains.push(text.to_string());
        self
    }

    /// Regex sobre el host (sin distinguir mayusculas).
    pub fn host_regex(mut self, pattern: &str) -> Self {
        self.config.host_regex.push(pattern.to_string());
        self
    }

    fn clear_location(&mut self) {
        self.config.path.clear();
        self.config.path_prefix.clear();
        self.config.path_contains.clear();
        self.config.path_regex.clear();
    }

    /// Prefijo de ruta con limite de segmento; reemplaza el filtro de ruta.
    pub fn location(mut self, prefix: &str) -> Self {
        self.clear_location();
        self.config.path_prefix = prefix.to_string();
        self
    }

    pub fn path_prefix(self, prefix: &str) -> Self {
        self.location(prefix)
    }

    /// Ruta exacta.
    pub fn path(mut self, path: &str) -> Self {
        self.clear_location();
        self.config.path = path.to_string();
        self
    }

    pub fn path_contains(mut self, text: &str) -> Self {
        let keep = std::mem::take(&mut self.config.path_contains);
        self.clear_location();
        self.config.path_contains = keep;
        self.config.path_contains.push(text.to_string());
        self
    }

    pub fn path_regex(mut self, pattern: &str) -> Self {
        let keep = std::mem::take(&mut self.config.path_regex);
        self.clear_location();
        self.config.path_regex = keep;
        self.config.path_regex.push(pattern.to_string());
        self
    }

    pub fn methods(mut self, methods: &[&str]) -> Self {
        self.config.methods = methods.iter().map(|m| m.to_string()).collect();
        self
    }

    /// La cabecera debe valer `value` (sin distinguir mayusculas).
    pub fn header_equals(mut self, name: &str, value: &str) -> Self {
        self.config.header_equals.push((name.to_string(), value.to_string()));
        self
    }

    pub fn header_contains(mut self, name: &str, value: &str) -> Self {
        self.config.header_contains.push((name.to_string(), value.to_string()));
        self
    }

    pub fn header_regex(mut self, name: &str, pattern: &str) -> Self {
        self.config.header_regex.push((name.to_string(), pattern.to_string()));
        self
    }

    /// Estrategia por nombre o alias (`"rr"`, `"least_conn"`...).
    pub fn balance(mut self, mode: &str) -> Self {
        self.config.balance = Some(Balance::parse(mode));
        self
    }

    pub fn priority(mut self, priority: i64) -> Self {
        self.config.priority = priority;
        self
    }

    pub fn strip_prefix(mut self, strip: bool) -> Self {
        self.config.strip_prefix = strip;
        self
    }

    /// Envia el `Host` del cliente al upstream (si no, su propia autoridad).
    pub fn preserve_host(mut self, preserve: bool) -> Self {
        self.config.preserve_host = preserve;
        self
    }

    /// Cabecera cuyo valor alimenta `consistent_hash`.
    pub fn hash_key(mut self, header: &str) -> Self {
        self.config.hash_key = header.to_string();
        self
    }

    /// Regla por defecto: responde cuando ninguna otra coincide.
    pub fn default(mut self, default: bool) -> Self {
        self.config.default = default;
        self
    }

    /// Agrega un upstream por URL.
    pub fn upstream(mut self, url: &str) -> Self {
        match ProxyTarget::new(url) {
            Ok(target) => self.targets.push(target),
            Err(e) => self.error = Some(e),
        }
        self
    }

    /// Alias de [`ProxyRouteBuilder::upstream`].
    pub fn to(self, url: &str) -> Self {
        self.upstream(url)
    }

    /// Agrega un upstream ya configurado (peso, nombre, cabeceras...).
    pub fn target(mut self, target: ProxyTarget) -> Self {
        self.targets.push(target);
        self
    }

    /// Valida y registra la regla en el proxy.
    pub fn build(self) -> Result<Arc<ProxyRule>, String> {
        if let Some(e) = self.error {
            return Err(e);
        }
        if self.targets.is_empty() {
            return Err("a proxy rule requires at least one upstream target".into());
        }
        let order = self.proxy.order.fetch_add(1, Ordering::SeqCst) + 1;
        let rule = ProxyRule::from_config(self.config, self.proxy.default_balance, order)?;
        for target in self.targets {
            rule.add_target(target);
        }
        Ok(self.proxy.add_rule(rule))
    }
}

// ------------------------------------------------------------------ proxy

/// El proxy inverso.
pub struct ProxyI {
    pub name: String,
    pub dashboard_path: String,
    pub metrics_path: String,
    pub metrics_stream_path: String,
    pub default_balance: Balance,
    pub max_request_body_bytes: usize,
    pub max_response_bytes: usize,
    pub response_timeout_seconds: f64,
    /// Agrega `X-ProxyI-Upstream` (la URL interna) a las respuestas.
    pub expose_upstream_header: bool,
    /// Quien puede leer el dashboard y las metricas (redes privadas por defecto).
    pub guard: Arc<EndpointGuard>,
    pub started_at: f64,
    pub metrics: MetricsBucket,
    rules: RwLock<Vec<Arc<ProxyRule>>>,
    default_rule: RwLock<Option<Arc<ProxyRule>>>,
    order: AtomicU64,
}

impl ProxyI {
    pub fn new(name: &str) -> ProxyI {
        let name = if name.trim().is_empty() { "proxyi" } else { name.trim() };
        ProxyI {
            name: name.to_string(),
            dashboard_path: DEFAULT_DASHBOARD_PATH.into(),
            metrics_path: DEFAULT_METRICS_PATH.into(),
            metrics_stream_path: DEFAULT_STREAM_PATH.into(),
            default_balance: Balance::RoundRobin,
            max_request_body_bytes: DEFAULT_MAX_REQUEST_BODY_BYTES,
            max_response_bytes: DEFAULT_MAX_RESPONSE_BYTES,
            response_timeout_seconds: DEFAULT_RESPONSE_TIMEOUT_SECONDS,
            expose_upstream_header: false,
            guard: Arc::new(EndpointGuard::default()),
            started_at: now_unix(),
            metrics: MetricsBucket::new(name),
            rules: RwLock::new(Vec::new()),
            default_rule: RwLock::new(None),
            order: AtomicU64::new(0),
        }
    }

    pub fn default_balance(mut self, mode: &str) -> ProxyI {
        self.default_balance = Balance::parse(mode);
        self
    }

    pub fn max_request_body_bytes(mut self, n: usize) -> ProxyI {
        self.max_request_body_bytes = n;
        self
    }

    pub fn max_response_bytes(mut self, n: usize) -> ProxyI {
        self.max_response_bytes = n;
        self
    }

    pub fn response_timeout(mut self, seconds: f64) -> ProxyI {
        self.response_timeout_seconds = if seconds.is_finite() { seconds.max(0.1) } else { 30.0 };
        self
    }

    pub fn expose_upstream_header(mut self, expose: bool) -> ProxyI {
        self.expose_upstream_header = expose;
        self
    }

    pub fn guard(mut self, guard: EndpointGuard) -> ProxyI {
        self.guard = Arc::new(guard);
        self
    }

    /// Rutas del dashboard, del snapshot y del stream.
    pub fn paths(mut self, dashboard: &str, metrics: &str, stream: &str) -> ProxyI {
        self.dashboard_path = dashboard.to_string();
        self.metrics_path = metrics.to_string();
        self.metrics_stream_path = stream.to_string();
        self
    }

    /// Una regla nueva (con el balanceo por defecto del proxy).
    pub fn route(&self) -> ProxyRouteBuilder<'_> {
        ProxyRouteBuilder {
            proxy: self,
            config: RuleConfig {
                preserve_host: true,
                ..RuleConfig::default()
            },
            targets: Vec::new(),
            error: None,
        }
    }

    pub fn vhost(&self, hosts: &[&str]) -> ProxyRouteBuilder<'_> {
        self.route().vhost(hosts)
    }

    pub fn location(&self, prefix: &str) -> ProxyRouteBuilder<'_> {
        self.route().location(prefix)
    }

    /// La regla por defecto (sin filtros).
    pub fn default_route(&self) -> ProxyRouteBuilder<'_> {
        self.route().default(true)
    }

    /// Registra una regla ya construida.
    pub fn add_rule(&self, rule: ProxyRule) -> Arc<ProxyRule> {
        let rule = Arc::new(rule);
        if rule.default {
            *self.default_rule.write().unwrap_or_else(|e| e.into_inner()) = Some(Arc::clone(&rule));
        }
        self.rules
            .write()
            .unwrap_or_else(|e| e.into_inner())
            .push(Arc::clone(&rule));
        rule
    }

    pub fn routes(&self) -> Vec<Arc<ProxyRule>> {
        self.rules.read().unwrap_or_else(|e| e.into_inner()).clone()
    }

    /// Reglas que coinciden, de la mas a la menos preferida.
    pub fn resolve_rules(&self, request: &Request) -> Vec<Arc<ProxyRule>> {
        let mut rows: Vec<Arc<ProxyRule>> = self.routes().into_iter().filter(|r| r.matches(request)).collect();
        if rows.is_empty() {
            return self
                .default_rule
                .read()
                .unwrap_or_else(|e| e.into_inner())
                .clone()
                .into_iter()
                .collect();
        }
        rows.sort_by(|a, b| {
            b.priority
                .cmp(&a.priority)
                .then(b.specificity().cmp(&a.specificity()))
                .then(a.order.cmp(&b.order))
        });
        rows
    }

    fn fallback_target(&self, request: &Request) -> Option<Arc<ProxyTarget>> {
        let rule = self.default_rule.read().unwrap_or_else(|e| e.into_inner()).clone()?;
        rule.choose_target(request)
    }

    fn method_not_allowed() -> Response {
        text_response(405, "Method Not Allowed").header("Allow", "GET")
    }

    /// Atiende una peticion: endpoints propios o reenvio al upstream elegido.
    pub fn dispatch(self: &Arc<Self>, request: &Request) -> Response {
        let path = request_path(request);
        let is_get = request.method.eq_ignore_ascii_case("GET") || request.method.eq_ignore_ascii_case("HEAD");
        if path == self.metrics_path {
            return if is_get {
                self.guard.check(request).unwrap_or_else(|| self.response_snapshot())
            } else {
                Self::method_not_allowed()
            };
        }
        if path == self.metrics_stream_path {
            if !is_get {
                return Self::method_not_allowed();
            }
            let (interval, max_points) = stream_query(request);
            return self.guarded_stream(request, interval, max_points);
        }
        if path == self.dashboard_path {
            return if is_get {
                self.guard.check(request).unwrap_or_else(|| self.response_dashboard())
            } else {
                Self::method_not_allowed()
            };
        }
        if has_dot_segments(&path) {
            // Las reglas comparan la ruta cruda: un segmento que el upstream
            // normalice podria escapar de un prefijo o de la base del destino.
            return text_response(400, "Bad Request: dot segments are not allowed");
        }

        let request_size = request.body.len();
        let started = Instant::now();
        self.metrics.begin_request(request_size);
        let mut rule: Option<Arc<ProxyRule>> = None;
        let mut target: Option<Arc<ProxyTarget>> = None;
        let mut error: Option<String> = None;
        let response = (|| {
            if request_size > self.max_request_body_bytes {
                return text_response(413, "Payload Too Large");
            }
            let Some(chosen_rule) = self.resolve_rules(request).into_iter().next() else {
                return text_response(404, "Not Found");
            };
            chosen_rule.metrics.mark_selected();
            chosen_rule.metrics.begin_request(request_size);
            rule = Some(Arc::clone(&chosen_rule));
            // Una regla con todos sus destinos apagados cae en la regla por
            // defecto, si la hay.
            let Some(chosen) = chosen_rule
                .choose_target(request)
                .or_else(|| self.fallback_target(request))
            else {
                error = Some("no upstream target".into());
                return text_response(502, "Bad Gateway");
            };
            chosen.metrics.begin_request(request_size);
            chosen.metrics.mark_selected();
            target = Some(Arc::clone(&chosen));
            match self.forward(request, &chosen_rule, &chosen) {
                Ok(response) => response,
                Err(e) => {
                    error = Some(e);
                    text_response(502, "Bad Gateway")
                }
            }
        })();
        let elapsed_ms = started.elapsed().as_secs_f64() * 1000.0;
        let body_size = match &response.body {
            Body::Full(b) => b.len(),
            Body::Stream(_) => 0,
        };
        let status = response.status;
        let err = error.as_deref();
        self.metrics.finish_request(status, body_size, elapsed_ms, err);
        if let Some(r) = &rule {
            r.metrics.finish_request(status, body_size, elapsed_ms, err);
        }
        if let Some(t) = &target {
            t.metrics.finish_request(status, body_size, elapsed_ms, err);
        }
        response
    }

    fn forward(&self, request: &Request, rule: &ProxyRule, target: &ProxyTarget) -> Result<Response, String> {
        let strip = if rule.strip_prefix {
            rule.path_prefix.as_str()
        } else {
            ""
        };
        let forward_path = target.build_forward_path(&request_path(request), request.query_string.trim(), strip);
        let mut headers = clean_request_headers(&request.headers);
        for (k, v) in &target.extra_headers {
            headers.set(k, v.clone());
        }
        let client_host = request.headers.get("host").map(str::trim).filter(|h| !h.is_empty());
        headers.set("X-Forwarded-For", canonical_ip(request.client.ip()).to_string());
        headers.set(
            "X-Forwarded-Host",
            client_host.map(str::to_string).unwrap_or_else(|| request_host(request)),
        );
        headers.set("X-Forwarded-Proto", if request.tls { "https" } else { "http" });
        headers.set("X-Forwarded-Port", forwarded_port(request));
        headers.set("X-ProxyI-Rule", rule.label());
        headers.set("X-ProxyI-Target", target.name.clone());
        headers.remove("host");
        let preserve = target.preserve_host && rule.preserve_host;
        match client_host {
            Some(host) if preserve => headers.set("Host", host),
            _ => headers.set("Host", target.authority.clone()),
        }

        let options = SendOptions {
            io_timeout: Duration::from_secs_f64(target.timeout_seconds),
            body_timeout: Duration::from_secs_f64(self.response_timeout_seconds),
            stream_unbounded: true,
            max_body: self.max_response_bytes,
            stream_all: false,
        };
        let upstream = match target
            .client
            .send(&request.method, &forward_path, &headers, &request.body, &options)
        {
            Ok(r) => r,
            Err(ClientError::TooLarge) => return Ok(text_response(502, "Bad Gateway: upstream response too large")),
            Err(ClientError::BodyTimeout(_)) => return Ok(text_response(504, "Gateway Timeout")),
            Err(ClientError::Incomplete(_)) => {
                return Ok(text_response(502, "Bad Gateway: incomplete upstream response"))
            }
            Err(e) => return Err(e.to_string()),
        };
        if !(100..=599).contains(&upstream.status) {
            return Err(format!("upstream answered status {}", upstream.status));
        }
        let mut response = Response::new(upstream.status);
        response.headers = clean_response_headers(&upstream.headers);
        if !upstream.reason.trim().is_empty() {
            response.reason = Some(upstream.reason.trim().to_string());
        }
        response.headers.set_default("X-ProxyI-Rule", rule.label());
        response.headers.set_default("X-ProxyI-Target", target.name.clone());
        if self.expose_upstream_header {
            response.headers.set_default("X-ProxyI-Upstream", target.url.clone());
        }
        match upstream.body {
            ResponseBody::Stream(chunks) => {
                // Cuerpos sin fin o eventos: se retransmiten segun llegan.
                response.headers.remove("content-length");
                response.body = Body::Stream(chunks);
            }
            ResponseBody::Full(data) => {
                if !response.headers.contains("content-length") {
                    response.headers.set("Content-Length", data.len().to_string());
                }
                response.body = Body::Full(data);
            }
        }
        Ok(response)
    }

    // ------------------------------------------------------- metricas

    pub fn snapshot(&self) -> Json {
        let rules = self.routes();
        let rule_rows: Vec<Json> = rules.iter().map(|r| r.snapshot(true)).collect();
        let mut targets: Vec<Json> = rules
            .iter()
            .flat_map(|r| r.targets())
            .map(|t| t.snapshot(true))
            .collect();
        let best = {
            let mut ranked: Vec<&Json> = targets.iter().collect();
            ranked.sort_by(|a, b| {
                let score = |j: &Json| j.get("score").and_then(Json::as_f64).unwrap_or(f64::INFINITY);
                let prio = |j: &Json| j.get("priority").and_then(Json::as_i64).unwrap_or(0);
                let name = |j: &Json| j.get("name").and_then(Json::as_str).unwrap_or("").to_string();
                score(a)
                    .total_cmp(&score(b))
                    .then(prio(a).cmp(&prio(b)))
                    .then(name(a).cmp(&name(b)))
            });
            ranked.first().map(|j| (*j).clone()).unwrap_or(Json::Null)
        };
        let total = targets.len();
        let supported = Json::Array(Balance::ALL.iter().map(|b| Json::from(b.as_str())).collect());
        obj! {
            "name" => self.name.as_str(),
            "started_at_unix" => self.started_at,
            "uptime_seconds" => round_to(now_unix() - self.started_at, 3),
            "dashboard_path" => self.dashboard_path.as_str(),
            "metrics_path" => self.metrics_path.as_str(),
            "metrics_stream_path" => self.metrics_stream_path.as_str(),
            "default_balance" => self.default_balance.as_str(),
            "supported_balancing" => supported,
            "rules_total" => rules.len(),
            "targets_total" => total,
            "rules" => Json::Array(rule_rows),
            "targets" => Json::Array(std::mem::take(&mut targets)),
            "best_target" => best,
            "summary" => self.metrics.snapshot(),
            "runtime" => "rust",
        }
    }

    pub fn response_snapshot(&self) -> Response {
        Response::json(&self.snapshot())
    }

    /// Stream NDJSON de snapshots (`interval` entre 0,1 y 60 s).
    pub fn response_stream(self: &Arc<Self>, interval: f64, max_points: Option<usize>) -> Response {
        let interval = if interval.is_finite() {
            interval.clamp(0.1, 60.0)
        } else {
            1.0
        };
        let shared = Arc::clone(self);
        let mut sent = 0usize;
        let chunks = std::iter::from_fn(move || {
            if max_points.is_some_and(|max| sent >= max) {
                return None;
            }
            if sent > 0 {
                thread::sleep(Duration::from_secs_f64(interval));
            }
            sent += 1;
            let mut line = shared.snapshot().dump().into_bytes();
            line.push(b'\n');
            Some(line)
        });
        Response::stream(chunks, "application/x-ndjson; charset=utf-8")
            .header("Cache-Control", "no-cache, no-store, must-revalidate")
            .header("Pragma", "no-cache")
            .header("Expires", "0")
            .header("X-Accel-Buffering", "no")
            .header("X-Content-Type-Options", "nosniff")
    }

    fn guarded_stream(self: &Arc<Self>, request: &Request, interval: f64, max_points: Option<usize>) -> Response {
        self.guard
            .guarded_stream(request, || self.response_stream(interval, max_points))
    }

    pub fn response_dashboard(&self) -> Response {
        Response::html(self.render_dashboard_html(&self.snapshot()))
    }

    /// Dashboard HTML.
    pub fn render_dashboard_html(&self, data: &Json) -> String {
        let empty = Json::object();
        let summary = data.get("summary").unwrap_or(&empty);
        let num = |j: &Json, k: &str| j.get(k).map(|v| v.to_string()).unwrap_or_else(|| "0".into());
        let card = |label: &str, value: String, hint: &str| {
            format!(
                "<article class=\"card\"><div class=\"k\">{}</div><div class=\"v\">{}</div><div class=\"hint\">{}</div></article>",
                html_escape(label),
                html_escape(&value),
                html_escape(hint)
            )
        };
        let mut rule_rows = String::new();
        for row in data.get("rules").and_then(Json::as_array).into_iter().flatten() {
            let mut bits = Vec::new();
            let strs = |k: &str| -> Vec<String> {
                row.get(k)
                    .and_then(Json::as_array)
                    .map(|a| a.iter().filter_map(|v| v.as_str().map(str::to_string)).collect())
                    .unwrap_or_default()
            };
            let hosts = strs("hosts");
            if !hosts.is_empty() {
                bits.push(format!("hosts={}", hosts.join(", ")));
            }
            for (key, label) in [("path", "path"), ("path_prefix", "prefix")] {
                if let Some(v) = row.get(key).and_then(Json::as_str).filter(|v| !v.is_empty()) {
                    bits.push(format!("{label}={v}"));
                }
            }
            if let Some(h) = row
                .get("header_equals")
                .filter(|h| matches!(h, Json::Object(o) if !o.is_empty()))
            {
                bits.push(format!("headers={}", h.dump()));
            }
            let targets_preview: Vec<String> = row
                .get("targets")
                .and_then(Json::as_array)
                .map(|a| {
                    a.iter()
                        .filter_map(|t| t.get("name").and_then(Json::as_str).map(str::to_string))
                        .collect()
                })
                .unwrap_or_default();
            let text = |k: &str| {
                row.get(k)
                    .and_then(Json::as_str)
                    .filter(|v| !v.is_empty())
                    .unwrap_or("-")
            };
            rule_rows.push_str(&format!(
                "<tr><td data-label=\"Name\"><code>{}</code></td><td data-label=\"Match\">{}</td><td data-label=\"Balance\">{}</td><td data-label=\"Targets\">{}</td><td data-label=\"Metrics\">{}</td></tr>",
                html_escape(text("name")),
                html_escape(&if bits.is_empty() { "-".to_string() } else { bits.join("; ") }),
                html_escape(text("balance")),
                html_escape(&if targets_preview.is_empty() { "-".to_string() } else { targets_preview.join(", ") }),
                html_escape(&row.get("metrics").map(|m| num(m, "requests_total")).unwrap_or_else(|| "0".into())),
            ));
        }
        let mut target_rows = String::new();
        for row in data.get("targets").and_then(Json::as_array).into_iter().flatten() {
            let m = row.get("metrics").unwrap_or(&empty);
            let mean = |k: &str| m.get(k).map(|s| num(s, "mean")).unwrap_or_else(|| "0".into());
            let text = |k: &str| {
                row.get(k)
                    .and_then(Json::as_str)
                    .filter(|v| !v.is_empty())
                    .unwrap_or("-")
            };
            target_rows.push_str(&format!(
                "<tr><td data-label=\"Target\"><code>{}</code></td><td data-label=\"URL\"><code>{}</code></td><td data-label=\"Load\">{}</td><td data-label=\"Latency\">{}</td><td data-label=\"Req size\">{}</td><td data-label=\"Resp size\">{}</td><td data-label=\"Errors\">{}</td><td data-label=\"Score\">{}</td></tr>",
                html_escape(text("name")),
                html_escape(text("url")),
                html_escape(&num(m, "current_load")),
                html_escape(&mean("latency_ms")),
                html_escape(&mean("request_bytes")),
                html_escape(&mean("response_bytes")),
                html_escape(&num(m, "errors_total")),
                html_escape(&num(row, "score")),
            ));
        }
        let stats_rows: String = [
            "requests_total",
            "responses_total",
            "errors_total",
            "active_requests",
            "bytes_in_total",
            "bytes_out_total",
        ]
        .iter()
        .map(|k| {
            format!(
                "<tr><td data-label=\"Metrica\">{}</td><td data-label=\"Valor\">{}</td></tr>",
                html_escape(k),
                html_escape(&num(summary, k))
            )
        })
        .collect();
        let best = data.get("best_target").unwrap_or(&Json::Null);
        let best_name = best.get("name").and_then(Json::as_str).unwrap_or("-");
        DASHBOARD_TEMPLATE
            .replace("{{NAME}}", &html_escape(&self.name))
            .replace(
                "{{CARDS1}}",
                &[
                    card("requests", num(summary, "requests_total"), "Requests procesadas por el proxy"),
                    card("responses", num(summary, "responses_total"), "Respuestas emitidas al cliente"),
                    card("errors", num(summary, "errors_total"), "Errores de transporte o upstream"),
                ]
                .concat(),
            )
            .replace(
                "{{CARDS2}}",
                &[
                    card("active", num(summary, "active_requests"), "Carga concurrente actual"),
                    card("bytes in", num(summary, "bytes_in_total"), "Tamano acumulado de peticiones"),
                    card("bytes out", num(summary, "bytes_out_total"), "Tamano acumulado de respuestas"),
                ]
                .concat(),
            )
            .replace(
                "{{DEFAULT_BALANCE}}",
                &html_escape(data.get("default_balance").and_then(Json::as_str).unwrap_or("-")),
            )
            .replace("{{RULES_TOTAL}}", &num(data, "rules_total"))
            .replace("{{TARGETS_TOTAL}}", &num(data, "targets_total"))
            .replace("{{BEST_NAME}}", &html_escape(best_name))
            .replace("{{STATS_ROWS}}", &stats_rows)
            .replace("{{BEST_JSON}}", &html_escape(&best.dump()))
            .replace(
                "{{RULE_ROWS}}",
                if rule_rows.is_empty() {
                    "<tr><td colspan=\"5\" class=\"muted\" style=\"padding:16px 20px;\">No hay reglas registradas.</td></tr>"
                } else {
                    &rule_rows
                },
            )
            .replace(
                "{{TARGET_ROWS}}",
                if target_rows.is_empty() {
                    "<tr><td colspan=\"8\" class=\"muted\" style=\"padding:16px 20px;\">No hay destinos registrados.</td></tr>"
                } else {
                    &target_rows
                },
            )
    }

    /// Registra en `app` el snapshot, el stream y el dashboard (protegidos
    /// por `guard`). El reenvio lo hace una ruta (o `App::fallback`) que
    /// llame a [`ProxyI::dispatch`].
    pub fn install(self: &Arc<Self>, app: &mut App) {
        app.register_guard(Arc::clone(&self.guard));
        let p = Arc::clone(self);
        app.api(&self.metrics_path.clone(), move |r: &Request| {
            p.guard.check(r).unwrap_or_else(|| p.response_snapshot())
        });
        let p = Arc::clone(self);
        app.api(&self.metrics_stream_path.clone(), move |r: &Request| {
            let (interval, max_points) = stream_query(r);
            p.guarded_stream(r, interval, max_points)
        });
        let p = Arc::clone(self);
        app.view(&self.dashboard_path.clone(), move |r: &Request| {
            p.guard.check(r).unwrap_or_else(|| p.response_dashboard())
        });
        app.proxy = Some(Arc::clone(self));
    }

    /// Quita todas las reglas y cierra las conexiones con los upstreams.
    pub fn close(&self) {
        for rule in self.routes() {
            for target in rule.targets() {
                target.client.close();
            }
        }
        self.rules.write().unwrap_or_else(|e| e.into_inner()).clear();
        *self.default_rule.write().unwrap_or_else(|e| e.into_inner()) = None;
    }
}

const DASHBOARD_TEMPLATE: &str = r#"<!doctype html>
<html lang="es">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>{{NAME}} metrics</title>
  <style>
    :root { color-scheme: light; --bg: #f7f7f2; --panel: #ffffff; --ink: #111827; --muted: #5b6472; --line: #d7d9df; --brand: #0f766e; --accent: #ca8a04; --shadow: 0 18px 40px rgba(17, 24, 39, 0.08); }
    * { box-sizing: border-box; }
    body { margin: 0; font-family: Inter, ui-sans-serif, system-ui, -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif; color: var(--ink);
      background: radial-gradient(circle at 20% 20%, rgba(15,118,110,0.12), transparent 28%), radial-gradient(circle at 80% 0%, rgba(202,138,4,0.12), transparent 22%), linear-gradient(180deg, #fff, var(--bg)); }
    a { color: var(--brand); text-decoration: none; }
    .wrap { max-width: 1320px; margin: 0 auto; padding: 28px 18px 56px; }
    .hero { background: linear-gradient(135deg, rgba(15,118,110,0.12), rgba(202,138,4,0.08)); border: 1px solid var(--line); border-radius: 26px; box-shadow: var(--shadow); padding: 24px; margin-bottom: 20px; }
    .hero h1 { margin: 0; font-size: clamp(2rem, 4vw, 3.3rem); letter-spacing: -0.04em; line-height: 1.03; }
    .hero p { margin: 10px 0 0; color: var(--muted); max-width: 72ch; }
    .grid { display: grid; grid-template-columns: repeat(3, minmax(0, 1fr)); gap: 12px; margin: 18px 0 24px; }
    .card { background: var(--panel); border: 1px solid var(--line); border-radius: 18px; padding: 16px; box-shadow: 0 8px 18px rgba(17, 24, 39, 0.05); }
    .k { color: var(--muted); font-size: 0.78rem; text-transform: uppercase; letter-spacing: 0.08em; font-weight: 700; }
    .v { margin-top: 8px; font-size: 1.7rem; font-weight: 800; letter-spacing: -0.03em; }
    .hint { margin-top: 8px; color: var(--muted); font-size: 0.88rem; line-height: 1.4; }
    .section { background: var(--panel); border: 1px solid var(--line); border-radius: 24px; box-shadow: var(--shadow); overflow: hidden; margin-bottom: 18px; }
    .section h2 { margin: 0; padding: 18px 20px 8px; font-size: 1.15rem; }
    .section p.lead { margin: 0; padding: 0 20px 16px; color: var(--muted); }
    table { width: 100%; border-collapse: collapse; }
    th, td { text-align: left; vertical-align: top; padding: 12px 20px; border-top: 1px solid var(--line); word-break: break-word; }
    th { background: rgba(15, 118, 110, 0.06); font-size: 0.82rem; text-transform: uppercase; letter-spacing: 0.08em; }
    code { font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace; background: rgba(17, 24, 39, 0.06); padding: 0.12em 0.35em; border-radius: 0.35rem; }
    .badge { display: inline-flex; align-items: center; gap: 8px; padding: 8px 12px; border-radius: 999px; background: rgba(202, 138, 4, 0.12); color: #7c4a00; font-weight: 700; font-size: 0.88rem; }
    @media (max-width: 960px) {
      .grid { grid-template-columns: 1fr; }
      table, thead, tbody, tr, th, td { display: block; }
      thead { display: none; }
      tr { border-top: 1px solid var(--line); }
      td { border-top: 0; }
      td::before { content: attr(data-label); display: block; margin-bottom: 4px; color: var(--muted); font-size: 0.76rem; text-transform: uppercase; letter-spacing: 0.08em; font-weight: 700; }
    }
  </style>
</head>
<body>
  <div class="wrap">
    <header class="hero">
      <div class="badge">ProxyI metrics area</div>
      <h1>{{NAME}}</h1>
      <p>Reglas tipo vhost/location, balanceo adaptativo y estadisticas por destino. Los datos que aparecen aqui salen del motor activo y pueden usarse para elegir el mejor upstream por latencia, carga o estabilidad.</p>
    </header>
    <section class="grid" aria-label="Resumen">{{CARDS1}}</section>
    <section class="grid" aria-label="Cargas">{{CARDS2}}</section>
    <section class="section">
      <h2>Estado operacional</h2>
      <p class="lead">El panel muestra la distribucion actual y una recomendacion de destino basada en la metrica agregada.</p>
      <table>
        <tbody>
          <tr><th>Campo</th><th>Valor</th></tr>
          <tr><td data-label="Campo">Balance por defecto</td><td data-label="Valor"><code>{{DEFAULT_BALANCE}}</code></td></tr>
          <tr><td data-label="Campo">Rutas</td><td data-label="Valor">{{RULES_TOTAL}}</td></tr>
          <tr><td data-label="Campo">Destinos</td><td data-label="Valor">{{TARGETS_TOTAL}}</td></tr>
          <tr><td data-label="Campo">Mejor destino</td><td data-label="Valor"><code>{{BEST_NAME}}</code></td></tr>
        </tbody>
      </table>
    </section>
    <section class="section">
      <h2>Metricas base</h2>
      <p class="lead">Media, desviacion estandar, incertidumbre y rango de confianza al 95% por destino.</p>
      <table>
        <thead><tr><th>Metrica</th><th>Valor</th></tr></thead>
        <tbody>{{STATS_ROWS}}</tbody>
      </table>
      <details style="border-top: 1px solid var(--line); padding: 0 20px 20px;">
        <summary style="cursor: pointer; padding: 14px 0; color: var(--brand); font-weight: 700;">Ver estadisticas detalladas del mejor destino</summary>
        <pre style="margin: 0; padding: 16px; border-radius: 16px; background: #0b1020; color: #e2e8f0; overflow: auto;">{{BEST_JSON}}</pre>
      </details>
    </section>
    <section class="section">
      <h2>Reglas</h2>
      <p class="lead">Las reglas se ordenan por prioridad y especificidad para comportarse como un vhost de proxy.</p>
      <table>
        <thead><tr><th>Nombre</th><th>Match</th><th>Balance</th><th>Targets</th><th>Requests</th></tr></thead>
        <tbody>{{RULE_ROWS}}</tbody>
      </table>
    </section>
    <section class="section">
      <h2>Destinos</h2>
      <p class="lead">Cada target conserva sus propias medias, desviacion, incertidumbre y score para permitir balanceo adaptativo.</p>
      <table>
        <thead><tr><th>Target</th><th>URL</th><th>Load</th><th>Latency</th><th>Request size</th><th>Response size</th><th>Errors</th><th>Score</th></tr></thead>
        <tbody>{{TARGET_ROWS}}</tbody>
      </table>
    </section>
  </div>
</body>
</html>"#;

#[cfg(test)]
mod tests {
    use super::*;
    use std::net::SocketAddr;

    fn req(path: &str, host: &str) -> Request {
        let r = Request::new("GET", path);
        if host.is_empty() {
            r
        } else {
            r.with_header("Host", host)
        }
    }

    fn rule(proxy: &ProxyI, mode: &str, names: &[&str]) -> Arc<ProxyRule> {
        let mut b = proxy.route().name(mode).balance(mode);
        for (i, n) in names.iter().enumerate() {
            b = b.target(
                ProxyTarget::new(&format!("http://127.0.0.1:{}", 9100 + i))
                    .unwrap()
                    .name(n),
            );
        }
        b.build().unwrap()
    }

    fn pick(rule: &ProxyRule, r: &Request) -> String {
        rule.choose_target(r).unwrap().name.clone()
    }

    #[test]
    fn balance_aliases() {
        assert_eq!(normalize_balance_mode("rr"), "round_robin");
        assert_eq!(normalize_balance_mode("Least-Conn"), "least_connections");
        assert_eq!(normalize_balance_mode("WRR"), "weighted_round_robin");
        assert_eq!(normalize_balance_mode("power-of-two"), "power_of_two_choices");
        assert_eq!(normalize_balance_mode("least_resp_time"), "round_robin");
        assert_eq!(normalize_balance_mode("leastresponse"), "round_robin");
        assert_eq!(normalize_balance_mode("least-resptime"), "least_response_time");
        assert_eq!(normalize_balance_mode("first"), "first_available");
        assert_eq!(normalize_balance_mode("nonsense"), "round_robin");
        for b in Balance::ALL {
            assert_eq!(Balance::parse(b.as_str()), b);
        }
    }

    #[test]
    fn running_stats_match_reference_values() {
        let mut s = RunningStats::default();
        for x in [2.0, 4.0, 4.0, 4.0, 5.0, 5.0, 7.0, 9.0] {
            s.observe(x);
        }
        let snap = s.snapshot();
        assert_eq!(snap.get("mean").and_then(Json::as_f64), Some(5.0));
        assert_eq!(snap.get("variance").and_then(Json::as_f64), Some(4.571429));
        assert_eq!(snap.get("min").and_then(Json::as_f64), Some(2.0));
        assert_eq!(snap.get("max").and_then(Json::as_f64), Some(9.0));
        assert_eq!(
            RunningStats::default().snapshot().get("mean").and_then(Json::as_f64),
            Some(0.0)
        );
    }

    #[test]
    fn round_robin_weighted_and_first_available() {
        let proxy = ProxyI::new("t");
        let rr = rule(&proxy, "round_robin", &["a", "b", "c"]);
        let r = req("/", "");
        let picks: Vec<String> = (0..6).map(|_| pick(&rr, &r)).collect();
        assert_eq!(picks, ["a", "b", "c", "a", "b", "c"]);
        // El snapshot no consume turnos.
        let _ = proxy.snapshot();
        assert_eq!(pick(&rr, &r), "a");

        let wrr = proxy
            .route()
            .balance("wrr")
            .target(
                ProxyTarget::new("http://127.0.0.1:9100")
                    .unwrap()
                    .name("heavy")
                    .weight(3),
            )
            .target(ProxyTarget::new("http://127.0.0.1:9101").unwrap().name("light"))
            .build()
            .unwrap();
        let picks: Vec<String> = (0..8).map(|_| pick(&wrr, &r)).collect();
        assert_eq!(picks[..4], ["heavy", "heavy", "light", "heavy"]);
        assert_eq!(picks.iter().filter(|p| *p == "heavy").count(), 6);

        let first = rule(&proxy, "first_available", &["one", "two"]);
        first.targets()[0].set_enabled(false);
        assert_eq!(pick(&first, &r), "two");
        first.targets()[1].set_enabled(false);
        assert!(first.choose_target(&r).is_none());
    }

    #[test]
    fn least_modes_hashes_and_best() {
        let proxy = ProxyI::new("t");
        let r = req("/", "");
        let lc = rule(&proxy, "least_connections", &["busy", "idle"]);
        lc.targets()[0].metrics.begin_request(0);
        assert_eq!(pick(&lc, &r), "idle");

        let lb = rule(&proxy, "least_bytes_out", &["busy", "idle"]);
        lb.targets()[0].metrics.begin_request(0);
        lb.targets()[0].metrics.finish_request(200, 4096, 1.0, None);
        lb.targets()[1].metrics.begin_request(0);
        lb.targets()[1].metrics.finish_request(200, 10, 1.0, None);
        assert_eq!(pick(&lb, &r), "idle");

        let best = rule(&proxy, "best", &["failing", "healthy"]);
        best.targets()[0].metrics.begin_request(0);
        best.targets()[0].metrics.finish_request(502, 0, 1.0, Some("refused"));
        assert_eq!(pick(&best, &r), "healthy");

        let ch = proxy
            .route()
            .balance("consistent_hash")
            .hash_key("X-User")
            .to("http://127.0.0.1:9100")
            .to("http://127.0.0.1:9101")
            .to("http://127.0.0.1:9102")
            .build()
            .unwrap();
        let user = |u: &str| pick(&ch, &req("/", "").with_header("X-User", u));
        assert!((0..10).all(|_| user("alice") == user("alice")));
        let distinct: std::collections::HashSet<String> = (0..50).map(|i| user(&format!("u{i}"))).collect();
        assert!(distinct.len() > 1);

        let ip = rule(&proxy, "ip_hash", &["a", "b", "c", "d"]);
        let from = |addr: &str, host: &str| {
            let a: SocketAddr = addr.parse().unwrap();
            pick(&ip, &req("/", host).with_client(a))
        };
        // Mismo cliente, distinto Host: el mismo destino.
        assert_eq!(from("198.51.100.7:1", "a.test"), from("198.51.100.7:2", "b.test"));

        let rnd = rule(&proxy, "random", &["x", "y"]);
        rnd.targets()[1].set_enabled(false);
        assert!((0..20).all(|_| pick(&rnd, &r) == "x"));
        let p2 = rule(&proxy, "power_of_two", &["x", "y", "z"]);
        assert!((0..20).all(|_| ["x", "y", "z"].contains(&pick(&p2, &r).as_str())));
    }

    #[test]
    fn rule_matching_and_resolution() {
        let proxy = ProxyI::new("t");
        let api = proxy
            .route()
            .name("api")
            .host("API.Example.Test")
            .host_contains("example")
            .host_regex(r"\.test$")
            .path_regex(r"^/v\d+/")
            .header_equals("X-Env", "Prod")
            .header_contains("x-role", "admin")
            .header_regex("user-agent", "^curl/")
            .methods(&["get", "post"])
            .to("http://127.0.0.1:9400")
            .build()
            .unwrap();
        let ok = req("/v2/users", "api.example.test:8080")
            .with_header("X-Env", "PROD")
            .with_header("X-Role", "superadmin")
            .with_header("User-Agent", "curl/8");
        assert!(api.matches(&ok));
        assert!(!api.matches(&req("/v2/users", "api.example.test")));
        let mut wrong_method = ok.clone();
        wrong_method.method = "DELETE".into();
        assert!(!api.matches(&wrong_method));
        assert_eq!(api.methods, ["GET", "POST"]);

        let wild = proxy
            .vhost(&["*.wild.test"])
            .to("http://127.0.0.1:9401")
            .build()
            .unwrap();
        assert!(wild.matches(&req("/", "a.wild.test")));
        assert!(!wild.matches(&req("/", "wild.test")));

        let proxy = ProxyI::new("t");
        proxy
            .location("/api")
            .name("prefix")
            .to("http://127.0.0.1:9300")
            .build()
            .unwrap();
        proxy
            .route()
            .name("exact")
            .path("/api/users")
            .to("http://127.0.0.1:9301")
            .build()
            .unwrap();
        proxy
            .default_route()
            .name("catch-all")
            .to("http://127.0.0.1:9302")
            .build()
            .unwrap();
        let first = |p: &str| proxy.resolve_rules(&req(p, "")).first().map(|r| r.name.clone());
        assert_eq!(first("/api/users").as_deref(), Some("exact"));
        assert_eq!(first("/api/other").as_deref(), Some("prefix"));
        assert_eq!(first("/apix").as_deref(), Some("catch-all"));
        assert_eq!(first("/elsewhere").as_deref(), Some("catch-all"));
        proxy
            .location("/api")
            .name("urgent")
            .priority(10)
            .to("http://127.0.0.1:9303")
            .build()
            .unwrap();
        assert_eq!(first("/api/users").as_deref(), Some("urgent"));

        // Errores del builder.
        assert!(ProxyI::new("x").route().build().is_err());
        assert!(ProxyI::new("x").route().path_regex("(").to("http://a").build().is_err());
        assert!(ProxyI::new("x").route().to("ftp://a").build().is_err());
    }

    #[test]
    fn path_helpers_and_headers() {
        assert!(path_has_prefix("/api", "/api") && path_has_prefix("/api/x", "/api/"));
        assert!(!path_has_prefix("/apix", "/api"));
        assert_eq!(strip_prefix("/api/users", "/api"), "/users");
        assert_eq!(strip_prefix("/api", "/api"), "/");
        assert_eq!(strip_prefix("/apix", "/api"), "/apix");
        for p in [
            "/a/../b",
            "/a/%2e%2e/b",
            "/a/%2E%2e%2fadmin",
            "/a\\..\\b",
            "/..;x/a",
            "/./a",
        ] {
            assert!(has_dot_segments(p), "{p}");
        }
        for p in ["/a/b", "/a/..b", "/a/b.c", "/.well-known/x"] {
            assert!(!has_dot_segments(p), "{p}");
        }
        let t = ProxyTarget::new("127.0.0.1:9000/base/").unwrap();
        assert_eq!(t.url, "http://127.0.0.1:9000/base");
        assert_eq!(t.build_forward_path("/api/x", "q=1", "/api"), "/base/x?q=1");
        assert_eq!(ProxyTarget::new("http://[::1]:81").unwrap().authority, "[::1]:81");

        let mut h = Headers::new();
        h.append("Connection", "X-Internal, keep-alive");
        h.append("X-Internal", "secret");
        h.append("Trailer", "X-Checksum");
        h.append("Content-Type", "text/plain");
        h.append("Set-Cookie", "a=1");
        h.append("Set-Cookie", "b=2");
        let clean = clean_response_headers(&h);
        let names: Vec<&str> = clean.iter().map(|(k, _)| k).collect();
        assert_eq!(names, ["Content-Type", "Set-Cookie", "Set-Cookie"]);
        let mut h = Headers::new();
        h.append("Forwarded", "for=1.2.3.4");
        h.append("X-Forwarded-For", "1.2.3.4");
        h.append("Connection", "X-Hop");
        h.append("X-Hop", "x");
        h.append("Accept", "*/*");
        assert_eq!(
            clean_request_headers(&h).iter().map(|(k, _)| k).collect::<Vec<_>>(),
            ["Accept"]
        );
    }

    #[test]
    fn snapshot_redacts_and_endpoints_answer_get_only() {
        let proxy = Arc::new(ProxyI::new("edge"));
        proxy
            .route()
            .name("secret")
            .header_equals("Authorization", "Bearer abc")
            .header_equals("X-Api-Key", "k")
            .target(
                ProxyTarget::new("http://127.0.0.1:9500")
                    .unwrap()
                    .header("X-Auth-Token", "t")
                    .header("X-Plain", "p"),
            )
            .build()
            .unwrap();
        let snap = proxy.snapshot().dump();
        assert!(!snap.contains("Bearer abc") && !snap.contains("\"k\"") && !snap.contains("\"t\""));
        assert!(snap.contains("[REDACTED]") && snap.contains("\"p\""));

        let mut post = req(&proxy.metrics_path.clone(), "");
        post.method = "POST".into();
        assert_eq!(proxy.dispatch(&post).status, 405);
        assert_eq!(proxy.dispatch(&req(&proxy.metrics_path.clone(), "")).status, 200);
        let dash = proxy.dispatch(&req(&proxy.dashboard_path.clone(), ""));
        assert!(dash.body_text().contains("ProxyI metrics area"));
        let outsider: SocketAddr = "8.8.8.8:1".parse().unwrap();
        assert_eq!(
            proxy
                .dispatch(&req(&proxy.dashboard_path.clone(), "").with_client(outsider))
                .status,
            403
        );
        let mut stream = proxy.dispatch(&req(&format!("{}?limit=2&interval=0", proxy.metrics_stream_path), ""));
        let Body::Stream(chunks) = std::mem::replace(&mut stream.body, Body::Full(Vec::new())) else {
            panic!("stream expected")
        };
        assert_eq!(chunks.count(), 2);
        assert_eq!(proxy.guard.active_streams(), 0);

        assert_eq!(proxy.dispatch(&req("/a/%2e%2e/b", "")).status, 400);
        assert_eq!(proxy.dispatch(&req("/nothing", "")).status, 404);
        let big = Arc::new(ProxyI::new("b").max_request_body_bytes(3));
        big.default_route().to("http://127.0.0.1:9").build().unwrap();
        assert_eq!(big.dispatch(&req("/", "").with_body(b"abcd".to_vec())).status, 413);
    }
}
