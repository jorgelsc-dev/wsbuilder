//! Metricas de la aplicacion: conexiones, peticiones, WebSocket, trafico y
//! errores, con instantanea JSON y stream NDJSON.
//!
//! Las etiquetas (rutas, metodos) vienen
//! del cliente, asi que cada mapa guarda como mucho `max_tracked_labels`
//! entradas y agrupa el resto en `__other__`.

use std::collections::BTreeMap;
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::Duration;

use crate::http::Response;
use crate::json::Json;
use crate::obj;
use crate::timeutil::{iso_utc, now_unix, round_to};

pub const DEFAULT_MAX_TRACKED_LABELS: usize = 1000;
pub const OVERFLOW_LABEL: &str = "__other__";

/// Proveedor de campos extra para la instantanea.
pub type ExtraSnapshot = Arc<dyn Fn() -> Json + Send + Sync>;

#[derive(Default)]
struct Inner {
    active_tcp: u64,
    total_tcp: u64,
    active_http: u64,
    total_http_requests: u64,
    total_http_responses: u64,
    http_methods: BTreeMap<String, u64>,
    http_paths: BTreeMap<String, u64>,
    http_status: BTreeMap<String, u64>,
    http_total_ms: f64,
    http_max_ms: f64,
    active_ws: u64,
    total_ws: u64,
    ws_paths: BTreeMap<String, u64>,
    ws_in: u64,
    ws_out: u64,
    ws_bytes_in: u64,
    ws_bytes_out: u64,
    bytes_in: u64,
    bytes_out: u64,
    errors: u64,
    last_error: String,
}

/// Contadores de la aplicacion, seguros entre hilos.
pub struct AppMetrics {
    pub app_name: String,
    pub started_at: f64,
    max_labels: usize,
    inner: Mutex<Inner>,
    extra: Mutex<Option<ExtraSnapshot>>,
}

fn inc(map: &mut BTreeMap<String, u64>, key: &str, max: usize) {
    let key = if !map.contains_key(key) && map.len() >= max {
        OVERFLOW_LABEL
    } else {
        key
    };
    *map.entry(key.to_string()).or_insert(0) += 1;
}

fn map_json(map: &BTreeMap<String, u64>) -> Json {
    Json::Object(map.iter().map(|(k, v)| (k.clone(), Json::from(*v))).collect())
}

impl AppMetrics {
    pub fn new(app_name: &str) -> AppMetrics {
        AppMetrics::with_limit(app_name, DEFAULT_MAX_TRACKED_LABELS)
    }

    pub fn with_limit(app_name: &str, max_tracked_labels: usize) -> AppMetrics {
        AppMetrics {
            app_name: app_name.to_string(),
            started_at: now_unix(),
            max_labels: max_tracked_labels.max(1),
            inner: Mutex::new(Inner::default()),
            extra: Mutex::new(None),
        }
    }

    fn lock(&self) -> std::sync::MutexGuard<'_, Inner> {
        self.inner.lock().unwrap_or_else(|p| p.into_inner())
    }

    pub fn set_extra_snapshot_provider(&self, provider: Option<ExtraSnapshot>) {
        *self.extra.lock().unwrap_or_else(|p| p.into_inner()) = provider;
    }

    pub fn tcp_connection_open(&self) {
        let mut i = self.lock();
        i.active_tcp += 1;
        i.total_tcp += 1;
    }

    pub fn tcp_connection_close(&self) {
        let mut i = self.lock();
        i.active_tcp = i.active_tcp.saturating_sub(1);
    }

    pub fn http_request_started(&self, method: &str, path: &str, body_size: usize) {
        let max = self.max_labels;
        let mut i = self.lock();
        i.active_http += 1;
        i.total_http_requests += 1;
        i.bytes_in += body_size as u64;
        let method = if method.is_empty() {
            "UNKNOWN".to_string()
        } else {
            method.to_ascii_uppercase()
        };
        inc(&mut i.http_methods, &method, max);
        inc(&mut i.http_paths, if path.is_empty() { "/" } else { path }, max);
    }

    pub fn http_response_sent(&self, status: u16, body_size: usize, duration_ms: f64) {
        let max = self.max_labels;
        let mut i = self.lock();
        i.active_http = i.active_http.saturating_sub(1);
        i.total_http_responses += 1;
        i.bytes_out += body_size as u64;
        inc(&mut i.http_status, &status.to_string(), max);
        let d = duration_ms.max(0.0);
        i.http_total_ms += d;
        if d > i.http_max_ms {
            i.http_max_ms = d;
        }
    }

    /// Termina una peticion interrumpida sin contar respuesta.
    pub fn http_request_aborted(&self) {
        let mut i = self.lock();
        i.active_http = i.active_http.saturating_sub(1);
    }

    pub fn ws_opened(&self, path: &str) {
        let max = self.max_labels;
        let mut i = self.lock();
        i.active_ws += 1;
        i.total_ws += 1;
        inc(&mut i.ws_paths, path, max);
    }

    pub fn ws_closed(&self) {
        let mut i = self.lock();
        i.active_ws = i.active_ws.saturating_sub(1);
    }

    pub fn ws_message_in(&self, size: usize) {
        let mut i = self.lock();
        i.ws_in += 1;
        i.ws_bytes_in += size as u64;
        i.bytes_in += size as u64;
    }

    pub fn ws_message_out(&self, size: usize) {
        let mut i = self.lock();
        i.ws_out += 1;
        i.ws_bytes_out += size as u64;
        i.bytes_out += size as u64;
    }

    pub fn error(&self, place: &str, message: &str) {
        let mut i = self.lock();
        i.errors += 1;
        i.last_error = format!("{place}: {message}");
    }

    /// Instantanea en JSON.
    pub fn snapshot(&self) -> Json {
        let now = now_unix();
        let mut data = {
            let i = self.lock();
            let avg = if i.total_http_responses > 0 {
                i.http_total_ms / i.total_http_responses as f64
            } else {
                0.0
            };
            obj! {
                "app_name" => self.app_name.clone(),
                "runtime" => "rust",
                "timestamp_unix" => now,
                "timestamp_utc" => iso_utc(now),
                "started_at_unix" => self.started_at,
                "started_at_utc" => iso_utc(self.started_at),
                "uptime_seconds" => round_to(now - self.started_at, 3),
                "connections" => obj! {
                    "tcp_active" => i.active_tcp,
                    "tcp_total" => i.total_tcp,
                    "http_inflight" => i.active_http,
                    "ws_active" => i.active_ws,
                },
                "http" => obj! {
                    "requests_total" => i.total_http_requests,
                    "responses_total" => i.total_http_responses,
                    "methods" => map_json(&i.http_methods),
                    "paths" => map_json(&i.http_paths),
                    "status" => map_json(&i.http_status),
                    "duration_ms_avg" => round_to(avg, 3),
                    "duration_ms_max" => round_to(i.http_max_ms, 3),
                },
                "websocket" => obj! {
                    "upgrades_total" => i.total_ws,
                    "paths" => map_json(&i.ws_paths),
                    "messages_in_total" => i.ws_in,
                    "messages_out_total" => i.ws_out,
                    "bytes_in_total" => i.ws_bytes_in,
                    "bytes_out_total" => i.ws_bytes_out,
                },
                "traffic" => obj! {
                    "bytes_in_total" => i.bytes_in,
                    "bytes_out_total" => i.bytes_out,
                },
                "errors" => obj! {
                    "total" => i.errors,
                    "last" => i.last_error.clone(),
                },
            }
        };
        let provider = self.extra.lock().unwrap_or_else(|p| p.into_inner()).clone();
        if let Some(provider) = provider {
            let extra = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| provider()))
                .unwrap_or_else(|_| obj! { "metrics_provider_error" => "panic" });
            if let Json::Object(fields) = extra {
                for (k, v) in fields {
                    data.set(&k, v);
                }
            }
        }
        data
    }

    pub fn response_snapshot(&self) -> Response {
        Response::json(&self.snapshot())
    }

    /// Stream NDJSON: una instantanea por linea cada `interval` segundos
    /// (0.1..=60), hasta `max_points` lineas (`None` = sin fin).
    pub fn response_stream(self: &Arc<Self>, interval: f64, max_points: Option<usize>) -> Response {
        let interval = interval.clamp(0.1, 60.0);
        let metrics = Arc::clone(self);
        let mut sent = 0usize;
        let chunks = std::iter::from_fn(move || {
            if let Some(max) = max_points {
                if sent >= max {
                    return None;
                }
            }
            if sent > 0 {
                thread::sleep(Duration::from_secs_f64(interval));
            }
            sent += 1;
            let mut line = metrics.snapshot().dump().into_bytes();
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
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn counts_and_bounds_labels() {
        let m = AppMetrics::with_limit("t", 2);
        for p in ["/a", "/b", "/c", "/d"] {
            m.http_request_started("get", p, 10);
            m.http_response_sent(200, 5, 1.5);
        }
        let s = m.snapshot();
        let paths = s.get("http").unwrap().get("paths").unwrap();
        assert_eq!(paths.get(OVERFLOW_LABEL).and_then(Json::as_i64), Some(2));
        assert_eq!(
            s.get("traffic").unwrap().get("bytes_in_total").and_then(Json::as_i64),
            Some(40)
        );
        assert_eq!(
            s.get("http")
                .unwrap()
                .get("methods")
                .unwrap()
                .get("GET")
                .and_then(Json::as_i64),
            Some(4)
        );
    }

    #[test]
    fn stream_is_bounded() {
        let m = Arc::new(AppMetrics::new("t"));
        let r = m.response_stream(0.1, Some(2));
        match r.body {
            crate::http::Body::Stream(s) => assert_eq!(s.count(), 2),
            _ => panic!("expected stream"),
        }
    }
}
