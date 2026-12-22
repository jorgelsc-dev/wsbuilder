//! Control de acceso y limite de streams de los endpoints operativos.
//!
//! Las metricas, sus streams NDJSON y el
//! dashboard de ProxyI describen rutas, errores y direcciones internas, y un
//! stream `follow` ocupa un hilo mientras el cliente lo mantenga abierto.
//! `EndpointGuard` los aparta de Internet por defecto (solo loopback y redes
//! privadas) y acota los streams.

use std::net::IpAddr;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, OnceLock};
use std::time::{Duration, Instant};

use crate::crypto::constant_time_eq;
use crate::http::{ChunkStream, Request, Response};
use crate::security::{canonical_ip, Network, SecurityPolicy};

pub const DEFAULT_MAX_STREAMS: usize = 4;
pub const DEFAULT_MAX_STREAM_SECONDS: f64 = 300.0;
/// Puntos de un stream de metricas sin `limit` ni `follow`.
pub const DEFAULT_STREAM_POINTS: usize = 5;

/// Loopback, RFC 1918, link-local, CGNAT y IPv6 unique-local.
pub const PRIVATE_NETWORKS: [&str; 9] = [
    "127.0.0.0/8",
    "10.0.0.0/8",
    "172.16.0.0/12",
    "192.168.0.0/16",
    "169.254.0.0/16",
    "100.64.0.0/10",
    "::1/128",
    "fc00::/7",
    "fe80::/10",
];
pub const LOOPBACK_NETWORKS: [&str; 2] = ["127.0.0.0/8", "::1/128"];

/// Quien puede leer el endpoint.
#[derive(Clone, Debug)]
pub enum Access {
    /// Cualquiera (`"*"`).
    Any,
    /// Loopback y redes privadas (por defecto).
    Private,
    /// Solo loopback.
    Loopback,
    /// Direcciones o redes CIDR propias.
    Networks(Vec<Network>),
}

impl Access {
    /// `"*"`, `"private"`, `"loopback"` o una lista de IPs/CIDR separadas por comas.
    pub fn parse(text: &str) -> Result<Access, String> {
        match text.trim() {
            "*" => Ok(Access::Any),
            "private" => Ok(Access::Private),
            "loopback" => Ok(Access::Loopback),
            list => {
                let mut networks = Vec::new();
                for item in list.split(',').map(str::trim).filter(|s| !s.is_empty()) {
                    networks.push(
                        Network::parse(item)
                            .ok_or_else(|| format!("invalid address or network in access: {item:?}"))?,
                    );
                }
                Ok(Access::Networks(networks))
            }
        }
    }

    fn networks(&self) -> Option<Vec<Network>> {
        let parse = |items: &[&str]| items.iter().filter_map(|n| Network::parse(n)).collect();
        match self {
            Access::Any => None,
            Access::Private => Some(parse(&PRIVATE_NETWORKS)),
            Access::Loopback => Some(parse(&LOOPBACK_NETWORKS)),
            Access::Networks(n) => Some(n.clone()),
        }
    }
}

type Authorize = Arc<dyn Fn(&Request) -> bool + Send + Sync>;

/// Quien puede leer un endpoint operativo y cuantos streams pueden correr.
///
/// * `access`: [`Access::Private`] por defecto.
/// * `token`: si se define, hay que enviar tambien `Authorization: Bearer <token>`.
/// * `authorize(request) -> bool`: si se define, decide solo.
/// * `max_streams`: streams NDJSON simultaneos; los demas reciben 429.
/// * `max_stream_seconds`: un stream termina tras este tiempo, aun con `follow`.
pub struct EndpointGuard {
    access: Access,
    networks: Option<Vec<Network>>,
    token: Option<String>,
    authorize: Option<Authorize>,
    pub max_streams: usize,
    pub max_stream_seconds: f64,
    active: Arc<AtomicUsize>,
    /// Politica de seguridad de la app, para resolver la IP real tras
    /// proxies de confianza. La asigna `App::finalize`.
    pub(crate) security: OnceLock<Arc<SecurityPolicy>>,
}

impl Default for EndpointGuard {
    fn default() -> Self {
        EndpointGuard::new(Access::Private)
    }
}

impl std::fmt::Debug for EndpointGuard {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("EndpointGuard")
            .field("access", &self.access)
            .field("token", &self.token.as_ref().map(|_| "[REDACTED]"))
            .field("max_streams", &self.max_streams)
            .finish()
    }
}

impl EndpointGuard {
    pub fn new(access: Access) -> EndpointGuard {
        EndpointGuard {
            networks: access.networks(),
            access,
            token: None,
            authorize: None,
            max_streams: DEFAULT_MAX_STREAMS,
            max_stream_seconds: DEFAULT_MAX_STREAM_SECONDS,
            active: Arc::new(AtomicUsize::new(0)),
            security: OnceLock::new(),
        }
    }

    /// Sin restriccion de red (`access="*"`).
    pub fn public() -> EndpointGuard {
        EndpointGuard::new(Access::Any)
    }

    pub fn token(mut self, token: &str) -> EndpointGuard {
        self.token = (!token.is_empty()).then(|| token.to_string());
        self
    }

    pub fn authorize<F: Fn(&Request) -> bool + Send + Sync + 'static>(mut self, f: F) -> EndpointGuard {
        self.authorize = Some(Arc::new(f));
        self
    }

    pub fn max_streams(mut self, n: usize) -> EndpointGuard {
        self.max_streams = n.max(1);
        self
    }

    pub fn max_stream_seconds(mut self, seconds: f64) -> EndpointGuard {
        self.max_stream_seconds = seconds.max(1.0);
        self
    }

    pub fn access(&self) -> &Access {
        &self.access
    }

    pub fn active_streams(&self) -> usize {
        self.active.load(Ordering::SeqCst)
    }

    fn client_ip(&self, request: &Request) -> IpAddr {
        self.security
            .get()
            .and_then(|s| s.resolve_client_ip(request))
            .unwrap_or_else(|| canonical_ip(request.client.ip()))
    }

    /// `None` si la peticion puede seguir; si no, la respuesta de rechazo.
    pub fn check(&self, request: &Request) -> Option<Response> {
        if let Some(authorize) = &self.authorize {
            return if authorize(request) {
                None
            } else {
                Some(Response::text("Forbidden").status(403))
            };
        }
        if let Some(networks) = &self.networks {
            let ip = self.client_ip(request);
            if !networks.iter().any(|n| n.contains(&ip)) {
                return Some(
                    Response::text("Forbidden: this endpoint only answers allowed networks (see the access= option)")
                        .status(403),
                );
            }
        }
        if let Some(token) = &self.token {
            let supplied = request.headers.get_or_empty("authorization");
            let (scheme, value) = supplied.split_once(' ').unwrap_or((supplied, ""));
            if !scheme.eq_ignore_ascii_case("bearer") || !constant_time_eq(value.trim().as_bytes(), token.as_bytes()) {
                return Some(
                    Response::text("Unauthorized")
                        .status(401)
                        .header("WWW-Authenticate", "Bearer realm=\"wsbuilder\""),
                );
            }
        }
        None
    }

    /// Reserva un hueco de stream; `None` si estan todos ocupados.
    pub fn acquire_stream(&self) -> Option<StreamPermit> {
        crate::atomic::try_update(&self.active, |n| (n < self.max_streams).then_some(n + 1))
            .ok()
            .map(|_| StreamPermit(Arc::clone(&self.active)))
    }

    /// Envuelve un stream reservado: termina a `max_stream_seconds` y libera
    /// el hueco al acabar (o si el cliente se va).
    pub fn bounded(&self, permit: StreamPermit, chunks: ChunkStream) -> ChunkStream {
        let deadline = Instant::now() + Duration::from_secs_f64(self.max_stream_seconds);
        let mut chunks = chunks;
        let mut done = false;
        Box::new(std::iter::from_fn(move || {
            let _hold = &permit;
            if done {
                return None;
            }
            let chunk = chunks.next();
            if chunk.is_none() || Instant::now() >= deadline {
                done = true;
            }
            chunk
        }))
    }

    pub fn too_many_streams(&self) -> Response {
        Response::text("Too Many Requests: metrics stream limit reached")
            .status(429)
            .header("Retry-After", "5")
    }

    /// Aplica `check`, reserva un hueco y acota el stream que devuelve `build`.
    pub fn guarded_stream<F: FnOnce() -> Response>(&self, request: &Request, build: F) -> Response {
        if let Some(refusal) = self.check(request) {
            return refusal;
        }
        let Some(permit) = self.acquire_stream() else {
            return self.too_many_streams();
        };
        let mut response = build();
        // Si no es un stream, el hueco se libera al soltar el permiso.
        if let crate::http::Body::Stream(inner) =
            std::mem::replace(&mut response.body, crate::http::Body::Full(Vec::new()))
        {
            response.body = crate::http::Body::Stream(self.bounded(permit, inner));
        }
        response
    }
}

/// Hueco de stream reservado; se libera al soltarlo.
pub struct StreamPermit(Arc<AtomicUsize>);

impl Drop for StreamPermit {
    fn drop(&mut self) {
        let _ = crate::atomic::try_update(&self.0, |n| Some(n.saturating_sub(1)));
    }
}

/// `interval`, `limit` y `follow` de un stream de metricas.
/// Acepta tambien `max_points`/`points` como alias de `limit`.
pub fn stream_query(request: &Request) -> (f64, Option<usize>) {
    let interval = request
        .query_param("interval")
        .and_then(|v| v.trim().parse::<f64>().ok())
        .filter(|v| v.is_finite())
        .unwrap_or(1.0);
    let limit = request
        .query_param("limit")
        .or_else(|| request.query_param("max_points"))
        .or_else(|| request.query_param("points"))
        .filter(|v| !v.trim().is_empty());
    let max_points = match limit {
        Some(text) => match text.trim().parse::<i64>() {
            Ok(n) if n <= 0 => None,
            Ok(n) => Some(n as usize),
            Err(_) => Some(DEFAULT_STREAM_POINTS),
        },
        None => {
            let follow = request.query_param("follow").unwrap_or("").trim().to_ascii_lowercase();
            if matches!(follow.as_str(), "1" | "true" | "yes" | "on") {
                None
            } else {
                Some(DEFAULT_STREAM_POINTS)
            }
        }
    };
    (interval, max_points)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::net::SocketAddr;

    fn req(ip: &str) -> Request {
        let addr: SocketAddr = format!("{ip}:5000").parse().unwrap();
        Request::new("GET", "/m").with_client(addr)
    }

    #[test]
    fn networks_tokens_and_authorize() {
        let g = EndpointGuard::default();
        assert!(g.check(&req("127.0.0.1")).is_none());
        assert!(g.check(&req("10.1.2.3")).is_none());
        assert_eq!(g.check(&req("8.8.8.8")).unwrap().status, 403);
        let g = EndpointGuard::new(Access::Loopback);
        assert_eq!(g.check(&req("10.1.2.3")).unwrap().status, 403);
        let g = EndpointGuard::public().token("s3cret");
        assert_eq!(g.check(&req("8.8.8.8")).unwrap().status, 401);
        assert!(g
            .check(&req("8.8.8.8").with_header("Authorization", "Bearer s3cret"))
            .is_none());
        let g = EndpointGuard::default().authorize(|r| r.headers.contains("x-ok"));
        assert!(g.check(&req("8.8.8.8").with_header("X-Ok", "1")).is_none());
        assert_eq!(g.check(&req("127.0.0.1")).unwrap().status, 403);
        assert!(matches!(Access::parse("10.0.0.0/8, 1.2.3.4"), Ok(Access::Networks(n)) if n.len() == 2));
        assert!(Access::parse("nope").is_err());
    }

    #[test]
    fn streams_are_counted_and_bounded() {
        let g = EndpointGuard::public().max_streams(1);
        let p = g.acquire_stream().unwrap();
        assert!(g.acquire_stream().is_none());
        drop(p);
        let p = g.acquire_stream().unwrap();
        let stream = g.bounded(p, Box::new((0..3).map(|i| vec![i])));
        assert_eq!(g.active_streams(), 1);
        assert_eq!(stream.count(), 3);
        assert_eq!(g.active_streams(), 0);
        let (i, n) = stream_query(&Request::new("GET", "/s?interval=0.5&limit=2"));
        assert_eq!((i, n), (0.5, Some(2)));
        assert_eq!(stream_query(&Request::new("GET", "/s?follow=1")).1, None);
        assert_eq!(stream_query(&Request::new("GET", "/s")).1, Some(DEFAULT_STREAM_POINTS));
        assert_eq!(stream_query(&Request::new("GET", "/s?limit=0")).1, None);
    }
}
