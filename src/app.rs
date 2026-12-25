//! La aplicacion: registro de rutas (`view`, `api`, `ws`), dispatch,
//! CORS, redirecciones de barra final, workers por vista con afinidad
//! firmada, cache de vistas, metricas, seguridad, logs y docs automaticas.
//!
//! La `App` se congela en un `Arc<App>` inmutable al arrancar (`finalize`) y
//! los handlers capturan lo que necesiten (`Arc<MemoryCache>`,
//! `Arc<AppMetrics>`...). Asi el compilador garantiza que no hay carreras de
//! datos entre hilos.

use std::collections::{BTreeMap, HashMap};
use std::io;
use std::net::ToSocketAddrs;
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::sync::Arc;

use crate::access::{stream_query, EndpointGuard};
use crate::cache::ViewCache;
use crate::crypto::{constant_time_eq, hex, hmac_sha256, normalize_uuid, random_bytes};
use crate::http::{build_set_cookie, CookieOptions, IntoResponse, Request, Response, SameSite};
use crate::json::Json;
use crate::logs::{Level, Logger};
use crate::metrics::AppMetrics;
use crate::obj;
use crate::router::{Handler, Route, RouteKind, Router};
use crate::security::{SecurityConfig, SecurityPolicy};
use crate::server::{Server, ServerConfig};
use crate::tasks::TaskManager;
use crate::timeutil::now_unix;
use crate::workers::{panic_message, RouteError, RoutePool};
use crate::ws::{AllowedOrigins, CloseCallback, MessageCallback, OriginCheck, WebSocket, WsOptions};

pub const THREAD_COOKIE_NAME: &str = "wsbuilder-thread";
pub const THREAD_RESPONSE_ID_HEADER: &str = "WSBuilder-Thread";
pub const THREAD_RESPONSE_MODE_HEADER: &str = "WSBuilder-Thread-Mode";
/// Metodos que anuncia `OPTIONS *`.
pub const SERVER_METHODS: &str = "DELETE, GET, HEAD, OPTIONS, PATCH, POST, PUT";

/// Handler de una ruta WebSocket.
pub type WsHandler = Arc<dyn Fn(&mut WebSocket, &Request) + Send + Sync>;

/// Ruta WebSocket registrada, con opciones encadenables.
pub struct WsRoute {
    pub path: String,
    pub handler: WsHandler,
    pub options: WsOptions,
}

impl WsRoute {
    pub fn subprotocols(&mut self, protocols: &[&str]) -> &mut WsRoute {
        let joined = protocols.join(",");
        self.options.subprotocols = crate::ws::normalize_protocols(&joined).unwrap_or_else(|e| panic!("{e}"));
        self
    }
    pub fn idle_timeout(&mut self, seconds: f64) -> &mut WsRoute {
        self.options.idle_timeout = seconds.max(0.0);
        self
    }
    /// Ping cada `interval` segundos y cierre si el pong tarda mas de `pong_timeout`.
    pub fn keepalive(&mut self, interval: f64, pong_timeout: f64) -> &mut WsRoute {
        self.options.keepalive_interval = interval.max(0.0);
        self.options.pong_timeout = pong_timeout.max(0.0);
        self
    }
    pub fn auto_pong(&mut self, enabled: bool) -> &mut WsRoute {
        self.options.auto_pong = enabled;
        self
    }
    pub fn io_poll_interval(&mut self, seconds: f64) -> &mut WsRoute {
        self.options.io_poll_interval = seconds.max(0.1);
        self
    }
    pub fn ping_payload(&mut self, payload: &[u8]) -> &mut WsRoute {
        assert!(payload.len() <= 125, "WebSocket ping payload must be at most 125 bytes");
        self.options.ping_payload = payload.to_vec();
        self
    }
    pub fn max_frame_bytes(&mut self, n: usize) -> &mut WsRoute {
        assert!(n >= 1, "WebSocket max_frame_bytes must be at least 1 byte");
        self.options.max_frame_bytes = Some(n);
        self
    }
    pub fn max_message_bytes(&mut self, n: usize) -> &mut WsRoute {
        assert!(n >= 1, "WebSocket max_message_bytes must be at least 1 byte");
        self.options.max_message_bytes = Some(n);
        self
    }
    pub fn allowed_origins(&mut self, origins: AllowedOrigins) -> &mut WsRoute {
        self.options.allowed_origins = Some(origins);
        self
    }
    pub fn check_origin<F: Fn(&str, &Request) -> bool + Send + Sync + 'static>(&mut self, f: F) -> &mut WsRoute {
        let check: OriginCheck = Arc::new(f);
        self.options.check_origin = Some(check);
        self
    }
    pub fn on_close<F: Fn(u16, &str) + Send + Sync + 'static>(&mut self, f: F) -> &mut WsRoute {
        let cb: CloseCallback = Arc::new(f);
        self.options.on_close = Some(cb);
        self
    }
    pub fn on_error<F: Fn(&str) + Send + Sync + 'static>(&mut self, f: F) -> &mut WsRoute {
        let cb: MessageCallback = Arc::new(f);
        self.options.on_error = Some(cb);
        self
    }
    pub fn on_timeout<F: Fn(&str) + Send + Sync + 'static>(&mut self, f: F) -> &mut WsRoute {
        let cb: MessageCallback = Arc::new(f);
        self.options.on_timeout = Some(cb);
        self
    }
}

type StartupHook = Box<dyn Fn() + Send + Sync>;
type BeforeHook = Box<dyn Fn(&Request) -> Option<Response> + Send + Sync>;
type AfterHook = Box<dyn Fn(&Request, &mut Response) + Send + Sync>;

struct DocsConfig {
    path: String,
    json_path: String,
    title: String,
    description: String,
}

/// La aplicacion.
pub struct App {
    pub name: String,
    pub router: Router,
    pub ws_routes: HashMap<String, WsRoute>,
    /// Valor de `Access-Control-Allow-Origin` para rutas API ("" = sin CORS).
    pub cors_allow_origin: String,
    /// Responde 308 a `/x/` cuando solo existe `/x` (y al reves).
    pub redirect_slashes: bool,
    /// Politica de `Origin` por defecto para las rutas WebSocket.
    pub ws_allowed_origins: AllowedOrigins,
    pub metrics: Option<Arc<AppMetrics>>,
    pub security: Option<Arc<SecurityPolicy>>,
    pub view_cache: Option<Arc<ViewCache>>,
    pub logs: Arc<Logger>,
    pub tasks: Arc<TaskManager>,
    startup_hooks: Vec<StartupHook>,
    thread_cookie_secret: Vec<u8>,
    pub thread_cookie_name: String,
    docs: Option<DocsConfig>,
    /// Loggers de los endpoints RPC, asignados en `finalize`.
    rpc_loggers: Vec<crate::rpc::LoggerSlot>,
    /// Guardias de endpoints operativos (metricas, ProxyI).
    guards: Vec<Arc<EndpointGuard>>,
    /// Proxy instalado con `ProxyI::install` (sale en metricas y describe).
    pub proxy: Option<Arc<crate::proxy::ProxyI>>,
    /// Fuente de TLS (`enable_tls`); `run_with` la usa si `ServerConfig.tls` es `None`.
    pub tls: Option<Arc<dyn crate::tls::TlsProvider>>,
    /// Tokens ML-DSA (`enable_pq_tokens`).
    pub pq_tokens: Option<Arc<crate::tokens::TokenAuthority>>,
    /// Handler para las peticiones que no coinciden con ninguna ruta.
    fallback: Option<Handler>,
    /// Filtros de todas las peticiones (`before`).
    before: Vec<BeforeHook>,
    /// Retoques de todas las respuestas (`after`).
    after: Vec<AfterHook>,
    finalized: bool,
}

impl Default for App {
    fn default() -> Self {
        App::new()
    }
}

impl App {
    pub fn new() -> App {
        let mut secret = vec![0u8; 32];
        random_bytes(&mut secret);
        App {
            name: "wsbuilder-app".into(),
            router: Router::new(),
            ws_routes: HashMap::new(),
            cors_allow_origin: String::new(),
            redirect_slashes: true,
            ws_allowed_origins: AllowedOrigins::SameOrigin,
            metrics: None,
            security: None,
            view_cache: None,
            logs: Arc::new(Logger::default()),
            tasks: Arc::new(TaskManager::default()),
            startup_hooks: Vec::new(),
            thread_cookie_secret: secret,
            thread_cookie_name: THREAD_COOKIE_NAME.into(),
            docs: None,
            rpc_loggers: Vec::new(),
            guards: Vec::new(),
            proxy: None,
            tls: None,
            pq_tokens: None,
            fallback: None,
            before: Vec::new(),
            after: Vec::new(),
            finalized: false,
        }
    }

    /// CORS para las rutas API (`"*"` o un origen concreto).
    pub fn cors(mut self, origin: &str) -> App {
        self.cors_allow_origin = origin.trim().to_string();
        self
    }

    /// Secreto fijo para las cookies de afinidad (por defecto, aleatorio).
    pub fn thread_cookie_secret(mut self, secret: &str) -> App {
        if !secret.trim().is_empty() {
            self.thread_cookie_secret = secret.trim().as_bytes().to_vec();
        }
        self
    }

    // ------------------------------------------------------ registro

    /// Registra una ruta con `methods`, `kind` y `handler`.
    pub fn route<F, R>(&mut self, path: &str, methods: &[&str], kind: RouteKind, handler: F) -> &mut Route
    where
        F: Fn(&Request) -> R + Send + Sync + 'static,
        R: IntoResponse,
    {
        let h: Handler = Arc::new(move |req: &Request| handler(req).into_response());
        self.router.add(Route::new(path, methods, kind, h))
    }

    /// Vista (HTML/texto) para GET.
    pub fn view<F, R>(&mut self, path: &str, handler: F) -> &mut Route
    where
        F: Fn(&Request) -> R + Send + Sync + 'static,
        R: IntoResponse,
    {
        self.route(path, &["GET"], RouteKind::Plain, handler)
    }

    /// Endpoint API (JSON, CORS, errores en JSON) para GET.
    pub fn api<F, R>(&mut self, path: &str, handler: F) -> &mut Route
    where
        F: Fn(&Request) -> R + Send + Sync + 'static,
        R: IntoResponse,
    {
        self.route(path, &["GET"], RouteKind::Api, handler)
    }

    /// Endpoint API con metodos propios (`&["POST", "PUT"]`).
    pub fn api_methods<F, R>(&mut self, path: &str, methods: &[&str], handler: F) -> &mut Route
    where
        F: Fn(&Request) -> R + Send + Sync + 'static,
        R: IntoResponse,
    {
        self.route(path, methods, RouteKind::Api, handler)
    }

    /// Endpoint RPC servicio a servicio (`POST`, CBOR por defecto).
    ///
    /// `handler(request, payload)` recibe el cuerpo ya decodificado (CBOR o
    /// JSON segun `Content-Type`) y su resultado se codifica igual, o como
    /// pida `Accept`. Devolver `Err(RpcError)` responde un error
    /// estructurado.
    pub fn rpc<F, R>(&mut self, path: &str, handler: F) -> &mut Route
    where
        F: Fn(&Request, crate::cbor::Cbor) -> Result<R, crate::rpc::RpcError> + Send + Sync + 'static,
        R: crate::rpc::IntoRpcReply,
    {
        self.rpc_with(path, &["POST"], crate::rpc::Codec::Cbor, handler)
    }

    /// Como [`App::rpc`] con metodos y codec por defecto propios.
    pub fn rpc_with<F, R>(&mut self, path: &str, methods: &[&str], codec: crate::rpc::Codec, handler: F) -> &mut Route
    where
        F: Fn(&Request, crate::cbor::Cbor) -> Result<R, crate::rpc::RpcError> + Send + Sync + 'static,
        R: crate::rpc::IntoRpcReply,
    {
        let slot: crate::rpc::LoggerSlot = Arc::new(std::sync::OnceLock::new());
        self.rpc_loggers.push(Arc::clone(&slot));
        let endpoint = crate::rpc::rpc_endpoint(handler, codec, slot);
        self.route(path, methods, RouteKind::Api, endpoint)
    }

    /// Ruta WebSocket.
    pub fn ws<F>(&mut self, path: &str, handler: F) -> &mut WsRoute
    where
        F: Fn(&mut WebSocket, &Request) + Send + Sync + 'static,
    {
        assert!(
            path.starts_with('/') && !path.bytes().any(|c| c < 32),
            "WebSocket route path must start with '/' and contain no controls"
        );
        let route = WsRoute {
            path: path.to_string(),
            handler: Arc::new(handler),
            options: WsOptions::default(),
        };
        self.ws_routes.insert(path.to_string(), route);
        self.ws_routes.get_mut(path).expect("just inserted")
    }

    /// Funcion que se ejecuta antes de aceptar conexiones.
    pub fn add_startup<F: Fn() + Send + Sync + 'static>(&mut self, f: F) {
        self.startup_hooks.push(Box::new(f));
    }

    // ------------------------------------------------------ extras

    /// Activa metricas y registra `/api/metrics` y `/api/metrics/stream`.
    ///
    /// Por defecto solo responden a loopback y redes privadas; usa
    /// [`App::enable_metrics_with`] con otro [`EndpointGuard`] para cambiarlo.
    pub fn enable_metrics(&mut self, app_name: &str) -> Arc<AppMetrics> {
        self.enable_metrics_with(
            app_name,
            "/api/metrics",
            "/api/metrics/stream",
            EndpointGuard::default(),
        )
    }

    /// Como `enable_metrics` con rutas propias y un tope de streams abiertos.
    pub fn enable_metrics_at(
        &mut self,
        app_name: &str,
        path: &str,
        stream_path: &str,
        max_streams: usize,
    ) -> Arc<AppMetrics> {
        self.enable_metrics_with(
            app_name,
            path,
            stream_path,
            EndpointGuard::default().max_streams(max_streams),
        )
    }

    /// Metricas con rutas y control de acceso propios.
    ///
    /// El stream acepta `interval`, `limit` (0 = sin fin) y `follow=1`; sin
    /// ellos envia 5 puntos.
    pub fn enable_metrics_with(
        &mut self,
        app_name: &str,
        path: &str,
        stream_path: &str,
        guard: EndpointGuard,
    ) -> Arc<AppMetrics> {
        self.name = app_name.to_string();
        let metrics = Arc::new(AppMetrics::new(app_name));
        self.metrics = Some(Arc::clone(&metrics));
        let guard = Arc::new(guard);
        self.guards.push(Arc::clone(&guard));
        let (m, g) = (Arc::clone(&metrics), Arc::clone(&guard));
        self.api(path, move |r: &Request| {
            g.check(r).unwrap_or_else(|| m.response_snapshot())
        });
        let m = Arc::clone(&metrics);
        self.api(stream_path, move |r: &Request| {
            let (interval, max_points) = stream_query(r);
            guard.guarded_stream(r, || m.response_stream(interval, max_points))
        });
        metrics
    }

    /// Handler para las peticiones que no coinciden con ninguna ruta (en vez
    /// de 404), por ejemplo `move |r| proxy.dispatch(r)` para un edge que
    /// reenvia todo lo demas. Un metodo no permitido en una ruta existente
    /// sigue respondiendo 405.
    pub fn fallback<F, R>(&mut self, handler: F)
    where
        F: Fn(&Request) -> R + Send + Sync + 'static,
        R: IntoResponse,
    {
        self.fallback = Some(Arc::new(move |req: &Request| handler(req).into_response()));
    }

    /// Filtro de todas las peticiones: `Some(respuesta)` la corta antes de
    /// llegar a la ruta. Vale para vistas, API, RPC, `fallback`, 404 y la
    /// apertura de WebSocket, asi que un control de acceso puesto aqui no
    /// depende de acordarse de cada ruta.
    ///
    /// Se evalua como la politica de seguridad: en HTTP/1.1, con las cabeceras
    /// y antes de leer el cuerpo (`request.body` puede estar vacio). Los
    /// filtros van en orden de registro; un panic responde 500 y no deja pasar.
    pub fn before<F>(&mut self, hook: F)
    where
        F: Fn(&Request) -> Option<Response> + Send + Sync + 'static,
    {
        self.before.push(Box::new(hook));
    }

    /// Retoca todas las respuestas de `dispatch`, tambien las de `before`, la
    /// politica de seguridad, los 404 y los errores (cabeceras comunes, por
    /// ejemplo). No pasan por aqui el handshake de un WebSocket ni los rechazos
    /// del propio servidor (peticion mal formada, 413, 503).
    pub fn after<F>(&mut self, hook: F)
    where
        F: Fn(&Request, &mut Response) + Send + Sync + 'static,
    {
        self.after.push(Box::new(hook));
    }

    /// Guardia de acceso registrada en la app: recibe la politica de
    /// seguridad al congelarse (para resolver la IP real tras proxies).
    pub fn register_guard(&mut self, guard: Arc<EndpointGuard>) {
        self.guards.push(guard);
    }

    /// Activa la politica de seguridad.
    pub fn enable_security(&mut self, config: SecurityConfig) -> Arc<SecurityPolicy> {
        let policy = Arc::new(SecurityPolicy::new(config));
        self.security = Some(Arc::clone(&policy));
        policy
    }

    /// HTTPS de desarrollo: CA local desechable y hoja para `localhost` y
    /// `127.0.0.1`. `run` la usa sola.
    pub fn enable_tls(&mut self) -> Result<Arc<crate::pki::CertificateManager>, String> {
        self.enable_tls_with(crate::pki::ManagerOptions {
            ip_addresses: vec![std::net::IpAddr::from([127, 0, 0, 1])],
            ..crate::pki::ManagerOptions::default()
        })
    }

    /// Instala un [`crate::pki::CertificateManager`] con estas opciones; sin
    /// `ca`, `material` ni `provider` crea una CA `"{common_name} Local CA"`.
    /// El servidor le pide la configuracion en cada conexion, asi que un
    /// certificado rotado entra en vigor sin reiniciar.
    pub fn enable_tls_with(
        &mut self,
        options: crate::pki::ManagerOptions,
    ) -> Result<Arc<crate::pki::CertificateManager>, String> {
        let manager = Arc::new(crate::pki::build_manager(options).map_err(|e| e.0)?);
        // Emite ya: un error de configuracion sale aqui y no en la primera conexion.
        manager.server_config().map_err(|e| e.0)?;
        self.tls = Some(manager.clone());
        Ok(manager)
    }

    /// Instala una [`crate::tokens::TokenAuthority`] ML-DSA en `app.pq_tokens`.
    ///
    /// `tokens.issue(claims)` emite tokens poscuanticos y
    /// `tokens.protect(handler)` protege rutas. Pasa `private_key` (p. ej. con
    /// `TokenOptions::with_private_key_text`) para que los tokens sigan
    /// valiendo tras reiniciar; un servicio que solo verifica pasa
    /// `public_keys`.
    pub fn enable_pq_tokens(
        &mut self,
        options: crate::tokens::TokenOptions,
    ) -> Result<Arc<crate::tokens::TokenAuthority>, String> {
        let authority = Arc::new(crate::tokens::TokenAuthority::new(options).map_err(|e| e.0)?);
        self.pq_tokens = Some(Arc::clone(&authority));
        Ok(authority)
    }

    /// Publica un almacén de modelos y sus modelos de lenguaje; ver
    /// [`crate::llm::install_llm`].
    pub fn enable_llm(
        &mut self,
        store: Option<Arc<crate::llm::ModelStore>>,
        routes: crate::llm::LlmRoutes,
    ) -> crate::llm::LlmResult<Arc<crate::llm::ModelStore>> {
        crate::llm::install_llm(self, store, routes)
    }

    /// Activa la cache de vistas (las rutas la usan con `.cache(segundos)`).
    pub fn enable_caches(&mut self, max_entries: usize) -> Arc<ViewCache> {
        let cache = Arc::new(ViewCache::new(max_entries));
        self.view_cache = Some(Arc::clone(&cache));
        cache
    }

    /// Logs NDJSON en `path`; los de `console_level` o mas tambien a stderr.
    pub fn enable_logs(&mut self, path: &str, console_level: Option<Level>) -> Arc<Logger> {
        let logger = Arc::new(Logger::ndjson(path, console_level));
        self.logs = Arc::clone(&logger);
        logger
    }

    /// Documentacion automatica en HTML (`path`) y JSON (`json_path`).
    pub fn enable_docs(&mut self, path: &str, json_path: &str, title: &str, description: &str) {
        self.docs = Some(DocsConfig {
            path: path.into(),
            json_path: json_path.into(),
            title: if title.is_empty() {
                "wsbuilder docs".into()
            } else {
                title.into()
            },
            description: if description.is_empty() {
                "Documentacion automatica de la aplicacion".into()
            } else {
                description.into()
            },
        });
    }

    // ------------------------------------------------------ ciclo de vida

    /// Prepara la app para servir: crea los pools de las vistas, registra
    /// las docs y congela todo en un `Arc` inmutable.
    pub fn finalize(mut self) -> Arc<App> {
        if !self.finalized {
            self.finalized = true;
            for slot in &self.rpc_loggers {
                let _ = slot.set(Arc::clone(&self.logs));
            }
            if let Some(security) = &self.security {
                for guard in &self.guards {
                    let _ = guard.security.set(Arc::clone(security));
                }
            }
            for route in self.router.routes.iter_mut() {
                if route.worker_options.enabled() && route.pool.is_none() {
                    route.pool = Some(RoutePool::new(
                        &route.path,
                        Arc::clone(&route.handler),
                        route.worker_options.clone(),
                    ));
                }
            }
            if let Some(docs) = self.docs.take() {
                let data = self.describe_with(&docs);
                let html = render_docs_html(&data, &docs);
                self.api(&docs.json_path, move |_r: &Request| data.clone());
                self.view(&docs.path, move |_r: &Request| Response::html(html.clone()));
                self.docs = Some(docs);
            }
            if let Some(metrics) = &self.metrics {
                let pools: Vec<(String, Arc<RoutePool>)> = self
                    .router
                    .routes
                    .iter()
                    .filter_map(|r| r.pool.as_ref().map(|p| (r.path.clone(), Arc::clone(p))))
                    .collect();
                let tasks = Arc::clone(&self.tasks);
                let security = self.security.clone();
                let cache = self.view_cache.clone();
                let proxy = self.proxy.clone();
                let tls = self.tls.clone();
                metrics.set_extra_snapshot_provider(Some(Arc::new(move || {
                    let mut extra = obj! {
                        "threads" => Json::Object(pools.iter().map(|(p, pool)| (p.clone(), pool.describe())).collect()),
                        "tasks_total" => tasks.list(None).len(),
                    };
                    if let Some(s) = &security {
                        extra.set("security", s.snapshot().get("counters").cloned().unwrap_or(Json::Null));
                    }
                    if let Some(c) = &cache {
                        extra.set("view_cache", c.stats());
                    }
                    if let Some(p) = &proxy {
                        extra.set("proxyi", p.snapshot());
                    }
                    if let Some(described) = tls.as_ref().and_then(|t| t.describe()) {
                        extra.set("tls", described);
                    }
                    extra
                })));
            }
        }
        Arc::new(self)
    }

    pub(crate) fn run_startup_hooks(&self) {
        for hook in &self.startup_hooks {
            if let Err(p) = catch_unwind(AssertUnwindSafe(hook)) {
                self.logs.error("startup", &format!("error: {}", panic_message(&*p)));
            }
        }
    }

    /// Sirve la app en `addr` (por ejemplo `"127.0.0.1:8765"`) hasta Ctrl+C o SIGTERM.
    pub fn run(self, addr: impl ToSocketAddrs) -> io::Result<()> {
        self.run_with(addr, ServerConfig::default())
    }

    pub fn run_with(self, addr: impl ToSocketAddrs, config: ServerConfig) -> io::Result<()> {
        let server = Server::bind(self.finalize(), addr, config)?;
        server.install_signal_handlers();
        server.serve_forever()
    }

    /// Cierra pools y tareas.
    pub fn close(&self) {
        for r in &self.router.routes {
            if let Some(p) = &r.pool {
                p.close();
            }
        }
        self.tasks.close(std::time::Duration::from_secs(2));
    }

    // ------------------------------------------------------ cookies de afinidad

    fn sign_thread_cookie(&self, route_path: &str, thread_id: &str, issued: u64) -> String {
        let payload = format!("{route_path}|{thread_id}|{issued}");
        let sig = hex(&hmac_sha256(&self.thread_cookie_secret, payload.as_bytes()));
        format!("{thread_id}.{issued}.{sig}")
    }

    fn verify_thread_cookie(&self, route_path: &str, raw: &str, ttl: f64) -> Option<String> {
        let mut parts = raw.trim().split('.');
        let (id, issued, sig) = (parts.next()?, parts.next()?, parts.next()?);
        if parts.next().is_some() {
            return None;
        }
        let id = normalize_uuid(id)?;
        let issued: u64 = issued.parse().ok()?;
        let now = now_unix() as u64;
        if issued > now + 60 || (ttl > 0.0 && (now.saturating_sub(issued)) as f64 > ttl) {
            return None;
        }
        let expected = self.sign_thread_cookie(route_path, &id, issued);
        let expected_sig = expected.rsplit('.').next()?;
        constant_time_eq(sig.as_bytes(), expected_sig.as_bytes()).then_some(id)
    }

    // ------------------------------------------------------ dispatch

    fn cors_headers(&self, resp: &mut Response) {
        if !self.cors_allow_origin.is_empty() {
            resp.headers
                .set_default("Access-Control-Allow-Origin", self.cors_allow_origin.clone());
            if self.cors_allow_origin != "*" {
                resp.headers.set_default("Vary", "Origin");
            }
        }
    }

    /// Evalua la seguridad y los filtros de [`App::before`] con las cabeceras;
    /// `Some(respuesta)` si se deniega.
    pub fn security_response(&self, request: &Request) -> Option<Response> {
        let denied = self
            .policy_response(request)
            .or_else(|| self.before_response(request))?;
        Some(self.finish(request, denied))
    }

    fn before_response(&self, request: &Request) -> Option<Response> {
        self.before
            .iter()
            .find_map(|hook| match catch_unwind(AssertUnwindSafe(|| hook(request))) {
                Ok(answer) => answer,
                Err(p) => Some(self.hook_panic("before", request, &*p)),
            })
    }

    /// Aplica los retoques de [`App::after`].
    fn finish(&self, request: &Request, mut response: Response) -> Response {
        for hook in &self.after {
            if let Err(p) = catch_unwind(AssertUnwindSafe(|| hook(request, &mut response))) {
                response = self.hook_panic("after", request, &*p);
            }
        }
        response
    }

    fn hook_panic(&self, hook: &str, request: &Request, panic: &(dyn std::any::Any + Send)) -> Response {
        self.logs.error(
            "http",
            &format!("{hook} hook error {}: {}", request.path, panic_message(panic)),
        );
        Response::text("Internal Server Error").status(500)
    }

    fn policy_response(&self, request: &Request) -> Option<Response> {
        let security = self.security.as_ref()?;
        let decision = security.evaluate(request);
        if decision.allowed {
            return None;
        }
        let is_api = self
            .router
            .find(&request.path, &request.method)
            .is_some_and(|(r, _)| r.kind == RouteKind::Api);
        let mut resp = if is_api {
            Response::json(&obj! { "status" => "error", "message" => decision.message.clone(), "reason" => decision.reason.clone() }).status(decision.status)
        } else {
            Response::text(decision.message.clone()).status(decision.status)
        };
        for (k, v) in decision.response_headers() {
            resp.headers.set(&k, v);
        }
        self.cors_headers(&mut resp);
        Some(resp)
    }

    fn slash_redirect(&self, request: &Request) -> Option<Response> {
        let path = &request.path;
        if !self.redirect_slashes || path.is_empty() || path == "/" {
            return None;
        }
        let other = match path.strip_suffix('/') {
            Some(p) => p.to_string(),
            None => format!("{path}/"),
        };
        // "//host" seria una URL relativa al esquema.
        if !other.starts_with('/') || other.starts_with("//") || self.router.allowed_methods(&other).is_empty() {
            return None;
        }
        let location = if request.query_string.is_empty() {
            other
        } else {
            format!("{other}?{}", request.query_string)
        };
        Some(
            Response::text("Permanent Redirect")
                .status(308)
                .header("Location", &location),
        )
    }

    /// Atiende una peticion ya leida. `security_checked` indica que el
    /// servidor ya evaluo la seguridad con las cabeceras.
    pub fn dispatch(&self, request: &mut Request, security_checked: bool) -> Response {
        if !security_checked {
            if let Some(denied) = self.security_response(request) {
                return denied;
            }
        }
        let response = self.route_request(request);
        self.finish(request, response)
    }

    fn route_request(&self, request: &mut Request) -> Response {
        if request.method == "OPTIONS" && request.path == "*" {
            return Response::new(204).header("Allow", SERVER_METHODS);
        }
        if request.method == "OPTIONS" && self.router.find(&request.path, "OPTIONS").is_none() {
            let allowed = self.router.allowed_methods(&request.path);
            if !allowed.is_empty() {
                let allow = allowed.into_iter().collect::<Vec<_>>().join(", ");
                let mut r = Response::new(204).header("Allow", &allow);
                if !self.cors_allow_origin.is_empty() {
                    r.headers.set("Access-Control-Allow-Methods", allow.clone());
                    r.headers
                        .set("Access-Control-Allow-Headers", "Content-Type, Authorization, X-API-Key");
                    r.headers
                        .set("Access-Control-Allow-Origin", self.cors_allow_origin.clone());
                    if self.cors_allow_origin != "*" {
                        r.headers.set("Vary", "Origin");
                    }
                }
                return r;
            }
        }
        let Some((route, params)) = self.router.find(&request.path, &request.method) else {
            let allowed = self.router.allowed_methods(&request.path);
            if !allowed.is_empty() {
                let allow = allowed.into_iter().collect::<Vec<_>>().join(", ");
                return Response::text("Method Not Allowed").status(405).header("Allow", &allow);
            }
            if let Some(r) = self.slash_redirect(request) {
                return r;
            }
            if let Some(fallback) = &self.fallback {
                return match catch_unwind(AssertUnwindSafe(|| fallback(request))) {
                    Ok(r) => r,
                    Err(p) => {
                        self.logs.error(
                            "http",
                            &format!("fallback error {}: {}", request.path, panic_message(&*p)),
                        );
                        Response::text("Internal Server Error").status(500)
                    }
                };
            }
            return Response::text("Not Found").status(404);
        };
        request.path_params = params;

        let view_cache = self
            .view_cache
            .as_ref()
            .filter(|_| route.kind == RouteKind::Plain && route.cache_ttl.is_some());
        if let Some(cache) = view_cache {
            if let Some(hit) = cache.fetch(request) {
                return hit;
            }
        }

        let mut worker_id = None;
        let result: Result<Response, RouteError> = match &route.pool {
            Some(pool) => {
                let affinity = request
                    .cookie(&self.thread_cookie_name)
                    .and_then(|raw| self.verify_thread_cookie(&route.path, &raw, pool.options.affinity_ttl_seconds));
                match pool.resolve(affinity.as_deref()) {
                    None => Err(RouteError::Status(503, "No route workers available".into())),
                    Some(worker) => {
                        worker_id = Some(worker.id.clone());
                        pool.submit(&worker, request.clone())
                    }
                }
            }
            None => catch_unwind(AssertUnwindSafe(|| (route.handler)(request)))
                .map_err(|p| RouteError::Panic(panic_message(&*p))),
        };

        let mut resp = match result {
            Ok(r) => r,
            Err(RouteError::Status(status, message)) => return Response::text(message).status(status),
            Err(RouteError::Panic(message)) => {
                self.logs.error(
                    "http",
                    &format!("handler error {} {}: {}", request.method, request.path, message),
                );
                if let Some(m) = &self.metrics {
                    m.error("handler", &message);
                }
                if route.kind == RouteKind::Api {
                    let mut r =
                        Response::json(&obj! { "status" => "error", "message" => "Internal Server Error" }).status(500);
                    self.cors_headers(&mut r);
                    return r;
                }
                return Response::text("Internal Server Error").status(500);
            }
        };

        if let (Some(cache), Some(ttl)) = (view_cache, route.cache_ttl) {
            cache.store(request, &mut resp, ttl);
        }
        if let (Some(id), Some(pool)) = (worker_id, &route.pool) {
            resp.headers.set_default(THREAD_RESPONSE_ID_HEADER, id.clone());
            resp.headers.set_default(THREAD_RESPONSE_MODE_HEADER, "worker");
            let ttl = pool.options.affinity_ttl_seconds;
            let signed = self.sign_thread_cookie(&route.path, &id, now_unix() as u64);
            let opts = CookieOptions {
                path: Some(route.path.clone()),
                max_age: if ttl > 0.0 { Some(ttl as i64) } else { None },
                http_only: true,
                secure: request.tls,
                same_site: Some(SameSite::Lax),
                ..Default::default()
            };
            if let Some(cookie) = build_set_cookie(&self.thread_cookie_name, &signed, &opts) {
                resp.headers.append("Set-Cookie", cookie);
            }
        }
        if route.kind == RouteKind::Api {
            self.cors_headers(&mut resp);
        }
        resp
    }

    // ------------------------------------------------------ descripcion

    fn describe_with(&self, docs: &DocsConfig) -> Json {
        let routes: Vec<Json> = self
            .router
            .routes
            .iter()
            .map(|r| {
                obj! {
                    "path" => r.path.clone(),
                    "methods" => r.methods.iter().cloned().collect::<Vec<_>>(),
                    "kind" => r.kind.as_str(),
                    "handler_name" => r.name.clone(),
                    "dynamic" => r.is_dynamic(),
                    "thread_mode" => if r.worker_options.enabled() { "thread-pool" } else { "direct" },
                    "min_threads" => r.worker_options.min_threads,
                    "max_threads" => r.worker_options.max_threads,
                    "worker_timeout_seconds" => r.worker_options.timeout_seconds,
                    "requests_per_thread" => r.worker_options.requests_per_thread,
                    "cache_ttl_seconds" => r.cache_ttl,
                }
            })
            .collect();
        let mut ws: Vec<(&String, &WsRoute)> = self.ws_routes.iter().collect();
        ws.sort_by_key(|(p, _)| p.as_str());
        let ws_routes: Vec<Json> = ws
            .into_iter()
            .map(|(p, r)| {
                obj! {
                    "path" => p.clone(),
                    "subprotocols" => r.options.subprotocols.clone(),
                    "idle_timeout" => r.options.idle_timeout,
                    "keepalive_interval" => r.options.keepalive_interval,
                    "pong_timeout" => r.options.pong_timeout,
                    "auto_pong" => r.options.auto_pong,
                }
            })
            .collect();
        let mut kinds: BTreeMap<&str, usize> = BTreeMap::new();
        for r in &self.router.routes {
            *kinds.entry(r.kind.as_str()).or_insert(0) += 1;
        }
        obj! {
            "title" => docs.title.clone(),
            "description" => docs.description.clone(),
            "app_name" => self.name.clone(),
            "runtime" => "rust",
            "framework" => "wsbuilder",
            "version" => crate::VERSION,
            "generated_at_unix" => now_unix(),
            "features" => obj! {
                "metrics" => self.metrics.is_some(),
                "security" => self.security.is_some(),
                "view_cache" => self.view_cache.is_some(),
                "logs_file" => self.logs.path().map(|p| p.display().to_string()),
                "cors_allow_origin" => self.cors_allow_origin.clone(),
                "redirect_slashes" => self.redirect_slashes,
                "tls" => self.tls.is_some(),
                "pq_tokens" => self.pq_tokens.is_some(),
            },
            "stats" => obj! {
                "routes_total" => self.router.routes.len(),
                "ws_routes_total" => self.ws_routes.len(),
                "by_kind" => Json::Object(kinds.into_iter().map(|(k, v)| (k.to_string(), Json::from(v))).collect()),
            },
            "routes" => Json::Array(routes),
            "ws_routes" => Json::Array(ws_routes),
            "docs" => obj! { "html" => docs.path.clone(), "json" => docs.json_path.clone() },
        }
    }

    /// Descripcion JSON de la app.
    pub fn describe(&self) -> Json {
        let fallback = DocsConfig {
            path: String::new(),
            json_path: String::new(),
            title: "wsbuilder".into(),
            description: String::new(),
        };
        self.describe_with(self.docs.as_ref().unwrap_or(&fallback))
    }
}

/// Escapa texto para HTML.
pub fn html_escape(text: &str) -> String {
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

fn render_docs_html(data: &Json, docs: &DocsConfig) -> String {
    let s = |v: Option<&Json>| -> String {
        match v {
            Some(Json::Str(t)) => html_escape(t),
            Some(Json::Null) | None => "-".into(),
            Some(other) => html_escape(&other.dump()),
        }
    };
    let mut rows = String::new();
    if let Some(Json::Array(routes)) = data.get("routes") {
        for r in routes {
            let methods = r
                .get("methods")
                .and_then(Json::as_array)
                .map(|m| m.iter().filter_map(Json::as_str).collect::<Vec<_>>().join(" "))
                .unwrap_or_default();
            rows.push_str(&format!(
                "<tr><td><code>{}</code></td><td>{}</td><td><span class=\"k {}\">{}</span></td><td>{}</td><td>{}</td></tr>",
                s(r.get("path")),
                html_escape(&methods),
                s(r.get("kind")),
                s(r.get("kind")),
                s(r.get("thread_mode")),
                s(r.get("cache_ttl_seconds")),
            ));
        }
    }
    let mut ws_rows = String::new();
    if let Some(Json::Array(routes)) = data.get("ws_routes") {
        for r in routes {
            ws_rows.push_str(&format!(
                "<tr><td><code>{}</code></td><td>{}</td><td>{}</td><td>{}</td></tr>",
                s(r.get("path")),
                s(r.get("subprotocols")),
                s(r.get("idle_timeout")),
                s(r.get("keepalive_interval")),
            ));
        }
    }
    if ws_rows.is_empty() {
        ws_rows.push_str("<tr><td colspan=\"4\">Sin rutas WebSocket</td></tr>");
    }
    format!(
        r#"<!DOCTYPE html>
<html lang="es"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>{title}</title>
<style>
:root{{color-scheme:light dark;--bg:#f7f7f8;--fg:#1d1d1f;--card:#fff;--line:#e3e3e6;--muted:#6b6b72;--accent:#b7410e}}
@media (prefers-color-scheme:dark){{:root{{--bg:#151517;--fg:#ececf1;--card:#1e1e21;--line:#2e2e33;--muted:#9a9aa3;--accent:#f0875a}}}}
body{{margin:0;font:15px/1.5 system-ui,sans-serif;background:var(--bg);color:var(--fg)}}
main{{max-width:1040px;margin:0 auto;padding:32px 20px}}
h1{{margin:0 0 4px;font-size:28px}} h2{{margin:28px 0 10px;font-size:18px}}
p.lead{{color:var(--muted);margin:0 0 20px}}
.stats{{display:flex;gap:12px;flex-wrap:wrap}}
.stat{{background:var(--card);border:1px solid var(--line);border-radius:10px;padding:10px 14px;min-width:120px}}
.stat b{{display:block;font-size:22px}} .stat span{{color:var(--muted);font-size:13px}}
table{{width:100%;border-collapse:collapse;background:var(--card);border:1px solid var(--line);border-radius:10px;overflow:hidden}}
th,td{{text-align:left;padding:8px 12px;border-bottom:1px solid var(--line);font-size:14px}}
th{{color:var(--muted);font-weight:600}} code{{color:var(--accent)}}
.k{{font-size:12px;padding:2px 8px;border-radius:99px;border:1px solid var(--line)}}
a{{color:var(--accent)}}
</style></head><body><main>
<h1>{title}</h1><p class="lead">{description} · runtime Rust · <a href="{json}">JSON</a></p>
<div class="stats">
<div class="stat"><b>{routes_total}</b><span>rutas HTTP</span></div>
<div class="stat"><b>{ws_total}</b><span>rutas WebSocket</span></div>
<div class="stat"><b>{metrics}</b><span>metricas</span></div>
<div class="stat"><b>{security}</b><span>seguridad</span></div>
</div>
<h2>Rutas HTTP</h2>
<table><thead><tr><th>Ruta</th><th>Metodos</th><th>Tipo</th><th>Hilos</th><th>Cache (s)</th></tr></thead><tbody>{rows}</tbody></table>
<h2>Rutas WebSocket</h2>
<table><thead><tr><th>Ruta</th><th>Subprotocolos</th><th>Idle timeout</th><th>Keepalive</th></tr></thead><tbody>{ws_rows}</tbody></table>
</main></body></html>"#,
        title = html_escape(&docs.title),
        description = html_escape(&docs.description),
        json = html_escape(&docs.json_path),
        routes_total = s(data.get("stats").and_then(|v| v.get("routes_total"))),
        ws_total = s(data.get("stats").and_then(|v| v.get("ws_routes_total"))),
        metrics = if data.get("features").and_then(|f| f.get("metrics")) == Some(&Json::Bool(true)) {
            "si"
        } else {
            "no"
        },
        security = if data.get("features").and_then(|f| f.get("security")) == Some(&Json::Bool(true)) {
            "si"
        } else {
            "no"
        },
        rows = rows,
        ws_rows = ws_rows,
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::arr;

    fn app() -> Arc<App> {
        let mut app = App::new().cors("*");
        app.view("/", |_r: &Request| Response::html("<h1>hola</h1>"));
        app.api("/api/health", |_r: &Request| obj! { "ok" => true });
        app.api("/api/users/{id:int}", |r: &Request| obj! { "id" => r.param_int("id") });
        app.api_methods("/api/echo", &["POST"], |r: &Request| r.json().unwrap_or(Json::Null));
        app.api("/api/boom", |_r: &Request| -> Json { panic!("explota") });
        app.view("/items", |_r: &Request| "items");
        app.view("/pooled", |_r: &Request| "pool").workers(1, 2);
        app.api("/api/list", |_r: &Request| arr![1, 2, 3]);
        app.finalize()
    }

    fn call(app: &App, method: &str, target: &str) -> Response {
        let mut req = Request::new(method, target);
        app.dispatch(&mut req, false)
    }

    #[test]
    fn dispatch_basics() {
        let app = app();
        assert_eq!(call(&app, "GET", "/").body_text(), "<h1>hola</h1>");
        let r = call(&app, "GET", "/api/health");
        assert_eq!(r.body_text(), r#"{"ok":true}"#);
        assert_eq!(r.headers.get("access-control-allow-origin"), Some("*"));
        assert_eq!(call(&app, "GET", "/api/users/42").body_text(), r#"{"id":42}"#);
        assert_eq!(call(&app, "GET", "/api/users/abc").status, 404);
        assert_eq!(call(&app, "GET", "/api/list").body_text(), "[1,2,3]");
    }

    #[test]
    fn before_and_after_cover_every_request() {
        let mut app = App::new();
        app.view("/", |_r: &Request| "inicio");
        app.api("/api/boom", |_r: &Request| -> Json { panic!("explota") });
        app.before(|r| {
            assert!(r.path != "/roto", "filtro roto");
            (r.header("authorization") != Some("clave")).then(|| Response::text("no").status(401))
        });
        app.after(|r, resp| {
            assert!(r.path != "/retoque", "retoque roto");
            resp.headers.set_default("X-Frame-Options", "DENY");
        });
        let app = app.finalize();
        let get = |path: &str, key: &str| {
            let mut req = Request::new("GET", path).with_header("Authorization", key);
            let r = app.dispatch(&mut req, false);
            (r.status, r.headers.get("x-frame-options").map(str::to_string))
        };
        let deny = Some("DENY".to_string());
        for path in ["/", "/api/boom", "/nada"] {
            assert_eq!(get(path, "otra"), (401, deny.clone()), "{path}");
        }
        assert_eq!(get("/", "clave"), (200, deny.clone()));
        assert_eq!(get("/api/boom", "clave"), (500, deny.clone()));
        assert_eq!(get("/nada", "clave"), (404, deny.clone()));
        // Un filtro que falla no deja pasar.
        assert_eq!(get("/roto", "clave"), (500, deny));
        assert_eq!(get("/retoque", "clave"), (500, None));
        assert!(app.security_response(&Request::new("GET", "/")).is_some());
    }

    #[test]
    fn errors_and_methods() {
        let app = app();
        let r = call(&app, "GET", "/api/boom");
        assert_eq!(r.status, 500);
        assert_eq!(r.body_text(), r#"{"status":"error","message":"Internal Server Error"}"#);
        let r = call(&app, "DELETE", "/api/health");
        assert_eq!(r.status, 405);
        assert_eq!(r.headers.get("allow"), Some("GET, HEAD, OPTIONS"));
        let r = call(&app, "OPTIONS", "/api/echo");
        assert_eq!(r.status, 204);
        assert_eq!(r.headers.get("access-control-allow-methods"), Some("OPTIONS, POST"));
        assert_eq!(call(&app, "OPTIONS", "*").headers.get("allow"), Some(SERVER_METHODS));
        let r = call(&app, "GET", "/items/?x=1");
        assert_eq!((r.status, r.headers.get("location")), (308, Some("/items?x=1")));
        assert_eq!(call(&app, "GET", "/nope").status, 404);
    }

    #[test]
    fn json_body() {
        let app = app();
        let mut req = Request::new("POST", "/api/echo").with_body(r#"{"a":[1,2]}"#);
        assert_eq!(app.dispatch(&mut req, false).body_text(), r#"{"a":[1,2]}"#);
    }

    #[test]
    fn worker_affinity_cookie() {
        let app = app();
        let r = call(&app, "GET", "/pooled");
        assert_eq!(r.body_text(), "pool");
        let id = r.headers.get(THREAD_RESPONSE_ID_HEADER).unwrap().to_string();
        let cookie = r.headers.get("set-cookie").unwrap().to_string();
        let value = cookie.split(';').next().unwrap().to_string();
        let mut req = Request::new("GET", "/pooled").with_header("Cookie", &value);
        let r2 = app.dispatch(&mut req, false);
        assert_eq!(r2.headers.get(THREAD_RESPONSE_ID_HEADER), Some(id.as_str()));
        // Una firma alterada se ignora.
        let tampered = format!("{}0", value);
        assert!(app
            .verify_thread_cookie("/pooled", tampered.split_once('=').unwrap().1, 900.0)
            .is_none());
    }

    #[test]
    fn security_and_docs() {
        let mut a = App::new();
        a.api("/api/x", |_r: &Request| obj! {});
        a.enable_security(SecurityConfig {
            rate_limit_requests: 1,
            ..Default::default()
        });
        a.enable_docs("/docs", "/docs.json", "", "");
        let a = a.finalize();
        assert_eq!(call(&a, "GET", "/api/x").status, 200);
        let r = call(&a, "GET", "/api/x");
        assert_eq!(r.status, 429);
        assert!(r.body_text().contains("rate_limit"));
        let mut b = App::new();
        b.view("/", |_r: &Request| "x");
        b.enable_docs("/docs", "/docs.json", "Mi API", "");
        let b = b.finalize();
        let docs = call(&b, "GET", "/docs.json");
        let data = Json::parse(&docs.body_text()).unwrap();
        assert_eq!(data.get("title").and_then(Json::as_str), Some("Mi API"));
        assert!(call(&b, "GET", "/docs").body_text().contains("<h1>Mi API</h1>"));
    }
}
