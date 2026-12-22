//! Seguridad: listas blancas/negras por IP o CIDR, reglas ACL, rate limit
//! por ventana deslizante, bloqueos temporales y deteccion de respuestas
//! sospechosas.
//!
//! Las reglas usan patrones glob propios (`*` y `?`) en `path_glob` y
//! `header_glob`, o expresiones regulares en tiempo lineal ([`crate::regex`]).

use std::collections::{BTreeMap, HashMap, VecDeque};
use std::net::IpAddr;
use std::sync::Mutex;

use crate::http::{Request, Response};
use crate::json::Json;
use crate::obj;
use crate::regex::Regex;
use crate::timeutil::{now_unix, round_to};

pub const DEFAULT_RATE_LIMIT_REQUESTS: usize = 240;
pub const DEFAULT_RATE_LIMIT_WINDOW_SECONDS: f64 = 60.0;
pub const DEFAULT_VIOLATION_THRESHOLD: usize = 10;
pub const DEFAULT_VIOLATION_WINDOW_SECONDS: f64 = 60.0;
pub const DEFAULT_SUSPICIOUS_THRESHOLD: usize = 24;
pub const DEFAULT_SUSPICIOUS_WINDOW_SECONDS: f64 = 120.0;
pub const DEFAULT_BLOCK_DURATION_SECONDS: f64 = 300.0;
pub const DEFAULT_MAX_TRACKED_CLIENTS: usize = 20_000;
pub const DEFAULT_MAX_TEMPORARY_BLOCKS: usize = 20_000;
const SWEEP_INTERVAL_SECONDS: f64 = 1.0;

// ------------------------------------------------------------ redes

/// Red IP (`10.0.0.0/8`, `::1/128`) o direccion suelta.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Network {
    addr: IpAddr,
    prefix: u8,
}

fn ip_bits(ip: &IpAddr) -> (u128, u8) {
    match ip {
        IpAddr::V4(v4) => (u32::from(*v4) as u128, 32),
        IpAddr::V6(v6) => (u128::from(*v6), 128),
    }
}

/// Las IPv4 mapeadas en IPv6 (`::ffff:1.2.3.4`) se tratan como IPv4.
pub fn canonical_ip(ip: IpAddr) -> IpAddr {
    match ip {
        IpAddr::V6(v6) => v6.to_ipv4_mapped().map(IpAddr::V4).unwrap_or(IpAddr::V6(v6)),
        v4 => v4,
    }
}

impl Network {
    pub fn parse(text: &str) -> Option<Network> {
        let text = text.trim();
        let (addr_text, prefix_text) = match text.split_once('/') {
            Some((a, p)) => (a, Some(p)),
            None => (text, None),
        };
        let addr: IpAddr = canonical_ip(addr_text.trim_matches(|c| c == '[' || c == ']').parse().ok()?);
        let (_, width) = ip_bits(&addr);
        let prefix = match prefix_text {
            Some(p) => {
                if p.is_empty() || !p.bytes().all(|c| c.is_ascii_digit()) {
                    return None;
                }
                let n: u8 = p.parse().ok()?;
                if n > width {
                    return None;
                }
                n
            }
            None => width,
        };
        // Como `ip_network(strict=False)`: se normaliza a la direccion de red.
        let (bits, width) = ip_bits(&addr);
        let masked = bits & mask(prefix, width);
        let addr = match addr {
            IpAddr::V4(_) => IpAddr::V4(std::net::Ipv4Addr::from(masked as u32)),
            IpAddr::V6(_) => IpAddr::V6(std::net::Ipv6Addr::from(masked)),
        };
        Some(Network { addr, prefix })
    }

    pub fn contains(&self, ip: &IpAddr) -> bool {
        let ip = canonical_ip(*ip);
        let (a, wa) = ip_bits(&self.addr);
        let (b, wb) = ip_bits(&ip);
        if wa != wb {
            return false;
        }
        let m = mask(self.prefix, wa);
        a & m == b & m
    }
}

fn mask(prefix: u8, width: u8) -> u128 {
    if prefix == 0 {
        0
    } else {
        let all = if width == 128 { u128::MAX } else { (1u128 << width) - 1 };
        all & !((1u128 << (width - prefix)) - 1)
    }
}

impl std::fmt::Display for Network {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}/{}", self.addr, self.prefix)
    }
}

fn in_networks(ip: Option<IpAddr>, nets: &[Network]) -> bool {
    ip.is_some_and(|ip| nets.iter().any(|n| n.contains(&ip)))
}

// -------------------------------------------------------------- glob

/// Coincidencia glob: `*` cualquier secuencia, `?` un caracter.
pub fn glob_match(pattern: &str, text: &str) -> bool {
    let p: Vec<char> = pattern.chars().collect();
    let t: Vec<char> = text.chars().collect();
    let (mut pi, mut ti) = (0usize, 0usize);
    let (mut star, mut mark) = (None::<usize>, 0usize);
    while ti < t.len() {
        if pi < p.len() && (p[pi] == '?' || p[pi] == t[ti]) {
            pi += 1;
            ti += 1;
        } else if pi < p.len() && p[pi] == '*' {
            star = Some(pi);
            mark = ti;
            pi += 1;
        } else if let Some(s) = star {
            pi = s + 1;
            mark += 1;
            ti = mark;
        } else {
            return false;
        }
    }
    while pi < p.len() && p[pi] == '*' {
        pi += 1;
    }
    pi == p.len()
}

fn path_has_prefix(path: &str, prefix: &str) -> bool {
    if prefix.ends_with('/') {
        return path.starts_with(prefix);
    }
    path == prefix || path.starts_with(&format!("{prefix}/"))
}

// --------------------------------------------------------------- ACL

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Effect {
    Allow,
    Deny,
}

/// Regla ACL; todos los criterios presentes deben cumplirse.
#[derive(Debug, Clone)]
pub struct AclRule {
    pub name: String,
    pub effect: Effect,
    pub methods: Vec<String>,
    pub path: Option<String>,
    pub path_prefix: Option<String>,
    pub path_glob: Option<String>,
    /// Regex sobre la ruta (busca en cualquier posicion).
    pub path_regex: Option<Regex>,
    pub networks: Vec<Network>,
    pub require_tls: Option<bool>,
    pub header_equals: Vec<(String, String)>,
    pub header_glob: Vec<(String, String)>,
    pub header_regex: Vec<(String, Regex)>,
}

impl AclRule {
    pub fn new(effect: Effect) -> AclRule {
        AclRule {
            name: String::new(),
            effect,
            methods: Vec::new(),
            path: None,
            path_prefix: None,
            path_glob: None,
            path_regex: None,
            networks: Vec::new(),
            require_tls: None,
            header_equals: Vec::new(),
            header_glob: Vec::new(),
            header_regex: Vec::new(),
        }
    }
    pub fn allow() -> AclRule {
        AclRule::new(Effect::Allow)
    }
    pub fn deny() -> AclRule {
        AclRule::new(Effect::Deny)
    }
    pub fn name(mut self, name: &str) -> Self {
        self.name = name.into();
        self
    }
    pub fn methods(mut self, methods: &[&str]) -> Self {
        self.methods = methods.iter().map(|m| m.to_ascii_uppercase()).collect();
        self
    }
    pub fn path(mut self, path: &str) -> Self {
        self.path = Some(path.into());
        self
    }
    pub fn path_prefix(mut self, prefix: &str) -> Self {
        self.path_prefix = Some(prefix.into());
        self
    }
    pub fn path_glob(mut self, glob: &str) -> Self {
        self.path_glob = Some(glob.into());
        self
    }
    /// Regex sobre la ruta (entra en panico con un patron invalido).
    pub fn path_regex(mut self, pattern: &str) -> Self {
        let re = Regex::new(pattern).unwrap_or_else(|e| panic!("Invalid ACL path_regex {pattern:?}: {e}"));
        self.path_regex = Some(re);
        self
    }
    /// Regex sobre una cabecera (entra en panico con un patron invalido).
    pub fn header_regex(mut self, name: &str, pattern: &str) -> Self {
        let re = Regex::new(pattern).unwrap_or_else(|e| panic!("Invalid ACL header_regex {pattern:?}: {e}"));
        self.header_regex.push((name.to_ascii_lowercase(), re));
        self
    }
    /// Redes del cliente (entra en panico con una red invalida).
    pub fn ips(mut self, cidrs: &[&str]) -> Self {
        for c in cidrs {
            self.networks
                .push(Network::parse(c).unwrap_or_else(|| panic!("Invalid ACL IP address or network: {c:?}")));
        }
        self
    }
    pub fn require_tls(mut self, tls: bool) -> Self {
        self.require_tls = Some(tls);
        self
    }
    pub fn header_equals(mut self, name: &str, value: &str) -> Self {
        self.header_equals.push((name.to_ascii_lowercase(), value.into()));
        self
    }
    pub fn header_glob(mut self, name: &str, glob: &str) -> Self {
        self.header_glob.push((name.to_ascii_lowercase(), glob.into()));
        self
    }

    pub fn matches(&self, request: &Request, ip: Option<IpAddr>) -> bool {
        if !self.methods.is_empty() && !self.methods.contains(&request.method) {
            return false;
        }
        if self.path.as_ref().is_some_and(|p| *p != request.path) {
            return false;
        }
        if self
            .path_prefix
            .as_ref()
            .is_some_and(|p| !path_has_prefix(&request.path, p))
        {
            return false;
        }
        if self.path_glob.as_ref().is_some_and(|g| !glob_match(g, &request.path)) {
            return false;
        }
        if self.path_regex.as_ref().is_some_and(|r| !r.is_match(&request.path)) {
            return false;
        }
        if self.require_tls.is_some_and(|t| t != request.tls) {
            return false;
        }
        if !self.networks.is_empty() && !in_networks(ip, &self.networks) {
            return false;
        }
        for (k, v) in &self.header_equals {
            if request.headers.get(k).unwrap_or("") != v {
                return false;
            }
        }
        for (k, g) in &self.header_glob {
            if !glob_match(g, request.headers.get(k).unwrap_or("")) {
                return false;
            }
        }
        for (k, r) in &self.header_regex {
            if !r.is_match(request.headers.get(k).unwrap_or("")) {
                return false;
            }
        }
        true
    }

    pub fn describe(&self) -> Json {
        obj! {
            "name" => self.name.clone(),
            "effect" => if self.effect == Effect::Allow { "allow" } else { "deny" },
            "methods" => self.methods.clone(),
            "path" => self.path.clone().unwrap_or_default(),
            "path_prefix" => self.path_prefix.clone().unwrap_or_default(),
            "path_glob" => self.path_glob.clone().unwrap_or_default(),
            "path_regex" => self.path_regex.as_ref().map(|r| r.as_str().to_string()).unwrap_or_default(),
            "ip_cidrs" => self.networks.iter().map(|n| n.to_string()).collect::<Vec<_>>(),
            "require_tls" => self.require_tls,
            "header_equals" => Json::Object(self.header_equals.iter().map(|(k, v)| (k.clone(), Json::from(v))).collect()),
            "header_glob" => Json::Object(self.header_glob.iter().map(|(k, v)| (k.clone(), Json::from(v))).collect()),
            "header_regex" => Json::Object(self.header_regex.iter().map(|(k, r)| (k.clone(), Json::from(r.as_str()))).collect()),
        }
    }
}

// ----------------------------------------------------------- decision

/// Resultado de evaluar una peticion.
#[derive(Debug, Clone, PartialEq)]
pub struct SecurityDecision {
    pub allowed: bool,
    pub status: u16,
    pub reason: String,
    pub message: String,
    pub rule_name: String,
    pub client_ip: String,
    pub retry_after: u64,
}

impl SecurityDecision {
    fn allow(ip: &str) -> SecurityDecision {
        SecurityDecision {
            allowed: true,
            status: 200,
            reason: "allowed".into(),
            message: "Allowed".into(),
            rule_name: String::new(),
            client_ip: ip.into(),
            retry_after: 0,
        }
    }

    pub fn response_headers(&self) -> Vec<(String, String)> {
        let mut h = vec![("X-WSBuilder-Security-Reason".to_string(), self.reason.clone())];
        if self.retry_after > 0 && self.status == 429 {
            h.push(("Retry-After".into(), self.retry_after.to_string()));
        }
        h
    }

    pub fn to_response(&self) -> Response {
        let mut r = Response::text(self.message.clone()).status(self.status);
        for (k, v) in self.response_headers() {
            r.headers.set(&k, v);
        }
        r
    }
}

// --------------------------------------------------------- LRU simple

/// Mapa con orden de uso para expulsar el cliente mas frio en O(log n).
struct Lru<V> {
    map: HashMap<String, (u64, V)>,
    order: BTreeMap<u64, String>,
    seq: u64,
}

impl<V> Lru<V> {
    fn new() -> Self {
        Lru {
            map: HashMap::new(),
            order: BTreeMap::new(),
            seq: 0,
        }
    }
    fn len(&self) -> usize {
        self.map.len()
    }
    fn get(&self, k: &str) -> Option<&V> {
        self.map.get(k).map(|(_, v)| v)
    }
    fn remove(&mut self, k: &str) -> Option<V> {
        let (s, v) = self.map.remove(k)?;
        self.order.remove(&s);
        Some(v)
    }
    fn pop_oldest(&mut self) -> Option<(String, V)> {
        let (&s, _) = self.order.iter().next()?;
        let k = self.order.remove(&s)?;
        let (_, v) = self.map.remove(&k)?;
        Some((k, v))
    }
    /// Inserta o mueve al final (mas reciente).
    fn put(&mut self, k: String, v: V) {
        self.remove(&k);
        self.seq += 1;
        self.order.insert(self.seq, k.clone());
        self.map.insert(k, (self.seq, v));
    }
    fn retain(&mut self, mut keep: impl FnMut(&mut V) -> bool) {
        let mut gone = Vec::new();
        for (k, (s, v)) in self.map.iter_mut() {
            if !keep(v) {
                gone.push((k.clone(), *s));
            }
        }
        for (k, s) in gone {
            self.map.remove(&k);
            self.order.remove(&s);
        }
    }
    fn iter(&self) -> impl Iterator<Item = (&String, &V)> {
        self.map.iter().map(|(k, (_, v))| (k, v))
    }
    fn clear(&mut self) {
        self.map.clear();
        self.order.clear();
    }
}

struct Block {
    reason: String,
    until: f64,
}

struct State {
    acl_rules: Vec<AclRule>,
    whitelist: Vec<Network>,
    blacklist: Vec<Network>,
    blocks: Lru<Block>,
    request_events: Lru<VecDeque<f64>>,
    violation_events: Lru<VecDeque<f64>>,
    suspicious_events: Lru<VecDeque<f64>>,
    next_sweep: f64,
    requests_total: u64,
    allowed_total: u64,
    blocked_total: u64,
    temporary_blocks_total: u64,
    acl_allow_total: u64,
    acl_deny_total: u64,
    blocked_by_reason: BTreeMap<String, u64>,
    evicted_clients: u64,
    evicted_blocks: u64,
}

/// Configuracion de [`SecurityPolicy`].
#[derive(Debug, Clone)]
pub struct SecurityConfig {
    pub acl_default: Effect,
    pub trust_x_forwarded_for: bool,
    pub trusted_proxies: Vec<Network>,
    pub whitelist_overrides_blacklist: bool,
    pub whitelist_bypass_behavior: bool,
    pub rate_limit_requests: usize,
    pub rate_limit_window_seconds: f64,
    pub violation_threshold: usize,
    pub violation_window_seconds: f64,
    pub suspicious_status_codes: Vec<u16>,
    pub suspicious_threshold: usize,
    pub suspicious_window_seconds: f64,
    pub block_duration_seconds: f64,
    pub max_tracked_clients: usize,
    pub max_temporary_blocks: usize,
}

impl Default for SecurityConfig {
    fn default() -> Self {
        SecurityConfig {
            acl_default: Effect::Allow,
            trust_x_forwarded_for: false,
            trusted_proxies: Vec::new(),
            whitelist_overrides_blacklist: true,
            whitelist_bypass_behavior: true,
            rate_limit_requests: DEFAULT_RATE_LIMIT_REQUESTS,
            rate_limit_window_seconds: DEFAULT_RATE_LIMIT_WINDOW_SECONDS,
            violation_threshold: DEFAULT_VIOLATION_THRESHOLD,
            violation_window_seconds: DEFAULT_VIOLATION_WINDOW_SECONDS,
            suspicious_status_codes: vec![401, 403, 404, 429],
            suspicious_threshold: DEFAULT_SUSPICIOUS_THRESHOLD,
            suspicious_window_seconds: DEFAULT_SUSPICIOUS_WINDOW_SECONDS,
            block_duration_seconds: DEFAULT_BLOCK_DURATION_SECONDS,
            max_tracked_clients: DEFAULT_MAX_TRACKED_CLIENTS,
            max_temporary_blocks: DEFAULT_MAX_TEMPORARY_BLOCKS,
        }
    }
}

/// Politica de seguridad compartida entre hilos.
pub struct SecurityPolicy {
    pub config: SecurityConfig,
    state: Mutex<State>,
}

fn push_event(
    store: &mut Lru<VecDeque<f64>>,
    key: &str,
    now: f64,
    window: f64,
    max_clients: usize,
    evicted: &mut u64,
) -> usize {
    let mut rows = match store.remove(key) {
        Some(rows) => rows,
        None => {
            while store.len() >= max_clients {
                if store.pop_oldest().is_none() {
                    break;
                }
                *evicted += 1;
            }
            VecDeque::new()
        }
    };
    rows.push_back(now);
    let threshold = now - window;
    while rows.front().is_some_and(|&t| t <= threshold) {
        rows.pop_front();
    }
    let n = rows.len();
    store.put(key.to_string(), rows);
    n
}

fn prune(store: &mut Lru<VecDeque<f64>>, now: f64, window: f64) {
    if window <= 0.0 {
        store.clear();
        return;
    }
    let threshold = now - window;
    store.retain(|rows| {
        while rows.front().is_some_and(|&t| t <= threshold) {
            rows.pop_front();
        }
        !rows.is_empty()
    });
}

impl Default for SecurityPolicy {
    fn default() -> Self {
        SecurityPolicy::new(SecurityConfig::default())
    }
}

impl SecurityPolicy {
    pub fn new(mut config: SecurityConfig) -> SecurityPolicy {
        config.block_duration_seconds = config.block_duration_seconds.max(1.0);
        config.max_tracked_clients = config.max_tracked_clients.max(1);
        config.max_temporary_blocks = config.max_temporary_blocks.max(1);
        SecurityPolicy {
            config,
            state: Mutex::new(State {
                acl_rules: Vec::new(),
                whitelist: Vec::new(),
                blacklist: Vec::new(),
                blocks: Lru::new(),
                request_events: Lru::new(),
                violation_events: Lru::new(),
                suspicious_events: Lru::new(),
                next_sweep: 0.0,
                requests_total: 0,
                allowed_total: 0,
                blocked_total: 0,
                temporary_blocks_total: 0,
                acl_allow_total: 0,
                acl_deny_total: 0,
                blocked_by_reason: BTreeMap::new(),
                evicted_clients: 0,
                evicted_blocks: 0,
            }),
        }
    }

    fn lock(&self) -> std::sync::MutexGuard<'_, State> {
        self.state.lock().unwrap_or_else(|p| p.into_inner())
    }

    /// IP del cliente; usa `X-Forwarded-For` solo si el par es un proxy de confianza.
    pub fn resolve_client_ip(&self, request: &Request) -> Option<IpAddr> {
        let peer = canonical_ip(request.client.ip());
        if !self.config.trust_x_forwarded_for || !in_networks(Some(peer), &self.config.trusted_proxies) {
            return Some(peer);
        }
        let forwarded = request.headers.get("x-forwarded-for").unwrap_or("");
        // Se recorre de derecha a izquierda saltando proxies de confianza: el
        // primer salto no confiable es el cliente real.
        for hop in forwarded.split(',').rev() {
            let Ok(ip) = hop.trim().parse::<IpAddr>() else {
                return Some(peer);
            };
            let ip = canonical_ip(ip);
            if !in_networks(Some(ip), &self.config.trusted_proxies) {
                return Some(ip);
            }
        }
        Some(peer)
    }

    pub fn add_whitelist(&self, items: &[&str]) -> Result<(), String> {
        let nets = items
            .iter()
            .map(|i| Network::parse(i).ok_or_else(|| format!("Invalid IP address or network: {i:?}")))
            .collect::<Result<Vec<_>, _>>()?;
        self.lock().whitelist.extend(nets);
        Ok(())
    }

    pub fn add_blacklist(&self, items: &[&str]) -> Result<(), String> {
        let nets = items
            .iter()
            .map(|i| Network::parse(i).ok_or_else(|| format!("Invalid IP address or network: {i:?}")))
            .collect::<Result<Vec<_>, _>>()?;
        self.lock().blacklist.extend(nets);
        Ok(())
    }

    pub fn clear_whitelist(&self) {
        self.lock().whitelist.clear();
    }

    pub fn clear_blacklist(&self) {
        self.lock().blacklist.clear();
    }

    pub fn add_acl_rule(&self, rule: AclRule) {
        self.lock().acl_rules.push(rule);
    }

    pub fn clear_acl(&self) {
        self.lock().acl_rules.clear();
    }

    pub fn block_ip(&self, ip: &str, reason: &str, duration_seconds: Option<f64>) -> Result<(), String> {
        let ip: IpAddr = canonical_ip(ip.parse().map_err(|_| format!("Invalid IP address: {ip:?}"))?);
        let now = now_unix();
        let mut s = self.lock();
        self.set_block(&mut s, &ip.to_string(), reason, now, duration_seconds);
        Ok(())
    }

    pub fn unblock_ip(&self, ip: &str) -> bool {
        let Ok(ip) = ip.parse::<IpAddr>() else { return false };
        let key = canonical_ip(ip).to_string();
        let mut s = self.lock();
        s.violation_events.remove(&key);
        s.suspicious_events.remove(&key);
        s.blocks.remove(&key).is_some()
    }

    fn set_block(&self, s: &mut State, ip: &str, reason: &str, now: f64, duration: Option<f64>) -> f64 {
        let duration = duration.map_or(self.config.block_duration_seconds, |d| d.max(1.0));
        let mut until = now + duration;
        match s.blocks.remove(ip) {
            Some(old) => until = until.max(old.until),
            None => {
                while s.blocks.len() >= self.config.max_temporary_blocks {
                    if s.blocks.pop_oldest().is_none() {
                        break;
                    }
                    s.evicted_blocks += 1;
                }
            }
        }
        s.blocks.put(
            ip.to_string(),
            Block {
                reason: if reason.is_empty() {
                    "temporary_block".into()
                } else {
                    reason.into()
                },
                until,
            },
        );
        s.temporary_blocks_total += 1;
        until
    }

    fn sweep(&self, s: &mut State, now: f64, force: bool) {
        if !force && now < s.next_sweep {
            return;
        }
        s.next_sweep = now + SWEEP_INTERVAL_SECONDS;
        s.blocks.retain(|b| b.until > now);
        prune(&mut s.request_events, now, self.config.rate_limit_window_seconds);
        prune(&mut s.violation_events, now, self.config.violation_window_seconds);
        prune(&mut s.suspicious_events, now, self.config.suspicious_window_seconds);
    }

    fn register_violation(&self, s: &mut State, ip: &str, now: f64) {
        let c = &self.config;
        if ip.is_empty() || c.violation_threshold == 0 || c.violation_window_seconds <= 0.0 {
            return;
        }
        let mut evicted = s.evicted_clients;
        let n = push_event(
            &mut s.violation_events,
            ip,
            now,
            c.violation_window_seconds,
            c.max_tracked_clients,
            &mut evicted,
        );
        s.evicted_clients = evicted;
        if n >= c.violation_threshold {
            self.set_block(s, ip, "violation_threshold", now, None);
            s.violation_events.remove(ip);
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn deny(
        &self,
        s: &mut State,
        ip: &str,
        now: f64,
        status: u16,
        reason: &str,
        message: &str,
        rule: &str,
        retry_after: u64,
    ) -> SecurityDecision {
        s.blocked_total += 1;
        *s.blocked_by_reason.entry(reason.to_string()).or_insert(0) += 1;
        self.register_violation(s, ip, now);
        SecurityDecision {
            allowed: false,
            status,
            reason: reason.into(),
            message: message.into(),
            rule_name: rule.into(),
            client_ip: ip.into(),
            retry_after,
        }
    }

    /// Evalua la peticion (solo cabeceras: se llama antes de leer el cuerpo).
    pub fn evaluate(&self, request: &Request) -> SecurityDecision {
        let now = now_unix();
        let ip = self.resolve_client_ip(request);
        let ip_text = ip.map(|i| i.to_string()).unwrap_or_default();
        let c = &self.config;
        let mut guard = self.lock();
        let s = &mut *guard;
        self.sweep(s, now, false);
        s.requests_total += 1;
        let whitelisted = in_networks(ip, &s.whitelist);
        let blacklisted = in_networks(ip, &s.blacklist);

        if !ip_text.is_empty() {
            let expired = s.blocks.get(&ip_text).map(|b| b.until <= now);
            if expired == Some(true) {
                s.blocks.remove(&ip_text);
            } else if let Some(b) = s.blocks.get(&ip_text) {
                if !(whitelisted && c.whitelist_bypass_behavior) {
                    let retry = ((b.until - now) as u64).max(1);
                    let reason = b.reason.clone();
                    return self.deny(s, &ip_text, now, 429, &reason, "Too Many Requests", "", retry);
                }
            }
        }
        if blacklisted && !(whitelisted && c.whitelist_overrides_blacklist) {
            return self.deny(s, &ip_text, now, 403, "blacklist", "Forbidden", "", 0);
        }
        let enforce = !(whitelisted && c.whitelist_bypass_behavior);
        if enforce && !ip_text.is_empty() && c.rate_limit_requests > 0 && c.rate_limit_window_seconds > 0.0 {
            let mut evicted = s.evicted_clients;
            let n = push_event(
                &mut s.request_events,
                &ip_text,
                now,
                c.rate_limit_window_seconds,
                c.max_tracked_clients,
                &mut evicted,
            );
            s.evicted_clients = evicted;
            if n > c.rate_limit_requests {
                let until = self.set_block(s, &ip_text, "rate_limit", now, None);
                let retry = ((until - now) as u64).max(1);
                return self.deny(s, &ip_text, now, 429, "rate_limit", "Too Many Requests", "", retry);
            }
        }
        let matched = s
            .acl_rules
            .iter()
            .find(|r| r.matches(request, ip))
            .map(|r| (r.effect, r.name.clone()));
        if let Some((effect, name)) = matched {
            if effect == Effect::Deny {
                s.acl_deny_total += 1;
                let message = if name.is_empty() {
                    "Forbidden".to_string()
                } else {
                    format!("Forbidden ({name})")
                };
                return self.deny(s, &ip_text, now, 403, "acl_deny", &message, &name, 0);
            }
            s.acl_allow_total += 1;
            s.allowed_total += 1;
            return SecurityDecision::allow(&ip_text);
        }
        if c.acl_default == Effect::Deny {
            return self.deny(s, &ip_text, now, 403, "acl_default_deny", "Forbidden", "", 0);
        }
        s.allowed_total += 1;
        SecurityDecision::allow(&ip_text)
    }

    /// Cuenta respuestas sospechosas (401/403/404/429...) para bloquear escaneos.
    pub fn observe_response(&self, request: &Request, status: u16) {
        let Some(ip) = self.resolve_client_ip(request) else {
            return;
        };
        let c = &self.config;
        if !c.suspicious_status_codes.contains(&status)
            || c.suspicious_threshold == 0
            || c.suspicious_window_seconds <= 0.0
        {
            return;
        }
        let now = now_unix();
        let key = ip.to_string();
        let mut guard = self.lock();
        let s = &mut *guard;
        self.sweep(s, now, false);
        if in_networks(Some(ip), &s.whitelist) && c.whitelist_bypass_behavior {
            return;
        }
        let mut evicted = s.evicted_clients;
        let n = push_event(
            &mut s.suspicious_events,
            &key,
            now,
            c.suspicious_window_seconds,
            c.max_tracked_clients,
            &mut evicted,
        );
        s.evicted_clients = evicted;
        if n >= c.suspicious_threshold {
            self.set_block(s, &key, "suspicious_responses", now, None);
            s.suspicious_events.remove(&key);
        }
    }

    pub fn snapshot(&self) -> Json {
        let now = now_unix();
        let mut guard = self.lock();
        let s = &mut *guard;
        self.sweep(s, now, true);
        let c = &self.config;
        let blocks = Json::Object(
            s.blocks
                .iter()
                .map(|(ip, b)| {
                    (
                        ip.clone(),
                        obj! {
                            "reason" => b.reason.clone(),
                            "until_unix" => round_to(b.until, 3),
                            "remaining_seconds" => round_to((b.until - now).max(0.0), 3),
                        },
                    )
                })
                .collect(),
        );
        obj! {
            "enabled" => true,
            "policy" => obj! {
                "acl_default" => if c.acl_default == Effect::Allow { "allow" } else { "deny" },
                "trust_x_forwarded_for" => c.trust_x_forwarded_for,
                "trusted_proxy_cidrs" => c.trusted_proxies.iter().map(|n| n.to_string()).collect::<Vec<_>>(),
                "whitelist_overrides_blacklist" => c.whitelist_overrides_blacklist,
                "whitelist_bypass_behavior" => c.whitelist_bypass_behavior,
                "rate_limit_requests" => c.rate_limit_requests,
                "rate_limit_window_seconds" => c.rate_limit_window_seconds,
                "violation_threshold" => c.violation_threshold,
                "violation_window_seconds" => c.violation_window_seconds,
                "suspicious_status_codes" => c.suspicious_status_codes.clone(),
                "suspicious_threshold" => c.suspicious_threshold,
                "suspicious_window_seconds" => c.suspicious_window_seconds,
                "block_duration_seconds" => c.block_duration_seconds,
                "max_tracked_clients" => c.max_tracked_clients,
                "max_temporary_blocks" => c.max_temporary_blocks,
            },
            "lists" => obj! {
                "whitelist" => s.whitelist.iter().map(|n| n.to_string()).collect::<Vec<_>>(),
                "blacklist" => s.blacklist.iter().map(|n| n.to_string()).collect::<Vec<_>>(),
            },
            "counters" => obj! {
                "requests_total" => s.requests_total,
                "allowed_total" => s.allowed_total,
                "blocked_total" => s.blocked_total,
                "acl_allow_total" => s.acl_allow_total,
                "acl_deny_total" => s.acl_deny_total,
                "temporary_blocks_total" => s.temporary_blocks_total,
                "temporary_blocks_active" => s.blocks.len(),
                "blocked_by_reason" => Json::Object(s.blocked_by_reason.iter().map(|(k, v)| (k.clone(), Json::from(*v))).collect()),
                "request_clients_tracked" => s.request_events.len(),
                "violation_clients_tracked" => s.violation_events.len(),
                "suspicious_clients_tracked" => s.suspicious_events.len(),
                "tracked_clients_evicted_total" => s.evicted_clients,
                "temporary_blocks_evicted_total" => s.evicted_blocks,
            },
            "acl" => obj! {
                "rules_total" => s.acl_rules.len(),
                "rules" => Json::Array(s.acl_rules.iter().map(AclRule::describe).collect()),
            },
            "active_blocks" => blocks,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::net::SocketAddr;

    fn req(ip: &str, path: &str) -> Request {
        Request::new("GET", path).with_client(SocketAddr::new(ip.parse().unwrap(), 1234))
    }

    #[test]
    fn networks() {
        let n = Network::parse("10.1.2.3/8").unwrap();
        assert_eq!(n.to_string(), "10.0.0.0/8");
        assert!(n.contains(&"10.200.0.1".parse().unwrap()));
        assert!(!n.contains(&"11.0.0.1".parse().unwrap()));
        assert!(n.contains(&"::ffff:10.0.0.9".parse().unwrap()));
        assert!(Network::parse("::1").unwrap().contains(&"::1".parse().unwrap()));
        assert!(Network::parse("0.0.0.0/0")
            .unwrap()
            .contains(&"8.8.8.8".parse().unwrap()));
        assert!(Network::parse("10.0.0.0/33").is_none());
        assert!(Network::parse("nope").is_none());
    }

    #[test]
    fn globs() {
        assert!(glob_match("/admin/*", "/admin/users/1"));
        assert!(glob_match("*.php", "/index.php"));
        assert!(glob_match("/a?c", "/abc"));
        assert!(!glob_match("/a?c", "/abbc"));
        assert!(glob_match("*", ""));
    }

    #[test]
    fn rate_limit_blocks_then_whitelist_bypasses() {
        let p = SecurityPolicy::new(SecurityConfig {
            rate_limit_requests: 3,
            ..Default::default()
        });
        for _ in 0..3 {
            assert!(p.evaluate(&req("1.2.3.4", "/")).allowed);
        }
        let d = p.evaluate(&req("1.2.3.4", "/"));
        assert_eq!((d.allowed, d.status, d.reason.as_str()), (false, 429, "rate_limit"));
        assert!(d.retry_after >= 1);
        // Sigue bloqueada aunque espere dentro del bloqueo.
        assert_eq!(p.evaluate(&req("1.2.3.4", "/")).status, 429);
        assert!(p.evaluate(&req("5.6.7.8", "/")).allowed);
        p.add_whitelist(&["1.2.3.0/24"]).unwrap();
        assert!(p.evaluate(&req("1.2.3.4", "/")).allowed);
        assert!(p.unblock_ip("1.2.3.4"));
    }

    #[test]
    fn blacklist_and_acl() {
        let p = SecurityPolicy::default();
        p.add_blacklist(&["9.9.9.9"]).unwrap();
        assert_eq!(p.evaluate(&req("9.9.9.9", "/")).reason, "blacklist");
        p.add_acl_rule(AclRule::deny().name("admin").path_prefix("/admin"));
        let d = p.evaluate(&req("1.1.1.1", "/admin/x"));
        assert_eq!((d.status, d.message.as_str()), (403, "Forbidden (admin)"));
        assert!(p.evaluate(&req("1.1.1.1", "/administrator")).allowed);
        p.add_acl_rule(AclRule::deny().name("dumps").path_regex(r"\.(sql|bak)$"));
        assert_eq!(p.evaluate(&req("1.1.1.1", "/db.sql")).status, 403);
        assert!(p.evaluate(&req("1.1.1.1", "/db.sql.txt")).allowed);
        let bots = AclRule::deny().header_regex("User-Agent", "(?i)bot");
        assert!(bots.matches(&req("1.1.1.1", "/").with_header("User-Agent", "GoodBot/1"), None));
        assert!(!bots.matches(&req("1.1.1.1", "/").with_header("User-Agent", "curl"), None));
        let snap = p.snapshot();
        assert_eq!(
            snap.get("counters")
                .unwrap()
                .get("acl_deny_total")
                .and_then(Json::as_i64),
            Some(2)
        );
    }

    #[test]
    fn suspicious_responses_block() {
        let p = SecurityPolicy::new(SecurityConfig {
            suspicious_threshold: 2,
            ..Default::default()
        });
        let r = req("4.4.4.4", "/x");
        p.observe_response(&r, 404);
        p.observe_response(&r, 404);
        assert_eq!(p.evaluate(&r).reason, "suspicious_responses");
    }

    #[test]
    fn forwarded_for_only_from_trusted_proxy() {
        let p = SecurityPolicy::new(SecurityConfig {
            trust_x_forwarded_for: true,
            trusted_proxies: vec![Network::parse("127.0.0.1").unwrap()],
            ..Default::default()
        });
        let r = req("127.0.0.1", "/").with_header("X-Forwarded-For", "8.8.8.8, 127.0.0.1");
        assert_eq!(p.resolve_client_ip(&r).unwrap().to_string(), "8.8.8.8");
        let r = req("10.0.0.1", "/").with_header("X-Forwarded-For", "8.8.8.8");
        assert_eq!(p.resolve_client_ip(&r).unwrap().to_string(), "10.0.0.1");
    }
}
