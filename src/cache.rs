//! Caches en memoria escritos desde cero.
//!
//! - [`MemoryCache`]: clave-valor con namespaces, TTL, LRU, etiquetas,
//!   contadores atomicos (`incr`/`decr`) y estadisticas. Sustituye a
//!   `SQLiteMemoryCache`: en Rust un `HashMap` protegido por `Mutex` es mas
//!   rapido que una base SQLite en memoria y no necesita la libreria C.
//! - [`ViewCache`]: cache de respuestas de vistas (`route.cache(segundos)`)
//!   que respeta `Cache-Control`, `Set-Cookie`, `Vary` y marca `X-WSBuilder-Cache`.

use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::sync::Mutex;

use crate::http::{Body, Headers, Request, Response};
use crate::json::Json;
use crate::obj;
use crate::timeutil::now_unix;

pub const DEFAULT_NAMESPACE: &str = "default";
pub const DEFAULT_MAX_ENTRIES: usize = 10_000;

#[derive(Clone)]
struct Entry {
    value: Json,
    expires_at: Option<f64>,
    tags: BTreeSet<String>,
    seq: u64,
    created_at: f64,
    hits: u64,
}

#[derive(Default)]
struct Store {
    entries: HashMap<(String, String), Entry>,
    order: BTreeMap<u64, (String, String)>,
    seq: u64,
    hits: u64,
    misses: u64,
    sets: u64,
    deletes: u64,
    evictions: u64,
    expirations: u64,
}

impl Store {
    fn touch(&mut self, key: &(String, String)) {
        self.seq += 1;
        let seq = self.seq;
        if let Some(e) = self.entries.get_mut(key) {
            self.order.remove(&e.seq);
            e.seq = seq;
            self.order.insert(seq, key.clone());
        }
    }

    fn remove(&mut self, key: &(String, String)) -> Option<Entry> {
        let e = self.entries.remove(key)?;
        self.order.remove(&e.seq);
        Some(e)
    }

    fn live(&mut self, key: &(String, String), now: f64) -> bool {
        let expired = match self.entries.get(key) {
            None => return false,
            Some(e) => e.expires_at.is_some_and(|t| t <= now),
        };
        if expired {
            self.remove(key);
            self.expirations += 1;
            return false;
        }
        true
    }
}

/// Metadatos de una entrada.
#[derive(Debug, Clone, PartialEq)]
pub struct EntryMeta {
    pub value: Json,
    pub ttl_remaining: Option<f64>,
    pub tags: Vec<String>,
    pub hits: u64,
    pub created_at: f64,
}

/// Cache clave-valor en memoria, segura entre hilos.
pub struct MemoryCache {
    pub default_namespace: String,
    pub default_ttl: Option<f64>,
    pub max_entries: usize,
    store: Mutex<Store>,
}

impl Default for MemoryCache {
    fn default() -> Self {
        MemoryCache::new(DEFAULT_MAX_ENTRIES, None)
    }
}

impl MemoryCache {
    /// `max_entries` (0 = sin limite) y TTL por defecto (`None` = sin caducidad).
    pub fn new(max_entries: usize, default_ttl: Option<f64>) -> MemoryCache {
        MemoryCache {
            default_namespace: DEFAULT_NAMESPACE.into(),
            default_ttl,
            max_entries,
            store: Mutex::new(Store::default()),
        }
    }

    fn lock(&self) -> std::sync::MutexGuard<'_, Store> {
        self.store.lock().unwrap_or_else(|p| p.into_inner())
    }

    fn key(&self, ns: Option<&str>, key: &str) -> (String, String) {
        (ns.unwrap_or(&self.default_namespace).to_string(), key.to_string())
    }

    fn expires(&self, ttl: Option<f64>, now: f64) -> Option<f64> {
        match ttl.or(self.default_ttl) {
            Some(t) if t > 0.0 => Some(now + t),
            _ => None,
        }
    }

    fn evict(&self, s: &mut Store) {
        if self.max_entries == 0 {
            return;
        }
        while s.entries.len() > self.max_entries {
            let Some((_, k)) = s.order.iter().next().map(|(a, b)| (*a, b.clone())) else {
                break;
            };
            s.remove(&k);
            s.evictions += 1;
        }
    }

    fn put(&self, s: &mut Store, k: (String, String), value: Json, ttl: Option<f64>, tags: &[&str], now: f64) {
        s.remove(&k);
        s.seq += 1;
        let seq = s.seq;
        s.order.insert(seq, k.clone());
        s.entries.insert(
            k,
            Entry {
                value,
                expires_at: self.expires(ttl, now),
                tags: tags.iter().map(|t| t.to_string()).collect(),
                seq,
                created_at: now,
                hits: 0,
            },
        );
        s.sets += 1;
        self.evict(s);
    }

    /// Guarda `value` con `ttl` (segundos) y etiquetas.
    pub fn set(&self, key: &str, value: impl Into<Json>, ttl: Option<f64>, tags: &[&str]) {
        self.set_in(None, key, value, ttl, tags);
    }

    pub fn set_in(&self, ns: Option<&str>, key: &str, value: impl Into<Json>, ttl: Option<f64>, tags: &[&str]) {
        let now = now_unix();
        let k = self.key(ns, key);
        let mut s = self.lock();
        self.put(&mut s, k, value.into(), ttl, tags, now);
    }

    /// Guarda solo si no existe; `true` si guardo.
    pub fn add(&self, key: &str, value: impl Into<Json>, ttl: Option<f64>) -> bool {
        let now = now_unix();
        let k = self.key(None, key);
        let mut s = self.lock();
        if s.live(&k, now) {
            return false;
        }
        self.put(&mut s, k, value.into(), ttl, &[], now);
        true
    }

    /// Reemplaza solo si existe; `true` si reemplazo.
    pub fn replace(&self, key: &str, value: impl Into<Json>, ttl: Option<f64>) -> bool {
        let now = now_unix();
        let k = self.key(None, key);
        let mut s = self.lock();
        if !s.live(&k, now) {
            return false;
        }
        // Conserva las etiquetas: reemplazar el valor no lo saca de sus grupos.
        let tags: Vec<String> = s
            .entries
            .get(&k)
            .map(|e| e.tags.iter().cloned().collect())
            .unwrap_or_default();
        let tag_refs: Vec<&str> = tags.iter().map(String::as_str).collect();
        self.put(&mut s, k, value.into(), ttl, &tag_refs, now);
        true
    }

    pub fn get(&self, key: &str) -> Option<Json> {
        self.get_in(None, key)
    }

    pub fn get_in(&self, ns: Option<&str>, key: &str) -> Option<Json> {
        let now = now_unix();
        let k = self.key(ns, key);
        let mut s = self.lock();
        if !s.live(&k, now) {
            s.misses += 1;
            return None;
        }
        s.hits += 1;
        s.touch(&k);
        let e = s.entries.get_mut(&k)?;
        e.hits += 1;
        Some(e.value.clone())
    }

    pub fn get_with_meta(&self, key: &str) -> Option<EntryMeta> {
        let now = now_unix();
        let k = self.key(None, key);
        let mut s = self.lock();
        if !s.live(&k, now) {
            s.misses += 1;
            return None;
        }
        s.hits += 1;
        let e = s.entries.get_mut(&k)?;
        e.hits += 1;
        Some(EntryMeta {
            value: e.value.clone(),
            ttl_remaining: e.expires_at.map(|t| (t - now).max(0.0)),
            tags: e.tags.iter().cloned().collect(),
            hits: e.hits,
            created_at: e.created_at,
        })
    }

    pub fn has(&self, key: &str) -> bool {
        let now = now_unix();
        let k = self.key(None, key);
        self.lock().live(&k, now)
    }

    pub fn delete(&self, key: &str) -> bool {
        self.delete_in(None, key)
    }

    pub fn delete_in(&self, ns: Option<&str>, key: &str) -> bool {
        let k = self.key(ns, key);
        let mut s = self.lock();
        let found = s.remove(&k).is_some();
        if found {
            s.deletes += 1;
        }
        found
    }

    pub fn pop(&self, key: &str) -> Option<Json> {
        let now = now_unix();
        let k = self.key(None, key);
        let mut s = self.lock();
        if !s.live(&k, now) {
            return None;
        }
        s.deletes += 1;
        s.remove(&k).map(|e| e.value)
    }

    /// Borra un namespace (o todo con `None`). Devuelve cuantas entradas quito.
    pub fn clear(&self, ns: Option<&str>) -> usize {
        let mut s = self.lock();
        let keys: Vec<_> = s
            .entries
            .keys()
            .filter(|(n, _)| ns.map_or(true, |x| x == n))
            .cloned()
            .collect();
        for k in &keys {
            s.remove(k);
        }
        keys.len()
    }

    /// Cambia el TTL de una entrada existente.
    pub fn expire(&self, key: &str, ttl: f64) -> bool {
        let now = now_unix();
        let k = self.key(None, key);
        let mut s = self.lock();
        if !s.live(&k, now) {
            return false;
        }
        if ttl <= 0.0 {
            s.remove(&k);
            return true;
        }
        if let Some(e) = s.entries.get_mut(&k) {
            e.expires_at = Some(now + ttl);
        }
        true
    }

    /// TTL restante: `Some(None)` = sin caducidad, `None` = no existe.
    pub fn ttl(&self, key: &str) -> Option<Option<f64>> {
        let now = now_unix();
        let k = self.key(None, key);
        let mut s = self.lock();
        if !s.live(&k, now) {
            return None;
        }
        s.entries.get(&k).map(|e| e.expires_at.map(|t| (t - now).max(0.0)))
    }

    /// Suma atomica; crea la clave con `initial` si no existe.
    pub fn incr(&self, key: &str, amount: i64, initial: i64, ttl: Option<f64>) -> Result<i64, String> {
        let now = now_unix();
        let k = self.key(None, key);
        let mut s = self.lock();
        if s.live(&k, now) {
            let e = s.entries.get_mut(&k).expect("live entry");
            let current = e
                .value
                .as_i64()
                .filter(|_| matches!(e.value, Json::Int(_)))
                .ok_or("cache value is not an integer")?;
            let next = current.checked_add(amount).ok_or("integer overflow")?;
            e.value = Json::Int(next);
            if ttl.is_some() {
                e.expires_at = self.expires(ttl, now);
            }
            s.touch(&k);
            Ok(next)
        } else {
            let next = initial.checked_add(amount).ok_or("integer overflow")?;
            self.put(&mut s, k, Json::Int(next), ttl, &[], now);
            Ok(next)
        }
    }

    pub fn decr(&self, key: &str, amount: i64, initial: i64, ttl: Option<f64>) -> Result<i64, String> {
        self.incr(key, -amount, initial, ttl)
    }

    /// Claves vivas de un namespace, con prefijo opcional, ordenadas.
    pub fn keys(&self, ns: Option<&str>, prefix: Option<&str>) -> Vec<String> {
        let now = now_unix();
        let ns = ns.unwrap_or(&self.default_namespace).to_string();
        let s = self.lock();
        let mut out: Vec<String> = s
            .entries
            .iter()
            .filter(|((n, k), e)| {
                *n == ns && prefix.map_or(true, |p| k.starts_with(p)) && e.expires_at.map_or(true, |t| t > now)
            })
            .map(|((_, k), _)| k.clone())
            .collect();
        out.sort();
        out
    }

    pub fn tag(&self, key: &str, tags: &[&str]) -> bool {
        let k = self.key(None, key);
        let mut s = self.lock();
        match s.entries.get_mut(&k) {
            Some(e) => {
                e.tags.extend(tags.iter().map(|t| t.to_string()));
                true
            }
            None => false,
        }
    }

    /// Borra todas las entradas con la etiqueta `tag`.
    pub fn invalidate_tag(&self, tag: &str) -> usize {
        let mut s = self.lock();
        let keys: Vec<_> = s
            .entries
            .iter()
            .filter(|(_, e)| e.tags.contains(tag))
            .map(|(k, _)| k.clone())
            .collect();
        for k in &keys {
            s.remove(k);
        }
        s.deletes += keys.len() as u64;
        keys.len()
    }

    /// Quita las entradas caducadas; devuelve cuantas.
    pub fn cleanup(&self) -> usize {
        let now = now_unix();
        let mut s = self.lock();
        let keys: Vec<_> = s
            .entries
            .iter()
            .filter(|(_, e)| e.expires_at.is_some_and(|t| t <= now))
            .map(|(k, _)| k.clone())
            .collect();
        for k in &keys {
            s.remove(k);
        }
        s.expirations += keys.len() as u64;
        keys.len()
    }

    pub fn len(&self) -> usize {
        self.lock().entries.len()
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    pub fn stats(&self) -> Json {
        let s = self.lock();
        obj! {
            "entries" => s.entries.len(),
            "max_entries" => self.max_entries,
            "hits" => s.hits,
            "misses" => s.misses,
            "sets" => s.sets,
            "deletes" => s.deletes,
            "evictions" => s.evictions,
            "expirations" => s.expirations,
        }
    }
}

// ------------------------------------------------------------ ViewCache

#[derive(Clone)]
struct CachedResponse {
    status: u16,
    headers: Headers,
    body: Vec<u8>,
    stored_at: f64,
    expires_at: f64,
}

/// Respuestas por clave, orden LRU y contador de secuencia.
type ViewStore = (HashMap<String, CachedResponse>, BTreeMap<u64, String>, u64);

/// Cache de respuestas de vistas.
pub struct ViewCache {
    max_entries: usize,
    store: Mutex<ViewStore>,
    hits: std::sync::atomic::AtomicU64,
    misses: std::sync::atomic::AtomicU64,
    stores: std::sync::atomic::AtomicU64,
}

fn directives(value: &str) -> Vec<String> {
    value
        .split(',')
        .map(|d| d.trim().to_ascii_lowercase())
        .filter(|d| !d.is_empty())
        .collect()
}

impl Default for ViewCache {
    fn default() -> Self {
        ViewCache::new(1000)
    }
}

impl ViewCache {
    pub fn new(max_entries: usize) -> ViewCache {
        ViewCache {
            max_entries: max_entries.max(1),
            store: Mutex::new((HashMap::new(), BTreeMap::new(), 0)),
            hits: Default::default(),
            misses: Default::default(),
            stores: Default::default(),
        }
    }

    fn request_allows(request: &Request) -> bool {
        if request.method != "GET" && request.method != "HEAD" {
            return false;
        }
        // Respuestas por usuario: nunca compartirlas.
        if request.headers.contains("authorization") || request.headers.contains("cookie") {
            return false;
        }
        let d = directives(request.headers.get("cache-control").unwrap_or(""));
        !d.iter().any(|x| x == "no-cache" || x == "no-store")
    }

    fn key(request: &Request) -> String {
        format!(
            "{}|{}|{}",
            request.headers.get("host").unwrap_or("").to_ascii_lowercase(),
            request.path,
            request.query_string
        )
    }

    /// Respuesta guardada para `request`, con `X-WSBuilder-Cache: HIT` y `Age`.
    pub fn fetch(&self, request: &Request) -> Option<Response> {
        use std::sync::atomic::Ordering;
        if !Self::request_allows(request) {
            return None;
        }
        let now = now_unix();
        let key = Self::key(request);
        let mut guard = self.store.lock().unwrap_or_else(|p| p.into_inner());
        let (map, order, _) = &mut *guard;
        let hit = match map.get(&key) {
            Some(c) if c.expires_at > now => c.clone(),
            Some(_) => {
                map.remove(&key);
                order.retain(|_, k| *k != key);
                self.misses.fetch_add(1, Ordering::Relaxed);
                return None;
            }
            None => {
                self.misses.fetch_add(1, Ordering::Relaxed);
                return None;
            }
        };
        self.hits.fetch_add(1, Ordering::Relaxed);
        let mut r = Response::new(hit.status);
        r.headers = hit.headers;
        r.headers.set("X-WSBuilder-Cache", "HIT");
        r.headers
            .set("Age", ((now - hit.stored_at).max(0.0) as u64).to_string());
        r.body = Body::Full(hit.body);
        Some(r)
    }

    /// Guarda `response` si es cacheable.
    pub fn store(&self, request: &Request, response: &mut Response, ttl: f64) {
        use std::sync::atomic::Ordering;
        if ttl <= 0.0
            || !Self::request_allows(request)
            || !matches!(response.status, 200 | 203 | 204 | 300 | 301 | 404 | 410)
        {
            return;
        }
        if response.headers.contains("set-cookie") || response.headers.get("vary").is_some_and(|v| v.trim() == "*") {
            return;
        }
        let d = directives(response.headers.get("cache-control").unwrap_or(""));
        if d.iter().any(|x| x == "no-store" || x == "private" || x == "no-cache") {
            return;
        }
        let Body::Full(body) = &response.body else { return };
        let now = now_unix();
        let mut headers = response.headers.clone();
        for h in [
            "connection",
            "keep-alive",
            "transfer-encoding",
            "content-length",
            "date",
            "age",
            "x-wsbuilder-cache",
        ] {
            headers.remove(h);
        }
        let entry = CachedResponse {
            status: response.status,
            headers,
            body: body.clone(),
            stored_at: now,
            expires_at: now + ttl,
        };
        let key = Self::key(request);
        {
            let mut guard = self.store.lock().unwrap_or_else(|p| p.into_inner());
            let (map, order, seq) = &mut *guard;
            if map.insert(key.clone(), entry).is_some() {
                order.retain(|_, k| *k != key);
            }
            *seq += 1;
            order.insert(*seq, key);
            while map.len() > self.max_entries {
                let Some((&s, _)) = order.iter().next() else { break };
                if let Some(k) = order.remove(&s) {
                    map.remove(&k);
                }
            }
        }
        self.stores.fetch_add(1, Ordering::Relaxed);
        response.headers.set("X-WSBuilder-Cache", "MISS");
    }

    pub fn clear(&self) {
        let mut guard = self.store.lock().unwrap_or_else(|p| p.into_inner());
        guard.0.clear();
        guard.1.clear();
    }

    pub fn stats(&self) -> Json {
        use std::sync::atomic::Ordering;
        let entries = self.store.lock().map(|g| g.0.len()).unwrap_or(0);
        obj! {
            "entries" => entries,
            "max_entries" => self.max_entries,
            "hits" => self.hits.load(Ordering::Relaxed),
            "misses" => self.misses.load(Ordering::Relaxed),
            "stores" => self.stores.load(Ordering::Relaxed),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn basic_operations() {
        let c = MemoryCache::new(0, None);
        c.set("a", 1, None, &["t"]);
        assert_eq!(c.get("a"), Some(Json::Int(1)));
        assert!(!c.add("a", 2, None));
        assert!(c.replace("a", 3, None));
        assert_eq!(c.incr("a", 4, 0, None), Ok(7));
        assert_eq!(c.decr("n", 1, 10, None), Ok(9));
        c.set("s", "x", None, &[]);
        assert!(c.incr("s", 1, 0, None).is_err());
        assert_eq!(c.keys(None, None), ["a", "n", "s"]);
        assert_eq!(c.invalidate_tag("t"), 1);
        assert!(!c.has("a"));
        assert_eq!(c.pop("n"), Some(Json::Int(9)));
        c.set_in(Some("other"), "k", true, None, &[]);
        assert_eq!(c.clear(Some("other")), 1);
    }

    #[test]
    fn ttl_and_expiry() {
        let c = MemoryCache::new(0, None);
        c.set("x", 1, Some(0.05), &[]);
        assert!(c.ttl("x").unwrap().unwrap() > 0.0);
        std::thread::sleep(std::time::Duration::from_millis(80));
        assert_eq!(c.get("x"), None);
        c.set("y", 1, None, &[]);
        assert_eq!(c.ttl("y"), Some(None));
        assert!(c.expire("y", 100.0));
    }

    #[test]
    fn lru_eviction() {
        let c = MemoryCache::new(2, None);
        c.set("a", 1, None, &[]);
        c.set("b", 2, None, &[]);
        c.get("a");
        c.set("c", 3, None, &[]);
        assert!(c.has("a") && c.has("c") && !c.has("b"));
    }

    #[test]
    fn view_cache_rules() {
        let vc = ViewCache::new(10);
        let req = Request::new("GET", "/page?x=1").with_header("Host", "h");
        let mut resp = Response::html("<p>hola</p>");
        vc.store(&req, &mut resp, 60.0);
        assert_eq!(resp.headers.get("x-wsbuilder-cache"), Some("MISS"));
        let hit = vc.fetch(&req).unwrap();
        assert_eq!(hit.headers.get("x-wsbuilder-cache"), Some("HIT"));
        assert_eq!(hit.body_text(), "<p>hola</p>");
        assert!(vc.fetch(&req.clone().with_header("Cookie", "s=1")).is_none());
        let mut private = Response::html("x").header("Cache-Control", "private");
        let req2 = Request::new("GET", "/p2");
        vc.store(&req2, &mut private, 60.0);
        assert!(vc.fetch(&req2).is_none());
    }
}
