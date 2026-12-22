//! Rutas y resolucion: indice O(1) para rutas estaticas y un matcher propio
//! (con backtracking) para patrones `/users/{id:int}`, `/files/{rest:path}`.
//!
//! Sin motor de expresiones regulares.

use std::collections::{BTreeSet, HashMap};
use std::sync::Arc;

use crate::http::{Param, Request, Response};
use crate::workers::{RoutePool, WorkerOptions};

/// Tipo de ruta: `Plain` (vista HTML/texto) o `Api` (JSON, CORS, errores JSON).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RouteKind {
    Plain,
    Api,
}

impl RouteKind {
    pub fn as_str(&self) -> &'static str {
        match self {
            RouteKind::Plain => "plain",
            RouteKind::Api => "api",
        }
    }
}

/// Funcion que atiende una peticion.
pub type Handler = Arc<dyn Fn(&Request) -> Response + Send + Sync>;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Conv {
    Str,
    Int,
    Path,
}

#[derive(Debug, Clone, PartialEq, Eq)]
enum Token {
    Lit(String),
    Param(String, Conv),
}

/// Patron compilado de una ruta dinamica.
#[derive(Debug, Clone)]
pub struct Pattern {
    tokens: Vec<Token>,
}

impl Pattern {
    /// Compila `path`; `Ok(None)` si es estatico (sin `{...}`).
    pub fn compile(path: &str) -> Result<Option<Pattern>, String> {
        if !path.contains('{') && !path.contains('}') {
            return Ok(None);
        }
        let mut tokens = Vec::new();
        let mut names = BTreeSet::new();
        let mut rest = path;
        while !rest.is_empty() {
            match rest.find('{') {
                Some(open) => {
                    let literal = &rest[..open];
                    if literal.contains('}') {
                        return Err(format!("invalid route parameter syntax in {path:?}"));
                    }
                    if !literal.is_empty() {
                        tokens.push(Token::Lit(literal.to_string()));
                    }
                    let close = rest[open..]
                        .find('}')
                        .ok_or_else(|| format!("invalid route parameter syntax in {path:?}"))?
                        + open;
                    let inner = &rest[open + 1..close];
                    let (name, conv) = match inner.split_once(':') {
                        Some((n, "str")) => (n, Conv::Str),
                        Some((n, "int")) => (n, Conv::Int),
                        Some((n, "path")) => (n, Conv::Path),
                        Some(_) => return Err(format!("invalid route parameter syntax in {path:?}")),
                        None => (inner, Conv::Str),
                    };
                    let valid_name = name.chars().next().is_some_and(|c| c.is_ascii_alphabetic() || c == '_')
                        && name.chars().all(|c| c.is_ascii_alphanumeric() || c == '_');
                    if !valid_name {
                        return Err(format!("invalid route parameter syntax in {path:?}"));
                    }
                    if !names.insert(name.to_string()) {
                        return Err(format!("route parameter {name:?} appears twice in {path:?}"));
                    }
                    tokens.push(Token::Param(name.to_string(), conv));
                    rest = &rest[close + 1..];
                }
                None => {
                    if rest.contains('}') {
                        return Err(format!("invalid route parameter syntax in {path:?}"));
                    }
                    tokens.push(Token::Lit(rest.to_string()));
                    rest = "";
                }
            }
        }
        Ok(Some(Pattern { tokens }))
    }

    /// Intenta casar `path`; devuelve los parametros convertidos.
    pub fn matches(&self, path: &str) -> Option<HashMap<String, Param>> {
        let mut raw: Vec<(usize, usize)> = Vec::with_capacity(self.tokens.len());
        if !match_from(&self.tokens, path.as_bytes(), 0, &mut raw) {
            return None;
        }
        let mut out = HashMap::new();
        let mut values = raw.into_iter();
        for token in &self.tokens {
            if let Token::Param(name, conv) = token {
                let (s, e) = values.next()?;
                let text = &path[s..e];
                let value = match conv {
                    // Un numero fuera de rango no casa.
                    Conv::Int => Param::Int(text.parse::<i64>().ok()?),
                    _ => Param::Str(text.to_string()),
                };
                out.insert(name.clone(), value);
            }
        }
        Some(out)
    }
}

fn match_from(tokens: &[Token], s: &[u8], pos: usize, out: &mut Vec<(usize, usize)>) -> bool {
    let Some((first, rest)) = tokens.split_first() else {
        return pos == s.len();
    };
    match first {
        Token::Lit(lit) => s[pos..].starts_with(lit.as_bytes()) && match_from(rest, s, pos + lit.len(), out),
        Token::Param(_, conv) => {
            // Longitud maxima que admite el conversor desde `pos`.
            let mut max = 0;
            while pos + max < s.len() {
                let c = s[pos + max];
                let ok = match conv {
                    Conv::Str => c != b'/',
                    Conv::Int => c.is_ascii_digit(),
                    Conv::Path => true,
                };
                if !ok {
                    break;
                }
                max += 1;
            }
            // Codicioso con retroceso, como `[^/]+`, `[0-9]+` y `.+`.
            for len in (1..=max).rev() {
                out.push((pos, pos + len));
                if match_from(rest, s, pos + len, out) {
                    return true;
                }
                out.pop();
            }
            false
        }
    }
}

/// Una ruta registrada.
pub struct Route {
    pub path: String,
    pub methods: BTreeSet<String>,
    pub kind: RouteKind,
    pub handler: Handler,
    pub name: String,
    pattern: Option<Pattern>,
    /// Pool de hilos dedicado (vistas con `workers(..)`).
    pub pool: Option<Arc<RoutePool>>,
    pub worker_options: WorkerOptions,
    /// Cache de la respuesta (segundos); `None` desactiva.
    pub cache_ttl: Option<f64>,
}

impl Route {
    pub fn new(path: &str, methods: &[&str], kind: RouteKind, handler: Handler) -> Route {
        assert!(
            path.starts_with('/') && !path.bytes().any(|c| c < 32),
            "route path must start with '/' and contain no controls"
        );
        let pattern = Pattern::compile(path).unwrap_or_else(|e| panic!("{e}"));
        let methods: BTreeSet<String> = methods
            .iter()
            .map(|m| m.trim().to_ascii_uppercase())
            .filter(|m| !m.is_empty())
            .collect();
        assert!(!methods.is_empty(), "routes must declare at least one HTTP method");
        Route {
            path: path.to_string(),
            methods,
            kind,
            handler,
            name: String::new(),
            pattern,
            pool: None,
            worker_options: WorkerOptions::default(),
            cache_ttl: None,
        }
    }

    pub fn is_dynamic(&self) -> bool {
        self.pattern.is_some()
    }

    /// Ejecuta la ruta en un pool dedicado de entre `min` y `max` hilos
    ///.
    pub fn workers(&mut self, min: usize, max: usize) -> &mut Route {
        assert!(max >= min, "max_threads for view routes must be >= min_threads");
        self.worker_options.min_threads = min;
        self.worker_options.max_threads = max;
        self
    }

    /// Plazo maximo de un trabajo en el pool (504 al vencer; 0 = sin limite).
    pub fn worker_timeout(&mut self, seconds: f64) -> &mut Route {
        self.worker_options.timeout_seconds = seconds.max(0.0);
        self
    }

    /// Trabajos en cola+activos por hilo antes de responder 503 (0 = sin limite).
    pub fn requests_per_thread(&mut self, n: usize) -> &mut Route {
        self.worker_options.requests_per_thread = n;
        self
    }

    /// Vigencia de la cookie de afinidad con un hilo (0 = de sesion).
    pub fn affinity_ttl(&mut self, seconds: f64) -> &mut Route {
        self.worker_options.affinity_ttl_seconds = seconds.max(0.0);
        self
    }

    /// Cachea la respuesta de esta vista durante `seconds` (requiere `App::enable_caches`).
    pub fn cache(&mut self, seconds: f64) -> &mut Route {
        self.cache_ttl = Some(seconds);
        self
    }

    /// Nombre descriptivo del handler para `/docs`.
    pub fn named(&mut self, name: &str) -> &mut Route {
        self.name = name.to_string();
        self
    }
}

/// Tabla de rutas.
#[derive(Default)]
pub struct Router {
    pub routes: Vec<Route>,
    by_path: HashMap<String, Vec<usize>>,
    dynamic: Vec<usize>,
}

impl Router {
    pub fn new() -> Router {
        Router::default()
    }

    pub fn add(&mut self, route: Route) -> &mut Route {
        let index = self.routes.len();
        if route.is_dynamic() {
            self.dynamic.push(index);
        } else {
            self.by_path.entry(route.path.clone()).or_default().push(index);
        }
        self.routes.push(route);
        &mut self.routes[index]
    }

    /// `[(indice, params)]` de cada ruta cuyo path casa. Una ruta estatica
    /// siempre gana a un patron.
    fn candidates(&self, path: &str) -> Vec<(usize, HashMap<String, Param>)> {
        if let Some(found) = self.by_path.get(path) {
            return found.iter().map(|&i| (i, HashMap::new())).collect();
        }
        self.dynamic
            .iter()
            .filter_map(|&i| self.routes[i].pattern.as_ref()?.matches(path).map(|p| (i, p)))
            .collect()
    }

    /// Ruta para `path` y `method` (HEAD cae en GET).
    pub fn find(&self, path: &str, method: &str) -> Option<(&Route, HashMap<String, Param>)> {
        let candidates = self.candidates(path);
        let method = method.to_ascii_uppercase();
        let mut fallback = None;
        for (i, params) in candidates {
            let route = &self.routes[i];
            if route.methods.contains(&method) {
                return Some((route, params));
            }
            if method == "HEAD" && fallback.is_none() && route.methods.contains("GET") {
                fallback = Some((route, params));
            }
        }
        fallback
    }

    /// Metodos aceptados en `path` (con HEAD y OPTIONS implicitos).
    pub fn allowed_methods(&self, path: &str) -> BTreeSet<String> {
        let mut methods = BTreeSet::new();
        for (i, _) in self.candidates(path) {
            methods.extend(self.routes[i].methods.iter().cloned());
        }
        if methods.contains("GET") {
            methods.insert("HEAD".into());
        }
        if !methods.is_empty() {
            methods.insert("OPTIONS".into());
        }
        methods
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn h() -> Handler {
        Arc::new(|_r: &Request| Response::text("x"))
    }

    #[test]
    fn patterns() {
        let p = Pattern::compile("/users/{id:int}").unwrap().unwrap();
        assert_eq!(p.matches("/users/42").unwrap()["id"], Param::Int(42));
        assert!(p.matches("/users/x").is_none());
        assert!(p.matches("/users/99999999999999999999999").is_none());
        let p = Pattern::compile("/files/{rest:path}").unwrap().unwrap();
        assert_eq!(
            p.matches("/files/a/b/c.txt").unwrap()["rest"],
            Param::Str("a/b/c.txt".into())
        );
        let p = Pattern::compile("/f/{name}.{ext}").unwrap().unwrap();
        let m = p.matches("/f/archive.tar.gz").unwrap();
        assert_eq!(m["name"], Param::Str("archive.tar".into()));
        assert_eq!(m["ext"], Param::Str("gz".into()));
        assert!(Pattern::compile("/a/{x}/{x}").is_err());
        assert!(Pattern::compile("/a/{x:float}").is_err());
        assert!(Pattern::compile("/a/{x").is_err());
        assert!(Pattern::compile("/static").unwrap().is_none());
    }

    #[test]
    fn router_resolution() {
        let mut r = Router::new();
        r.add(Route::new("/items/new", &["GET"], RouteKind::Plain, h()));
        r.add(Route::new("/items/{id:int}", &["GET", "DELETE"], RouteKind::Api, h()));
        r.add(Route::new("/items/{slug}", &["GET"], RouteKind::Api, h()));
        assert_eq!(r.find("/items/new", "GET").unwrap().0.kind, RouteKind::Plain);
        assert_eq!(r.find("/items/7", "DELETE").unwrap().1["id"], Param::Int(7));
        assert_eq!(r.find("/items/abc", "GET").unwrap().1["slug"], Param::Str("abc".into()));
        assert!(r.find("/items/7", "POST").is_none());
        assert!(r.find("/items/7", "HEAD").is_some());
        let allowed: Vec<String> = r.allowed_methods("/items/7").into_iter().collect();
        assert_eq!(allowed, ["DELETE", "GET", "HEAD", "OPTIONS"]);
    }
}
