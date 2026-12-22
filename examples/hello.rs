//! Inicio rapido: `cargo run --example hello` y abre http://127.0.0.1:8765/

use std::sync::Arc;
use wsbuilder::{obj, App, MemoryCache, Request, Response, SecurityConfig};

fn main() -> std::io::Result<()> {
    let mut app = App::new().cors("*");
    app.enable_metrics("hello");
    app.enable_docs("/docs", "/docs.json", "Hola wsbuilder", "");
    app.enable_security(SecurityConfig::default());
    app.enable_caches(1000);

    // Estado compartido: los handlers capturan un Arc.
    let cache = Arc::new(MemoryCache::default());

    app.view("/", |_r: &Request| {
        Response::html("<h1>wsbuilder</h1><p><a href='/docs'>docs</a></p>")
    })
    .cache(30.0);

    app.api("/api/health", |_r: &Request| obj! { "ok" => true });

    app.api("/api/users/{id:int}", |r: &Request| {
        obj! { "id" => r.param_int("id"), "name" => format!("user-{}", r.param_int("id").unwrap_or(0)) }
    });

    let c = Arc::clone(&cache);
    app.api("/api/visits", move |_r: &Request| {
        let n = c.incr("visits", 1, 0, None).unwrap_or(0);
        obj! { "visits" => n }
    });

    app.api_methods("/api/echo", &["POST"], |r: &Request| match r.json() {
        Some(body) => Response::json(&obj! { "received" => body }),
        None => Response::json(&obj! { "error" => "invalid JSON" }).status(400),
    });

    println!("http://127.0.0.1:8765/  (Ctrl+C para salir)");
    app.run("127.0.0.1:8765")
}
