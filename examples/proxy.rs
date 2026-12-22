//! Edge con ProxyI: reparte el trafico entre varios upstreams.
//!
//! ```text
//! cargo run --release --example hello            # upstream en :8765
//! cargo run --release --example proxy -- 127.0.0.1:8080 least_connections http://127.0.0.1:8765
//! curl http://127.0.0.1:8080/api/health
//! open http://127.0.0.1:8080/__proxyi__          # dashboard (solo redes privadas)
//! ```

use std::sync::Arc;

use wsbuilder::proxy::ProxyI;
use wsbuilder::{App, Request};

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let addr = args.first().map(String::as_str).unwrap_or("127.0.0.1:8080");
    let balance = args.get(1).map(String::as_str).unwrap_or("round_robin");
    let upstreams: Vec<&str> = if args.len() > 2 {
        args[2..].iter().map(String::as_str).collect()
    } else {
        vec!["http://127.0.0.1:8765"]
    };

    let proxy = Arc::new(ProxyI::new("edge"));
    let mut route = proxy.default_route().name("all").balance(balance);
    for upstream in &upstreams {
        route = route.upstream(upstream);
    }
    route.build().expect("valid upstreams");

    let mut app = App::new();
    app.enable_metrics("edge");
    proxy.install(&mut app);
    let p = Arc::clone(&proxy);
    app.fallback(move |r: &Request| p.dispatch(r));
    println!("edge {addr} -> {upstreams:?} ({balance})");
    app.run(addr).expect("server");
}
