//! ProxyI de punta a punta: un edge wsbuilder delante de upstreams reales.

use std::io::{Read, Write};
use std::net::{SocketAddr, TcpListener};
use std::sync::Arc;
use std::thread;
use std::time::{Duration, Instant};

use wsbuilder::http::Headers;
use wsbuilder::proxy::{ProxyI, ProxyTarget};
use wsbuilder::{obj, App, HttpClient, Json, Request, Response, Server, ServerConfig, StopHandle};

type Running = (StopHandle, SocketAddr, thread::JoinHandle<std::io::Result<()>>);

fn start(app: App) -> Running {
    Server::bind(app.finalize(), "127.0.0.1:0", ServerConfig::default())
        .unwrap()
        .spawn()
}

fn backend(label: &'static str) -> App {
    let mut app = App::new();
    app.api("/whoami", move |_r: &Request| obj! { "backend" => label });
    app.api("/headers", |r: &Request| {
        let h = |n: &str| r.headers.get(n).unwrap_or("").to_string();
        obj! {
            "path" => r.path.as_str(),
            "query" => r.query_string.as_str(),
            "host" => h("host"),
            "forwarded" => h("forwarded"),
            "x-forwarded-for" => h("x-forwarded-for"),
            "x-forwarded-host" => h("x-forwarded-host"),
            "x-forwarded-proto" => h("x-forwarded-proto"),
            "x-forwarded-port" => h("x-forwarded-port"),
            "x-hop" => h("x-hop"),
            "x-proxyi-rule" => h("x-proxyi-rule"),
            "x-extra" => h("x-extra"),
        }
    });
    app.api_methods("/echo", &["POST", "PUT"], |r: &Request| {
        Response::bytes(201, r.body.clone(), "application/octet-stream")
    });
    app.view("/cookies", |_r: &Request| {
        let mut r = Response::text("ok");
        r.headers.append("Set-Cookie", "a=1");
        r.headers.append("Set-Cookie", "b=2");
        r
    });
    app.view("/events", |_r: &Request| {
        let chunks = (0..3).map(|i| {
            thread::sleep(Duration::from_millis(150));
            format!("data: {i}\n\n").into_bytes()
        });
        Response::stream(chunks, "text/event-stream")
    });
    app.view("/big", |_r: &Request| "x".repeat(4096));
    app.view("/{rest:path}", move |r: &Request| format!("{label}:{}", r.path));
    app
}

/// Upstream de un solo uso que responde `head`, luego `body` a trozos con `pause`.
fn raw_upstream(head: &'static str, body: &'static [u8], pause: Duration) -> SocketAddr {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = listener.local_addr().unwrap();
    thread::spawn(move || {
        for stream in listener.incoming().take(4) {
            let Ok(mut stream) = stream else { return };
            let mut buf = [0u8; 4096];
            let _ = stream.read(&mut buf);
            let _ = stream.write_all(head.as_bytes());
            for piece in body.chunks(4) {
                thread::sleep(pause);
                if stream.write_all(piece).is_err() {
                    break;
                }
            }
        }
    });
    addr
}

#[test]
fn edge_proxy_over_the_wire() {
    let (stop_a, addr_a, join_a) = start(backend("A"));
    let (stop_b, addr_b, join_b) = start(backend("B"));

    let proxy = Arc::new(ProxyI::new("edge").expose_upstream_header(true));
    proxy
        .location("/pool")
        .name("pool")
        .strip_prefix(true)
        .balance("rr")
        .to(&format!("http://{addr_a}"))
        .to(&format!("http://{addr_b}"))
        .build()
        .unwrap();
    proxy
        .location("/b")
        .name("only-b")
        .strip_prefix(true)
        .preserve_host(false)
        .target(
            ProxyTarget::new(&format!("http://{addr_b}/base"))
                .unwrap()
                .name("b-base")
                .header("X-Extra", "1"),
        )
        .build()
        .unwrap();
    let dead = TcpListener::bind("127.0.0.1:0").unwrap().local_addr().unwrap();
    proxy
        .location("/dead")
        .name("dead")
        .target(
            ProxyTarget::new(&format!("http://{dead}"))
                .unwrap()
                .name("dead")
                .timeout(1.0),
        )
        .build()
        .unwrap();
    let too_large = raw_upstream("HTTP/1.1 200 OK\r\nContent-Length: 2048\r\n\r\n", b"", Duration::ZERO);
    let truncated = raw_upstream(
        "HTTP/1.1 200 OK\r\nContent-Length: 64\r\n\r\n",
        b"only-a-bit",
        Duration::ZERO,
    );
    let trickle = raw_upstream(
        "HTTP/1.1 200 OK\r\nContent-Length: 40\r\n\r\n",
        b"0123456789012345678901234567890123456789",
        Duration::from_millis(150),
    );
    let close_delimited = raw_upstream("HTTP/1.0 200 OK\r\n\r\n", b"streamed until close", Duration::ZERO);
    for (prefix, addr) in [
        ("/too-large", too_large),
        ("/truncated", truncated),
        ("/trickle", trickle),
        ("/close", close_delimited),
    ] {
        proxy
            .location(prefix)
            .name(prefix)
            .to(&format!("http://{addr}"))
            .build()
            .unwrap();
    }
    proxy
        .default_route()
        .name("default")
        .to(&format!("http://{addr_a}"))
        .build()
        .unwrap();

    let proxy = Arc::new(
        Arc::try_unwrap(proxy)
            .unwrap_or_else(|_| panic!("unique"))
            .max_response_bytes(1024)
            .response_timeout(0.5),
    );
    let mut edge = App::new();
    edge.enable_metrics("edge");
    edge.api("/local", |_r: &Request| obj! { "local" => true });
    proxy.install(&mut edge);
    let p = Arc::clone(&proxy);
    edge.fallback(move |r: &Request| p.dispatch(r));
    let (stop_e, addr_e, join_e) = start(edge);

    let client = HttpClient::new(&format!("http://{addr_e}")).unwrap();
    let t = Duration::from_secs(5);
    let json = |r: &wsbuilder::ClientResponse| Json::parse(&r.text()).unwrap();

    // Rutas propias del edge y reenvio por defecto.
    assert_eq!(
        json(&client.get("/local", t).unwrap()).get("local"),
        Some(&Json::Bool(true))
    );
    let r = client.get("/anything/here?x=1", t).unwrap();
    assert_eq!((r.status, r.text().as_str()), (200, "A:/anything/here"));
    assert_eq!(r.headers.get("x-proxyi-rule"), Some("default"));
    assert!(r.headers.get("x-proxyi-upstream").is_some());

    // Round robin con strip_prefix.
    let who: Vec<String> = (0..4)
        .map(|_| {
            json(&client.get("/pool/whoami", t).unwrap())
                .get("backend")
                .and_then(Json::as_str)
                .unwrap()
                .to_string()
        })
        .collect();
    assert_eq!(who, ["A", "B", "A", "B"]);

    // Cabeceras: X-Forwarded-* reconstruidas, las del cliente descartadas.
    let mut spoof = Headers::new();
    spoof.set("Forwarded", "for=192.0.2.99");
    spoof.set("X-Forwarded-For", "192.0.2.99");
    spoof.set("Connection", "X-Hop");
    spoof.set("X-Hop", "client-controlled");
    spoof.set("Host", "public.example:8443");
    let r = client.request("GET", "/pool/headers?q=1", &spoof, b"", t).unwrap();
    let h = json(&r);
    let field = |k: &str| h.get(k).and_then(Json::as_str).unwrap_or("?").to_string();
    assert_eq!(field("forwarded"), "");
    assert_eq!(field("x-forwarded-for"), "127.0.0.1");
    assert_eq!(field("x-hop"), "");
    assert_eq!(field("host"), "public.example:8443");
    assert_eq!(field("x-forwarded-port"), "8443");
    assert_eq!(field("x-forwarded-proto"), "http");
    assert_eq!(field("path"), "/headers");
    assert_eq!(field("query"), "q=1");

    // Base path del destino, Host propio y cabeceras extra.
    let r = client.get("/b/headers", t).unwrap();
    assert_eq!(r.text(), "B:/base/headers");
    let r = client.get("/b", t).unwrap();
    assert_eq!(r.text(), "B:/base/");

    // Cuerpos, metodos, cookies multiples y HEAD.
    let r = client
        .request("PUT", "/pool/echo", &Headers::new(), b"payload", t)
        .unwrap();
    assert_eq!((r.status, r.body.as_slice()), (201, &b"payload"[..]));
    let r = client.get("/cookies", t).unwrap();
    assert_eq!(r.headers.get_all("set-cookie"), ["a=1", "b=2"]);
    let r = client.request("HEAD", "/big", &Headers::new(), b"", t).unwrap();
    assert_eq!((r.status, r.body.len()), (200, 0));

    // SSE: llega en streaming, no al final.
    let started = Instant::now();
    let r = client.get("/events", t).unwrap();
    assert_eq!(r.text(), "data: 0\n\ndata: 1\n\ndata: 2\n\n");
    assert!(r.headers.get("content-length").is_none());
    assert!(started.elapsed() >= Duration::from_millis(400));

    // Limites y fallos del upstream.
    assert_eq!(client.get("/big", t).unwrap().status, 502, "over max_response_bytes");
    let r = client.get("/too-large", t).unwrap();
    assert_eq!(
        (r.status, r.text().as_str()),
        (502, "Bad Gateway: upstream response too large")
    );
    let r = client.get("/truncated", t).unwrap();
    assert_eq!(
        (r.status, r.text().as_str()),
        (502, "Bad Gateway: incomplete upstream response")
    );
    let r = client.get("/trickle", t).unwrap();
    assert_eq!(r.status, 504);
    let r = client.get("/close", t).unwrap();
    assert_eq!((r.status, r.text().as_str()), (200, "streamed until close"));
    let r = client.get("/dead/x", t).unwrap();
    assert_eq!(r.status, 502);
    assert_eq!(client.get("/a/%2e%2e/etc", t).unwrap().status, 400);

    // Metricas: snapshot del proxy y su presencia en las metricas de la app.
    let snap = json(&client.get("/__proxyi__/metrics", t).unwrap());
    let summary = snap.get("summary").unwrap();
    assert!(summary.get("requests_total").and_then(Json::as_i64).unwrap() >= 15);
    assert!(summary.get("errors_total").and_then(Json::as_i64).unwrap() >= 1);
    let dead_target = snap
        .get("targets")
        .and_then(Json::as_array)
        .unwrap()
        .iter()
        .find(|t| t.get("name").and_then(Json::as_str) == Some("dead"))
        .unwrap();
    assert_eq!(
        dead_target
            .get("metrics")
            .and_then(|m| m.get("errors_total"))
            .and_then(Json::as_i64),
        Some(1)
    );
    let app_metrics = json(&client.get("/api/metrics", t).unwrap());
    assert!(app_metrics.get("proxyi").is_some());
    let dash = client.get("/__proxyi__", t).unwrap();
    assert!(dash.text().contains("only-b"));
    let lines = client
        .get("/__proxyi__/metrics/stream?limit=2&interval=0.1", t)
        .unwrap();
    assert_eq!(lines.text().lines().count(), 2);

    drop(client);
    proxy.close();
    for (stop, join) in [(stop_e, join_e), (stop_a, join_a), (stop_b, join_b)] {
        stop.stop();
        join.join().unwrap().unwrap();
    }
}
