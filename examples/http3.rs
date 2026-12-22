//! HTTP/3 sobre QUIC (UDP) con el TLS 1.3 propio, junto a HTTPS por TCP en el
//! mismo puerto, que anuncia el listener QUIC con `Alt-Svc`.
//!
//! ```text
//! cargo run --release --example http3                 # sirve en 127.0.0.1:8443
//! cargo run --release --example http3 -- 0.0.0.0:8443 /tmp/ca.pem
//!
//! # cliente HTTP/3 propio
//! cargo run --release --example http3 -- get https://localhost:8443/api/info /tmp/wsbuilder-ca.pem
//! ```
//!
//! El intercambio de claves por defecto es el hibrido poscuantico
//! X25519MLKEM768; `/api/info` muestra lo negociado.

use std::time::Duration;

use wsbuilder::cbor::Cbor;
use wsbuilder::client::Url;
use wsbuilder::http3_client::Http3Client;
use wsbuilder::http3_server::{Http3Options, Http3Server};
use wsbuilder::pki::ManagerOptions;
use wsbuilder::tls::TlsClientConfig;
use wsbuilder::ws::OP_TEXT;
use wsbuilder::x509::CertificateTrust;
use wsbuilder::{cbor_map, obj, App, Request, Response, Server, ServerConfig};

/// `get URL [CA.pem] [metodo] [cuerpo]`: una peticion con el cliente HTTP/3.
fn get(mut args: impl Iterator<Item = String>) -> std::io::Result<()> {
    let url = args.next().expect("get URL [CA.pem] [metodo] [cuerpo]");
    let config = match args.next().filter(|p| p != "-") {
        Some(path) => TlsClientConfig::with_trust(CertificateTrust::from_pem(&std::fs::read_to_string(path)?)),
        None => TlsClientConfig::default(),
    };
    let method = args.next().unwrap_or_else(|| "GET".into());
    let body = args.next().unwrap_or_default();
    let target = Url::parse(&url).map_err(std::io::Error::other)?;
    let path = if target.path.is_empty() {
        "/".to_string()
    } else {
        target.path.clone()
    };
    let client = Http3Client::new(&target.host, target.port, config);
    let response = client
        .request(&method, &path, &[], body.as_bytes(), Some(Duration::from_secs(10)))
        .map_err(std::io::Error::other)?;
    println!("{} post_quantum={}", response.status, client.post_quantum());
    for (name, value) in response.headers.iter() {
        println!("{name}: {value}");
    }
    println!("\n{}", response.text());
    client.close();
    Ok(())
}

fn main() -> std::io::Result<()> {
    let mut args = std::env::args().skip(1).peekable();
    if args.peek().map(String::as_str) == Some("get") {
        return get(args.skip(1));
    }
    let addr = args.next().unwrap_or_else(|| "127.0.0.1:8443".into());
    let ca_path = args
        .next()
        .unwrap_or_else(|| std::env::temp_dir().join("wsbuilder-ca.pem").display().to_string());

    let mut app = App::new();
    app.enable_metrics("http3");
    let tls = app
        .enable_tls_with(ManagerOptions {
            ip_addresses: vec![std::net::IpAddr::from([127, 0, 0, 1])],
            ..ManagerOptions::default()
        })
        .map_err(std::io::Error::other)?;
    std::fs::write(&ca_path, tls.ca().expect("local CA").certificate_pem())?;

    app.view("/", |r: &Request| {
        Response::html(format!(
            "<h1>wsbuilder sobre {}</h1><p><a href='/api/info'>/api/info</a></p>",
            r.version
        ))
    });
    app.api("/api/info", |r: &Request| {
        obj! {
            "version" => r.version.clone(),
            "tls" => r.tls_info.as_ref().map(|i| i.to_json()),
        }
    });
    app.route("/echo", &["POST"], wsbuilder::RouteKind::Plain, |r: &Request| {
        Response::bytes(200, r.body.clone(), "application/octet-stream")
    });
    app.view("/stream", |_r: &Request| {
        Response::stream((0..20).map(|i| format!("chunk-{i:02}\n").into_bytes()), "text/plain")
    });
    app.rpc("/users.get", |_r, payload| {
        let id = payload.get("id").and_then(Cbor::as_i64).unwrap_or(0);
        Ok(cbor_map! { "id" => id, "name" => "ada" })
    });
    app.ws("/chat", |ws, _r| {
        while let Ok(frame) = ws.recv_frame() {
            if frame.opcode != OP_TEXT || ws.send_text(&format!("eco:{}", frame.text())).is_err() {
                break;
            }
        }
    });
    let app = app.finalize();

    // UDP primero: con el puerto 0 el TCP reutiliza el que eligio el sistema.
    let h3 = Http3Server::bind(app.clone(), addr.as_str(), None, Http3Options::default())?;
    let local = h3.local_addr();
    h3.start()?;
    let (_stop, tcp_addr, join) = Server::bind(app, local, ServerConfig::default())?.spawn();
    println!("https://{tcp_addr}/ (HTTP/1.1, HTTP/2) y h3 en udp/{}", local.port());
    println!("Alt-Svc: {}", h3.alt_svc());
    println!("CA: {ca_path}");
    let _ = join.join();
    h3.stop();
    Ok(())
}
