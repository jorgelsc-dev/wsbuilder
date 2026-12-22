//! HTTPS con el TLS 1.3 y la PKI propios (sin OpenSSL).
//!
//! ```text
//! cargo run --release --example https              # sirve en 127.0.0.1:8443
//! cargo run --release --example https -- 0.0.0.0:8443 /tmp/ca.pem
//! cargo run --release --example https -- 127.0.0.1:8443 /tmp/ca.pem ml-dsa-65   # cadena poscuantica
//! curl --cacert /tmp/wsbuilder-ca.pem https://localhost:8443/api/tls
//! curl --cacert /tmp/wsbuilder-ca.pem --http2 https://localhost:8443/api/tls
//!
//! # cliente: raices (por defecto las del sistema) y grupo de claves opcionales
//! cargo run --release --example https -- get https://localhost:8443/api/tls /tmp/wsbuilder-ca.pem X25519MLKEM768
//!
//! # solo emitir: DIR/ca.pem, DIR/server.crt (hoja + cadena) y DIR/server.key
//! cargo run --release --example https -- pki /tmp/pq ml-dsa-87
//! ```
//!
//! Crea una CA local desechable, escribe su certificado (solo el publico)
//! para que los clientes puedan verificar, y emite la hoja para `localhost`
//! y `127.0.0.1`. El mismo puerto sirve HTTP/1.1, HTTP/2 (ALPN `h2`) y
//! WebSocket sobre TLS.

use wsbuilder::client::{HttpClient, Url};
use wsbuilder::pki::{CaOptions, CertificateAuthority, IssueOptions, KeyType, ManagerOptions};
use wsbuilder::tls::{NamedGroup, TlsClientConfig};
use wsbuilder::ws::OP_TEXT;
use wsbuilder::x509::CertificateTrust;
use wsbuilder::{obj, App, Request, Response};

/// `get URL [CA.pem] [grupo]`: una peticion con el cliente propio.
fn get(mut args: impl Iterator<Item = String>) -> std::io::Result<()> {
    let url = args.next().expect("get URL [CA.pem] [grupo]");
    let mut config = match args.next().filter(|p| p != "-") {
        Some(path) => TlsClientConfig::with_trust(CertificateTrust::from_pem(&std::fs::read_to_string(path)?)),
        None => TlsClientConfig::default(),
    };
    if let Some(name) = args.next() {
        config.groups = vec![NamedGroup::from_name(&name).expect("unknown group")];
    }
    let target = Url::parse(&url).map_err(std::io::Error::other)?;
    // Handshake aparte solo para mostrar lo negociado.
    let tcp = std::net::TcpStream::connect((target.host.as_str(), target.port))?;
    let probe = wsbuilder::tls::connect(tcp, &target.host, config.clone())?;
    let info = probe.info();
    println!(
        "{} {} {} post_quantum={} signature={}",
        info.version,
        info.cipher(),
        info.group.name(),
        info.post_quantum(),
        info.signature.map_or("-", |s| s.name())
    );
    drop(probe);
    let path = url
        .splitn(4, '/')
        .nth(3)
        .map(|p| format!("/{p}"))
        .unwrap_or_else(|| "/".into());
    let client = HttpClient::new(&format!("{}://{}:{}", target.scheme, target.host, target.port))
        .map_err(std::io::Error::other)?
        .with_tls(config);
    let response = client
        .get(&path, std::time::Duration::from_secs(10))
        .map_err(std::io::Error::other)?;
    println!("{} {}\n{}", response.status, response.reason, response.text());
    Ok(())
}

/// `pki DIR [tipo]`: CA y hoja `localhost`/`127.0.0.1` en ficheros PEM.
fn pki(mut args: impl Iterator<Item = String>) -> std::io::Result<()> {
    let dir = std::path::PathBuf::from(args.next().expect("pki DIR [tipo]"));
    let key_type = KeyType::parse(&args.next().unwrap_or_default()).map_err(|e| std::io::Error::other(e.0))?;
    let err = |e: wsbuilder::x509::X509Error| std::io::Error::other(e.0);
    let ca = CertificateAuthority::create_with(
        "wsbuilder Local CA",
        &CaOptions {
            key_type,
            ..CaOptions::default()
        },
    )
    .map_err(err)?;
    let leaf = ca
        .issue_with(
            "localhost",
            &IssueOptions {
                dns_names: vec!["localhost".into()],
                ip_addresses: vec![std::net::IpAddr::from([127, 0, 0, 1])],
                key_type,
                client_auth: true,
                ..IssueOptions::default()
            },
        )
        .map_err(err)?;
    std::fs::create_dir_all(&dir)?;
    std::fs::write(dir.join("ca.pem"), ca.certificate_pem())?;
    std::fs::write(
        dir.join("server.crt"),
        format!("{}{}", leaf.certificate_pem, leaf.chain_pem),
    )?;
    std::fs::write(dir.join("server.key"), &leaf.private_key_pem)?;
    println!("{}", leaf.describe());
    Ok(())
}

fn main() -> std::io::Result<()> {
    let mut args = std::env::args().skip(1).peekable();
    match args.peek().map(String::as_str) {
        Some("get") => return get(args.skip(1)),
        Some("pki") => return pki(args.skip(1)),
        _ => {}
    }
    let addr = args.next().unwrap_or_else(|| "127.0.0.1:8443".into());
    let ca_path = args
        .next()
        .unwrap_or_else(|| std::env::temp_dir().join("wsbuilder-ca.pem").display().to_string());

    let key_type = KeyType::parse(&args.next().unwrap_or_default()).map_err(|e| std::io::Error::other(e.0))?;

    let mut app = App::new();
    app.enable_metrics("https");
    let tls = app
        .enable_tls_with(ManagerOptions {
            ip_addresses: vec![std::net::IpAddr::from([127, 0, 0, 1])],
            key_type,
            ..ManagerOptions::default()
        })
        .map_err(std::io::Error::other)?;
    std::fs::write(&ca_path, tls.ca().expect("local CA").certificate_pem())?;

    app.view("/", |r: &Request| {
        Response::html(format!(
            "<h1>wsbuilder sobre TLS 1.3</h1><p>{} &middot; <a href='/api/tls'>/api/tls</a></p>",
            r.version
        ))
    });
    app.api("/api/tls", |r: &Request| {
        obj! {
            "version" => r.version.clone(),
            "tls" => r.tls_info.as_ref().map(|i| i.to_json()),
        }
    });
    app.ws("/echo", |ws, _r| {
        while let Ok(frame) = ws.recv_frame() {
            if frame.opcode != OP_TEXT || ws.send_text(&frame.text()).is_err() {
                break;
            }
        }
    });

    println!("https://{addr}/  CA: {ca_path}");
    println!("{}", tls.describe());
    app.run(addr.as_str())
}
