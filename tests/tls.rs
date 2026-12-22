//! HTTPS de punta a punta con el TLS 1.3 y la PKI propios: HTTP/1.1,
//! HTTP/2 por ALPN, WebSocket, mTLS, rotacion sin reinicio y el cliente.

use std::io::{Read, Write};
use std::net::{SocketAddr, TcpStream};
use std::sync::Arc;
use std::time::Duration;

use wsbuilder::client::HttpClient;
use wsbuilder::hpack::{Decoder, Encoder};
use wsbuilder::http2::*;
use wsbuilder::json::Json;
use wsbuilder::pki::{CertificateAuthority, CertificateManager, IssueOptions, ManagerOptions};
use wsbuilder::tls::{self, TlsClientConfig, TlsStream};
use wsbuilder::ws::OP_TEXT;
use wsbuilder::{obj, App, Request, Server, ServerConfig, StopHandle};

const T: Duration = Duration::from_secs(5);

fn app() -> App {
    let mut app = App::new();
    app.api("/api/tls", |r: &Request| {
        obj! {
            "tls" => r.tls,
            "version" => r.version.clone(),
            "info" => r.tls_info.as_ref().map(|i| i.to_json()),
        }
    });
    app.ws("/echo", |ws, _r| {
        while let Ok(frame) = ws.recv_frame() {
            if frame.opcode != OP_TEXT || ws.send_text(&format!("eco:{}", frame.text())).is_err() {
                break;
            }
        }
    });
    app
}

fn start(options: ManagerOptions) -> (StopHandle, SocketAddr, Arc<CertificateManager>) {
    let mut app = app();
    let manager = app.enable_tls_with(options).unwrap();
    let (stop, addr, _join) = Server::bind(app.finalize(), "127.0.0.1:0", ServerConfig::default())
        .unwrap()
        .spawn();
    (stop, addr, manager)
}

fn local() -> ManagerOptions {
    ManagerOptions {
        ip_addresses: vec!["127.0.0.1".parse().unwrap()],
        ..ManagerOptions::default()
    }
}

fn trust_of(manager: &CertificateManager) -> TlsClientConfig {
    TlsClientConfig::with_trust(manager.ca().unwrap().trust())
}

fn dial(addr: SocketAddr, name: &str, config: TlsClientConfig) -> std::io::Result<TlsStream> {
    let tcp = TcpStream::connect(addr)?;
    tcp.set_read_timeout(Some(T))?;
    Ok(tls::connect(tcp, name, config)?)
}

fn json(body: &[u8]) -> Json {
    Json::parse(std::str::from_utf8(body).unwrap()).unwrap()
}

#[test]
fn https_http1_client_and_rotation() {
    let (stop, addr, manager) = start(local());
    let base = format!("https://127.0.0.1:{}", addr.port());

    // Cliente con la CA local: verifica cadena y la IP del SAN.
    let client = HttpClient::new(&base).unwrap().with_tls(trust_of(&manager));
    let r = client.get("/api/tls", T).unwrap();
    assert_eq!(r.status, 200);
    let body = json(&r.body);
    assert_eq!(body.get("tls"), Some(&Json::Bool(true)));
    let info = body.get("info").unwrap();
    assert_eq!(info.get("version").and_then(Json::as_str), Some("TLSv1.3"));
    assert_eq!(info.get("alpn").and_then(Json::as_str), Some("http/1.1"));
    assert_eq!(info.get("enabled"), Some(&Json::Bool(true)));
    // Cliente y servidor hibridos por defecto: intercambio poscuantico.
    assert_eq!(info.get("key_exchange").and_then(Json::as_str), Some("X25519MLKEM768"));
    assert_eq!(info.get("post_quantum"), Some(&Json::Bool(true)));
    // Keep-alive sobre TLS: la segunda peticion reutiliza la conexion.
    assert_eq!(client.idle_connections(), 1);
    assert_eq!(client.get("/api/tls", T).unwrap().status, 200);
    assert_eq!(client.idle_connections(), 1);

    // Sin la CA (raices del sistema) el certificado no es de confianza.
    let err = HttpClient::new(&base).unwrap().get("/api/tls", T).unwrap_err();
    assert!(format!("{err}").contains("unknown_ca"), "{err}");
    // Un nombre que no esta en el SAN tampoco vale.
    assert!(dial(addr, "otro.test", trust_of(&manager)).is_err());
    // HTTP en claro contra el puerto TLS: 400 legible y al instante.
    let plain = HttpClient::new(&format!("http://127.0.0.1:{}", addr.port())).unwrap();
    let started = std::time::Instant::now();
    let r = plain.get("/api/tls", T).unwrap();
    assert_eq!(r.status, 400);
    assert!(r.text().contains("HTTPS"));
    assert!(started.elapsed() < Duration::from_secs(2));

    // Rotacion: las conexiones nuevas reciben el certificado nuevo.
    let serial = |s: &TlsStream| s.info().peer_certificates[0].serial_decimal();
    let before = serial(&dial(addr, "localhost", trust_of(&manager)).unwrap());
    assert_eq!(before, manager.current().unwrap().serial_number());
    assert!(manager.rotate(true).unwrap());
    let after = serial(&dial(addr, "localhost", trust_of(&manager)).unwrap());
    assert_ne!(before, after);
    assert_eq!(manager.rotations(), 2);
    let d = manager.describe();
    assert_eq!(d.get("mode").and_then(Json::as_str), Some("static"));
    stop.stop();
}

fn read_frame(s: &mut TlsStream) -> (u8, u8, u32, Vec<u8>) {
    let mut h = [0u8; 9];
    s.read_exact(&mut h).unwrap();
    let len = u32::from_be_bytes([0, h[0], h[1], h[2]]) as usize;
    let id = u32::from_be_bytes([h[5], h[6], h[7], h[8]]) & 0x7fff_ffff;
    let mut payload = vec![0u8; len];
    s.read_exact(&mut payload).unwrap();
    (h[3], h[4], id, payload)
}

fn frame(kind: u8, flags: u8, id: u32, payload: &[u8]) -> Vec<u8> {
    let mut out = (payload.len() as u32).to_be_bytes()[1..].to_vec();
    out.extend([kind, flags]);
    out.extend(id.to_be_bytes());
    out.extend_from_slice(payload);
    out
}

#[test]
fn http2_over_tls_with_alpn() {
    let (stop, addr, manager) = start(local());
    let mut s = dial(addr, "127.0.0.1", trust_of(&manager).alpn(&["h2", "http/1.1"])).unwrap();
    assert_eq!(s.info().alpn.as_deref(), Some("h2"));

    let mut out = CONNECTION_PREFACE.to_vec();
    out.extend(frame(FRAME_SETTINGS, 0, 0, &[]));
    let block = Encoder::new(4096).encode(&[
        (":method", "GET"),
        (":scheme", "https"),
        (":authority", "127.0.0.1"),
        (":path", "/api/tls"),
    ]);
    out.extend(frame(FRAME_HEADERS, FLAG_END_HEADERS | FLAG_END_STREAM, 1, &block));
    s.write_all(&out).unwrap();

    let mut dec = Decoder::new(4096);
    let (mut status, mut body) = (String::new(), Vec::new());
    loop {
        let (kind, flags, id, payload) = read_frame(&mut s);
        match kind {
            FRAME_SETTINGS if flags & FLAG_ACK == 0 => s.write_all(&frame(FRAME_SETTINGS, FLAG_ACK, 0, &[])).unwrap(),
            FRAME_HEADERS if id == 1 => {
                for (k, v) in dec.decode(&payload, None).unwrap() {
                    if k == ":status" {
                        status = v;
                    }
                }
            }
            FRAME_DATA if id == 1 => {
                body.extend(payload);
                if flags & FLAG_END_STREAM != 0 {
                    break;
                }
            }
            FRAME_GOAWAY => panic!("GOAWAY"),
            _ => {}
        }
    }
    assert_eq!(status, "200");
    let body = json(&body);
    assert_eq!(body.get("version").and_then(Json::as_str), Some("HTTP/2"));
    assert_eq!(body.get("tls"), Some(&Json::Bool(true)));
    assert_eq!(
        body.get("info").and_then(|i| i.get("alpn")).and_then(Json::as_str),
        Some("h2")
    );
    stop.stop();
}

#[test]
fn websocket_over_tls() {
    let (stop, addr, manager) = start(local());
    let mut s = dial(addr, "127.0.0.1", trust_of(&manager)).unwrap();
    s.write_all(
        b"GET /echo HTTP/1.1\r\nHost: 127.0.0.1\r\nUpgrade: websocket\r\nConnection: Upgrade\r\n\
          Sec-WebSocket-Key: MDEyMzQ1Njc4OWFiY2RlZg==\r\nSec-WebSocket-Version: 13\r\n\r\n",
    )
    .unwrap();
    let mut head = Vec::new();
    let mut b = [0u8; 1];
    while !head.ends_with(b"\r\n\r\n") {
        s.read_exact(&mut b).unwrap();
        head.push(b[0]);
    }
    assert!(head.starts_with(b"HTTP/1.1 101"), "{}", String::from_utf8_lossy(&head));

    let mask = [1u8, 2, 3, 4];
    let payload = b"hola";
    let mut f = vec![0x81, 0x80 | payload.len() as u8];
    f.extend(mask);
    f.extend(payload.iter().enumerate().map(|(i, c)| c ^ mask[i % 4]));
    s.write_all(&f).unwrap();
    let mut h = [0u8; 2];
    s.read_exact(&mut h).unwrap();
    assert_eq!(h[0], 0x81);
    let mut reply = vec![0u8; (h[1] & 0x7f) as usize];
    s.read_exact(&mut reply).unwrap();
    assert_eq!(reply, b"eco:hola");
    stop.stop();
}

#[test]
fn mutual_tls() {
    let client_ca = CertificateAuthority::create("Clientes CA").unwrap();
    let (stop, addr, manager) = start(ManagerOptions {
        client_ca_pem: Some(client_ca.certificate_pem().to_string()),
        require_client_cert: true,
        ..local()
    });
    assert_eq!(
        manager.describe().get("requires_client_certificate"),
        Some(&Json::Bool(true))
    );

    // Sin certificado de cliente el servidor corta el handshake.
    let mut anonymous = dial(addr, "127.0.0.1", trust_of(&manager)).ok();
    if let Some(s) = anonymous.as_mut() {
        // En TLS 1.3 el cliente termina antes que el servidor: el rechazo
        // llega como alerta en la primera lectura.
        let _ = s.write_all(b"GET /api/tls HTTP/1.1\r\nHost: x\r\n\r\n");
        let mut buf = [0u8; 64];
        let r = s.read(&mut buf);
        assert!(r.is_err() || r.unwrap() == 0);
    }

    // Con un certificado emitido por la CA de clientes: se ve en la peticion.
    let cert = client_ca
        .issue_with(
            "servicio-a",
            &IssueOptions {
                client_auth: true,
                server_auth: false,
                ..IssueOptions::default()
            },
        )
        .unwrap();
    let config = trust_of(&manager).client_certificate(vec![cert.certificate().clone()], cert.private_key().clone());
    let client = HttpClient::new(&format!("https://127.0.0.1:{}", addr.port()))
        .unwrap()
        .with_tls(config);
    let body = json(&client.get("/api/tls", T).unwrap().body);
    let peer = body.get("info").and_then(|i| i.get("peer_cert")).unwrap();
    assert_eq!(peer.get("subject").and_then(Json::as_str), Some("CN=servicio-a"));
    assert_eq!(peer.get("issuer").and_then(Json::as_str), Some("CN=Clientes CA"));

    // Un certificado de otra CA se rechaza.
    let stranger = CertificateAuthority::create("Otra CA")
        .unwrap()
        .issue_with(
            "x",
            &IssueOptions {
                client_auth: true,
                ..IssueOptions::default()
            },
        )
        .unwrap();
    let config =
        trust_of(&manager).client_certificate(vec![stranger.certificate().clone()], stranger.private_key().clone());
    let bad = HttpClient::new(&format!("https://127.0.0.1:{}", addr.port()))
        .unwrap()
        .with_tls(config);
    assert!(bad.get("/api/tls", T).is_err());
    stop.stop();
}
