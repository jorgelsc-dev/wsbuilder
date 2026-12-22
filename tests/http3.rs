//! HTTP/3 de punta a punta sobre UDP real: el cliente propio contra el
//! servidor propio (peticiones, streaming, limites, Retry, RPC) y un
//! WebSocket de RFC 9220 movido a mano sobre QUIC.

use std::net::{SocketAddr, UdpSocket};
use std::sync::Arc;
use std::thread;
use std::time::{Duration, Instant};

use wsbuilder::cbor::Cbor;
use wsbuilder::http3::{self, encode_frame, encode_headers_frame, parse_frames, FRAME_DATA, FRAME_HEADERS};
use wsbuilder::http3_client::Http3Client;
use wsbuilder::http3_server::{Http3Options, Http3Server};
use wsbuilder::pki::{CertificateManager, ManagerOptions};
use wsbuilder::qpack::decode_field_section;
use wsbuilder::quic::connection::{QuicConnection, StreamEvent};
use wsbuilder::rpc::RpcClient;
use wsbuilder::tls::TlsClientConfig;
use wsbuilder::ws::OP_TEXT;
use wsbuilder::{cbor_map, obj, App, Request, Response};

fn app() -> (App, Arc<CertificateManager>) {
    let mut app = App::new();
    let manager = app
        .enable_tls_with(ManagerOptions {
            ip_addresses: vec!["127.0.0.1".parse().unwrap()],
            ..ManagerOptions::default()
        })
        .unwrap();
    app.api("/api/info", |r: &Request| {
        obj! {
            "version" => r.version.clone(),
            "tls" => r.tls,
            "group" => r.tls_info.as_ref().map(|i| i.to_json()),
            "query" => r.query_param("q").unwrap_or_default(),
        }
    });
    app.route("/echo", &["POST"], wsbuilder::RouteKind::Plain, |r: &Request| {
        Response::bytes(200, r.body.clone(), "application/octet-stream")
    });
    app.view("/stream", |_r: &Request| {
        Response::stream((0..50).map(|i| format!("chunk-{i:03}\n").into_bytes()), "text/plain")
    });
    app.view("/boom", |_r: &Request| -> Response { panic!("boom") });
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
    (app, manager)
}

fn start(options: Http3Options) -> (Arc<Http3Server>, TlsClientConfig) {
    let (app, manager) = app();
    let server = Http3Server::bind(app.finalize(), "127.0.0.1:0", None, options).unwrap();
    server.start().unwrap();
    assert!(server.wait_until_serving(Duration::from_secs(5)));
    let tls = TlsClientConfig::with_trust(manager.ca().unwrap().trust());
    (server, tls)
}

#[test]
fn requests_streaming_limits_and_rpc() {
    let options = Http3Options {
        max_request_body_bytes: 64 * 1024,
        ..Http3Options::default()
    };
    let (server, tls) = start(options);
    let port = server.local_addr().port();
    let client = Http3Client::new("127.0.0.1", port, tls.clone()).with_timeout(Duration::from_secs(10));

    let info = client.get("/api/info?q=hola").unwrap();
    assert_eq!(info.status, 200, "{}", info.text());
    let json = wsbuilder::Json::parse(&info.text()).unwrap();
    assert_eq!(json.get("version").and_then(|v| v.as_str()), Some("HTTP/3"));
    assert_eq!(json.get("tls").and_then(|v| v.as_bool()), Some(true));
    assert_eq!(json.get("query").and_then(|v| v.as_str()), Some("hola"));
    assert!(client.post_quantum(), "X25519MLKEM768 by default");

    // Un cuerpo de varios paquetes vuelve intacto.
    let body: Vec<u8> = (0..40_000u32).map(|i| (i % 251) as u8).collect();
    let echoed = client.post("/echo", "application/octet-stream", &body).unwrap();
    assert_eq!(echoed.status, 200);
    assert_eq!(echoed.body, body);

    let streamed = client.get("/stream").unwrap();
    assert_eq!(streamed.status, 200);
    let text = streamed.text();
    assert!(
        text.starts_with("chunk-000\n") && text.ends_with("chunk-049\n"),
        "{text}"
    );

    let too_big = client
        .post("/echo", "application/octet-stream", &vec![0u8; 100 * 1024])
        .unwrap();
    assert_eq!(too_big.status, 413);
    assert_eq!(too_big.text(), "Payload Too Large");

    assert_eq!(client.get("/missing").unwrap().status, 404);
    assert_eq!(client.get("/boom").unwrap().status, 500);

    // Peticiones concurrentes sobre la misma conexion.
    let shared = Arc::new(client);
    let handles: Vec<_> = (0..8)
        .map(|i| {
            let c = Arc::clone(&shared);
            thread::spawn(move || c.get(&format!("/api/info?q={i}")).unwrap().status)
        })
        .collect();
    for h in handles {
        assert_eq!(h.join().unwrap(), 200);
    }
    assert_eq!(shared.connections_opened(), 1);
    let described = shared.describe();
    assert_eq!(described.get("protocol").and_then(|v| v.as_str()), Some("HTTP/3"));

    // RPC por HTTP/3 (el transporte por defecto con https://).
    let rpc = RpcClient::new(&format!("https://127.0.0.1:{port}"))
        .unwrap()
        .with_tls(tls);
    assert_eq!(rpc.transport(), "http3");
    let user = rpc.call("/users.get", cbor_map! { "id" => 7 }).unwrap();
    assert_eq!(user.get("id").and_then(Cbor::as_i64), Some(7));
    assert_eq!(user.get("name").and_then(Cbor::as_str), Some("ada"));
    rpc.close();

    let status = server.describe();
    assert_eq!(status.get("protocol").and_then(|v| v.as_str()), Some("HTTP/3"));
    assert_eq!(
        status.get("alt_svc").and_then(|v| v.as_str()),
        Some(format!("h3=\":{port}\"; ma=86400").as_str())
    );
    shared.close();
    assert!(shared.get("/api/info").is_err());
    server.stop();
}

#[test]
fn retry_validates_the_client_address() {
    let options = Http3Options {
        require_address_validation: true,
        ..Http3Options::default()
    };
    let (server, tls) = start(options);
    let client = Http3Client::new("127.0.0.1", server.local_addr().port(), tls);
    assert_eq!(client.get("/api/info").unwrap().status, 200);
    let status = server.describe();
    assert_eq!(status.get("retries_sent").and_then(|v| v.as_i64()), Some(1));
    assert_eq!(status.get("address_validation").and_then(|v| v.as_bool()), Some(true));
    server.stop();
}

#[test]
fn untrusted_server_is_refused() {
    let (server, _tls) = start(Http3Options::default());
    let client = Http3Client::new("127.0.0.1", server.local_addr().port(), TlsClientConfig::default())
        .with_timeout(Duration::from_secs(5));
    let error = client.get("/api/info").unwrap_err();
    assert!(!error.0.is_empty());
    server.stop();
}

/// Un cliente QUIC minimo para mover un stream a mano.
struct Raw {
    conn: QuicConnection,
    socket: UdpSocket,
    server: SocketAddr,
}

impl Raw {
    fn connect(server: SocketAddr, tls: TlsClientConfig) -> Raw {
        let mut tls = tls;
        tls.alpn = vec![b"h3".to_vec()];
        let socket = UdpSocket::bind("127.0.0.1:0").unwrap();
        socket.set_read_timeout(Some(Duration::from_millis(20))).unwrap();
        let mut conn = QuicConnection::client(tls, "127.0.0.1", server);
        let control = conn.open_uni_stream();
        conn.sender()
            .queue_stream_data(control, &http3::build_control_stream(&[], false), false);
        let hello = conn.start();
        let mut raw = Raw { conn, socket, server };
        raw.send(hello);
        raw.pump_until(|r| r.conn.handshake_complete);
        raw
    }

    fn send(&self, datagrams: Vec<Vec<u8>>) {
        for d in datagrams {
            self.socket.send_to(&d, self.server).unwrap();
        }
    }

    fn pump_until(&mut self, mut done: impl FnMut(&mut Raw) -> bool) {
        let deadline = Instant::now() + Duration::from_secs(10);
        let mut buf = vec![0u8; 65535];
        while !done(self) {
            assert!(Instant::now() < deadline, "timed out: {:?}", self.conn.error);
            if let Ok((n, from)) = self.socket.recv_from(&mut buf) {
                let replies = self.conn.receive_datagram(&buf[..n], Some(from));
                self.send(replies);
            }
            let now = wsbuilder::quic::now();
            if self.conn.loss_timer().is_some_and(|t| t <= now) {
                let probes = self.conn.on_timeout(now);
                self.send(probes);
            }
            let out = self.conn.drain_outbound();
            self.send(out);
        }
    }
}

/// Frame WebSocket de cliente (mascara de ceros: el payload no cambia).
fn masked_text(text: &str) -> Vec<u8> {
    assert!(text.len() < 126);
    let mut out = vec![0x81, 0x80 | text.len() as u8, 0, 0, 0, 0];
    out.extend_from_slice(text.as_bytes());
    out
}

#[test]
fn websocket_over_http3() {
    let (server, tls) = start(Http3Options::default());
    let mut raw = Raw::connect(server.local_addr(), tls);
    let stream = raw.conn.open_bidi_stream();
    let fields: Vec<(String, String)> = [
        (":method", "CONNECT"),
        (":protocol", "websocket"),
        (":scheme", "https"),
        (":authority", "127.0.0.1"),
        (":path", "/chat"),
        ("sec-websocket-version", "13"),
    ]
    .iter()
    .map(|(n, v)| (n.to_string(), v.to_string()))
    .collect();
    let mut opening = encode_headers_frame(&fields);
    opening.extend(encode_frame(FRAME_DATA, &masked_text("hola")));
    raw.conn.sender().queue_stream_data(stream, &opening, false);

    let mut received = Vec::new();
    raw.pump_until(|r| {
        for event in r.conn.take_events() {
            if let StreamEvent::Data { stream_id, data, .. } = event {
                if stream_id == stream {
                    received.extend(data);
                }
            }
        }
        let (frames, _) = parse_frames(&received, true).unwrap();
        frames.iter().filter(|(t, _)| *t == FRAME_DATA).count() >= 1
    });
    let (frames, _) = parse_frames(&received, true).unwrap();
    assert_eq!(frames[0].0, FRAME_HEADERS);
    let head = decode_field_section(&frames[0].1, None).unwrap();
    assert!(head.contains(&(":status".into(), "200".into())), "{head:?}");
    let data: Vec<u8> = frames
        .iter()
        .filter(|(t, _)| *t == FRAME_DATA)
        .flat_map(|(_, p)| p.clone())
        .collect();
    // Frame de servidor sin mascara: 0x81, longitud, "eco:hola".
    assert_eq!(data, [&[0x81, 8][..], b"eco:hola"].concat());

    // Una ruta que no existe se rechaza con 404.
    let other = raw.conn.open_bidi_stream();
    let mut bad = fields.clone();
    bad[4].1 = "/nope".into();
    raw.conn
        .sender()
        .queue_stream_data(other, &encode_headers_frame(&bad), false);
    let mut reply = Vec::new();
    raw.pump_until(|r| {
        for event in r.conn.take_events() {
            if let StreamEvent::Data { stream_id, data, .. } = event {
                if stream_id == other {
                    reply.extend(data);
                }
            }
        }
        !parse_frames(&reply, true).unwrap().0.is_empty()
    });
    let (frames, _) = parse_frames(&reply, true).unwrap();
    let head = decode_field_section(&frames[0].1, None).unwrap();
    assert!(head.contains(&(":status".into(), "404".into())), "{head:?}");
    let bye = raw.conn.close(0, "");
    raw.send(bye);
    server.stop();
}
