//! Tests de integracion: servidor real en un puerto efimero y clientes
//! HTTP/WebSocket escritos a mano sobre `TcpStream`.

use std::io::{Read, Write};
use std::net::{SocketAddr, TcpStream};
use std::sync::Arc;
use std::time::Duration;

use wsbuilder::crypto::base64_encode;
use wsbuilder::ws::{accept_key, AllowedOrigins, OP_BINARY, OP_CLOSE, OP_PING, OP_PONG, OP_TEXT};
use wsbuilder::{obj, App, Json, Request, Response, SecurityConfig, Server, ServerConfig, StopHandle};

fn demo_app() -> App {
    let mut app = App::new().cors("*");
    app.enable_metrics("test");
    app.view("/", |_r: &Request| Response::html("<h1>hola</h1>"));
    app.api("/api/health", |_r: &Request| obj! { "ok" => true });
    app.api_methods("/api/echo", &["POST"], |r: &Request| {
        obj! { "len" => r.body.len(), "json" => r.json(), "trailer" => r.trailers.get("x-sum").map(str::to_string) }
    });
    app.view("/slow", |_r: &Request| {
        std::thread::sleep(Duration::from_millis(400));
        "lento"
    });
    app.view("/pooled", |_r: &Request| "pool").workers(1, 2);
    app.ws("/ws/", |ws, _r| {
        while let Ok(f) = ws.recv_frame() {
            match f.opcode {
                OP_CLOSE => break,
                OP_TEXT => {
                    let _ = ws.send_text(&format!("eco:{}", f.text()));
                }
                OP_BINARY => {
                    let _ = ws.send_binary(&f.payload);
                }
                _ => {}
            }
        }
    });
    app.ws("/ws/strict", |_ws, _r| {})
        .allowed_origins(AllowedOrigins::list(&["https://ok.example"]).unwrap());
    app
}

fn start(app: App, config: ServerConfig) -> (StopHandle, SocketAddr, std::thread::JoinHandle<std::io::Result<()>>) {
    Server::bind(app.finalize(), "127.0.0.1:0", config).unwrap().spawn()
}

fn connect(addr: SocketAddr) -> TcpStream {
    let s = TcpStream::connect(addr).unwrap();
    s.set_read_timeout(Some(Duration::from_secs(5))).unwrap();
    s
}

/// Lee una respuesta completa (Content-Length, chunked o hasta el cierre).
fn read_response(s: &mut TcpStream) -> (u16, Vec<(String, String)>, Vec<u8>) {
    let mut buf = Vec::new();
    let mut byte = [0u8; 1];
    while !buf.ends_with(b"\r\n\r\n") {
        let n = s.read(&mut byte).unwrap();
        assert!(
            n > 0,
            "connection closed while reading head: {:?}",
            String::from_utf8_lossy(&buf)
        );
        buf.push(byte[0]);
    }
    let head = String::from_utf8(buf).unwrap();
    let mut lines = head.split("\r\n");
    let status: u16 = lines.next().unwrap().split(' ').nth(1).unwrap().parse().unwrap();
    let headers: Vec<(String, String)> = lines
        .filter(|l| !l.is_empty())
        .map(|l| {
            let (k, v) = l.split_once(':').unwrap();
            (k.to_ascii_lowercase(), v.trim().to_string())
        })
        .collect();
    let get = |n: &str| headers.iter().find(|(k, _)| k == n).map(|(_, v)| v.clone());
    let mut body = Vec::new();
    if let Some(cl) = get("content-length") {
        body.resize(cl.parse().unwrap(), 0);
        s.read_exact(&mut body).unwrap();
    } else if get("transfer-encoding").as_deref() == Some("chunked") {
        loop {
            let mut line = Vec::new();
            while !line.ends_with(b"\r\n") {
                s.read_exact(&mut byte).unwrap();
                line.push(byte[0]);
            }
            let size = usize::from_str_radix(std::str::from_utf8(&line[..line.len() - 2]).unwrap(), 16).unwrap();
            let mut chunk = vec![0u8; size + 2];
            s.read_exact(&mut chunk).unwrap();
            if size == 0 {
                break;
            }
            body.extend_from_slice(&chunk[..size]);
        }
    } else if status != 204 && status != 304 && status >= 200 {
        let _ = s.read_to_end(&mut body);
    }
    (status, headers, body)
}

fn header<'a>(h: &'a [(String, String)], name: &str) -> Option<&'a str> {
    h.iter().find(|(k, _)| k == name).map(|(_, v)| v.as_str())
}

#[test]
fn keep_alive_json_and_head() {
    let (stop, addr, join) = start(demo_app(), ServerConfig::default());
    let mut s = connect(addr);
    s.write_all(b"GET / HTTP/1.1\r\nHost: t\r\n\r\n").unwrap();
    let (st, h, body) = read_response(&mut s);
    assert_eq!((st, body.as_slice()), (200, &b"<h1>hola</h1>"[..]));
    assert_eq!(header(&h, "connection"), None);
    // Misma conexion: keep-alive.
    s.write_all(b"GET /api/health HTTP/1.1\r\nHost: t\r\n\r\n").unwrap();
    let (st, h, body) = read_response(&mut s);
    assert_eq!((st, body.as_slice()), (200, &br#"{"ok":true}"#[..]));
    assert_eq!(header(&h, "access-control-allow-origin"), Some("*"));
    // HEAD: cabeceras con longitud, sin cuerpo.
    s.write_all(b"HEAD /api/health HTTP/1.1\r\nHost: t\r\n\r\n").unwrap();
    let mut head = [0u8; 512];
    let n = s.read(&mut head).unwrap();
    let text = String::from_utf8_lossy(&head[..n]);
    assert!(
        text.contains("Content-Length: 11") && text.ends_with("\r\n\r\n"),
        "{text}"
    );
    // Pipelining: dos peticiones en una sola escritura.
    s.write_all(b"GET /api/health HTTP/1.1\r\nHost: t\r\n\r\nGET / HTTP/1.1\r\nHost: t\r\n\r\n")
        .unwrap();
    assert_eq!(read_response(&mut s).0, 200);
    assert_eq!(read_response(&mut s).2, b"<h1>hola</h1>");
    stop.stop();
    join.join().unwrap().unwrap();
}

#[test]
fn bodies_chunked_continue_and_limits() {
    let cfg = ServerConfig {
        max_request_body_bytes: 64,
        ..Default::default()
    };
    let (stop, addr, _join) = start(demo_app(), cfg);

    let mut s = connect(addr);
    let body = r#"{"a":[1,2,3]}"#;
    s.write_all(
        format!(
            "POST /api/echo HTTP/1.1\r\nHost: t\r\nContent-Length: {}\r\n\r\n{}",
            body.len(),
            body
        )
        .as_bytes(),
    )
    .unwrap();
    let (st, _, out) = read_response(&mut s);
    assert_eq!(st, 200);
    let j = Json::parse(std::str::from_utf8(&out).unwrap()).unwrap();
    assert_eq!(j.get("json").unwrap().dump(), r#"{"a":[1,2,3]}"#);

    s.write_all(b"POST /api/echo HTTP/1.1\r\nHost: t\r\nTransfer-Encoding: chunked\r\n\r\n3\r\nabc\r\n2\r\nde\r\n0\r\nX-Sum: 5\r\n\r\n").unwrap();
    let (_, _, out) = read_response(&mut s);
    let j = Json::parse(std::str::from_utf8(&out).unwrap()).unwrap();
    assert_eq!(j.get("len").and_then(Json::as_i64), Some(5));
    assert_eq!(j.get("trailer").and_then(Json::as_str), Some("5"));

    // 100-continue: el servidor invita a enviar el cuerpo.
    let mut s = connect(addr);
    s.write_all(b"POST /api/echo HTTP/1.1\r\nHost: t\r\nContent-Length: 2\r\nExpect: 100-continue\r\n\r\n")
        .unwrap();
    let mut interim = [0u8; 25];
    s.read_exact(&mut interim).unwrap();
    assert_eq!(&interim, b"HTTP/1.1 100 Continue\r\n\r\n");
    s.write_all(b"{}").unwrap();
    assert_eq!(read_response(&mut s).0, 200);

    // Limite de cuerpo.
    let mut s = connect(addr);
    s.write_all(b"POST /api/echo HTTP/1.1\r\nHost: t\r\nContent-Length: 1000\r\n\r\n")
        .unwrap();
    assert_eq!(read_response(&mut s).0, 413);

    // Smuggling: CL + TE juntos.
    let mut s = connect(addr);
    s.write_all(b"POST /api/echo HTTP/1.1\r\nHost: t\r\nContent-Length: 3\r\nTransfer-Encoding: chunked\r\n\r\n")
        .unwrap();
    assert_eq!(read_response(&mut s).0, 400);

    // LF sin CR.
    let mut s = connect(addr);
    s.write_all(b"GET / HTTP/1.1\nHost: t\n\n").unwrap();
    assert_eq!(read_response(&mut s).0, 400);

    // HTTP/1.0 sin keep-alive cierra la conexion.
    let mut s = connect(addr);
    s.write_all(b"GET /api/health HTTP/1.0\r\n\r\n").unwrap();
    let (st, h, _) = read_response(&mut s);
    assert_eq!((st, header(&h, "connection")), (200, Some("close")));
    let mut rest = Vec::new();
    assert_eq!(s.read_to_end(&mut rest).unwrap(), 0);
    stop.stop();
}

#[test]
fn metrics_stream_and_worker_pool() {
    let (stop, addr, _join) = start(demo_app(), ServerConfig::default());
    let mut s = connect(addr);
    s.write_all(b"GET /api/metrics/stream?interval=0.1&max_points=3 HTTP/1.1\r\nHost: t\r\n\r\n")
        .unwrap();
    let (st, h, body) = read_response(&mut s);
    assert_eq!(st, 200);
    assert_eq!(header(&h, "transfer-encoding"), Some("chunked"));
    let lines: Vec<&str> = std::str::from_utf8(&body).unwrap().lines().collect();
    assert_eq!(lines.len(), 3);
    assert_eq!(
        Json::parse(lines[0]).unwrap().get("app_name").and_then(Json::as_str),
        Some("test")
    );

    s.write_all(b"GET /pooled HTTP/1.1\r\nHost: t\r\n\r\n").unwrap();
    let (st, h, body) = read_response(&mut s);
    assert_eq!((st, body.as_slice()), (200, &b"pool"[..]));
    assert_eq!(header(&h, "wsbuilder-thread-mode"), Some("worker"));
    assert!(header(&h, "set-cookie").unwrap().starts_with("wsbuilder-thread="));

    s.write_all(b"GET /api/metrics HTTP/1.1\r\nHost: t\r\n\r\n").unwrap();
    let (_, _, body) = read_response(&mut s);
    let snap = Json::parse(std::str::from_utf8(&body).unwrap()).unwrap();
    assert!(
        snap.get("http")
            .unwrap()
            .get("requests_total")
            .and_then(Json::as_i64)
            .unwrap()
            >= 2
    );
    assert!(snap.get("threads").unwrap().get("/pooled").is_some());
    stop.stop();
}

// ------------------------------------------------------------ WebSocket

fn ws_frame(opcode: u8, fin: bool, payload: &[u8]) -> Vec<u8> {
    let mask = [0x12u8, 0x34, 0x56, 0x78];
    let mut out = vec![(if fin { 0x80 } else { 0 }) | opcode];
    let len = payload.len();
    if len <= 125 {
        out.push(0x80 | len as u8);
    } else if len <= 65535 {
        out.push(0x80 | 126);
        out.extend_from_slice(&(len as u16).to_be_bytes());
    } else {
        out.push(0x80 | 127);
        out.extend_from_slice(&(len as u64).to_be_bytes());
    }
    out.extend_from_slice(&mask);
    out.extend(payload.iter().enumerate().map(|(i, b)| b ^ mask[i % 4]));
    out
}

fn read_frame(s: &mut TcpStream) -> (u8, Vec<u8>) {
    let mut h = [0u8; 2];
    s.read_exact(&mut h).unwrap();
    let mut len = (h[1] & 0x7f) as usize;
    if len == 126 {
        let mut e = [0u8; 2];
        s.read_exact(&mut e).unwrap();
        len = u16::from_be_bytes(e) as usize;
    } else if len == 127 {
        let mut e = [0u8; 8];
        s.read_exact(&mut e).unwrap();
        len = u64::from_be_bytes(e) as usize;
    }
    let mut p = vec![0u8; len];
    s.read_exact(&mut p).unwrap();
    (h[0] & 0x0f, p)
}

fn ws_connect(addr: SocketAddr, path: &str, origin: Option<&str>) -> (TcpStream, u16, Vec<(String, String)>) {
    let mut s = connect(addr);
    let key = base64_encode(b"0123456789abcdef");
    let origin = origin.map(|o| format!("Origin: {o}\r\n")).unwrap_or_default();
    s.write_all(
        format!(
            "GET {path} HTTP/1.1\r\nHost: {addr}\r\nUpgrade: websocket\r\nConnection: keep-alive, Upgrade\r\nSec-WebSocket-Key: {key}\r\nSec-WebSocket-Version: 13\r\n{origin}\r\n"
        )
        .as_bytes(),
    )
    .unwrap();
    let mut buf = Vec::new();
    let mut b = [0u8; 1];
    while !buf.ends_with(b"\r\n\r\n") {
        s.read_exact(&mut b).unwrap();
        buf.push(b[0]);
    }
    let head = String::from_utf8(buf).unwrap();
    let status = head.split(' ').nth(1).unwrap().parse().unwrap();
    let headers: Vec<(String, String)> = head
        .split("\r\n")
        .skip(1)
        .filter_map(|l| l.split_once(':'))
        .map(|(k, v)| (k.to_ascii_lowercase(), v.trim().to_string()))
        .collect();
    if status == 101 {
        assert_eq!(
            header(&headers, "sec-websocket-accept"),
            Some(accept_key(&key).as_str())
        );
    }
    (s, status, headers)
}

#[test]
fn websocket_echo_ping_fragments_and_close() {
    let (stop, addr, _join) = start(demo_app(), ServerConfig::default());
    let (mut s, status, _) = ws_connect(addr, "/ws/", None);
    assert_eq!(status, 101);

    s.write_all(&ws_frame(OP_TEXT, true, "hola ñ".as_bytes())).unwrap();
    assert_eq!(read_frame(&mut s), (OP_TEXT, "eco:hola ñ".as_bytes().to_vec()));

    s.write_all(&ws_frame(OP_PING, true, b"p1")).unwrap();
    assert_eq!(read_frame(&mut s), (OP_PONG, b"p1".to_vec()));

    // Mensaje fragmentado con un ping intercalado.
    s.write_all(&ws_frame(OP_TEXT, false, b"frag")).unwrap();
    s.write_all(&ws_frame(OP_PING, true, b"")).unwrap();
    s.write_all(&ws_frame(0x0, true, b"mento")).unwrap();
    assert_eq!(read_frame(&mut s).0, OP_PONG);
    assert_eq!(read_frame(&mut s), (OP_TEXT, b"eco:fragmento".to_vec()));

    let big = vec![9u8; 70_000];
    s.write_all(&ws_frame(OP_BINARY, true, &big)).unwrap();
    assert_eq!(read_frame(&mut s), (OP_BINARY, big));

    let mut close = 1000u16.to_be_bytes().to_vec();
    close.extend_from_slice(b"bye");
    s.write_all(&ws_frame(OP_CLOSE, true, &close)).unwrap();
    assert_eq!(read_frame(&mut s), (OP_CLOSE, close));
    stop.stop();
}

#[test]
fn websocket_protocol_errors_and_origins() {
    let (stop, addr, _join) = start(demo_app(), ServerConfig::default());
    // Texto con UTF-8 invalido: cierre 1007.
    let (mut s, _, _) = ws_connect(addr, "/ws/", None);
    s.write_all(&ws_frame(OP_TEXT, true, &[0xff, 0xfe])).unwrap();
    let (op, payload) = read_frame(&mut s);
    assert_eq!((op, u16::from_be_bytes([payload[0], payload[1]])), (OP_CLOSE, 1007));

    // Origen cruzado rechazado por defecto, mismo origen aceptado.
    let (_, status, _) = ws_connect(addr, "/ws/", Some("https://evil.example"));
    assert_eq!(status, 403);
    let (_, status, _) = ws_connect(addr, "/ws/", Some(&format!("http://{addr}")));
    assert_eq!(status, 101);
    let (_, status, _) = ws_connect(addr, "/ws/strict", Some("https://ok.example"));
    assert_eq!(status, 101);
    let (_, status, _) = ws_connect(addr, "/nope", None);
    assert_eq!(status, 404);
    stop.stop();
}

#[test]
fn overload_answers_503() {
    let cfg = ServerConfig {
        max_connection_workers: 1,
        connection_queue: 0,
        ..Default::default()
    };
    let (stop, addr, _join) = start(demo_app(), cfg);
    let mut busy = connect(addr);
    busy.write_all(b"GET /slow HTTP/1.1\r\nHost: t\r\n\r\n").unwrap();
    std::thread::sleep(Duration::from_millis(100));
    let mut s = connect(addr);
    let (st, h, _) = read_response(&mut s);
    assert_eq!((st, header(&h, "retry-after")), (503, Some("1")));
    assert_eq!(read_response(&mut busy).2, b"lento");
    stop.stop();
}

#[test]
fn security_rate_limit_over_the_wire() {
    let mut app = demo_app();
    let policy = app.enable_security(SecurityConfig {
        rate_limit_requests: 2,
        ..Default::default()
    });
    let (stop, addr, _join) = start(app, ServerConfig::default());
    let mut s = connect(addr);
    for _ in 0..2 {
        s.write_all(b"GET /api/health HTTP/1.1\r\nHost: t\r\n\r\n").unwrap();
        assert_eq!(read_response(&mut s).0, 200);
    }
    s.write_all(b"GET /api/health HTTP/1.1\r\nHost: t\r\n\r\n").unwrap();
    let (st, h, body) = read_response(&mut s);
    assert_eq!(st, 429);
    assert_eq!(header(&h, "x-wsbuilder-security-reason"), Some("rate_limit"));
    assert!(String::from_utf8_lossy(&body).contains("Too Many Requests"));
    let snap = policy.snapshot();
    assert_eq!(
        snap.get("counters")
            .unwrap()
            .get("blocked_total")
            .and_then(Json::as_i64),
        Some(1)
    );
    stop.stop();
}

#[test]
fn concurrent_clients() {
    let (stop, addr, _join) = start(demo_app(), ServerConfig::default());
    let ok = Arc::new(std::sync::atomic::AtomicUsize::new(0));
    let threads: Vec<_> = (0..16)
        .map(|_| {
            let ok = Arc::clone(&ok);
            std::thread::spawn(move || {
                let mut s = connect(addr);
                for _ in 0..50 {
                    s.write_all(b"GET /api/health HTTP/1.1\r\nHost: t\r\n\r\n").unwrap();
                    if read_response(&mut s).0 == 200 {
                        ok.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
                    }
                }
            })
        })
        .collect();
    for t in threads {
        t.join().unwrap();
    }
    assert_eq!(ok.load(std::sync::atomic::Ordering::SeqCst), 16 * 50);
    stop.stop();
}

#[test]
fn pq_tokens_protect_routes() {
    use wsbuilder::tokens::TokenOptions;
    let mut app = App::new();
    let tokens = app
        .enable_pq_tokens(TokenOptions {
            issuer: Some("auth.internal".into()),
            ..TokenOptions::default()
        })
        .unwrap();
    let issuer = Arc::clone(&tokens);
    app.api_methods("/login", &["POST"], move |r: &Request| {
        let user = r
            .json()
            .and_then(|j| j.get("user").and_then(Json::as_str).map(str::to_string));
        match user {
            Some(user) => Response::json(&obj! { "token" => issuer.issue(&obj! { "sub" => user }).unwrap() }),
            None => Response::json(&obj! { "error" => "user required" }).status(400),
        }
    });
    app.api(
        "/me",
        tokens.protect(|_r: &Request, claims: &Json| Response::json(claims)),
    );
    let (stop, addr, handle) = start(app, ServerConfig::default());

    let request = |raw: String| {
        let mut s = connect(addr);
        s.write_all(raw.as_bytes()).unwrap();
        read_response(&mut s)
    };
    let body = r#"{"user":"ada"}"#;
    let (status, _, login) = request(format!(
        "POST /login HTTP/1.1\r\nHost: x\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
        body.len()
    ));
    assert_eq!(status, 200);
    let token = Json::parse(std::str::from_utf8(&login).unwrap())
        .unwrap()
        .get("token")
        .and_then(Json::as_str)
        .unwrap()
        .to_string();
    assert!(token.starts_with("wspq1."));

    let (status, headers, _) = request("GET /me HTTP/1.1\r\nHost: x\r\nConnection: close\r\n\r\n".into());
    assert_eq!(status, 401);
    assert!(header(&headers, "www-authenticate").unwrap().contains("ML-DSA"));
    let (status, _, me) = request(format!(
        "GET /me HTTP/1.1\r\nHost: x\r\nAuthorization: Bearer {token}\r\nConnection: close\r\n\r\n"
    ));
    assert_eq!(status, 200);
    let claims = Json::parse(std::str::from_utf8(&me).unwrap()).unwrap();
    assert_eq!(claims.get("sub").and_then(Json::as_str), Some("ada"));
    assert_eq!(claims.get("iss").and_then(Json::as_str), Some("auth.internal"));
    let tampered = format!("{}A", &token[..token.len() - 1]);
    let (status, _, body) = request(format!(
        "GET /me HTTP/1.1\r\nHost: x\r\nAuthorization: Bearer {tampered}\r\nConnection: close\r\n\r\n"
    ));
    assert_eq!(status, 401, "{}", String::from_utf8_lossy(&body));
    stop.stop();
    handle.join().unwrap().unwrap();
}
