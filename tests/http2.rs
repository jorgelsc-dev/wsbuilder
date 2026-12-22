//! HTTP/2 (h2c con conocimiento previo) contra el servidor real, con un
//! cliente de marcos escrito a mano sobre `TcpStream` y el HPACK del crate.

use std::io::{Read, Write};
use std::net::{SocketAddr, TcpStream};
use std::time::Duration;

use wsbuilder::hpack::{Decoder, Encoder};
use wsbuilder::http2::*;
use wsbuilder::{obj, App, Request, Response, Server, ServerConfig, StopHandle};

fn demo_app() -> App {
    let mut app = App::new();
    app.api("/api/health", |_r: &Request| obj! { "ok" => true });
    app.api_methods("/api/echo", &["POST"], |r: &Request| {
        obj! {
            "len" => r.body.len(),
            "version" => r.version.clone(),
            "host" => r.header("host").map(str::to_string),
            "cookie" => r.header("cookie").map(str::to_string),
            "trailer" => r.trailers.get("x-sum").map(str::to_string),
        }
    });
    app.view("/big", |_r: &Request| {
        Response::bytes(200, vec![b'x'; 200_000], "text/plain")
    });
    app.view("/stream", |_r: &Request| {
        Response::stream((0..5).map(|i| format!("parte-{i};").into_bytes()), "text/plain")
    });
    app.view("/slow", |_r: &Request| {
        std::thread::sleep(Duration::from_millis(500));
        "lento"
    });
    app
}

fn start(config: ServerConfig) -> (StopHandle, SocketAddr) {
    let (stop, addr, _join) = Server::bind(demo_app().finalize(), "127.0.0.1:0", config)
        .unwrap()
        .spawn();
    (stop, addr)
}

struct Client {
    sock: TcpStream,
    enc: Encoder,
    dec: Decoder,
    buf: Vec<u8>,
}

#[derive(Default, Debug)]
struct Reply {
    status: u16,
    headers: Vec<(String, String)>,
    body: Vec<u8>,
    rst: Option<u32>,
}

impl Reply {
    fn header(&self, name: &str) -> Option<&str> {
        self.headers.iter().find(|(k, _)| k == name).map(|(_, v)| v.as_str())
    }
}

impl Client {
    fn connect(addr: SocketAddr, settings: &[(u16, u32)]) -> Client {
        let mut sock = TcpStream::connect(addr).unwrap();
        sock.set_read_timeout(Some(Duration::from_secs(5))).unwrap();
        sock.write_all(CONNECTION_PREFACE).unwrap();
        sock.write_all(&Frame::new(FRAME_SETTINGS, 0, 0, encode_settings(settings)).serialize())
            .unwrap();
        let mut c = Client {
            sock,
            enc: Encoder::new(4096),
            dec: Decoder::new(4096),
            buf: Vec::new(),
        };
        let first = c.frame().expect("server SETTINGS");
        assert_eq!((first.kind, first.flags), (FRAME_SETTINGS, 0));
        c.send(Frame::new(FRAME_SETTINGS, FLAG_ACK, 0, Vec::new()));
        c
    }

    fn send(&mut self, f: Frame) {
        self.sock.write_all(&f.serialize()).unwrap();
    }

    fn headers(&mut self, id: u32, method: &str, path: &str, extra: &[(&str, &str)], end: bool) {
        let mut list = vec![
            (":method", method),
            (":scheme", "http"),
            (":authority", "ejemplo.test"),
            (":path", path),
        ];
        list.extend_from_slice(extra);
        let block = self.enc.encode(&list);
        let flags = FLAG_END_HEADERS | if end { FLAG_END_STREAM } else { 0 };
        self.send(Frame::new(FRAME_HEADERS, flags, id, block));
    }

    /// Siguiente marco o `None` si el servidor cerro.
    fn frame(&mut self) -> Option<Frame> {
        loop {
            if let Some((len, kind, flags, id)) = parse_frame_header(&self.buf) {
                if self.buf.len() >= 9 + len {
                    let payload = self.buf[9..9 + len].to_vec();
                    self.buf.drain(..9 + len);
                    return Some(Frame::new(kind, flags, id, payload));
                }
            }
            let mut chunk = [0u8; 65536];
            match self.sock.read(&mut chunk) {
                Ok(0) | Err(_) => return None,
                Ok(n) => self.buf.extend_from_slice(&chunk[..n]),
            }
        }
    }

    /// Lee hasta que el stream `id` termina; devuelve tambien los marcos de
    /// conexion vistos (PING, GOAWAY...).
    fn reply(&mut self, id: u32, auto_window: bool) -> (Reply, Vec<Frame>) {
        let mut r = Reply::default();
        let mut other = Vec::new();
        while let Some(f) = self.frame() {
            if f.stream_id != id {
                if f.kind == FRAME_SETTINGS && !f.has(FLAG_ACK) {
                    self.send(Frame::new(FRAME_SETTINGS, FLAG_ACK, 0, Vec::new()));
                }
                let goaway = f.kind == FRAME_GOAWAY;
                other.push(f);
                if goaway {
                    break;
                }
                continue;
            }
            match f.kind {
                FRAME_HEADERS => {
                    for (k, v) in self.dec.decode(&f.payload, None).unwrap() {
                        if k == ":status" {
                            r.status = v.parse().unwrap();
                        } else {
                            r.headers.push((k, v));
                        }
                    }
                }
                FRAME_DATA => {
                    r.body.extend_from_slice(&f.payload);
                    if auto_window && !f.payload.is_empty() {
                        let inc = (f.payload.len() as u32).to_be_bytes().to_vec();
                        self.send(Frame::new(FRAME_WINDOW_UPDATE, 0, 0, inc.clone()));
                        if !f.has(FLAG_END_STREAM) {
                            self.send(Frame::new(FRAME_WINDOW_UPDATE, 0, id, inc));
                        }
                    }
                }
                FRAME_RST_STREAM => {
                    r.rst = Some(u32::from_be_bytes(f.payload[..4].try_into().unwrap()));
                    break;
                }
                _ => {}
            }
            if f.has(FLAG_END_STREAM) {
                break;
            }
        }
        (r, other)
    }
}

fn json(body: &[u8]) -> wsbuilder::Json {
    wsbuilder::Json::parse(std::str::from_utf8(body).unwrap()).unwrap()
}

#[test]
fn h2c_requests_bodies_streams_and_flow_control() {
    let (stop, addr) = start(ServerConfig::default());

    // GET sencillo.
    let mut c = Client::connect(addr, &[]);
    c.headers(1, "GET", "/api/health", &[], true);
    let (r, _) = c.reply(1, true);
    assert_eq!(r.status, 200);
    assert_eq!(r.header("content-type"), Some("application/json; charset=utf-8"));
    assert_eq!(r.body, br#"{"ok":true}"#);

    // POST en varios DATA, cookies partidas (RFC 9113 8.2.3) y trailer.
    c.headers(
        3,
        "POST",
        "/api/echo",
        &[
            ("cookie", "a=1"),
            ("cookie", "b=2"),
            ("content-type", "application/json"),
        ],
        false,
    );
    c.send(Frame::new(FRAME_DATA, 0, 3, b"{\"x\":".to_vec()));
    c.send(Frame::new(FRAME_DATA, 0, 3, b"[1,2,3]}".to_vec()));
    let trailer = c.enc.encode(&[("x-sum", "6")]);
    c.send(Frame::new(
        FRAME_HEADERS,
        FLAG_END_HEADERS | FLAG_END_STREAM,
        3,
        trailer,
    ));
    let (r, _) = c.reply(3, true);
    assert_eq!(r.status, 200);
    let j = json(&r.body);
    assert_eq!(j.get("len").and_then(|v| v.as_i64()), Some(13));
    assert_eq!(j.get("version").and_then(|v| v.as_str()), Some("HTTP/2"));
    assert_eq!(j.get("host").and_then(|v| v.as_str()), Some("ejemplo.test"));
    assert_eq!(j.get("cookie").and_then(|v| v.as_str()), Some("a=1; b=2"));
    assert_eq!(j.get("trailer").and_then(|v| v.as_str()), Some("6"));

    // Cuerpo streaming: llega en orden y termina con END_STREAM.
    c.headers(5, "GET", "/stream", &[], true);
    let (r, _) = c.reply(5, true);
    assert_eq!(r.status, 200);
    assert_eq!(r.body, b"parte-0;parte-1;parte-2;parte-3;parte-4;");

    // PING se contesta con ACK y el mismo payload.
    c.send(Frame::new(FRAME_PING, 0, 0, b"12345678".to_vec()));
    let pong = c.frame().unwrap();
    assert_eq!(
        (pong.kind, pong.flags, pong.payload.as_slice()),
        (FRAME_PING, FLAG_ACK, &b"12345678"[..])
    );

    // 404 conserva el formato de wsbuilder.
    c.headers(7, "GET", "/nada", &[], true);
    assert_eq!(c.reply(7, true).0.status, 404);
    drop(c);

    // Control de flujo: ventana inicial de 1000 bytes; sin WINDOW_UPDATE el
    // servidor se detiene, con ellos entrega los 200 KB completos.
    let mut c = Client::connect(addr, &[(SETTINGS_INITIAL_WINDOW_SIZE, 1000)]);
    c.headers(1, "GET", "/big", &[], true);
    let mut received = 0;
    let mut status = 0;
    while received < 1000 {
        let f = c.frame().unwrap();
        if f.kind == FRAME_HEADERS {
            status = c.dec.decode(&f.payload, None).unwrap()[0].1.parse().unwrap();
        }
        if f.kind == FRAME_DATA {
            received += f.payload.len();
        }
    }
    assert_eq!((status, received), (200, 1000));
    c.sock.set_read_timeout(Some(Duration::from_millis(300))).unwrap();
    assert!(c.frame().is_none(), "the server must respect the stream window");
    c.sock.set_read_timeout(Some(Duration::from_secs(5))).unwrap();
    c.send(Frame::new(
        FRAME_WINDOW_UPDATE,
        0,
        1,
        1_000_000u32.to_be_bytes().to_vec(),
    ));
    let (r, _) = c.reply(1, true);
    assert_eq!(received + r.body.len(), 200_000);
    drop(c);

    // Multiplexado: tres peticiones lentas en paralelo tardan ~una.
    let mut c = Client::connect(addr, &[]);
    let t0 = std::time::Instant::now();
    for id in [1, 3, 5] {
        c.headers(id, "GET", "/slow", &[], true);
    }
    let mut done = 0;
    while done < 3 {
        let f = c.frame().unwrap();
        if f.kind == FRAME_DATA && f.has(FLAG_END_STREAM) {
            done += 1;
        }
    }
    assert!(t0.elapsed() < Duration::from_millis(1200), "{:?}", t0.elapsed());

    // HTTP/1.1 sigue funcionando en el mismo puerto.
    let mut s = TcpStream::connect(addr).unwrap();
    s.write_all(b"GET /api/health HTTP/1.1\r\nHost: t\r\nConnection: close\r\n\r\n")
        .unwrap();
    let mut out = String::new();
    s.read_to_string(&mut out).unwrap();
    assert!(out.starts_with("HTTP/1.1 200"), "{out}");
    stop.stop();
}

#[test]
fn h2c_limits_and_abuse_defenses() {
    let cfg = ServerConfig {
        max_request_body_bytes: 100,
        max_request_header_bytes: 2048,
        max_concurrent_streams: 2,
        ..Default::default()
    };
    let (stop, addr) = start(cfg);

    // content-length por encima del limite: 413 sin esperar al cuerpo.
    let mut c = Client::connect(addr, &[]);
    c.headers(1, "POST", "/api/echo", &[("content-length", "5000")], false);
    let (r, _) = c.reply(1, true);
    assert_eq!(r.status, 413);

    // Cuerpo que crece mas alla del limite sin content-length.
    c.headers(3, "POST", "/api/echo", &[], false);
    c.send(Frame::new(FRAME_DATA, FLAG_END_STREAM, 3, vec![b'a'; 500]));
    assert_eq!(c.reply(3, true).0.status, 413);

    // Lista de cabeceras que descomprimida supera el limite: 431, y la
    // conexion (y su HPACK) siguen sanas. La segunda copia viaja indexada.
    let big = "v".repeat(1500);
    c.headers(5, "GET", "/api/health", &[("x-big", &big), ("x-big", &big)], true);
    assert_eq!(c.reply(5, true).0.status, 431);
    c.headers(7, "GET", "/api/health", &[], true);
    assert_eq!(c.reply(7, true).0.status, 200);

    // MAX_CONCURRENT_STREAMS = 2: el tercero recibe REFUSED_STREAM.
    for id in [9, 11, 13] {
        c.headers(id, "GET", "/slow", &[], true);
    }
    let mut refused = Vec::new();
    let mut finished = 0;
    while finished + refused.len() < 3 {
        let f = c.frame().unwrap();
        if f.kind == FRAME_RST_STREAM {
            refused.push((f.stream_id, u32::from_be_bytes(f.payload[..4].try_into().unwrap())));
        } else if f.kind == FRAME_DATA && f.has(FLAG_END_STREAM) {
            finished += 1;
        }
    }
    assert_eq!(refused, vec![(13, ERROR_REFUSED_STREAM)]);
    // El HPACK del stream rechazado se decodifico: la tabla sigue en sintonia.
    c.headers(15, "GET", "/api/health", &[], true);
    assert_eq!(c.reply(15, true).0.status, 200);
    drop(c);

    // Rapid Reset (CVE-2023-44487): abrir y cancelar en bucle acaba en GOAWAY.
    // Con 2 streams casi todo se rechazaria (barato); se usa la config normal.
    let (stop_default, addr_default) = start(ServerConfig::default());
    let mut c = Client::connect(addr_default, &[]);
    let mut id = 1;
    for _ in 0..300 {
        c.headers(id, "GET", "/slow", &[], true);
        c.send(Frame::new(FRAME_RST_STREAM, 0, id, ERROR_CANCEL.to_be_bytes().to_vec()));
        id += 2;
    }
    let mut goaway = None;
    while let Some(f) = c.frame() {
        if f.kind == FRAME_GOAWAY {
            goaway = Some(u32::from_be_bytes(f.payload[4..8].try_into().unwrap()));
            break;
        }
    }
    assert_eq!(goaway, Some(ERROR_ENHANCE_YOUR_CALM));
    drop(c);
    stop_default.stop();

    // Un bloque comprimido por encima del limite no se puede decodificar a
    // medias (la tabla es compartida): termina la conexion.
    let mut c = Client::connect(addr, &[]);
    let huge = "v".repeat(4000);
    c.headers(1, "GET", "/api/health", &[("x-big", &huge)], true);
    let (_, other) = c.reply(1, true);
    let goaway = other.iter().find(|f| f.kind == FRAME_GOAWAY).expect("GOAWAY");
    assert_eq!(
        u32::from_be_bytes(goaway.payload[4..8].try_into().unwrap()),
        ERROR_ENHANCE_YOUR_CALM
    );
    drop(c);

    // Un stream par (reservado al servidor) es PROTOCOL_ERROR de conexion.
    let mut c = Client::connect(addr, &[]);
    c.headers(2, "GET", "/api/health", &[], true);
    let (_, other) = c.reply(2, true);
    let goaway = other.iter().find(|f| f.kind == FRAME_GOAWAY).expect("GOAWAY");
    assert_eq!(
        u32::from_be_bytes(goaway.payload[4..8].try_into().unwrap()),
        ERROR_PROTOCOL_ERROR
    );
    stop.stop();
}
