//! Carga HTTP/2 (h2c o sobre TLS) sin herramientas externas:
//!
//! ```text
//! cargo run --release --example h2bench -- serve 127.0.0.1:8766 [tls]
//! cargo run --release --example h2bench -- 127.0.0.1:8766 /api/health 5 8 32
//!                                          addr          ruta   seg conexiones streams-en-vuelo
//! cargo run --release --example h2bench -- https://127.0.0.1:8443 /api/health 5 8 32
//! ```
//!
//! Con `https://` negocia `h2` por ALPN sin verificar el certificado (es una
//! herramienta de carga, no un cliente).
//!
//! Cada conexion mantiene N streams abiertos a la vez (multiplexado real) y
//! cuenta respuestas completas; al final imprime req/s y latencias.

use std::io::{Read, Write};
use std::net::{SocketAddr, TcpStream};
use std::sync::Arc;
use std::time::{Duration, Instant};

use wsbuilder::hpack::{Decoder, Encoder};
use wsbuilder::http2::*;
use wsbuilder::tls::TlsClientConfig;
use wsbuilder::{obj, App, Request};

fn serve(addr: &str, tls: bool) -> std::io::Result<()> {
    let mut app = App::new();
    app.api("/api/health", |_r: &Request| obj! { "ok" => true });
    if tls {
        app.enable_tls().map_err(std::io::Error::other)?;
    }
    println!("h2 en {}://{addr}/api/health", if tls { "https" } else { "http" });
    app.run(addr)
}

trait Duplex: Read + Write + Send {}
impl<T: Read + Write + Send> Duplex for T {}

fn open(addr: SocketAddr, tls: bool) -> std::io::Result<Box<dyn Duplex>> {
    let sock = TcpStream::connect(addr)?;
    sock.set_nodelay(true)?;
    if !tls {
        return Ok(Box::new(sock));
    }
    let config = TlsClientConfig {
        insecure_skip_verify: true,
        ..TlsClientConfig::default()
    }
    .alpn(&["h2"]);
    Ok(Box::new(wsbuilder::tls::connect(sock, &addr.ip().to_string(), config)?))
}

struct Stats {
    done: u64,
    errors: u64,
    latencies: Vec<Duration>,
}

fn worker(addr: SocketAddr, tls: bool, path: String, depth: u32, until: Instant) -> std::io::Result<Stats> {
    let mut sock = open(addr, tls)?;
    let mut out = CONNECTION_PREFACE.to_vec();
    out.extend(
        Frame::new(
            FRAME_SETTINGS,
            0,
            0,
            encode_settings(&[(SETTINGS_INITIAL_WINDOW_SIZE, 1 << 30)]),
        )
        .serialize(),
    );
    out.extend(Frame::new(FRAME_WINDOW_UPDATE, 0, 0, (1u32 << 30).to_be_bytes().to_vec()).serialize());
    sock.write_all(&out)?;

    let mut enc = Encoder::new(4096);
    let mut dec = Decoder::new(4096);
    let mut stats = Stats {
        done: 0,
        errors: 0,
        latencies: Vec::new(),
    };
    let mut started: std::collections::HashMap<u32, Instant> = std::collections::HashMap::new();
    let mut next_id = 1u32;
    let mut received_body = 0u64;
    let mut buf = Vec::with_capacity(1 << 16);
    let mut chunk = vec![0u8; 1 << 16];

    let mut open = |enc: &mut Encoder, started: &mut std::collections::HashMap<u32, Instant>, out: &mut Vec<u8>| {
        let block = enc.encode(&[
            (":method", "GET"),
            (":scheme", "http"),
            (":authority", "bench"),
            (":path", path.as_str()),
        ]);
        out.extend(Frame::new(FRAME_HEADERS, FLAG_END_HEADERS | FLAG_END_STREAM, next_id, block).serialize());
        started.insert(next_id, Instant::now());
        next_id += 2;
    };
    let mut out = Vec::new();
    for _ in 0..depth {
        open(&mut enc, &mut started, &mut out);
    }
    sock.write_all(&out)?;

    while !started.is_empty() {
        let n = sock.read(&mut chunk)?;
        if n == 0 {
            break;
        }
        buf.extend_from_slice(&chunk[..n]);
        let mut pos = 0;
        let mut out = Vec::new();
        while let Some((len, kind, flags, id)) = parse_frame_header(&buf[pos..]) {
            if buf.len() - pos < 9 + len {
                break;
            }
            let payload = &buf[pos + 9..pos + 9 + len];
            pos += 9 + len;
            match kind {
                FRAME_SETTINGS if flags & FLAG_ACK == 0 => {
                    out.extend(Frame::new(FRAME_SETTINGS, FLAG_ACK, 0, Vec::new()).serialize());
                }
                FRAME_HEADERS => {
                    let headers = dec
                        .decode(payload, None)
                        .map_err(|e| std::io::Error::other(format!("{e:?}")))?;
                    if headers.first().map(|(_, v)| v.as_str()) != Some("200") {
                        stats.errors += 1;
                    }
                }
                FRAME_DATA => received_body += len as u64,
                FRAME_RST_STREAM => {
                    stats.errors += 1;
                    started.remove(&id);
                }
                FRAME_GOAWAY => return Ok(stats),
                _ => {}
            }
            if (kind == FRAME_DATA || kind == FRAME_HEADERS) && flags & FLAG_END_STREAM != 0 {
                if let Some(t0) = started.remove(&id) {
                    stats.latencies.push(t0.elapsed());
                    stats.done += 1;
                }
                if Instant::now() < until {
                    open(&mut enc, &mut started, &mut out);
                }
            }
        }
        buf.drain(..pos);
        if received_body > (1 << 29) {
            out.extend(
                Frame::new(FRAME_WINDOW_UPDATE, 0, 0, (received_body as u32).to_be_bytes().to_vec()).serialize(),
            );
            received_body = 0;
        }
        if !out.is_empty() {
            sock.write_all(&out)?;
        }
    }
    Ok(stats)
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.first().map(String::as_str) == Some("serve") {
        let addr = args.get(1).map(String::as_str).unwrap_or("127.0.0.1:8766");
        serve(addr, args.get(2).map(String::as_str) == Some("tls")).unwrap();
        return;
    }
    let target = args.first().map(String::as_str).unwrap_or("127.0.0.1:8766");
    let tls = target.starts_with("https://");
    let addr: SocketAddr = target.trim_start_matches("https://").parse().unwrap();
    let path = args.get(1).cloned().unwrap_or_else(|| "/api/health".into());
    let secs: u64 = args.get(2).and_then(|s| s.parse().ok()).unwrap_or(5);
    let conns: usize = args.get(3).and_then(|s| s.parse().ok()).unwrap_or(8);
    let depth: u32 = args.get(4).and_then(|s| s.parse().ok()).unwrap_or(32);

    let until = Instant::now() + Duration::from_secs(secs);
    let t0 = Instant::now();
    let path = Arc::new(path);
    let handles: Vec<_> = (0..conns)
        .map(|_| {
            let p = String::clone(&path);
            std::thread::spawn(move || worker(addr, tls, p, depth, until))
        })
        .collect();
    let mut total = Stats {
        done: 0,
        errors: 0,
        latencies: Vec::new(),
    };
    for h in handles {
        match h.join().unwrap() {
            Ok(s) => {
                total.done += s.done;
                total.errors += s.errors;
                total.latencies.extend(s.latencies);
            }
            Err(e) => eprintln!("conexion: {e}"),
        }
    }
    let elapsed = t0.elapsed().as_secs_f64();
    total.latencies.sort();
    let pct = |p: f64| {
        total
            .latencies
            .get(((total.latencies.len() as f64 * p) as usize).min(total.latencies.len().saturating_sub(1)))
            .copied()
            .unwrap_or_default()
    };
    println!(
        "{} respuestas en {:.2}s -> {:.0} req/s | errores {} | p50 {:?} p99 {:?} ({} conexiones x {} streams)",
        total.done,
        elapsed,
        total.done as f64 / elapsed,
        total.errors,
        pct(0.50),
        pct(0.99),
        conns,
        depth
    );
}
