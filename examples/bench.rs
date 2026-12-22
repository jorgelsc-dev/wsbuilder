//! Generador de carga HTTP/1.1 minimo, sin dependencias.
//!
//! ```text
//! cargo run --release --example bench -- 127.0.0.1:8765 /api/health 32 5
//!                                        direccion      ruta       conexiones segundos
//! ```
//!
//! Cada conexion es un hilo que envia peticiones keep-alive en bucle y
//! cuenta respuestas 200. Al final imprime peticiones/s y latencias.

use std::io::{Read, Write};
use std::net::TcpStream;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::thread;
use std::time::{Duration, Instant};

fn read_response(s: &mut TcpStream, buf: &mut Vec<u8>) -> Option<u16> {
    buf.clear();
    let mut chunk = [0u8; 8192];
    loop {
        if let Some(end) = buf.windows(4).position(|w| w == b"\r\n\r\n") {
            let head = std::str::from_utf8(&buf[..end]).ok()?.to_ascii_lowercase();
            let status: u16 = head.split(' ').nth(1)?.parse().ok()?;
            let len: usize = head
                .lines()
                .find_map(|l| l.strip_prefix("content-length:"))
                .and_then(|v| v.trim().parse().ok())
                .unwrap_or(0);
            while buf.len() < end + 4 + len {
                let n = s.read(&mut chunk).ok()?;
                if n == 0 {
                    return None;
                }
                buf.extend_from_slice(&chunk[..n]);
            }
            return Some(status);
        }
        let n = s.read(&mut chunk).ok()?;
        if n == 0 {
            return None;
        }
        buf.extend_from_slice(&chunk[..n]);
    }
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let addr = args.first().cloned().unwrap_or_else(|| "127.0.0.1:8765".into());
    let path = args.get(1).cloned().unwrap_or_else(|| "/api/health".into());
    let conns: usize = args.get(2).and_then(|v| v.parse().ok()).unwrap_or(32);
    let secs: f64 = args.get(3).and_then(|v| v.parse().ok()).unwrap_or(5.0);

    let stop = Arc::new(AtomicBool::new(false));
    let request = format!("GET {path} HTTP/1.1\r\nHost: bench\r\n\r\n").into_bytes();
    let started = Instant::now();
    let workers: Vec<_> = (0..conns)
        .map(|_| {
            let stop = Arc::clone(&stop);
            let addr = addr.clone();
            let request = request.clone();
            thread::spawn(move || {
                let mut ok = 0u64;
                let mut errors = 0u64;
                let mut lat = Vec::with_capacity(100_000);
                let mut buf = Vec::with_capacity(8192);
                let mut conn: Option<TcpStream> = None;
                while !stop.load(Ordering::Relaxed) {
                    if conn.is_none() {
                        match TcpStream::connect(&addr) {
                            Ok(s) => {
                                let _ = s.set_nodelay(true);
                                let _ = s.set_read_timeout(Some(Duration::from_secs(5)));
                                conn = Some(s);
                            }
                            Err(_) => {
                                errors += 1;
                                thread::sleep(Duration::from_millis(10));
                                continue;
                            }
                        }
                    }
                    let s = conn.as_mut().unwrap();
                    let t0 = Instant::now();
                    if s.write_all(&request).is_err() {
                        conn = None;
                        errors += 1;
                        continue;
                    }
                    match read_response(s, &mut buf) {
                        Some(200) => {
                            ok += 1;
                            lat.push(t0.elapsed().as_micros() as u32);
                        }
                        Some(_) => errors += 1,
                        None => {
                            // El servidor cerro (limite keep-alive): reconecta.
                            conn = None;
                        }
                    }
                }
                (ok, errors, lat)
            })
        })
        .collect();
    thread::sleep(Duration::from_secs_f64(secs));
    stop.store(true, Ordering::Relaxed);
    let (mut ok, mut errors, mut lat) = (0u64, 0u64, Vec::new());
    for w in workers {
        let (o, e, l) = w.join().unwrap();
        ok += o;
        errors += e;
        lat.extend(l);
    }
    let elapsed = started.elapsed().as_secs_f64();
    lat.sort_unstable();
    let pct = |p: f64| -> f64 {
        if lat.is_empty() {
            0.0
        } else {
            lat[((lat.len() as f64 * p) as usize).min(lat.len() - 1)] as f64 / 1000.0
        }
    };
    println!(
        "{{\"addr\":\"{addr}\",\"path\":\"{path}\",\"connections\":{conns},\"seconds\":{elapsed:.2},\"ok\":{ok},\"errors\":{errors},\"rps\":{:.0},\"p50_ms\":{:.3},\"p99_ms\":{:.3},\"max_ms\":{:.3}}}",
        ok as f64 / elapsed,
        pct(0.50),
        pct(0.99),
        pct(1.0)
    );
}
