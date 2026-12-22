//! Servidor DNS local de ejemplo.
//!
//! ```text
//! cargo run --release --example dns -- 127.0.0.1:5533 [upstream ...]
//! dig @127.0.0.1 -p 5533 api.dev.local
//! cargo run --release --example dns -- bench 127.0.0.1:5533 [segundos] [hilos]
//! ```

use wsbuilder::dns::LocalDNSServer;
use wsbuilder::{obj, Json};

fn bench(addr: &str, seconds: f64, threads: usize) {
    use std::net::UdpSocket;
    use std::time::{Duration, Instant};
    let deadline = Instant::now() + Duration::from_secs_f64(seconds);
    let workers: Vec<_> = (0..threads)
        .map(|i| {
            let addr = addr.to_string();
            std::thread::spawn(move || {
                let sock = UdpSocket::bind("127.0.0.1:0").unwrap();
                sock.connect(&addr).unwrap();
                sock.set_read_timeout(Some(Duration::from_millis(500))).unwrap();
                let mut buf = [0u8; 2048];
                let (mut ok, mut lost, mut latencies) = (0u64, 0u64, Vec::new());
                let mut txid = (i as u16) << 12;
                while Instant::now() < deadline {
                    txid = txid.wrapping_add(1);
                    let q = wsbuilder::dns::build_query("example.local", 1, txid, true).unwrap();
                    let t = Instant::now();
                    sock.send(&q).unwrap();
                    match sock.recv(&mut buf) {
                        Ok(n) if n >= 2 && buf[..2] == txid.to_be_bytes() => {
                            ok += 1;
                            latencies.push(t.elapsed().as_micros() as u64);
                        }
                        _ => lost += 1,
                    }
                }
                (ok, lost, latencies)
            })
        })
        .collect();
    let (mut ok, mut lost, mut all) = (0, 0, Vec::new());
    for w in workers {
        let (o, l, lat) = w.join().unwrap();
        ok += o;
        lost += l;
        all.extend(lat);
    }
    all.sort_unstable();
    let pct = |p: f64| {
        all.get(((all.len() as f64 * p) as usize).min(all.len().saturating_sub(1)))
            .copied()
            .unwrap_or(0)
    };
    println!(
        "{:.0} qps  ok={ok} perdidas={lost}  p50={}us p99={}us",
        ok as f64 / seconds,
        pct(0.5),
        pct(0.99)
    );
}

fn main() {
    let mut args = std::env::args().skip(1);
    let addr = args.next().unwrap_or_else(|| "127.0.0.1:5533".into());
    if addr == "bench" {
        let target = args.next().unwrap_or_else(|| "127.0.0.1:5533".into());
        let seconds = args.next().and_then(|s| s.parse().ok()).unwrap_or(3.0);
        let threads = args.next().and_then(|s| s.parse().ok()).unwrap_or(8);
        return bench(&target, seconds, threads);
    }
    let (host, port) = addr.rsplit_once(':').expect("addr = host:port");
    let mut server = LocalDNSServer::new(host, port.parse().expect("port"))
        .ttl(120)
        .records(&obj! {
            "example.local" => obj! {
                "A" => "10.10.0.10",
                "AAAA" => "fd00::10",
                "TXT" => Json::Array(vec![Json::from("hello"), Json::from("world")]),
                "MX" => obj! { "preference" => 5, "exchange" => "mail.example.local" },
                "SRV" => obj! { "priority" => 1, "weight" => 10, "port" => 8080, "target" => "svc.example.local" },
                "CAA" => obj! { "flags" => 0, "tag" => "issue", "value" => "letsencrypt.org" },
                "SOA" => obj! { "mname" => "ns1.example.local", "rname" => "hostmaster.example.local", "serial" => 7 },
            },
            "*.dev.local" => obj! { "A" => "127.0.0.2" },
            "api.dev.local" => obj! { "CNAME" => "target.dev.local" },
            "target.dev.local" => "10.20.30.40",
            "bin.local" => obj! { "type" => "TYPE65280", "hex" => "a1b2c3d4" },
        })
        .expect("records");
    for upstream in args {
        server = server.upstream(&upstream).expect("upstream");
    }
    server.start().expect("bind");
    eprintln!(
        "DNS en {}:{} ({} registros, upstream: {})",
        server.host(),
        server.port(),
        server.list_records().len(),
        server.falls_back_to_upstream()
    );
    loop {
        std::thread::park();
    }
}
