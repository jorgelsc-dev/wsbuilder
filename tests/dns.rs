//! DNS sobre sockets reales: respuestas locales, reenvio a un upstream
//! (con paquetes falsificados descartados), saturacion del pool y ataques.

use std::net::{SocketAddr, UdpSocket};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;
use std::thread;
use std::time::{Duration, Instant};

use wsbuilder::dns::{self, build_query, LocalDNSServer, Message, QTYPE_A, QTYPE_TXT, RCODE_FORMERR, RCODE_SERVFAIL};
use wsbuilder::{obj, Json};

/// Upstream de juguete: responde A 203.0.113.9 tras `delay`, precedido de
/// una respuesta con id equivocado (que el servidor debe ignorar).
fn fake_upstream(delay: Duration) -> (SocketAddr, Arc<AtomicUsize>) {
    let sock = UdpSocket::bind("127.0.0.1:0").unwrap();
    let addr = sock.local_addr().unwrap();
    let hits = Arc::new(AtomicUsize::new(0));
    let counter = Arc::clone(&hits);
    thread::spawn(move || {
        let mut buf = [0u8; 2048];
        while let Ok((n, from)) = sock.recv_from(&mut buf) {
            counter.fetch_add(1, Ordering::SeqCst);
            let query = buf[..n].to_vec();
            let sock = sock.try_clone().unwrap();
            thread::spawn(move || {
                thread::sleep(delay);
                let mut spoofed = query.clone();
                spoofed[0] ^= 0xFF;
                spoofed[2] |= 0x80;
                let _ = sock.send_to(&spoofed, from);
                let mut reply = query.clone();
                reply[2] |= 0x80;
                reply[3] = 0x80;
                reply[6..8].copy_from_slice(&1u16.to_be_bytes());
                reply.extend_from_slice(b"\xc0\x0c\x00\x01\x00\x01\x00\x00\x00\x1e\x00\x04");
                reply.extend_from_slice(&[203, 0, 113, 9]);
                let _ = sock.send_to(&reply, from);
            });
        }
    });
    (addr, hits)
}

fn client() -> UdpSocket {
    let sock = UdpSocket::bind("127.0.0.1:0").unwrap();
    sock.set_read_timeout(Some(Duration::from_secs(3))).unwrap();
    sock
}

fn recv(sock: &UdpSocket) -> Message {
    let mut buf = [0u8; 65535];
    let (n, _) = sock.recv_from(&mut buf).unwrap();
    Message::parse(&buf[..n]).unwrap()
}

#[test]
fn dns_over_real_sockets() {
    let (upstream, hits) = fake_upstream(Duration::from_millis(300));
    let server = LocalDNSServer::new("127.0.0.1", 0)
        .upstream(&upstream.to_string())
        .unwrap()
        .upstream_timeout(2.0)
        .max_pending_upstream(1)
        .records(&obj! {
            "api.dev.local" => "10.0.0.7",
            "a.test" => obj! { "TXT" => Json::Array("abcde".chars().map(|c| Json::from(c.to_string().repeat(250))).collect()) },
        })
        .unwrap();
    server.start().unwrap();
    let addr: SocketAddr = format!("127.0.0.1:{}", server.port()).parse().unwrap();

    // Respuesta local con el cliente propio.
    let local = dns::query(addr, "api.dev.local", QTYPE_A, Duration::from_secs(2)).unwrap();
    assert_eq!(local.answers[0].rdata, vec![10, 0, 0, 7]);

    // Una consulta lenta al upstream no bloquea las locales, y con el pool
    // lleno (max_pending_upstream=1) la segunda remota recibe SERVFAIL ya.
    let slow = client();
    slow.send_to(&build_query("remote.example", QTYPE_A, 0x1209, true).unwrap(), addr)
        .unwrap();
    thread::sleep(Duration::from_millis(50));
    let other = client();
    let started = Instant::now();
    other
        .send_to(&build_query("two.example", QTYPE_A, 0x120C, true).unwrap(), addr)
        .unwrap();
    let saturated = recv(&other);
    assert_eq!((saturated.header.id, saturated.rcode()), (0x120C, RCODE_SERVFAIL));
    other
        .send_to(&build_query("localhost", QTYPE_A, 0x120A, true).unwrap(), addr)
        .unwrap();
    let fast = recv(&other);
    assert_eq!(fast.header.id, 0x120A);
    assert!(
        started.elapsed() < Duration::from_millis(250),
        "{:?}",
        started.elapsed()
    );

    // La respuesta del upstream llega aunque antes hubo una falsificada.
    let forwarded = recv(&slow);
    assert_eq!(forwarded.header.id, 0x1209);
    assert_eq!(forwarded.answers[0].rdata, vec![203, 0, 113, 9]);
    assert_eq!(hits.load(Ordering::SeqCst), 1);
    while server.pending_upstream() > 0 {
        thread::sleep(Duration::from_millis(10));
    }

    // Ataque con 600 preguntas comprimidas: FORMERR y el servicio sigue.
    let query = build_query("a.test", QTYPE_TXT, 0x120D, false).unwrap();
    let mut attack = query.clone();
    for _ in 0..599 {
        attack.extend_from_slice(b"\xc0\x0c\x00\x10\x00\x01");
    }
    attack[4..6].copy_from_slice(&600u16.to_be_bytes());
    let sock = client();
    sock.send_to(&attack, addr).unwrap();
    assert_eq!(recv(&sock).rcode(), RCODE_FORMERR);
    sock.send_to(&query, addr).unwrap();
    let mut buf = [0u8; 65535];
    let (n, _) = sock.recv_from(&mut buf).unwrap();
    assert!(n <= 512);
    assert!(Message::parse(&buf[..n]).unwrap().truncated());

    // Basura y respuestas no reciben nada; el servidor sigue vivo.
    sock.send_to(b"\x00\x01garbage", addr).unwrap();
    let mut response = query.clone();
    response[2] |= 0x80;
    sock.send_to(&response, addr).unwrap();
    assert!(dns::query(addr, "localhost", QTYPE_A, Duration::from_secs(2)).is_ok());

    server.close();
    assert!(!server.is_running());
    assert!(dns::query(addr, "localhost", QTYPE_A, Duration::from_millis(200)).is_err());
}
