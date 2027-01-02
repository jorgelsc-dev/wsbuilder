# wsbuilder

[Español](README.md) · **English** · [Português](README.pt.md)

[![CI](https://github.com/jorgelsc-dev/wsbuilder/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/jorgelsc-dev/wsbuilder/actions/workflows/ci.yml)
[![crates.io](https://img.shields.io/crates/v/wsbuilder.svg)](https://crates.io/crates/wsbuilder)
[![docs.rs](https://img.shields.io/docsrs/wsbuilder)](https://docs.rs/wsbuilder)
[![MIT License](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)
[![MSRV 1.75](https://img.shields.io/badge/MSRV-1.75-orange.svg)](https://blog.rust-lang.org/2023/12/28/Rust-1.75.0.html)
[![OpenSSF Scorecard](https://api.scorecard.dev/projects/github.com/jorgelsc-dev/wsbuilder/badge)](https://scorecard.dev/viewer/?uri=github.com/jorgelsc-dev/wsbuilder)
[![Zero dependencies](https://img.shields.io/badge/dependencies-0-brightgreen.svg)](Cargo.toml)

<!--
Translation of README.md (Spanish), which is the reference version.
The `rust,ignore` blocks are fragments: they use `app` or other variables from
the "Quick start" and the `?` operator, so they do not compile on their own as
doctests. The `rust,no_run` block is compiled (src/lib.rs, ReadmeEnDoctests)
but not run, because it opens a socket.
-->

A small, modular web framework in **Rust** with **no dependencies at all**.
It uses no crates: JSON, cryptography, TLS 1.3, HTTP/1.1, HTTP/2, HTTP/3, the
WebSocket protocol, thread pools, the cache, security, the ORM and the language
models are written from scratch on top of the Rust standard library.

> **Status: 0.x.** The API may change between minor versions until 1.0;
> changes are listed in the
> [release notes](https://github.com/jorgelsc-dev/wsbuilder/releases).
> The cryptography is our own and has not been audited by third parties (see
> [SECURITY.md](SECURITY.md)).

The API reference on docs.rs, the code comments and the other project documents
are in Spanish.

## Installation

From crates.io:

```bash
cargo add wsbuilder
```

Or from the repository, in `Cargo.toml`:

```toml
[dependencies]
wsbuilder = { git = "https://github.com/jorgelsc-dev/wsbuilder" }
```

Requires Rust 1.75 or later. The crate has no Cargo features: every module is
always compiled, and none of them pulls in dependencies. Linux is the reference
platform (some modules use `mmap`, `sendfile` and `getifaddrs` from libc), and
the ORM needs `libsqlite3` installed on the system; it is loaded with `dlopen`
when the first database is opened.

## Performance

Measured on a 4-core machine, 32 keep-alive connections, `GET /api/health`:

| | wsbuilder |
| --- | --- |
| Requests per second | **~325,000** |
| p50 / p99 latency | **0.08 ms / 0.4 ms** |
| Idle memory | **~3.5 MB** |
| Startup | **~2 ms** |
| To deploy | **a single ~870 KB binary** |

## Quick start

```toml
# Cargo.toml
[dependencies]
wsbuilder = { git = "https://github.com/jorgelsc-dev/wsbuilder" }
```

```rust,no_run
use wsbuilder::{obj, App, Request, Response};

fn main() -> std::io::Result<()> {
    let mut app = App::new().cors("*");
    app.enable_metrics("my-app");
    app.enable_docs("/docs", "/docs.json", "My API", "");

    app.view("/", |_r: &Request| Response::html("<h1>wsbuilder</h1>"));
    app.api("/api/health", |_r: &Request| obj! { "ok" => true });
    app.api("/api/users/{id:int}", |r: &Request| obj! { "id" => r.param_int("id") });

    app.ws("/ws/", |ws, _r| {
        while let Ok(frame) = ws.recv_frame() {
            if frame.is_close() { break; }
            if frame.is_text() { let _ = ws.send_text(&frame.text()); }
        }
    });

    app.run("127.0.0.1:8765")
}
```

Open `http://127.0.0.1:8765/`, `/api/health`, `/docs` and `/api/metrics`.

## Bundled demo

```bash
cargo run --release -- --host 127.0.0.1 --port 8765
# or the compiled binary:
./target/release/wsbuilder --port 8765 --max-workers 128
```

Demo routes: `/`, `/monitor`, `/thread-demo`,
`/api/health`, `/api/metrics`, `/api/metrics/stream`, `/docs`, `/docs.json`
and `/ws/`. `wsbuilder --help` lists the server limits.

Examples:

```bash
cargo run --example hello                          # API, cache, security
cargo run --example chat                           # WebSocket chat with broadcast
cargo run --release --example bench -- 127.0.0.1:8765 /api/health 32 5   # load test
```

## Design

- **The app is frozen at startup.** The `App` becomes an immutable `Arc<App>`
  and each handler captures what it needs (`Arc<MemoryCache>`,
  `Arc<AppMetrics>`...). This way the compiler guarantees there are no data
  races.
- **A panic in a handler is a 500**; the thread and the server stay alive.
- **Our own linear-time regex** (`regex.rs`) for ACLs and proxy rules: no
  exponential backtracking, so a hostile pattern cannot block a thread (ReDoS).
- **Native in-memory cache** (`MemoryCache`): TTL, LRU, tags and `incr`.
- **`WsSender`** can be cloned and moved to other threads to broadcast messages
  (see `examples/chat.rs`).
- **Our own mDNS.** The protocol (probing, announcements, cache, conflicts,
  goodbyes) is written by hand. To share port 5353 with Avahi or other
  processes it uses `SO_REUSEPORT` through FFI to libc (the same one `std`
  already links).
- **RPC with `Cbor` values.** The payload is a `Cbor` enum (128-bit integers,
  bytes, tags...); `Json` converts with `.into()`. The client returns
  `Result<Cbor, CallError>`, with `CallError::Rpc(RpcError)` or
  `CallError::Transport(..)`. `https://` goes over HTTP/3 and `http://` over
  HTTP/1.1 keep-alive (`with_transport("http1")` forces it).

## Reverse proxy (ProxyI)

```rust,ignore
use std::sync::Arc;
use wsbuilder::proxy::{ProxyI, ProxyTarget};

let proxy = Arc::new(ProxyI::new("edge").default_balance("least_connections"));
proxy.vhost(&["api.example.local"]).name("api").location("/api").strip_prefix(true)
    .upstream("http://10.0.0.11:9000")
    .target(ProxyTarget::new("http://10.0.0.12:9000")?.weight(3))
    .build()?;
proxy.default_route().upstream("http://10.0.0.20:8000").build()?;

proxy.install(&mut app);                       // /__proxyi__ (dashboard), metrics and stream
let p = Arc::clone(&proxy);
app.fallback(move |r: &Request| p.dispatch(r)); // anything that is not one of the app's own routes
```

Rules by host (glob, contains, regex), path (exact, prefix with segment
boundary, contains, regex), methods and headers; 13 balancing strategies
(`round_robin`, `weighted_round_robin`, `least_connections`,
`least_response_time`, `ip_hash`, `consistent_hash`, `power_of_two_choices`,
`best`...); metrics per rule and target with mean, deviation and 95% CI.
It strips hop-by-hop headers, rebuilds `X-Forwarded-*`, rejects `..`
(encoded too), limits bodies and times (502/504) and relays SSE and bodies of
unknown length as streams. It reuses keep-alive connections to each upstream
(and retries once if the upstream closed an idle connection). The regular
expressions are our own (`src/regex.rs`) and run in linear time: no ReDoS.

In front of a wsbuilder upstream, 32 connections, 4 s (`examples/proxy.rs`):
**~50,000 requests/s**, p50 0.5 ms / p99 2.7 ms.

The dashboard and the metrics (including the app's `/api/metrics`) only answer
loopback and private networks by default; change this with `EndpointGuard`
(`Access::Any`, a CIDR list, a Bearer token or an `authorize` function). The
NDJSON streams accept `limit`, `follow=1` and `interval`, and are limited to 4
at a time.

## RPC with CBOR

```rust,ignore
use wsbuilder::cbor::Cbor;
use wsbuilder::{cbor_map, App, Request, RpcClient, RpcError};

let mut app = App::new();
app.rpc("/users.get", |_r: &Request, payload: Cbor| {
    let id = payload.get("id").and_then(Cbor::as_i64)
        .ok_or_else(|| RpcError::new("id is required").code("invalid_argument"))?;
    Ok(cbor_map! { "id" => id, "name" => "Ada", "avatar" => Cbor::bytes(vec![1, 2, 3]) })
});

// in another service:
let users = RpcClient::new("http://users.internal:8770")?;
let user = users.call("/users.get", cbor_map! { "id" => 7 })?;
```

If the client asks for JSON (`Accept`), the service answers in JSON: handy for
debugging with curl. Sequential calls over one keep-alive connection
(`examples/rpc.rs bench`): **~23,000 calls/s**.

## DNS and mDNS

```rust,ignore
use wsbuilder::{obj, LocalDNSServer};
use wsbuilder::mdns::{discover_mdns_services, LocalMDNSServer, ServiceOptions};

// Authoritative DNS for the development network, forwarding the rest.
let dns = LocalDNSServer::new("0.0.0.0", 5533)
    .records(&obj! {
        "api.dev.local" => "10.0.0.7",
        "*.preview.dev.local" => obj! { "A" => "10.0.0.8" },
        "dev.local" => obj! { "MX" => obj! { "preference" => 5, "exchange" => "mail.dev.local" } },
    })?
    .upstream("1.1.1.1")?;
dns.start()?;

// Publish the service on the LAN and discover others.
let mdns = LocalMDNSServer::new();
mdns.register_service("My API", 8080, &["192.168.1.20"], &ServiceOptions::new().property("path", "/api"))?;
for svc in discover_mdns_services("_http._tcp", 3.0, None, "v4")? {
    println!("{} -> {:?}:{}", svc.name, svc.addresses, svc.port);
}
```

- **DNS**: responses checked byte for byte (19 cases: A, AAAA, TXT, MX,
  SRV, CAA, SOA, ANY, wildcards, CNAME, numeric types, NOTIMP, FORMERR,
  EDNS). Upstreams run in a bounded pool (SERVFAIL when saturated) with
  validation of source, id and question; spoofed datagrams are discarded
  without losing the legitimate response.
- **mDNS**: tested against zeroconf in both directions (publish, discover and
  resolve); name conflicts are detected and the service is renamed to
  `name-2`.

UDP, one query in flight per thread, 8 client threads (`examples/dns.rs bench`):
**~82,000 queries/s**, p50 94 µs, p99 132 µs.

## HTTP/2

Enabled by default on the same port as HTTP/1.1: if the connection opens with
the RFC 9113 *preface* (h2c with prior knowledge) it is served over HTTP/2;
otherwise it stays on HTTP/1.1. Handlers do not change
(`r.version == "HTTP/2"`).

```bash
curl --http2-prior-knowledge http://127.0.0.1:8765/api/health
```

- Our own HPACK (static table, dynamic table, Huffman; RFC 7541 vectors).
- Real multiplexing: each stream goes to a per-connection handler pool and
  `Response::stream` bodies to a producer of their own, so the frame loop keeps
  serving PING, WINDOW_UPDATE and other streams.
- Flow control in both directions, trailers, split cookies, early 413/431
  and `MAX_CONCURRENT_STREAMS` (REFUSED_STREAM).
- Defenses: Rapid Reset (CVE-2023-44487), PING/SETTINGS/empty-frame floods,
  endless CONTINUATION (CVE-2024-27316) → GOAWAY `ENHANCE_YOUR_CALM`.
- A rejected stream still has its HPACK block decoded, so the dynamic table
  does not get out of sync.

h2c, `/api/health`, 4 cores (`examples/h2bench.rs`, our own client):

| 4 connections × 32 streams | 32 × 8 | 1 × 1 (p50 latency) |
| --- | --- | --- |
| **~229,000 req/s, p50 0.58 ms** | **~266,000 req/s** | **~19,700 req/s (46 µs)** |

## TLS 1.3 and PKI

No OpenSSL and no crates: TLS 1.3 (RFC 8446) and all the cryptography are
written on top of `std` (with AES-NI/PCLMULQDQ through `std::arch` when the CPU
has them). A single port serves HTTPS with HTTP/1.1, HTTP/2 (ALPN `h2`) and
WebSocket (`wss://`).

```rust,ignore
let mut app = App::new();
let tls = app.enable_tls()?;   // throwaway local CA + localhost/127.0.0.1 leaf
std::fs::write("ca.pem", tls.ca().unwrap().certificate_pem())?;
app.run("127.0.0.1:8443")?;    // https://
```

```bash
cargo run --release --example https
curl --cacert /tmp/wsbuilder-ca.pem --http2 https://localhost:8443/api/tls
```

- **Primitives**: SHA-256/384/512, HMAC, HKDF; AES-128/256-GCM and
  ChaCha20-Poly1305; X25519, Ed25519, P-256/P-384 (ECDSA RFC 6979 and ECDH,
  complete formulas, constant time); RSA PKCS#1 v1.5 and PSS.
- **X.509**: strict DER, PEM, chain issuance and verification, SAN,
  name constraints, RFC 6125 and the system root store.
- **TLS 1.3** server and client: HelloRetryRequest, mTLS, ALPN, SNI,
  KeyUpdate, `close_notify`. Interoperable with `openssl s_client`,
  `openssl s_server` and curl. Plain HTTP sent to the TLS port gets a readable
  400.
- **PKI** (`pki.rs`): `CertificateAuthority`,
  `TlsMaterial` and a static or rotating `CertificateManager`, with `provider`
  and `on_rotate` to store the material. The server asks for the configuration
  on every connection: a rotated certificate takes effect without a restart.
  The private key is never written to disk.
- **Client**: `HttpClient` (and therefore `RpcClient` and ProxyI targets)
  speaks `https://` with the system roots; `with_tls(...)` changes the roots,
  ALPN or client certificate.

4 cores, ECDSA P-256 certificate, X25519 (`openssl s_time` and `examples/h2bench.rs`):

| Handshakes/s (3 clients) | HTTP/2 over TLS, 4 × 32 | 1 × 1 (p50) |
| --- | --- | --- |
| **~1,410** | **~167,000 req/s** | **~14,700 req/s (60 µs)** |

## Post-quantum (ML-KEM and ML-DSA)

The TLS key exchange is **hybrid by default**, as in Chrome and Firefox:
`X25519MLKEM768` (X25519 + ML-KEM-768, FIPS 203). The secret resists a quantum
computer as long as either half holds; a peer without ML-KEM still connects
through X25519 without a HelloRetryRequest.

- `mlkem.rs`: our own ML-KEM-512/768/1024 on top of SHA-3/SHAKE (`sha3.rs`,
  FIPS 202), with constant-time implicit rejection. It passes the **240
  official NIST vectors** (ACVP: keygen, encaps, decaps, key validation).
- TLS groups: `X25519MLKEM768`, `SecP256r1MLKEM768`, `SecP384r1MLKEM1024`,
  `MLKEM768`, `MLKEM1024` and the classical ones. Policy `KeyExchange::{Hybrid,
  PostQuantum, Classical}` (`key_exchange` in `ManagerOptions`).
- `request.tls_info` reports `"key_exchange": "X25519MLKEM768"` and
  `"post_quantum": true`.
- Interoperable with **OpenSSL 3.5** (all 8 groups, as client and as server),
  **Go 1.24** (`X25519MLKEM768` by default) and curl/OpenSSL 3.0
  (falls back to X25519).

### ML-DSA certificates and signatures

**Signatures** can be post-quantum too: ML-DSA-44/65/87 (FIPS 204)
in X.509 certificates and in the TLS 1.3 `CertificateVerify`.

```rust,ignore
let mut app = App::new();
app.enable_tls_with(ManagerOptions {
    key_type: KeyType::parse("ml-dsa-65")?, // ML-DSA CA and leaf
    ip_addresses: vec!["127.0.0.1".parse()?],
    ..ManagerOptions::default()
})?;
```

```bash
cargo run --release --example https -- 127.0.0.1:8443 /tmp/pq-ca.pem ml-dsa-65
cargo run --release --example https -- get https://localhost:8443/api/tls /tmp/pq-ca.pem
# TLSv1.3 TLS_AES_128_GCM_SHA256 X25519MLKEM768 post_quantum=true signature=ML-DSA-65
```

- `mldsa.rs`: pure signing with context, *hedged* and deterministic, plus the
  internal and *external mu* interfaces. It passes the **480 official NIST
  vectors** (ACVP: keygen, sigGen, sigVer).
- X.509 according to RFC 9881: `id-ml-dsa-44/65/87` without parameters and a raw
  public key. PKCS#8 is written in the `seed` form, the same as OpenSSL 3.5;
  the `seed`, `expandedKey` and `both` forms can be read.
- TLS (draft-ietf-tls-mldsa): schemes `mldsa44` (0x0904), `mldsa65` (0x0905)
  and `mldsa87` (0x0906), both on the server and in mTLS. `tls_info` adds
  `"signature": "ML-DSA-65"` and `"post_quantum_signature": true`.
- `KeyType::MlDsa` in the PKI: with ML-DSA leaves, the local CA also signs
  with ML-DSA, so the chain is post-quantum end to end.
- Interoperable with **OpenSSL 3.5** in both directions and at all three levels:
  OpenSSL verifies our chains and signatures, and our client verifies an
  OpenSSL server with ML-DSA certificates.

### Hybrid encryption and ML-DSA tokens

For the application: seal data to a public key and sign tokens. The format is
stable, so anything sealed or signed with one version can be opened or verified
with later ones.

```rust,ignore
use wsbuilder::{pqc, tokens::TokenOptions};

// Seal a secret for whoever holds the private key (X25519 + ML-KEM-768).
let private = pqc::generate_kem_key("X25519-ML-KEM-768")?;
let blob = pqc::seal(&private.public_key(), b"secret", b"user:42")?;
assert_eq!(pqc::open_sealed(&private, &blob, b"user:42")?, b"secret");
std::env::set_var("APP_KEY", private.to_text()); // -----BEGIN WSBUILDER PQ PRIVATE KEY-----

// JWT-like tokens signed with ML-DSA-65.
let tokens = app.enable_pq_tokens(TokenOptions { issuer: Some("auth.internal".into()), ..Default::default() })?;
let token = tokens.issue(&obj! { "sub" => "ada" })?; // wspq1.<claims>.<signature>
app.api("/me", tokens.protect(|_r: &Request, claims: &Json| Response::json(claims)));
```

- `pqc.rs`:
  - `WSPQ` keys (bytes, base64 or PEM armor) that store only the seed.
  - X-Wing-style hybrid KEM (SHA3-256 over both secrets), HKDF-SHA256
    and ChaCha20-Poly1305 with `aad`.
  - ML-DSA `sign`/`verify` and `status()`.
- `tokens.rs`:
  - `sign_token`/`verify_token` with `exp`, `nbf`, `iss`, `aud` and `kid`, and
    key rotation.
  - `TokenAuthority` with `protect` (401 with `WWW-Authenticate`) and
    `protect_with` (403 if the extra check fails).
  - A service that only verifies stores nothing that could be used to issue
    tokens.

| Operation (1 core) | Time |
| --- | --- |
| ML-KEM-768 keygen / encaps / decaps | 62 / 67 / 78 µs |
| ML-DSA-44 keygen / sign / verify | 101 / 432 / 108 µs |
| ML-DSA-65 keygen / sign / verify | 194 / 689 / 177 µs |
| ML-DSA-87 keygen / sign / verify | 277 / 810 / 289 µs |
| X25519 | 84 µs |
| ECDSA P-256 sign / verify | 71 / 238 µs |
| `seal` / `open_sealed` 1 KB (X25519-ML-KEM-768) | 291 / 229 µs |
| token: issue / verify (ML-DSA-65) | 1.0 / 0.34 ms |

## HTTP/3 and QUIC

QUIC, QPACK and HTTP/3 written from scratch on top of our own TLS 1.3 (the same
`ServerHandshake`/`ClientHandshake`, message by message). The default key
exchange is the post-quantum hybrid X25519MLKEM768.

```rust,ignore
use wsbuilder::http3_server::{Http3Options, Http3Server};
use wsbuilder::http3_client::Http3Client;

let app = app.finalize(); // after calling app.enable_tls()
let h3 = Http3Server::bind(app.clone(), "0.0.0.0:8443", None, Http3Options::default())?;
h3.start()?;                       // UDP 8443
Server::bind(app, "0.0.0.0:8443", ServerConfig::default())?.spawn(); // TCP 8443 (h1/h2)
// TCP responses can advertise it with the Alt-Svc header: h3.alt_svc()

let client = Http3Client::new("localhost", 8443, TlsClientConfig::with_trust(trust));
let r = client.get("/api/info")?;  // one QUIC stream per request, reused connection
```

- `quic/`:
  - Long and short packets with header protection, Initial, Handshake and
    1-RTT keys (vectors from RFC 9001 appendix A).
  - Range-based ACKs, NewReno, PTO and the 3x anti-amplification limit.
  - Retry with an HMAC token (`require_address_validation`) and path validation.
  - Flow control per stream and per connection, and reassembly with a memory cap.
- `http3_server.rs`:
  - One thread owns the socket and the connections; handlers run in a pool
    of 32 and queue bytes.
  - Streaming responses have backpressure; a body that is too large gets
    a 413.
  - WebSocket over extended `CONNECT` (RFC 9220) with the same `app.ws(..)`
    handlers as over TCP.
- `http3_client.rs`: the client. It verifies the certificate and supports mTLS.
  It reconnects when streams run out or the connection goes idle, and cancels
  with `H3_REQUEST_CANCELLED` when the deadline expires.

Tested over real UDP: GET, 60 KB POST, streaming, 404, RPC and
WebSocket, always with X25519MLKEM768 negotiated. To try it by hand:
`cargo run --release --example http3` and `... --example http3 -- get URL CA.pem`.

## ORM (SQLite)

```rust,ignore
use wsbuilder::model;
use wsbuilder::orm::{Database, Field, Model};

model! {
    pub struct User("users") {
        id: Option<i64> = Field::integer().primary_key().auto_increment(),
        name: String = Field::text().not_null().index(),
        tags: Json = Field::json(),
    }
}

let db = Database::open("app.db")?;          // WAL, 10 MB cache, mmap, foreign_keys
User::create_table(&db)?;
let ada = User::create(&db, User { id: None, name: "Ada".into(), tags: arr!["admin"] })?;
let adults = User::objects(&db).filter("name__istartswith", "a").order_by(&["-id"]).paginate(1, 20).all()?;
db.transaction(|db| { /* ... */ Ok::<_, DbError>(()) })?;  // nestable with SAVEPOINT
```

- **SQLite loaded with `dlopen`.** It uses the system `libsqlite3` without
  linking it at build time: the binary starts even if the library is missing,
  and only the ORM returns the error. `WSBUILDER_SQLITE_LIB` selects another
  path.
- **Operators in the field name** (`name__icontains`):
  - `eq`, `ne`, `gt`, `gte`, `lt`, `lte`, `like`, `ilike`, `in`, `not_in`
    and `isnull`.
  - `contains`, `startswith` and `endswith`, with their `i` variants. In these,
    `%` and `_` are literal.
  - `update` and `delete` on a `QuerySet` with `limit` only touch the selected
    rows.
- **Replicas and optimizations:** `using("replica")` spreads reads across
  `mode=ro` connections. `Database::open_optimized` adds replicas and
  performance PRAGMAs in one call.

## Basic AI

```rust,ignore
use wsbuilder::ia::{FitOptions, NeuralNetwork, describe_data, HashingTextVectorizer};

let mut net = NeuralNetwork::new(Some(7), 0.3, "mse", "regression", 0.5)?;  // same seed = same weights
net.add_dense(8, Some(3), "tanh")?;
net.add_dense(1, None, "linear")?;
let history = net.fit(&x, &y, &FitOptions { epochs: 500, batch_size: Some(16), ..FitOptions::default() })?;
let report = net.predict_with_metrics(&x[0], None, None, 0.95)?;  // prediction, deviation, uncertainty
net.save("net.ndjson", "F64", None)?;                             // wsbuilder's NDJSON format
let stats = describe_data(&values, 0.95)?;                       // mean, variance, expanded uncertainty
let features = HashingTextVectorizer::default().transform("Hello world")?;
```

- **Bit-for-bit reproducible results.** Weights are initialized with an MT19937
  Mersenne Twister (`pyrandom.rs`), sums are compensated (Neumaier and `fsum`)
  and the inverse normal is the AS241 algorithm. A network with `seed=7` always
  ends up with the same weights, the same loss history and the same `.ndjson`
  file byte for byte (`tests/ia.rs` checks this against the reference data in
  `tests/data/ia`).
- **NDJSON models** (`ndjson_model.rs`): F64/F32/F16/BF16/I32/I64 in JSON or
  base64, and the ggml blocks `Q8_0`, `Q4_0`…`Q6_K` and `IQ1` to `IQ4` with their dequantization
  (`weights.rs`). The reader indexes the file and reads each tensor (or a
  single row) on demand.
- **Text, audio and linear regression:** `ByteTokenizer`,
  `HashingTextVectorizer` (our own BLAKE2b, NFC and `casefold` with the Unicode
  15.1 tables), PCM WAV reading and `audio_features`, and `Predictor` (least
  squares with pivoted QR).
- **Background training** with `submit_training_task` on the `TaskManager`;
  cancelling the task stops the training.

## Tokenizers, weights and native language model

```rust,ignore
use wsbuilder::bpe::{BPETokenizer, BpeOverrides, ChatOptions};
use wsbuilder::ia_lm::{ByteLanguageModel, GenerateOptions, LmFitOptions};
use wsbuilder::weights::open_weights;

let tok = BPETokenizer::from_pretrained_dir("Qwen3-0.6B", &BpeOverrides::default())?;  // tokenizer.json + config
let ids = tok.encode_chat(&messages, &ChatOptions::default())?;   // Qwen3 template without turn injection
let weights = open_weights("model.gguf")?;                          // GGUF v2/v3, safetensors and shards through mmap
let mut lm = ByteLanguageModel::new(24, 12, &[96], Some(7))?;      // our own byte model
lm.fit(&["hello world"], &LmFitOptions::default())?;
let text = lm.generate("hello", &GenerateOptions { seed: Some(1), ..GenerateOptions::default() })?;
```

- **Byte-level BPE** (`bpe.rs`): GPT-2, Qwen2/Qwen3, Llama 3, Tekken and Seed.
  The split regexes (`\p{L}`, `\p{N}`, lookahead) are hand-written parsers that
  follow the regex's backtracking; added tokens with
  `lstrip`/`rstrip`/`single_word`, NFC/NFKC... normalizers, reading of
  `tokenizer.json`, `tokenizer_config.json` and GGUF metadata, `to_json`,
  a streaming decoder and the Qwen3 chat template.
- **SentencePiece** (`spm.rs`): GGUF `llama` vocabularies (Llama 2,
  Mistral, Gemma, Phi-3) with llama.cpp's merge order and `<0xXX>` tokens.
- **Weight readers** (`weights.rs`): safetensors (including indexed shards) and
  GGUF v2/v3 through `mmap` (libc), with limits against hostile files and
  dequantization of the ggml blocks.
- **`ByteLanguageModel`** (`ia_lm.rs`): our own byte language model
  (embeddings, `tanh` layers, 258-token softmax), training,
  sampling with `temperature`/`top_k`/`top_p`/`repeat_penalty`/`stop`,
  `NativeBackend` and training in a task with progress in its metadata.
- **Checked against reference data** (`tests/data`): the same tokenizations
  (hundreds of random Unicode texts, errors included), the same weights after
  training, the same generated text with the same seed and the same NDJSON files
  byte for byte (`tests/bpe.rs`, `tests/spm.rs`, `tests/weights.rs`,
  `tests/ia_lm.rs`).

## Language models (LLM)

```rust,ignore
use wsbuilder::graph::{GraphChatOptions, GraphModel, GraphModelOptions};
use wsbuilder::ia_lm::GenerateOptions;
use wsbuilder::llm::{install_llm, LanguageModel, LlmRoutes, LoadOptions, ModelStore};
use wsbuilder::models;

let model = GraphModel::load("qwen3-0.6b-q8_0.gguf", &GraphModelOptions::default())?;  // GGUF through mmap
let options = GenerateOptions { max_tokens: Some(64), temperature: Some(0.0), ..Default::default() };
let reply = model.chat(&"hello".into(), &GraphChatOptions::default(), None, &options)?;

let m = models::import_gguf("qwen3.gguf", None)?;
m.save("/models/qwen3")?;                     // qwen3.json, qwen3.ndjson, qwen3.tokenizer.json

let store = ModelStore::new(None)?;          // $WSBUILDER_MODELS or ~/.cache/wsbuilder/models
let record = store.import_file("qwen3.gguf", None, None, false, true, Some("gguf"))?;
let bot = store.load(&record.id, &LoadOptions::default())?;
install_llm(&mut app, Some(store.into()), LlmRoutes::default())?;  // /api/llm/* and /v1/chat/completions
```

A Qwen3, Qwen3-Coder or Seed-OSS model, or any OpenAI server, can ask for a tool to be called:

```rust,ignore
let tools = [Json::parse(r#"{"type": "function", "function": {"name": "weather",
    "description": "Today's weather in a city.", "parameters": {"type": "object",
    "properties": {"city": {"type": "string"}}, "required": ["city"]}}}"#)?];
let mut messages = vec![obj!("role" => "user", "content" => "What is the weather like in Havana?")];
let reply = bot.chat_tools(&Json::Array(messages.clone()), &tools, &options)?;
messages.push(reply.message());
for call in &reply.tool_calls {  // name, arguments (Json), id
    let result = run(&call.name, &call.arguments);  // your code: check the arguments
    messages.push(obj!("role" => "tool", "tool_call_id" => call.id.as_str(), "content" => result));
}
let reply = bot.chat_tools(&Json::Array(messages), &tools, &options)?;
```

- **Graph engine** (`graph.rs`): wsbuilder's `model.json` is compiled to a list
  of operations (RMSNorm/LayerNorm, fused linears, normal/NeoX/YaRN/Llama 3
  RoPE, GQA attention with sliding window and *softcapping*, SwiGLU/GeGLU, MoE
  with shared experts), with a KV cache reusable across calls, batched
  *prefill* and the chat templates of Qwen, Llama 3, Gemma, Phi-3, DeepSeek, Seed-OSS
  and Mistral (v1/v3/v7/Tekken).
- **Algebra** (`accel.rs`): F32/F16/BF16 matrices and ggml blocks
  (`Q4_0`…`Q8_0`, `Q2_K`…`Q6_K` and `IQ1` to `IQ4`) without dequantizing, multiplied by rows in a
  thread pool with a fixed summation order: the result is the same with any
  number of threads and on any CPU. There are kernels for x86-64 (AVX-512 VNNI,
  AVX-VNNI, AVX2 and SSE4.1), for 64-bit ARM (`i8mm`, `dotprod` and NEON) and one in plain Rust for
  the rest; `examples/accel_bench.rs` compares them on your machine without any
  model. There are no modes to choose: quantized matrices are always multiplied in
  int8, with more bits where the input has outliers, the others in `f32`, and the KV
  cache is kept in `f16`. `examples/llm_bench.rs` measures the speed with a model, and
  `examples/llm_check.rs` how far it is from the `reference` kernel, which does the
  exact arithmetic and is only meant for checking. One thread per physical core is used
  by default, leaving out the small ones if there are two sizes; `AccelOptions::threads` asks for another number.
- **Several conversations** (`graph.rs`): a `GraphModel` remembers the latest ones, so
  each turn only reads what is new, and those writing at the same time from several
  threads are computed in one batch. The text is the same as on their own. What is
  remembered takes at most as much as one conversation of `max_context` tokens and is
  released by `close`.
- **Long prompts and heat** (`graph.rs`): `GraphStream::read_prompt` follows the
  reading of the prompt and can cancel it; `GraphModel::save_cache` and
  `load_cache` keep what was already read in a file. While writing, tokens that
  repeat parts of the text are checked in batches, without changing the result
  (`GraphModelOptions::lookup`), and `GraphModelOptions::duty` adds pauses so
  that the machine heats up less.
- **Draft model** (`graph.rs`, `llm.rs`): a small model writes ahead and the large one
  checks several tokens in one batch; the text is the same. Time is measured while
  writing, and the draft steps aside when it does not pay off. `ModelStore::load` sets
  it by itself if another stored model has the same architecture and vocabulary and a
  quarter of the size or less; by hand, use `GraphModel::set_draft`. With Qwen3 8B and
  0.6B (`Q4_K_M`, 4 cores with AVX-512) code comes out up to 1.7 times faster and prose
  1.1 to 1.2; with 4B, code 1.2 to 1.4 and prose about the same. It also takes the memory of the small one.
  `examples/llm_bench.rs` measures it on your machine.
- **Tools** (`tools.rs`, `llm.rs`): `LanguageModel::chat_tools` and
  `stream_chat_tools` give the model functions described as in the OpenAI API and
  return the calls it asks for separately, with arguments of the type its schema
  says. The library never runs anything. With a GGUF, Qwen3, Qwen3-Coder and Seed-OSS for now; the other
  templates answer with an error. The `/v1/chat/completions` and `/api/llm/chat`
  routes accept `tools`, with `tool_choice` `auto` or `none`.
- **GGUF** (`graph_convert.rs`): a `.gguf` runs as is, memory-mapped and
  preloaded into the page cache, or is converted to the graph format
  (F32/F16/BF16, quantized ones byte for byte).
- **Store and serving** (`llm.rs`): `ModelStore` (manifests, SHA-256, import,
  download, convert, export, verify), resumable HTTPS downloads that do not pass
  the token to another host, `LanguageModel` over the native backend, the graph
  backend or any OpenAI server, and HTTP routes with NDJSON and SSE streaming
  compatible with OpenAI clients.
- **Tests:** `tests/accel.rs` compares the kernels with reference results bit
  for bit; `tests/graph.rs` runs a tiny model in batches and step by step;
  `tests/llm.rs` covers the store, downloads (redirects, resuming,
  checksums), the backends and the HTTP routes.

## Modules

| Area | Modules | What it includes |
| --- | --- | --- |
| App and routes | `app.rs`, `router.rs` | `{id:int}` and `{x:path}` routes, 405/404/308, OPTIONS, CORS, docs |
| HTTP/1.x | `http.rs`, `http1.rs` | keep-alive, pipelining, chunked + trailers, 100-continue, HTTP/1.0 and 0.9 |
| Server | `server.rs` | limits, 503 on saturation, linger-close, SIGTERM |
| Per-view workers | `workers.rs` | least loaded, 503/504, affinity with an HMAC cookie |
| WebSocket | `ws.rs` | RFC 6455, fragments, ping/pong, keepalive, origin |
| Security | `security.rs` | CIDR, ACL, rate limit, blocks, `X-Forwarded-For` |
| Metrics | `metrics.rs`, `access.rs` | JSON and NDJSON, stream cap |
| Cache | `cache.rs` | TTL, LRU, tags, `incr`, view cache |
| Tasks | `tasks.rs` | states, cancellation, groups, periodic tasks |
| Logs | `logs.rs` | NDJSON + console |
| Demo CLI | `main.rs` | demo server with metrics and docs |
| RPC + CBOR | `rpc.rs`, `cbor.rs`, `client.rs` | RFC 8949 (appendix A vectors), CBOR/JSON negotiation, pooled HTTP/1.1 client |
| DNS / mDNS | `dns.rs`, `mdns.rs` | 90 types, wildcards, CNAME, EDNS/TC, upstreams; our own mDNS/DNS-SD |
| Reverse proxy | `proxy.rs`, `access.rs`, `regex.rs` | rules, 13 balancing strategies, 95% CI metrics, dashboard, streaming, guard |
| HTTP/2 + HPACK | `http2.rs`, `hpack.rs` | h2c and h2 over TLS (ALPN), multiplexing, flow control, trailers, CVE defenses |
| TLS 1.3, PKI | `tls.rs`, `pki.rs`, `x509.rs`, `asn1.rs`, `ec.rs`, `rsa.rs`, `aead.rs`, `hash.rs`, `bignum.rs` | server and client, mTLS, HRR, rotation without restart; our own crypto with AES-NI |
| Post-quantum | `mlkem.rs`, `mldsa.rs`, `pqc.rs`, `tokens.rs`, `sha3.rs` | ML-KEM and ML-DSA (NIST vectors), hybrid TLS by default, ML-DSA certificates and TLS signatures, `seal`/`open_sealed` and ML-DSA tokens |
| HTTP/3 + QUIC | `quic/`, `qpack.rs`, `http3.rs`, `http3_server.rs`, `http3_client.rs` | RFC 9001/9204 vectors, Retry, loss and PTO, RFC 9220 WebSocket, client |
| SQLite ORM | `orm.rs`, `sqlite.rs` | models with `model!`, `QuerySet`, nested transactions, `mode=ro` replicas |
| Basic AI | `ia.rs`, `predicts.rs`, `ia_text.rs`, `ia_audio.rs`, `ndjson_model.rs`, `pyrandom.rs`, `unicode.rs`, `blake2.rs` | dense networks, statistics with uncertainty, `Predictor`, text and audio features, NDJSON models; bit-for-bit reproducible results |
| Tokenizers and weights | `bpe.rs`, `spm.rs`, `weights.rs`, `ia_lm.rs` | BPE (GPT-2/Qwen/Llama 3/Tekken/Seed) and SentencePiece, safetensors/GGUF through mmap, byte language model |
| LLM | `llm.rs`, `tools.rs`, `graph.rs`, `accel.rs`, `graph_convert.rs`, `models.rs` | Qwen2/3 (+MoE), Llama, Mistral, Gemma 1-3, Phi-3, DeepSeek-R1, Mixtral, Seed-OSS; GGUF as is or converted; store, downloads, OpenAI-compatible API |

## Development

```bash
cargo test                 # 188 unit tests + 84 integration tests (real TCP/UDP/QUIC/multicast/TLS, NIST vectors)
cargo clippy --all-targets # no warnings
cargo build --release      # optimized binary (LTO) in target/release/wsbuilder
```

100% static binary for any x86_64 Linux:

```bash
rustup target add x86_64-unknown-linux-musl
cargo build --release --target x86_64-unknown-linux-musl
```

Example systemd service:

```ini
[Unit]
Description=wsbuilder
After=network.target

[Service]
ExecStart=/usr/local/bin/wsbuilder --host 0.0.0.0 --port 8765
Restart=on-failure
DynamicUser=yes

[Install]
WantedBy=multi-user.target
```

On `SIGTERM` (`systemctl stop`) the server stops accepting connections, waits
for the ones in progress (`graceful_shutdown_timeout`) and exits.

## Project

- [Releases](https://github.com/jorgelsc-dev/wsbuilder/releases) and [CHANGELOG.md](CHANGELOG.md): changes in each version.
- [CONTRIBUTING.md](CONTRIBUTING.md): how to build, test and propose changes.
- [SECURITY.md](SECURITY.md): supported versions and how to report a vulnerability.
- [CODE_OF_CONDUCT.md](CODE_OF_CONDUCT.md): code of conduct.
- Questions and ideas: [Discussions](https://github.com/jorgelsc-dev/wsbuilder/discussions).

## License

MIT. See [LICENSE](LICENSE).
