# wsbuilder

**Español** · [English](README.en.md) · [Português](README.pt.md)

[![CI](https://github.com/jorgelsc-dev/wsbuilder/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/jorgelsc-dev/wsbuilder/actions/workflows/ci.yml)
[![crates.io](https://img.shields.io/crates/v/wsbuilder.svg)](https://crates.io/crates/wsbuilder)
[![docs.rs](https://img.shields.io/docsrs/wsbuilder)](https://docs.rs/wsbuilder)
[![Licencia MIT](https://img.shields.io/badge/licencia-MIT-blue.svg)](LICENSE)
[![MSRV 1.75](https://img.shields.io/badge/MSRV-1.75-orange.svg)](https://blog.rust-lang.org/2023/12/28/Rust-1.75.0.html)
[![OpenSSF Scorecard](https://api.scorecard.dev/projects/github.com/jorgelsc-dev/wsbuilder/badge)](https://scorecard.dev/viewer/?uri=github.com/jorgelsc-dev/wsbuilder)
[![Zero dependencies](https://img.shields.io/badge/dependencies-0-brightgreen.svg)](Cargo.toml)

<!--
Los bloques `rust,ignore` son fragmentos: usan `app` u otras variables del
"Inicio rápido" y el operador `?`, así que no compilan solos como doctest.
El bloque `rust,no_run` sí se compila (src/lib.rs, ReadmeDoctests) y no se
ejecuta porque abre un socket.
-->

Framework web en **Rust** pequeño y modular, **sin ninguna dependencia**.
No usa crates: JSON, criptografía, TLS 1.3, HTTP/1.1, HTTP/2, HTTP/3, el
protocolo WebSocket, los pools de hilos, la caché, la seguridad, el ORM y los
modelos de lenguaje están escritos desde cero sobre la biblioteca estándar
de Rust.

> **Estado: 0.x.** La API puede cambiar entre versiones menores hasta la 1.0;
> los cambios se anotan en las
> [notas de cada versión](https://github.com/jorgelsc-dev/wsbuilder/releases).
> La criptografía es propia y no está auditada por terceros (ver
> [SECURITY.md](SECURITY.md)).

## Instalación

Desde crates.io:

```bash
cargo add wsbuilder
```

O desde el repositorio, en `Cargo.toml`:

```toml
[dependencies]
wsbuilder = { git = "https://github.com/jorgelsc-dev/wsbuilder" }
```

Requiere Rust 1.75 o posterior. La crate no tiene features de Cargo: todos los
módulos se compilan siempre y no arrastran dependencias. Linux es la
plataforma de referencia (algunos módulos usan `mmap`, `sendfile` y
`getifaddrs` de la libc), y el ORM necesita `libsqlite3` instalada en el
sistema, que se carga con `dlopen` al abrir la primera base.

## Rendimiento

Medido en una máquina de 4 núcleos, 32 conexiones keep-alive, `GET /api/health`:

| | wsbuilder |
| --- | --- |
| Peticiones por segundo | **~325.000** |
| Latencia p50 / p99 | **0,08 ms / 0,4 ms** |
| Memoria en reposo | **~3,5 MB** |
| Arranque | **~2 ms** |
| Para desplegar | **un binario de ~870 KB** |

## Inicio rápido

```toml
# Cargo.toml
[dependencies]
wsbuilder = { git = "https://github.com/jorgelsc-dev/wsbuilder" }
```

```rust,no_run
use wsbuilder::{obj, App, Request, Response};

fn main() -> std::io::Result<()> {
    let mut app = App::new().cors("*");
    app.enable_metrics("mi-app");
    app.enable_docs("/docs", "/docs.json", "Mi API", "");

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

Abre `http://127.0.0.1:8765/`, `/api/health`, `/docs` y `/api/metrics`.

## Demo incluida

```bash
cargo run --release -- --host 127.0.0.1 --port 8765
# o el binario compilado:
./target/release/wsbuilder --port 8765 --max-workers 128
```

Rutas de la demo: `/`, `/monitor`, `/thread-demo`,
`/api/health`, `/api/metrics`, `/api/metrics/stream`, `/docs`, `/docs.json`
y `/ws/`. `wsbuilder --help` lista los límites del servidor.

Ejemplos:

```bash
cargo run --example hello                          # API, caché, seguridad
cargo run --example chat                           # chat WebSocket con difusión
cargo run --release --example bench -- 127.0.0.1:8765 /api/health 32 5   # carga
```

## Diseño

- **La app se congela al arrancar.** La `App` pasa a un `Arc<App>` inmutable
  y cada handler captura lo que necesita (`Arc<MemoryCache>`,
  `Arc<AppMetrics>`...). Así el compilador garantiza que no hay carreras de
  datos.
- **Un panic en un handler es un 500**; el hilo y el servidor siguen vivos.
- **Regex propia en tiempo lineal** (`regex.rs`) para ACL y reglas del
  proxy: sin backtracking exponencial, así que un patrón hostil no puede
  bloquear un hilo (ReDoS).
- **Caché en memoria nativa** (`MemoryCache`): TTL, LRU, tags e `incr`.
- **`WsSender`** se clona y se mueve a otros hilos para difundir mensajes
  (ver `examples/chat.rs`).
- **mDNS propio.** El protocolo (probing, anuncios, caché, conflictos,
  despedidas) está escrito a mano. Para compartir el puerto 5353 con Avahi u
  otros procesos se usa `SO_REUSEPORT` por FFI a la libc (la misma que ya
  enlaza `std`).
- **RPC con valores `Cbor`.** El payload es un enum `Cbor` (enteros de 128
  bits, bytes, tags...); `Json` se convierte con `.into()`. El cliente
  devuelve `Result<Cbor, CallError>`, con `CallError::Rpc(RpcError)` o
  `CallError::Transport(..)`. `https://` va por HTTP/3 y `http://` por
  HTTP/1.1 keep-alive (`with_transport("http1")` lo fuerza).

## Proxy inverso (ProxyI)

```rust,ignore
use std::sync::Arc;
use wsbuilder::proxy::{ProxyI, ProxyTarget};

let proxy = Arc::new(ProxyI::new("edge").default_balance("least_connections"));
proxy.vhost(&["api.example.local"]).name("api").location("/api").strip_prefix(true)
    .upstream("http://10.0.0.11:9000")
    .target(ProxyTarget::new("http://10.0.0.12:9000")?.weight(3))
    .build()?;
proxy.default_route().upstream("http://10.0.0.20:8000").build()?;

proxy.install(&mut app);                       // /__proxyi__ (dashboard), metrics y stream
let p = Arc::clone(&proxy);
app.fallback(move |r: &Request| p.dispatch(r)); // todo lo que no sea una ruta propia
```

Reglas por host (glob, contiene, regex), ruta (exacta, prefijo con límite
de segmento, contiene, regex), métodos y cabeceras; 13 balanceos
(`round_robin`, `weighted_round_robin`, `least_connections`,
`least_response_time`, `ip_hash`, `consistent_hash`, `power_of_two_choices`,
`best`...); métricas por regla y destino con media, desviación e IC 95 %.
Quita cabeceras hop-by-hop, reconstruye `X-Forwarded-*`, rechaza `..`
(también codificado), limita cuerpos y tiempos (502/504) y retransmite SSE y
cuerpos sin longitud en streaming. Reutiliza conexiones keep-alive con cada
upstream (y reintenta una vez si el upstream cerró una conexión inactiva). Las expresiones regulares son propias
(`src/regex.rs`) y corren en tiempo lineal: sin ReDoS.

Delante de un upstream wsbuilder, 32 conexiones, 4 s (`examples/proxy.rs`):
**~50.000 peticiones/s**, p50 0,5 ms / p99 2,7 ms.

El dashboard y las métricas (también `/api/metrics` de la app) solo
responden a loopback y redes privadas por defecto; se
cambia con `EndpointGuard` (`Access::Any`, lista de CIDR, token Bearer o
función `authorize`). Los streams NDJSON aceptan `limit`, `follow=1` e
`interval` y se limitan a 4 simultáneos.

## RPC con CBOR

```rust,ignore
use wsbuilder::cbor::Cbor;
use wsbuilder::{cbor_map, App, Request, RpcClient, RpcError};

let mut app = App::new();
app.rpc("/users.get", |_r: &Request, payload: Cbor| {
    let id = payload.get("id").and_then(Cbor::as_i64)
        .ok_or_else(|| RpcError::new("id is required").code("invalid_argument"))?;
    Ok(cbor_map! { "id" => id, "name" => "Ada", "avatar" => Cbor::bytes(vec![1, 2, 3]) })
});

// en otro servicio:
let users = RpcClient::new("http://users.internal:8770")?;
let user = users.call("/users.get", cbor_map! { "id" => 7 })?;
```

Si el cliente pide JSON (`Accept`), el servicio responde en JSON: útil para
depurar con curl. Llamadas secuenciales por una conexión keep-alive
(`examples/rpc.rs bench`): **~23.000 llamadas/s**.

## DNS y mDNS

```rust,ignore
use wsbuilder::{obj, LocalDNSServer};
use wsbuilder::mdns::{discover_mdns_services, LocalMDNSServer, ServiceOptions};

// DNS autoritativo para la red de desarrollo, con reenvío del resto.
let dns = LocalDNSServer::new("0.0.0.0", 5533)
    .records(&obj! {
        "api.dev.local" => "10.0.0.7",
        "*.preview.dev.local" => obj! { "A" => "10.0.0.8" },
        "dev.local" => obj! { "MX" => obj! { "preference" => 5, "exchange" => "mail.dev.local" } },
    })?
    .upstream("1.1.1.1")?;
dns.start()?;

// Publicar el servicio en la LAN y descubrir otros.
let mdns = LocalMDNSServer::new();
mdns.register_service("Mi API", 8080, &["192.168.1.20"], &ServiceOptions::new().property("path", "/api"))?;
for svc in discover_mdns_services("_http._tcp", 3.0, None, "v4")? {
    println!("{} -> {:?}:{}", svc.name, svc.addresses, svc.port);
}
```

- **DNS**: respuestas comprobadas byte a byte (19 casos: A, AAAA, TXT, MX,
  SRV, CAA, SOA, ANY, comodines, CNAME, tipos numéricos, NOTIMP, FORMERR,
  EDNS). Upstreams en un pool acotado (SERVFAIL al saturarse) y
  validación de origen, id y pregunta; los datagramas falsificados se
  descartan sin perder la respuesta legítima.
- **mDNS**: probado contra zeroconf en ambos sentidos (publicar, descubrir y
  resolver); los conflictos de nombre se detectan y se renombra a
  `nombre-2`.

UDP, una consulta en vuelo por hilo, 8 hilos cliente (`examples/dns.rs bench`):
**~82.000 consultas/s**, p50 94 µs, p99 132 µs.

## HTTP/2

Activado por defecto en el mismo puerto que HTTP/1.1: si la conexión abre
con el *preface* de RFC 9113 (h2c con conocimiento previo) se atiende en
HTTP/2; si no, sigue en HTTP/1.1. Los handlers no cambian
(`r.version == "HTTP/2"`).

```bash
curl --http2-prior-knowledge http://127.0.0.1:8765/api/health
```

- HPACK propio (tabla estática, dinámica, Huffman; vectores del RFC 7541).
- Multiplexado real: cada stream va a un pool de handlers por conexión y
  los cuerpos `Response::stream` a un productor propio, así que el bucle de
  marcos sigue atendiendo PING, WINDOW_UPDATE y otros streams.
- Control de flujo en ambos sentidos, trailers, cookies partidas, 413/431
  tempranos y `MAX_CONCURRENT_STREAMS` (REFUSED_STREAM).
- Defensas: Rapid Reset (CVE-2023-44487), inundación de PING/SETTINGS/marcos
  vacíos, CONTINUATION sin fin (CVE-2024-27316) → GOAWAY `ENHANCE_YOUR_CALM`.
- Un stream rechazado también decodifica su bloque HPACK, así la tabla
  dinámica no se desincroniza.

h2c, `/api/health`, 4 núcleos (`examples/h2bench.rs`, cliente propio):

| 4 conexiones × 32 streams | 32 × 8 | 1 × 1 (latencia p50) |
| --- | --- | --- |
| **~229.000 req/s, p50 0,58 ms** | **~266.000 req/s** | **~19.700 req/s (46 µs)** |

## TLS 1.3 y PKI

Sin OpenSSL ni crates: TLS 1.3 (RFC 8446) y toda la criptografía están
escritos sobre `std` (con AES-NI/PCLMULQDQ por `std::arch` cuando la CPU
los tiene). Un mismo puerto sirve HTTPS con HTTP/1.1, HTTP/2 (ALPN `h2`) y
WebSocket (`wss://`).

```rust,ignore
let mut app = App::new();
let tls = app.enable_tls()?;   // CA local desechable + hoja localhost/127.0.0.1
std::fs::write("ca.pem", tls.ca().unwrap().certificate_pem())?;
app.run("127.0.0.1:8443")?;    // https://
```

```bash
cargo run --release --example https
curl --cacert /tmp/wsbuilder-ca.pem --http2 https://localhost:8443/api/tls
```

- **Primitivas**: SHA-256/384/512, HMAC, HKDF; AES-128/256-GCM y
  ChaCha20-Poly1305; X25519, Ed25519, P-256/P-384 (ECDSA RFC 6979 y ECDH,
  fórmulas completas, tiempo constante); RSA PKCS#1 v1.5 y PSS.
- **X.509**: DER estricto, PEM, emisión y verificación de cadenas, SAN,
  restricciones de nombre, RFC 6125 y almacén de raíces del sistema.
- **TLS 1.3** servidor y cliente: HelloRetryRequest, mTLS, ALPN, SNI,
  KeyUpdate, `close_notify`. Interoperable con `openssl s_client`,
  `openssl s_server` y curl. HTTP en claro al puerto TLS recibe un 400 legible.
- **PKI** (`pki.rs`): `CertificateAuthority`,
  `TlsMaterial` y `CertificateManager` estático o rotativo, con `provider` y
  `on_rotate` para guardar el material. El servidor pide la configuración en
  cada conexión: un certificado rotado entra en vigor sin reiniciar. La
  clave privada nunca se escribe a disco.
- **Cliente**: `HttpClient` (y por tanto `RpcClient` y los destinos de
  ProxyI) habla `https://` con las raíces del sistema; `with_tls(...)` cambia
  raíces, ALPN o certificado de cliente.

4 núcleos, certificado ECDSA P-256, X25519 (`openssl s_time` y `examples/h2bench.rs`):

| Handshakes/s (3 clientes) | HTTP/2 sobre TLS, 4 × 32 | 1 × 1 (p50) |
| --- | --- | --- |
| **~1.410** | **~167.000 req/s** | **~14.700 req/s (60 µs)** |

## Poscuántica (ML-KEM y ML-DSA)

El intercambio de claves de TLS es **híbrido por defecto**, como en Chrome
y Firefox: `X25519MLKEM768` (X25519 + ML-KEM-768,
FIPS 203). El secreto resiste un ordenador cuántico mientras cualquiera de
las dos mitades aguante; un par sin ML-KEM sigue entrando por X25519 sin
HelloRetryRequest.

- `mlkem.rs`: ML-KEM-512/768/1024 propio sobre SHA-3/SHAKE (`sha3.rs`,
  FIPS 202), con rechazo implícito en tiempo constante. Pasa los **240
  vectores oficiales del NIST** (ACVP: keygen, encaps, decaps, validación de
  claves).
- Grupos TLS: `X25519MLKEM768`, `SecP256r1MLKEM768`, `SecP384r1MLKEM1024`,
  `MLKEM768`, `MLKEM1024` y los clásicos. Política `KeyExchange::{Hybrid,
  PostQuantum, Classical}` (`key_exchange` en `ManagerOptions`).
- `request.tls_info` informa `"key_exchange": "X25519MLKEM768"` y
  `"post_quantum": true`.
- Interoperable con **OpenSSL 3.5** (los 8 grupos, como cliente y como
  servidor), **Go 1.24** (`X25519MLKEM768` por defecto) y curl/OpenSSL 3.0
  (cae a X25519).

### Certificados y firmas ML-DSA

Las **firmas** también pueden ser poscuánticas: ML-DSA-44/65/87 (FIPS 204)
en certificados X.509 y en el `CertificateVerify` de TLS 1.3.

```rust,ignore
let mut app = App::new();
app.enable_tls_with(ManagerOptions {
    key_type: KeyType::parse("ml-dsa-65")?, // CA y hoja ML-DSA
    ip_addresses: vec!["127.0.0.1".parse()?],
    ..ManagerOptions::default()
})?;
```

```bash
cargo run --release --example https -- 127.0.0.1:8443 /tmp/pq-ca.pem ml-dsa-65
cargo run --release --example https -- get https://localhost:8443/api/tls /tmp/pq-ca.pem
# TLSv1.3 TLS_AES_128_GCM_SHA256 X25519MLKEM768 post_quantum=true signature=ML-DSA-65
```

- `mldsa.rs`: firma pura con contexto, *hedged* y determinista, más las
  interfaces internas y *external mu*. Pasa los **480 vectores oficiales del
  NIST** (ACVP: keygen, sigGen, sigVer).
- X.509 según RFC 9881: `id-ml-dsa-44/65/87` sin parámetros y clave pública
  cruda. PKCS#8 se escribe en la forma `seed`, la misma de OpenSSL 3.5; se
  leen las formas `seed`, `expandedKey` y `both`.
- TLS (draft-ietf-tls-mldsa): esquemas `mldsa44` (0x0904), `mldsa65` (0x0905)
  y `mldsa87` (0x0906), tanto en el servidor como en mTLS. `tls_info` añade
  `"signature": "ML-DSA-65"` y `"post_quantum_signature": true`.
- `KeyType::MlDsa` en la PKI: con hojas ML-DSA, la CA local también firma
  con ML-DSA, así que la cadena es poscuántica de punta a punta.
- Interoperable con **OpenSSL 3.5** en los dos sentidos y en los tres niveles:
  OpenSSL verifica nuestras cadenas y firmas, y nuestro cliente verifica a
  un servidor OpenSSL con certificados ML-DSA.

### Cifrado híbrido y tokens ML-DSA

Para la aplicación: sellar datos para una clave pública y firmar tokens. El
formato es estable, así que lo sellado o firmado con una versión se abre o
se verifica con las siguientes.

```rust,ignore
use wsbuilder::{pqc, tokens::TokenOptions};

// Sellar un secreto para quien tenga la clave privada (X25519 + ML-KEM-768).
let private = pqc::generate_kem_key("X25519-ML-KEM-768")?;
let blob = pqc::seal(&private.public_key(), b"secreto", b"user:42")?;
assert_eq!(pqc::open_sealed(&private, &blob, b"user:42")?, b"secreto");
std::env::set_var("APP_KEY", private.to_text()); // -----BEGIN WSBUILDER PQ PRIVATE KEY-----

// Tokens tipo JWT firmados con ML-DSA-65.
let tokens = app.enable_pq_tokens(TokenOptions { issuer: Some("auth.internal".into()), ..Default::default() })?;
let token = tokens.issue(&obj! { "sub" => "ada" })?; // wspq1.<claims>.<firma>
app.api("/me", tokens.protect(|_r: &Request, claims: &Json| Response::json(claims)));
```

- `pqc.rs`:
  - Claves `WSPQ` (bytes, base64 o armadura PEM) que guardan solo la semilla.
  - KEM híbrido estilo X-Wing (SHA3-256 sobre los dos secretos), HKDF-SHA256
    y ChaCha20-Poly1305 con `aad`.
  - `sign`/`verify` ML-DSA y `status()`.
- `tokens.rs`:
  - `sign_token`/`verify_token` con `exp`, `nbf`, `iss`, `aud` y `kid`, y
    rotación de claves.
  - `TokenAuthority` con `protect` (401 con `WWW-Authenticate`) y
    `protect_with` (403 si falla la comprobación extra).
  - Un servicio que solo verifica no guarda nada con lo que se pueda emitir.

| Operación (1 núcleo) | Tiempo |
| --- | --- |
| ML-KEM-768 keygen / encaps / decaps | 62 / 67 / 78 µs |
| ML-DSA-44 keygen / firma / verificación | 101 / 432 / 108 µs |
| ML-DSA-65 keygen / firma / verificación | 194 / 689 / 177 µs |
| ML-DSA-87 keygen / firma / verificación | 277 / 810 / 289 µs |
| X25519 | 84 µs |
| ECDSA P-256 firma / verificación | 71 / 238 µs |
| `seal` / `open_sealed` 1 KB (X25519-ML-KEM-768) | 291 / 229 µs |
| token: emitir / verificar (ML-DSA-65) | 1,0 / 0,34 ms |

## HTTP/3 y QUIC

QUIC, QPACK y HTTP/3 escritos desde cero sobre el TLS 1.3 propio (el mismo
`ServerHandshake`/`ClientHandshake`, por mensajes). El intercambio de claves
por defecto es el híbrido poscuántico X25519MLKEM768.

```rust,ignore
use wsbuilder::http3_server::{Http3Options, Http3Server};
use wsbuilder::http3_client::Http3Client;

let app = app.finalize(); // con app.enable_tls() hecho antes
let h3 = Http3Server::bind(app.clone(), "0.0.0.0:8443", None, Http3Options::default())?;
h3.start()?;                       // UDP 8443
Server::bind(app, "0.0.0.0:8443", ServerConfig::default())?.spawn(); // TCP 8443 (h1/h2)
// las respuestas TCP pueden anunciarlo con la cabecera Alt-Svc: h3.alt_svc()

let client = Http3Client::new("localhost", 8443, TlsClientConfig::with_trust(trust));
let r = client.get("/api/info")?;  // un stream QUIC por petición, conexión reutilizada
```

- `quic/`:
  - Paquetes largos y cortos con protección de cabecera, claves Initial,
    Handshake y 1-RTT (vectores del apéndice A de RFC 9001).
  - ACK por rangos, NewReno, PTO y límite antiamplificación 3x.
  - Retry con token HMAC (`require_address_validation`) y validación de ruta.
  - Control de flujo por stream y conexión, y reensamblado con tope de memoria.
- `http3_server.rs`:
  - Un hilo posee el socket y las conexiones; los handlers corren en un pool
    de 32 y encolan bytes.
  - Las respuestas en streaming llevan contrapresión; un cuerpo demasiado
    grande recibe 413.
  - WebSocket por `CONNECT` extendido (RFC 9220) con los mismos handlers
    `app.ws(..)` que por TCP.
- `http3_client.rs`: el cliente. Verifica el
  certificado y admite mTLS. Reconecta cuando se agotan los streams o la
  conexión queda ociosa, y cancela con `H3_REQUEST_CANCELLED` al vencer el
  plazo.

Probado sobre UDP real: GET, POST de 60 KB, streaming, 404, RPC y
WebSocket, siempre con X25519MLKEM768 negociado. Para probarlo a mano:
`cargo run --release --example http3` y `... --example http3 -- get URL CA.pem`.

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

let db = Database::open("app.db")?;          // WAL, cache 10 MB, mmap, foreign_keys
User::create_table(&db)?;
let ada = User::create(&db, User { id: None, name: "Ada".into(), tags: arr!["admin"] })?;
let adults = User::objects(&db).filter("name__istartswith", "a").order_by(&["-id"]).paginate(1, 20).all()?;
db.transaction(|db| { /* ... */ Ok::<_, DbError>(()) })?;  // anidables con SAVEPOINT
```

- **SQLite cargado con `dlopen`.** Se usa la `libsqlite3` del sistema, pero
  sin enlazarla al compilar: el binario
  arranca aunque falte y solo el ORM devuelve el error. `WSBUILDER_SQLITE_LIB`
  elige otra ruta.
- **Operadores en el nombre del campo** (`name__icontains`):
  - `eq`, `ne`, `gt`, `gte`, `lt`, `lte`, `like`, `ilike`, `in`, `not_in`
    e `isnull`.
  - `contains`, `startswith` y `endswith`, con su variante `i`. En estos
    `%` y `_` son literales.
  - `update` y `delete` sobre un `QuerySet` con `limit` tocan solo las
    filas seleccionadas.
- **Réplicas y optimizaciones:** `using("replica")` reparte las lecturas
  entre conexiones `mode=ro`. `Database::open_optimized` añade réplicas y
  PRAGMA de rendimiento en una llamada.

## IA básica

```rust,ignore
use wsbuilder::ia::{FitOptions, NeuralNetwork, describe_data, HashingTextVectorizer};

let mut net = NeuralNetwork::new(Some(7), 0.3, "mse", "regression", 0.5)?;  // misma semilla = mismos pesos
net.add_dense(8, Some(3), "tanh")?;
net.add_dense(1, None, "linear")?;
let history = net.fit(&x, &y, &FitOptions { epochs: 500, batch_size: Some(16), ..FitOptions::default() })?;
let report = net.predict_with_metrics(&x[0], None, None, 0.95)?;  // predicción, desviación, incertidumbre
net.save("red.ndjson", "F64", None)?;                             // formato NDJSON de wsbuilder
let stats = describe_data(&valores, 0.95)?;                       // media, varianza, incertidumbre expandida
let rasgos = HashingTextVectorizer::default().transform("Hola mundo")?;
```

- **Resultados reproducibles bit a bit.** Los pesos se inicializan con un
  Mersenne Twister MT19937 (`pyrandom.rs`), las sumas son compensadas
  (Neumaier y `fsum`) y la inversa de la normal es el algoritmo AS241. Una
  red con `seed=7` acaba siempre con los mismos pesos, la misma historia de
  pérdidas y el mismo fichero `.ndjson` byte a byte (`tests/ia.rs` lo
  comprueba con los datos de referencia de `tests/data/ia`).
- **Modelos NDJSON** (`ndjson_model.rs`): F64/F32/F16/BF16/I32/I64 en JSON o
  base64, y los bloques ggml `Q8_0`, `Q4_0`…`Q6_K` y de `IQ1` a `IQ4` con su decuantización
  (`weights.rs`). El lector indexa el fichero y lee cada tensor (o una
  sola fila) bajo demanda.
- **Texto, audio y regresión lineal:** `ByteTokenizer`,
  `HashingTextVectorizer` (BLAKE2b propio, NFC y `casefold` con las tablas
  de Unicode 15.1), lectura de WAV PCM y
  `audio_features`, y `Predictor` (mínimos cuadrados con QR pivoteado).
- **Entrenamiento en segundo plano** con `submit_training_task` sobre el
  `TaskManager`; cancelar la tarea detiene el entrenamiento.

## Tokenizadores, pesos y modelo de lenguaje nativo

```rust,ignore
use wsbuilder::bpe::{BPETokenizer, BpeOverrides, ChatOptions};
use wsbuilder::ia_lm::{ByteLanguageModel, GenerateOptions, LmFitOptions};
use wsbuilder::weights::open_weights;

let tok = BPETokenizer::from_pretrained_dir("Qwen3-0.6B", &BpeOverrides::default())?;  // tokenizer.json + config
let ids = tok.encode_chat(&mensajes, &ChatOptions::default())?;   // plantilla Qwen3 sin inyección de turnos
let pesos = open_weights("modelo.gguf")?;                          // GGUF v2/v3, safetensors y shards por mmap
let mut lm = ByteLanguageModel::new(24, 12, &[96], Some(7))?;      // modelo de bytes propio
lm.fit(&["hola mundo"], &LmFitOptions::default())?;
let texto = lm.generate("hola", &GenerateOptions { seed: Some(1), ..GenerateOptions::default() })?;
```

- **BPE a nivel de byte** (`bpe.rs`): GPT-2, Qwen2/Qwen3, Llama 3, Tekken y Seed.
  Las regex de división (`\p{L}`, `\p{N}`, lookahead) son analizadores
  escritos a mano que siguen el backtracking de la regex; tokens añadidos con
  `lstrip`/`rstrip`/`single_word`, normalizadores NFC/NFKC..., lectura de
  `tokenizer.json`, `tokenizer_config.json` y metadatos GGUF, `to_json`,
  decodificador en streaming y la plantilla de chat de Qwen3.
- **SentencePiece** (`spm.rs`): vocabularios `llama` de GGUF (Llama 2,
  Mistral, Gemma, Phi-3) con el orden de fusión de llama.cpp y tokens `<0xXX>`.
- **Lectores de pesos** (`weights.rs`): safetensors (y repartidos en shards
  con índice) y GGUF v2/v3 por `mmap` (libc), con límites contra ficheros
  hostiles y decuantización de los bloques ggml.
- **`ByteLanguageModel`** (`ia_lm.rs`): un modelo de lenguaje de bytes propio
  (embeddings, capas `tanh`, softmax de 258 tokens), entrenamiento,
  muestreo con `temperature`/`top_k`/`top_p`/`repeat_penalty`/`stop`,
  `NativeBackend` y entrenamiento en una tarea con progreso en sus metadatos.
- **Comprobado contra datos de referencia** (`tests/data`): las mismas
  tokenizaciones (cientos de textos Unicode aleatorios, errores incluidos),
  los mismos pesos tras entrenar, el mismo texto generado con la misma
  semilla y los mismos ficheros NDJSON byte a byte (`tests/bpe.rs`,
  `tests/spm.rs`, `tests/weights.rs`, `tests/ia_lm.rs`).

## Modelos de lenguaje (LLM)

```rust,ignore
use wsbuilder::graph::{GraphChatOptions, GraphModel, GraphModelOptions};
use wsbuilder::ia_lm::GenerateOptions;
use wsbuilder::llm::{install_llm, LanguageModel, LlmRoutes, LoadOptions, ModelStore};
use wsbuilder::models;

let modelo = GraphModel::load("qwen3-0.6b-q8_0.gguf", &GraphModelOptions::default())?;  // GGUF por mmap
let opciones = GenerateOptions { max_tokens: Some(64), temperature: Some(0.0), ..Default::default() };
let respuesta = modelo.chat(&"hola".into(), &GraphChatOptions::default(), None, &opciones)?;

let m = models::import_gguf("qwen3.gguf", None)?;
m.save("/modelos/qwen3")?;                     // qwen3.json, qwen3.ndjson, qwen3.tokenizer.json

let almacen = ModelStore::new(None)?;          // $WSBUILDER_MODELS o ~/.cache/wsbuilder/models
let registro = almacen.import_file("qwen3.gguf", None, None, false, true, Some("gguf"))?;
let bot = almacen.load(&registro.id, &LoadOptions::default())?;
install_llm(&mut app, Some(almacen.into()), LlmRoutes::default())?;  // /api/llm/* y /v1/chat/completions
```

Un modelo de Qwen3, Qwen3-Coder o Seed-OSS, o cualquier servidor OpenAI, puede pedir que se llame a una herramienta:

```rust,ignore
let herramientas = [Json::parse(r#"{"type": "function", "function": {"name": "tiempo",
    "description": "El tiempo de hoy en una ciudad.", "parameters": {"type": "object",
    "properties": {"ciudad": {"type": "string"}}, "required": ["ciudad"]}}}"#)?];
let mut mensajes = vec![obj!("role" => "user", "content" => "¿Qué tiempo hace en La Habana?")];
let respuesta = bot.chat_tools(&Json::Array(mensajes.clone()), &herramientas, &opciones)?;
mensajes.push(respuesta.message());
for llamada in &respuesta.tool_calls {  // name, arguments (Json), id
    let resultado = ejecutar(&llamada.name, &llamada.arguments);  // tu código: comprueba los argumentos
    mensajes.push(obj!("role" => "tool", "tool_call_id" => llamada.id.as_str(), "content" => resultado));
}
let respuesta = bot.chat_tools(&Json::Array(mensajes), &herramientas, &opciones)?;
```

- **Motor de grafos** (`graph.rs`): el `model.json` de wsbuilder se compila a
  una lista de operaciones (RMSNorm/LayerNorm, lineales fusionadas, RoPE
  normal/NeoX/YaRN/Llama 3, atención GQA con ventana deslizante y
  *softcapping*, SwiGLU/GeGLU, MoE con expertos compartidos), con caché KV
  reutilizable entre llamadas, *prefill* por lotes y las plantillas de chat
  de Qwen, Llama 3, Gemma, Phi-3, DeepSeek, Seed-OSS y Mistral
  (v1/v3/v7/Tekken).
- **Álgebra** (`accel.rs`): matrices F32/F16/BF16 y bloques ggml
  (`Q4_0`…`Q8_0`, `Q2_K`…`Q6_K` y de `IQ1` a `IQ4`) sin decuantizar, multiplicadas por filas en
  un pool de hilos con un orden de sumas fijo: el resultado es el mismo con
  cualquier número de hilos y en cualquier CPU. Hay núcleos para x86-64
  (AVX-512 VNNI, AVX-VNNI, AVX2 y SSE4.1), para ARM de 64 bits (`i8mm`, `dotprod` y NEON) y otro
  en Rust para las demás; `examples/accel_bench.rs` los compara en tu equipo sin
  ningún modelo. No hay modos que elegir: los cuantizados se multiplican siempre en
  int8, con más bits donde la entrada tiene valores atípicos, los demás en `f32`, y
  la caché KV va en `f16`. `examples/llm_bench.rs` mide la velocidad con un modelo, y
  `examples/llm_check.rs`, cuánto se aparta del núcleo `reference`, que hace las
  cuentas exactas y solo sirve para comprobar. Por defecto se usa un hilo por núcleo
  físico, sin contar los pequeños si los hay de dos tamaños; con `AccelOptions::threads` se piden otros.
- **Varias conversaciones** (`graph.rs`): un `GraphModel` recuerda las últimas, así
  que en cada turno solo lee lo nuevo, y las que escriben a la vez desde varios hilos
  se calculan en un mismo lote. El texto es el mismo que por separado. Lo recordado
  ocupa como mucho lo que una conversación de `max_context` tokens y se suelta con
  `close`.
- **Prompts largos y calor** (`graph.rs`): `GraphStream::read_prompt` sigue la
  lectura del prompt y puede cancelarla; `GraphModel::save_cache` y
  `load_cache` guardan en un fichero lo ya leído. Al escribir, los tokens que
  repiten partes del texto se comprueban por lotes, sin cambiar el resultado
  (`GraphModelOptions::lookup`), y `GraphModelOptions::duty` intercala pausas
  para que el equipo se caliente menos.
- **Modelo borrador** (`graph.rs`, `llm.rs`): un modelo pequeño escribe por delante y
  el grande comprueba varios tokens en un lote; el texto es el mismo. Se mide mientras
  se escribe, y el borrador se aparta si no compensa. `ModelStore::load` lo pone solo si
  hay guardado otro de la misma arquitectura y vocabulario que ocupe la cuarta parte o
  menos; a mano, con `GraphModel::set_draft`. Con Qwen3 8B y 0.6B (`Q4_K_M`, 4 núcleos
  con AVX-512) el código sale hasta 1,7 veces más rápido y la prosa, entre 1,1 y 1,2;
  con 4B, el código entre 1,2 y 1,4 y la prosa casi igual. Ocupa además la memoria del pequeño. `examples/llm_bench.rs` lo mide
  en tu equipo.
- **Herramientas** (`tools.rs`, `llm.rs`): `LanguageModel::chat_tools` y
  `stream_chat_tools` dan al modelo funciones descritas como en la API de OpenAI y
  devuelven aparte las llamadas que pide, con los argumentos del tipo que dice su
  esquema. La librería nunca ejecuta nada. Con un GGUF, de momento con Qwen3, Qwen3-Coder y
  Seed-OSS; las demás plantillas responden con un error. Las rutas `/v1/chat/completions` y
  `/api/llm/chat` aceptan `tools`, con `tool_choice` `auto` o `none`.
- **GGUF** (`graph_convert.rs`): un `.gguf` se ejecuta tal cual, proyectado
  en memoria y precargado en la caché de páginas, o se convierte al formato
  de grafo (F32/F16/BF16, cuantizados byte a byte).
- **Almacén y servicio** (`llm.rs`): `ModelStore` (manifiestos, SHA-256,
  importar, descargar, convertir, exportar, verificar), descargas HTTPS
  reanudables que no pasan el token a otro host, `LanguageModel` sobre el
  backend nativo, el de grafos o cualquier servidor OpenAI, y rutas HTTP con
  streaming NDJSON y SSE compatibles con clientes de OpenAI.
- **Pruebas:** `tests/accel.rs` compara los núcleos con resultados de
  referencia bit a bit; `tests/graph.rs` ejecuta un modelo diminuto por lotes y
  paso a paso; `tests/llm.rs` cubre el almacén, las descargas
  (redirecciones, reanudación, sumas), los backends y las rutas HTTP.

## Módulos

| Área | Módulos | Qué incluye |
| --- | --- | --- |
| App y rutas | `app.rs`, `router.rs` | rutas `{id:int}`, `{x:path}`, 405/404/308, OPTIONS, CORS, docs |
| HTTP/1.x | `http.rs`, `http1.rs` | keep-alive, pipelining, chunked + trailers, 100-continue, HTTP/1.0 y 0.9 |
| Servidor | `server.rs` | límites, 503 por saturación, linger-close, SIGTERM |
| Workers por vista | `workers.rs` | menos cargado, 503/504, afinidad con cookie HMAC |
| WebSocket | `ws.rs` | RFC 6455, fragmentos, ping/pong, keepalive, origen |
| Seguridad | `security.rs` | CIDR, ACL, rate limit, bloqueos, `X-Forwarded-For` |
| Métricas | `metrics.rs`, `access.rs` | JSON y NDJSON, tope de streams |
| Caché | `cache.rs` | TTL, LRU, tags, `incr`, caché de vistas |
| Tareas | `tasks.rs` | estados, cancelación, grupos, periódicas |
| Logs | `logs.rs` | NDJSON + consola |
| CLI demo | `main.rs` | servidor de demostración con métricas y docs |
| RPC + CBOR | `rpc.rs`, `cbor.rs`, `client.rs` | RFC 8949 (vectores del apéndice A), negociación CBOR/JSON, cliente HTTP/1.1 con pool |
| DNS / mDNS | `dns.rs`, `mdns.rs` | 90 tipos, comodines, CNAME, EDNS/TC, upstreams; mDNS/DNS-SD propio |
| Proxy inverso | `proxy.rs`, `access.rs`, `regex.rs` | reglas, 13 balanceos, métricas IC 95 %, dashboard, streaming, guard |
| HTTP/2 + HPACK | `http2.rs`, `hpack.rs` | h2c y h2 sobre TLS (ALPN), multiplexado, control de flujo, trailers, defensas CVE |
| TLS 1.3, PKI | `tls.rs`, `pki.rs`, `x509.rs`, `asn1.rs`, `ec.rs`, `rsa.rs`, `aead.rs`, `hash.rs`, `bignum.rs` | servidor y cliente, mTLS, HRR, rotación sin reinicio; cripto propia con AES-NI |
| Poscuántica | `mlkem.rs`, `mldsa.rs`, `pqc.rs`, `tokens.rs`, `sha3.rs` | ML-KEM y ML-DSA (vectores NIST), TLS híbrido por defecto, certificados y firmas TLS ML-DSA, `seal`/`open_sealed` y tokens ML-DSA |
| HTTP/3 + QUIC | `quic/`, `qpack.rs`, `http3.rs`, `http3_server.rs`, `http3_client.rs` | vectores RFC 9001/9204, Retry, pérdidas y PTO, WebSocket RFC 9220, cliente |
| ORM SQLite | `orm.rs`, `sqlite.rs` | modelos con `model!`, `QuerySet`, transacciones anidadas, réplicas `mode=ro` |
| IA básica | `ia.rs`, `predicts.rs`, `ia_text.rs`, `ia_audio.rs`, `ndjson_model.rs`, `pyrandom.rs`, `unicode.rs`, `blake2.rs` | redes densas, estadística con incertidumbre, `Predictor`, rasgos de texto y audio, modelos NDJSON; resultados reproducibles bit a bit |
| Tokenizadores y pesos | `bpe.rs`, `spm.rs`, `weights.rs`, `ia_lm.rs` | BPE (GPT-2/Qwen/Llama 3/Tekken/Seed) y SentencePiece, safetensors/GGUF por mmap, modelo de lenguaje de bytes |
| LLM | `llm.rs`, `tools.rs`, `graph.rs`, `accel.rs`, `graph_convert.rs`, `models.rs` | Qwen2/3 (+MoE), Llama, Mistral, Gemma 1-3, Phi-3, DeepSeek-R1, Mixtral, Seed-OSS; GGUF tal cual o convertido; almacén, descargas, API compatible con OpenAI |

## Desarrollo

```bash
cargo test                 # 188 tests unitarios + 84 de integración (TCP/UDP/QUIC/multicast/TLS reales, vectores NIST)
cargo clippy --all-targets # sin avisos
cargo build --release      # binario optimizado (LTO) en target/release/wsbuilder
```

Binario 100 % estático para cualquier Linux x86_64:

```bash
rustup target add x86_64-unknown-linux-musl
cargo build --release --target x86_64-unknown-linux-musl
```

Servicio systemd de ejemplo:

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

Al recibir `SIGTERM` (`systemctl stop`) el servidor deja de aceptar
conexiones, espera las que están en curso (`graceful_shutdown_timeout`) y
termina.

## Proyecto

- [Releases](https://github.com/jorgelsc-dev/wsbuilder/releases) y [CHANGELOG.md](CHANGELOG.md): cambios de cada versión.
- [CONTRIBUTING.md](CONTRIBUTING.md): cómo compilar, probar y proponer cambios.
- [SECURITY.md](SECURITY.md): versiones soportadas y cómo reportar una vulnerabilidad.
- [CODE_OF_CONDUCT.md](CODE_OF_CONDUCT.md): código de conducta.
- Preguntas e ideas: [Discussions](https://github.com/jorgelsc-dev/wsbuilder/discussions).

## Licencia

MIT. Ver [LICENSE](LICENSE).
