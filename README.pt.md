# wsbuilder

[Español](README.md) · [English](README.en.md) · **Português**

[![CI](https://github.com/jorgelsc-dev/wsbuilder/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/jorgelsc-dev/wsbuilder/actions/workflows/ci.yml)
[![crates.io](https://img.shields.io/crates/v/wsbuilder.svg)](https://crates.io/crates/wsbuilder)
[![docs.rs](https://img.shields.io/docsrs/wsbuilder)](https://docs.rs/wsbuilder)
[![Licença MIT](https://img.shields.io/badge/licen%C3%A7a-MIT-blue.svg)](LICENSE)
[![MSRV 1.75](https://img.shields.io/badge/MSRV-1.75-orange.svg)](https://blog.rust-lang.org/2023/12/28/Rust-1.75.0.html)
[![OpenSSF Scorecard](https://api.scorecard.dev/projects/github.com/jorgelsc-dev/wsbuilder/badge)](https://scorecard.dev/viewer/?uri=github.com/jorgelsc-dev/wsbuilder)
[![Zero dependencies](https://img.shields.io/badge/dependencies-0-brightgreen.svg)](Cargo.toml)

<!--
Tradução de README.md (espanhol), que é a versão de referência.
Os blocos `rust,ignore` são fragmentos: usam `app` ou outras variáveis do
"Início rápido" e o operador `?`, por isso não compilam sozinhos como doctest.
O bloco `rust,no_run` é compilado (src/lib.rs, ReadmePtDoctests), mas não é
executado porque abre um socket.
-->

Framework web em **Rust** pequeno e modular, **sem nenhuma dependência**.
Não usa crates: JSON, criptografia, TLS 1.3, HTTP/1.1, HTTP/2, HTTP/3, o
protocolo WebSocket, os pools de threads, o cache, a segurança, o ORM e os
modelos de linguagem são escritos do zero sobre a biblioteca padrão do Rust.

> **Status: 0.x.** A API pode mudar entre versões menores até a 1.0;
> as mudanças são registradas nas
> [notas de cada versão](https://github.com/jorgelsc-dev/wsbuilder/releases).
> A criptografia é própria e não foi auditada por terceiros (veja
> [SECURITY.md](SECURITY.md)).

A referência da API no docs.rs, os comentários do código e os demais documentos
do projeto estão em espanhol.

## Instalação

Pelo crates.io:

```bash
cargo add wsbuilder
```

Ou pelo repositório, no `Cargo.toml`:

```toml
[dependencies]
wsbuilder = { git = "https://github.com/jorgelsc-dev/wsbuilder" }
```

Requer Rust 1.75 ou posterior. A crate não tem features do Cargo: todos os
módulos são sempre compilados e não trazem dependências. Linux é a plataforma
de referência (alguns módulos usam `mmap`, `sendfile` e `getifaddrs` da libc),
e o ORM precisa da `libsqlite3` instalada no sistema, que é carregada com
`dlopen` ao abrir o primeiro banco de dados.

## Desempenho

Medido em uma máquina de 4 núcleos, 32 conexões keep-alive, `GET /api/health`:

| | wsbuilder |
| --- | --- |
| Requisições por segundo | **~325.000** |
| Latência p50 / p99 | **0,08 ms / 0,4 ms** |
| Memória em repouso | **~3,5 MB** |
| Inicialização | **~2 ms** |
| Para implantar | **um binário de ~870 KB** |

## Início rápido

```toml
# Cargo.toml
[dependencies]
wsbuilder = { git = "https://github.com/jorgelsc-dev/wsbuilder" }
```

```rust,no_run
use wsbuilder::{obj, App, Request, Response};

fn main() -> std::io::Result<()> {
    let mut app = App::new().cors("*");
    app.enable_metrics("minha-app");
    app.enable_docs("/docs", "/docs.json", "Minha API", "");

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

Abra `http://127.0.0.1:8765/`, `/api/health`, `/docs` e `/api/metrics`.

## Demo incluída

```bash
cargo run --release -- --host 127.0.0.1 --port 8765
# ou o binário compilado:
./target/release/wsbuilder --port 8765 --max-workers 128
```

Rotas da demo: `/`, `/monitor`, `/thread-demo`,
`/api/health`, `/api/metrics`, `/api/metrics/stream`, `/docs`, `/docs.json`
e `/ws/`. `wsbuilder --help` lista os limites do servidor.

Exemplos:

```bash
cargo run --example hello                          # API, cache, segurança
cargo run --example chat                           # chat WebSocket com difusão
cargo run --release --example bench -- 127.0.0.1:8765 /api/health 32 5   # carga
```

## Design

- **A app é congelada ao iniciar.** A `App` passa a ser um `Arc<App>` imutável
  e cada handler captura o que precisa (`Arc<MemoryCache>`,
  `Arc<AppMetrics>`...). Assim o compilador garante que não há condições de
  corrida nos dados.
- **Um panic em um handler é um 500**; a thread e o servidor continuam vivos.
- **Regex própria em tempo linear** (`regex.rs`) para ACLs e regras do
  proxy: sem backtracking exponencial, então um padrão hostil não consegue
  bloquear uma thread (ReDoS).
- **Cache em memória nativo** (`MemoryCache`): TTL, LRU, tags e `incr`.
- **`WsSender`** pode ser clonado e movido para outras threads para difundir
  mensagens (veja `examples/chat.rs`).
- **mDNS próprio.** O protocolo (probing, anúncios, cache, conflitos,
  despedidas) é escrito à mão. Para compartilhar a porta 5353 com o Avahi ou
  outros processos, usa `SO_REUSEPORT` por FFI com a libc (a mesma que a `std`
  já vincula).
- **RPC com valores `Cbor`.** O payload é um enum `Cbor` (inteiros de 128
  bits, bytes, tags...); `Json` é convertido com `.into()`. O cliente
  devolve `Result<Cbor, CallError>`, com `CallError::Rpc(RpcError)` ou
  `CallError::Transport(..)`. `https://` vai por HTTP/3 e `http://` por
  HTTP/1.1 keep-alive (`with_transport("http1")` força isso).

## Proxy reverso (ProxyI)

```rust,ignore
use std::sync::Arc;
use wsbuilder::proxy::{ProxyI, ProxyTarget};

let proxy = Arc::new(ProxyI::new("edge").default_balance("least_connections"));
proxy.vhost(&["api.example.local"]).name("api").location("/api").strip_prefix(true)
    .upstream("http://10.0.0.11:9000")
    .target(ProxyTarget::new("http://10.0.0.12:9000")?.weight(3))
    .build()?;
proxy.default_route().upstream("http://10.0.0.20:8000").build()?;

proxy.install(&mut app);                       // /__proxyi__ (dashboard), metrics e stream
let p = Arc::clone(&proxy);
app.fallback(move |r: &Request| p.dispatch(r)); // tudo o que não for uma rota própria
```

Regras por host (glob, contém, regex), caminho (exato, prefixo com limite
de segmento, contém, regex), métodos e cabeçalhos; 13 balanceamentos
(`round_robin`, `weighted_round_robin`, `least_connections`,
`least_response_time`, `ip_hash`, `consistent_hash`, `power_of_two_choices`,
`best`...); métricas por regra e destino com média, desvio e IC de 95%.
Remove cabeçalhos hop-by-hop, reconstrói `X-Forwarded-*`, rejeita `..`
(também codificado), limita corpos e tempos (502/504) e retransmite SSE e
corpos sem comprimento em streaming. Reutiliza conexões keep-alive com cada
upstream (e tenta de novo uma vez se o upstream fechou uma conexão inativa).
As expressões regulares são próprias (`src/regex.rs`) e rodam em tempo linear:
sem ReDoS.

Na frente de um upstream wsbuilder, 32 conexões, 4 s (`examples/proxy.rs`):
**~50.000 requisições/s**, p50 0,5 ms / p99 2,7 ms.

O dashboard e as métricas (também `/api/metrics` da app) só respondem a
loopback e redes privadas por padrão; isso é alterado com `EndpointGuard`
(`Access::Any`, lista de CIDR, token Bearer ou função `authorize`). Os streams
NDJSON aceitam `limit`, `follow=1` e `interval` e são limitados a 4 simultâneos.

## RPC com CBOR

```rust,ignore
use wsbuilder::cbor::Cbor;
use wsbuilder::{cbor_map, App, Request, RpcClient, RpcError};

let mut app = App::new();
app.rpc("/users.get", |_r: &Request, payload: Cbor| {
    let id = payload.get("id").and_then(Cbor::as_i64)
        .ok_or_else(|| RpcError::new("id is required").code("invalid_argument"))?;
    Ok(cbor_map! { "id" => id, "name" => "Ada", "avatar" => Cbor::bytes(vec![1, 2, 3]) })
});

// em outro serviço:
let users = RpcClient::new("http://users.internal:8770")?;
let user = users.call("/users.get", cbor_map! { "id" => 7 })?;
```

Se o cliente pedir JSON (`Accept`), o serviço responde em JSON: útil para
depurar com curl. Chamadas sequenciais por uma conexão keep-alive
(`examples/rpc.rs bench`): **~23.000 chamadas/s**.

## DNS e mDNS

```rust,ignore
use wsbuilder::{obj, LocalDNSServer};
use wsbuilder::mdns::{discover_mdns_services, LocalMDNSServer, ServiceOptions};

// DNS autoritativo para a rede de desenvolvimento, encaminhando o resto.
let dns = LocalDNSServer::new("0.0.0.0", 5533)
    .records(&obj! {
        "api.dev.local" => "10.0.0.7",
        "*.preview.dev.local" => obj! { "A" => "10.0.0.8" },
        "dev.local" => obj! { "MX" => obj! { "preference" => 5, "exchange" => "mail.dev.local" } },
    })?
    .upstream("1.1.1.1")?;
dns.start()?;

// Publicar o serviço na LAN e descobrir outros.
let mdns = LocalMDNSServer::new();
mdns.register_service("Minha API", 8080, &["192.168.1.20"], &ServiceOptions::new().property("path", "/api"))?;
for svc in discover_mdns_services("_http._tcp", 3.0, None, "v4")? {
    println!("{} -> {:?}:{}", svc.name, svc.addresses, svc.port);
}
```

- **DNS**: respostas verificadas byte a byte (19 casos: A, AAAA, TXT, MX,
  SRV, CAA, SOA, ANY, curingas, CNAME, tipos numéricos, NOTIMP, FORMERR,
  EDNS). Upstreams em um pool limitado (SERVFAIL ao saturar) e
  validação de origem, id e pergunta; os datagramas falsificados são
  descartados sem perder a resposta legítima.
- **mDNS**: testado com o zeroconf nos dois sentidos (publicar, descobrir e
  resolver); os conflitos de nome são detectados e o serviço é renomeado para
  `nome-2`.

UDP, uma consulta em andamento por thread, 8 threads cliente (`examples/dns.rs bench`):
**~82.000 consultas/s**, p50 94 µs, p99 132 µs.

## HTTP/2

Ativado por padrão na mesma porta que o HTTP/1.1: se a conexão abre com o
*preface* da RFC 9113 (h2c com conhecimento prévio), é atendida em HTTP/2;
caso contrário, continua em HTTP/1.1. Os handlers não mudam
(`r.version == "HTTP/2"`).

```bash
curl --http2-prior-knowledge http://127.0.0.1:8765/api/health
```

- HPACK próprio (tabela estática, dinâmica, Huffman; vetores da RFC 7541).
- Multiplexação real: cada stream vai para um pool de handlers por conexão e
  os corpos `Response::stream` para um produtor próprio, então o loop de
  frames continua atendendo PING, WINDOW_UPDATE e outros streams.
- Controle de fluxo nos dois sentidos, trailers, cookies divididos, 413/431
  antecipados e `MAX_CONCURRENT_STREAMS` (REFUSED_STREAM).
- Defesas: Rapid Reset (CVE-2023-44487), inundação de PING/SETTINGS/frames
  vazios, CONTINUATION sem fim (CVE-2024-27316) → GOAWAY `ENHANCE_YOUR_CALM`.
- Um stream rejeitado também tem seu bloco HPACK decodificado, assim a tabela
  dinâmica não perde a sincronia.

h2c, `/api/health`, 4 núcleos (`examples/h2bench.rs`, cliente próprio):

| 4 conexões × 32 streams | 32 × 8 | 1 × 1 (latência p50) |
| --- | --- | --- |
| **~229.000 req/s, p50 0,58 ms** | **~266.000 req/s** | **~19.700 req/s (46 µs)** |

## TLS 1.3 e PKI

Sem OpenSSL nem crates: o TLS 1.3 (RFC 8446) e toda a criptografia são
escritos sobre a `std` (com AES-NI/PCLMULQDQ por `std::arch` quando a CPU
os tem). Uma mesma porta serve HTTPS com HTTP/1.1, HTTP/2 (ALPN `h2`) e
WebSocket (`wss://`).

```rust,ignore
let mut app = App::new();
let tls = app.enable_tls()?;   // CA local descartável + folha localhost/127.0.0.1
std::fs::write("ca.pem", tls.ca().unwrap().certificate_pem())?;
app.run("127.0.0.1:8443")?;    // https://
```

```bash
cargo run --release --example https
curl --cacert /tmp/wsbuilder-ca.pem --http2 https://localhost:8443/api/tls
```

- **Primitivas**: SHA-256/384/512, HMAC, HKDF; AES-128/256-GCM e
  ChaCha20-Poly1305; X25519, Ed25519, P-256/P-384 (ECDSA RFC 6979 e ECDH,
  fórmulas completas, tempo constante); RSA PKCS#1 v1.5 e PSS.
- **X.509**: DER estrito, PEM, emissão e verificação de cadeias, SAN,
  restrições de nome, RFC 6125 e repositório de raízes do sistema.
- **TLS 1.3** servidor e cliente: HelloRetryRequest, mTLS, ALPN, SNI,
  KeyUpdate, `close_notify`. Interoperável com `openssl s_client`,
  `openssl s_server` e curl. HTTP em texto claro na porta TLS recebe um 400
  legível.
- **PKI** (`pki.rs`): `CertificateAuthority`,
  `TlsMaterial` e `CertificateManager` estático ou rotativo, com `provider` e
  `on_rotate` para guardar o material. O servidor pede a configuração em
  cada conexão: um certificado rotacionado entra em vigor sem reiniciar. A
  chave privada nunca é gravada em disco.
- **Cliente**: `HttpClient` (e, portanto, `RpcClient` e os destinos do
  ProxyI) fala `https://` com as raízes do sistema; `with_tls(...)` altera
  raízes, ALPN ou certificado de cliente.

4 núcleos, certificado ECDSA P-256, X25519 (`openssl s_time` e `examples/h2bench.rs`):

| Handshakes/s (3 clientes) | HTTP/2 sobre TLS, 4 × 32 | 1 × 1 (p50) |
| --- | --- | --- |
| **~1.410** | **~167.000 req/s** | **~14.700 req/s (60 µs)** |

## Pós-quântica (ML-KEM e ML-DSA)

A troca de chaves do TLS é **híbrida por padrão**, como no Chrome
e no Firefox: `X25519MLKEM768` (X25519 + ML-KEM-768,
FIPS 203). O segredo resiste a um computador quântico enquanto qualquer uma
das duas metades aguentar; um par sem ML-KEM continua entrando por X25519 sem
HelloRetryRequest.

- `mlkem.rs`: ML-KEM-512/768/1024 próprio sobre SHA-3/SHAKE (`sha3.rs`,
  FIPS 202), com rejeição implícita em tempo constante. Passa nos **240
  vetores oficiais do NIST** (ACVP: keygen, encaps, decaps, validação de
  chaves).
- Grupos TLS: `X25519MLKEM768`, `SecP256r1MLKEM768`, `SecP384r1MLKEM1024`,
  `MLKEM768`, `MLKEM1024` e os clássicos. Política `KeyExchange::{Hybrid,
  PostQuantum, Classical}` (`key_exchange` em `ManagerOptions`).
- `request.tls_info` informa `"key_exchange": "X25519MLKEM768"` e
  `"post_quantum": true`.
- Interoperável com **OpenSSL 3.5** (os 8 grupos, como cliente e como
  servidor), **Go 1.24** (`X25519MLKEM768` por padrão) e curl/OpenSSL 3.0
  (recorre ao X25519).

### Certificados e assinaturas ML-DSA

As **assinaturas** também podem ser pós-quânticas: ML-DSA-44/65/87 (FIPS 204)
em certificados X.509 e no `CertificateVerify` do TLS 1.3.

```rust,ignore
let mut app = App::new();
app.enable_tls_with(ManagerOptions {
    key_type: KeyType::parse("ml-dsa-65")?, // CA e folha ML-DSA
    ip_addresses: vec!["127.0.0.1".parse()?],
    ..ManagerOptions::default()
})?;
```

```bash
cargo run --release --example https -- 127.0.0.1:8443 /tmp/pq-ca.pem ml-dsa-65
cargo run --release --example https -- get https://localhost:8443/api/tls /tmp/pq-ca.pem
# TLSv1.3 TLS_AES_128_GCM_SHA256 X25519MLKEM768 post_quantum=true signature=ML-DSA-65
```

- `mldsa.rs`: assinatura pura com contexto, *hedged* e determinística, mais as
  interfaces internas e *external mu*. Passa nos **480 vetores oficiais do
  NIST** (ACVP: keygen, sigGen, sigVer).
- X.509 conforme a RFC 9881: `id-ml-dsa-44/65/87` sem parâmetros e chave pública
  crua. PKCS#8 é escrito na forma `seed`, a mesma do OpenSSL 3.5; são
  lidas as formas `seed`, `expandedKey` e `both`.
- TLS (draft-ietf-tls-mldsa): esquemas `mldsa44` (0x0904), `mldsa65` (0x0905)
  e `mldsa87` (0x0906), tanto no servidor quanto em mTLS. `tls_info` acrescenta
  `"signature": "ML-DSA-65"` e `"post_quantum_signature": true`.
- `KeyType::MlDsa` na PKI: com folhas ML-DSA, a CA local também assina
  com ML-DSA, então a cadeia é pós-quântica de ponta a ponta.
- Interoperável com **OpenSSL 3.5** nos dois sentidos e nos três níveis:
  o OpenSSL verifica nossas cadeias e assinaturas, e nosso cliente verifica
  um servidor OpenSSL com certificados ML-DSA.

### Cifragem híbrida e tokens ML-DSA

Para a aplicação: selar dados para uma chave pública e assinar tokens. O
formato é estável, então o que foi selado ou assinado com uma versão pode ser
aberto ou verificado com as seguintes.

```rust,ignore
use wsbuilder::{pqc, tokens::TokenOptions};

// Selar um segredo para quem tiver a chave privada (X25519 + ML-KEM-768).
let private = pqc::generate_kem_key("X25519-ML-KEM-768")?;
let blob = pqc::seal(&private.public_key(), b"segredo", b"user:42")?;
assert_eq!(pqc::open_sealed(&private, &blob, b"user:42")?, b"segredo");
std::env::set_var("APP_KEY", private.to_text()); // -----BEGIN WSBUILDER PQ PRIVATE KEY-----

// Tokens tipo JWT assinados com ML-DSA-65.
let tokens = app.enable_pq_tokens(TokenOptions { issuer: Some("auth.internal".into()), ..Default::default() })?;
let token = tokens.issue(&obj! { "sub" => "ada" })?; // wspq1.<claims>.<assinatura>
app.api("/me", tokens.protect(|_r: &Request, claims: &Json| Response::json(claims)));
```

- `pqc.rs`:
  - Chaves `WSPQ` (bytes, base64 ou armadura PEM) que guardam só a semente.
  - KEM híbrido no estilo X-Wing (SHA3-256 sobre os dois segredos), HKDF-SHA256
    e ChaCha20-Poly1305 com `aad`.
  - `sign`/`verify` ML-DSA e `status()`.
- `tokens.rs`:
  - `sign_token`/`verify_token` com `exp`, `nbf`, `iss`, `aud` e `kid`, e
    rotação de chaves.
  - `TokenAuthority` com `protect` (401 com `WWW-Authenticate`) e
    `protect_with` (403 se a verificação extra falhar).
  - Um serviço que só verifica não guarda nada com que se possa emitir.

| Operação (1 núcleo) | Tempo |
| --- | --- |
| ML-KEM-768 keygen / encaps / decaps | 62 / 67 / 78 µs |
| ML-DSA-44 keygen / assinatura / verificação | 101 / 432 / 108 µs |
| ML-DSA-65 keygen / assinatura / verificação | 194 / 689 / 177 µs |
| ML-DSA-87 keygen / assinatura / verificação | 277 / 810 / 289 µs |
| X25519 | 84 µs |
| ECDSA P-256 assinatura / verificação | 71 / 238 µs |
| `seal` / `open_sealed` 1 KB (X25519-ML-KEM-768) | 291 / 229 µs |
| token: emitir / verificar (ML-DSA-65) | 1,0 / 0,34 ms |

## HTTP/3 e QUIC

QUIC, QPACK e HTTP/3 escritos do zero sobre o TLS 1.3 próprio (o mesmo
`ServerHandshake`/`ClientHandshake`, por mensagens). A troca de chaves
padrão é a híbrida pós-quântica X25519MLKEM768.

```rust,ignore
use wsbuilder::http3_server::{Http3Options, Http3Server};
use wsbuilder::http3_client::Http3Client;

let app = app.finalize(); // com app.enable_tls() chamado antes
let h3 = Http3Server::bind(app.clone(), "0.0.0.0:8443", None, Http3Options::default())?;
h3.start()?;                       // UDP 8443
Server::bind(app, "0.0.0.0:8443", ServerConfig::default())?.spawn(); // TCP 8443 (h1/h2)
// as respostas TCP podem anunciá-lo com o cabeçalho Alt-Svc: h3.alt_svc()

let client = Http3Client::new("localhost", 8443, TlsClientConfig::with_trust(trust));
let r = client.get("/api/info")?;  // um stream QUIC por requisição, conexão reutilizada
```

- `quic/`:
  - Pacotes longos e curtos com proteção de cabeçalho, chaves Initial,
    Handshake e 1-RTT (vetores do apêndice A da RFC 9001).
  - ACK por intervalos, NewReno, PTO e limite antiamplificação de 3x.
  - Retry com token HMAC (`require_address_validation`) e validação de caminho.
  - Controle de fluxo por stream e por conexão, e remontagem com teto de memória.
- `http3_server.rs`:
  - Uma thread é dona do socket e das conexões; os handlers rodam em um pool
    de 32 e enfileiram bytes.
  - As respostas em streaming têm contrapressão; um corpo grande
    demais recebe 413.
  - WebSocket por `CONNECT` estendido (RFC 9220) com os mesmos handlers
    `app.ws(..)` usados por TCP.
- `http3_client.rs`: o cliente. Verifica o
  certificado e aceita mTLS. Reconecta quando os streams se esgotam ou a
  conexão fica ociosa, e cancela com `H3_REQUEST_CANCELLED` ao vencer o
  prazo.

Testado sobre UDP real: GET, POST de 60 KB, streaming, 404, RPC e
WebSocket, sempre com X25519MLKEM768 negociado. Para testar à mão:
`cargo run --release --example http3` e `... --example http3 -- get URL CA.pem`.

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

let db = Database::open("app.db")?;          // WAL, cache de 10 MB, mmap, foreign_keys
User::create_table(&db)?;
let ada = User::create(&db, User { id: None, name: "Ada".into(), tags: arr!["admin"] })?;
let adults = User::objects(&db).filter("name__istartswith", "a").order_by(&["-id"]).paginate(1, 20).all()?;
db.transaction(|db| { /* ... */ Ok::<_, DbError>(()) })?;  // aninháveis com SAVEPOINT
```

- **SQLite carregado com `dlopen`.** Usa a `libsqlite3` do sistema, mas
  sem vinculá-la ao compilar: o binário
  inicia mesmo que ela falte e só o ORM devolve o erro. `WSBUILDER_SQLITE_LIB`
  escolhe outro caminho.
- **Operadores no nome do campo** (`name__icontains`):
  - `eq`, `ne`, `gt`, `gte`, `lt`, `lte`, `like`, `ilike`, `in`, `not_in`
    e `isnull`.
  - `contains`, `startswith` e `endswith`, com sua variante `i`. Nestes,
    `%` e `_` são literais.
  - `update` e `delete` sobre um `QuerySet` com `limit` afetam só as
    linhas selecionadas.
- **Réplicas e otimizações:** `using("replica")` distribui as leituras
  entre conexões `mode=ro`. `Database::open_optimized` adiciona réplicas e
  PRAGMAs de desempenho em uma chamada.

## IA básica

```rust,ignore
use wsbuilder::ia::{FitOptions, NeuralNetwork, describe_data, HashingTextVectorizer};

let mut net = NeuralNetwork::new(Some(7), 0.3, "mse", "regression", 0.5)?;  // mesma semente = mesmos pesos
net.add_dense(8, Some(3), "tanh")?;
net.add_dense(1, None, "linear")?;
let history = net.fit(&x, &y, &FitOptions { epochs: 500, batch_size: Some(16), ..FitOptions::default() })?;
let report = net.predict_with_metrics(&x[0], None, None, 0.95)?;  // previsão, desvio, incerteza
net.save("rede.ndjson", "F64", None)?;                             // formato NDJSON do wsbuilder
let stats = describe_data(&valores, 0.95)?;                       // média, variância, incerteza expandida
let features = HashingTextVectorizer::default().transform("Olá mundo")?;
```

- **Resultados reproduzíveis bit a bit.** Os pesos são inicializados com um
  Mersenne Twister MT19937 (`pyrandom.rs`), as somas são compensadas
  (Neumaier e `fsum`) e a inversa da normal é o algoritmo AS241. Uma
  rede com `seed=7` termina sempre com os mesmos pesos, o mesmo histórico de
  perdas e o mesmo arquivo `.ndjson` byte a byte (`tests/ia.rs` verifica isso
  com os dados de referência de `tests/data/ia`).
- **Modelos NDJSON** (`ndjson_model.rs`): F64/F32/F16/BF16/I32/I64 em JSON ou
  base64, e os blocos ggml `Q8_0`, `Q4_0`…`Q6_K` e de `IQ1` a `IQ4` com sua dequantização
  (`weights.rs`). O leitor indexa o arquivo e lê cada tensor (ou uma
  única linha) sob demanda.
- **Texto, áudio e regressão linear:** `ByteTokenizer`,
  `HashingTextVectorizer` (BLAKE2b próprio, NFC e `casefold` com as tabelas
  do Unicode 15.1), leitura de WAV PCM e
  `audio_features`, e `Predictor` (mínimos quadrados com QR pivotado).
- **Treinamento em segundo plano** com `submit_training_task` sobre o
  `TaskManager`; cancelar a tarefa interrompe o treinamento.

## Tokenizadores, pesos e modelo de linguagem nativo

```rust,ignore
use wsbuilder::bpe::{BPETokenizer, BpeOverrides, ChatOptions};
use wsbuilder::ia_lm::{ByteLanguageModel, GenerateOptions, LmFitOptions};
use wsbuilder::weights::open_weights;

let tok = BPETokenizer::from_pretrained_dir("Qwen3-0.6B", &BpeOverrides::default())?;  // tokenizer.json + config
let ids = tok.encode_chat(&mensagens, &ChatOptions::default())?;   // template Qwen3 sem injeção de turnos
let pesos = open_weights("modelo.gguf")?;                          // GGUF v2/v3, safetensors e shards por mmap
let mut lm = ByteLanguageModel::new(24, 12, &[96], Some(7))?;      // modelo de bytes próprio
lm.fit(&["olá mundo"], &LmFitOptions::default())?;
let texto = lm.generate("olá", &GenerateOptions { seed: Some(1), ..GenerateOptions::default() })?;
```

- **BPE em nível de byte** (`bpe.rs`): GPT-2, Qwen2/Qwen3, Llama 3, Tekken e Seed.
  As regex de divisão (`\p{L}`, `\p{N}`, lookahead) são analisadores
  escritos à mão que seguem o backtracking da regex; tokens adicionados com
  `lstrip`/`rstrip`/`single_word`, normalizadores NFC/NFKC..., leitura de
  `tokenizer.json`, `tokenizer_config.json` e metadados GGUF, `to_json`,
  decodificador em streaming e o template de chat do Qwen3.
- **SentencePiece** (`spm.rs`): vocabulários `llama` de GGUF (Llama 2,
  Mistral, Gemma, Phi-3) com a ordem de fusão do llama.cpp e tokens `<0xXX>`.
- **Leitores de pesos** (`weights.rs`): safetensors (também divididos em shards
  com índice) e GGUF v2/v3 por `mmap` (libc), com limites contra arquivos
  hostis e dequantização dos blocos ggml.
- **`ByteLanguageModel`** (`ia_lm.rs`): um modelo de linguagem de bytes próprio
  (embeddings, camadas `tanh`, softmax de 258 tokens), treinamento,
  amostragem com `temperature`/`top_k`/`top_p`/`repeat_penalty`/`stop`,
  `NativeBackend` e treinamento em uma tarefa com progresso em seus metadados.
- **Verificado com dados de referência** (`tests/data`): as mesmas
  tokenizações (centenas de textos Unicode aleatórios, erros incluídos),
  os mesmos pesos após treinar, o mesmo texto gerado com a mesma
  semente e os mesmos arquivos NDJSON byte a byte (`tests/bpe.rs`,
  `tests/spm.rs`, `tests/weights.rs`, `tests/ia_lm.rs`).

## Modelos de linguagem (LLM)

```rust,ignore
use wsbuilder::graph::{GraphChatOptions, GraphModel, GraphModelOptions};
use wsbuilder::ia_lm::GenerateOptions;
use wsbuilder::llm::{install_llm, LanguageModel, LlmRoutes, LoadOptions, ModelStore};
use wsbuilder::models;

let modelo = GraphModel::load("qwen3-0.6b-q8_0.gguf", &GraphModelOptions::default())?;  // GGUF por mmap
let opcoes = GenerateOptions { max_tokens: Some(64), temperature: Some(0.0), ..Default::default() };
let resposta = modelo.chat(&"olá".into(), &GraphChatOptions::default(), None, &opcoes)?;

let m = models::import_gguf("qwen3.gguf", None)?;
m.save("/modelos/qwen3")?;                     // qwen3.json, qwen3.ndjson, qwen3.tokenizer.json

let repositorio = ModelStore::new(None)?;          // $WSBUILDER_MODELS ou ~/.cache/wsbuilder/models
let registro = repositorio.import_file("qwen3.gguf", None, None, false, true, Some("gguf"))?;
let bot = repositorio.load(&registro.id, &LoadOptions::default())?;
install_llm(&mut app, Some(repositorio.into()), LlmRoutes::default())?;  // /api/llm/* e /v1/chat/completions
```

Um modelo Qwen3, Qwen3-Coder ou Seed-OSS, ou qualquer servidor OpenAI, pode pedir que se chame uma ferramenta:

```rust,ignore
let ferramentas = [Json::parse(r#"{"type": "function", "function": {"name": "tempo",
    "description": "O tempo de hoje em uma cidade.", "parameters": {"type": "object",
    "properties": {"cidade": {"type": "string"}}, "required": ["cidade"]}}}"#)?];
let mut mensagens = vec![obj!("role" => "user", "content" => "Como está o tempo em Havana?")];
let resposta = bot.chat_tools(&Json::Array(mensagens.clone()), &ferramentas, &opcoes)?;
mensagens.push(resposta.message());
for chamada in &resposta.tool_calls {  // name, arguments (Json), id
    let resultado = executar(&chamada.name, &chamada.arguments);  // seu código: confira os argumentos
    mensagens.push(obj!("role" => "tool", "tool_call_id" => chamada.id.as_str(), "content" => resultado));
}
let resposta = bot.chat_tools(&Json::Array(mensagens), &ferramentas, &opcoes)?;
```

- **Motor de grafos** (`graph.rs`): o `model.json` do wsbuilder é compilado para
  uma lista de operações (RMSNorm/LayerNorm, lineares fundidas, RoPE
  normal/NeoX/YaRN/Llama 3, atenção GQA com janela deslizante e
  *softcapping*, SwiGLU/GeGLU, MoE com especialistas compartilhados), com cache
  KV reutilizável entre chamadas, *prefill* em lotes e os templates de chat
  de Qwen, Llama 3, Gemma, Phi-3, DeepSeek, Seed-OSS e Mistral
  (v1/v3/v7/Tekken).
- **Álgebra** (`accel.rs`): matrizes F32/F16/BF16 e blocos ggml
  (`Q4_0`…`Q8_0`, `Q2_K`…`Q6_K` e de `IQ1` a `IQ4`) sem dequantizar, multiplicadas por linhas em
  um pool de threads com uma ordem de somas fixa: o resultado é o mesmo com
  qualquer número de threads e em qualquer CPU. Há núcleos para x86-64 (AVX-512
  VNNI, AVX-VNNI, AVX2 e SSE4.1), para ARM de 64 bits (`i8mm`, `dotprod` e NEON) e outro em Rust
  para as demais; `examples/accel_bench.rs` os compara no seu equipamento sem
  nenhum modelo. Não há modos a escolher: as quantizadas são sempre multiplicadas em
  int8, com mais bits onde a entrada tem valores atípicos, as demais em `f32`, e o
  cache KV fica em `f16`. `examples/llm_bench.rs` mede a velocidade com um modelo, e
  `examples/llm_check.rs`, quanto ele se afasta do núcleo `reference`, que faz as
  contas exatas e só serve para verificar. Por padrão usa-se uma thread por núcleo
  físico, sem contar os pequenos se houver de dois tamanhos; com `AccelOptions::threads` pede-se outro número.
- **Várias conversas** (`graph.rs`): um `GraphModel` lembra as últimas, de modo que a
  cada turno só lê o que é novo, e as que escrevem ao mesmo tempo em várias threads
  são calculadas em um mesmo lote. O texto é o mesmo que em separado. O que é lembrado
  ocupa no máximo o mesmo que uma conversa de `max_context` tokens e é liberado com
  `close`.
- **Prompts longos e calor** (`graph.rs`): `GraphStream::read_prompt` acompanha a
  leitura do prompt e pode cancelá-la; `GraphModel::save_cache` e `load_cache`
  guardam em um arquivo o que já foi lido. Ao escrever, os tokens que repetem
  partes do texto são verificados em lotes, sem mudar o resultado
  (`GraphModelOptions::lookup`), e `GraphModelOptions::duty` intercala pausas
  para que o equipamento esquente menos.
- **Modelo rascunho** (`graph.rs`, `llm.rs`): um modelo pequeno escreve à frente e o
  grande verifica vários tokens em um lote; o texto é o mesmo. O tempo é medido enquanto
  se escreve, e o rascunho se afasta se não compensa. `ModelStore::load` o coloca sozinho
  se houver guardado outro da mesma arquitetura e vocabulário que ocupe um quarto ou
  menos; à mão, com `GraphModel::set_draft`. Com Qwen3 8B e 0.6B (`Q4_K_M`, 4 núcleos com
  AVX-512) o código sai até 1,7 vezes mais rápido e a prosa, entre 1,1 e 1,2; com 4B, o
  código entre 1,2 e 1,4 e a prosa quase igual. Ocupa também a memória do pequeno. `examples/llm_bench.rs` o mede no seu
  equipamento.
- **Ferramentas** (`tools.rs`, `llm.rs`): `LanguageModel::chat_tools` e
  `stream_chat_tools` dão ao modelo funções descritas como na API da OpenAI e
  devolvem à parte as chamadas que ele pede, com os argumentos do tipo que diz o seu
  esquema. A biblioteca nunca executa nada. Com um GGUF, por enquanto com Qwen3, Qwen3-Coder e Seed-OSS; os
  outros modelos de chat respondem com um erro. As rotas `/v1/chat/completions` e
  `/api/llm/chat` aceitam `tools`, com `tool_choice` `auto` ou `none`.
- **GGUF** (`graph_convert.rs`): um `.gguf` é executado como está, mapeado
  em memória e pré-carregado no cache de páginas, ou é convertido para o formato
  de grafo (F32/F16/BF16, quantizados byte a byte).
- **Repositório e serviço** (`llm.rs`): `ModelStore` (manifestos, SHA-256,
  importar, baixar, converter, exportar, verificar), downloads HTTPS
  retomáveis que não repassam o token a outro host, `LanguageModel` sobre o
  backend nativo, o de grafos ou qualquer servidor OpenAI, e rotas HTTP com
  streaming NDJSON e SSE compatíveis com clientes da OpenAI.
- **Testes:** `tests/accel.rs` compara os kernels com resultados de
  referência bit a bit; `tests/graph.rs` executa um modelo minúsculo em lotes e
  passo a passo; `tests/llm.rs` cobre o repositório, os downloads
  (redirecionamentos, retomada, checksums), os backends e as rotas HTTP.

## Módulos

| Área | Módulos | O que inclui |
| --- | --- | --- |
| App e rotas | `app.rs`, `router.rs` | rotas `{id:int}`, `{x:path}`, 405/404/308, OPTIONS, CORS, docs |
| HTTP/1.x | `http.rs`, `http1.rs` | keep-alive, pipelining, chunked + trailers, 100-continue, HTTP/1.0 e 0.9 |
| Servidor | `server.rs` | limites, 503 por saturação, linger-close, SIGTERM |
| Workers por view | `workers.rs` | menos carregado, 503/504, afinidade com cookie HMAC |
| WebSocket | `ws.rs` | RFC 6455, fragmentos, ping/pong, keepalive, origem |
| Segurança | `security.rs` | CIDR, ACL, rate limit, bloqueios, `X-Forwarded-For` |
| Métricas | `metrics.rs`, `access.rs` | JSON e NDJSON, teto de streams |
| Cache | `cache.rs` | TTL, LRU, tags, `incr`, cache de views |
| Tarefas | `tasks.rs` | estados, cancelamento, grupos, periódicas |
| Logs | `logs.rs` | NDJSON + console |
| CLI demo | `main.rs` | servidor de demonstração com métricas e docs |
| RPC + CBOR | `rpc.rs`, `cbor.rs`, `client.rs` | RFC 8949 (vetores do apêndice A), negociação CBOR/JSON, cliente HTTP/1.1 com pool |
| DNS / mDNS | `dns.rs`, `mdns.rs` | 90 tipos, curingas, CNAME, EDNS/TC, upstreams; mDNS/DNS-SD próprio |
| Proxy reverso | `proxy.rs`, `access.rs`, `regex.rs` | regras, 13 balanceamentos, métricas com IC de 95%, dashboard, streaming, guard |
| HTTP/2 + HPACK | `http2.rs`, `hpack.rs` | h2c e h2 sobre TLS (ALPN), multiplexação, controle de fluxo, trailers, defesas CVE |
| TLS 1.3, PKI | `tls.rs`, `pki.rs`, `x509.rs`, `asn1.rs`, `ec.rs`, `rsa.rs`, `aead.rs`, `hash.rs`, `bignum.rs` | servidor e cliente, mTLS, HRR, rotação sem reiniciar; criptografia própria com AES-NI |
| Pós-quântica | `mlkem.rs`, `mldsa.rs`, `pqc.rs`, `tokens.rs`, `sha3.rs` | ML-KEM e ML-DSA (vetores NIST), TLS híbrido por padrão, certificados e assinaturas TLS ML-DSA, `seal`/`open_sealed` e tokens ML-DSA |
| HTTP/3 + QUIC | `quic/`, `qpack.rs`, `http3.rs`, `http3_server.rs`, `http3_client.rs` | vetores RFC 9001/9204, Retry, perdas e PTO, WebSocket RFC 9220, cliente |
| ORM SQLite | `orm.rs`, `sqlite.rs` | modelos com `model!`, `QuerySet`, transações aninhadas, réplicas `mode=ro` |
| IA básica | `ia.rs`, `predicts.rs`, `ia_text.rs`, `ia_audio.rs`, `ndjson_model.rs`, `pyrandom.rs`, `unicode.rs`, `blake2.rs` | redes densas, estatística com incerteza, `Predictor`, características de texto e áudio, modelos NDJSON; resultados reproduzíveis bit a bit |
| Tokenizadores e pesos | `bpe.rs`, `spm.rs`, `weights.rs`, `ia_lm.rs` | BPE (GPT-2/Qwen/Llama 3/Tekken/Seed) e SentencePiece, safetensors/GGUF por mmap, modelo de linguagem de bytes |
| LLM | `llm.rs`, `tools.rs`, `graph.rs`, `accel.rs`, `graph_convert.rs`, `models.rs` | Qwen2/3 (+MoE), Llama, Mistral, Gemma 1-3, Phi-3, DeepSeek-R1, Mixtral, Seed-OSS; GGUF como está ou convertido; repositório, downloads, API compatível com a OpenAI |

## Desenvolvimento

```bash
cargo test                 # 188 testes unitários + 84 de integração (TCP/UDP/QUIC/multicast/TLS reais, vetores NIST)
cargo clippy --all-targets # sem avisos
cargo build --release      # binário otimizado (LTO) em target/release/wsbuilder
```

Binário 100% estático para qualquer Linux x86_64:

```bash
rustup target add x86_64-unknown-linux-musl
cargo build --release --target x86_64-unknown-linux-musl
```

Exemplo de serviço systemd:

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

Ao receber `SIGTERM` (`systemctl stop`), o servidor deixa de aceitar
conexões, espera as que estão em andamento (`graceful_shutdown_timeout`) e
termina.

## Projeto

- [Releases](https://github.com/jorgelsc-dev/wsbuilder/releases) e [CHANGELOG.md](CHANGELOG.md): mudanças de cada versão.
- [CONTRIBUTING.md](CONTRIBUTING.md): como compilar, testar e propor mudanças.
- [SECURITY.md](SECURITY.md): versões suportadas e como relatar uma vulnerabilidade.
- [CODE_OF_CONDUCT.md](CODE_OF_CONDUCT.md): código de conduta.
- Perguntas e ideias: [Discussions](https://github.com/jorgelsc-dev/wsbuilder/discussions).

## Licença

MIT. Veja [LICENSE](LICENSE).
