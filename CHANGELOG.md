# Changelog

Todos los cambios relevantes de este proyecto se documentan en este archivo.

El formato sigue [Keep a Changelog](https://keepachangelog.com/es-ES/1.1.0/)
y el proyecto usa [Versionado Semántico](https://semver.org/lang/es/). Mientras
la versión sea 0.x, una versión menor (0.Y.0) puede incluir cambios
incompatibles en la API.

Desde la 0.1.0, las notas de cada versión se generan a partir de los títulos de
los PR fusionados y se publican en
[GitHub Releases](https://github.com/jorgelsc-dev/wsbuilder/releases).

## [0.1.0]

Primera versión pública. Framework web en Rust sin dependencias: todo está
escrito sobre `std` (y la libc del sistema por `extern "C"`).

### Añadido

- **App y rutas**: `App` con vistas, APIs y WebSocket; patrones `{id:int}` y
  `{x:path}`; 404/405/308, `OPTIONS`, CORS, documentación de la API en
  `/docs` y `/docs.json`; workers por vista con afinidad por cookie HMAC.
- **HTTP/1.x**: keep-alive, pipelining, chunked con trailers, `100-continue`,
  HTTP/1.0 y 0.9; servidor con límites, 503 por saturación, linger-close y
  apagado ordenado con `SIGTERM`.
- **HTTP/2** (h2c y h2 por ALPN) con HPACK, multiplexado, control de flujo,
  trailers y defensas frente a Rapid Reset y otras CVE conocidas.
- **HTTP/3 y QUIC** (RFC 9000/9001/9002/9114/9204): QPACK, Retry,
  recuperación de pérdidas y PTO, validación de rutas, WebSocket sobre HTTP/3
  (RFC 9220) y cliente HTTP/3.
- **WebSocket** (RFC 6455): fragmentos, ping/pong, keepalive, límites y
  comprobación de origen.
- **TLS 1.3 y PKI** propios: servidor y cliente, mTLS, HelloRetryRequest,
  rotación de certificados sin reinicio, CA local, X.509, ASN.1/DER y PEM;
  primitivas SHA-2, SHA-3, HMAC, HKDF, AES-GCM (AES-NI), ChaCha20-Poly1305,
  P-256/P-384, X25519, Ed25519 y RSA.
- **Criptografía poscuántica**: ML-KEM (FIPS 203) y ML-DSA (FIPS 204)
  verificados con vectores NIST ACVP; grupos híbridos de TLS
  (X25519MLKEM768 por defecto), certificados y firmas TLS ML-DSA, cifrado
  híbrido `seal`/`open_sealed` y tokens firmados con ML-DSA.
- **RPC con CBOR** (RFC 8949), negociación CBOR/JSON y cliente HTTP/1.1 con
  pool de conexiones.
- **Proxy inverso (ProxyI)**: reglas por host y ruta, 13 estrategias de
  balanceo, métricas, dashboard y streaming.
- **DNS y mDNS**: servidor DNS local con 90 tipos de registro, comodines,
  EDNS/TC y reenvío a upstreams; mDNS/DNS-SD para publicar, resolver y
  descubrir servicios.
- **ORM SQLite** (`libsqlite3` cargada con `dlopen`): modelos con `model!`,
  `QuerySet`, transacciones anidadas y réplicas de solo lectura.
- **Infraestructura**: seguridad (CIDR, ACL, rate limit, bloqueos), métricas
  JSON/NDJSON, caché KV y de vistas, tareas en segundo plano y logs NDJSON.
- **IA y LLM locales**: redes densas y estadística reproducibles bit a bit,
  tokenizadores BPE y SentencePiece, lectores safetensors/GGUF por `mmap` con
  decuantización ggml, motor de grafos con kernels nativos y caché KV para
  Qwen2/3, Llama, Mistral, Gemma, Phi-3 y DeepSeek-R1; almacén de modelos y
  API compatible con OpenAI (`/v1/chat/completions`).
- **CLI** `wsbuilder` con app de demostración, métricas y documentación.

[0.1.0]: https://github.com/jorgelsc-dev/wsbuilder/releases/tag/v0.1.0
