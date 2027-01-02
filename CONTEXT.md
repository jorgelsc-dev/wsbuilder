# Arquitectura de wsbuilder

Mapa del código: qué hay en cada módulo y las decisiones de diseño que
conviene conocer antes de cambiarlo.

## Principio

**Cero dependencias.** `[dependencies]` en `Cargo.toml` está vacío: solo se
usa `std` (y la libc del sistema vía `extern "C"` para `signal`, `mmap` y,
en `mdns.rs`, `SO_REUSEPORT`, `IP_MULTICAST_IF`, `getifaddrs` y
`gethostname`; `libsqlite3` se carga con `dlopen`). Los límites por defecto,
los mensajes de error y los formatos JSON/NDJSON forman parte de la API.

## Estructura

```text
src/lib.rs        reexportaciones y tabla de modulos
src/main.rs       CLI y app demo (parser de argumentos propio)
src/app.rs        App, WsRoute, dispatch, CORS, docs, cookies de afinidad
src/router.rs     Route, Router, Pattern ({id:int}, {x:path}) con backtracking
src/http.rs       Headers, Request, Response, Body, IntoResponse, query, cookies
src/http1.rs      Reader con buffer, parser HTTP/1.x, chunked, write_response
src/server.rs     Server, ServerConfig, StopHandle, senales, upgrade a WebSocket
src/workers.rs    ThreadPool (conexiones) y RoutePool (workers por vista)
src/ws.rs         WebSocket RFC 6455, WsSender, origenes, handshake
src/security.rs   Network (CIDR), AclRule (glob), SecurityPolicy
src/metrics.rs    AppMetrics, snapshot JSON, stream NDJSON
src/cache.rs      MemoryCache (KV) y ViewCache (respuestas)
src/tasks.rs      TaskManager, TaskHandle, TaskContext
src/logs.rs       Logger NDJSON y consola
src/json.rs       Json, parser, serializador, macros obj!/arr!
src/cbor.rs       Cbor (RFC 8949), to_vec/from_slice, macros cbor_map!/cbor_array!
src/client.rs     HttpClient HTTP/1.1 con pool keep-alive, Url, Connector, tls_connector (https)
src/rpc.rs        Codec, RpcError, rpc_endpoint (App::rpc), RpcClient, CallError
src/proxy.rs      ProxyI, ProxyRule, ProxyTarget, Balance, MetricsBucket, dashboard
src/access.rs     EndpointGuard (redes privadas, token, streams) y stream_query
src/dns.rs        LocalDNSServer UDP, mensajes DNS, encoders de RDATA, upstreams, query()
src/mdns.rs       LocalMDNSServer, discover_mdns_services, MDNSService, FFI sys (Linux)
src/hpack.rs      HPACK (RFC 7541): Huffman, tabla dinamica, Encoder/Decoder
src/http2.rs      HTTP/2 h2c: marcos, settings, control de flujo, serve_connection
src/regex.rs      Regex propia en tiempo lineal (search, (?i), clases, {m,n})
src/crypto.rs     sha1, sha256, hmac_sha256, base64, hex, uuid4, random_bytes
src/hash.rs       SHA-256/384/512, Hmac, HKDF, hkdf_expand_label (TLS 1.3)
src/aead.rs       AES-GCM (AES-NI + PCLMUL o software), ChaCha20-Poly1305
src/bignum.rs     enteros grandes, Montgomery generico (RSA, setup de curvas)
src/ec.rs         P-256/P-384 (aritmetica fija 4/6 limbs, tablas de G), X25519, Ed25519
src/rsa.rs        RSA PKCS#1 v1.5 y PSS, CRT, generacion de claves
src/asn1.rs       DER estricto (lector/escritor), OID, tiempos, PEM
src/x509.rs       Certificate, PrivateKey, PublicKey, issue_certificate, CertificateTrust
src/tls.rs        TLS 1.3: ServerHandshake/ClientHandshake por mensajes, TlsStream, accept/connect
src/conn.rs       Conn (TCP o TLS) para el servidor y WebSocket
src/pki.rs        CertificateAuthority, TlsMaterial, CertificateManager (TlsProvider)
src/sha3.rs       SHA3-256/512, SHAKE128/256 (Keccak con XOF de varias llamadas)
src/mlkem.rs      ML-KEM-512/768/1024 (FIPS 203), rechazo implicito sin ramas
src/mldsa.rs      ML-DSA-44/65/87 (FIPS 204): pura con contexto, interna y external-mu
src/pqc.rs        claves WSPQ, KEM hibrido X25519+ML-KEM, seal/open_sealed, sign/verify, status
src/tokens.rs     tokens wspq1 firmados con ML-DSA, TokenAuthority (protect -> 401/403)
src/quic/         QUIC: varint, crypto (claves, HP, Retry), packet, frames, recovery (NewReno/PTO),
                  address (tokens, antiamplificacion, PATH_CHALLENGE), connection (QuicConnection, QuicSender)
src/qpack.rs      QPACK (RFC 9204): tabla estatica de 99, tabla dinamica, field sections
src/http3.rs      marcos HTTP/3, SETTINGS, RequestStream, build_request, respuestas
src/http3_server.rs Http3Server (UDP), Http3WebSocketStream (RFC 9220), alt_svc_header
src/http3_client.rs Http3Client (sesion por conexion con hilo de E/S), Http3Response
src/sqlite.rs     enlace con libsqlite3 por dlopen: Connection, Value, Row, Rows, DbError, params!
src/orm.rs        Database (cerrojo reentrante, SAVEPOINT), replicas, Field/Schema, Model + model!, QuerySet
src/timeutil.rs   now_unix, iso_utc, http_date
src/pyrandom.rs   PyRandom (MT19937 con semilla entera): random, uniform, gauss, shuffle, choices
src/unicode.rs    categorias, NFC/NFD/NFKC/NFKD, casefold, lower/upper, espacios, py_repr
src/unicode_tables.rs  tablas de Unicode 15.1 (generadas, no editar a mano)
src/blake2.rs     BLAKE2b con digest_size 1..64 y clave
src/weights.rs    dtypes, f16/bf16, decuantizacion ggml (Q4_0..Q8_K, IQ1..IQ4) -> TensorArray; lectores
                  SafetensorsReader, ShardedSafetensors y GGUFReader (mmap por libc), open_weights
src/weights/grids.rs  tablas de IQ1, IQ2 e IQ3 (generadas, no editar a mano) y como se leen sus bloques
src/bpe.rs        BPETokenizer (tokenizer.json, GGUF gpt2), pre-tokenizadores a mano, chat Qwen3,
                  Utf8StreamDecoder (decodificador UTF-8 incremental)
src/spm.rs        SentencePieceTokenizer (GGUF llama), orden de fusion de llama.cpp
src/ia_lm.rs      ByteLanguageModel, sample_token, NativeBackend, submit_lm_training_task
src/accel.rs      Matrix (F32/F64/F16/BF16/ggml por partes, mmap), Accel (Native/Reference, pool de hilos,
                  sin modos: cuantizadas en int8, F32/F16/BF16 en f32), kernels con orden de sumas fijo
                  (mismos bits con cualquier numero de hilos y cualquier nivel SIMD: avx512, avxvnni, avx2, sse4,
                  i8mm, dotprod, neon, none). accel/int8.rs: entrada en int8, formatos ggml y producto de
                  una fila (trait Int8, una impl por CPU). accel/panel.rs: varios vectores con 16 filas
                  entrelazadas (AVX2, y AVX-VNNI y AVX-512 VNNI en asm!, por la MSRV). accel/pairs.rs: lo mismo en ARM,
                  dos filas por dos vectores (smmla o sdot, en asm!). accel/float.rs: F32/F16/BF16 en f32.
                  accel/half.rs: cache KV en f16 y su atencion por lotes de consultas. accel/narrow.rs:
                  coma flotante con registros de 128 bits (SSE y NEON)
src/tools.rs      herramientas: ToolCall, ToolCallParser (texto y llamadas por trozos), marcas de Qwen3, Qwen3-Coder y Seed-OSS
src/graph.rs      read_graph_spec, GraphTokenizer, TensorStore, compilador de ops (fusiones), GraphCache
                  (f16; f64 con reference; se guarda en un fichero: graph/saved.rs),
                  plantillas de chat, GraphModel (prefill por lotes y cancelable, forward_batch, duty),
                  GraphStream (propone tokens repetidos: Lookup, mismo texto), GraphBackend.
                  graph/shared.rs: conversaciones ya leidas (Conversations) y lotes de las generaciones
                  simultaneas (Batches: la primera que llega calcula los de todas).
                  graph/draft.rs: modelo borrador (Draft propone segun su confianza y los tiempos medidos,
                  Pace; mismo texto; no actua con otras generaciones a la vez)
src/graph_convert.rs ARCHITECTURES, build_graph desde metadatos GGUF, convert_to_graph, GGUFWeights
                  (mmap + precarga con sendfile), open_gguf, graph_tensors
src/models.rs     import_weights, import_gguf, import_model, Model (save atomico, graph, chat, import_weights)
src/llm.rs        default_model_root, detect_model_format, download_file (HTTPS, Range, sha256, sin token
                  entre hosts), ModelStore, LanguageModel + LlmBackend, OpenAICompatibleBackend, install_llm
src/ndjson_model.rs ModelReader (indice, lectura por filas) y ModelWriter (atomico), formato wsbuilder-model
src/ia.rs         estadistica (py_sum, AS241), DataSet, DenseLayer, NeuralNetwork, submit_training_task
src/predicts.rs   Predictor (QR pivoteado), transpose/matmul/matvec/matinv
src/ia_text.rs    ByteTokenizer, HashingTextVectorizer
src/ia_audio.rs   WAV PCM, audio_features, fsum
tests/server.rs   integracion sobre TCP real (HTTP y WebSocket a mano)
tests/rpc.rs      RPC de punta a punta con RpcClient
tests/proxy.rs    edge ProxyI delante de upstreams reales y sockets crudos
tests/dns.rs      DNS por UDP real: upstream lento/falsificado, saturacion, ataques
tests/mdns.rs     mDNS multicast real entre responders del mismo host
tests/http2.rs    h2c con cliente de marcos a mano: flujo, limites, Rapid Reset
tests/tls.rs      HTTPS de punta a punta: HTTP/1.1, h2 por ALPN, wss, mTLS, rotacion, PQ
tests/http3.rs    HTTP/3 sobre UDP real: cliente propio, streaming, 413, Retry, RPC, WebSocket a mano
tests/orm.rs      base en disco con WAL, replicas, transacciones concurrentes
tests/ia.rs       entrenamiento en tarea con cancelacion; redes, estadistica, texto, audio y modelos NDJSON
                  bit a bit contra tests/data/ia
tests/weights.rs  GGUF, safetensors y shards contra tests/data/weights
tests/bpe.rs      pre-tokenizadores, encode/decode, errores y chat contra tests/data/bpe
tests/spm.rs      SentencePiece contra tests/data/spm
tests/ia_lm.rs    pesos, generacion y NDJSON bit a bit contra tests/data/ia_lm
tests/accel.rs    kernel de referencia y nativo contra tests/data/accel (claves fast = int8 nativo, bit a bit)
tests/graph.rs    modelo diminuto en memoria: prefill por lotes = paso a paso, nativo ~ referencia, cache,
                  conversaciones recordadas y simultaneas = una a una
tests/llm.rs      hub HTTP local (descargas, redirecciones, Range), almacen, backend OpenAI falso, rutas
tests/pqc.rs      ML-KEM y ML-DSA contra vectores ACVP del NIST (tests/data/; MLKEM_ACVP y
                  MLDSA_ACVP=juego completo) y claves/tokens/sellos guardados (pqc_vectors.txt)
tests/wycheproof.rs vectores de C2SP/wycheproof (AEAD, HMAC/HKDF, X25519/Ed25519, ECDSA/ECDH,
                  RSA, ML-KEM, ML-DSA); solo con WYCHEPROOF_DIR (la CI clona un commit fijo)
tests/crypto_props.rs propiedades con PRNG fijo: ida y vuelta, bits alterados, API incremental
tests/data/       datos de referencia de las pruebas (no van en el paquete de crates.io)
examples/         hello (API), chat (difusion WS), bench (carga), rpc (servicio/cliente), proxy (edge),
                  dns (servidor + bench), mdns (publish/discover/resolve), h2bench (carga h2c/h2 TLS),
                  https (servidor TLS con CA local), http3 (h3 + h1/h2 en el mismo puerto, cliente),
                  crypto_bench (primitivas), llm_bench (tokens/s de un GGUF)
.github/workflows ci.yml (solo Linux: fmt, clippy, tests, doc, MSRV 1.75, Wycheproof, cobertura,
                  publish --dry-run), crypto.yml (Wycheproof en su ultima version, semanal),
                  release.yml (boton manual: version por Conventional Commits, borrador de release
                  con binarios musl y attestations; al publicarlo, crates.io), scripts/release_plan.py,
                  scorecard.yml (OpenSSF), audit.yml (cargo audit semanal),
                  benchmarks.yml (crypto_bench y bench en el job summary; manual y semanal)
.github/          dependabot.yml, CODEOWNERS, ISSUE_TEMPLATE/, pull_request_template.md
SECURITY.md, CONTRIBUTING.md, CODE_OF_CONDUCT.md, CHANGELOG.md (Keep a Changelog)
```

## Decisiones estables

- La `App` se configura con `&mut` y se congela con `finalize()` en un
  `Arc<App>`; el servidor solo ve la app congelada.
- Los handlers son `Fn(&Request) -> impl IntoResponse + Send + Sync`. Un
  panic se captura con `catch_unwind` y se responde 500 (JSON en rutas API).
- La seguridad se evalua con las cabeceras, antes de `100 Continue` y del
  cuerpo; `dispatch(req, security_checked)` evita contarla dos veces.
- Un WebSocket libera su hilo del pool y corre en un hilo propio, acotado
  por `max_ws_connections`.
- `App::before` se evalua dentro de `security_response` (el punto que consultan
  HTTP/1.1, HTTP/2, HTTP/3 y los WebSocket) y `App::after` al salir de
  `dispatch` y de `security_response`. Un filtro que falla responde 500: nunca
  deja pasar.
- `Connection::set_deadline` usa `sqlite3_progress_handler`; el `Instant` va en
  un `Box` para que su direccion no cambie al mover la conexion.
- Los endpoints RPC reciben su `Logger` en `finalize()` (`LoggerSlot`),
  porque se registran antes de `enable_logs`.
- `HttpClient` es el cliente HTTP saliente comun (RPC y proxy). `https://`
  usa `tls_connector` con las raices del sistema (cacheadas en `OnceLock`);
  `with_tls`/`with_connector` lo cambian.
- TLS: los handshakes son maquinas de estados por mensaje
  (`ServerHandshake`, `ClientHandshake`) separadas de la E/S de registros
  (`RecordIo`), para reutilizarlas en QUIC. `TlsStream` tiene mitades de
  lectura y escritura con su propio `Mutex`, asi que `try_clone` permite leer
  y escribir desde hilos distintos (HTTP/2, WebSocket).
- El servidor resuelve `ServerConfig.tls` (o `App.tls`) en cada conexion via
  `TlsProvider::server_config`; `CertificateManager` cachea la configuracion
  y solo la reconstruye al rotar.
- P-256/P-384: la aritmetica caliente usa `Fx` (Montgomery con N fijo en
  compilacion) y `k*G` usa una tabla de 16 multiplos por nibble (~150 KB por
  curva, construida en el primer uso). Firmar paso de 1050 a 125 us.
- Grupos TLS como KEM: el cliente manda `ek` (+ mitad clasica), el servidor
  encapsula y su key_share es el texto cifrado. X25519MLKEM768 pone ML-KEM
  delante; los hibridos NIST, ECDH delante (draft-ietf-tls-ecdhe-mlkem). El
  cliente hibrido ofrece dos claves (hibrida + primera clasica) para no
  provocar HRR en servidores sin PQ.
- ML-DSA en X.509 (RFC 9881): `PublicKey::MlDsa(params, pk)` y
  `PrivateKey::MlDsa(Box<MlDsaPrivateKey>)` con semilla opcional y forma
  expandida. PKCS#8 se escribe como `[0] IMPLICIT seed` (como OpenSSL 3.5);
  se leen seed, expandedKey y both (comprobando que coinciden). En TLS, la
  firma es pura con contexto vacio sobre el contenido de CertificateVerify
  (0x0904/0x0905/0x0906). `verify` exige que el esquema coincida con los
  parametros de la clave. `build_manager` crea una CA ML-DSA si las hojas lo son.
- `pqc.rs`/`tokens.rs` son formato de cable: no cambiar etiquetas
  (`wsbuilder-pqc-hybrid-kem-v1`, `wsbuilder-pqc-seal-v1`, `wsbuilder-token-v1`)
  ni ids de algoritmo. Los claims se firman con `canonical_json` (claves
  ordenadas, sin espacios, no ASCII como `\uXXXX`); `tests/pqc.rs` lo
  comprueba byte a byte contra `pqc_vectors.txt`.
  `protect` no muta la peticion: el handler recibe `(&Request, &Json)`.
- `ProxyI::dispatch` toma `self: &Arc<Self>` (el stream NDJSON necesita
  poseer el proxy). El reenvio se monta con `App::fallback` o una ruta.
- Metricas y ProxyI usan `EndpointGuard` (redes privadas por defecto); la
  app le pasa su `SecurityPolicy` en `finalize()` para resolver la IP real.
- `LocalDNSServer` se configura con metodos que consumen `self` antes de
  `start()` (usa `Arc::get_mut`); los registros viven en un `RwLock` y se
  pueden cambiar en caliente. Los valores son `Json`
  (`{nombre: {tipo: valor}}`).
- mDNS: los nombres son etiquetas crudas (`Name`), no texto con puntos,
  porque las instancias DNS-SD admiten puntos y UTF-8. Las respuestas se
  envian siempre por multicast (salvo consultas legacy con puerto origen
  distinto de 5353) para que funcione con varios responders en el mismo
  host compartiendo el puerto con `SO_REUSEPORT`.
- HTTP/2 se detecta por el preface en `handle_conn` (mismo puerto que
  HTTP/1.1). Cada conexion lee marcos en su hilo; los handlers van a hilos
  propios (tope por conexion y global `max_http2_handler_threads`) que
  esperan 2 s ociosos antes de terminar para reutilizarse: crear un hilo
  por peticion costaba x7 de rendimiento. Los cuerpos streaming tienen un
  hilo productor que espera ventana con un `Condvar`.
- QUIC: `QuicConnection` es una maquina de estados sin E/S (datagramas
  entran, datagramas salen). Solo el hilo del socket la toca; los handlers
  usan un `QuicSender` clonable (cola compartida) y un callback
  `on_outbound` que despierta al hilo con un datagrama de un socket UDP
  propio, sin pipes ni FFI. Mismo esquema en el servidor y el cliente.
- El cliente QUIC no usa session_id heredado (RFC 9001 8.4); el servidor
  difiere paquetes 1-RTT hasta terminar el handshake y descarta Initials en
  datagramas de menos de 1200 bytes.
- ORM: SQLite por `dlopen` (sin enlazarlo), una `Connection` tras un
  `Mutex` mas un cerrojo reentrante propio que una transaccion retiene
  entera. Fuera de transacciones SQLite va en
  autocommit. Los modelos son structs de `model!` (trait `Model`); los
  errores al componer un `QuerySet` salen al ejecutarlo.
- IA: los resultados son deterministas bit a bit y las pruebas lo comprueban
  contra `tests/data`. Sumas con `py_sum` (Neumaier) o `fsum`; `max`/`min`
  con `py_max`/`py_min` (el primero de los empatados); aleatoriedad con
  `PyRandom`; floats en JSON con `py_float_repr` (digitos mas cortos, empate
  al par). Cambiar el orden de una suma cambia los bits: si es a proposito,
  hay que regenerar los datos de referencia.
- Pool de `accel`: quien llama cierra el trabajo al quedarse sin bloques y solo
  espera a los hilos que se unieron; estos esperan despiertos 40 us antes de
  dormirse. Un token son cientos de productos de decenas de microsegundos.
- Productos en int8: dentro de cada bloque ggml las sumas son enteras y cada bloque va a
  la suma parcial `b & 3`. Eso es lo que permite cambiar de nucleo (por filas,
  entrelazado, cualquier nivel SIMD) sin cambiar los bits; todos deben respetarlo.
- Entrada en int8 (`Q8Activations`): casi todo el error de un modelo viene de redondear
  la entrada, y de los bloques con un valor mucho mayor que los demas. En esos, cada 32
  valores llevan su escala (1, 2, 4 u 8 veces la del bloque) y los grupos atipicos una
  segunda parte con tres bits mas. `8 * 127 * 63 * 128 * 256` cabe en un i32: no subir
  esos limites. Los bloques sin atipicos siguen el camino simple. Tras tocar esto,
  medir con `examples/llm_check.rs` (calidad) y `llm_bench.rs` (velocidad).
- IQ4_XS e IQ4_NL (`TABLE` en lugar de los bits): los pesos salen de una tabla y llegan a
  +-127, asi que dos productos llenan 16 bits. Con AVX2, SSE y NEON van con signo y sin
  acumular en 16 bits; con VNNI, sin signo sumando 128 (`241 * 1016 * 32 * 256` cabe en
  un i32) y restandolo con los minimos.
- IQ2 e IQ3 (`grids::IQ2_XXS`... en lugar de los bits): un indice da los tamanos de 8 o 4
  pesos y los signos van aparte; no pasan de +-62. Por filas, con signo; en los paneles
  entrelazados, sin signo sumando 64. El octavo signo de IQ2_XXS, IQ2_XS e IQ3_XXS es la
  paridad de los otros siete. Nada de `map` de arreglos en esos bucles: el compilador no
  lo integra y va tres veces mas lento. Sin `vpgatherdd`, que es lento en muchas CPU.
- IQ1 (`grids::ternary`): cada peso es -1, 0 o 1 mas o menos un octavo. En octavos es
  entero (`8 * g + 1` u `8 * g - 1`, hasta +-9), asi que el producto es exacto. La tabla da
  `8 * g + 8`. En IQ1_M la escala `f16` del bloque va repartida en cuatro trozos.
- Seed-OSS: es un Llama con sesgo en q, k y v; su `post_attention_norm` es la norma de
  antes del MLP. Su pre-tokenizador no es el de Qwen2: los saltos de linea van aparte de
  los signos. Sin razonamiento, el prompt lleva ya escrito el bloque que el modelo escribe
  siempre, para que salga solo la respuesta.
- `enable_thinking: false` solo cambia el prompt si la plantilla Jinja del modelo lo usa: los Qwen3
  de 2507 no, y el bloque vacio los estropea (`config.thinking_switch`, que solo se escribe
  si es `false`; los modelos convertidos antes no lo llevan).
- Herramientas (`tools.rs`): el formato es el de la plantilla Jinja de cada modelo y se compara
  byte a byte (`tests/data/seed_oss_tools.json`, `qwen3_tools.json`, `qwen3_coder_tools.json`). Las marcas de una llamada solo van como
  tokens de control si la llamada es de verdad; nombres, argumentos y resultados son texto. Seed-OSS
  lee y escribe los argumentos sin comillas, asi que el tipo lo pone el esquema. Qwen3 los da en
  JSON (prompt en `bpe.rs`), pero los modelos pequenos entrecomillan numeros: se corrige igual.
  Qwen3-Coder es otra plantilla (`qwen3-coder`, `ChatOptions::coder`), que se reconoce por
  `<function=` en la Jinja del GGUF: etiquetas, con un salto de linea a cada lado del argumento.
  El modelo olvida a veces el primer `<tool_call>`, o lo deja suelto al final: `ToolCallParser` lo arregla.
  Se sigue la plantilla oficial de Qwen; la que llevan algunos GGUF de Unsloth es mas antigua.
- Generaciones simultaneas: un lote no cambia los bits de nadie, y una cache solo la
  toca quien la tiene. Nada de esto puede fallar si otra generacion se cancela o entra
  en panico (ver las pruebas de `tests/graph.rs`).
- Nucleos SIMD: los intrinsecos van en funciones `#[inline(always)]` o macros, no en
  cierres (no se integran en una funcion `#[target_feature]`). Las precargas se
  reparten bloque a bloque, no fila a fila. Para probar los de ARM desde x86-64:
  `cargo test --target aarch64-unknown-linux-gnu` con `qemu-aarch64` de runner.
- `sample_token` solo ordena los ids que pueden salir (`sample_few`) y, si no
  puede asegurar que el resultado es el de ordenar todo, ordena todo.
- Tokenizadores: sin crate de regex, cada regex de division es un analizador
  a mano que reproduce el orden de alternativas y el backtracking; cualquier
  cambio se valida con `tests/bpe.rs`. El decodificador UTF-8 incremental
  retiene un `ED A0..BF` truncado al final.
  `py_float_repr` desempata al par como el dtoa de David Gay (`{:e}` de Rust no).
- `ThreadPool` cuenta su capacidad (hilos + cola) con un atomico, no con
  el canal, para no rechazar conexiones por carreras de arranque.

## Repositorio y publicacion

- `main` esta protegida por el ruleset "Proteger main": solo PR con squash,
  historial lineal y los checks "fmt, clippy y tests" y "MSRV 1.75". Si se
  renombra un job de `ci.yml`, hay que cambiar el ruleset.
- Las actions se fijan por SHA completo con la version en un comentario y cada
  job declara sus `permissions` minimos (la raiz deja `permissions: {}`).
- Los ejemplos `rust` del README se compilan como doctests
  (`ReadmeDoctests` en `lib.rs`, solo con `cfg(doctest)`); los fragmentos van
  como `rust,ignore`.
- El README esta en tres idiomas: `README.md` (español, el de crates.io y la
  referencia), `README.en.md` y `README.pt.md`. Un cambio en uno va a los tres.
- Versiones: no se guardan en el repo. `release_plan.py` calcula la siguiente
  desde el ultimo tag `v*` y los titulos de los PR que tocan lo distribuido
  (fix/otros -> parche, feat -> menor, `!` -> menor en 0.x y mayor desde 1.0;
  la `version` de Cargo.toml manda si es mayor) y la escribe en
  Cargo.toml/Cargo.lock solo dentro de los jobs. Publicar: Actions -> Release ->
  Run workflow en main, modo `borrador` (`simular` por defecto), y despues
  "Publish release" en el borrador: el tag lo crea el admin (el ruleset "Crear
  tags (solo admin)" no admite bypass para GitHub Actions en repos personales)
  y el evento `release: published` publica en crates.io (environment
  `crates-io`, solo tags v*).

## Comandos

```bash
cargo test
cargo clippy --all-targets -- -D warnings
RUSTDOCFLAGS="-D warnings" cargo doc --no-deps
cargo +1.75 build --all-targets   # version minima soportada
cargo build --release
cargo run --release --example bench -- 127.0.0.1:8765 /api/health 32 5
```
