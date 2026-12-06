# Contexto de wsbuilder

## Cómo usar y mantener este archivo

Lee este archivo al comenzar una tarea para ubicar el cambio sin recorrer todo el
repositorio. Contiene la estructura, las APIs, los límites, los comandos y los
contratos más consultados, de modo que en la mayoría de tareas basta con abrir
después solo los módulos y tests implicados. Usa búsquedas dirigidas con `rg`
(por ejemplo `rg -n "def enable_" src/wsbuilder/app.py`) para resolver dudas.

Este resumen describe la estructura y las decisiones estables del proyecto. El
código, la configuración y los tests vigentes determinan el comportamiento real.
Si falta un dato o encuentras una diferencia, verifica los archivos implicados y
actualiza la sección correspondiente en el mismo cambio.

Actualiza este archivo cuando cambien la arquitectura, las rutas de archivos, las
APIs de entrada, las dependencias permitidas, los comandos de desarrollo, las
validaciones o el flujo de publicación. Mantén las referencias concretas y evita
duplicar implementaciones. No almacenes secretos, datos personales, resultados
temporales de CI, listas de PRs pendientes ni números de versión que cambian con
cada release.

## Propósito y puntos de entrada

`wsbuilder` es un framework modular para Python 3.11+ con HTTP/1.1, HTTP/2,
HTTP/3 (QUIC), WebSocket, persistencia SQLite y utilidades de infraestructura
(cache, seguridad, métricas, logs, tareas, DNS, mDNS, reverse proxy, PKI, redes
neuronales). El núcleo usa solo la biblioteca estándar; TLS/QUIC y mDNS tienen
extras opcionales. El paquete está clasificado como Alpha en
[pyproject.toml](pyproject.toml). Licencia MIT.

- API pública: [src/wsbuilder/__init__.py](src/wsbuilder/__init__.py) (`__all__`).
  Los nombres de PKI (`CertificateAuthority`, `CertificateManager`,
  `MaterializedFiles`, `TLSMaterial`, `install_tls`) se resuelven de forma
  diferida con `__getattr__` para no exigir `cryptography` al importar.
- Fachada de compatibilidad: [src/wsbuilder/framework.py](src/wsbuilder/framework.py);
  reexporta las implementaciones de los módulos especializados. Si añades un
  símbolo público, expórtalo en `__init__.py` (y en `__all__`), no solo aquí.
- Aplicación y rutas: [src/wsbuilder/app.py](src/wsbuilder/app.py), con `App`,
  `Router`, `Route`, `app.view()`, `app.api()` y `app.ws()`.
- CLI y demo: [src/wsbuilder/__main__.py](src/wsbuilder/__main__.py).
  `python -m wsbuilder`, `wsbuilder` y `wsbuilder-demo` usan `main()`;
  `build_demo_app()` construye la app de demo.
- Ejemplo completo: [examples/full-project/](examples/full-project/README.md)
  (`app.py`, `upstream.py`; `data/` y `logs/` se excluyen del sdist).
- Guía pública: [README.md](README.md). Documentación publicada:
  <https://wsbuilder.jorgelsc.dev/>. Soporte: [SUPPORT.md](SUPPORT.md).

## Estructura del repositorio

```text
src/wsbuilder/          paquete (layout src; setuptools package-dir "" = "src")
  __init__.py           API pública, __version__ (de _version.py, generado por setuptools-scm), carga diferida de PKI
  __main__.py           CLI/demo (argparse, CLI_LIMITS, build_demo_app, main)
  framework.py          fachada de reexportación
  app.py                App, Router, Route, workers por vista, docs, dispatch
  http.py               Request, Response, parse_query_string
  http1.py http2.py     protocolos HTTP/1.x y HTTP/2 (+ hpack.py)
  http3.py http3_server.py http3_websocket.py qpack.py   HTTP/3 sobre QUIC
  http3_client.py       cliente HTTP/3 (Http3Client) con conexión QUIC reutilizada
  quic/                 address, client, connection, crypto, frames, packet, recovery, tls, varint
  rpc.py codec.py       RPC entre servicios (App.rpc, RpcClient) y codec CBOR (RFC 8949)
  ndjson_model.py llm.py formato único de modelos (NDJSON); LLM: ModelStore, descargas, backends, install_llm
  weights.py            lectores safetensors/GGUF con mmap (solo lectura, stdlib) y descuantización ggml (Q4_0..Q8_K)
  ia_lm.py              motor de lenguaje nativo (ByteLanguageModel, NativeBackend)
  server.py             HTTPServer (TCP, TLS/ALPN, límites, keep-alive, apagado)
  ws.py                 WebSocket, frames, handshake, errores WebSocket*
  headers.py cookies.py helpers de cabeceras y cookies
  constants.py          MAGIC_WS, DEFAULT_CORS_ALLOW_ORIGIN, STATUS_MESSAGES
  _coerce.py            coerción interna de valores
  orm.py db_replicas.py SQLite ORM y réplicas/optimización
  cache.py caches.py    cache KV SQLite en memoria y cache de respuestas de vistas
  security.py           ACL, rate limit, bloqueo de IP
  logs.py metrics.py tasks.py   observabilidad y tareas en segundo plano
  dns.py mdns.py        servidor DNS local, mDNS/DNS-SD
  proxyi/               reverse proxy y balanceo: _common (constantes, helpers), stats, routing, core
  _access.py            EndpointGuard: acceso y límites de streams de métricas y dashboard
  pki.py                CA, certificados y material TLS (extra tls)
  ia.py predicts.py     redes neuronales y predicción
  ia_text.py ia_audio.py tokens UTF-8, vectores de texto y audio WAV PCM
  bpe.py                tokenizador BPE byte-level (Qwen2/Qwen3, Llama 3, GPT-2) y plantilla de chat Qwen3
  spm.py                tokenizador SentencePiece de GGUF (Gemma, Phi-3, Llama 2, Mistral), como llama.cpp
  models.py             import_gguf/import_model/import_weights y Model.save (.json + .ndjson)
  graph.py graph_convert.py  motor genérico de modelos (model.json + weights.ndjson) y carga de GGUF
  accel.py _accel_kernels.c  aceleración del motor de grafo (python, native en C propio, process)
tests/                  suite unittest ejecutada con pytest (test_*.py)
docs/ + mkdocs.yml      sitio MkDocs (docs/reference, docs/help, stylesheets, assets)
examples/full-project/  proyecto de ejemplo
.github/workflows/      CI, empaquetado, docs, release y política de PR
.github/rulesets/       protect-main y protect-tags-v (sincronizados por workflow)
.github/SECURITY.md     política de seguridad y reporte privado
benchmarks/             benchmarks manuales (http1_keepalive.py, graph_llm.py)
CHANGELOG.md            registro de cambios (sección Unreleased → notas de la release)
.github/CODEOWNERS, .github/dependabot.yml
CONTRIBUTING.md, SUPPORT.md, LICENSE, MANIFEST.in, requirements-docs.txt
```

Directorios generados que no se versionan ni se deben leer para orientarse:
`dist/`, `build/`, `site/`, `__pycache__/`, `.pytest_cache/`, `*.egg-info/`,
`.venv*/` (ver [.gitignore](.gitignore)).

## Mapa de implementación y pruebas

Los nombres de módulos de esta tabla son relativos a `src/wsbuilder/`; los de
tests, a `tests/`; los de docs, a `docs/`.

| Área | Módulos principales | Tests de referencia | Docs |
| --- | --- | --- | --- |
| Rutas, despacho, CORS y workers por vista | `app.py`, `headers.py`, `cookies.py` | `test_app_threads.py`, `test_headers_cookies.py`, `test_http.py` | `app-http.md` |
| Request, Response y HTTP/1 | `http.py`, `http1.py`, `server.py` | `test_http.py`, `test_http1.py`, `test_server.py`, `test_server_errors.py`, `test_response_lifecycle.py` | `http.md` |
| HTTP/2 y HPACK | `http2.py`, `hpack.py` | `test_http2.py`, `test_hpack.py` | `http-versions.md` |
| HTTP/3 y WebSocket sobre HTTP/3 | `http3.py`, `http3_server.py`, `http3_websocket.py`, `qpack.py` | `test_http3.py`, `test_http3_server.py`, `test_http3_streaming.py`, `test_http3_streaming_udp.py` | `http-versions.md` |
| Transporte QUIC | `quic/` | `test_quic_protocol.py`, `test_quic_crypto.py`, `test_quic_tls.py`, `test_quic_recovery.py`, `test_quic_address.py` | `http-versions.md` |
| Cliente QUIC/HTTP/3 y mTLS en QUIC | `quic/client.py`, `quic/tls.py`, `http3_client.py` | `test_quic_client.py` | `rpc.md` |
| Modelos de lenguaje, motor nativo y de grafo, aceleración, formato NDJSON, lectores de pesos y tokenizador BPE | `llm.py`, `ia_lm.py`, `graph.py`, `graph_convert.py`, `accel.py`, `_accel_kernels.c`, `ndjson_model.py`, `weights.py`, `bpe.py`, `spm.py`, `models.py`, `ia.py` (`NeuralNetwork.save`/`load`) | `test_llm.py`, `test_models.py`, `test_ia_lm.py`, `test_graph.py`, `test_graph_gguf.py`, `test_accel.py`, `test_ndjson_model.py`, `test_weights.py`, `test_quants.py`, `test_bpe.py` | `llm.md`, `ia.md` |
| RPC entre servicios y codec CBOR | `rpc.py`, `codec.py`, `app.py` (`App.rpc`) | `test_rpc.py`, `test_codec.py`, `test_optional_extras.py` | `rpc.md` |
| WebSocket y frames | `ws.py` | `test_ws.py`, `test_server.py` | `websocket.md` |
| SQLite, ORM y réplicas | `orm.py`, `db_replicas.py` | `test_orm.py`, `test_orm_replicas.py` | `data-orm.md`, `persistence.md` |
| Cache clave-valor y cache de vistas | `cache.py`, `caches.py` | `test_cache.py`, `test_caches.py` | `cache.md`, `cache-security.md` |
| ACL, rate limiting y bloqueo de IP | `security.py` | `test_security.py` | `security.md` |
| Logs, métricas y tareas | `logs.py`, `metrics.py`, `tasks.py` | `test_logs.py`, `test_metrics.py`, `test_tasks.py` | `observability.md`, `observability-tasks.md`, `tasks.md` |
| DNS, mDNS y descubrimiento | `dns.py`, `mdns.py` | `test_dns.py`, `test_mdns.py` | `dns.md`, `mdns.md`, `network-edge.md` |
| Reverse proxy y balanceo | `proxyi/`, `_access.py` | `test_proxyi.py`, `test_proxyi_routing.py` | `proxy.md` |
| Certificados y material TLS | `pki.py`, `__init__.py` (exportación diferida) | `test_pki.py`, `test_optional_extras.py` | `tls-certificates.md` |
| Redes neuronales, texto, audio y predicción | `ia.py`, `ia_text.py`, `ia_audio.py`, `predicts.py` | `test_ia.py`, `test_ia_text_audio.py`, `test_predicts.py` | `ia.md`, `ai-predict.md` |
| Demo, documentación y políticas de contribución | `__main__.py`, `docs/`, `.github/workflows/`, `CONTRIBUTING.md` | `test_demo_monitor.py`, `test_docs.py`, `test_documentation_files.py`, `test_contributing_policy.py`, `test_pr_identity_policy.py`, `test_example_full_project.py` | `index.md`, `architecture.md`, `api-map.md` |

Otros documentos de `docs/`: `install.md`, `getting-started.md`,
`beginners.md`, `intermediate.md`, `advanced.md`, `capabilities.md`,
`full-project.md`, `reference/index.md`, `help/index.md`.

## Referencia rápida de la API

### App (`app.py`)

```python
App(cors_allow_origin="", thread_cookie_secret="", thread_cookie_name="wsbuilder-thread",
    ws_allowed_origins=None, redirect_slashes=True)
```

Atributos: `router`, `ws_routes`, `startup_hooks`, `metrics`, `security`,
`proxyi`, `caches`, `logs`, `tls`, `tasks` (`TaskManager`, siempre presente).
Los atributos opcionales valen `None` hasta llamar al `enable_*` o `install_*`.

- `@app.view(path, methods=("GET",), thread_count=0, min_threads=None,
  max_threads=None, thread_host="127.0.0.1", thread_base_port=0,
  max_clients=100, worker_timeout_seconds=5.0, max_pending_jobs=256,
  requests_per_thread=None, affinity_ttl_seconds=900.0,
  affinity_max_entries=10000, cache=None)`: vista con workers opcionales.
- `@app.api(path, methods=("GET",))`: ruta API (despacho directo, sin workers).
- `@app.route(path, methods, kind="plain", ...)`: base de `view`.
- `@app.ws(path, subprotocols=(), idle_timeout=0.0, keepalive_interval=0.0,
  pong_timeout=0.0, auto_pong=True, on_close=None, on_error=None,
  on_timeout=None, io_poll_interval=1.0, ping_payload=b"",
  max_frame_bytes=None, max_message_bytes=None, allowed_origins=None,
  check_origin=None)`; `Origin` se valida en el handshake (por defecto mismo
  origen o sin `Origin`; 403 si no); el handler recibe
  `(ws, request)`.
- `app.add_startup(func)`, `app.enable_metrics(path="/api/metrics",
  stream_path="/api/metrics/stream", app_name=None, max_tracked_labels=None,
  access="private", token=None, authorize=None, max_streams=4,
  max_stream_seconds=300)` (acceso por defecto solo loopback y redes privadas),
  `app.enable_security(policy=None)`, `app.enable_caches(caches=None)`,
  `app.enable_tls(manager=None, ca=None, common_name="localhost",
  dns_names=None, ip_addresses=("127.0.0.1",), rotate=False, attr_name="tls")`,
  `app.enable_logs(...)`, `app.enable_docs(path="/docs",
  json_path="/docs.json", title=None, description=None)`.
- `app.describe()`, `app.list_view_threads(path, method="GET")`,
  `app.thread_metrics_snapshot()`, `app.dispatch(request)`, `app.close()`,
  `app.run(host, port, ssl_context=None, **server_options)` (crea `HTTPServer`
  y llama a `serve_forever()`).
- Afinidad de workers: cookie `wsbuilder-thread` firmada con HMAC-SHA256
  (`thread_id.issued.sig`) y cabeceras `WSBuilder-Thread`,
  `WSBuilder-Thread-Host`, `WSBuilder-Thread-Port`, `WSBuilder-Thread-Mode`.

### Request y Response (`http.py`)

- `Request(method, path, query_string, headers, body, client, tls=None,
  version="HTTP/1.1", trailers=None)`; atributos `method` (mayúsculas), `path`,
  `query` (dict de `parse_query_string`, máx. 1024 campos), `headers`, `body`
  (bytes), `client`, `tls`, `version`, `trailers`, `path_params` (segmentos
  `{name}`, `{name:int}`, `{name:path}` de la ruta), `app`; métodos `text()` y
  `json()` (devuelve `None` si no es JSON válido).
- `Response(status=200, body=b"", headers=None, reason=None, stream=None)`; el
  estado debe estar en 100–599. `headers` es un dict con un valor por nombre; un
  valor lista/tupla se envía como campos repetidos (varios `Set-Cookie`), una
  línea por valor en HTTP/1 y un campo por valor en HTTP/2/3. El servidor cierra
  el origen de un `stream` al terminar o si el cliente se va, y sin consumirlo en
  `HEAD` o estados sin cuerpo (`1xx`, `204`, `304`) en los tres transportes.
  `Content-Length` explicito se conserva en `HEAD`/`304` y se omite en `1xx`/`204`.
  `send_http_response` devuelve `False` si falla el envio y el servidor HTTP/1
  cierra la conexion; devuelve `True` si se completa. Constructores: `Response.json(data)`,
  `Response.text(text)`, `Response.html(html)`,
  `Response.stream(chunks, content_type=None)`; todos aceptan `status` y
  `headers`.
- Helpers: `get_header`, `has_header`, `set_header`, `add_header` (añade sin
  reemplazar, convirtiendo en lista), `normalize_header_name` (`headers.py`,
  que también tiene `iter_header_fields`, `header_value_text`,
  `combine_field_values` y las validaciones de campos HTTP/2/3); `parse_cookie_header`, `get_cookie`, `build_set_cookie`
  (`cookies.py`).

### HTTPServer (`server.py`)

`HTTPServer(host, port, app, ssl_context=None, **limits)`. Los límites son
atributos de clase que cada instancia puede sobrescribir con `LIMIT_OPTIONS`
(una clave desconocida lanza `TypeError`; `None` conserva el valor por defecto):

| Keyword | Atributo | Valor por defecto |
| --- | --- | --- |
| `max_connection_workers` | `MAX_CONNECTION_WORKERS` | 64 |
| `max_request_header_bytes` | `MAX_REQUEST_HEADER_BYTES` | 64 KiB |
| `max_request_body_bytes` | `MAX_REQUEST_BODY_BYTES` | 2 MiB |
| `request_read_timeout` | `REQUEST_READ_TIMEOUT_SECONDS` | 10.0 |
| `keepalive_timeout` | `KEEPALIVE_TIMEOUT_SECONDS` | 5.0 |
| `max_keepalive_requests` | `MAX_KEEPALIVE_REQUESTS` | 100 (0 = ilimitado, 1 = sin reutilización) |
| `max_concurrent_streams` | `MAX_CONCURRENT_STREAMS` | 100 (HTTP/2) |
| `graceful_shutdown_timeout` | `GRACEFUL_SHUTDOWN_TIMEOUT_SECONDS` | 10.0 |
| `max_ws_frame_bytes` | `MAX_WS_FRAME_BYTES` | `None` (defecto de `ws.py`) |
| `max_ws_message_bytes` | `MAX_WS_MESSAGE_BYTES` | `None` (defecto de `ws.py`) |

`REQUEST_READ_TIMEOUT_SECONDS` es un plazo total para cabeceras y cuerpo de
cada petición (`BufferedReader.set_deadline`), no un timeout por `recv`; un
cliente lento recibe `408`. Con seguridad activa, `App.security_response()`
evalúa ACL/lista negra/rate limit con las cabeceras antes de `100 Continue` y
de leer el cuerpo; la petición queda marcada (`security_evaluated`) y
`dispatch()` no la cuenta otra vez. Tras un `408`, un `413` por tamaño del cuerpo
o un rechazo de seguridad con cuerpo sin leer, `_linger_close` cierra el envio
y drena hasta `LINGER_TIMEOUT_SECONDS` (2 s) para no provocar un RST.

Otros atributos: `ENABLE_HTTP2 = True` (ALPN y preface en claro),
`HANDLE_SIGTERM = True`, `ACCEPT_TIMEOUT_SECONDS = 0.5`,
`ACQUIRE_WORKER_TIMEOUT_SECONDS = 1.0`. Los `max_*_bytes` de una ruta WebSocket
tienen prioridad sobre los del servidor. HTTP/3: `Http3Server` e
`install_http3(app, tls, host="0.0.0.0", port=0, attr_name="http3")` en
`http3_server.py`; `alt_svc_header(port, max_age=86400)` anuncia HTTP/3.
`Http3Server` toma `client_ca_pem`/`require_client_cert` del proveedor TLS
(`CertificateManager`) para exigir certificados de cliente también en QUIC, y
expone el certificado verificado en `request.tls["peer_cert"]`
(`describe_certificate`). Un `socketpair` despierta el hilo del socket cuando un
handler encola bytes (`QuicConnection.on_outbound`), sin esperar al timeout.
HTTP/1 escribe cabecera y cuerpo en un solo `sendall` y activa `TCP_NODELAY`
para no sufrir Nagle más ACK retardado (~40 ms) en keep-alive.
`Http2Connection` ejecuta los handlers en un pool por conexión
(`MAX_HANDLER_THREADS = 16`) fuera del bucle de frames y sin el lock.

### CLI (`__main__.py`)

`python -m wsbuilder --host H --port P` más los flags de `CLI_LIMITS`, que se
traducen a keywords de `HTTPServer`: `--max-workers`, `--max-header-bytes`,
`--max-body-bytes`, `--request-timeout`, `--keepalive-timeout`,
`--max-keepalive-requests`, `--shutdown-timeout`, `--max-ws-message-bytes`.
Un `ValueError` del servidor se reporta con el nombre del flag. Los textos de
ayuda de la CLI están en español.

### WebSocket (`ws.py`)

`WebSocket.recv_frame()` devuelve `WebSocketFrame` (`opcode`, `payload`);
`send_text`, `send_binary`, `send_ping`, `send_pong`, `send_frame`,
`close(code=1000, reason="")`. Opcodes: 0x1 texto, 0x2 binario, 0x8 cierre,
0x9 ping, 0xA pong. Errores: `WebSocketProtocolError`,
`WebSocketMessageTooBigError`, `WebSocketReadError`,
`WebSocketReadTimeoutError`, `WebSocketConnectionClosedError`. Helpers:
`parse_close_payload`, `handshake_websocket_with_options`, `is_ws_request`,
`make_ws_frame_bytes`, `read_ws_frame_raw`. Un timeout a mitad de frame
conserva los bytes leídos (`_FrameReader`) y el frame se completa después.

### ORM (`orm.py`, `db_replicas.py`)

- `Database`: `execute`, `executemany`, `fetchone`, `fetchall`, `scalar`,
  `transaction()` (`Transaction`), `in_transaction`, `set_pragma`,
  `get_pragma`, `checkpoint`, `vacuum`, `optimize`, `close`, variantes
  `read_replica_*`.
- Campos: `Field`, `IntegerField`, `RealField`, `TextField`, `BlobField`,
  `BooleanField`, `DateTimeField`, `JSONField`; `SQL(expression)` para
  expresiones literales.
- `Model`: `create_table`, `drop_table`, `objects(db)`, `raw`, `create`, `get`,
  `filter`, `save`, `to_dict`, `pk_value`; `create_tables` / `drop_tables`.
- `QuerySet`: `filter`, `exclude`, `where_raw`, `using`, `order_by`,
  `order_by_raw`, `limit`, `offset`, `paginate`, `all`, `first`, `get`,
  `values`, `count`, `exists`, `update`, `delete`, `create`. Con
  `limit`/`offset`, `update()` y `delete()` solo tocan las filas del slice
  (subconsulta por pk o `rowid`).
- `set_pragma` y los `pragmas` de `Database`, réplicas y cache solo aceptan
  números, booleanos o palabras clave simples (`_pragma.py`); otro valor lanza
  `ValueError`.
- Lookups (`campo__op`, ver `QuerySet._build_lookup`): `eq`, `ne`, `gt`,
  `gte`, `lt`, `lte`, `like`, `ilike`, `contains`, `icontains`, `startswith`,
  `istartswith`, `endswith`, `iendswith`, `in`, `not_in`.
- Identificadores: `validate_identifier` y `quote_identifier`.
- Réplicas: `DatabaseReplica`, `DatabaseReplicaPool`, `OptimizedDatabase`,
  `SQLite3OptimizationConfig`. `close()` es idempotente y definitivo, tambien
  para replicas/pools; las lecturas posteriores lanzan `sqlite3.ProgrammingError`.
  `execute`/`executemany` revierten los fallos de confirmacion automatica fuera
  de transacciones explicitas.

### Logs (`logs.py`)

`LEVELS`: `debug`, `info`, `warning`, `error`; ruta por defecto
`logs/wsbuilder.ndjson`. `NDJSONLog(path, ensure_parent=True,
console_level="warning")` con `log(level, event, message="", exc=None,
**fields)`, `debug/info/warning/error`, `event`, `append`, `describe`, `close`.
`ConsoleLog` escribe en stderr; `console` es la instancia compartida.
`get_log(app)` devuelve `app.logs` o `console`; `install_logs(app, ...)` /
`app.enable_logs(...)`; `build_record` y `append_ndjson` para registros sueltos.

### Otros componentes

- Cache: `SQLiteMemoryCache` / `Cache`, `install_cache(app, cache=None,
  attr_name="cache")`; cache de vistas `ViewResponseCache`, `GlobalCacheRule`,
  `install_caches(app, caches=None, attr_name="caches")`. Las claves de respuesta
  incluyen `Host` y el esquema del transporte (`request.tls.enabled`). Los
  instaladores registran recursos para `App.close()`, tambien con `attr_name`
  personalizado, evitando cerrar dos veces un store compartido.
- Seguridad: `SecurityPolicy`, `ACLRule`, `SecurityDecision`,
  `install_security(app, policy=None)`.
- Métricas: `AppMetrics`, `install_metrics(...)`; el snapshot incluye threads,
  cache, caches, security, tls y proxyi cuando están habilitados.
  `http_request_aborted()` finaliza una peticion interrumpida sin contar una
  respuesta entregada; el servidor lo usa si falla la escritura HTTP/1.
- Tareas: `TaskManager(app=None, max_concurrent=0, max_finished_tasks=512,
  max_pending_tasks=512)`; `max_pending_tasks` es keyword-only. Con
  `max_concurrent > 0` admite hasta ese limite mas la cola pendiente; una
  admision sin capacidad lanza `TaskRejectedError`. Las tareas pendientes no
  crean hilos activos; un dispatcher gestiona hasta `max_concurrent` workers y
  un guardian conserva `daemon=False` mientras espera. `max_pending_tasks=0`
  admite solo las plazas de ejecucion, sin esperas adicionales.
  `max_concurrent=0` conserva un hilo por tarea sin este limite de admision.
  `TaskManager.spawn(...)`, `get`, `list(group=, status=)`, `cancel`,
  `cancel_group`, `cancel_all`, `wait`, `result`, `snapshot`,
  `close(wait=True, timeout=None)`; `TaskHandle` (`status`, `result`,
  `exception`, `cancel`, `wait`, `join`, `get`, `snapshot`); estados
  `TASK_PENDING/RUNNING/COMPLETED/FAILED/CANCELLED/REJECTED`. Cancelar una tarea
  en cola la finaliza sin ejecutarla; el timeout de espera la rechaza. El cierre
  desde un worker cancela sin esperar a otros workers para evitar ciclos.
- Proxy: `ProxyI`, `proxyi`, `ProxyRule`, `ProxyRouteBuilder`, `ProxyTarget`,
  `install_proxyi`, `normalize_balance_mode`, `normalize_target`; estrategias
  `BALANCING_*` listadas en `SUPPORTED_BALANCING_STRATEGIES`. `ProxyI` rechaza
  con `400` paths con segmentos `.`/`..` (también codificados), limita las
  respuestas con buffer (`max_response_bytes` 16 MiB → 502,
  `response_timeout_seconds` 30 → 504, cuerpo truncado → 502), retransmite en streaming las respuestas
  sin longitud, chunked o SSE, conserva todos los `Set-Cookie` y solo envía
  `X-ProxyI-Upstream` con `expose_upstream_header=True`.
- DNS/mDNS: `LocalDNSServer`, `LocalMDNSServer`, `MDNSService`,
  `discover_mdns_services`. `LocalDNSServer` responde `FORMERR` si
  `qdcount != 1`, trunca a 512 B (o al payload EDNS, tope `max_udp_payload`)
  con TC, sigue ante `OSError` por datagrama y reenvía a upstreams en un pool
  acotado (`upstream_workers`, `max_pending_upstream`). Sin listener TCP.
- PKI y cliente HTTP/3: `CertificateAuthority`, `CertificateManager`,
  `TLSMaterial`, `MaterializedFiles`, `install_tls`, `Http3Client`,
  `Http3Response`, `Http3Error` (`_TLS_EXPORT_MODULES` en `__init__.py` indica
  el módulo de cada uno). Sin el extra `tls` estos nombres no están
  en `__all__` y su acceso lanza `AttributeError` con la pista de instalación.
- RPC: `App.rpc(path, methods=("POST",), *, codec="cbor")` registra
  `handler(request, payload)` como ruta `api`; `rpc_endpoint` decodifica según
  `Content-Type` (CBOR/JSON), responde según `Accept` y convierte `RpcError` en
  `{"error": {"code", "message", "details"}}` (415, 400 y 500 propios).
  `RpcClient(base_url, transport=None, codec="cbor", trust=None, ca_pem=None,
  client_material=None, server_name=None, timeout=10.0, headers=None,
  max_response_bytes=64 MiB)`: `https://` usa HTTP/3 (extra `tls`), `http://` o
  `transport="http1"` usan `http.client` con keep-alive por hilo y un reintento
  solo si una conexión reutilizada estaba cerrada. `call()` lanza `RpcError`
  (respuesta de error) o `RpcTransportError` (sin respuesta).
- LLM (`llm.py`): `ModelStore(root=None, loader=None)` (por defecto
  `$WSBUILDER_MODELS` o `~/.cache/wsbuilder/models`) guarda cada modelo en
  `<raíz>/<id>/` con `manifest.json` (sin índice compartido; escrituras
  atómicas). Acepta modelos NDJSON de wsbuilder, archivos de pesos safetensors
  y GGUF y modelos de grafo (formato `graph`: directorio con `model.json` y los
  archivos que referencia; `summary["files"]` guarda size/sha256 de cada uno)
  (`require_known_format=False` guarda otros como `unknown`). Grafos:
  `import_graph(path)` (json o directorio; copia solo lo referenciado, rechaza
  rutas fuera, symlinks que escapan y nombres reservados; registro atómico con un
  `os.replace` del staging), `import_file` delega en él y `convert(source,
  dtype=)` (id de un GGUF del store o ruta de un `.gguf`; otro formato
  `ValueError`). `load` de un grafo o de un GGUF usa
  `LanguageModel.from_graph` (`accel`, `max_context`); un safetensors lanza
  `NotImplementedError`. Solo se carga desde ficheros: no hay descargas de
  Hugging Face ni de Ollama, ni conversión de directorios HF.
  `verify` comprueba todos los archivos y `export` copia el directorio. Métodos:
  `import_file`, `download` (URL https, `sha256=`), `list`, `get`, `open` (`ModelReader`, o el lector de `weights.py` para
  safetensors/GGUF), `load_network` (`NeuralNetwork`), `export`, `verify`,
  `rename`, `remove`, `add` (guarda un `ByteLanguageModel`/`NeuralNetwork`),
  `load` (cachea un `LanguageModel` por id: los `wsbuilder.bytelm` corren con
  el motor nativo; otras arquitecturas lanzan `NotImplementedError`, 501 por
  HTTP; `loader=` sustituye el motor). No se usa llama.cpp ni motores externos.
  `download_file` solo acepta `https://` (salvo `allow_http`), reanuda con
  `Range` desde `.part` solo si hay SHA-256, limita `max_bytes` y no reenvía
  `Authorization` en redirecciones a otro host. `LanguageModel` (`generate`,
  `chat`, `chat_completion`, `stream_*`; `native`, `from_file`, `from_openai`)
  usa `NativeBackend` u `OpenAICompatibleBackend` (stdlib), o cualquier backend
  con `complete`/`chat`/`close`. `install_llm`/`App.enable_llm` sirven
  `GET models|model`, `POST chat|generate` (NDJSON al hacer streaming) y
  `/v1/models`, `/v1/chat/completions` (SSE); `download` (con `{"repo",
  "convert": true}` descarga y convierte)/`import` (también grafos)/`convert`
  (tarea, con `allow_import`)/`delete`/`train` solo con `allow_*=True` (`train` valida contra `DEFAULT_TRAIN_LIMITS`).
- Motor nativo (`ia_lm.py`): `ByteLanguageModel(context, embedding, hidden, seed)`,
  arquitectura `wsbuilder.bytelm`: modelo neuronal por bytes (vocabulario
  258 = 256 bytes + BOS + EOS; embedding por byte, capas `tanh`, softmax).
  `fit`/`fit_chat` (SGD por muestra, `decay`, `progress`, `task_handle`),
  `generate`/`stream`/`chat` (`max_tokens` en bytes, `temperature`, `top_k`,
  `top_p`, `repeat_penalty`, `stop`, `seed`; UTF-8 incremental), `perplexity`,
  `save`/`load` en NDJSON (`tok_embd.weight`, `blk.N.weight|bias`,
  `output.weight|bias`). `format_chat` usa `<|role|>contenido` por línea y
  termina en `<|assistant|>`. `NativeBackend` lo adapta a `LanguageModel`;
  `submit_lm_training_task` entrena con `TaskManager`. Python puro: tamaños
  pequeños.
- Pesos externos (`weights.py`): `open_weights`, `detect_weights_format`,
  `SafetensorsReader`, `ShardedSafetensors` (`*.index.json`, rutas relativas sin
  `..`), `GGUFReader` (v2/v3 little-endian, `.metadata`, `.architecture`; `shape`
  en orden fila-mayor, al revés que `ne` de GGUF), `WeightTensor` (`raw()`
  memoryview sin copia, `to_array()`, `values()`, `rows()`), `WeightsFormatError`.
  Convierte F32/F16/BF16/F64 y descuantiza Q4_0/Q4_1/Q5_0/Q5_1/Q8_0 y
  Q2_K..Q6_K/Q8_K (`DEQUANTIZED_TYPES`) bit a bit como ggml (columnas de bytes
  con `translate` y enteros grandes, sin bucle por valor); IQ*/TQ*/MXFP4 solo
  `raw()`.
  `summary()` usa las claves de `ModelReader.summary()` y resume arrays largos.
  Es la base para ejecutar arquitecturas externas (Qwen3) en fases siguientes.
- Tokenizador (`bpe.py`): `BPETokenizer` byte-level desde `tokenizer.json`
  (`from_json`, `from_file`, `from_pretrained_dir`) o metadatos GGUF
  (`from_gguf_metadata(dict)`, model `gpt2`, pre `qwen2`/`llama-bpe`/`gpt-2`/`tekken`);
  `encode`, `decode`, `stream_decoder()` (`BPEStreamDecoder`, UTF-8 incremental).
  Los pretokenizadores Qwen2, Llama 3, GPT-2 y Tekken replican sus regex sin el módulo
  `regex` (`unicodedata`; `\s` = White_Space, sin U+001C..U+001F); otro patrón
  lanza `ValueError` salvo `pretokenizer=`. Merges con heap (rango, posición),
  O(n log n). `format_qwen3_chat` reproduce la plantilla ChatML de Qwen3 sin
  herramientas (`enable_thinking`, quita `<think>` del historial).
  `encode_chat` es la vía segura para texto no confiable: los marcadores salen
  solo de la plantilla y el contenido se codifica con `split_added_tokens=False`
  (`encode` conserva el defecto de HF, que convierte tokens de control del texto).
- Tokenizador SentencePiece (`spm.py`): `SentencePieceTokenizer` desde metadatos
  GGUF con model `llama` (tokens, scores, token_type); codifica como
  `llm_tokenizer_spm` de llama.cpp (prefijo de espacio tras cada especial si
  `add_space_prefix`, unión por mayor score, fallback `<0xXX>`); `to_json`
  propio (`wsbuilder-sentencepiece`). Misma interfaz que `BPETokenizer` para el
  grafo (`encode(split_added_tokens=)`, `special_tokens`, `stream_decoder`).
- `models.py`: `import_gguf`, `import_model(json, weights=)`, `import_weights` y
  `Model` (`save(path)` escribe `.json`, `.ndjson` y `.tokenizer.json`; `graph()`
  crea el `GraphModel` perezoso; `_spec_tokenizer` de `graph.py`).
- Carga por formato: `LanguageModel.from_file(path, format=None)` con
  `LOADABLE_FORMATS` (`gguf`, `graph`, `ndjson`; `_check_format` detecta y
  rechaza con `ValueError`); `import_file(format=)` y `POST import`
  `{"path", "format"}` igual. Un GGUF corre sin convertir: `GraphModel.load`
  detecta la firma (`_is_gguf`) y usa `open_gguf` (`graph_convert.py`:
  `_plan`/`_spec` compartidos con `convert_to_graph`, `_GGUFWeights` y
  `_MappedTensor` leen del mmap con la interfaz de `ModelTensor`, `encoding`
  `"raw"` que `accel` acepta como base64); `store.load` de un GGUF también.
  Con `native` las matrices del GGUF no se copian (zero-copy, ABI 9):
  `_MappedTensor.raw_views()` (y `_StackedTensor.raw_views()`, una vista por
  tensor fusionado: en el GGUF las partes no son contiguas, llama.cpp ordena
  por nombre) da `memoryview` de solo lectura del mmap; `_NativeMatrix` guarda
  las vistas como partes (`parts`/`part_ends`, dirección con
  `PyObject_GetBuffer` vía `ctypes.pythonapi`; F32/F64 sin alinear se copian) y
  los `wsb_pool_matvec/matmul/matmul_q8` reciben `(parts, part_ends,
  part_count)` (`check_parts`; `job_rows` corta los bloques en los límites de
  parte). Las vistas mantienen vivo el mmap: `GraphModel.close()` suelta las
  matrices antes de cerrar el lector (sin `BufferError`); si otro hilo aún
  calcula, el mapa se va con la última vista. `model.mapped_bytes` cuenta los
  bytes en sitio; `_GGUFWeights.prefetch()` (hilo que lee el archivo en orden,
  `sendfile` a `/dev/null`, si ocupa ≤ `PREFETCH_MAX_MEMORY_FRACTION` de la RAM)
  llena la caché de páginas tras cargar. No modificar el `.gguf` en sitio
  mientras está cargado (truncarlo daría `SIGBUS`; reemplazarlo con `rename` es
  seguro).
- Modelos de grafo (`graph.py`, `graph_convert.py`): `model.json`
  (`"format": "wsbuilder-graph"`, `config`, `weights` y `tokenizer` relativos sin
  `..`, `tokenizer.type` `bpe`/`sentencepiece` (`load_tokenizer`),
  `chat_template` `qwen3`/`chatml`/`llama3`/`gemma`/`phi3`/`deepseek`/`mistral-*`, `graph` con `embed`,
  `blocks` {`count`, `ops`} con nombres `blk.{i}.*` y `head`) más
  `weights.ndjson`. `GraphModel.load` valida el grafo (op, atributo, clave,
  tensor, forma o valor desconocidos → `GraphFormatError`) y ejecuta por token
  con caché KV (`GraphCache`, `array("d")`); el runtime no tiene código por
  arquitectura. El prompt va por lotes (`_prefill`, `PREFILL_BATCH` = 32
  tokens): `linear` y `attention` tienen un runner por lotes
  (`run.batch(envs, contexts)`: un `matmul` por lote; la atención añade las
  K/V de todo el lote con `append_kv` y atiende las queries con
  `attend_batch`, cada una sobre las posiciones ≤ la suya) y el resto de ops
  corre token a token en orden; logits y caché idénticos bit a bit a `_step`
  por token. `AccelBackend.attend_batch(qs, keys, values, heads, kv_heads,
  head_dim, starts, lengths, scale, softcap)` y `append_kv(keys, values, ks,
  vs, kv_heads, head_dim)` tienen versión por defecto (bucle sobre `attend`,
  `extend` por cabeza); `native` usa `wsb_pool_attend_heads` (items
  (query, cabeza KV) repartidos por el pool de hilos en C, cada uno con
  `wsb_attend`, también para `attend` de un token) y `wsb_kv_scatter`.
  Fusión al cargar (`fuse=True` en `GraphModel`/`load`; `fused_linears` cuenta
  los grupos): `_Compiler._linear_group` junta las `linear` seguidas con la
  misma entrada, `layers`, dtype/encoding/ancho y bias (todas o ninguna) cuyos
  tensores no usa otra op (`_tensor_uses`); `_StackedTensor` las apila por
  filas en una sola matriz del backend (sin copias aparte) y la salida se corta
  por op. Bit a bit igual que sin fusión.
  Ops v1 en `GRAPH_OPS` (rms_norm, layer_norm, linear, add, mul,
  scale, silu, gelu, gelu_tanh, relu, split, head_rms_norm, rope neox/interleaved
  con `freq_factors`, `scaling` linear/yarn y `mscale`, attention con
  GQA/sliding_window/softcap, softcap, moe con router softmax/sigmoid, top-k,
  `norm_topk`, `weights_scale`, `router_bias` y experto compartido; nombres de
  experto con `{e}`, hasta `MAX_EXPERTS`); `"layers": [...]` limita una op de
  bloque a esos bloques (SWA alterna de Gemma 2/3, capas densas de un MoE).
  `OP_TENSOR_KEYS`/`MOE_EXPERT_KEYS` listan los atributos que nombran tensores
  (`_graph_tensors(graph, limit=)` los expande).
  `generate`/`stream`/`chat`/`stream_chat`/`encode_chat` (sin inyección de
  control), `GraphBackend` (interfaz de `NativeBackend`) y
  `LanguageModel.from_graph`. `cache=` (una `new_cache()` del mismo modelo) en
  `generate`/`stream`/`chat`/`stream_chat` (y vía `GraphBackend`) reutiliza el
  prefijo común con `GraphCache.tokens` (`common_prefix`, `truncate`;
  `head_dims` por slot) y solo calcula el resto, bit a bit igual que desde
  cero; `_pieces` deja `state["cached_tokens"]`. Si `_step`/`_prefill` fallan a
  mitad, la caché se recorta a `length`; una caché de otro modelo lanza
  `ValueError`. Una caché por conversación, nunca usada por dos hilos a la vez.
  `convert_to_graph(source, out_dir, dtype=None)`
  guarda un GGUF (solo ficheros; un directorio lanza `ValueError`) de qwen3,
  qwen2, llama, mistral, gemma/gemma2/gemma3, phi3 y qwen2moe/qwen3moe (`ARCHITECTURES`;
  Mixtral es `llama` con expertos, `_moe_params`); los expertos 3-D
  `ffn_*_exps` se parten en `blk.N.ffn_*_exps.E.weight` (`_ExpertSource`). Un
  vocabulario con `<｜User｜>` usa la plantilla `deepseek` (R1 destilados); el
  pre-tokenizador GGUF `deepseek-r1-qwen` es el de Qwen2. Mistral (`llama`):
  `_mistral_template` elige `mistral-v7[-tekken]` (`[SYSTEM_PROMPT]`),
  `mistral-v3-tekken`, `mistral-v3` (token `[INST]`) o `mistral-v1` (Jinja del
  GGUF con `[INST]` y sin `<<SYS>>`). `deepseek2` (MLA) aún
  no. Un tensor que el grafo no usaría lanza `NotImplementedError`, salvo los
  de visión (`v.`, `mm.`). Conserva sin descuantizar los tipos de bloque del runtime.
  Llama en GGUF usa RoPE `interleaved` (Q/K permutados por llama.cpp); Qwen,
  Gemma y Phi-3, `neox`. Gemma en GGUF ya trae el +1 en las normas. `ModelStore` los guarda y carga (formato `graph`).
- Aceleración (`accel.py`): `linear` y `attention` del grafo usan un backend
  (`prepare_matrix`, `matvec`, `matmul`, `attend`), genérico para cualquier
  modelo de grafo. `matmul(matrix, xs, bias)` = `matvec` por vector, bit a bit
  (por defecto un bucle; `native` usa `wsb_matmul`: decodifica cada
  fila una vez a double y la aplica a grupos de 4 vectores con el mismo orden
  de sumas que `wsb_matvec`). `GraphModel.load(path, accel=None, fuse=True)` o `$WSBUILDER_ACCEL`
  (`ACCEL_BACKENDS`: `auto`, `native`, `process`, `python`). `auto` prueba
  `native` y cae a `python`; `process` (pool con `multiprocessing.shared_memory`)
  solo si se pide, porque con spawn/forkserver los workers reimportan el script
  principal (requiere `if __name__ == "__main__":`). `native` (solo POSIX) compila
  `_accel_kernels.c` en tiempo de ejecución con el compilador del sistema
  (`$CC`, `CFLAGS` sin `-march=native` ni `-ffast-math`, con `-pthread`), lo
  carga con `ctypes`. Hilos (ABI 9): pool POSIX en C por instancia
  (`wsb_pool_create(threads, spin_ns)`/`wsb_pool_destroy`, guardado con
  `weakref.finalize`, `atexit=False`); `wsb_pool_matvec`/`wsb_pool_matmul`/
  `wsb_pool_attend_heads` (una llamada ctypes por producto, argumentos
  validados antes de lanzar trabajo) reparten bloques de ~`NATIVE_CHUNK_MACS`
  (2^14) MACs (filas o items) con un contador atómico (`__atomic`) entre el
  llamante y los workers (reparto dinámico; <2 bloques → solo el llamante);
  resultados idénticos con cualquier número de hilos. Workers: spin
  `NATIVE_SPIN_NS` (20 µs) y luego condvar; señales bloqueadas. Un producto a
  la vez por pool (`trylock`: otro hilo calcula solo); `close()` espera las
  llamadas en curso (`_enter`/`_exit`, contador `_calls` y por hilo en
  `_local`, `RLock`) y es idempotente; desde un hilo con una llamada activa
  (p. ej. un handler de señal) no espera y la última llamada para el pool;
  tras `fork()` el C detecta otro pid y corre en el llamante, y Python
  (`os.register_at_fork`) crea un pool nuevo. `threads` por defecto = CPUs de
  `os.sched_getaffinity` (`_native_threads`, tope `MAX_THREADS`);
  `describe()["pool_threads"]` los hilos reales. Sin `__atomic`/POSIX
  (`WSB_POOL` sin definir) no hay pool. Caché en `$WSBUILDER_CACHE/accel` (por defecto
  `~/.cache/wsbuilder/accel`): directorio 0700 propio del usuario, nombre por
  SHA-256 de fuente, plataforma, Python y compilador, sidecar con el SHA-256 de
  la librería (si no coincide se recompila, nunca se carga), `flock` entre
  procesos y `os.replace` atómico. El wheel sigue siendo puro: el `.c` va como
  `package-data` y en `MANIFEST.in`, sin `ext_modules`. Ops elementales
  (`VECTOR_OPS`: `rms_norm`, `head_rms_norm`, `silu`, `swiglu`, `add`, `mul`,
  `scale`, `rope`, `argmax`): métodos opcionales del backend con la firma de
  las referencias `ref_*` de `accel.py` (el código Python de las ops, que
  `graph.py` usa si el backend no las tiene). `native` las implementa en C
  (ABI 5; zona propia al final de `_accel_kernels.c`) repitiendo cada operación
  en el mismo orden y el `sum()` del Python en uso (Neumaier desde 3.12,
  `compensated`); al arrancar compara cada una con su referencia (`_self_check`,
  bit a bit) y deja en Python las que no coinciden (`vector_ops` lista las de
  C; `vector_ops=False` las desactiva). Con `native` los vectores son
  `array("d")` de punta a punta (`matvec`/`matmul`/`attend` no copian una
  entrada `array("d")` y devuelven `array("d")`; `forward` sigue devolviendo
  `list`). El
  compilador del grafo fusiona `silu`→`mul` en `swiglu` si el valor intermedio
  no se lee después (`_Compiler._swiglu`, por patrón, sin `layers`).
  SIMD: con GCC 5+/Clang en x86-64 (no i386: x87) el `.c` incluye variantes AVX2
  (`__attribute__((target("avx2,f16c")))`, nunca `fma`) de todos los productos
  (`dot_*`, decodificadores de bloque, `decode_row`, `dot_group`); `wsb_init`
  detecta AVX2+F16C (`__builtin_cpu_supports`, `cpuid`) y `wsb_simd_level()`
  lo expone. `wsb_matvec`/`wsb_matmul` (y las variantes `wsb_pool_*`, tras el
  pool) reciben el nivel (0 escalar, 1 AVX2; uno no soportado → -1). Los carriles de dos `__m256d` son las ocho sumas
  parciales del código escalar (Q4_0 conserva su orden 0..7, 16..23, 8..15,
  24..31): resultados idénticos bit a bit. `NativeAccel(simd=)` o
  `$WSBUILDER_ACCEL_SIMD` (`SIMD_LEVELS`: `auto`, `avx2`, `none`; `avx2` sin
  soporte → `AccelError`, y `auto` cae entonces a `python`); `describe()["simd"]`
  da el nivel activo. El matvec AVX2 de los K-quants (Q2_K..Q6_K) tiene dos
  núcleos con los mismos bits: `dot_q*_k_wide` (`WSB_WIDE_KERNEL`: decodificador
  de 256 bits a un buffer float, inlineado salvo en Q6_K, y conversión a double
  desde memoria, sin extraer carriles) para núcleos grandes y `dot_q*_k_narrow`
  (`kq_q*_k` desempaqueta el bloque en int8 y escalas por grupo; luego 4 valores
  por paso en 128 bits) para núcleos pequeños (E-cores de Intel, que parten
  cada operación de 256 bits). `kquant_kernel` elige por el tipo del núcleo
  (CPUID 0x1A; en CPUs híbridas, CPUID 7 EDX bit 15, por CPU lógica con RDPID y
  la caché `core_types`; sin RDPID, siempre los de núcleos grandes).
  `wsb_set_block_kernels(0|1|2)` (auto, grandes, pequeños) fuerza la elección
  en tests y benchmarks.
  Modo rápido opcional (inexacto, desactivado por defecto): `fast=True` en
  `GraphModel.load`/`__init__`, `LanguageModel.from_file`/`from_graph`,
  `ModelStore.load`, `NativeAccel` o `create_backend`, o `$WSBUILDER_ACCEL_FAST=1`
  (`ENV_FAST`, solo si `fast` es `None`; solo lo sigue `native`). Para matrices
  de bloques, `wsb_pool_matmul_q8` (job `WSB_JOB_Q8`, zona propia antes del
  pool en `_accel_kernels.c`) cuantiza cada vector una vez en el llamante a int8
  por bloque (32 o 256, escala `amax/127` en double, sumas por 16) y hace
  productos enteros con los pesos desempaquetados (`wsb_qblock`; K-quants como
  valores cuantizados sin signo ≤ 63 con escala y mínimo por 16), combinados con las
  escalas en double y en orden fijo: escalar = AVX2 (`maddubs`/`madd`) y
  cualquier número de hilos dan los mismos doubles; `matvec` = `matmul` de
  uno. F32/F16/BF16/F64 siguen exactos. `python`/`process` con `fast=True` →
  `ValueError`; `auto` que cae a `python` corre exacto. `model.fast` y
  `describe()["fast"]` lo indican.
- Formato de modelos (`ndjson_model.py`): único formato de modelo y pesos del
  proyecto. Archivo NDJSON: línea 1 `{"format": "wsbuilder-model", "version": 1,
  "architecture", "name", "metadata", "tensor_count"}`; cada línea siguiente un
  tensor `{"tensor", "shape", "dtype", "data"}` (lista plana, orden por filas).
  dtypes `F64`/`F32`/`F16` (redondeo al escribir) e `I32`/`I64`; NaN/infinito
  como cadenas. Versión 2: tensores con `"encoding": "base64"` (bytes
  little-endian, `data` al final) y dtypes `BF16` y bloques ggml
  `Q8_0`/`Q4_0`/`Q4_1`/`Q5_0`/`Q5_1`/`Q2_K`..`Q6_K` (`_BLOCK_DTYPES`, bytes de
  GGUF; el kernel C `native` los multiplica sin descuantizar); un archivo sin
  ellos se sigue escribiendo como versión 1. `to_array`, `row_arrays` (bloques
  de ~1 MiB) y `ModelWriter.add_tensor_bytes`. `ModelReader` valida todas las líneas al abrir, indexa offsets
  y lee cada tensor bajo demanda; `ModelWriter` escribe de forma atómica.
  Errores: `ModelFormatError` (subclase de `ValueError`). `NeuralNetwork.save`/
  `load` usan la arquitectura `wsbuilder.dense` (`blk.N.weight` con forma
  `[salidas, entradas]` y `blk.N.bias`).
- CBOR (`codec.py`): `cbor_dumps`/`cbor_loads`, forma preferida (más corta),
  bignums con tags 2/3, `CBORTag`, `CBORSimple`; el decoder comprueba longitudes
  antes de reservar, limita `max_depth` (256) y rechaza bytes sobrantes. Es
  Python puro: ~30 % menos bytes que JSON compacto pero 3-5x más CPU que `json`.
- Cliente QUIC: `QuicClientConnection` (`quic/client.py`) reutiliza
  `QuicConnection` invirtiendo claves y roles; sigue un Retry y valida
  `original_destination_connection_id`, `initial_source_connection_id` y
  `retry_source_connection_id`. `ClientHandshake` (`quic/tls.py`) exige un
  `CertificateTrust` (verificador WebPKI de `cryptography`), ofrece solo
  `TLS_AES_128_GCM_SHA256`, rechaza HelloRetryRequest y responde a
  `CertificateRequest`. `Http3Client` mantiene una sesión (hilo de E/S y socket
  UDP conectado), un stream bidireccional por petición y rota de conexión al
  agotar `initial_max_streams_bidi`, al quedar inactiva 20 s o al fallar.
- QUIC: el servidor no procesa paquetes 1-RTT antes de completar el handshake
  (RFC 9001 §5.7): los retiene (`MAX_EARLY_SHORT_PACKETS = 16`) hasta verificar
  el Finished y, con mTLS, el certificado del cliente. Solo se confirman
  (ACK) paquetes que exigen confirmación (RFC 9000 §13.2.1).
- QUIC: el emisor respeta el control de flujo del par (`initial_max_*`,
  `MAX_DATA`, `MAX_STREAM_DATA`, con `DATA_BLOCKED`/`STREAM_DATA_BLOCKED`) y la
  ventana NewReno de `quic/recovery.py`; `wait_for_send_room` da backpressure al
  pump de streaming HTTP/3, que termina con `RESET_STREAM` si falla o se atasca.
- IA: `NeuralNetwork`, `DenseLayer`, `DataSet`, `DataSummary`, `ErrorSummary`,
  `describe_data`, `evaluate_errors`, `submit_training_task`; `Predictor`.
  Adaptadores de biblioteca estándar exportados desde `wsbuilder` y
  `wsbuilder.ia`: `ByteTokenizer` (UTF-8 reversible), `HashingTextVectorizer`
  (ngramas Unicode de dimensión fija), `AudioData`, `load_wav` (PCM entero
  8/16/24/32 bits, mezcla mono) y `audio_features` (cinco características).
  Los vectores se usan con `DataSet` y `NeuralNetwork`; no incluyen modelos
  preentrenados ni traducción, transcripción o generación multimodal.

## Flujo y contratos que deben conservarse

1. `HTTPServer` recibe conexiones TCP; `server.py` selecciona HTTP/1 o HTTP/2 y
   gestiona TLS, timeouts, límites y apagado. HTTP/3 usa `Http3Server` sobre UDP.
2. La capa de protocolo construye un `Request`; `App.dispatch()` aplica la
   seguridad y resuelve el handler, con los componentes de cache, métricas y logs
   habilitados por la aplicación. Las rutas WebSocket realizan su propio upgrade
   y ciclo de vida en la capa de transporte.
3. Los handlers pueden devolver `Response`, estructuras JSON, texto o `None`.
   La aplicación normaliza la respuesta y el transporte la serializa.
4. Las vistas pueden usar workers por ruta (`min_threads`, `max_threads`,
   `requests_per_thread`) y cookies de afinidad. Las APIs mantienen su ruta de
   despacho específica. Conserva las cookies `Set-Cookie` que añade el handler.
5. El cierre debe liberar sockets, pools, tareas y recursos de la aplicación.
   Los tests de red usan puertos efímeros y limpieza explícita.

Al tocar protocolos, revisa especialmente los límites de cabeceras y cuerpos,
el control de flujo, el streaming y la liberación de conexiones y streams.
El plazo total de lectura de una petición y la espera entre requests tienen
funciones distintas. Los campos repetidos en HTTP/2/3 se combinan como en
HTTP/1 (`cookie` con `"; "`). WebSocket debe consumir los bytes ya leídos por el buffer HTTP.
HTTP/1.0 no usa codificación chunked. HPACK/QPACK decodifican las cadenas de
campos como ISO-8859-1; los límites y tablas deben contar los octetos recibidos.
HTTP/3 ejecuta los handlers fuera del hilo que recibe los datagramas.
Las peticiones HTTP/3 validan `Content-Length` como decimal ASCII y lo comparan
con los DATA recibidos al terminar; un fallo resetea solo ese stream con
`H3_MESSAGE_ERROR` antes de despachar.

Al tocar persistencia, conserva las búsquedas literales del ORM y los prefijos
literales del cache, incluidos `%`, `_` y barras invertidas. `QuerySet.count()`,
`exists()`, `update()` y `delete()` respetan `limit` y `offset`.

## Restricciones técnicas

- Núcleo: biblioteca estándar de Python. No añadir dependencias de runtime.
- El backend `native` de `accel.py` usa el compilador C del sistema en tiempo de
  ejecución para código propio del repositorio; es opcional (sin compilador se
  usa `python`) y no es una dependencia.
- Extra `tls`: `cryptography>=43`, utilizado únicamente por `pki.py`, `quic/`,
  `http3_server.py` y `http3_client.py` (`rpc.py` lo importa solo para HTTP/3). Los helpers PKI de la API pública se cargan de forma diferida
  para que importar el núcleo no requiera este extra.
- Extra `mdns`: `zeroconf>=0.131`, utilizado únicamente por `mdns.py`; su backend
  sigue siendo opcional al importar el paquete.
- Herramientas permitidas: `setuptools`, `wheel`, `build`, `twine`, `pytest`,
  `ruff`, `mkdocs` y `mkdocs-material`. Las restricciones de documentación están
  en [requirements-docs.txt](requirements-docs.txt). Cualquier dependencia
  adicional requiere autorización expresa del mantenedor.
- Logs: usar `wsbuilder.logs`, `get_log(app)`, `NDJSONLog`, `append_ndjson` o
  `app.enable_logs()` / `app.logs`. Los niveles, tracebacks y salida a stderr ya
  tienen soporte nativo. No usar el módulo `logging` ni librerías de logging.
- Para necesidades nuevas, usar la biblioteca estándar: `unittest.mock`,
  `threading`, `selectors`, `asyncio`, `socket`, `ssl`, `sqlite3`, `json`,
  `signal`, `http.client`, `urllib`.
- Estilo: Python 3.11+, PEP 8, cuatro espacios, `snake_case` para funciones y
  módulos, `PascalCase` para clases, `UPPER_SNAKE_CASE` para constantes,
  módulos pequeños y helpers explícitos. Imitar el código circundante.
- Ruff (`pyproject.toml`): `target-version = "py311"`, `line-length = 100`,
  reglas `E`, `F`, `W`, `I`, `B`, `UP`; se ignoran `E501`, `B905` y `UP031`;
  en `tests/*` también `B023`. isort con `known-first-party = ["wsbuilder"]`.
- Tests: estilo `unittest` (`unittest.TestCase`), con `unittest.mock` para
  sustituciones; ejecución mediante pytest, recursos aislados (puertos efímeros,
  directorios temporales, SQLite en memoria), sincronización determinista con
  `threading.Event` en lugar de esperas fijas y limpieza en `tearDown` /
  `addCleanup`. Cubrir rutas de éxito y de error.

## Entorno y comandos

Ejecutar desde la raíz, con el entorno virtual del proyecto activado. Si no
existe, crear uno con `python3 -m venv .venv` y activar con
`source .venv/bin/activate`.

```sh
python -m pip install -e ".[tls,mdns]" pytest ruff build twine
python -m pip install -r requirements-docs.txt

ruff check src tests examples
PYTHONPATH=src pytest -q
python -m build
python -m twine check dist/*
mkdocs build --strict

python -m wsbuilder --host 127.0.0.1 --port 8765
```

Para trabajo focalizado: `PYTHONPATH=src pytest -q tests/test_http2.py`, cambiando
el archivo por el área de la tabla, o `-k nombre_del_test` para un caso concreto.
Las pruebas de transporte necesitan sockets TCP/UDP locales; si el entorno los
bloquea, la validación debe ejecutarse en uno que los permita.
`python -m build --no-isolation` requiere tener instalados `setuptools>=77` y
`wheel`; el build normal prepara un entorno aislado. Para comprobar que el
núcleo importa sin extras: `python -c "import wsbuilder"` en un entorno sin
`cryptography` ni `zeroconf`.

La demo expone `/`, `/monitor`, `/thread-demo`, `/api/health`, `/api/metrics`,
`/api/metrics/stream`, `/docs`, `/docs.json` y `/ws/` (eco de texto y binario).

## Qué validar según el cambio

| Cambio | Validación |
| --- | --- |
| Lógica de un módulo | Tests del área y Ruff; suite completa al cambiar contratos compartidos o concurrencia |
| Exportaciones, extras o empaquetado | Build, Twine, importación del núcleo sin extras y tests asociados |
| Documentación y enlaces | Revisar las rutas referenciadas; `pytest -q tests/test_documentation_files.py`; MkDocs estricto si afecta al sitio |
| Políticas o workflows | Tests de contribución e identidad y comprobaciones de la PR |

## CI y automatización

| Workflow | Función |
| --- | --- |
| [package-build.yml](.github/workflows/package-build.yml) | Lint, build, Twine, tests con cobertura, mypy informativo e instalación de prueba del wheel sin extras (comprueba `from wsbuilder import *` y los nombres TLS ausentes) en Python 3.11–3.14 |
| [pr-policy.yml](.github/workflows/pr-policy.yml) | Job `enforce-source`: valida autor, rama de origen e identidades de las PRs a `main` |
| [codeql.yml](.github/workflows/codeql.yml) | Análisis CodeQL de Python |
| [docs-pages.yml](.github/workflows/docs-pages.yml) | Construye y publica el sitio MkDocs para cambios pertinentes en `main` |
| [release-from-main.yml](.github/workflows/release-from-main.yml) | Job `test` de solo lectura; el job `create-release` (único con permisos de escritura) calcula la versión, etiqueta `vX.Y.Z` el commit probado de `main`, crea la GitHub Release (con la sección Unreleased de CHANGELOG.md) y lanza la publicación; solo publica si cambian archivos que se distribuyen (`src/`, `pyproject.toml`, `README.md`, `MANIFEST.in`, `LICENSE`) |
| [publish-packages.yml](.github/workflows/publish-packages.yml) | Solo por `workflow_dispatch` sobre un tag: valida que la versión construida coincide con el tag y publica; `id-token: write` solo en el job de PyPI y `contents: write` solo en el de GitHub Release |
| [sync-rulesets.yml](.github/workflows/sync-rulesets.yml) | Sincroniza `.github/rulesets/*.json` con las reglas del repositorio |

La navegación del sitio vive en [mkdocs.yml](mkdocs.yml); la documentación de
APIs generada por `App.enable_docs()` es independiente de ese sitio.
Dependabot se configura en `.github/dependabot.yml`. Las acciones de `actions/*`
y `github/codeql-action/*` usan etiquetas de versión; `pypa/gh-action-pypi-publish`
y `softprops/action-gh-release` se fijan por SHA completo con la versión en un
comentario.

## Git, PRs y versiones

- Seguir [CONTRIBUTING.md](CONTRIBUTING.md). La única cuenta humana autorizada es
  `jorgelsc-dev`; comprobar `gh api user --jq .login` y las identidades de autor y
  committer (`git var GIT_AUTHOR_IDENT`, `git var GIT_COMMITTER_IDENT`) antes de
  crear commits. Configurar la identidad solo en este repo.
- Actualizar referencias con `git fetch origin`, conservar cualquier cambio
  existente y trabajar en una rama temática desde `main` actualizado.
  Prefijos: `feat/`, `fix/`, `docs/`, `chore/`, `refactor/`, `test/`, `perf/`.
- Cada PR aborda un cambio lógico, usa un asunto convencional y apunta a `main`.
  Incluir las validaciones y dejar la revisión y fusión al mantenedor salvo que
  haya una autorización expresa para fusionar.
- `enforce-source` comprueba cuenta, rama e identidades. La protección de `main`
  también exige revisión y comprobaciones actualizadas; consultar las reglas
  vigentes antes de atribuir un bloqueo a un conflicto de código.
- La versión no se escribe en ningún archivo: `setuptools-scm` la deriva de los
  tags de git (`dynamic = ["version"]`). Un tag `vX.Y.Z` construye `X.Y.Z`; cada
  commit posterior, `X.Y.(Z+1).devN+g<hash>`. Los tags los crea
  `release-from-main.yml` sobre commits de `main`; no crear tags manualmente por
  una tarea que no lo requiera. Las PRs que cambian comportamiento añaden su
  entrada en la sección `Unreleased` de [CHANGELOG.md](CHANGELOG.md).
- Mantener fuera de los commits los archivos ignorados y artefactos como `dist/`,
  `build/`, `site/`, caches, bytecode y entornos virtuales. El contenido del sdist
  se controla con [MANIFEST.in](MANIFEST.in).
- Reportar vulnerabilidades en privado, como indica
  [.github/SECURITY.md](.github/SECURITY.md).
