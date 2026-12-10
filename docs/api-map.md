# API publica

Esta pagina funciona como mapa rapido de exportaciones publicas visibles desde
`from wsbuilder import ...`.

Para ejemplos completos por nivel, lee [Principiantes](beginners.md),
[Intermedios](intermediate.md) y [Avanzados](advanced.md).

## Nucleo

| Grupo | Exportaciones |
| --- | --- |
| App | `App`, `Route`, `Router`, `HTTPServer` |
| HTTP | `Request`, `Response`, `parse_query_string` |
| WebSocket | `WebSocket`, `parse_close_payload`, `handshake_websocket_with_options` |

Metodos habituales:

- `App.view`, `App.api`, `App.rpc`, `App.route`, `App.ws`
- `App.enable_metrics`, `App.enable_security`, `App.enable_caches`,
  `App.enable_logs`, `App.enable_docs`
- `App.dispatch`, `App.describe`, `App.run`, `App.close`
- `Response.json`, `Response.text`, `Response.html`, `Response.stream`

## Tareas y concurrencia

| Grupo | Exportaciones |
| --- | --- |
| Tareas | `TaskManager`, `TaskHandle`, `TaskContext` |
| Errores | `TaskError`, `TaskClosedError`, `TaskCancelledError`, `TaskRejectedError` |
| Estados | `TASK_PENDING`, `TASK_RUNNING`, `TASK_COMPLETED`, `TASK_FAILED`, `TASK_CANCELLED`, `TASK_REJECTED` |

## Cache y seguridad

| Grupo | Exportaciones |
| --- | --- |
| Cache KV | `Cache`, `SQLiteMemoryCache`, `install_cache` |
| Cache HTTP | `GlobalCacheRule`, `ViewResponseCache`, `install_caches` |
| Seguridad | `ACLRule`, `SecurityDecision`, `SecurityPolicy`, `install_security` |

## Observabilidad

| Grupo | Exportaciones |
| --- | --- |
| Metricas | `AppMetrics`, `install_metrics` |
| Logs | `NDJSONLog`, `install_logs` |

## Persistencia

| Grupo | Exportaciones |
| --- | --- |
| ORM | `Database`, `Model`, `QuerySet`, `Transaction`, `Field` |
| Campos | `IntegerField`, `TextField`, `RealField`, `BlobField`, `BooleanField`, `DateTimeField`, `JSONField` |
| Helpers | `SQL`, `create_tables`, `drop_tables`, `quote_identifier`, `validate_identifier` |
| Replicas | `DatabaseReplica`, `DatabaseReplicaPool`, `OptimizedDatabase`, `SQLite3OptimizationConfig` |

Filtros `QuerySet` documentados:

- `eq`, `ne`, `gt`, `gte`, `lt`, `lte`
- `like`, `ilike`, `contains`, `icontains`
- `startswith`, `istartswith`, `endswith`, `iendswith`
- `in`, `not_in`, `isnull`

## Utilidades HTTP

| Grupo | Exportaciones |
| --- | --- |
| Cabeceras | `normalize_header_name`, `get_header`, `has_header`, `set_header`, `add_header` |
| Cookies | `parse_cookie_header`, `get_cookie`, `build_set_cookie` |

## Comunicacion entre servicios

| Grupo | Exportaciones |
| --- | --- |
| RPC | `RpcClient`, `RpcError`, `RpcTransportError`, `RpcCodec`, `rpc_endpoint` |
| Codec CBOR | `cbor_dumps`, `cbor_loads`, `CBORTag`, `CBORSimple`, `CBORDecodeError`, `CBOREncodeError` |
| HTTP/3 cliente (extra `tls`) | `Http3Client`, `Http3Response`, `Http3Error` |

Metodo de la app: `App.rpc(path, methods=("POST",), *, codec="cbor")`. Guia
completa en [RPC entre servicios](rpc.md).

## Criptografia postcuantica

| Grupo | Exportaciones |
| --- | --- |
| Modulo | `wsbuilder.pqc` (sin dependencias: Python puro sobre la biblioteca estandar) |
| Cifrado hibrido | `pqc.seal`, `pqc.open_sealed`, `pqc.encapsulate`, `pqc.decapsulate`, `pqc.generate_kem_key` |
| Firmas ML-DSA | `pqc.generate_signing_key`, `pqc.sign`, `pqc.verify` |
| Claves | `pqc.PrivateKey`, `pqc.PublicKey`, `pqc.load_key`, `pqc.load_private_key`, `pqc.load_public_key` |
| Tokens | `pqc.TokenAuthority`, `pqc.TokenError`, `pqc.sign_token`, `pqc.verify_token` |
| Certificados | `pqc.x509.PQCertificateAuthority`, `pqc.x509.PQTLSMaterial`, `pqc.x509.PQTrustStore` |
| Primitivas | `pqc.mlkem` (FIPS 203), `pqc.mldsa` (FIPS 204), `pqc.x25519`, `pqc.aead` |
| Diagnostico | `pqc.status()` |

Metodos de la app: `App.enable_pq_tls(...)` y `App.enable_pq_tokens(...)`.
`Http3Server`, `Http3Client`, `RpcClient` y `CertificateManager` aceptan
`key_exchange="hybrid" | "pq" | "classical"`. Guia completa en
[Criptografia postcuantica](post-quantum.md).

## DNS y proxy

| Grupo | Exportaciones |
| --- | --- |
| DNS | `LocalDNSServer` |
| mDNS / DNS-SD (extra `mdns`) | `LocalMDNSServer`, `MDNSService`, `discover_mdns_services` |
| Proxy | `ProxyI`, `proxyi`, `ProxyRule`, `ProxyRouteBuilder`, `ProxyTarget`, `ProxyMetricsBucket`, `RunningStats`, `install_proxyi`, `normalize_balance_mode`, `normalize_target` |

## Balanceo soportado

- `BALANCING_ROUND_ROBIN`
- `BALANCING_WEIGHTED_ROUND_ROBIN`
- `BALANCING_RANDOM`
- `BALANCING_LEAST_CONNECTIONS`
- `BALANCING_LEAST_RESPONSE_TIME`
- `BALANCING_LEAST_REQUESTS`
- `BALANCING_LEAST_BYTES_IN`
- `BALANCING_LEAST_BYTES_OUT`
- `BALANCING_IP_HASH`
- `BALANCING_CONSISTENT_HASH`
- `BALANCING_FIRST_AVAILABLE`
- `BALANCING_POWER_OF_TWO_CHOICES`
- `BALANCING_BEST`
- `SUPPORTED_BALANCING_STRATEGIES`

## IA y prediccion

| Grupo | Exportaciones |
| --- | --- |
| Datos | `DataSet`, `DataSummary`, `ErrorSummary` |
| Redes | `DenseLayer`, `NeuralNetwork`, `submit_training_task` |
| Analisis | `describe_data`, `evaluate_errors` |
| Prediccion | `Predictor` |
| Persistencia de redes | `NeuralNetwork.save`, `NeuralNetwork.load` (NDJSON) |

## Modelos de lenguaje

| Grupo | Exportaciones |
| --- | --- |
| Almacen | `ModelStore` (`import_file`, `import_graph`, `convert`, `download`, `load`, `open`, `export`, `verify`), `ModelRecord` |
| Descargas | `download_file`, `DownloadError` |
| Motor nativo | `ByteLanguageModel`, `NativeBackend`, `format_chat`, `submit_lm_training_task`, `BYTELM_ARCHITECTURE` |
| Ejecucion | `LanguageModel` (`native`, `from_file`, `from_graph`, `from_openai`), `OpenAICompatibleBackend`, `ModelStore(loader=...)` |
| Tokenizador BPE | `BPETokenizer` (`from_file`, `from_json`, `from_pretrained_dir`, `from_gguf_metadata`, `encode_chat`, `to_json`), `BPEStreamDecoder`, `format_qwen3_chat` |
| Tokenizador SentencePiece | `SentencePieceTokenizer` (`from_gguf_metadata`, `from_json`, `from_file`, `to_json`) |
| HTTP | `install_llm`, `App.enable_llm` |
| Formato NDJSON | `ModelReader`, `ModelWriter`, `ModelTensor`, `ModelFormatError`, `MODEL_FORMAT`, `is_model_file`, `read_model_header` |
| Modelos de grafo | `GraphModel` (`accel=`, `accel_name`), `GraphBackend`, `GraphCache`, `GraphFormatError`, `GRAPH_FORMAT`, `GRAPH_OPS`, `convert_to_graph`, `open_gguf`, `LanguageModel.from_graph`, `LanguageModel.from_file(path, format=)`, `models.import_gguf`, `models.import_model`, `models.import_weights`, `models.Model.save` |
| Pesos safetensors y GGUF | `open_weights`, `detect_weights_format`, `SafetensorsReader`, `ShardedSafetensors`, `GGUFReader`, `WeightTensor`, `WeightsFormatError` |

Guia completa en [Modelos de lenguaje](llm.md).

## Modulos directos utiles

Algunas piezas no se reexportan desde `wsbuilder`, pero son utiles para pruebas
de bajo nivel:

- `wsbuilder.ws.WebSocketProtocolError`
- `wsbuilder.ws.WebSocketReadTimeoutError`
- `wsbuilder.ws.WebSocketConnectionClosedError`
- `wsbuilder.ws.WebSocketFrame`
- `wsbuilder.http.parse_http_request`
- `wsbuilder.http.send_http_response`
- `wsbuilder.logs.append_ndjson`
- `wsbuilder.accel`: backends de calculo de los modelos de grafo
  (`create_backend`, `describe`, `NativeAccel`, `ProcessAccel`, `PythonAccel`,
  `AccelBackend`, `AccelError`); ver [Aceleracion](llm.md#aceleracion)
