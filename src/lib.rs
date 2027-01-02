//! # wsbuilder
//!
//! Framework web en Rust **sin dependencias** (solo `std`): HTTP/1.1, HTTP/2,
//! HTTP/3, WebSocket, TLS 1.3 poscuántico, RPC, ORM SQLite, IA y modelos de
//! lenguaje locales.
//!
//! ```no_run
//! use wsbuilder::{obj, App, Request, Response};
//!
//! let mut app = App::new().cors("*");
//! app.enable_metrics("mi-app");
//! app.enable_docs("/docs", "/docs.json", "Mi API", "");
//!
//! app.view("/", |_r: &Request| Response::html("<h1>wsbuilder</h1>"));
//! app.api("/api/health", |_r: &Request| obj! { "ok" => true });
//! app.api("/api/users/{id:int}", |r: &Request| obj! { "id" => r.param_int("id") });
//! app.ws("/ws/", |ws, _r| {
//!     while let Ok(frame) = ws.recv_frame() {
//!         if frame.is_close() { break; }
//!         if frame.is_text() { let _ = ws.send_text(&frame.text()); }
//!     }
//! });
//!
//! app.run("127.0.0.1:8765").unwrap();
//! ```
//!
//! Modulos:
//!
//! | Modulo | Contenido |
//! |--------|-----------|
//! | [`app`] | `App`, dispatch, docs, workers por vista |
//! | [`router`] | `Route`, `Router`, patrones `{id:int}` |
//! | [`http`], [`http1`] | peticion, respuesta, parser HTTP/1.1 |
//! | [`server`] | `Server`, limites, keep-alive, apagado |
//! | [`ws`] | WebSocket RFC 6455 |
//! | [`security`] | ACL, rate limit, bloqueos |
//! | [`metrics`] | `AppMetrics`, NDJSON |
//! | [`cache`] | `MemoryCache`, `ViewCache` |
//! | [`tasks`] | `TaskManager` |
//! | [`logs`] | `Logger` NDJSON |
//! | [`mail`] | servidor SMTP, AUTH, STARTTLS y buzones persistentes |
//! | [`json`] | `Json`, parser y serializador |
//! | [`dns`] | `LocalDNSServer` UDP autoritativo + upstreams |
//! | [`mdns`] | mDNS/DNS-SD: publicar, resolver, descubrir |
//! | [`hpack`] | HPACK (RFC 7541): Huffman y tabla dinamica |
//! | [`http2`] | HTTP/2 h2c en el mismo puerto que HTTP/1.1 |
//! | [`crypto`] | SHA-1, SHA-256, HMAC, base64 |
//! | [`hash`], [`aead`] | SHA-2, HKDF, AES-GCM, ChaCha20-Poly1305 |
//! | [`bignum`], [`ec`], [`rsa`] | Montgomery, P-256/P-384, X25519, Ed25519, RSA |
//! | [`asn1`], [`x509`] | DER, PEM, certificados, cadenas de confianza |
//! | [`tls`], [`conn`] | TLS 1.3 servidor y cliente |
//! | [`pki`] | CA local, emision y rotacion de certificados |
//! | [`sha3`], [`mlkem`] | SHA-3/SHAKE, ML-KEM (FIPS 203) |
//! | [`mldsa`] | ML-DSA (FIPS 204): firmas, certificados y TLS |
//! | [`pqc`], [`tokens`] | claves, `seal`/`open_sealed`, tokens ML-DSA |
//! | [`orm`], [`sqlite`] | ORM, transacciones anidadas, replicas; SQLite por `dlopen` |
//! | [`quic`] | QUIC (RFC 9000/9001/9002): paquetes, recuperacion, Retry, rutas |
//! | [`qpack`], [`http3`] | QPACK (RFC 9204), marcos y peticiones HTTP/3 |
//! | [`http3_server`], [`http3_client`] | HTTP/3 sobre UDP, WebSocket RFC 9220, cliente |
//! | [`ia`], [`predicts`] | redes densas, estadistica con incertidumbre, regresion lineal |
//! | [`ia_text`], [`ia_audio`] | tokens de bytes, rasgos de texto con hash, WAV PCM |
//! | [`ndjson_model`], [`weights`] | modelos NDJSON, dtypes, decuantizacion ggml, safetensors y GGUF |
//! | [`bpe`], [`spm`] | tokenizadores BPE (GPT-2/Qwen/Llama 3/Tekken/Seed) y SentencePiece |
//! | [`ia_lm`] | modelo de lenguaje de bytes, muestreo, `NativeBackend` |
//! | [`accel`] | algebra de los LLM: matrices F32/F16/BF16/cuantizadas, kernels nativos y de referencia, int8 |
//! | [`graph`] | motor de grafos `model.json`: fusiones, cache KV, plantillas de chat, `GraphModel`, `GraphBackend` |
//! | [`graph_convert`], [`models`] | GGUF a grafo, GGUF directo por `mmap`, importar y guardar modelos |
//! | [`llm`] | `ModelStore`, descargas HTTPS, `LanguageModel`, backend OpenAI, rutas HTTP y `/v1/chat/completions` |
//! | [`tools`] | llamadas a herramientas de los modelos de chat |
//! | [`pyrandom`], [`unicode`], [`blake2`] | generador MT19937, normalizacion Unicode, BLAKE2b |

pub mod accel;
pub mod access;
pub mod aead;
pub mod app;
pub mod asn1;
mod atomic;
pub mod bignum;
pub mod blake2;
pub mod bpe;
pub mod cache;
pub mod cbor;
pub mod client;
pub mod conn;
pub mod crypto;
pub mod dns;
pub mod ec;
pub mod graph;
pub mod graph_convert;
pub mod hash;
pub mod hpack;
pub mod http;
pub mod http1;
pub mod http2;
pub mod http3;
pub mod http3_client;
pub mod http3_server;
pub mod ia;
pub mod ia_audio;
pub mod ia_lm;
pub mod ia_text;
pub mod json;
pub mod llm;
pub mod logs;
pub mod mail;
pub mod mdns;
pub mod metrics;
pub mod mldsa;
pub mod mlkem;
pub mod models;
pub mod ndjson_model;
pub mod orm;
pub mod pki;
pub mod pqc;
pub mod predicts;
pub mod proxy;
pub mod pyrandom;
pub mod qpack;
pub mod quic;
pub mod regex;
pub mod router;
pub mod rpc;
pub mod rsa;
pub mod security;
pub mod server;
pub mod sha3;
pub mod spm;
pub mod sqlite;
pub mod tasks;
pub mod timeutil;
pub mod tls;
pub mod tokens;
pub mod tools;
pub mod unicode;
mod unicode_tables;
pub mod weights;
pub mod workers;
pub mod ws;
pub mod x509;

/// Version del crate.
pub const VERSION: &str = env!("CARGO_PKG_VERSION");

pub use access::{Access, EndpointGuard};
pub use app::{App, WsRoute};
pub use cache::{MemoryCache, ViewCache};
pub use cbor::{Cbor, CborError};
pub use client::{ClientError, ClientResponse, HttpClient, ResponseBody, SendOptions, StreamedResponse, Url};
pub use dns::{DnsError, LocalDNSServer};
pub use http::{Body, CookieOptions, Headers, IntoResponse, Param, Request, Response, SameSite};
pub use json::Json;
pub use logs::{Level, Logger};
pub use mail::{MailAddress, MailError, MailServer, MailServerConfig, MailStore, StoredMessage};
pub use mdns::{discover_mdns_services, LocalMDNSServer, MDNSService, MdnsError, ServiceOptions};
pub use metrics::AppMetrics;
pub use proxy::{Balance, ProxyI, ProxyRule, ProxyTarget};
pub use router::{Route, RouteKind, Router};
pub use rpc::{CallError, Codec, IntoRpcReply, RpcClient, RpcError};
pub use security::{AclRule, Network, SecurityConfig, SecurityDecision, SecurityPolicy};
pub use server::{Server, ServerConfig, StopHandle};
pub use tasks::{TaskContext, TaskHandle, TaskManager, TaskStatus};
pub use ws::{AllowedOrigins, Frame, WebSocket, WsError, WsSender};

// Compila los ejemplos de los README (es, en, pt) como doctests; no cambia la documentacion.
#[cfg(doctest)]
#[doc = include_str!("../README.md")]
pub struct ReadmeDoctests;

#[cfg(doctest)]
#[doc = include_str!("../README.en.md")]
pub struct ReadmeEnDoctests;

#[cfg(doctest)]
#[doc = include_str!("../README.pt.md")]
pub struct ReadmePtDoctests;
