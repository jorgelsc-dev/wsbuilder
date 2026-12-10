# Changelog

All notable changes to `wsbuilder` are listed here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and the project uses
[semantic versioning](https://semver.org/). Versions are released automatically
from `main` (see `CONTRIBUTING.md`): when a release is cut, the
**Unreleased** section becomes the opening of its GitHub Release notes, and the
next pull request moves those entries under the new version heading.

## [Unreleased]

### Security

- Post-quantum key exchange by default: wsbuilder's own TLS 1.3 handshake for
  QUIC (HTTP/3, RPC over HTTP/3, WebSocket over HTTP/3) now offers and prefers
  the hybrid `X25519MLKEM768` group, and also negotiates `SecP256r1MLKEM768`,
  `SecP384r1MLKEM1024`, `MLKEM768` and `MLKEM1024`. Classical peers still
  connect under the default `key_exchange="hybrid"` policy; `"pq"` refuses
  peers without ML-KEM with a TLS alert. TCP TLS contexts (`TLSMaterial`,
  `CertificateManager`, `RpcClient` over http1) take the same policy and use
  OpenSSL's hybrid group when Python is built against OpenSSL 3.5+.
- ML-DSA (post-quantum) certificates for HTTP/3, RPC and mutual TLS: TLS
  signature schemes `mldsa44/65/87`, ML-DSA trust roots in `CertificateTrust`,
  and the peer certificate in `request.tls["peer_cert"]`.
- QUIC: CRYPTO data is split over several Initial/Handshake packets (a
  post-quantum ClientHello no longer fits one datagram), every Initial
  datagram is padded to 1200 bytes, datagrams held back by the
  anti-amplification limit are sent as the client's address is proven, a
  valid Retry token lifts that limit, and a refused ClientHello closes the
  connection with `CRYPTO_ERROR` instead of leaving the client to time out.
  The negotiated cipher suite (AES-256-GCM, ChaCha20-Poly1305) now drives
  packet protection, and `cipher_suites=` (e.g. `CNSA2_CIPHER_SUITES`) is
  accepted by `Http3Server`, `Http3Client` and `RpcClient`.

- HTTP/2: streams reset by the client keep their `MAX_CONCURRENT_STREAMS` slot
  until their handler finishes, queued handlers of reset streams no longer run,
  and a connection that resets too many streams is closed with
  `ENHANCE_YOUR_CALM` ("Rapid Reset", CVE-2023-44487). PING/SETTINGS floods,
  empty-frame floods and CONTINUATION floods are bounded the same way.
- WebSocket handshakes check `Origin`: by default only same-origin pages and
  clients without `Origin` are accepted (Cross-Site WebSocket Hijacking). Use
  `App(ws_allowed_origins=...)`, `@app.ws(..., allowed_origins=...)` or
  `check_origin=` to allow other origins (#87).
- Metrics endpoints (`/api/metrics`, `/api/metrics/stream`) and the ProxyI
  dashboard answer only loopback and private networks by default, accept
  `access=`, `token=` and `authorize=`, and bound NDJSON streams in number and
  duration (#86).
- HTTP/1.1 rejects bare-LF line endings at once and treats methods as
  case-sensitive; header values reject `DEL` (#89, #91).

### Added

- `wsbuilder.pqc`: post-quantum cryptography implemented in-house in pure
  Python on the standard library, with no new dependency. ML-KEM-512/768/1024
  (FIPS 203), ML-DSA-44/65/87 (FIPS 204), X25519, ChaCha20-Poly1305 and HKDF;
  `pqc.seal()` / `pqc.open_sealed()` hybrid X25519 + ML-KEM encryption for
  application data; `pqc.sign()` / `pqc.verify()`; text-armored keys;
  `pqc.status()` reporting what each layer negotiates.
- `wsbuilder.pqc.x509`: ML-DSA certificate authority, server and client
  certificates, PKCS#8 keys and chain validation (`PQCertificateAuthority`,
  `PQTLSMaterial`, `PQTrustStore`), readable by OpenSSL 3.5+.
- `app.enable_pq_tls()` attaches an ML-DSA certificate usable over HTTP/3 and,
  with OpenSSL 3.5+, over TCP (`app.run(..., ssl_context=app.tls)`).
- `app.enable_pq_tokens()` / `pqc.TokenAuthority`: ML-DSA signed bearer tokens
  with `exp`/`nbf`/`iss`/`aud` checks, key rotation and a `@tokens.protect()`
  route decorator.
- `request.tls` over HTTP/3 reports `key_exchange` and `post_quantum`;
  `Http3Client.post_quantum` and `describe()` do too.

- Optional fast mode for block-quantized models, off by default:
  `GraphModel.load(path, fast=True)` (also `LanguageModel.from_file`,
  `LanguageModel.from_graph`, `ModelStore.load`, `NativeAccel(fast=True)`,
  `create_backend(..., fast=True)` or `WSBUILDER_ACCEL_FAST=1`) multiplies
  Q8_0/Q4_0/Q4_1/Q5_0/Q5_1 and Q2_K..Q6_K matrices like llama.cpp: each input
  vector is quantized to int8 per block (32 or 256 values) once per product
  and the products are integer sums (AVX2 `maddubs`/`madd`) scaled by the block
  scales. The logits are no longer bit-identical to the exact backends (about
  1e-3 relative error per product), but they do not depend on the threads or
  the SIMD level, and batched prefill matches token by token. F32/F16/BF16/F64
  matrices stay exact; `python` and `process` refuse `fast=True`.
  `GraphModel.fast` and `describe()["fast"]` report it. Native kernel ABI 8.
  Qwen3-4B Q4_K_M on a 12-thread i7-1355U: prompt 5.8-6.2 → 15-17 tokens/s,
  generation 2.0-2.2 → 4.3-5.3 tokens/s, perplexity 17.10 → 17.19. Q8_0
  generation is memory-bound and gains little.
- Graph models fuse matrices when they load: consecutive `linear` ops that read
  the same value (Q/K/V, gate/up) run as one `matvec`/`matmul` over their
  matrices stacked by rows, with fewer backend calls and thread-pool
  synchronisations. The pattern is generic (same input and `layers`, same
  dtype, encoding and width, a bias on all or none, tensors no other op uses;
  an op that rewrites its input ends the group) and the parts are never stored
  apart. Each row gives the doubles it gives alone, so logits and the KV cache
  are identical bit for bit. `GraphModel(..., fuse=True)` and
  `GraphModel.load(..., fuse=True)`; `fuse=False` turns it off and
  `fused_linears` counts the groups. Qwen3-0.6B Q8_0 (native): decoding about
  6-9% faster and prompt prefill 3-4% faster; Qwen3-4B Q4_K_M about 4-5%.
- Graph models attend a whole prompt batch per layer in one call: the
  `attention` op has a batched runner that appends the keys and values of the
  batch and attends every query to the positions up to its own (sliding
  window and softcap included), and decoding attends all the heads of a token
  in one call. `AccelBackend.attend_batch` and `append_kv` (defaults loop over
  `attend`); the native backend runs them in C (`wsb_attend_heads`, split over
  threads by (query, KV head), and `wsb_kv_scatter`). Results are identical bit
  for bit. Qwen3-0.6B Q8_0, 742-token prompt: prefill about 1.7x faster and
  decoding at that context about 1.4x faster.
- `benchmarks/graph_llm.py --system-repeat N` for longer prompts.
- Native graph backend: `rms_norm`, `head_rms_norm`, `silu`, `mul`, `add`,
  `scale`, `rope`, a fused `silu`+`mul` (SwiGLU, detected by pattern when the
  intermediate value is not used again) and the greedy argmax run in C, and
  vectors stay `array("d")` between kernels without copies. Each C op repeats
  its Python code operation by operation (including the compensated `sum()` of
  Python 3.12+), is checked against it when the backend starts and stays in
  Python if it does not match bit for bit, so results are unchanged.
  `NativeAccel.vector_ops` lists the ops in C; `vector_ops=False` keeps them in
  Python. Qwen3-0.6B Q8_0: prompt prefill about 2x faster.
- Graph models reuse the key/value cache between calls: `generate`, `stream`,
  `chat` and `stream_chat` accept `cache=` (a `new_cache()` of the same model)
  and compute only the part of the prompt that differs from the cached tokens,
  with output identical bit for bit to a run from scratch. `GraphCache` keeps
  the fed ids (`tokens`) and gains `common_prefix()` and `truncate()`; a step
  or prefill that fails half way leaves the cache consistent.
- `benchmarks/graph_llm.py`: load time, prefill and decode speed, time to the
  first token and cache reuse across chat turns of a graph model.
- Path parameters in routes: `/users/{id:int}`, `/files/{rest:path}`, exposed as
  `request.path_params`; static routes take precedence (#88).
- `App(redirect_slashes=True)`: `/items/` answers 308 to `/items` when only the
  other spelling exists (#88).
- `HTTPServer` options `max_ws_connections` and `max_http2_handler_threads`;
  WebSocket connections no longer hold HTTP worker slots (#90).
- Absolute-form request targets and `OPTIONS *` (#89).
- `.github/SECURITY.md` with the private reporting process (#85).
- `benchmarks/http1_keepalive.py` (#91).
- `wsbuilder.weights`: standard-library readers for safetensors (single file
  and sharded `*.index.json`) and GGUF v2/v3 weight files over `mmap`, with
  zero-copy `raw()` views and float conversion of F32/F16/BF16/F64/Q8_0/Q4_0
  tensors. `ModelStore` imports, summarizes and opens these formats;
  `load()` still runs only `wsbuilder.bytelm` models.
- `wsbuilder.bpe`: standard-library byte-level BPE tokenizer that loads
  Hugging Face `tokenizer.json` or GGUF tokenizer metadata, with Qwen2/Qwen3,
  Llama 3 and GPT-2 pre-tokenizers, streaming decode and the Qwen3 chat
  template (`format_qwen3_chat`). `encode_chat` builds the chat prompt from
  the template's control tokens and encodes message text without matching
  any added token, so user text cannot inject turns or tool-call markers.
- Graph models: `model.json` describes a decoder as a validated graph of
  generic ops and `weights.ndjson` holds its tensors; `GraphModel` runs it per
  token with a KV cache and `GraphBackend` / `LanguageModel.from_graph` plug it
  into `LanguageModel`. `convert_to_graph` converts Hugging Face directories
  and GGUF files of Qwen3, Qwen2, Llama and Mistral. Pure Python, standard
  library only.
- `wsbuilder.models`: `import_gguf(path)`, `import_model(model.json,
  weights=)`, `import_weights(path)` and `Model.save(path)`, which writes
  `<path>.json`, `<path>.ndjson` and `<path>.tokenizer.json` tensor by tensor
  (quantized blocks byte for byte), so a GGUF can be saved in wsbuilder's
  format and imported back. That `.json` also loads with
  `LanguageModel.from_file(..., format="graph")` and `ModelStore.import_file`.
- Load a model by format and file: `LanguageModel.from_file(path, format=)`
  (`"gguf"`, `"graph"`, `"ndjson"`), `ModelStore.import_file(..., format=)`
  and `POST /api/llm/import` with `{"path", "format"}`. A `.gguf` file now
  runs as it is (`GraphModel.load`, `store.load`): the graph comes from its
  metadata and the matrices are read from the mapped file in their dtype,
  without a conversion step.
- Graph op `moe` (mixture of experts: softmax or sigmoid router, top-k,
  optional renormalisation, scale, router bias and shared expert) and GGUF
  conversion of `qwen2moe`, `qwen3moe` and Mixtral, with stacked experts split
  into one quantized matrix per expert.
- DeepSeek-R1 distilled models (Qwen 1.5B/7B/14B/32B, Llama 8B/70B): the
  `deepseek-r1-qwen` pre-tokenizer and the `deepseek` chat template, chosen
  when the vocabulary has `<｜User｜>`/`<｜Assistant｜>`.
- Mistral chat: the `mistral-v1`, `mistral-v3`, `mistral-v3-tekken`,
  `mistral-v7` and `mistral-v7-tekken` templates (`[INST]`/`[SYSTEM_PROMPT]`,
  stop on `</s>`), chosen from the GGUF vocabulary like llama.cpp, and the
  `tekken` pre-tokenizer of Mistral Nemo and Small 3 (no `regex` module).
- NDJSON model format version 2: base64-encoded tensors and `BF16`, `Q8_0`,
  `Q4_0` dtypes; version 1 files are still read and written.
- `BPETokenizer.to_json()`; shared `sample_token` in `wsbuilder.ia_lm`.
- `wsbuilder.accel`: graph models run their `linear` and `attention` ops on a
  backend chosen with `GraphModel.load(..., accel=)` or `WSBUILDER_ACCEL`:
  `native` compiles wsbuilder's own C kernel at run time with the system
  compiler and runs it on several threads, `process` uses a process pool over
  shared memory (only when asked for), `python` is the reference. `auto` tries
  `native` and falls back to `python`. The compiled library is cached in
  `WSBUILDER_CACHE` (owner-only directory, SHA-256 checked); the wheel stays
  pure Python.
- `ModelStore` keeps graph models: `import_graph` (a `model.json` or its
  directory; only referenced files are copied, atomically), `convert` (a
  stored GGUF or a local Hugging Face directory or GGUF), and
  `download_huggingface_model` (config, tokenizer and safetensors only, each
  file verified, then converted). `load` runs them with the accelerator,
  `verify` checks every file and `export` copies the directory. The LLM HTTP
  API gains `POST convert` and `download` with `"convert": true`;
  `huggingface_files` also returns each file's git `oid`.
- Ollama GGUF models: `weights` dequantizes `Q4_1`, `Q5_0`, `Q5_1` and the
  K-quants `Q2_K`, `Q3_K`, `Q4_K`, `Q5_K`, `Q6_K`, `Q8_K` bit for bit like
  ggml. The NDJSON format, `convert_to_graph` and the native kernels keep
  `Q4_1`, `Q5_0`, `Q5_1` and `Q2_K` to `Q6_K` matrices as they are (a 7B
  `Q4_K_M` no longer grows 8x as F32); kernel ABI 2.
- `SentencePieceTokenizer` (`wsbuilder.spm`): llama.cpp's SPM tokenizer for
  GGUF files with `tokenizer.ggml.model == "llama"`; graph models accept
  `{"type": "sentencepiece"}` tokenizers.
- `convert_to_graph` converts GGUF files of Gemma, Gemma 2, Gemma 3 and Phi-3
  (vision tensors of multimodal files are left out), and YaRN RoPE scaling
  from GGUF and Hugging Face. Graph ops take `"layers"` to run only in some
  blocks; `rope` gains `scaling: {"type": "yarn", ...}` and `mscale`; new
  chat templates `gemma` and `phi3`.
- `BPETokenizer.from_gguf_metadata` follows llama.cpp for Llama 3
  vocabularies: BOS on when the file has no `tokenizer.ggml.add_bos_token`
  (Ollama's `llama3.2`), and `ignore_merges`.
- `ollama_gguf_path(name, models_dir=None, layers=False)` finds the GGUF blob
  (and optionally the template and params layers) of a model pulled with
  Ollama.

### Removed

- Model sources other than a file: the LLM modules (experimental) now load a
  model from a file in a given format (`.gguf`, `model.json` + `.ndjson`,
  NDJSON) and nothing else. Removed `ollama_gguf_path` and the
  `wsbuilder.ollama` module, the Hugging Face Hub helpers
  (`huggingface_files`, `huggingface_url`, `DEFAULT_HF_ENDPOINT`,
  `ModelStore.download_huggingface`, `ModelStore.download_huggingface_model`,
  `POST /api/llm/download` with `"repo"`), and the conversion of Hugging Face
  directories: `convert_to_graph` and `ModelStore.convert` take GGUF files
  only. Migration: pass the `.gguf` file path (an Ollama blob is a plain GGUF
  file), and download files with `ModelStore.download(url, sha256=...)`.
  `wsbuilder.weights` still reads safetensors files.

### Changed

- `NativeAccel.matvec`, `matmul` and `attend` return `array("d")` instead of
  `list` (same values; compare with `list(...)`, since `array == list` is
  `False`). `GraphModel.forward` still returns a `list`.
- Graph models compute the prompt in batches of `PREFILL_BATCH` (32) tokens:
  `linear` ops run one `AccelBackend.matmul` per batch, and the native kernel
  (`wsb_matmul`, kernel ABI 3) decodes each weight row once for the whole
  batch. Logits, KV cache and generated text stay bit-identical to feeding
  the tokens one by one; the prompt runs about 2.5x (Qwen3-0.6B Q8_0) to 3x
  (Qwen3-4B Q4_K_M) faster on a laptop CPU. `benchmarks/graph_llm.py`
  measures load, prefill, time to first token and decode throughput while
  recording the host load average.
- The package version is derived from git tags with `setuptools-scm`; every
  commit gets a distinct version, so `pip install -U git+...` always updates
  (#69, #72). Releases tag the tested `main` commit directly: no
  `release/vX.Y.Z` branches and no version-bump pull requests (#70, #73).
- Releases are cut only when shipped files change (`src/`, `pyproject.toml`,
  `README.md`, ...), not for docs, CI or tests alone (#71).
- `publish-packages.yml` runs only when dispatched on a tag (#75).
- Connections over capacity get `503 Service Unavailable` with `Retry-After`
  instead of a reset (#90).
- `OPTIONS` answers `204` with an `Allow` header; `Access-Control-*` headers are
  sent only when CORS is enabled (#89).
- `wsbuilder.proxyi` is now a package (`_common`, `stats`, `routing`, `core`);
  every name is still importable from `wsbuilder.proxyi` (#78).
- The IA and LLM modules are documented as experimental (#79).
- The native accelerator runs AVX2 kernels (`wsb_matvec` and `wsb_matmul`,
  kernel ABI 4) on x86-64 CPUs with AVX2 and F16C when built with GCC 5+ or Clang,
  chosen at run time; other CPUs and compilers use the scalar C code. They
  make the same float and double operations in the same order, without fused
  multiply-add, so the results stay bit-identical to the scalar kernels. A
  Q8_0 or Q4_K matrix-vector product runs about 3-4x faster on one core, and
  Qwen3-0.6B Q8_0 decodes about 3x faster on one thread (2.3 to 7.3 tokens/s
  on an i7-1355U); with all threads the gain is smaller (memory-bound).
  `NativeAccel(simd="none")` or `WSBUILDER_ACCEL_SIMD=none` forces the scalar
  kernels; `describe()` reports the level in use.
- The native accelerator runs each product with one ctypes call on a thread
  pool written in C (POSIX threads, kernel ABI 7) instead of a
  `ThreadPoolExecutor`: `matvec`, `matmul` and the attention (`attend`,
  `attend_batch`) are split in blocks of about `NATIVE_CHUNK_MACS` (2^14)
  multiply-adds that the calling thread and the workers take from an atomic
  counter, so performance and efficiency cores share the work dynamically,
  and idle workers spin briefly (`NATIVE_SPIN_NS`, 20 us) before they sleep.
  Results stay bit-identical with any number of threads. `NativeAccel`
  defaults to the CPUs in the process's affinity mask
  (`os.sched_getaffinity`); `describe()["pool_threads"]` reports the threads
  started. `close()` waits for the products in progress, a collected backend
  stops its pool, concurrent callers never block each other and a forked
  child starts a pool of its own. `attend` and `attend_batch` on a closed
  native backend now raise `ValueError` like `matvec` (before, only when the
  work was split over threads). `MATMUL_RANGES_PER_THREAD` is gone. On an
  i7-1355U (12 threads, load average below 1.5 at the start of each run),
  Qwen3-0.6B Q8_0 with a 229-token prompt decodes at 20-23 tokens/s instead
  of 10-12 and computes the prompt at 70-76 tokens/s instead of 42-44; with a
  571-token prompt, 11-11.5 instead of 8.5-8.8 (prompt: 52-62 instead of 37).
  Qwen3-4B Q4_K_M: 2.1 instead of 1.7 tokens/s (prompt: 6.4 instead of 5.5).
  Logits and KV cache keep the same SHA-256 as before, with 1, 5 or 12
  threads.
- AVX2 K-quant matvec (Q2_K..Q6_K, same bits): floats widen to double straight from
  memory, and E-cores run 128-bit kernels picked per core (CPUID 0x1A). i7-1355U:
  Q4_K/Q6_K 6.7/6.0 to 8.0/6.9 GMAC/s on a P-core, 2.1/1.8 to 2.6/2.4 on an E-core;
  Qwen3-4B Q4_K_M decodes at 2.7 tokens/s instead of 2.3 (same logits and KV cache).
- A GGUF file run with the native backend is multiplied straight from its
  memory map instead of being copied (kernel ABI 9: the pool products take a
  matrix in parts, one per tensor of a fused Q/K/V or gate/up matrix, since
  llama.cpp stores those tensors apart). Same bytes: the logits and the KV
  cache keep their SHA-256. On an i7-1355U with the file in the page cache,
  Qwen3-4B Q4_K_M loads in 0.4-0.5 s instead of 1.0 s and Qwen3-0.6B Q8_0 in
  0.37 s instead of 0.56 s, and the process holds the model once (page cache)
  instead of twice: 2.5 GB resident after 8 tokens for the 4B instead of
  4.9 GB (anonymous memory: 126 MB instead of 2.5 GB), 0.75 GB instead of
  1.35 GB for the 0.6B. After loading, a thread reads the file in order
  (`sendfile` to `/dev/null`) so the first products do not fault the pages in
  one by one from a cold disk: with the page cache dropped, loading plus the
  first token takes 2.6 s instead of 3.6 s (4B, NVMe). Decode and prompt
  speeds are unchanged. `GraphModel.mapped_bytes` reports the bytes used in
  place; `close()` unmaps the file. Do not change a loaded `.gguf` in place
  (replacing it with a new file is fine).

### Fixed

- `Database(...)` closes its SQLite connection when a pragma or the replica
  setup fails (#84).
- A refused HTTP/2 stream no longer turns the client's later `RST_STREAM` into a
  connection error.
- Silent `except Exception: pass` blocks now catch specific errors or log them;
  ruff rule `S110` keeps new ones out (#77).
- README links work on PyPI; every documentation page is in the site menu (#82,
  #83).

## [1.5.0] - 2026-11-16

### Changed

- NDJSON is the only format for language models and network weights; native
  pure-Python language model engine (`ByteLanguageModel`).

Earlier releases are described in their
[GitHub Releases](https://github.com/jorgelsc-dev/wsbuilder/releases).
