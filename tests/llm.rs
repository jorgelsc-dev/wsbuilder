//! `llm`: descargas contra un hub HTTP local (redirecciones a otro host,
//! reanudación, sumas), el almacén, los cargadores, el backend OpenAI contra un
//! servidor falso y las rutas HTTP.

use std::collections::HashMap;
use std::io::{BufRead, BufReader, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::path::PathBuf;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use wsbuilder::app::App;
use wsbuilder::hash::Sha256;
use wsbuilder::http::{Body, Request, Response};
use wsbuilder::ia_lm::GenerateOptions;
use wsbuilder::json::Json;
use wsbuilder::llm::{
    detect_model_format, download_file, install_llm, summarize_model_file, ChatResult, DownloadOptions, LanguageModel,
    LlmBackend, LlmError, LlmResult, LlmRoutes, LoadOptions, ModelStore, OpenAICompatibleBackend, PieceStream,
    StoredReader, TextStream,
};
use wsbuilder::ndjson_model::ModelWriter;
use wsbuilder::obj;
use wsbuilder::tools::{ChatPiece, ToolCall};

// ------------------------------------------------------------ datos

fn model_bytes(name: &str) -> Vec<u8> {
    let mut writer = ModelWriter::new(Some("tiny-lm"), Some(name));
    writer.add_metadata("context_length", 2048).unwrap();
    writer
        .add_tensor("token_embd.weight", &[0.25f64; 32], Some(&[8, 4]), "F32", "json")
        .unwrap();
    writer.to_bytes().unwrap()
}

/// Un GGUF v3 con dos metadatos de texto y un tensor F32 de 2x2.
fn gguf_bytes() -> Vec<u8> {
    fn text(value: &str) -> Vec<u8> {
        let mut out = (value.len() as u64).to_le_bytes().to_vec();
        out.extend_from_slice(value.as_bytes());
        out
    }
    let mut out = b"GGUF".to_vec();
    out.extend_from_slice(&3u32.to_le_bytes());
    out.extend_from_slice(&1u64.to_le_bytes());
    out.extend_from_slice(&2u64.to_le_bytes());
    for (key, value) in [("general.architecture", "qwen3"), ("general.name", "Tiny GGUF")] {
        out.extend(text(key));
        out.extend_from_slice(&8u32.to_le_bytes());
        out.extend(text(value));
    }
    out.extend(text("output.weight"));
    out.extend_from_slice(&2u32.to_le_bytes());
    out.extend_from_slice(&2u64.to_le_bytes());
    out.extend_from_slice(&2u64.to_le_bytes());
    out.extend_from_slice(&0u32.to_le_bytes());
    out.extend_from_slice(&0u64.to_le_bytes());
    while out.len() % 32 != 0 {
        out.push(0);
    }
    for value in [1f32, 2.0, 3.0, 4.0] {
        out.extend_from_slice(&value.to_le_bytes());
    }
    out
}

fn safetensors_bytes() -> Vec<u8> {
    let header = br#"{"__metadata__": {"format": "pt"}, "embed.weight": {"dtype": "F32", "shape": [2, 3], "data_offsets": [0, 24]}}"#;
    let mut out = (header.len() as u64).to_le_bytes().to_vec();
    out.extend_from_slice(header);
    for value in 0..6 {
        out.extend_from_slice(&(value as f32).to_le_bytes());
    }
    out
}

fn sha256(data: &[u8]) -> String {
    let mut digest = Sha256::new();
    digest.update(data);
    digest.finalize().iter().map(|b| format!("{b:02x}")).collect()
}

struct TempDir(PathBuf);

impl TempDir {
    fn new(label: &str) -> TempDir {
        let mut bytes = [0u8; 8];
        wsbuilder::crypto::random_bytes(&mut bytes);
        let tag: String = bytes.iter().map(|b| format!("{b:02x}")).collect();
        let path = std::env::temp_dir().join(format!("rws-llm-{label}-{tag}"));
        std::fs::create_dir_all(&path).unwrap();
        TempDir(path)
    }

    fn write(&self, name: &str, data: &[u8]) -> PathBuf {
        let path = self.0.join(name);
        std::fs::write(&path, data).unwrap();
        path
    }

    fn store(&self) -> ModelStore {
        ModelStore::new(Some(&self.0.join("models"))).unwrap()
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

// ------------------------------------------------------------ un hub HTTP

type Seen = Arc<Mutex<Vec<(String, Option<String>, Option<String>)>>>;

/// Un servidor de modelos que redirige los ficheros a una "CDN" en otro host.
struct Hub {
    port: u16,
    files: Arc<Mutex<HashMap<String, Vec<u8>>>>,
    seen: Seen,
    cut_after: Arc<Mutex<Option<usize>>>,
}

struct Head {
    method: String,
    path: String,
    headers: Vec<(String, String)>,
    body: Vec<u8>,
}

impl Head {
    fn header(&self, name: &str) -> Option<String> {
        self.headers
            .iter()
            .find(|(k, _)| k.eq_ignore_ascii_case(name))
            .map(|(_, v)| v.clone())
    }
}

fn read_head(stream: &TcpStream) -> Option<Head> {
    let mut reader = BufReader::new(stream.try_clone().ok()?);
    let mut line = String::new();
    reader.read_line(&mut line).ok()?;
    let mut parts = line.split_whitespace();
    let method = parts.next()?.to_string();
    let path = parts.next()?.to_string();
    let mut headers = Vec::new();
    loop {
        let mut line = String::new();
        reader.read_line(&mut line).ok()?;
        let line = line.trim_end();
        if line.is_empty() {
            break;
        }
        let (k, v) = line.split_once(':')?;
        headers.push((k.trim().to_string(), v.trim().to_string()));
    }
    let mut head = Head {
        method,
        path,
        headers,
        body: Vec::new(),
    };
    if let Some(length) = head.header("content-length").and_then(|l| l.parse::<usize>().ok()) {
        let mut body = vec![0u8; length];
        reader.read_exact(&mut body).ok()?;
        head.body = body;
    }
    Some(head)
}

fn send(stream: &mut TcpStream, status: u16, headers: &[(&str, String)], body: &[u8]) {
    let mut out = format!("HTTP/1.1 {status} X\r\nConnection: close\r\n");
    for (k, v) in headers {
        out.push_str(&format!("{k}: {v}\r\n"));
    }
    out.push_str("\r\n");
    let _ = stream.write_all(out.as_bytes());
    let _ = stream.write_all(body);
}

fn serve(handler: impl Fn(Head, &mut TcpStream) + Send + Sync + 'static) -> u16 {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let port = listener.local_addr().unwrap().port();
    let handler = Arc::new(handler);
    std::thread::spawn(move || {
        for stream in listener.incoming() {
            let Ok(mut stream) = stream else { continue };
            let handler = handler.clone();
            std::thread::spawn(move || {
                if let Some(head) = read_head(&stream) {
                    handler(head, &mut stream);
                }
                let _ = stream.flush();
                let _ = stream.shutdown(std::net::Shutdown::Both);
            });
        }
    });
    port
}

fn hub() -> Hub {
    let files: Arc<Mutex<HashMap<String, Vec<u8>>>> = Arc::new(Mutex::new(HashMap::from([
        ("tiny.ndjson".to_string(), model_bytes("tiny")),
        ("notes.txt".to_string(), b"not a model".to_vec()),
    ])));
    let seen: Seen = Arc::default();
    let cut_after = Arc::new(Mutex::new(None));
    let (f, s, c) = (files.clone(), seen.clone(), cut_after.clone());
    let port_cell = Arc::new(Mutex::new(0u16));
    let port_for_handler = port_cell.clone();
    let port = serve(move |head, stream| {
        s.lock()
            .unwrap()
            .push((head.path.clone(), head.header("authorization"), head.header("range")));
        let name = head.path.rsplit('/').next().unwrap_or_default().to_string();
        let files = f.lock().unwrap();
        if head.path.starts_with("/owner/repo/resolve/main/") {
            if !files.contains_key(&name) {
                return send(stream, 404, &[("Content-Length", "7".into())], b"missing");
            }
            let port = *port_for_handler.lock().unwrap();
            let location = format!("http://localhost:{port}/cdn/{name}");
            return send(
                stream,
                302,
                &[("Location", location), ("Content-Length", "0".into())],
                b"",
            );
        }
        if head.path.starts_with("/cdn/") || head.path.starts_with("/files/") {
            let Some(data) = files.get(&name).cloned() else {
                return send(stream, 404, &[("Content-Length", "7".into())], b"missing");
            };
            let wanted = head.header("range");
            let mut start = 0;
            let mut status = 200;
            let mut extra = Vec::new();
            if let Some(range) = wanted.as_deref().and_then(|r| r.strip_prefix("bytes=")) {
                start = range.split('-').next().unwrap().parse::<usize>().unwrap();
                if start >= data.len() {
                    return send(stream, 416, &[("Content-Length", "0".into())], b"");
                }
                status = 206;
                extra.push((
                    "Content-Range",
                    format!("bytes {start}-{}/{}", data.len() - 1, data.len()),
                ));
            }
            let chunk = &data[start..];
            extra.push(("Content-Length", chunk.len().to_string()));
            let cut = c.lock().unwrap().take_if_none(wanted.is_none());
            match cut {
                Some(cut) => send(stream, status, &extra, &chunk[..cut]),
                None => send(stream, status, &extra, chunk),
            }
            return;
        }
        send(stream, 404, &[("Content-Length", "9".into())], b"not found");
    });
    *port_cell.lock().unwrap() = port;
    Hub {
        port,
        files,
        seen,
        cut_after,
    }
}

trait TakeIf {
    fn take_if_none(&mut self, allowed: bool) -> Option<usize>;
}

impl TakeIf for Option<usize> {
    fn take_if_none(&mut self, allowed: bool) -> Option<usize> {
        if allowed {
            self.take()
        } else {
            None
        }
    }
}

impl Hub {
    fn url(&self, path: &str) -> String {
        format!("http://127.0.0.1:{}{path}", self.port)
    }
}

fn http_options() -> DownloadOptions<'static> {
    DownloadOptions {
        allow_http: true,
        timeout: 10.0,
        ..DownloadOptions::default()
    }
}

// ------------------------------------------------------------ descargas

#[test]
fn a_download_is_verified_and_atomic() {
    let hub = hub();
    let dir = TempDir::new("dl");
    let data = model_bytes("tiny");
    let target = dir.0.join("tiny.ndjson");
    let seen = Mutex::new(Vec::new());
    let progress = |done: u64, total: Option<u64>| seen.lock().unwrap().push((done, total));
    let options = DownloadOptions {
        sha256: Some(sha256(&data)),
        progress: Some(&progress),
        ..http_options()
    };
    let digest = download_file(&hub.url("/files/tiny.ndjson"), &target, &options).unwrap();
    assert_eq!(digest, sha256(&data));
    assert_eq!(std::fs::read(&target).unwrap(), data);
    assert!(!dir.0.join("tiny.ndjson.part").exists());
    let n = data.len() as u64;
    assert_eq!(*seen.lock().unwrap().last().unwrap(), (n, Some(n)));
}

#[test]
fn a_checksum_mismatch_deletes_the_file() {
    let hub = hub();
    let dir = TempDir::new("bad");
    let target = dir.0.join("bad.ndjson");
    let options = DownloadOptions {
        sha256: Some("0".repeat(64)),
        ..http_options()
    };
    let error = download_file(&hub.url("/files/tiny.ndjson"), &target, &options).unwrap_err();
    assert!(matches!(error, LlmError::Download(ref m) if m.starts_with("SHA-256 mismatch: expected 000")));
    assert!(!target.exists());
    assert!(!dir.0.join("bad.ndjson.part").exists());
}

#[test]
fn an_interrupted_download_resumes_with_a_range_request() {
    let hub = hub();
    let dir = TempDir::new("resume");
    let data = model_bytes("tiny");
    let target = dir.0.join("resumed.ndjson");
    let options = DownloadOptions {
        sha256: Some(sha256(&data)),
        ..http_options()
    };
    *hub.cut_after.lock().unwrap() = Some(100);
    let error = download_file(&hub.url("/files/tiny.ndjson"), &target, &options).unwrap_err();
    assert_eq!(error.kind(), "DownloadError");
    assert_eq!(std::fs::metadata(dir.0.join("resumed.ndjson.part")).unwrap().len(), 100);
    download_file(&hub.url("/files/tiny.ndjson"), &target, &options).unwrap();
    assert_eq!(std::fs::read(&target).unwrap(), data);
    let seen = hub.seen.lock().unwrap();
    assert_eq!(seen.last().unwrap().2.as_deref(), Some("bytes=100-"));
}

#[test]
fn a_complete_partial_file_starts_over() {
    let hub = hub();
    let dir = TempDir::new("416");
    let data = model_bytes("tiny");
    let target = dir.0.join("t.ndjson");
    let mut bigger = data.clone();
    bigger.extend_from_slice(b"junk");
    std::fs::write(dir.0.join("t.ndjson.part"), &bigger).unwrap();
    let options = DownloadOptions {
        sha256: Some(sha256(&data)),
        ..http_options()
    };
    download_file(&hub.url("/files/tiny.ndjson"), &target, &options).unwrap();
    assert_eq!(std::fs::read(&target).unwrap(), data);
}

#[test]
fn size_limit_scheme_and_bad_sums() {
    let hub = hub();
    let dir = TempDir::new("limits");
    let options = DownloadOptions {
        max_bytes: 10,
        ..http_options()
    };
    let error = download_file(&hub.url("/files/tiny.ndjson"), dir.0.join("x"), &options).unwrap_err();
    assert!(error.message().ends_with("bytes, over max_bytes=10"), "{error}");
    let url = hub.url("/files/tiny.ndjson");
    let error = download_file(&url, dir.0.join("x"), &DownloadOptions::default()).unwrap_err();
    assert_eq!(
        (error.kind(), error.to_string()),
        (
            "DownloadError",
            format!("only https:// downloads are allowed, not '{url}'")
        )
    );
    let options = DownloadOptions {
        sha256: Some("xyz".into()),
        ..http_options()
    };
    let error = download_file(&url, dir.0.join("x"), &options).unwrap_err();
    assert_eq!(
        error,
        LlmError::Value("sha256 must be 64 hexadecimal characters".into())
    );
    let error = download_file(&hub.url("/files/none"), dir.0.join("x"), &http_options()).unwrap_err();
    assert_eq!(
        error.to_string(),
        format!("download failed: HTTP 404 for {}", hub.url("/files/none"))
    );
}

#[test]
fn the_token_does_not_follow_a_redirect_to_another_host() {
    let hub = hub();
    let dir = TempDir::new("token");
    let options = DownloadOptions {
        token: Some("secret".into()),
        ..http_options()
    };
    download_file(
        &hub.url("/owner/repo/resolve/main/tiny.ndjson"),
        dir.0.join("t.ndjson"),
        &options,
    )
    .unwrap();
    let by_path: HashMap<String, Option<String>> = hub
        .seen
        .lock()
        .unwrap()
        .iter()
        .map(|(p, a, _)| (p.clone(), a.clone()))
        .collect();
    assert_eq!(
        by_path["/owner/repo/resolve/main/tiny.ndjson"].as_deref(),
        Some("Bearer secret")
    );
    assert_eq!(by_path["/cdn/tiny.ndjson"], None);
}

// ------------------------------------------------------------ almacén

#[test]
fn import_list_get_export_verify_remove() {
    let dir = TempDir::new("store");
    let store = dir.store();
    let source = dir.write("My-Model.Q4.ndjson", &model_bytes("My Model"));
    let record = store.import_file(&source, None, None, false, true, None).unwrap();
    assert_eq!(record.id, "my-model");
    assert_eq!(record.format, "ndjson");
    assert_eq!(record.summary.get("metadata"), Some(&obj!("context_length" => 2048)));
    assert_eq!(record.summary.get("parameters"), Some(&Json::from(32)));
    assert_eq!(record.summary.get("dtypes"), Some(&obj!("F32" => 32)));
    assert_eq!(
        record.sha256.as_deref(),
        Some(sha256(&model_bytes("My Model")).as_str())
    );
    assert_eq!(
        record.source.as_deref(),
        Some(format!("file:{}", source.display()).as_str())
    );
    assert!(source.exists(), "import copies by default");
    let ids: Vec<String> = store.list().into_iter().map(|r| r.id).collect();
    assert_eq!(ids, ["my-model"]);
    assert!(store.contains("my-model"));
    assert!(store.verify("my-model").unwrap());

    let exported = store.export("my-model", dir.0.join("out.ndjson")).unwrap();
    assert_eq!(std::fs::read(&exported).unwrap(), model_bytes("My Model"));
    assert_eq!(
        store.export("my-model", &exported).unwrap_err().kind(),
        "FileExistsError"
    );

    assert_eq!(store.rename("my-model", "Renamed").unwrap().name, "Renamed");
    assert_eq!(
        ModelStore::new(Some(&store.root))
            .unwrap()
            .get("my-model")
            .unwrap()
            .name,
        "Renamed"
    );

    store.remove("my-model").unwrap();
    assert!(store.list().is_empty());
    let error = store.get("my-model").unwrap_err();
    assert_eq!(
        (error.kind(), error.to_string()),
        ("KeyError", format!("no model 'my-model' in {}", store.root.display()))
    );
}

#[test]
fn ids_are_unique_and_validated() {
    let dir = TempDir::new("ids");
    let store = dir.store();
    let source = dir.write("a.ndjson", &model_bytes("same"));
    let first = store.import_file(&source, None, None, false, true, None).unwrap();
    let second = store.import_file(&source, None, None, false, true, None).unwrap();
    assert_eq!((first.id.as_str(), second.id.as_str()), ("same", "same-2"));
    let error = store
        .import_file(&source, None, Some("same"), false, true, None)
        .unwrap_err();
    assert_eq!(error, LlmError::Exists("model 'same' already exists".into()));
    let error = store
        .import_file(&source, None, Some("../escape"), false, true, None)
        .unwrap_err();
    assert_eq!(
        error,
        LlmError::Value("model ids use lowercase letters, digits, '.', '_' and '-'".into())
    );
    // Nada queda en preparación tras un fallo.
    assert_eq!(std::fs::read_dir(store.root.join(".staging")).unwrap().count(), 0);
}

#[test]
fn tampering_move_and_broken_manifests() {
    let dir = TempDir::new("tamper");
    let store = dir.store();
    let record = store
        .import_file(
            dir.write("t.ndjson", &model_bytes("tiny")),
            None,
            None,
            false,
            true,
            None,
        )
        .unwrap();
    std::fs::OpenOptions::new()
        .append(true)
        .open(record.path())
        .unwrap()
        .write_all(b"x")
        .unwrap();
    assert!(!store.verify(&record.id).unwrap());

    let source = dir.write("w.ndjson", &model_bytes("weights"));
    let moved = store
        .import_file(&source, Some("weights"), None, true, true, None)
        .unwrap();
    assert!(!source.exists());
    assert_eq!(moved.summary.get("parameters"), Some(&Json::from(32)));

    std::fs::write(record.directory().join("manifest.json"), "{not json").unwrap();
    let ids: Vec<String> = store.list().into_iter().map(|r| r.id).collect();
    assert_eq!(ids, ["weights"]);
}

#[test]
fn unknown_and_malformed_files_are_refused() {
    let dir = TempDir::new("junk");
    let store = dir.store();
    let junk = dir.write("notes.txt", b"just text, not a model");
    let error = store.import_file(&junk, None, None, false, true, None).unwrap_err();
    assert_eq!(
        error.to_string(),
        "not a known model file: wsbuilder NDJSON, safetensors or GGUF (pass require_known_format = false)"
    );
    let kept = store.import_file(&junk, None, None, false, false, None).unwrap();
    assert_eq!((kept.format.as_str(), kept.name.as_str()), ("unknown", "notes"));
    let full = model_bytes("tiny");
    let broken = dir.write("broken.ndjson", &full[..full.len() - 20]);
    let error = store.import_file(&broken, None, None, false, true, None).unwrap_err();
    assert!(error.is_value_like(), "{error:?}");
    assert_eq!(store.list().len(), 1);

    let gguf = gguf_bytes();
    let cut = dir.write("cut.gguf", &gguf[..gguf.len() - 8]);
    assert!(store
        .import_file(&cut, None, None, false, true, None)
        .unwrap_err()
        .message()
        .starts_with("the model file is malformed: "));
    let tensors = safetensors_bytes();
    let cut = dir.write("cut.safetensors", &tensors[..tensors.len() - 4]);
    assert_eq!(
        store
            .import_file(&cut, None, None, false, true, None)
            .unwrap_err()
            .kind(),
        "ValueError"
    );
    let kept = store
        .import_file(dir.write("cut2.gguf", b"GGUF\0\0\0\0"), None, None, false, false, None)
        .unwrap();
    assert_eq!(kept.format, "unknown");
    assert_eq!(kept.summary.get("format"), Some(&Json::from("unknown")));
}

trait ValueLike {
    fn is_value_like(&self) -> bool;
}

impl ValueLike for LlmError {
    fn is_value_like(&self) -> bool {
        self.kind() == "ValueError"
    }
}

#[test]
fn download_into_the_store() {
    let hub = hub();
    let dir = TempDir::new("store-dl");
    let store = dir.store();
    let data = model_bytes("tiny");
    let options = DownloadOptions {
        sha256: Some(sha256(&data)),
        ..http_options()
    };
    let url = hub.url("/files/tiny.ndjson");
    let record = store.download(&url, None, None, None, &options, true).unwrap();
    assert_eq!(record.source.as_deref(), Some(url.as_str()));
    assert_eq!(record.size, data.len() as u64);
    assert!(store.verify(&record.id).unwrap());

    let gguf = gguf_bytes();
    hub.files.lock().unwrap().insert("tiny.gguf".into(), gguf.clone());
    let options = DownloadOptions {
        sha256: Some(sha256(&gguf)),
        ..http_options()
    };
    let record = store
        .download(&hub.url("/files/tiny.gguf"), None, None, None, &options, true)
        .unwrap();
    assert_eq!(record.format, "gguf");
    assert_eq!(record.sha256.as_deref(), Some(sha256(&gguf).as_str()));
    // Un fichero que no es un modelo se borra de la preparación.
    let error = store
        .download(&hub.url("/files/notes.txt"), None, None, None, &http_options(), true)
        .unwrap_err();
    assert_eq!(error.kind(), "ValueError");
    assert_eq!(std::fs::read_dir(store.root.join(".staging")).unwrap().count(), 0);
}

#[test]
fn format_detection_and_summaries() {
    let dir = TempDir::new("formats");
    assert_eq!(detect_model_format(dir.write("a", &model_bytes("tiny"))), "ndjson");
    assert_eq!(detect_model_format(dir.write("c", b"{}")), "unknown");
    assert_eq!(detect_model_format(dir.write("d", b"\0GGUF")), "unknown");
    assert_eq!(detect_model_format(dir.write("e", b"")), "unknown");
    assert_eq!(detect_model_format(dir.write("f", &gguf_bytes())), "gguf");
    assert_eq!(detect_model_format(dir.write("g", &safetensors_bytes())), "safetensors");

    let summary = summarize_model_file(dir.write("m.gguf", &gguf_bytes())).unwrap();
    let field = |s: &Json, k: &str| s.get(k).cloned().unwrap_or(Json::Null);
    assert_eq!(field(&summary, "format"), Json::from("gguf"));
    assert_eq!(field(&summary, "architecture"), Json::from("qwen3"));
    assert_eq!(field(&summary, "name"), Json::from("Tiny GGUF"));
    assert_eq!(
        (field(&summary, "parameters"), field(&summary, "tensors")),
        (Json::from(4), Json::from(1))
    );
    let summary = summarize_model_file(dir.write("m.safetensors", &safetensors_bytes())).unwrap();
    assert_eq!(field(&summary, "parameters"), Json::from(6));
    assert_eq!(field(&summary, "metadata"), obj!("format" => "pt"));
    let summary = summarize_model_file(dir.write("n.txt", b"hello")).unwrap();
    assert_eq!(summary, obj!("format" => "unknown", "file_size" => 5));
}

#[test]
fn gguf_and_safetensors_files_are_imported_and_opened() {
    let dir = TempDir::new("weights");
    let store = dir.store();
    let record = store
        .import_file(dir.write("tiny.gguf", &gguf_bytes()), None, None, false, true, None)
        .unwrap();
    assert_eq!((record.format.as_str(), record.name.as_str()), ("gguf", "Tiny GGUF"));
    assert_eq!(record.id, "tiny-gguf");
    let StoredReader::Weights(reader) = store.open(&record.id).unwrap() else {
        panic!("a gguf opens with its weights reader");
    };
    let tensor = reader.tensor("output.weight").unwrap();
    assert_eq!(tensor.shape, vec![2, 2]);
    let record = store
        .import_file(
            dir.write("w.safetensors", &safetensors_bytes()),
            None,
            None,
            false,
            true,
            None,
        )
        .unwrap();
    assert_eq!(record.format, "safetensors");
    let error = store.load(&record.id, &LoadOptions::default()).unwrap_err();
    assert_eq!(error.kind(), "NotImplementedError");
    assert!(error.message().contains("safetensors"), "{error}");
    // Un GGUF sin los metadatos de un modelo de lenguaje no se ejecuta.
    let error = store.load("tiny-gguf", &LoadOptions::default()).unwrap_err();
    assert_eq!(error.kind(), "ValueError", "{error}");
}

struct Echo;

impl LlmBackend for Echo {
    fn name(&self) -> &str {
        "echo"
    }

    fn complete(&self, prompt: &str, _options: &GenerateOptions) -> LlmResult<ChatResult> {
        Ok(ChatResult {
            text: format!("eco:{prompt}"),
            finish_reason: Some("stop".into()),
            ..ChatResult::default()
        })
    }

    fn complete_stream(&self, prompt: &str, _options: &GenerateOptions) -> LlmResult<TextStream> {
        Ok(Box::new(
            vec![Ok("eco:".to_string()), Ok(prompt.to_string())].into_iter(),
        ))
    }

    fn chat(&self, messages: &[Json], _options: &GenerateOptions) -> LlmResult<ChatResult> {
        let last = messages
            .last()
            .and_then(|m| m.get("content"))
            .and_then(Json::as_str)
            .unwrap_or_default();
        Ok(ChatResult {
            text: format!("eco {last}"),
            finish_reason: Some("stop".into()),
            usage: Some(obj!("total_tokens" => 2)),
            ..ChatResult::default()
        })
    }

    fn chat_stream(&self, messages: &[Json], _options: &GenerateOptions) -> LlmResult<TextStream> {
        let last = messages
            .last()
            .and_then(|m| m.get("content"))
            .and_then(Json::as_str)
            .unwrap_or_default();
        Ok(Box::new(vec![Ok("eco ".to_string()), Ok(last.to_string())].into_iter()))
    }
}

#[test]
fn stored_models_without_a_language_model_are_refused() {
    let dir = TempDir::new("noload");
    let store = dir.store();
    let record = store
        .import_file(dir.write("m.ndjson", &model_bytes("m")), None, None, false, true, None)
        .unwrap();
    let error = store.load(&record.id, &LoadOptions::default()).unwrap_err();
    assert_eq!(
        (error.kind(), error.to_string()),
        (
            "NotImplementedError",
            "'m' (ndjson, architecture 'tiny-lm') is not a language model wsbuilder can run; train one with \
             wsbuilder.ByteLanguageModel"
                .to_string()
        )
    );
}

#[test]
fn a_loader_runs_stored_models_and_is_cached_and_unloaded() {
    let dir = TempDir::new("loader");
    type Loads = Arc<Mutex<Vec<(String, PathBuf, Option<f64>)>>>;
    let seen: Loads = Arc::default();
    let log = seen.clone();
    let store = dir.store().with_loader(Arc::new(move |record, options| {
        log.lock()
            .unwrap()
            .push((record.id.clone(), record.path(), options.defaults.temperature));
        Ok(LanguageModel::new(Box::new(Echo), Some(&record.id)))
    }));
    let record = store
        .import_file(dir.write("m.ndjson", &model_bytes("m")), None, None, false, true, None)
        .unwrap();
    let options = LoadOptions {
        defaults: GenerateOptions {
            temperature: Some(0.0),
            ..GenerateOptions::default()
        },
        ..LoadOptions::default()
    };
    let first = store.load(&record.id, &options).unwrap();
    assert!(Arc::ptr_eq(
        &store.load(&record.id, &LoadOptions::default()).unwrap(),
        &first
    ));
    assert_eq!(*seen.lock().unwrap(), [(record.id.clone(), record.path(), Some(0.0))]);
    assert_eq!(
        first.chat(&Json::from("hola"), &GenerateOptions::default()).unwrap(),
        "eco hola"
    );
    store.remove(&record.id).unwrap();
    assert!(store.list().is_empty());
}

#[test]
fn messages_are_checked() {
    let model = LanguageModel::new(Box::new(Echo), None);
    assert_eq!(model.name, "echo");
    let bad = Json::Array(vec![obj!("role" => "root", "content" => "x")]);
    assert_eq!(
        model.chat(&bad, &GenerateOptions::default()).unwrap_err(),
        LlmError::Value("unknown message role 'root'".into())
    );
    let numbers = Json::Array(vec![obj!("role" => "user", "content" => 3)]);
    assert_eq!(model.chat(&numbers, &GenerateOptions::default()).unwrap(), "eco 3");
}

#[test]
fn stored_networks_and_byte_models_load_back() {
    let dir = TempDir::new("net");
    let store = dir.store();
    let mut network = wsbuilder::ia::NeuralNetwork::with_seed(Some(3));
    network.add_dense(3, Some(2), "tanh").unwrap();
    network.add_dense(1, None, "sigmoid").unwrap();
    let path = dir.0.join("net.ndjson");
    network.save(&path, "F64", Some("red")).unwrap();
    let record = store.import_file(&path, None, None, false, true, None).unwrap();
    assert_eq!(record.summary.get("architecture"), Some(&Json::from("wsbuilder.dense")));
    assert_eq!(record.summary.get("parameters"), Some(&Json::from(3 * 2 + 3 + 3 + 1)));
    let mut same = store.load_network(&record.id, None).unwrap();
    assert_eq!(
        same.predict(&[0.2, -0.4]).unwrap(),
        network.predict(&[0.2, -0.4]).unwrap()
    );

    let byte_model = wsbuilder::ia_lm::ByteLanguageModel::new(8, 4, &[8], Some(1)).unwrap();
    let record = store.add(&byte_model, Some("Mi Bot"), None, "F32").unwrap();
    assert_eq!(
        (record.id.as_str(), record.filename.as_str()),
        ("mi-bot", "mi-bot.ndjson")
    );
    assert_eq!(record.source.as_deref(), Some("wsbuilder"));
    let bot = store.load(&record.id, &LoadOptions::default()).unwrap();
    let greedy = GenerateOptions {
        max_tokens: Some(4),
        temperature: Some(0.0),
        ..GenerateOptions::default()
    };
    let expected = byte_model.generate("ab", &greedy).unwrap();
    assert_eq!(bot.generate("ab", &greedy).unwrap(), expected);
    let streamed: String = bot
        .stream_generate("ab", &greedy)
        .unwrap()
        .map(Result::unwrap)
        .collect();
    assert_eq!(streamed, expected);
}

#[test]
fn from_file_checks_the_format() {
    let dir = TempDir::new("fromfile");
    let path = dir.write("m.gguf", &gguf_bytes());
    let options = LoadOptions::default();
    let error = LanguageModel::from_file(&path, Some("ndjson"), &options).unwrap_err();
    assert_eq!(
        error.to_string(),
        format!("'{}' is not a ndjson model (it looks like gguf)", path.display())
    );
    let error = LanguageModel::from_file(&path, Some("onnx"), &options).unwrap_err();
    assert_eq!(
        error.to_string(),
        "unknown format 'onnx'; use one of ('gguf', 'graph', 'ndjson')"
    );
    let missing = dir.0.join("none.gguf");
    let error = LanguageModel::from_file(&missing, None, &options).unwrap_err();
    assert_eq!(
        (error.kind(), error.to_string()),
        ("FileNotFoundError", missing.display().to_string())
    );
    let other = dir.write("other.json", br#"{"format": "something-else"}"#);
    let error = LanguageModel::from_file(&other, Some("graph"), &options).unwrap_err();
    assert!(error.message().contains("is not a graph model"), "{error}");
    let notes = dir.write("notes.txt", b"hello");
    let error = LanguageModel::from_file(&notes, None, &options).unwrap_err();
    assert_eq!(
        error.to_string(),
        format!(
            "'{}' is a unknown file; use one of ('gguf', 'graph', 'ndjson')",
            notes.display()
        )
    );
}

// ------------------------------------------------------------ OpenAI

type Requests = Arc<Mutex<Vec<(String, Option<String>, Json)>>>;

/// Dos llamadas a la vez; en streaming, repartidas en trozos.
fn send_calls(stream: &mut TcpStream, streamed: bool) {
    let out = if streamed {
        [
            r#"{"role": "assistant", "content": "Voy."}"#,
            r#"{"tool_calls": [{"index": 0, "id": "c0", "type": "function", "function": {"name": "sum", "arguments": ""}}]}"#,
            r#"{"tool_calls": [{"index": 0, "function": {"arguments": "{\"a\": "}}]}"#,
            r#"{"tool_calls": [{"index": 1, "id": "c1", "function": {"name": "now", "arguments": "{}"}}]}"#,
            r#"{"tool_calls": [{"index": 0, "function": {"arguments": "1}"}}]}"#,
            "{}",
        ]
        .map(|delta| format!("data: {{\"choices\": [{{\"delta\": {delta}}}]}}\n\n"))
        .concat()
            + "data: [DONE]\n\n"
    } else {
        r#"{"choices": [{"finish_reason": "tool_calls", "message": {"role": "assistant", "content": "Voy.",
            "tool_calls": [{"id": "c0", "type": "function", "function": {"name": "sum", "arguments": "{\"a\": 1}"}},
            {"id": "c1", "type": "function", "function": {"name": "now", "arguments": "{}"}}]}}]}"#
            .to_string()
    };
    send(
        stream,
        200,
        &[("Content-Length", out.len().to_string())],
        out.as_bytes(),
    )
}

fn openai_server() -> (String, Requests) {
    let requests: Requests = Arc::default();
    let log = requests.clone();
    let port = serve(move |head, stream| {
        if head.method != "POST" {
            return send(stream, 405, &[("Content-Length", "0".into())], b"");
        }
        let body = Json::parse(&String::from_utf8_lossy(&head.body)).unwrap();
        log.lock()
            .unwrap()
            .push((head.path.clone(), head.header("authorization"), body.clone()));
        let chat = head.path.ends_with("/chat/completions");
        if body.get("tools").is_some() {
            return send_calls(stream, body.get("stream").is_some_and(Json::truthy));
        }
        let reply = if chat {
            let messages = body.get("messages").and_then(Json::as_array).unwrap();
            format!(
                "respuesta a {}",
                messages.last().unwrap().get("content").unwrap().as_str().unwrap()
            )
        } else {
            format!("texto para {}", body.get("prompt").unwrap().as_str().unwrap())
        };
        if body.get("stream").is_some_and(Json::truthy) {
            let mut out = String::new();
            for piece in reply.split(' ') {
                let choice = if chat {
                    obj!("delta" => obj!("content" => format!("{piece} ")))
                } else {
                    obj!("text" => format!("{piece} "))
                };
                out.push_str(&format!(
                    "data: {}\n\n",
                    obj!("choices" => Json::Array(vec![choice])).dump()
                ));
            }
            out.push_str(": keep-alive\n\ndata: [DONE]\n\n");
            return send(
                stream,
                200,
                &[("Content-Type", "text/event-stream".into())],
                out.as_bytes(),
            );
        }
        let mut choice = if chat {
            obj!("message" => obj!("role" => "assistant", "content" => reply))
        } else {
            obj!("text" => reply)
        };
        choice.set("finish_reason", "stop");
        let payload = obj!("choices" => Json::Array(vec![choice]), "usage" => obj!("total_tokens" => 7)).dump();
        send(
            stream,
            200,
            &[
                ("Content-Type", "application/json".into()),
                ("Content-Length", payload.len().to_string()),
            ],
            payload.as_bytes(),
        )
    });
    (format!("http://127.0.0.1:{port}/v1"), requests)
}

#[test]
fn openai_chat_and_completion_with_and_without_streaming() {
    let (base, requests) = openai_server();
    let backend = OpenAICompatibleBackend::new(&base, "llama3.2", Some("k"), None, Vec::new()).unwrap();
    let model = LanguageModel::from_openai(backend);
    assert_eq!(model.name, "llama3.2");
    let options = GenerateOptions {
        temperature: Some(0.1),
        ..GenerateOptions::default()
    };
    assert_eq!(model.chat(&Json::from("hola"), &options).unwrap(), "respuesta a hola");
    let (path, auth, body) = requests.lock().unwrap().last().cloned().unwrap();
    assert_eq!(
        (path.as_str(), auth.as_deref()),
        ("/v1/chat/completions", Some("Bearer k"))
    );
    assert_eq!(body.get("model"), Some(&Json::from("llama3.2")));
    assert_eq!(body.get("temperature"), Some(&Json::from(0.1)));
    let none = GenerateOptions::default();
    let streamed: String = model
        .stream_chat(&Json::from("hola"), &none)
        .unwrap()
        .map(Result::unwrap)
        .collect();
    assert_eq!(streamed.trim(), "respuesta a hola");
    let result = model.chat_completion(&Json::from("hola"), &none).unwrap();
    assert_eq!(result.usage, Some(obj!("total_tokens" => 7)));
    assert_eq!(result.finish_reason.as_deref(), Some("stop"));
    assert_eq!(model.generate("x", &none).unwrap(), "texto para x");
    let streamed: String = model.stream_generate("x", &none).unwrap().map(Result::unwrap).collect();
    assert_eq!(streamed.trim(), "texto para x");
}

fn tool(name: &str) -> Json {
    obj!("type" => "function", "function" => obj!("name" => name))
}

#[test]
fn openai_tools_go_and_come() {
    let (base, requests) = openai_server();
    let backend = OpenAICompatibleBackend::new(&base, "m", None, None, Vec::new()).unwrap();
    let model = LanguageModel::from_openai(backend);
    let none = GenerateOptions::default();
    let tools = [tool("sum"), tool("now")];
    let calls = [("c0", "sum", obj!("a" => 1)), ("c1", "now", Json::object())].map(|(id, name, arguments)| ToolCall {
        id: id.into(),
        name: name.into(),
        arguments,
    });
    let result = model.chat_tools(&"hola".into(), &tools, &none).unwrap();
    assert_eq!(result.text, "Voy.");
    assert_eq!(result.finish_reason.as_deref(), Some("tool_calls"));
    assert_eq!(result.tool_calls, calls);
    let pieces: Vec<ChatPiece> = model
        .stream_chat_tools(&"hola".into(), &tools, &none)
        .unwrap()
        .map(Result::unwrap)
        .collect();
    let expected: Vec<ChatPiece> = std::iter::once(ChatPiece::Text("Voy.".into()))
        .chain(calls.into_iter().map(ChatPiece::ToolCall))
        .collect();
    assert_eq!(pieces, expected);
    // La conversación sigue: la llamada y su resultado llegan enteros.
    let answer = obj!("role" => "tool", "content" => "12:00", "tool_call_id" => "c1");
    let messages = Json::Array(vec![result.message(), answer.clone()]);
    model.chat_tools(&messages, &tools, &none).unwrap();
    let (_, _, body) = requests.lock().unwrap().last().cloned().unwrap();
    assert_eq!(body.get("messages"), Some(&messages));
    assert_eq!(body.get("tools"), Some(&Json::Array(tools.to_vec())));
    // Sin herramientas es un chat como los demás.
    let result = model.chat_tools(&"hola".into(), &[], &none).unwrap();
    assert_eq!((result.text.as_str(), result.tool_calls.len()), ("respuesta a hola", 0));
}

#[test]
fn openai_unreachable_server_and_bad_url() {
    let backend = OpenAICompatibleBackend::new("http://127.0.0.1:9/v1", "m", None, Some(2.0), Vec::new()).unwrap();
    let model = LanguageModel::from_openai(backend);
    let error = model
        .chat(&Json::from("hola"), &GenerateOptions::default())
        .unwrap_err();
    assert_eq!(error.kind(), "ConnectionError");
    assert!(
        error.message().starts_with("http://127.0.0.1:9/v1/chat/completions: "),
        "{error}"
    );
    let error = OpenAICompatibleBackend::new("ftp://x", "m", None, None, Vec::new()).unwrap_err();
    assert_eq!(error, LlmError::Value("base_url must be an http(s) URL".into()));
}

// ------------------------------------------------------------ rutas HTTP

struct Served {
    app: Arc<App>,
    dir: TempDir,
}

fn served(routes: LlmRoutes) -> Served {
    let dir = TempDir::new("routes");
    let store = Arc::new(dir.store());
    store
        .import_file(
            dir.write("stored.ndjson", &model_bytes("stored")),
            None,
            None,
            false,
            true,
            None,
        )
        .unwrap();
    let mut app = App::new();
    install_llm(&mut app, Some(store), routes).unwrap();
    Served {
        app: app.finalize(),
        dir,
    }
}

fn all_routes() -> LlmRoutes {
    LlmRoutes {
        models: HashMap::from([("eco".to_string(), Arc::new(LanguageModel::new(Box::new(Echo), None)))]),
        allow_download: true,
        allow_import: true,
        allow_delete: true,
        allow_train: true,
        download_hosts: vec!["models.example".into()],
        backend_options: LoadOptions {
            defaults: GenerateOptions {
                temperature: Some(0.0),
                ..GenerateOptions::default()
            },
            ..LoadOptions::default()
        },
        ..LlmRoutes::default()
    }
}

impl Served {
    fn call(&self, method: &str, path: &str, body: Option<Json>) -> (u16, Option<String>, Vec<u8>) {
        let mut request = Request::new(method, path).with_header("Content-Type", "application/json");
        if let Some(body) = body {
            request = request.with_body(body.dump());
        }
        let response: Response = self.app.dispatch(&mut request, false);
        let content_type = response.headers.get("content-type").map(str::to_string);
        let data = match response.body {
            Body::Full(data) => data,
            Body::Stream(chunks) => chunks.flatten().collect(),
        };
        (response.status, content_type, data)
    }

    fn json(&self, method: &str, path: &str, body: Option<Json>) -> (u16, Json) {
        let (status, _, data) = self.call(method, path, body);
        (status, Json::parse(&String::from_utf8_lossy(&data)).unwrap())
    }

    fn finished(&self, task: &Json) -> Json {
        let deadline = Instant::now() + Duration::from_secs(60);
        loop {
            let (_, snapshot) = self.json("GET", &format!("/api/llm/tasks?id={}", task.dump()), None);
            let status = snapshot
                .get("status")
                .and_then(Json::as_str)
                .unwrap_or_default()
                .to_string();
            if status == "completed" || status == "failed" {
                return snapshot;
            }
            assert!(Instant::now() < deadline, "the task did not finish");
            std::thread::sleep(Duration::from_millis(20));
        }
    }
}

fn user(content: &str) -> Json {
    Json::Array(vec![obj!("role" => "user", "content" => content)])
}

#[test]
fn listing_and_info() {
    let app = served(all_routes());
    let (status, listing) = app.json("GET", "/api/llm/models", None);
    assert_eq!(status, 200);
    let models = listing.get("models").and_then(Json::as_array).unwrap();
    assert_eq!(models.len(), 1);
    assert_eq!(models[0].get("id"), Some(&Json::from("stored")));
    assert_eq!(listing.get("remote"), Some(&Json::Array(vec![Json::from("eco")])));
    let (_, info) = app.json("GET", "/api/llm/model?id=stored", None);
    assert_eq!(info.get("format"), Some(&Json::from("ndjson")));
    let (status, body) = app.json("GET", "/api/llm/model?id=nope", None);
    assert_eq!(
        (status, body),
        (404, obj!("error" => obj!("message" => "unknown model")))
    );
}

#[test]
fn chat_plain_and_streamed() {
    let app = served(all_routes());
    let (status, body) = app.json(
        "POST",
        "/api/llm/chat",
        Some(obj!("model" => "eco", "messages" => user("hola"))),
    );
    assert_eq!(status, 200);
    assert_eq!(
        body,
        obj!("model" => "eco", "text" => "eco hola", "finish_reason" => "stop", "usage" => obj!("total_tokens" => 2))
    );
    let (status, content_type, data) = app.call(
        "POST",
        "/api/llm/chat",
        Some(obj!("model" => "eco", "stream" => true, "messages" => user("hola"))),
    );
    assert_eq!((status, content_type.as_deref()), (200, Some("application/x-ndjson")));
    assert_eq!(
        String::from_utf8(data).unwrap(),
        "{\"content\": \"eco \"}\n{\"content\": \"hola\"}\n"
    );
    let (_, body) = app.json(
        "POST",
        "/api/llm/generate",
        Some(obj!("model" => "eco", "prompt" => "x")),
    );
    assert_eq!(body.get("text"), Some(&Json::from("eco:x")));
    let (status, body) = app.json(
        "POST",
        "/api/llm/chat",
        Some(obj!("model" => "ghost", "messages" => Json::Array(Vec::new()))),
    );
    assert_eq!(
        (status, body),
        (404, obj!("error" => obj!("message" => "unknown model 'ghost'")))
    );
    let (status, body) = app.json("POST", "/api/llm/chat", Some(Json::Array(vec![Json::from("not")])));
    assert_eq!(
        (status, body),
        (400, obj!("error" => obj!("message" => "send a JSON object")))
    );
    let bad_role = Json::Array(vec![obj!("role" => "bot", "content" => "x")]);
    let (status, body) = app.json(
        "POST",
        "/api/llm/chat",
        Some(obj!("model" => "eco", "messages" => bad_role)),
    );
    assert_eq!(
        (status, body),
        (400, obj!("error" => obj!("message" => "unknown message role 'bot'")))
    );
}

#[test]
fn stored_models_that_cannot_chat_answer_501() {
    let app = served(all_routes());
    let (status, body) = app.json(
        "POST",
        "/api/llm/chat",
        Some(obj!("model" => "stored", "messages" => user("hola"))),
    );
    assert_eq!(status, 501);
    let message = body
        .get("error")
        .and_then(|e| e.get("message"))
        .and_then(Json::as_str)
        .unwrap();
    assert!(message.contains("not a language model"), "{message}");
}

#[test]
fn openai_compatible_endpoint() {
    let app = served(all_routes());
    let (_, models) = app.json("GET", "/v1/models", None);
    let ids: Vec<&str> = models
        .get("data")
        .and_then(Json::as_array)
        .unwrap()
        .iter()
        .map(|m| m.get("id").and_then(Json::as_str).unwrap())
        .collect();
    assert_eq!(ids, ["stored", "eco"]);
    let (status, completion) = app.json(
        "POST",
        "/v1/chat/completions",
        Some(obj!("model" => "eco", "messages" => user("hi"))),
    );
    assert_eq!(status, 200);
    assert_eq!(completion.get("object"), Some(&Json::from("chat.completion")));
    let choice = &completion.get("choices").and_then(Json::as_array).unwrap()[0];
    assert_eq!(
        choice.get("message"),
        Some(&obj!("role" => "assistant", "content" => "eco hi"))
    );
    assert_eq!(choice.get("finish_reason"), Some(&Json::from("stop")));
    assert!(completion
        .get("id")
        .and_then(Json::as_str)
        .unwrap()
        .starts_with("chatcmpl-"));

    let (status, content_type, data) = app.call(
        "POST",
        "/v1/chat/completions",
        Some(obj!("model" => "eco", "stream" => true, "messages" => user("hola"))),
    );
    assert_eq!((status, content_type.as_deref()), (200, Some("text/event-stream")));
    let text = String::from_utf8(data).unwrap();
    let events: Vec<&str> = text.split("\n\n").filter(|e| !e.is_empty()).collect();
    assert_eq!(events.len(), 4, "{text}");
    assert_eq!(events[3], "data: [DONE]");
    let pieces: String = events[..2]
        .iter()
        .map(|e| {
            let chunk = Json::parse(e.strip_prefix("data: ").unwrap()).unwrap();
            let choice = chunk.get("choices").and_then(Json::as_array).unwrap()[0].clone();
            assert_eq!(choice.get("finish_reason"), Some(&Json::Null));
            choice
                .get("delta")
                .and_then(|d| d.get("content"))
                .and_then(Json::as_str)
                .unwrap()
                .to_string()
        })
        .collect();
    assert_eq!(pieces, "eco hola");
    assert!(
        events[2].contains("\"delta\": {}, \"finish_reason\": \"stop\""),
        "{}",
        events[2]
    );
}

/// Llama siempre a la primera herramienta.
struct Caller;

impl LlmBackend for Caller {
    fn name(&self) -> &str {
        "caller"
    }

    fn complete(&self, prompt: &str, options: &GenerateOptions) -> LlmResult<ChatResult> {
        Echo.complete(prompt, options)
    }

    fn complete_stream(&self, prompt: &str, options: &GenerateOptions) -> LlmResult<TextStream> {
        Echo.complete_stream(prompt, options)
    }

    fn chat(&self, messages: &[Json], options: &GenerateOptions) -> LlmResult<ChatResult> {
        Echo.chat(messages, options)
    }

    fn chat_stream(&self, messages: &[Json], options: &GenerateOptions) -> LlmResult<TextStream> {
        Echo.chat_stream(messages, options)
    }

    fn chat_tools(&self, _messages: &[Json], tools: &[Json], _options: &GenerateOptions) -> LlmResult<ChatResult> {
        Ok(ChatResult {
            finish_reason: Some("tool_calls".into()),
            tool_calls: vec![ToolCall {
                id: "c0".into(),
                name: tools[0]
                    .get("function")
                    .and_then(|f| f.get("name"))
                    .and_then(Json::as_str)
                    .unwrap()
                    .into(),
                arguments: obj!("a" => 1),
            }],
            ..ChatResult::default()
        })
    }

    fn chat_tools_stream(
        &self,
        messages: &[Json],
        tools: &[Json],
        options: &GenerateOptions,
    ) -> LlmResult<PieceStream> {
        let calls = self.chat_tools(messages, tools, options)?.tool_calls;
        let pieces = std::iter::once(ChatPiece::Text("Voy.".into())).chain(calls.into_iter().map(ChatPiece::ToolCall));
        Ok(Box::new(pieces.map(Ok)))
    }
}

#[test]
fn the_routes_carry_tool_calls() {
    let mut routes = all_routes();
    let caller = LanguageModel::new(Box::new(Caller), None);
    routes.models.insert("caller".into(), Arc::new(caller));
    let app = served(routes);
    let body = |model: &str, more: Json| {
        let mut body = obj!("model" => model, "messages" => user("hola"), "tools" => Json::Array(vec![tool("sum")]));
        if let Json::Object(fields) = more {
            fields.into_iter().for_each(|(key, value)| {
                body.set(&key, value);
            });
        }
        Some(body)
    };
    let call =
        obj!("id" => "c0", "type" => "function", "function" => obj!("name" => "sum", "arguments" => "{\"a\":1}"));
    let calls = Json::Array(vec![call.clone()]);
    let (status, reply) = app.json("POST", "/v1/chat/completions", body("caller", Json::object()));
    assert_eq!(status, 200);
    let choice = &reply.get("choices").and_then(Json::as_array).unwrap()[0];
    assert_eq!(choice.get("finish_reason"), Some(&Json::from("tool_calls")));
    assert_eq!(
        choice.get("message"),
        Some(&obj!("role" => "assistant", "content" => Json::Null, "tool_calls" => calls.clone()))
    );
    let (_, _, data) = app.call("POST", "/v1/chat/completions", body("caller", obj!("stream" => true)));
    let text = String::from_utf8(data).unwrap();
    let choices: Vec<Json> = text
        .split("\n\n")
        .filter_map(|event| Json::parse(event.strip_prefix("data: ")?).ok())
        .map(|chunk| chunk.get("choices").and_then(Json::as_array).unwrap()[0].clone())
        .collect();
    assert_eq!(choices.len(), 3, "{text}");
    assert_eq!(choices[0].get("delta"), Some(&obj!("content" => "Voy.")));
    let part = &choices[1]
        .get("delta")
        .and_then(|d| d.get("tool_calls"))
        .and_then(Json::as_array)
        .unwrap()[0];
    assert_eq!(part.get("index"), Some(&Json::from(0)));
    assert_eq!(part.get("function"), call.get("function"));
    assert_eq!(choices[2].get("finish_reason"), Some(&Json::from("tool_calls")));
    // La ruta propia.
    let (_, reply) = app.json("POST", "/api/llm/chat", body("caller", Json::object()));
    assert_eq!(reply.get("tool_calls"), Some(&calls));
    let (_, _, data) = app.call("POST", "/api/llm/chat", body("caller", obj!("stream" => true)));
    let text = String::from_utf8(data).unwrap();
    assert_eq!(
        Json::parse(text.lines().last().unwrap()).unwrap(),
        obj!("tool_calls" => calls)
    );
    // Quien no sabe llamar lo dice, salvo que se le pida que no llame.
    for (more, expected) in [
        (Json::object(), Some("the echo backend does not support tools")),
        (
            obj!("tool_choice" => "required"),
            Some("tool_choice must be 'auto' or 'none'"),
        ),
        (obj!("tools" => 3), Some("tools must be a list, not 'int'")),
        (obj!("tool_choice" => "none"), None),
    ] {
        let (status, reply) = app.json("POST", "/v1/chat/completions", body("eco", more));
        let error = reply.get("error").and_then(|e| e.get("message")).and_then(Json::as_str);
        assert_eq!((status, error), (if expected.is_some() { 400 } else { 200 }, expected));
    }
}

#[test]
fn download_endpoint_checks_hosts_and_scheme() {
    let app = served(all_routes());
    let (status, body) = app.json(
        "POST",
        "/api/llm/download",
        Some(obj!("url" => "https://evil.example/x.ndjson")),
    );
    assert_eq!(
        (status, body),
        (
            403,
            obj!("error" => obj!("message" => "downloads from evil.example are not allowed"))
        )
    );
    let (status, _) = app.json(
        "POST",
        "/api/llm/download",
        Some(obj!("url" => "http://models.example/x.ndjson")),
    );
    assert_eq!(status, 400);
    let (status, body) = app.json(
        "POST",
        "/api/llm/download",
        Some(obj!("url" => "https://models.example/owner/repo/resolve/main/x.ndjson")),
    );
    assert_eq!(status, 202);
    let snapshot = app.finished(body.get("task").unwrap());
    assert_eq!(snapshot.get("status"), Some(&Json::from("failed")));
    assert_eq!(app.json("GET", "/api/llm/tasks?id=unknown", None).0, 404);
}

#[test]
fn import_convert_and_delete() {
    let app = served(all_routes());
    let path = app.dir.write("another.ndjson", &model_bytes("another"));
    let path_text = path.display().to_string();
    let (status, body) = app.json("POST", "/api/llm/import", Some(obj!("path" => path_text.as_str())));
    assert_eq!((status, body.get("id")), (201, Some(&Json::from("another"))));
    let (status, body) = app.json("POST", "/api/llm/import", Some(obj!("path" => "/no/such/file")));
    assert_eq!(
        (status, body),
        (400, obj!("error" => obj!("message" => "/no/such/file")))
    );
    for format in [Json::from("gguf"), Json::from("onnx"), Json::from(3)] {
        let (status, _) = app.json(
            "POST",
            "/api/llm/import",
            Some(obj!("path" => path_text.as_str(), "format" => format.clone())),
        );
        assert_eq!(status, 400, "{}", format.dump());
    }
    let (status, body) = app.json("POST", "/api/llm/convert", Some(obj!("source" => 3)));
    assert_eq!(
        (status, body),
        (
            400,
            obj!("error" => obj!("message" => "send the source: a stored model id or a local path"))
        )
    );
    let (status, body) = app.json("POST", "/api/llm/convert", Some(obj!("source" => "another")));
    assert_eq!(status, 202);
    let snapshot = app.finished(body.get("task").unwrap());
    assert_eq!(snapshot.get("status"), Some(&Json::from("failed")));
    assert_eq!(
        snapshot.get("error"),
        Some(&Json::from(
            "'another' (ndjson) cannot be converted; only GGUF files can"
        ))
    );
    let (status, body) = app.json("POST", "/api/llm/delete", Some(obj!("id" => "another")));
    assert_eq!((status, body), (200, obj!("deleted" => "another")));
    assert_eq!(
        app.json("POST", "/api/llm/delete", Some(obj!("id" => "another"))).0,
        404
    );
}

#[test]
fn disk_changing_routes_are_off_by_default() {
    let app = served(LlmRoutes::default());
    assert_eq!(app.call("GET", "/api/llm/models", None).0, 200);
    for path in [
        "/api/llm/download",
        "/api/llm/import",
        "/api/llm/delete",
        "/api/llm/train",
        "/api/llm/convert",
    ] {
        assert_eq!(app.call("POST", path, Some(obj!())).0, 404, "{path}");
    }
    assert_eq!(app.call("GET", "/api/llm/tasks?id=1", None).0, 404);
}

#[test]
fn train_a_native_model_over_http_and_chat_with_it() {
    let app = served(all_routes());
    let conversations = Json::Array(vec![Json::Array(vec![
        obj!("role" => "user", "content" => "hola"),
        obj!("role" => "assistant", "content" => "Hola!"),
    ])]);
    let (status, body) = app.json(
        "POST",
        "/api/llm/train",
        Some(obj!(
            "name" => "Bot HTTP", "conversations" => conversations, "context" => 16, "embedding" => 8,
            "hidden" => Json::Array(vec![Json::from(32)]), "epochs" => 60, "learning_rate" => 0.1, "seed" => 1,
        )),
    );
    assert_eq!(status, 202);
    let snapshot = app.finished(body.get("task").unwrap());
    assert_eq!(
        snapshot.get("status"),
        Some(&Json::from("completed")),
        "{}",
        snapshot.dump()
    );
    let result = snapshot.get("result").unwrap();
    assert_eq!(result.get("id"), Some(&Json::from("bot-http")));
    assert_eq!(
        result.get("summary").and_then(|s| s.get("architecture")),
        Some(&Json::from("wsbuilder.bytelm"))
    );
    assert_eq!(
        snapshot.get("metadata").and_then(|m| m.get("epoch")),
        Some(&Json::from(60))
    );
    let (status, body) = app.json(
        "POST",
        "/api/llm/chat",
        Some(obj!("model" => "bot-http", "messages" => user("hola"))),
    );
    assert_eq!((status, body.get("text")), (200, Some(&Json::from("Hola!"))));
    let (_, body) = app.json(
        "POST",
        "/v1/chat/completions",
        Some(obj!("model" => "bot-http", "stream" => false, "messages" => user("hola"))),
    );
    let choice = &body.get("choices").and_then(Json::as_array).unwrap()[0];
    assert_eq!(
        choice.get("message").and_then(|m| m.get("content")),
        Some(&Json::from("Hola!"))
    );
}

#[test]
fn train_requests_are_validated() {
    let app = served(all_routes());
    let a = || Json::Array(vec![Json::from("a")]);
    let bad = [
        obj!(),
        obj!("texts" => a(), "conversations" => Json::Array(Vec::new())),
        obj!("texts" => Json::Array(vec![Json::from(1)])),
        obj!("texts" => a(), "epochs" => 0),
        obj!("texts" => a(), "epochs" => 1_000_000),
        obj!("texts" => a(), "hidden" => Json::Array(vec![Json::from(1_000_000)])),
        obj!("texts" => a(), "context" => 10_000),
        obj!("texts" => a(), "learning_rate" => "fast"),
        obj!("texts" => Json::Array(vec![Json::from("x".repeat(2 * 1024 * 1024))])),
        obj!("conversations" => Json::Array(vec![Json::from("no")])),
    ];
    for payload in bad {
        assert_eq!(
            app.call("POST", "/api/llm/train", Some(payload.clone())).0,
            400,
            "{}",
            payload.dump()
        );
    }
}
