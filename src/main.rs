//! CLI y app de demostracion: `wsbuilder --host 127.0.0.1 --port 8765`.
//!
//! El parser de argumentos es propio (sin `clap`).

use std::process::ExitCode;
use std::time::Duration;

use wsbuilder::ws::{parse_close_payload, OP_BINARY, OP_CLOSE, OP_TEXT};
use wsbuilder::{obj, App, Request, Response, ServerConfig};

const DEFAULT_HOST: &str = "127.0.0.1";
const DEFAULT_PORT: u16 = 8765;

const MONITOR_HTML: &str = r#"<!doctype html>
<html lang="es">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width,initial-scale=1" />
  <title>wsbuilder monitor</title>
  <style>
    :root { color-scheme: light dark; }
    body { font-family: ui-monospace, SFMono-Regular, Menlo, monospace; margin: 20px; }
    .row { display: flex; gap: 10px; align-items: center; margin-bottom: 12px; flex-wrap: wrap; }
    input, button { font: inherit; padding: 6px 8px; }
    #status { font-weight: 600; }
    .grid { display: grid; grid-template-columns: repeat(3, minmax(180px, 1fr)); gap: 10px; margin: 12px 0; }
    .card { border: 1px solid #6666; border-radius: 8px; padding: 10px; }
    .k { opacity: 0.75; font-size: 12px; }
    .v { font-size: 24px; margin-top: 6px; }
    pre { border: 1px solid #6666; border-radius: 8px; padding: 10px; overflow: auto; max-height: 48vh; }
  </style>
</head>
<body>
  <h2>wsbuilder Metrics Live (HTTP Streaming)</h2>
  <div class="row">
    <label>interval:
      <input id="interval" type="number" min="0.1" step="0.1" value="0.5" />
    </label>
    <button id="start">start</button>
    <button id="stop">stop</button>
    <span id="status">disconnected</span>
  </div>
  <div class="grid">
    <div class="card"><div class="k">timestamp</div><div class="v" id="ts">-</div></div>
    <div class="card"><div class="k">http inflight</div><div class="v" id="inflight">0</div></div>
    <div class="card"><div class="k">http requests total</div><div class="v" id="req_total">0</div></div>
    <div class="card"><div class="k">thread load total</div><div class="v" id="load_total">0</div></div>
    <div class="card"><div class="k">thread workers total</div><div class="v" id="workers_total">0</div></div>
    <div class="card"><div class="k">errors total</div><div class="v" id="errors_total">0</div></div>
  </div>
  <pre id="raw">waiting...</pre>
  <script>
    let controller = null;
    let connected = false;
    function setStatus(text) { document.getElementById("status").textContent = text; }
    function updateView(data) {
      const pools = Object.values(data.threads || {});
      const workers = pools.flat();
      const load = workers.reduce((acc, w) => acc + (w.current_load || 0), 0);
      document.getElementById("ts").textContent = data.timestamp_utc || "-";
      document.getElementById("inflight").textContent = data.connections?.http_inflight ?? 0;
      document.getElementById("req_total").textContent = data.http?.requests_total ?? 0;
      document.getElementById("load_total").textContent = load;
      document.getElementById("workers_total").textContent = workers.length;
      document.getElementById("errors_total").textContent = data.errors?.total ?? 0;
      document.getElementById("raw").textContent = JSON.stringify(data, null, 2);
    }
    async function startStream() {
      stopStream();
      const interval = Number(document.getElementById("interval").value || "0.5");
      const safeInterval = Number.isFinite(interval) && interval > 0 ? interval : 0.5;
      controller = new AbortController();
      setStatus("connecting");
      try {
        const url = `/api/metrics/stream?interval=${encodeURIComponent(safeInterval)}&follow=1`;
        const response = await fetch(url, { signal: controller.signal, cache: "no-store" });
        if (!response.ok || !response.body) { setStatus(`error: http ${response.status}`); return; }
        connected = true;
        setStatus("connected");
        const reader = response.body.pipeThrough(new TextDecoderStream()).getReader();
        let buffer = "";
        while (connected) {
          const { value, done } = await reader.read();
          if (done) break;
          buffer += value;
          const lines = buffer.split("\n");
          buffer = lines.pop() || "";
          for (const line of lines) {
            const text = line.trim();
            if (!text) continue;
            try { updateView(JSON.parse(text)); } catch (_e) {}
          }
        }
      } catch (e) {
        if (controller && controller.signal.aborted) { setStatus("stopped"); return; }
        setStatus(`error: ${e}`);
      } finally { connected = false; }
    }
    function stopStream() {
      connected = false;
      if (controller) { controller.abort(); controller = null; }
      setStatus("disconnected");
    }
    document.getElementById("start").addEventListener("click", startStream);
    document.getElementById("stop").addEventListener("click", stopStream);
    startStream();
  </script>
</body>
</html>
"#;

/// App de demostracion de `wsbuilder --host ... --port ...`.
fn build_demo_app() -> App {
    let mut app = App::new();
    app.enable_metrics("wsbuilder-demo");
    app.enable_docs(
        "/docs",
        "/docs.json",
        "wsbuilder runtime docs",
        "Documentacion automatica de la aplicacion demo en vivo.",
    );

    app.view("/", |_r: &Request| {
        Response::html(
            "<h1>wsbuilder</h1>\
             <p>Demo core server running (Rust).</p>\
             <p>Metrics: <code>/api/metrics</code> y <code>/api/metrics/stream</code>.</p>\
             <p>Docs auto: <a href='/docs'>/docs</a> y <code>/docs.json</code>.</p>\
             <p>Live monitor: <a href='/monitor'>/monitor</a>.</p>\
             <p>Thread demo: <code>/thread-demo</code>.</p>",
        )
    });
    app.view("/monitor", |_r: &Request| Response::html(MONITOR_HTML));
    app.view("/thread-demo", |_r: &Request| {
        format!("thread={}", std::thread::current().name().unwrap_or("?"))
    })
    .workers(1, 4)
    .requests_per_thread(0);
    app.api("/api/health", |_r: &Request| obj! { "ok" => true });
    app.ws("/ws/", |ws, _r| {
        // Eco: devuelve cada mensaje de texto o binario tal cual.
        while let Ok(frame) = ws.recv_frame() {
            let sent = match frame.opcode {
                OP_CLOSE => {
                    let (code, reason) = parse_close_payload(&frame.payload).unwrap_or((None, String::new()));
                    let _ = ws.close(code.unwrap_or(1000), &reason);
                    break;
                }
                OP_TEXT => ws.send_text(&frame.text()),
                OP_BINARY => ws.send_binary(&frame.payload),
                _ => Ok(()), // ping (auto_pong ya contesto) o pong
            };
            if sent.is_err() {
                break;
            }
        }
    });
    app
}

const HELP: &str = "\
Levanta un servidor demo HTTP + WebSocket de wsbuilder

uso: wsbuilder [opciones]

  --host HOST                  Host de escucha (por defecto 127.0.0.1)
  --port N                     Puerto de escucha (por defecto 8765)

limites del servidor:
  --max-workers N              conexiones atendidas a la vez
  --max-header-bytes N         tamano maximo de cabeceras
  --max-body-bytes N           tamano maximo del body
  --request-timeout SEG        segundos en total para leer una peticion
  --keepalive-timeout SEG      segundos de espera entre peticiones
  --max-keepalive-requests N   peticiones por conexion (0 = sin limite)
  --shutdown-timeout SEG       segundos de espera al apagar
  --max-ws-message-bytes N     tamano maximo de un mensaje WebSocket

  -h, --help                   muestra esta ayuda
  -V, --version                muestra la version
";

struct Args {
    host: String,
    port: u16,
    config: ServerConfig,
}

fn parse_args(argv: &[String]) -> Result<Option<Args>, String> {
    let mut args = Args {
        host: DEFAULT_HOST.into(),
        port: DEFAULT_PORT,
        config: ServerConfig::default(),
    };
    let mut i = 0;
    while i < argv.len() {
        let raw = &argv[i];
        let (flag, inline) = match raw.split_once('=') {
            Some((f, v)) if f.starts_with("--") => (f.to_string(), Some(v.to_string())),
            _ => (raw.clone(), None),
        };
        match flag.as_str() {
            "-h" | "--help" => {
                print!("{HELP}");
                return Ok(None);
            }
            "-V" | "--version" => {
                println!("wsbuilder {}", wsbuilder::VERSION);
                return Ok(None);
            }
            _ => {}
        }
        let value = match inline {
            Some(v) => v,
            None => {
                i += 1;
                argv.get(i)
                    .cloned()
                    .ok_or_else(|| format!("{flag} necesita un valor"))?
            }
        };
        let int = |v: &str, min: usize| -> Result<usize, String> {
            let n: usize = v.parse().map_err(|_| format!("{flag}: entero invalido {v:?}"))?;
            if n < min {
                return Err(format!("{flag} must be at least {min}, got {n}"));
            }
            Ok(n)
        };
        let secs = |v: &str| -> Result<Duration, String> {
            let s: f64 = v.parse().map_err(|_| format!("{flag}: numero invalido {v:?}"))?;
            if !(s.is_finite() && s >= 0.001) {
                return Err(format!("{flag} must be at least 0.001, got {v}"));
            }
            Ok(Duration::from_secs_f64(s))
        };
        let c = &mut args.config;
        match flag.as_str() {
            "--host" => args.host = value,
            "--port" => {
                args.port = value
                    .parse()
                    .map_err(|_| format!("--port: puerto invalido {value:?}"))?
            }
            "--max-workers" => c.max_connection_workers = int(&value, 1)?,
            "--max-header-bytes" => c.max_request_header_bytes = int(&value, 1)?,
            "--max-body-bytes" => c.max_request_body_bytes = int(&value, 0)?,
            "--request-timeout" => c.request_read_timeout = secs(&value)?,
            "--keepalive-timeout" => c.keepalive_timeout = secs(&value)?,
            "--max-keepalive-requests" => c.max_keepalive_requests = int(&value, 0)?,
            "--shutdown-timeout" => c.graceful_shutdown_timeout = secs(&value)?,
            "--max-ws-message-bytes" => c.max_ws_message_bytes = Some(int(&value, 1)?),
            other => return Err(format!("argumento desconocido: {other}")),
        }
        i += 1;
    }
    Ok(Some(args))
}

fn main() -> ExitCode {
    let argv: Vec<String> = std::env::args().skip(1).collect();
    let args = match parse_args(&argv) {
        Ok(Some(a)) => a,
        Ok(None) => return ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("wsbuilder: error: {e}\n\n{HELP}");
            return ExitCode::from(2);
        }
    };
    let app = build_demo_app();
    let host = if args.host.contains(':') && !args.host.starts_with('[') {
        format!("[{}]", args.host)
    } else {
        args.host.clone()
    };
    match app.run_with(format!("{host}:{}", args.port), args.config) {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("wsbuilder: no se pudo escuchar en {}:{}: {e}", args.host, args.port);
            ExitCode::from(1)
        }
    }
}
