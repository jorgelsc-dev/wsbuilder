//! Chat por WebSocket con difusion entre conexiones.
//!
//! `cargo run --example chat` y abre http://127.0.0.1:8766/ en varias pestanas.
//!
//! Cada conexion guarda su `WsSender` (clonable y `Send`) en una lista
//! compartida; el hilo que recibe un mensaje lo reenvia a todas. El
//! compilador garantiza que la lista solo se toca con el `Mutex` tomado.

use std::sync::{Arc, Mutex};

use wsbuilder::ws::{OP_CLOSE, OP_TEXT};
use wsbuilder::{App, Request, Response, WsSender};

const PAGE: &str = r#"<!doctype html><meta charset="utf-8"><title>chat</title>
<style>body{font:15px system-ui;max-width:640px;margin:40px auto}#log{border:1px solid #8886;border-radius:8px;height:320px;overflow:auto;padding:8px}</style>
<h1>chat wsbuilder</h1><div id="log"></div>
<form id="f"><input id="m" autocomplete="off" style="width:80%"><button>enviar</button></form>
<script>
const ws = new WebSocket(`ws://${location.host}/chat`);
const log = document.getElementById("log");
ws.onmessage = (e) => { const p = document.createElement("div"); p.textContent = e.data; log.append(p); log.scrollTop = 1e9; };
document.getElementById("f").onsubmit = (e) => { e.preventDefault(); const m = document.getElementById("m"); if (m.value) ws.send(m.value); m.value = ""; };
</script>"#;

fn main() -> std::io::Result<()> {
    let peers: Arc<Mutex<Vec<(u64, WsSender)>>> = Arc::new(Mutex::new(Vec::new()));
    let next_id = Arc::new(std::sync::atomic::AtomicU64::new(1));

    let mut app = App::new();
    app.view("/", |_r: &Request| Response::html(PAGE));

    let p = Arc::clone(&peers);
    app.ws("/chat", move |ws, _r| {
        let id = next_id.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
        p.lock().unwrap().push((id, ws.sender()));
        broadcast(&p, &format!("* usuario {id} entro"));
        while let Ok(frame) = ws.recv_frame() {
            match frame.opcode {
                OP_TEXT => broadcast(&p, &format!("{id}: {}", frame.text())),
                OP_CLOSE => break,
                _ => {}
            }
        }
        p.lock().unwrap().retain(|(pid, _)| *pid != id);
        broadcast(&p, &format!("* usuario {id} salio"));
    })
    .keepalive(20.0, 10.0);

    println!("http://127.0.0.1:8766/");
    app.run("127.0.0.1:8766")
}

fn broadcast(peers: &Mutex<Vec<(u64, WsSender)>>, text: &str) {
    let mut list = peers.lock().unwrap();
    // Los envios fallidos (conexion caida) se quitan de la lista.
    list.retain(|(_, sender)| sender.send_text(text).is_ok());
}
