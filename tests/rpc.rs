//! RPC de punta a punta: `App::rpc` servido por el servidor real y
//! llamado con `RpcClient` (cliente HTTP/1.1 propio, keep-alive).

use std::sync::Arc;
use std::thread;
use std::time::Duration;

use wsbuilder::cbor::{self, Cbor};
use wsbuilder::{cbor_map, CallError, Codec, HttpClient, Request, Response, RpcClient, RpcError, Server, ServerConfig};

fn users_app() -> wsbuilder::App {
    let mut app = wsbuilder::App::new();
    app.rpc("/users.get", |_r: &Request, payload: Cbor| {
        let id = payload
            .get("id")
            .and_then(Cbor::as_i64)
            .ok_or_else(|| RpcError::new("id is required").code("invalid_argument"))?;
        if id == 404 {
            return Err(RpcError::new("no such user")
                .code("not_found")
                .status(404)
                .details(cbor_map! { "id" => id }));
        }
        Ok(cbor_map! {
            "id" => id,
            "name" => "Ada",
            "avatar" => Cbor::bytes(vec![0u8, 1, 2, 255]),
            "score" => 97.25,
            "big" => Cbor::Int(1i128 << 70),
        })
    });
    app.rpc("/sum", |_r: &Request, payload: Cbor| -> Result<Cbor, RpcError> {
        let total: i128 = payload.as_array().into_iter().flatten().filter_map(Cbor::as_i128).sum();
        Ok(Cbor::Int(total))
    });
    app.rpc("/raw", |_r: &Request, _p: Cbor| -> Result<Response, RpcError> {
        Ok(Response::text("passthrough").status(202))
    });
    app.rpc("/boom", |_r: &Request, _p: Cbor| -> Result<Cbor, RpcError> {
        panic!("explota")
    });
    app.rpc_with(
        "/json-first",
        &["POST"],
        Codec::Json,
        |_r: &Request, p: Cbor| -> Result<Cbor, RpcError> { Ok(p) },
    );
    app
}

#[test]
fn rpc_over_the_wire() {
    let server = Server::bind(users_app().finalize(), "127.0.0.1:0", ServerConfig::default()).unwrap();
    let (stop, addr, join) = server.spawn();
    let base = format!("http://{addr}");

    let users = RpcClient::new(&base).unwrap();
    let user = users.call("/users.get", cbor_map! { "id" => 7 }).unwrap();
    assert_eq!(user.get("name").and_then(Cbor::as_str), Some("Ada"));
    assert_eq!(user.get("avatar").and_then(Cbor::as_bytes), Some(&[0u8, 1, 2, 255][..]));
    assert_eq!(user.get("big"), Some(&Cbor::Int(1i128 << 70)));

    // Errores estructurados con codigo, estado y detalles.
    match users.call("/users.get", cbor_map! { "id" => 404 }) {
        Err(CallError::Rpc(e)) => {
            assert_eq!(
                (e.code.as_str(), e.status, e.message.as_str()),
                ("not_found", 404, "no such user")
            );
            assert_eq!(e.details, Some(cbor_map! { "id" => 404 }));
        }
        other => panic!("unexpected {other:?}"),
    }
    match users.call("/users.get", Cbor::Null) {
        Err(CallError::Rpc(e)) => assert_eq!((e.code.as_str(), e.status), ("invalid_argument", 400)),
        other => panic!("unexpected {other:?}"),
    }
    match users.call("/boom", Cbor::Null) {
        Err(CallError::Rpc(e)) => assert_eq!((e.code.as_str(), e.status), ("internal", 500)),
        other => panic!("unexpected {other:?}"),
    }
    // Una ruta inexistente responde JSON de la app: sigue siendo un RpcError.
    match users.call("/missing", Cbor::Null) {
        Err(CallError::Rpc(e)) => assert_eq!(e.status, 404),
        other => panic!("unexpected {other:?}"),
    }
    // Una Response devuelta pasa intacta (text/plain 202 -> error de transporte en el cliente).
    assert!(matches!(users.call("/raw", Cbor::Null), Err(CallError::Transport(_))));

    // El mismo endpoint en JSON.
    let json_users = RpcClient::new(&base).unwrap().with_codec(Codec::Json);
    let sum = json_users.call("/sum", vec![1, 2, 3, 4]).unwrap();
    assert_eq!(sum, Cbor::Int(10));
    // Bytes no existen en JSON: el servidor responde 500 sin romper el cuerpo.
    match json_users.call("/users.get", cbor_map! { "id" => 7 }) {
        Err(CallError::Rpc(e)) => assert_eq!(e.code, "internal"),
        other => panic!("unexpected {other:?}"),
    }

    // Sin Accept ni Content-Type el endpoint usa su codec por defecto.
    let http = HttpClient::new(&base).unwrap();
    let r = http
        .request("POST", "/json-first", &Default::default(), b"", Duration::from_secs(5))
        .unwrap();
    assert_eq!(r.headers.get("content-type"), Some("application/json; charset=utf-8"));
    assert_eq!(r.text(), "null");
    let r = http.post("/sum", "text/plain", b"1,2", Duration::from_secs(5)).unwrap();
    assert_eq!(r.status, 415);
    assert_eq!(
        cbor::from_slice(&r.body)
            .unwrap()
            .get("error")
            .and_then(|e| e.get("code"))
            .cloned(),
        Some("unsupported_media_type".into())
    );
    let r = http.get("/sum", Duration::from_secs(5)).unwrap();
    assert_eq!(r.status, 405);

    // Muchas llamadas concurrentes sobre conexiones keep-alive reutilizadas.
    let shared = Arc::new(RpcClient::new(&base).unwrap());
    let workers: Vec<_> = (0..8)
        .map(|t| {
            let client = Arc::clone(&shared);
            thread::spawn(move || {
                for i in 0..50i64 {
                    let n = t * 1000 + i;
                    let got = client.call("/sum", vec![n, 1]).unwrap();
                    assert_eq!(got, Cbor::Int((n + 1) as i128));
                }
            })
        })
        .collect();
    for w in workers {
        w.join().unwrap();
    }
    let stats = shared.describe();
    assert_eq!(stats.get("calls").and_then(|c| c.as_i64()), Some(400));
    assert_eq!(stats.get("codec").and_then(|c| c.as_str()), Some("cbor"));

    // Cerrar los clientes libera sus conexiones keep-alive: el apagado no espera.
    drop((users, json_users, http, shared));
    stop.stop();
    join.join().unwrap().unwrap();

    // Sin servidor: error de transporte, no un panico.
    let dead = RpcClient::new(&base).unwrap().with_timeout(Duration::from_secs(2));
    assert!(matches!(dead.call("/sum", vec![1]), Err(CallError::Transport(_))));
}
