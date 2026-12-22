//! Servicio RPC con CBOR y su cliente.
//!
//! ```text
//! cargo run --release --example rpc -- serve 127.0.0.1:8770
//! cargo run --release --example rpc -- call http://127.0.0.1:8770 7
//! cargo run --release --example rpc -- bench http://127.0.0.1:8770 20000
//! ```

use wsbuilder::cbor::Cbor;
use wsbuilder::{cbor_map, App, Request, RpcClient, RpcError};

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    match args.first().map(String::as_str) {
        Some("bench") => {
            let base = args.get(1).map(String::as_str).unwrap_or("http://127.0.0.1:8770");
            let n: u32 = args.get(2).and_then(|v| v.parse().ok()).unwrap_or(20000);
            let users = RpcClient::new(base).expect("base url");
            let start = std::time::Instant::now();
            for i in 0..n {
                users
                    .call("/users.get", cbor_map! { "id" => i as i64 + 1 })
                    .expect("call");
            }
            let secs = start.elapsed().as_secs_f64();
            println!(
                "{{\"calls\":{n},\"secs\":{secs:.3},\"calls_per_sec\":{:.0}}}",
                n as f64 / secs
            );
        }
        Some("call") => {
            let base = args.get(1).map(String::as_str).unwrap_or("http://127.0.0.1:8770");
            let id: i64 = args.get(2).and_then(|v| v.parse().ok()).unwrap_or(7);
            let users = RpcClient::new(base).expect("base url");
            match users.call("/users.get", cbor_map! { "id" => id }) {
                Ok(user) => println!("{user}"),
                Err(e) => {
                    eprintln!("error: {e}");
                    std::process::exit(1);
                }
            }
            println!("{}", users.describe());
        }
        _ => {
            let addr = args.get(1).map(String::as_str).unwrap_or("127.0.0.1:8770");
            let mut app = App::new();
            app.rpc("/users.get", |_r: &Request, payload: Cbor| {
                let id = payload
                    .get("id")
                    .and_then(Cbor::as_i64)
                    .ok_or_else(|| RpcError::new("id is required").code("invalid_argument"))?;
                if id <= 0 {
                    return Err(RpcError::new("no such user").code("not_found").status(404));
                }
                Ok(cbor_map! { "id" => id, "name" => "Ada", "tags" => vec!["math", "engines"], "avatar" => Cbor::bytes(vec![1u8, 2, 3]) })
            });
            app.run(addr).expect("server");
        }
    }
}
