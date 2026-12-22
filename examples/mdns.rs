//! mDNS / DNS-SD de ejemplo.
//!
//! ```text
//! cargo run --example mdns -- publish "Mi API" 8080 192.168.1.20 [tipo]
//! cargo run --example mdns -- discover [_http._tcp] [segundos]
//! cargo run --example mdns -- resolve "Mi API" [_http._tcp]
//! ```

use wsbuilder::mdns::{discover_mdns_services, LocalMDNSServer, ServiceOptions, DEFAULT_SERVICE_TYPE};

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let arg = |i: usize, default: &str| args.get(i).cloned().unwrap_or_else(|| default.to_string());
    match arg(0, "discover").as_str() {
        "publish" => {
            let server = LocalMDNSServer::new();
            let options = ServiceOptions::new()
                .service_type(&arg(4, DEFAULT_SERVICE_TYPE))
                .property("runtime", "rust")
                .allow_name_change(true);
            let port: u32 = arg(2, "8080").parse().expect("port");
            let addr = arg(3, "127.0.0.1");
            let svc = server
                .register_service(&arg(1, "wsbuilder"), port, &[addr.as_str()], &options)
                .expect("register");
            println!("publicado: {}", svc.to_json().dump());
            loop {
                std::thread::park();
            }
        }
        "discover" => {
            let seconds: f64 = arg(2, "3").parse().expect("seconds");
            for svc in discover_mdns_services(&arg(1, DEFAULT_SERVICE_TYPE), seconds, None, "v4").expect("discover") {
                println!("{}", svc.to_json().dump());
            }
        }
        "resolve" => {
            let server = LocalMDNSServer::new();
            match server.resolve_service(&arg(1, "wsbuilder"), &arg(2, DEFAULT_SERVICE_TYPE), 3.0) {
                Ok(Some(svc)) => println!("{}", svc.to_json().dump()),
                Ok(None) => println!("sin respuesta"),
                Err(e) => println!("error: {e}"),
            }
        }
        other => eprintln!("subcomando desconocido: {other}"),
    }
}
