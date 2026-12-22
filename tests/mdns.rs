//! mDNS sobre multicast real: dos responders en el mismo host comparten
//! 224.0.0.251:5353 (SO_REUSEPORT), publican, detectan conflictos, se
//! resuelven, se descubren y se despiden.

use std::time::{Duration, Instant};

use wsbuilder::mdns::{discover_mdns_services, LocalMDNSServer, MdnsError, ServiceOptions};

const TYPE: &str = "_wsbtest._tcp.local.";

#[test]
fn mdns_publish_resolve_discover_and_goodbye() {
    let publisher = LocalMDNSServer::new();
    let options = ServiceOptions::new()
        .service_type(TYPE)
        .hostname("wsb-test-host")
        .property("path", "/api")
        .flag("secure");
    let started = Instant::now();
    let svc = publisher
        .register_service("Mi API", 8080, &["192.0.2.10", "fd00::10"], &options)
        .unwrap();
    assert!(started.elapsed() >= Duration::from_millis(700), "probing takes ~750 ms");
    assert_eq!(svc.name, "Mi API._wsbtest._tcp.local.");
    assert_eq!(svc.hostname, "wsb-test-host.local.");
    assert_eq!(publisher.services().len(), 1);

    // Duplicado local (sin distinguir mayusculas): ValueError.
    let dup = publisher.register_service("mi api", 8081, &["192.0.2.10"], &options);
    assert!(matches!(dup, Err(MdnsError::Invalid(m)) if m.starts_with("service already registered")));

    // Otro responder en el host resuelve el servicio por la red.
    let client = LocalMDNSServer::new();
    let found = client.resolve_service("Mi API", TYPE, 3.0).unwrap().expect("resolved");
    assert_eq!(found.port, 8080);
    assert_eq!(found.hostname, "wsb-test-host.local.");
    assert_eq!(found.addresses, vec!["192.0.2.10", "fd00::10"]);
    assert_eq!(found.property(b"path"), Some(Some(&b"/api"[..])));
    assert_eq!(found.property(b"secure"), Some(None));
    assert!(client.resolve_service("Nadie", TYPE, 0.3).unwrap().is_none());

    // Conflicto: el segundo responder no puede usar el mismo nombre...
    let rival = client.register_service("Mi API", 9000, &["192.0.2.11"], &options.clone().hostname("rival"));
    assert_eq!(
        rival,
        Err(MdnsError::NonUniqueName("Mi API._wsbtest._tcp.local.".into()))
    );
    assert!(client.services().is_empty());
    // ...salvo que acepte renombrarse.
    let renamed = client
        .register_service(
            "Mi API",
            9000,
            &["192.0.2.11"],
            &options.clone().hostname("rival").allow_name_change(true),
        )
        .unwrap();
    assert_eq!(renamed.name, "Mi API-2._wsbtest._tcp.local.");

    // Descubrimiento con un tercer socket temporal.
    let all = discover_mdns_services(TYPE, 1.5, None, "v4").unwrap();
    let names: Vec<&str> = all.iter().map(|s| s.name.as_str()).collect();
    assert_eq!(
        names,
        vec!["Mi API-2._wsbtest._tcp.local.", "Mi API._wsbtest._tcp.local."]
    );
    assert_eq!(all[0].port, 9000);

    // Despedida: tras retirar, ya no se descubre.
    assert!(client.unregister(&renamed).unwrap());
    assert!(!client.unregister(&renamed).unwrap());
    publisher.close();
    assert!(!publisher.is_started());
    let after = discover_mdns_services(TYPE, 1.0, None, "v4").unwrap();
    assert!(after.is_empty(), "{after:?}");

    // close() permite volver a arrancar.
    publisher.start().unwrap();
    assert!(publisher.is_started());
    publisher.close();
    client.close();
}
