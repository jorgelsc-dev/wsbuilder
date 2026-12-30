use std::io::{BufRead, BufReader, Write};
use std::net::TcpStream;
use std::time::{SystemTime, UNIX_EPOCH};

use wsbuilder::crypto::base64_encode;
use wsbuilder::{MailServer, MailServerConfig, MailStore};

fn temp_root() -> std::path::PathBuf {
    let n = SystemTime::now().duration_since(UNIX_EPOCH).unwrap().as_nanos();
    std::env::temp_dir().join(format!("wsbuilder-mail-test-{n}"))
}

fn line(reader: &mut BufReader<TcpStream>) -> String {
    let mut value = String::new();
    reader.read_line(&mut value).unwrap();
    value
}

#[test]
fn smtp_auth_and_delivery_are_end_to_end() {
    let root = temp_root();
    let store = MailStore::open(&root).unwrap();
    let password = format!("pw-{}", root.display());
    store.add_user("alice@example.test", &password).unwrap();
    let mut config = MailServerConfig::new("mail.example.test", "example.test").unwrap();
    config.require_auth = true;
    // Solo para esta prueba de loopback. En Internet se debe usar TLS.
    config.allow_insecure_auth = true;
    let server = MailServer::bind(store.clone(), "127.0.0.1:0", config).unwrap();
    let address = server.local_addr();
    server.start().unwrap();

    let mut stream = TcpStream::connect(address).unwrap();
    let mut reader = BufReader::new(stream.try_clone().unwrap());
    let mut send = |value: &str| {
        stream.write_all(value.as_bytes()).unwrap();
        stream.flush().unwrap();
    };
    assert!(line(&mut reader).starts_with("220 "));
    send("EHLO client.example\r\n");
    let mut capabilities = String::new();
    loop {
        let value = line(&mut reader);
        capabilities.push_str(&value);
        if value.starts_with("250 ") {
            break;
        }
    }
    assert!(capabilities.contains("AUTH PLAIN LOGIN"));

    let auth = base64_encode(format!("\0alice@example.test\0{password}").as_bytes());
    send(&format!("AUTH PLAIN {auth}\r\n"));
    assert!(line(&mut reader).starts_with("235 "));
    send("MAIL FROM:<sender@remote.test>\r\n");
    assert!(line(&mut reader).starts_with("250 "));
    send("RCPT TO:<alice@example.test>\r\n");
    assert!(line(&mut reader).starts_with("250 "));
    send("DATA\r\n");
    assert!(line(&mut reader).starts_with("354 "));
    send("Subject: integration\r\n\r\nhello\r\n.\r\n");
    assert!(line(&mut reader).starts_with("250 "));
    send("QUIT\r\n");
    assert!(line(&mut reader).starts_with("221 "));

    let messages = store.list("alice@example.test").unwrap();
    assert_eq!(messages.len(), 1);
    assert!(String::from_utf8(store.read(&messages[0]).unwrap())
        .unwrap()
        .contains("Subject: integration"));
    server.stop();
    let _ = std::fs::remove_dir_all(root);
}

#[test]
fn smtp_rejects_open_relay_and_unknown_users() {
    let root = temp_root();
    let store = MailStore::open(&root).unwrap();
    let password = format!("pw-{}", root.display());
    store.add_user("alice@example.test", &password).unwrap();
    let config = MailServerConfig::new("mail.example.test", "example.test").unwrap();
    let server = MailServer::bind(store, "127.0.0.1:0", config).unwrap();
    let address = server.local_addr();
    server.start().unwrap();
    let stream = TcpStream::connect(address).unwrap();
    let mut reader = BufReader::new(stream.try_clone().unwrap());
    let mut stream = stream;
    assert!(line(&mut reader).starts_with("220 "));
    stream
        .write_all(b"EHLO client\r\nMAIL FROM:<a@example.test>\r\nRCPT TO:<nobody@example.test>\r\n")
        .unwrap();
    stream.flush().unwrap();
    assert!(line(&mut reader).starts_with("250-"));
    while !line(&mut reader).starts_with("250 ") {}
    assert!(line(&mut reader).starts_with("250 "));
    assert!(line(&mut reader).starts_with("550 "));
    server.stop();
    let _ = std::fs::remove_dir_all(root);
}
