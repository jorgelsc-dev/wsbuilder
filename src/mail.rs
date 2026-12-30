//! Servidor SMTP y almacenamiento de buzones sin dependencias externas.
//!
//! El modulo cubre la recepcion local y el submission autenticado. No es un
//! relay abierto: solo acepta destinatarios de los dominios configurados y,
//! cuando se habilita `require_auth`, exige AUTH antes de `MAIL FROM`.
//!
//! Para correo de produccion siguen siendo necesarios IMAP/POP3, DKIM, SPF,
//! DMARC, antispam, reputacion de IP y una politica de copias de seguridad.

use std::collections::HashMap;
use std::fs::{self, File, OpenOptions};
use std::io::{self, Read, Write};
use std::net::{Shutdown, SocketAddr, TcpListener, TcpStream, ToSocketAddrs};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::thread::{self, JoinHandle};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use crate::crypto::{base64_decode, constant_time_eq, hex, hmac_sha256, uuid4};
use crate::tls::{self, TlsServerConfig, TlsStream};

const PASSWORD_ROUNDS: usize = 10_000;
const USER_FILE: &str = "users.tsv";

/// Error del almacenamiento y del servidor de correo.
#[derive(Debug)]
pub enum MailError {
    Io(io::Error),
    InvalidAddress(String),
    InvalidDomain(String),
    InvalidUser(String),
    AlreadyExists(String),
    NotFound(String),
    Protocol(String),
}

impl std::fmt::Display for MailError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            MailError::Io(e) => write!(f, "I/O error: {e}"),
            MailError::InvalidAddress(v) => write!(f, "invalid mail address: {v}"),
            MailError::InvalidDomain(v) => write!(f, "invalid mail domain: {v}"),
            MailError::InvalidUser(v) => write!(f, "invalid mail user: {v}"),
            MailError::AlreadyExists(v) => write!(f, "already exists: {v}"),
            MailError::NotFound(v) => write!(f, "not found: {v}"),
            MailError::Protocol(v) => write!(f, "mail protocol error: {v}"),
        }
    }
}

impl std::error::Error for MailError {}

impl From<io::Error> for MailError {
    fn from(value: io::Error) -> Self {
        MailError::Io(value)
    }
}

/// Direccion normalizada (`localpart@dominio`).
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct MailAddress {
    pub local: String,
    pub domain: String,
}

impl MailAddress {
    pub fn parse(value: &str) -> Result<MailAddress, MailError> {
        let value = value.trim();
        let (local, domain) = value
            .rsplit_once('@')
            .ok_or_else(|| MailError::InvalidAddress(value.into()))?;
        if local.is_empty() || local.len() > 64 || domain.is_empty() || domain.len() > 253 {
            return Err(MailError::InvalidAddress(value.into()));
        }
        if !local
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b".!#$%&'*+-/=?^_`{|}~".contains(&b))
            || local.starts_with('.')
            || local.ends_with('.')
            || local.contains("..")
        {
            return Err(MailError::InvalidAddress(value.into()));
        }
        let domain = domain.to_ascii_lowercase();
        validate_domain(&domain)?;
        Ok(MailAddress {
            local: local.to_string(),
            domain,
        })
    }

    pub fn as_string(&self) -> String {
        format!("{}@{}", self.local, self.domain)
    }
}

fn validate_domain(domain: &str) -> Result<(), MailError> {
    if domain.is_empty()
        || domain.len() > 253
        || domain.starts_with('.')
        || domain.ends_with('.')
        || domain.contains("..")
        || !domain.split('.').all(|label| {
            !label.is_empty()
                && label.len() <= 63
                && label.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'-')
                && !label.starts_with('-')
                && !label.ends_with('-')
        })
    {
        return Err(MailError::InvalidDomain(domain.into()));
    }
    Ok(())
}

#[derive(Clone)]
struct UserRecord {
    salt: Vec<u8>,
    verifier: [u8; 32],
}

/// Mensaje persistido en un buzón.
#[derive(Clone, Debug)]
pub struct StoredMessage {
    pub id: String,
    pub address: String,
    pub size: u64,
    pub path: PathBuf,
}

/// Almacenamiento persistente de usuarios y mensajes `.eml`.
#[derive(Clone)]
pub struct MailStore {
    root: Arc<PathBuf>,
    users: Arc<Mutex<HashMap<String, UserRecord>>>,
    delivery_lock: Arc<Mutex<()>>,
    sequence: Arc<AtomicU64>,
}

impl MailStore {
    /// Abre o crea un almacenamiento bajo `root`.
    pub fn open(root: impl AsRef<Path>) -> Result<MailStore, MailError> {
        let root = root.as_ref().to_path_buf();
        fs::create_dir_all(root.join("mailboxes"))?;
        let store = MailStore {
            root: Arc::new(root),
            users: Arc::new(Mutex::new(HashMap::new())),
            delivery_lock: Arc::new(Mutex::new(())),
            sequence: Arc::new(AtomicU64::new(0)),
        };
        store.load_users()?;
        Ok(store)
    }

    fn users_path(&self) -> PathBuf {
        self.root.join(USER_FILE)
    }

    fn load_users(&self) -> Result<(), MailError> {
        let path = self.users_path();
        let text = match fs::read_to_string(path) {
            Ok(v) => v,
            Err(e) if e.kind() == io::ErrorKind::NotFound => return Ok(()),
            Err(e) => return Err(e.into()),
        };
        let mut users = self.users.lock().unwrap_or_else(|p| p.into_inner());
        for line in text.lines() {
            let mut fields = line.split('\t');
            let address = fields.next().unwrap_or_default();
            let salt = decode_hex(fields.next().unwrap_or_default())
                .ok_or_else(|| MailError::Protocol("invalid user salt".into()))?;
            let verifier_vec = decode_hex(fields.next().unwrap_or_default())
                .ok_or_else(|| MailError::Protocol("invalid user verifier".into()))?;
            if fields.next().is_some() || verifier_vec.len() != 32 {
                return Err(MailError::Protocol("invalid users.tsv record".into()));
            }
            let parsed = MailAddress::parse(address)?;
            users.insert(
                parsed.as_string(),
                UserRecord {
                    salt,
                    verifier: verifier_vec.try_into().unwrap(),
                },
            );
        }
        Ok(())
    }

    /// Crea un usuario y guarda solo un verificador con sal, nunca la clave.
    pub fn add_user(&self, address: &str, password: &str) -> Result<(), MailError> {
        if password.is_empty() || password.len() > 1024 {
            return Err(MailError::InvalidUser("password length".into()));
        }
        let address = MailAddress::parse(address)?;
        let key = address.as_string();
        let salt = uuid4().into_bytes();
        let verifier = password_verifier(&salt, password.as_bytes());
        let mut users = self.users.lock().unwrap_or_else(|p| p.into_inner());
        if users.contains_key(&key) {
            return Err(MailError::AlreadyExists(key));
        }
        let mut file = OpenOptions::new().create(true).append(true).open(self.users_path())?;
        writeln!(file, "{}\t{}\t{}", key, hex(&salt), hex(&verifier))?;
        file.sync_data()?;
        users.insert(key, UserRecord { salt, verifier });
        Ok(())
    }

    pub fn has_user(&self, address: &str) -> bool {
        let Ok(address) = MailAddress::parse(address) else {
            return false;
        };
        self.users
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .contains_key(&address.as_string())
    }

    pub fn authenticate(&self, address: &str, password: &str) -> bool {
        let Ok(address) = MailAddress::parse(address) else {
            return false;
        };
        let key = address.as_string();
        let users = self.users.lock().unwrap_or_else(|p| p.into_inner());
        let Some(user) = users.get(&key) else { return false };
        let candidate = password_verifier(&user.salt, password.as_bytes());
        constant_time_eq(&candidate, &user.verifier)
    }

    /// Entrega una copia del mensaje a cada destinatario local.
    pub fn deliver(
        &self,
        sender: &str,
        recipients: &[MailAddress],
        body: &[u8],
    ) -> Result<Vec<StoredMessage>, MailError> {
        let _guard = self.delivery_lock.lock().unwrap_or_else(|p| p.into_inner());
        let received = format!(
            "Received: by {} with SMTP; {}\r\nX-Envelope-From: {}\r\nX-Envelope-To: {}\r\n\r\n",
            "wsbuilder",
            unix_millis(),
            sender,
            recipients
                .iter()
                .map(MailAddress::as_string)
                .collect::<Vec<_>>()
                .join(", ")
        );
        let mut stored = Vec::with_capacity(recipients.len());
        for recipient in recipients {
            let dir = self
                .root
                .join("mailboxes")
                .join(&recipient.domain)
                .join(&recipient.local);
            fs::create_dir_all(&dir)?;
            let id = format!("{}-{}", unix_millis(), self.sequence.fetch_add(1, Ordering::Relaxed));
            let path = dir.join(format!("{id}.eml"));
            let temp = dir.join(format!(".{id}.tmp"));
            let mut file = File::create(&temp)?;
            file.write_all(received.as_bytes())?;
            file.write_all(body)?;
            file.sync_all()?;
            fs::rename(&temp, &path)?;
            stored.push(StoredMessage {
                id,
                address: recipient.as_string(),
                size: fs::metadata(&path)?.len(),
                path,
            });
        }
        Ok(stored)
    }

    pub fn list(&self, address: &str) -> Result<Vec<StoredMessage>, MailError> {
        let address = MailAddress::parse(address)?;
        if !self.has_user(&address.as_string()) {
            return Err(MailError::NotFound(address.as_string()));
        }
        let dir = self.root.join("mailboxes").join(&address.domain).join(&address.local);
        fs::create_dir_all(&dir)?;
        let mut result = Vec::new();
        for entry in fs::read_dir(dir)? {
            let entry = entry?;
            let path = entry.path();
            if path.extension().and_then(|v| v.to_str()) != Some("eml") {
                continue;
            }
            let id = path
                .file_stem()
                .and_then(|v| v.to_str())
                .unwrap_or_default()
                .to_string();
            result.push(StoredMessage {
                id,
                address: address.as_string(),
                size: entry.metadata()?.len(),
                path,
            });
        }
        result.sort_by(|a, b| a.id.cmp(&b.id));
        Ok(result)
    }

    pub fn read(&self, message: &StoredMessage) -> Result<Vec<u8>, MailError> {
        Ok(fs::read(&message.path)?)
    }
}

fn password_verifier(salt: &[u8], password: &[u8]) -> [u8; 32] {
    let mut value = hmac_sha256(salt, password);
    for _ in 1..PASSWORD_ROUNDS {
        value = hmac_sha256(salt, &value);
    }
    value
}

fn decode_hex(value: &str) -> Option<Vec<u8>> {
    if value.len() % 2 != 0 {
        return None;
    }
    let mut out = Vec::with_capacity(value.len() / 2);
    let bytes = value.as_bytes();
    for pair in bytes.chunks_exact(2) {
        let high = (pair[0] as char).to_digit(16)?;
        let low = (pair[1] as char).to_digit(16)?;
        out.push((high * 16 + low) as u8);
    }
    Some(out)
}

fn unix_millis() -> u128 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_millis()
}

/// Configuracion del servidor SMTP.
#[derive(Clone)]
pub struct MailServerConfig {
    pub hostname: String,
    pub domain: String,
    pub max_message_bytes: usize,
    pub max_line_bytes: usize,
    pub max_recipients: usize,
    pub max_connections: usize,
    pub read_timeout: Duration,
    /// Exige AUTH para enviar. Recomendado para submission; desactivado para inbound.
    pub require_auth: bool,
    /// Nunca actives esto en Internet sin una red de confianza.
    pub allow_insecure_auth: bool,
    /// Certificado para STARTTLS y SMTPS.
    pub tls: Option<Arc<TlsServerConfig>>,
    /// Si es true, el servidor habla TLS inmediatamente (puerto 465).
    pub implicit_tls: bool,
}

impl MailServerConfig {
    pub fn new(hostname: &str, domain: &str) -> Result<MailServerConfig, MailError> {
        validate_domain(domain)?;
        Ok(MailServerConfig {
            hostname: hostname.to_string(),
            domain: domain.to_ascii_lowercase(),
            max_message_bytes: 25 * 1024 * 1024,
            max_line_bytes: 16 * 1024,
            max_recipients: 100,
            max_connections: 512,
            read_timeout: Duration::from_secs(300),
            require_auth: false,
            allow_insecure_auth: false,
            tls: None,
            implicit_tls: false,
        })
    }
}

/// Servidor SMTP local y submission.
pub struct MailServer {
    store: MailStore,
    config: MailServerConfig,
    listener: TcpListener,
    addr: SocketAddr,
    stop: Arc<AtomicBool>,
    active: Arc<AtomicUsize>,
    thread: Mutex<Option<JoinHandle<()>>>,
}

impl MailServer {
    pub fn bind(store: MailStore, addr: impl ToSocketAddrs, config: MailServerConfig) -> Result<MailServer, MailError> {
        if config.implicit_tls && config.tls.is_none() {
            return Err(MailError::Protocol("implicit TLS requires a certificate".into()));
        }
        let listener = TcpListener::bind(addr)?;
        listener.set_nonblocking(true)?;
        let local_addr = listener.local_addr()?;
        Ok(MailServer {
            store,
            config,
            listener,
            addr: local_addr,
            stop: Arc::new(AtomicBool::new(false)),
            active: Arc::new(AtomicUsize::new(0)),
            thread: Mutex::new(None),
        })
    }

    pub fn local_addr(&self) -> SocketAddr {
        self.addr
    }

    pub fn start(&self) -> Result<(), MailError> {
        let mut slot = self.thread.lock().unwrap_or_else(|p| p.into_inner());
        if slot.as_ref().is_some_and(|t| !t.is_finished()) {
            return Ok(());
        }
        self.stop.store(false, Ordering::SeqCst);
        let listener = self.listener.try_clone()?;
        let store = self.store.clone();
        let config = self.config.clone();
        let stop = Arc::clone(&self.stop);
        let active = Arc::clone(&self.active);
        *slot = Some(thread::Builder::new().name("wsbuilder-smtp".into()).spawn(move || {
            accept_loop(listener, store, config, stop, active);
        })?);
        Ok(())
    }

    pub fn stop(&self) {
        if !self.stop.swap(true, Ordering::SeqCst) {
            let _ = TcpStream::connect_timeout(&self.addr, Duration::from_millis(200));
        }
        if let Some(handle) = self.thread.lock().unwrap_or_else(|p| p.into_inner()).take() {
            let _ = handle.join();
        }
    }
}

impl Drop for MailServer {
    fn drop(&mut self) {
        self.stop();
    }
}

fn accept_loop(
    listener: TcpListener,
    store: MailStore,
    config: MailServerConfig,
    stop: Arc<AtomicBool>,
    active: Arc<AtomicUsize>,
) {
    while !stop.load(Ordering::SeqCst) {
        match listener.accept() {
            Ok((stream, peer)) => {
                if active.load(Ordering::Acquire) >= config.max_connections {
                    let mut stream = stream;
                    let _ = stream.write_all(b"421 4.3.2 Too many connections\r\n");
                    let _ = stream.shutdown(Shutdown::Both);
                    continue;
                }
                active.fetch_add(1, Ordering::AcqRel);
                let store = store.clone();
                let config = config.clone();
                let active = Arc::clone(&active);
                thread::spawn(move || {
                    let _ = serve_smtp(stream, peer, store, config);
                    active.fetch_sub(1, Ordering::AcqRel);
                });
            }
            Err(e) if e.kind() == io::ErrorKind::WouldBlock => thread::sleep(Duration::from_millis(20)),
            Err(_) => thread::sleep(Duration::from_millis(50)),
        }
    }
}

enum MailConn {
    Tcp(TcpStream),
    Tls(TlsStream),
}

impl Read for MailConn {
    fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        match self {
            MailConn::Tcp(v) => v.read(buf),
            MailConn::Tls(v) => v.read(buf),
        }
    }
}
impl Write for MailConn {
    fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
        match self {
            MailConn::Tcp(v) => v.write(buf),
            MailConn::Tls(v) => v.write(buf),
        }
    }
    fn flush(&mut self) -> io::Result<()> {
        match self {
            MailConn::Tcp(v) => v.flush(),
            MailConn::Tls(v) => v.flush(),
        }
    }
}

fn serve_smtp(
    stream: TcpStream,
    peer: SocketAddr,
    store: MailStore,
    config: MailServerConfig,
) -> Result<(), MailError> {
    stream.set_read_timeout(Some(config.read_timeout))?;
    stream.set_write_timeout(Some(Duration::from_secs(30)))?;
    let mut conn = if config.implicit_tls {
        MailConn::Tls(tls::accept(stream, config.tls.clone().unwrap()).map_err(|e| MailError::Protocol(e.to_string()))?)
    } else {
        MailConn::Tcp(stream)
    };
    write_reply(&mut conn, &format!("220 {} ESMTP wsbuilder", config.hostname))?;
    let mut greeted = false;
    let mut authenticated = false;
    let mut mail_from = None::<String>;
    let mut recipients = Vec::<MailAddress>::new();
    loop {
        let line = read_line(&mut conn, config.max_line_bytes)?;
        if line.is_empty() {
            break;
        }
        let text = String::from_utf8_lossy(&line).trim().to_string();
        let (command, argument) = text.split_once(' ').unwrap_or((&text, ""));
        match command.to_ascii_uppercase().as_str() {
            "EHLO" => {
                greeted = true;
                write_capabilities(&mut conn, &config)?;
            }
            "HELO" => {
                greeted = true;
                write_reply(&mut conn, &format!("250 {}", config.hostname))?;
            }
            "NOOP" => write_reply(&mut conn, "250 2.0.0 OK")?,
            "QUIT" => {
                write_reply(&mut conn, "221 2.0.0 Bye")?;
                break;
            }
            "RSET" => {
                mail_from = None;
                recipients.clear();
                write_reply(&mut conn, "250 2.0.0 Reset")?;
            }
            "STARTTLS" => {
                if !greeted {
                    write_reply(&mut conn, "503 5.5.1 Send EHLO first")?;
                    continue;
                }
                let Some(tls_config) = config.tls.clone() else {
                    write_reply(&mut conn, "454 4.7.0 TLS not available")?;
                    continue;
                };
                if matches!(conn, MailConn::Tls(_)) {
                    write_reply(&mut conn, "503 5.5.1 Already using TLS")?;
                    continue;
                }
                write_reply(&mut conn, "220 2.0.0 Ready to start TLS")?;
                let tcp = match conn {
                    MailConn::Tcp(stream) => stream,
                    MailConn::Tls(_) => unreachable!(),
                };
                conn = MailConn::Tls(tls::accept(tcp, tls_config).map_err(|e| MailError::Protocol(e.to_string()))?);
                greeted = false;
                authenticated = false;
                mail_from = None;
                recipients.clear();
            }
            "AUTH" => {
                if !matches!(conn, MailConn::Tls(_)) && !config.allow_insecure_auth {
                    write_reply(
                        &mut conn,
                        "538 5.7.11 Encryption required for requested authentication mechanism",
                    )?;
                    continue;
                }
                let Some(user) = authenticate(&mut conn, argument, &store, &config.domain)? else {
                    write_reply(&mut conn, "535 5.7.8 Authentication credentials invalid")?;
                    continue;
                };
                authenticated = true;
                write_reply(&mut conn, &format!("235 2.7.0 Authentication successful ({user})"))?;
            }
            "MAIL" => {
                if !greeted {
                    write_reply(&mut conn, "503 5.5.1 Send EHLO first")?;
                    continue;
                }
                if config.require_auth && !authenticated {
                    write_reply(&mut conn, "530 5.7.0 Authentication required")?;
                    continue;
                }
                let Some(sender) = parse_path(argument, "FROM:") else {
                    write_reply(&mut conn, "501 5.5.4 Invalid MAIL FROM")?;
                    continue;
                };
                if !sender.is_empty() && MailAddress::parse(&sender).is_err() {
                    write_reply(&mut conn, "501 5.1.7 Invalid sender address")?;
                    continue;
                }
                mail_from = Some(sender);
                recipients.clear();
                write_reply(&mut conn, "250 2.1.0 Sender OK")?;
            }
            "RCPT" => {
                if mail_from.is_none() {
                    write_reply(&mut conn, "503 5.5.1 Need MAIL FROM first")?;
                    continue;
                }
                if recipients.len() >= config.max_recipients {
                    write_reply(&mut conn, "452 4.5.3 Too many recipients")?;
                    continue;
                }
                let Some(address) = parse_path(argument, "TO:").and_then(|v| MailAddress::parse(&v).ok()) else {
                    write_reply(&mut conn, "501 5.1.3 Invalid recipient")?;
                    continue;
                };
                if address.domain != config.domain {
                    write_reply(&mut conn, "550 5.1.1 Relaying denied")?;
                    continue;
                }
                if !store.has_user(&address.as_string()) {
                    write_reply(&mut conn, "550 5.1.1 User unknown")?;
                    continue;
                }
                recipients.push(address);
                write_reply(&mut conn, "250 2.1.5 Recipient OK")?;
            }
            "DATA" => {
                if mail_from.is_none() || recipients.is_empty() {
                    write_reply(&mut conn, "503 5.5.1 Need MAIL FROM and RCPT TO")?;
                    continue;
                }
                write_reply(&mut conn, "354 End data with <CR><LF>.<CR><LF>")?;
                let data = read_message(&mut conn, config.max_message_bytes, config.max_line_bytes)?;
                if data.is_none() {
                    write_reply(&mut conn, "552 5.3.4 Message too large")?;
                    continue;
                }
                store.deliver(mail_from.as_deref().unwrap_or("<>"), &recipients, &data.unwrap())?;
                write_reply(&mut conn, "250 2.0.0 Message accepted for delivery")?;
                mail_from = None;
                recipients.clear();
            }
            "HELP" => write_reply(
                &mut conn,
                "214-Commands: EHLO HELO STARTTLS AUTH MAIL RCPT DATA RSET NOOP QUIT\r\n214 2.0.0 End",
            )?,
            _ => write_reply(&mut conn, "502 5.5.1 Command not implemented")?,
        }
    }
    let _ = conn.flush();
    let _ = peer;
    Ok(())
}

fn write_reply(conn: &mut MailConn, text: &str) -> Result<(), MailError> {
    if text.ends_with("\r\n") {
        conn.write_all(text.as_bytes())?;
    } else {
        conn.write_all(format!("{text}\r\n").as_bytes())?;
    }
    conn.flush()?;
    Ok(())
}

fn write_capabilities(conn: &mut MailConn, config: &MailServerConfig) -> Result<(), MailError> {
    let mut caps = vec![
        format!("250-{}", config.hostname),
        format!("250-SIZE {}", config.max_message_bytes),
        "250-8BITMIME".into(),
        "250-PIPELINING".into(),
    ];
    if config.tls.is_some() && matches!(conn, MailConn::Tcp(_)) {
        caps.push("250-STARTTLS".into());
    }
    if config.allow_insecure_auth || matches!(conn, MailConn::Tls(_)) {
        caps.push("250-AUTH PLAIN LOGIN".into());
    }
    caps.push("250 HELP".into());
    write_reply(conn, &caps.join("\r\n"))
}

fn parse_path(argument: &str, prefix: &str) -> Option<String> {
    let rest = argument.trim();
    if rest.len() < prefix.len() || !rest[..prefix.len()].eq_ignore_ascii_case(prefix) {
        return None;
    }
    let value = rest[prefix.len()..].trim();
    let end = value.find('>').map(|i| i + 1).unwrap_or(value.len());
    let value = value[..end].trim();
    if value.starts_with('<') && value.ends_with('>') {
        Some(value[1..value.len() - 1].to_string())
    } else {
        None
    }
}

fn authenticate(
    conn: &mut MailConn,
    argument: &str,
    store: &MailStore,
    domain: &str,
) -> Result<Option<String>, MailError> {
    let mut parts = argument.split_whitespace();
    let mechanism = parts.next().unwrap_or_default().to_ascii_uppercase();
    let initial = parts.next().map(str::to_string);
    let (user, password) = match mechanism.as_str() {
        "PLAIN" => {
            let response = match initial {
                Some(v) => v,
                None => {
                    write_reply(conn, "334 ")?;
                    String::from_utf8_lossy(&read_line(conn, 16 * 1024)?).trim().into()
                }
            };
            let Some(decoded) = base64_decode(&response) else {
                return Ok(None);
            };
            let fields: Vec<_> = decoded.split(|b| *b == 0).collect();
            if fields.len() != 3 {
                return Ok(None);
            }
            (
                String::from_utf8_lossy(fields[1]).to_string(),
                String::from_utf8_lossy(fields[2]).to_string(),
            )
        }
        "LOGIN" => {
            let user = match initial {
                Some(v) => v,
                None => {
                    write_reply(conn, "334 VXNlcm5hbWU6")?;
                    String::from_utf8_lossy(&read_line(conn, 16 * 1024)?).trim().into()
                }
            };
            write_reply(conn, "334 UGFzc3dvcmQ6")?;
            let password = String::from_utf8_lossy(&read_line(conn, 16 * 1024)?).trim().to_string();
            (user, password)
        }
        _ => {
            write_reply(conn, "504 5.5.4 Unrecognized authentication type")?;
            return Ok(None);
        }
    };
    let address = if user.contains('@') {
        user
    } else {
        format!("{user}@{domain}")
    };
    Ok(store.authenticate(&address, &password).then_some(address))
}

fn read_line(conn: &mut MailConn, max: usize) -> Result<Vec<u8>, MailError> {
    let mut line = Vec::new();
    let mut byte = [0u8; 1];
    while line.len() < max {
        let n = conn.read(&mut byte)?;
        if n == 0 {
            return Ok(Vec::new());
        }
        line.push(byte[0]);
        if byte[0] == b'\n' {
            return Ok(line);
        }
    }
    Err(MailError::Protocol("line too long".into()))
}

fn read_message(conn: &mut MailConn, max: usize, line_max: usize) -> Result<Option<Vec<u8>>, MailError> {
    let mut body = Vec::new();
    loop {
        let mut line = read_line(conn, line_max)?;
        if line.is_empty() {
            return Ok(None);
        }
        while line.ends_with(b"\n") {
            line.pop();
            if line.ends_with(b"\r") {
                line.pop();
                break;
            }
        }
        if line == b"." {
            return Ok(Some(body));
        }
        if line.starts_with(b".") {
            line.remove(0);
        }
        body.extend_from_slice(&line);
        body.extend_from_slice(b"\r\n");
        if body.len() > max {
            // Consume DATA hasta el terminador para que la conexion no quede
            // desincronizada antes de responder 552.
            loop {
                let mut discarded = read_line(conn, line_max)?;
                if discarded.is_empty() {
                    return Ok(None);
                }
                while discarded.ends_with(b"\n") {
                    discarded.pop();
                    if discarded.ends_with(b"\r") {
                        discarded.pop();
                        break;
                    }
                }
                if discarded == b"." {
                    break;
                }
            }
            return Ok(None);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_and_normalizes_addresses() {
        let address = MailAddress::parse("User@Example.COM").unwrap();
        assert_eq!(address.as_string(), "User@example.com");
        assert!(MailAddress::parse("bad..user@example.com").is_err());
        assert!(MailAddress::parse("user@example..com").is_err());
    }

    #[test]
    fn persists_users_and_messages() {
        let root = std::env::temp_dir().join(format!("wsbuilder-mail-{}", unix_millis()));
        let store = MailStore::open(&root).unwrap();
        let password = format!("pw-{}", root.display());
        store.add_user("alice@example.com", &password).unwrap();
        assert!(store.authenticate("alice@example.com", &password));
        assert!(!store.authenticate("alice@example.com", &format!("{password}-wrong")));
        let recipient = MailAddress::parse("alice@example.com").unwrap();
        let saved = store
            .deliver("bob@example.net", &[recipient], b"Subject: test\r\n\r\nhello\r\n")
            .unwrap();
        assert_eq!(saved.len(), 1);
        assert!(String::from_utf8(store.read(&saved[0]).unwrap())
            .unwrap()
            .contains("hello"));
        let _ = fs::remove_dir_all(root);
    }
}
