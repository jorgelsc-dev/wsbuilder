//! TLS 1.3 (RFC 8446) escrito a mano: servidor y cliente, sin OpenSSL.
//!
//! Alcance deliberadamente estrecho:
//!
//! - solo TLS 1.3 (sin 1.2 ni negociacion a la baja);
//! - suites AEAD: TLS_AES_128_GCM_SHA256, TLS_CHACHA20_POLY1305_SHA256 y
//!   TLS_AES_256_GCM_SHA384;
//! - grupos X25519, secp256r1 y secp384r1, con HelloRetryRequest cuando el
//!   cliente no adelanta una clave de un grupo comun;
//! - firmas ECDSA, Ed25519 y RSA-PSS; certificados de cliente (mTLS);
//! - ALPN (`h2`, `http/1.1`) y SNI;
//! - sin reanudacion ni 0-RTT: nada que robar en un ticket.
//!
//! El handshake ([`ServerHandshake`], [`ClientHandshake`]) trabaja con
//! mensajes y secretos, no con sockets, para que QUIC pueda reutilizarlo;
//! [`accept`] y [`connect`] lo conducen sobre TCP con la capa de registros.

use std::io::{self, Read, Write};
use std::net::{Shutdown, SocketAddr, TcpStream};
use std::sync::{Arc, Mutex, MutexGuard};
use std::time::Duration;

use crate::aead::{aes_is_hardware_accelerated, Aead, AeadAlg};
use crate::ec::{self, Curve, EcPrivateKey};
use crate::hash::{self, HashAlg};
use crate::mlkem::{MlKem, ML_KEM_1024, ML_KEM_768};
use crate::x509::{Certificate, CertificateTrust, PrivateKey, PublicKey, SignatureAlgorithm, X509Error};

// --------------------------------------------------------------- constantes

pub const CONTENT_CHANGE_CIPHER_SPEC: u8 = 20;
pub const CONTENT_ALERT: u8 = 21;
pub const CONTENT_HANDSHAKE: u8 = 22;
pub const CONTENT_APPLICATION_DATA: u8 = 23;

pub const CLIENT_HELLO: u8 = 1;
pub const SERVER_HELLO: u8 = 2;
pub const NEW_SESSION_TICKET: u8 = 4;
pub const END_OF_EARLY_DATA: u8 = 5;
pub const ENCRYPTED_EXTENSIONS: u8 = 8;
pub const CERTIFICATE: u8 = 11;
pub const CERTIFICATE_REQUEST: u8 = 13;
pub const CERTIFICATE_VERIFY: u8 = 15;
pub const FINISHED: u8 = 20;
pub const KEY_UPDATE: u8 = 24;
pub const MESSAGE_HASH: u8 = 254;

pub const EXT_SERVER_NAME: u16 = 0x0000;
pub const EXT_SUPPORTED_GROUPS: u16 = 0x000a;
pub const EXT_SIGNATURE_ALGORITHMS: u16 = 0x000d;
pub const EXT_ALPN: u16 = 0x0010;
pub const EXT_PRE_SHARED_KEY: u16 = 0x0029;
pub const EXT_EARLY_DATA: u16 = 0x002a;
pub const EXT_SUPPORTED_VERSIONS: u16 = 0x002b;
pub const EXT_COOKIE: u16 = 0x002c;
pub const EXT_PSK_MODES: u16 = 0x002d;
pub const EXT_SIGNATURE_ALGORITHMS_CERT: u16 = 0x0032;
pub const EXT_KEY_SHARE: u16 = 0x0033;
pub const EXT_QUIC_TRANSPORT_PARAMETERS: u16 = 0x0039;

pub const TLS13: u16 = 0x0304;
pub const LEGACY_VERSION: u16 = 0x0303;
pub const MAX_PLAINTEXT: usize = 16384;
const MAX_CIPHERTEXT: usize = MAX_PLAINTEXT + 256;
/// Un mensaje de handshake (cadena de certificados incluida) nunca necesita mas.
const MAX_HANDSHAKE_MESSAGE: usize = 256 * 1024;

/// `random` de un HelloRetryRequest: SHA-256("HelloRetryRequest").
pub const HRR_RANDOM: [u8; 32] = [
    0xcf, 0x21, 0xad, 0x74, 0xe5, 0x9a, 0x61, 0x11, 0xbe, 0x1d, 0x8c, 0x02, 0x1e, 0x65, 0xb8, 0x91, 0xc2, 0xa2, 0x11,
    0x16, 0x7a, 0xbb, 0x8c, 0x5e, 0x07, 0x9e, 0x09, 0xe2, 0xc8, 0xa8, 0x33, 0x9c,
];

pub const ALERT_CLOSE_NOTIFY: u8 = 0;
pub const ALERT_UNEXPECTED_MESSAGE: u8 = 10;
pub const ALERT_BAD_RECORD_MAC: u8 = 20;
pub const ALERT_RECORD_OVERFLOW: u8 = 22;
pub const ALERT_HANDSHAKE_FAILURE: u8 = 40;
pub const ALERT_BAD_CERTIFICATE: u8 = 42;
pub const ALERT_CERTIFICATE_EXPIRED: u8 = 45;
pub const ALERT_CERTIFICATE_UNKNOWN: u8 = 46;
pub const ALERT_ILLEGAL_PARAMETER: u8 = 47;
pub const ALERT_UNKNOWN_CA: u8 = 48;
pub const ALERT_DECODE_ERROR: u8 = 50;
pub const ALERT_DECRYPT_ERROR: u8 = 51;
pub const ALERT_PROTOCOL_VERSION: u8 = 70;
pub const ALERT_INTERNAL_ERROR: u8 = 80;
pub const ALERT_MISSING_EXTENSION: u8 = 109;
pub const ALERT_CERTIFICATE_REQUIRED: u8 = 116;
pub const ALERT_NO_APPLICATION_PROTOCOL: u8 = 120;

// ------------------------------------------------------------------ errores

/// Fallo de TLS: una alerta (propia o del par) o un error de E/S.
#[derive(Debug)]
pub enum TlsError {
    /// Alerta que enviamos al par.
    Alert {
        alert: u8,
        message: String,
    },
    /// Alerta fatal recibida del par.
    PeerAlert(u8),
    Io(io::Error),
}

impl TlsError {
    pub fn alert(alert: u8, message: impl Into<String>) -> TlsError {
        TlsError::Alert {
            alert,
            message: message.into(),
        }
    }
}

impl std::fmt::Display for TlsError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            TlsError::Alert { alert, message } => write!(f, "{message} (alert {})", alert_name(*alert)),
            TlsError::PeerAlert(a) => write!(f, "peer sent alert {}", alert_name(*a)),
            TlsError::Io(e) => write!(f, "{e}"),
        }
    }
}

impl std::error::Error for TlsError {}

impl From<io::Error> for TlsError {
    fn from(e: io::Error) -> Self {
        TlsError::Io(e)
    }
}

impl From<TlsError> for io::Error {
    fn from(e: TlsError) -> Self {
        match e {
            TlsError::Io(e) => e,
            other => io::Error::new(io::ErrorKind::InvalidData, other.to_string()),
        }
    }
}

pub fn alert_name(a: u8) -> &'static str {
    match a {
        ALERT_CLOSE_NOTIFY => "close_notify",
        ALERT_UNEXPECTED_MESSAGE => "unexpected_message",
        ALERT_BAD_RECORD_MAC => "bad_record_mac",
        ALERT_RECORD_OVERFLOW => "record_overflow",
        ALERT_HANDSHAKE_FAILURE => "handshake_failure",
        ALERT_BAD_CERTIFICATE => "bad_certificate",
        ALERT_CERTIFICATE_EXPIRED => "certificate_expired",
        ALERT_CERTIFICATE_UNKNOWN => "certificate_unknown",
        ALERT_ILLEGAL_PARAMETER => "illegal_parameter",
        ALERT_UNKNOWN_CA => "unknown_ca",
        ALERT_DECODE_ERROR => "decode_error",
        ALERT_DECRYPT_ERROR => "decrypt_error",
        ALERT_PROTOCOL_VERSION => "protocol_version",
        ALERT_INTERNAL_ERROR => "internal_error",
        ALERT_MISSING_EXTENSION => "missing_extension",
        ALERT_CERTIFICATE_REQUIRED => "certificate_required",
        ALERT_NO_APPLICATION_PROTOCOL => "no_application_protocol",
        _ => "other",
    }
}

type TlsResult<T> = Result<T, TlsError>;

fn decode_err<T>(what: &str) -> TlsResult<T> {
    Err(TlsError::alert(ALERT_DECODE_ERROR, format!("malformed {what}")))
}

fn cert_alert(e: X509Error) -> TlsError {
    let alert = if e.0.contains("expired") || e.0.contains("not yet valid") {
        ALERT_CERTIFICATE_EXPIRED
    } else if e.0.contains("unknown issuer") || e.0.contains("trusted root") {
        ALERT_UNKNOWN_CA
    } else {
        ALERT_BAD_CERTIFICATE
    };
    TlsError::alert(alert, format!("certificate rejected: {e}"))
}

// ---------------------------------------------------------- suites y grupos

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum CipherSuite {
    Aes128GcmSha256,
    Aes256GcmSha384,
    ChaCha20Poly1305Sha256,
}

impl CipherSuite {
    pub fn code(self) -> u16 {
        match self {
            CipherSuite::Aes128GcmSha256 => 0x1301,
            CipherSuite::Aes256GcmSha384 => 0x1302,
            CipherSuite::ChaCha20Poly1305Sha256 => 0x1303,
        }
    }

    pub fn from_code(c: u16) -> Option<CipherSuite> {
        match c {
            0x1301 => Some(CipherSuite::Aes128GcmSha256),
            0x1302 => Some(CipherSuite::Aes256GcmSha384),
            0x1303 => Some(CipherSuite::ChaCha20Poly1305Sha256),
            _ => None,
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            CipherSuite::Aes128GcmSha256 => "TLS_AES_128_GCM_SHA256",
            CipherSuite::Aes256GcmSha384 => "TLS_AES_256_GCM_SHA384",
            CipherSuite::ChaCha20Poly1305Sha256 => "TLS_CHACHA20_POLY1305_SHA256",
        }
    }

    pub fn aead(self) -> AeadAlg {
        match self {
            CipherSuite::Aes128GcmSha256 => AeadAlg::Aes128Gcm,
            CipherSuite::Aes256GcmSha384 => AeadAlg::Aes256Gcm,
            CipherSuite::ChaCha20Poly1305Sha256 => AeadAlg::ChaCha20Poly1305,
        }
    }

    pub fn hash(self) -> HashAlg {
        match self {
            CipherSuite::Aes256GcmSha384 => HashAlg::Sha384,
            _ => HashAlg::Sha256,
        }
    }

    /// Preferencia por defecto: AES-GCM si la CPU lo acelera (tiempo
    /// constante y mas rapido), si no ChaCha20 primero.
    pub fn default_preference() -> Vec<CipherSuite> {
        if aes_is_hardware_accelerated() {
            vec![
                CipherSuite::Aes128GcmSha256,
                CipherSuite::ChaCha20Poly1305Sha256,
                CipherSuite::Aes256GcmSha384,
            ]
        } else {
            vec![
                CipherSuite::ChaCha20Poly1305Sha256,
                CipherSuite::Aes128GcmSha256,
                CipherSuite::Aes256GcmSha384,
            ]
        }
    }
}

/// Grupos de intercambio de claves: clasicos, hibridos ECDHE + ML-KEM
/// (draft-ietf-tls-ecdhe-mlkem) y ML-KEM puro (draft-ietf-tls-mlkem).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum NamedGroup {
    X25519,
    Secp256r1,
    Secp384r1,
    X25519MlKem768,
    Secp256r1MlKem768,
    Secp384r1MlKem1024,
    MlKem768,
    MlKem1024,
}

/// Politica de intercambio de claves.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum KeyExchange {
    /// Prefiere grupos poscuanticos y sigue aceptando pares clasicos.
    #[default]
    Hybrid,
    /// Solo grupos con ML-KEM: un par clasico se rechaza.
    PostQuantum,
    /// Sin ML-KEM.
    Classical,
}

impl KeyExchange {
    /// `"hybrid"`, `"pq"` o `"classical"`.
    pub fn parse(name: &str) -> Option<KeyExchange> {
        match name.trim().to_ascii_lowercase().as_str() {
            "hybrid" | "" => Some(KeyExchange::Hybrid),
            "pq" | "post-quantum" | "post_quantum" => Some(KeyExchange::PostQuantum),
            "classical" => Some(KeyExchange::Classical),
            _ => None,
        }
    }

    pub fn groups(self) -> Vec<NamedGroup> {
        use NamedGroup::*;
        let pq = [
            X25519MlKem768,
            Secp256r1MlKem768,
            Secp384r1MlKem1024,
            MlKem1024,
            MlKem768,
        ];
        let classical = [X25519, Secp256r1, Secp384r1];
        match self {
            KeyExchange::Hybrid => pq.iter().chain(&classical).copied().collect(),
            KeyExchange::PostQuantum => pq.to_vec(),
            KeyExchange::Classical => classical.to_vec(),
        }
    }
}

impl NamedGroup {
    pub fn code(self) -> u16 {
        match self {
            NamedGroup::X25519 => 0x001d,
            NamedGroup::Secp256r1 => 0x0017,
            NamedGroup::Secp384r1 => 0x0018,
            NamedGroup::X25519MlKem768 => 0x11ec,
            NamedGroup::Secp256r1MlKem768 => 0x11eb,
            NamedGroup::Secp384r1MlKem1024 => 0x11ed,
            NamedGroup::MlKem768 => 0x0201,
            NamedGroup::MlKem1024 => 0x0202,
        }
    }

    pub fn from_code(c: u16) -> Option<NamedGroup> {
        KeyExchange::Hybrid.groups().into_iter().find(|g| g.code() == c)
    }

    /// Por nombre IANA/OpenSSL, sin distinguir mayusculas (`"X25519MLKEM768"`, `"P-256"`...).
    pub fn from_name(name: &str) -> Option<NamedGroup> {
        let n = name.trim().to_ascii_lowercase().replace(['-', '_'], "");
        let alias = match n.as_str() {
            "p256" | "prime256v1" => "secp256r1",
            "p384" => "secp384r1",
            other => other,
        };
        KeyExchange::Hybrid
            .groups()
            .into_iter()
            .find(|g| g.name().to_ascii_lowercase() == alias)
    }

    pub fn name(self) -> &'static str {
        match self {
            NamedGroup::X25519 => "x25519",
            NamedGroup::Secp256r1 => "secp256r1",
            NamedGroup::Secp384r1 => "secp384r1",
            NamedGroup::X25519MlKem768 => "X25519MLKEM768",
            NamedGroup::Secp256r1MlKem768 => "SecP256r1MLKEM768",
            NamedGroup::Secp384r1MlKem1024 => "SecP384r1MLKEM1024",
            NamedGroup::MlKem768 => "MLKEM768",
            NamedGroup::MlKem1024 => "MLKEM1024",
        }
    }

    /// Politica hibrida: poscuanticos primero, clasicos despues.
    pub fn default_preference() -> Vec<NamedGroup> {
        KeyExchange::Hybrid.groups()
    }

    /// `true` si el secreto sobrevive a un ordenador cuantico (lleva ML-KEM).
    pub fn is_post_quantum(self) -> bool {
        self.kem().is_some()
    }

    fn kem(self) -> Option<MlKem> {
        match self {
            NamedGroup::X25519MlKem768 | NamedGroup::Secp256r1MlKem768 | NamedGroup::MlKem768 => Some(ML_KEM_768),
            NamedGroup::Secp384r1MlKem1024 | NamedGroup::MlKem1024 => Some(ML_KEM_1024),
            _ => None,
        }
    }

    /// La mitad clasica (o el propio grupo si es clasico).
    fn classical(self) -> Option<NamedGroup> {
        match self {
            NamedGroup::X25519 | NamedGroup::X25519MlKem768 => Some(NamedGroup::X25519),
            NamedGroup::Secp256r1 | NamedGroup::Secp256r1MlKem768 => Some(NamedGroup::Secp256r1),
            NamedGroup::Secp384r1 | NamedGroup::Secp384r1MlKem1024 => Some(NamedGroup::Secp384r1),
            NamedGroup::MlKem768 | NamedGroup::MlKem1024 => None,
        }
    }

    fn classical_len(self) -> usize {
        match self.classical() {
            Some(NamedGroup::X25519) => 32,
            Some(NamedGroup::Secp256r1) => 65,
            Some(NamedGroup::Secp384r1) => 97,
            _ => 0,
        }
    }

    /// X25519MLKEM768 pone ML-KEM delante; los hibridos NIST, ECDH delante.
    fn kem_first(self) -> bool {
        self == NamedGroup::X25519MlKem768
    }

    fn join(self, kem_part: &[u8], classical_part: &[u8]) -> Vec<u8> {
        if self.kem_first() {
            [kem_part, classical_part].concat()
        } else {
            [classical_part, kem_part].concat()
        }
    }

    /// `(parte ML-KEM, parte clasica)` de una clave compartida.
    fn split(self, share: &[u8], kem_len: usize) -> TlsResult<(&[u8], &[u8])> {
        let cl = self.classical_len();
        if share.len() != kem_len + cl {
            return Err(TlsError::alert(
                ALERT_ILLEGAL_PARAMETER,
                format!("{} key share has the wrong length", self.name()),
            ));
        }
        Ok(if self.kem_first() {
            (&share[..kem_len], &share[kem_len..])
        } else {
            (&share[cl..], &share[..cl])
        })
    }
}

/// Mitad privada de una clave efimera clasica.
enum Classical {
    X25519([u8; 32]),
    Ec(EcPrivateKey),
}

fn classical_generate(group: NamedGroup) -> (Classical, Vec<u8>) {
    match group {
        NamedGroup::X25519 => {
            let (sk, pk) = ec::x25519_keypair();
            (Classical::X25519(sk), pk.to_vec())
        }
        _ => {
            let curve = if group == NamedGroup::Secp256r1 {
                Curve::P256
            } else {
                Curve::P384
            };
            let k = EcPrivateKey::generate(curve);
            let public = k.public_key().point;
            (Classical::Ec(k), public)
        }
    }
}

fn classical_shared(secret: &Classical, peer: &[u8]) -> TlsResult<Vec<u8>> {
    let out = match secret {
        Classical::X25519(sk) => ec::x25519_shared(sk, peer).map(|s| s.to_vec()),
        Classical::Ec(k) => k.diffie_hellman(peer),
    };
    out.ok_or_else(|| TlsError::alert(ALERT_ILLEGAL_PARAMETER, "invalid key share"))
}

/// Lo que el cliente guarda de cada clave ofrecida.
struct EphemeralSecret {
    classical: Option<Classical>,
    /// Clave de decapsulacion ML-KEM.
    kem_dk: Option<Vec<u8>>,
    /// La clave publica enviada en `key_share`.
    public: Vec<u8>,
}

/// Cliente: clave efimera para `group` (ECDHE, `ek` de ML-KEM o ambos).
fn generate_share(group: NamedGroup) -> EphemeralSecret {
    let (classical, cl_public) = match group.classical() {
        Some(c) => {
            let (secret, public) = classical_generate(c);
            (Some(secret), public)
        }
        None => (None, Vec::new()),
    };
    let (ek, kem_dk) = match group.kem() {
        Some(kem) => {
            let (ek, dk) = kem.keygen();
            (ek, Some(dk))
        }
        None => (Vec::new(), None),
    };
    EphemeralSecret {
        classical,
        kem_dk,
        public: group.join(&ek, &cl_public),
    }
}

/// Servidor: responde a la clave del cliente con `(clave del servidor,
/// secreto compartido)`. En ML-KEM la "clave" del servidor es el texto
/// cifrado de la encapsulacion.
fn server_share(group: NamedGroup, client_share: &[u8]) -> TlsResult<(Vec<u8>, Vec<u8>)> {
    let kem = group.kem();
    let (kem_part, cl_part) = group.split(client_share, kem.map(|k| k.public_key_size()).unwrap_or(0))?;
    let (cl_public, cl_secret) = match group.classical() {
        Some(c) => {
            let (secret, public) = classical_generate(c);
            (public, classical_shared(&secret, cl_part)?)
        }
        None => (Vec::new(), Vec::new()),
    };
    let (ct, kem_secret) = match kem {
        Some(k) => {
            let (ss, ct) = k
                .encapsulate(kem_part)
                .map_err(|e| TlsError::alert(ALERT_ILLEGAL_PARAMETER, format!("invalid ML-KEM key share: {e}")))?;
            (ct, ss.to_vec())
        }
        None => (Vec::new(), Vec::new()),
    };
    Ok((group.join(&ct, &cl_public), group.join(&kem_secret, &cl_secret)))
}

/// Cliente: secreto compartido a partir de la clave del servidor.
fn client_shared(group: NamedGroup, secret: &EphemeralSecret, server: &[u8]) -> TlsResult<Vec<u8>> {
    let kem = group.kem();
    let (ct, cl_part) = group.split(server, kem.map(|k| k.ciphertext_size()).unwrap_or(0))?;
    let cl_secret = match &secret.classical {
        Some(c) => classical_shared(c, cl_part)?,
        None => Vec::new(),
    };
    let kem_secret = match (kem, &secret.kem_dk) {
        (Some(k), Some(dk)) => k
            .decapsulate(dk, ct)
            .map_err(|e| TlsError::alert(ALERT_ILLEGAL_PARAMETER, format!("invalid ML-KEM ciphertext: {e}")))?
            .to_vec(),
        _ => Vec::new(),
    };
    Ok(group.join(&kem_secret, &cl_secret))
}

// --------------------------------------------------------- codificacion

fn put_u16(out: &mut Vec<u8>, v: u16) {
    out.extend_from_slice(&v.to_be_bytes());
}

fn put_u24(out: &mut Vec<u8>, v: usize) {
    out.extend_from_slice(&(v as u32).to_be_bytes()[1..]);
}

fn vec8(body: &[u8]) -> Vec<u8> {
    let mut out = vec![body.len() as u8];
    out.extend_from_slice(body);
    out
}

fn vec16(body: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(body.len() + 2);
    put_u16(&mut out, body.len() as u16);
    out.extend_from_slice(body);
    out
}

fn vec24(body: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(body.len() + 3);
    put_u24(&mut out, body.len());
    out.extend_from_slice(body);
    out
}

fn extension(kind: u16, body: &[u8]) -> Vec<u8> {
    let mut out = Vec::new();
    put_u16(&mut out, kind);
    out.extend(vec16(body));
    out
}

/// Mensaje de handshake: tipo, longitud de 24 bits y cuerpo.
pub fn handshake_message(kind: u8, body: &[u8]) -> Vec<u8> {
    let mut out = vec![kind];
    out.extend(vec24(body));
    out
}

struct Cursor<'a> {
    data: &'a [u8],
    pos: usize,
    what: &'static str,
}

impl<'a> Cursor<'a> {
    fn new(data: &'a [u8], what: &'static str) -> Cursor<'a> {
        Cursor { data, pos: 0, what }
    }

    fn take(&mut self, n: usize) -> TlsResult<&'a [u8]> {
        if self.data.len() - self.pos < n {
            return decode_err(self.what);
        }
        let s = &self.data[self.pos..self.pos + n];
        self.pos += n;
        Ok(s)
    }

    fn u8(&mut self) -> TlsResult<u8> {
        Ok(self.take(1)?[0])
    }

    fn u16(&mut self) -> TlsResult<u16> {
        let b = self.take(2)?;
        Ok(u16::from_be_bytes([b[0], b[1]]))
    }

    fn u24(&mut self) -> TlsResult<usize> {
        let b = self.take(3)?;
        Ok(((b[0] as usize) << 16) | ((b[1] as usize) << 8) | b[2] as usize)
    }

    fn vec8(&mut self) -> TlsResult<&'a [u8]> {
        let n = self.u8()? as usize;
        self.take(n)
    }

    fn vec16(&mut self) -> TlsResult<&'a [u8]> {
        let n = self.u16()? as usize;
        self.take(n)
    }

    fn vec24(&mut self) -> TlsResult<&'a [u8]> {
        let n = self.u24()?;
        self.take(n)
    }

    fn is_empty(&self) -> bool {
        self.pos >= self.data.len()
    }

    fn finish(&self) -> TlsResult<()> {
        if self.is_empty() {
            Ok(())
        } else {
            decode_err(self.what)
        }
    }
}

fn parse_extensions(blob: &[u8], what: &'static str) -> TlsResult<Vec<(u16, Vec<u8>)>> {
    let mut c = Cursor::new(blob, what);
    let mut out: Vec<(u16, Vec<u8>)> = Vec::new();
    while !c.is_empty() {
        let kind = c.u16()?;
        let body = c.vec16()?;
        if out.iter().any(|(k, _)| *k == kind) {
            return Err(TlsError::alert(ALERT_ILLEGAL_PARAMETER, "duplicate extension"));
        }
        out.push((kind, body.to_vec()));
    }
    Ok(out)
}

fn u16_list(body: &[u8], what: &'static str) -> TlsResult<Vec<u16>> {
    if body.len() % 2 != 0 {
        return decode_err(what);
    }
    Ok(body.chunks_exact(2).map(|c| u16::from_be_bytes([c[0], c[1]])).collect())
}

fn alpn_list(body: &[u8]) -> TlsResult<Vec<Vec<u8>>> {
    let mut c = Cursor::new(body, "ALPN");
    let list = c.vec16()?;
    c.finish()?;
    let mut l = Cursor::new(list, "ALPN");
    let mut out = Vec::new();
    while !l.is_empty() {
        let p = l.vec8()?;
        if p.is_empty() {
            return decode_err("ALPN");
        }
        out.push(p.to_vec());
    }
    Ok(out)
}

fn encode_alpn(protocols: &[Vec<u8>]) -> Vec<u8> {
    let mut list = Vec::new();
    for p in protocols {
        list.extend(vec8(p));
    }
    vec16(&list)
}

// --------------------------------------------------------- key schedule

/// Claves AEAD de una direccion y su numero de secuencia.
pub struct RecordKeys {
    aead: Aead,
    iv: [u8; 12],
    seq: u64,
    suite: CipherSuite,
    secret: Vec<u8>,
}

impl RecordKeys {
    pub fn new(suite: CipherSuite, secret: &[u8]) -> RecordKeys {
        let h = suite.hash();
        let key = hash::hkdf_expand_label(h, secret, b"key", b"", suite.aead().key_len());
        let iv_v = hash::hkdf_expand_label(h, secret, b"iv", b"", 12);
        let mut iv = [0u8; 12];
        iv.copy_from_slice(&iv_v);
        RecordKeys {
            aead: Aead::new(suite.aead(), &key),
            iv,
            seq: 0,
            suite,
            secret: secret.to_vec(),
        }
    }

    fn nonce(&mut self) -> [u8; 12] {
        let mut n = self.iv;
        for (i, b) in self.seq.to_be_bytes().iter().enumerate() {
            n[4 + i] ^= b;
        }
        self.seq += 1;
        n
    }

    /// Siguiente generacion de claves (KeyUpdate).
    fn updated(&self) -> RecordKeys {
        let h = self.suite.hash();
        let next = hash::hkdf_expand_label(h, &self.secret, b"traffic upd", b"", h.output_len());
        RecordKeys::new(self.suite, &next)
    }

    /// Cifra un registro completo (cabecera incluida).
    pub fn seal(&mut self, content_type: u8, data: &[u8], out: &mut Vec<u8>) {
        let mut inner = Vec::with_capacity(data.len() + 1 + 16);
        inner.extend_from_slice(data);
        inner.push(content_type);
        let len = inner.len() + 16;
        let header = [CONTENT_APPLICATION_DATA, 0x03, 0x03, (len >> 8) as u8, len as u8];
        let nonce = self.nonce();
        self.aead.seal_in_place(&nonce, &header, &mut inner);
        out.extend_from_slice(&header);
        out.extend_from_slice(&inner);
    }

    /// Descifra un registro; devuelve (tipo real, contenido).
    pub fn open(&mut self, header: &[u8; 5], payload: Vec<u8>) -> TlsResult<(u8, Vec<u8>)> {
        let mut buf = payload;
        let nonce = self.nonce();
        if !self.aead.open_in_place(&nonce, header, &mut buf) {
            return Err(TlsError::alert(ALERT_BAD_RECORD_MAC, "record authentication failed"));
        }
        // Quita el relleno de ceros y recupera el tipo real.
        while buf.last() == Some(&0) {
            buf.pop();
        }
        let Some(kind) = buf.pop() else {
            return Err(TlsError::alert(ALERT_UNEXPECTED_MESSAGE, "record without content type"));
        };
        if buf.len() > MAX_PLAINTEXT {
            return Err(TlsError::alert(ALERT_RECORD_OVERFLOW, "record too large"));
        }
        Ok((kind, buf))
    }
}

/// Secretos de una conexion a medida que avanza el handshake.
struct KeySchedule {
    hash: HashAlg,
    handshake_secret: Vec<u8>,
    master_secret: Vec<u8>,
}

impl KeySchedule {
    fn new(hash: HashAlg, shared: &[u8]) -> KeySchedule {
        let zeros = vec![0u8; hash.output_len()];
        let early = hash::hkdf_extract(hash, b"", &zeros);
        let derived = hash::derive_secret(hash, &early, b"derived", &hash.empty_hash());
        let handshake_secret = hash::hkdf_extract(hash, &derived, shared);
        let derived2 = hash::derive_secret(hash, &handshake_secret, b"derived", &hash.empty_hash());
        let master_secret = hash::hkdf_extract(hash, &derived2, &zeros);
        KeySchedule {
            hash,
            handshake_secret,
            master_secret,
        }
    }

    fn handshake_traffic(&self, transcript: &[u8]) -> (Vec<u8>, Vec<u8>) {
        let th = self.hash.digest(transcript);
        (
            hash::derive_secret(self.hash, &self.handshake_secret, b"c hs traffic", &th),
            hash::derive_secret(self.hash, &self.handshake_secret, b"s hs traffic", &th),
        )
    }

    fn application_traffic(&self, transcript: &[u8]) -> (Vec<u8>, Vec<u8>) {
        let th = self.hash.digest(transcript);
        (
            hash::derive_secret(self.hash, &self.master_secret, b"c ap traffic", &th),
            hash::derive_secret(self.hash, &self.master_secret, b"s ap traffic", &th),
        )
    }

    fn finished(&self, base_secret: &[u8], transcript: &[u8]) -> Vec<u8> {
        let key = hash::hkdf_expand_label(self.hash, base_secret, b"finished", b"", self.hash.output_len());
        hash::hmac(self.hash, &key, &self.hash.digest(transcript))
    }
}

fn certificate_verify_content(transcript_hash: &[u8], server: bool) -> Vec<u8> {
    let mut out = vec![0x20u8; 64];
    out.extend_from_slice(if server {
        b"TLS 1.3, server CertificateVerify"
    } else {
        b"TLS 1.3, client CertificateVerify"
    });
    out.push(0);
    out.extend_from_slice(transcript_hash);
    out
}

/// Esquema con el que `key` firma `CertificateVerify`, si el par lo acepta.
fn choose_scheme(key: &PrivateKey, offered: &[u16]) -> Option<SignatureAlgorithm> {
    let candidates: &[SignatureAlgorithm] = match key {
        PrivateKey::Ec(k) if k.curve == Curve::P384 => &[SignatureAlgorithm::EcdsaSha384],
        PrivateKey::Ec(_) => &[SignatureAlgorithm::EcdsaSha256],
        PrivateKey::Ed25519(_) => &[SignatureAlgorithm::Ed25519],
        PrivateKey::Rsa(_) => &[
            SignatureAlgorithm::RsaPssSha256,
            SignatureAlgorithm::RsaPssSha384,
            SignatureAlgorithm::RsaPssSha512,
        ],
        PrivateKey::MlDsa(k) => match k.dsa.name {
            "ML-DSA-44" => &[SignatureAlgorithm::MlDsa44],
            "ML-DSA-65" => &[SignatureAlgorithm::MlDsa65],
            _ => &[SignatureAlgorithm::MlDsa87],
        },
    };
    candidates.iter().copied().find(|a| offered.contains(&a.tls_scheme()))
}

/// Firmas que aceptamos en `CertificateVerify` (RFC 8446 4.2.3), con
/// ML-DSA (draft-ietf-tls-mldsa) en orden de preferencia.
const VERIFY_SCHEMES: &[u16] = &[0x0403, 0x0503, 0x0807, 0x0804, 0x0805, 0x0806, 0x0905, 0x0906, 0x0904];

fn verify_certificate_verify(
    public: &PublicKey,
    body: &[u8],
    transcript_hash: &[u8],
    from_server: bool,
) -> TlsResult<SignatureAlgorithm> {
    let mut c = Cursor::new(body, "CertificateVerify");
    let scheme = c.u16()?;
    let sig = c.vec16()?;
    c.finish()?;
    if !VERIFY_SCHEMES.contains(&scheme) {
        return Err(TlsError::alert(ALERT_ILLEGAL_PARAMETER, "signature scheme not allowed"));
    }
    let alg = SignatureAlgorithm::from_tls_scheme(scheme)
        .ok_or_else(|| TlsError::alert(ALERT_ILLEGAL_PARAMETER, "unknown signature scheme"))?;
    // En TLS 1.3 la curva ECDSA va ligada al esquema.
    if let PublicKey::Ec(k) = public {
        let expected = if k.curve == Curve::P384 { 0x0503 } else { 0x0403 };
        if scheme != expected {
            return Err(TlsError::alert(
                ALERT_ILLEGAL_PARAMETER,
                "ECDSA scheme does not match the curve",
            ));
        }
    }
    let content = certificate_verify_content(transcript_hash, from_server);
    if !public.verify(alg, &content, sig) {
        return Err(TlsError::alert(
            ALERT_DECRYPT_ERROR,
            "CertificateVerify signature is invalid",
        ));
    }
    Ok(alg)
}

fn build_certificate(chain: &[Certificate], context: &[u8]) -> Vec<u8> {
    let mut list = Vec::new();
    for cert in chain {
        list.extend(vec24(&cert.der));
        list.extend(vec16(&[]));
    }
    let mut body = vec8(context);
    body.extend(vec24(&list));
    handshake_message(CERTIFICATE, &body)
}

fn parse_certificate(body: &[u8]) -> TlsResult<(Vec<u8>, Vec<Certificate>)> {
    let mut c = Cursor::new(body, "Certificate");
    let context = c.vec8()?.to_vec();
    let list = c.vec24()?;
    c.finish()?;
    let mut l = Cursor::new(list, "Certificate");
    let mut chain = Vec::new();
    while !l.is_empty() {
        let der = l.vec24()?;
        let _exts = l.vec16()?;
        let cert = Certificate::from_der(der)
            .map_err(|e| TlsError::alert(ALERT_BAD_CERTIFICATE, format!("unreadable certificate: {e}")))?;
        chain.push(cert);
        if chain.len() > 16 {
            return Err(TlsError::alert(ALERT_BAD_CERTIFICATE, "certificate chain too long"));
        }
    }
    Ok((context, chain))
}

fn split_message(msg: &[u8]) -> (u8, &[u8]) {
    (msg[0], &msg[4..])
}

fn now() -> i64 {
    crate::timeutil::now_unix() as i64
}

// ------------------------------------------------------------ informacion

/// Lo negociado, visible para la aplicacion (`request.tls_info`).
#[derive(Clone, Debug)]
pub struct TlsInfo {
    pub version: &'static str,
    pub cipher_suite: CipherSuite,
    pub group: NamedGroup,
    pub alpn: Option<String>,
    pub server_name: Option<String>,
    /// Cadena del par (hoja primero); vacia si no presento certificado.
    pub peer_certificates: Vec<Certificate>,
    /// Firma del `CertificateVerify` del servidor (p. ej. ML-DSA-65).
    pub signature: Option<SignatureAlgorithm>,
}

impl TlsInfo {
    pub fn cipher(&self) -> &'static str {
        self.cipher_suite.name()
    }

    /// `true` si el intercambio de claves resiste un ordenador cuantico.
    pub fn post_quantum(&self) -> bool {
        self.group.is_post_quantum()
    }

    /// `true` si ademas el servidor se autentico con una firma poscuantica.
    pub fn post_quantum_authentication(&self) -> bool {
        self.signature.is_some_and(|s| s.ml_dsa().is_some())
    }

    pub fn to_json(&self) -> crate::json::Json {
        let peer = self.peer_certificates.first().map(|c| {
            crate::obj! {
                "subject" => c.subject.rfc4514(),
                "issuer" => c.issuer.rfc4514(),
                "serial_number" => c.serial_decimal(),
                "dns_names" => crate::json::Json::from(c.dns_names.clone()),
            }
        });
        crate::obj! {
            "enabled" => true,
            "version" => self.version,
            "cipher" => self.cipher(),
            "key_exchange" => self.group.name(),
            "post_quantum" => self.post_quantum(),
            "signature" => self.signature.map(|s| s.name()),
            "post_quantum_signature" => self.post_quantum_authentication(),
            "alpn" => self.alpn.clone(),
            "server_name" => self.server_name.clone(),
            "peer_cert" => peer,
        }
    }
}

// ------------------------------------------------------------ configuracion

/// Configuracion de servidor: cadena, clave y preferencias.
#[derive(Clone)]
pub struct TlsServerConfig {
    pub chain: Vec<Certificate>,
    pub key: PrivateKey,
    pub alpn: Vec<Vec<u8>>,
    pub cipher_suites: Vec<CipherSuite>,
    pub groups: Vec<NamedGroup>,
    /// Raices para certificados de cliente y si son obligatorios.
    pub client_auth: Option<(CertificateTrust, bool)>,
}

impl std::fmt::Debug for TlsServerConfig {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("TlsServerConfig")
            .field("subject", &self.chain.first().map(|c| c.subject.rfc4514()))
            .field("alpn", &self.alpn)
            .finish()
    }
}

impl TlsServerConfig {
    /// Comprueba que la clave corresponde a la hoja.
    pub fn new(chain: Vec<Certificate>, key: PrivateKey) -> Result<TlsServerConfig, X509Error> {
        let leaf = chain
            .first()
            .ok_or_else(|| X509Error("empty certificate chain".into()))?;
        if leaf.spki != key.public_key().to_spki() {
            return Err(X509Error(format!(
                "the private key does not match the certificate (subject {})",
                leaf.subject.rfc4514()
            )));
        }
        Ok(TlsServerConfig {
            chain,
            key,
            alpn: vec![b"h2".to_vec(), b"http/1.1".to_vec()],
            cipher_suites: CipherSuite::default_preference(),
            groups: NamedGroup::default_preference(),
            client_auth: None,
        })
    }

    /// Desde PEM: certificado (con su cadena detras) y clave.
    pub fn from_pem(cert_pem: &str, key_pem: &str) -> Result<TlsServerConfig, X509Error> {
        TlsServerConfig::new(Certificate::all_from_pem(cert_pem)?, PrivateKey::from_pem(key_pem)?)
    }

    pub fn alpn(mut self, protocols: &[&str]) -> TlsServerConfig {
        self.alpn = protocols.iter().map(|p| p.as_bytes().to_vec()).collect();
        self
    }

    pub fn client_auth(mut self, trust: CertificateTrust, required: bool) -> TlsServerConfig {
        self.client_auth = Some((trust, required));
        self
    }
}

/// Fuente de configuracion por conexion: permite rotar certificados sin
/// reiniciar.
pub trait TlsProvider: Send + Sync {
    fn server_config(&self) -> Result<Arc<TlsServerConfig>, String>;

    fn describe(&self) -> Option<crate::json::Json> {
        None
    }
}

impl std::fmt::Debug for dyn TlsProvider {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("TlsProvider")
    }
}

impl TlsProvider for Arc<TlsServerConfig> {
    fn server_config(&self) -> Result<Arc<TlsServerConfig>, String> {
        Ok(Arc::clone(self))
    }
}

impl TlsProvider for TlsServerConfig {
    fn server_config(&self) -> Result<Arc<TlsServerConfig>, String> {
        Ok(Arc::new(self.clone()))
    }
}

/// Configuracion de cliente.
#[derive(Clone)]
pub struct TlsClientConfig {
    /// `None`: almacen del sistema.
    pub trust: Option<Arc<CertificateTrust>>,
    /// Desactiva la verificacion (solo pruebas): nombre y cadena se ignoran.
    pub insecure_skip_verify: bool,
    pub alpn: Vec<Vec<u8>>,
    pub cipher_suites: Vec<CipherSuite>,
    pub groups: Vec<NamedGroup>,
    pub client_certificate: Option<(Vec<Certificate>, PrivateKey)>,
}

impl Default for TlsClientConfig {
    fn default() -> Self {
        TlsClientConfig {
            trust: None,
            insecure_skip_verify: false,
            alpn: vec![b"http/1.1".to_vec()],
            cipher_suites: CipherSuite::default_preference(),
            groups: NamedGroup::default_preference(),
            client_certificate: None,
        }
    }
}

impl TlsClientConfig {
    pub fn with_trust(trust: CertificateTrust) -> TlsClientConfig {
        TlsClientConfig {
            trust: Some(Arc::new(trust)),
            ..Default::default()
        }
    }

    pub fn alpn(mut self, protocols: &[&str]) -> TlsClientConfig {
        self.alpn = protocols.iter().map(|p| p.as_bytes().to_vec()).collect();
        self
    }

    pub fn client_certificate(mut self, chain: Vec<Certificate>, key: PrivateKey) -> TlsClientConfig {
        self.client_certificate = Some((chain, key));
        self
    }

    fn trust(&self) -> &CertificateTrust {
        match &self.trust {
            Some(t) => t,
            None => CertificateTrust::system(),
        }
    }
}

// ------------------------------------------------------ handshake servidor

/// ClientHello ya interpretado.
#[derive(Debug, Clone, Default)]
pub struct ClientHello {
    pub random: [u8; 32],
    pub session_id: Vec<u8>,
    pub cipher_suites: Vec<u16>,
    pub server_name: Option<String>,
    pub alpn: Vec<Vec<u8>>,
    pub versions: Vec<u16>,
    pub groups: Vec<u16>,
    pub key_shares: Vec<(u16, Vec<u8>)>,
    pub signature_algorithms: Vec<u16>,
    pub quic_transport_parameters: Option<Vec<u8>>,
    pub has_cookie: bool,
}

pub fn parse_client_hello(body: &[u8]) -> TlsResult<ClientHello> {
    let mut c = Cursor::new(body, "ClientHello");
    let _legacy_version = c.u16()?;
    let mut hello = ClientHello::default();
    hello.random.copy_from_slice(c.take(32)?);
    hello.session_id = c.vec8()?.to_vec();
    if hello.session_id.len() > 32 {
        return decode_err("ClientHello");
    }
    hello.cipher_suites = u16_list(c.vec16()?, "cipher suites")?;
    let compression = c.vec8()?;
    if compression != [0] {
        return Err(TlsError::alert(
            ALERT_ILLEGAL_PARAMETER,
            "compression is not allowed in TLS 1.3",
        ));
    }
    let exts = if c.is_empty() {
        Vec::new()
    } else {
        parse_extensions(c.vec16()?, "ClientHello")?
    };
    c.finish()?;
    for (i, (kind, body)) in exts.iter().enumerate() {
        match *kind {
            EXT_SERVER_NAME => {
                let mut s = Cursor::new(body, "server_name");
                let list = s.vec16()?;
                let mut l = Cursor::new(list, "server_name");
                while !l.is_empty() {
                    let t = l.u8()?;
                    let name = l.vec16()?;
                    if t == 0 {
                        let name = std::str::from_utf8(name)
                            .map_err(|_| TlsError::alert(ALERT_DECODE_ERROR, "invalid server name"))?;
                        hello.server_name = Some(name.trim_end_matches('.').to_ascii_lowercase());
                    }
                }
            }
            EXT_SUPPORTED_VERSIONS => {
                let mut s = Cursor::new(body, "supported_versions");
                hello.versions = u16_list(s.vec8()?, "supported_versions")?;
            }
            EXT_SUPPORTED_GROUPS => {
                let mut s = Cursor::new(body, "supported_groups");
                hello.groups = u16_list(s.vec16()?, "supported_groups")?;
            }
            EXT_KEY_SHARE => {
                let mut s = Cursor::new(body, "key_share");
                let list = s.vec16()?;
                let mut l = Cursor::new(list, "key_share");
                while !l.is_empty() {
                    let g = l.u16()?;
                    let k = l.vec16()?.to_vec();
                    if hello.key_shares.iter().any(|(x, _)| *x == g) {
                        return Err(TlsError::alert(ALERT_ILLEGAL_PARAMETER, "duplicate key share"));
                    }
                    hello.key_shares.push((g, k));
                }
            }
            EXT_SIGNATURE_ALGORITHMS => {
                let mut s = Cursor::new(body, "signature_algorithms");
                hello.signature_algorithms = u16_list(s.vec16()?, "signature_algorithms")?;
            }
            EXT_ALPN => hello.alpn = alpn_list(body)?,
            EXT_QUIC_TRANSPORT_PARAMETERS => hello.quic_transport_parameters = Some(body.clone()),
            EXT_COOKIE => hello.has_cookie = true,
            EXT_PRE_SHARED_KEY if i + 1 != exts.len() => {
                return Err(TlsError::alert(
                    ALERT_ILLEGAL_PARAMETER,
                    "pre_shared_key must be the last extension",
                ));
            }
            _ => {}
        }
    }
    Ok(hello)
}

/// Lo que el servidor envia tras un ClientHello.
pub enum ServerFlight {
    /// HelloRetryRequest: el cliente debe repetir con otra clave.
    Retry(Vec<u8>),
    /// ServerHello (en claro) y EncryptedExtensions..Finished (cifrados con
    /// la clave de handshake del servidor).
    Hello { server_hello: Vec<u8>, encrypted: Vec<u8> },
}

/// Handshake de servidor independiente del transporte.
pub struct ServerHandshake {
    config: Arc<TlsServerConfig>,
    transcript: Vec<u8>,
    suite: Option<CipherSuite>,
    group: Option<NamedGroup>,
    retried: bool,
    schedule: Option<KeySchedule>,
    pub client_handshake_secret: Vec<u8>,
    pub server_handshake_secret: Vec<u8>,
    pub client_application_secret: Vec<u8>,
    pub server_application_secret: Vec<u8>,
    pub hello: ClientHello,
    pub alpn: Option<Vec<u8>>,
    /// Parametros de transporte QUIC a anunciar (solo QUIC).
    pub quic_transport_parameters: Option<Vec<u8>>,
    awaiting_client_cert: bool,
    peer_chain: Vec<Certificate>,
    signature: Option<SignatureAlgorithm>,
    done: bool,
}

impl ServerHandshake {
    pub fn new(config: Arc<TlsServerConfig>) -> ServerHandshake {
        ServerHandshake {
            config,
            transcript: Vec::new(),
            suite: None,
            group: None,
            retried: false,
            schedule: None,
            client_handshake_secret: Vec::new(),
            server_handshake_secret: Vec::new(),
            client_application_secret: Vec::new(),
            server_application_secret: Vec::new(),
            hello: ClientHello::default(),
            alpn: None,
            quic_transport_parameters: None,
            awaiting_client_cert: false,
            peer_chain: Vec::new(),
            signature: None,
            done: false,
        }
    }

    pub fn suite(&self) -> Option<CipherSuite> {
        self.suite
    }

    /// Procesa un ClientHello (mensaje completo con cabecera).
    pub fn on_client_hello(&mut self, message: &[u8]) -> TlsResult<ServerFlight> {
        let (kind, body) = split_message(message);
        if kind != CLIENT_HELLO {
            return Err(TlsError::alert(ALERT_UNEXPECTED_MESSAGE, "expected ClientHello"));
        }
        let hello = parse_client_hello(body)?;
        if !hello.versions.contains(&TLS13) {
            return Err(TlsError::alert(ALERT_PROTOCOL_VERSION, "client does not offer TLS 1.3"));
        }
        if hello.signature_algorithms.is_empty() {
            return Err(TlsError::alert(ALERT_MISSING_EXTENSION, "missing signature_algorithms"));
        }
        let cfg = Arc::clone(&self.config);
        let suite = match self.suite {
            Some(s) => {
                if !hello.cipher_suites.contains(&s.code()) {
                    return Err(TlsError::alert(
                        ALERT_ILLEGAL_PARAMETER,
                        "cipher suite changed after retry",
                    ));
                }
                s
            }
            None => cfg
                .cipher_suites
                .iter()
                .copied()
                .find(|s| hello.cipher_suites.contains(&s.code()))
                .ok_or_else(|| TlsError::alert(ALERT_HANDSHAKE_FAILURE, "no common cipher suite"))?,
        };
        self.suite = Some(suite);
        let hash = suite.hash();

        // Grupo: el preferido entre los que trajeron clave; si ninguno,
        // HelloRetryRequest con el preferido comun.
        let with_share = cfg
            .groups
            .iter()
            .copied()
            .find(|g| hello.key_shares.iter().any(|(c, _)| *c == g.code()) && hello.groups.contains(&g.code()));
        let group = match with_share {
            Some(g) => g,
            None => {
                let common = cfg
                    .groups
                    .iter()
                    .copied()
                    .find(|g| hello.groups.contains(&g.code()))
                    .ok_or_else(|| TlsError::alert(ALERT_HANDSHAKE_FAILURE, "no common key exchange group"))?;
                if self.retried {
                    return Err(TlsError::alert(
                        ALERT_ILLEGAL_PARAMETER,
                        "retried ClientHello lacks the key share",
                    ));
                }
                self.retried = true;
                self.group = Some(common);
                // Transcript: message_hash(CH1) || HRR.
                let ch1_hash = hash.digest(message);
                self.transcript = handshake_message(MESSAGE_HASH, &ch1_hash);
                let mut exts = extension(EXT_SUPPORTED_VERSIONS, &TLS13.to_be_bytes());
                exts.extend(extension(EXT_KEY_SHARE, &common.code().to_be_bytes()));
                let hrr = server_hello_message(&HRR_RANDOM, &hello.session_id, suite, &exts);
                self.transcript.extend_from_slice(&hrr);
                self.hello = hello;
                return Ok(ServerFlight::Retry(hrr));
            }
        };
        if self.retried && self.group != Some(group) {
            return Err(TlsError::alert(
                ALERT_ILLEGAL_PARAMETER,
                "retried ClientHello used another group",
            ));
        }
        self.group = Some(group);
        let scheme = choose_scheme(&cfg.key, &hello.signature_algorithms)
            .ok_or_else(|| TlsError::alert(ALERT_HANDSHAKE_FAILURE, "no common signature scheme"))?;
        self.signature = Some(scheme);
        self.alpn = cfg.alpn.iter().find(|p| hello.alpn.contains(p)).cloned();

        let client_share = &hello.key_shares.iter().find(|(c, _)| *c == group.code()).unwrap().1;
        let (public, shared) = server_share(group, client_share)?;

        self.transcript.extend_from_slice(message);
        let mut random = [0u8; 32];
        crate::crypto::random_bytes(&mut random);
        let mut exts = extension(EXT_SUPPORTED_VERSIONS, &TLS13.to_be_bytes());
        let mut ks = group.code().to_be_bytes().to_vec();
        ks.extend(vec16(&public));
        exts.extend(extension(EXT_KEY_SHARE, &ks));
        let server_hello = server_hello_message(&random, &hello.session_id, suite, &exts);
        self.transcript.extend_from_slice(&server_hello);

        let schedule = KeySchedule::new(hash, &shared);
        let (c_hs, s_hs) = schedule.handshake_traffic(&self.transcript);
        self.client_handshake_secret = c_hs;
        self.server_handshake_secret = s_hs;

        // EncryptedExtensions
        let mut ee = Vec::new();
        if let Some(p) = &self.alpn {
            ee.extend(extension(EXT_ALPN, &encode_alpn(std::slice::from_ref(p))));
        }
        if let Some(tp) = &self.quic_transport_parameters {
            ee.extend(extension(EXT_QUIC_TRANSPORT_PARAMETERS, tp));
        }
        let mut flight = handshake_message(ENCRYPTED_EXTENSIONS, &vec16(&ee));
        if cfg.client_auth.is_some() {
            let mut algs = Vec::new();
            for s in VERIFY_SCHEMES {
                put_u16(&mut algs, *s);
            }
            let mut body = vec8(&[]);
            body.extend(vec16(&extension(EXT_SIGNATURE_ALGORITHMS, &vec16(&algs))));
            flight.extend(handshake_message(CERTIFICATE_REQUEST, &body));
            self.awaiting_client_cert = true;
        }
        flight.extend(build_certificate(&cfg.chain, &[]));
        self.transcript.extend_from_slice(&flight);
        let content = certificate_verify_content(&hash.digest(&self.transcript), true);
        let sig = cfg
            .key
            .sign(scheme, &content)
            .map_err(|e| TlsError::alert(ALERT_INTERNAL_ERROR, e.0))?;
        let mut cv = scheme.tls_scheme().to_be_bytes().to_vec();
        cv.extend(vec16(&sig));
        let cv = handshake_message(CERTIFICATE_VERIFY, &cv);
        self.transcript.extend_from_slice(&cv);
        flight.extend_from_slice(&cv);
        let fin = handshake_message(
            FINISHED,
            &schedule.finished(&self.server_handshake_secret, &self.transcript),
        );
        self.transcript.extend_from_slice(&fin);
        flight.extend_from_slice(&fin);
        let (c_ap, s_ap) = schedule.application_traffic(&self.transcript);
        self.client_application_secret = c_ap;
        self.server_application_secret = s_ap;
        self.schedule = Some(schedule);
        self.hello = hello;
        Ok(ServerFlight::Hello {
            server_hello,
            encrypted: flight,
        })
    }

    /// Procesa un mensaje del segundo vuelo del cliente; `true` al terminar.
    pub fn on_client_message(&mut self, message: &[u8]) -> TlsResult<bool> {
        let schedule = self
            .schedule
            .as_ref()
            .ok_or_else(|| TlsError::alert(ALERT_UNEXPECTED_MESSAGE, "handshake out of order"))?;
        let (kind, body) = split_message(message);
        let hash = schedule.hash;
        match kind {
            CERTIFICATE if self.awaiting_client_cert && self.peer_chain.is_empty() => {
                let (_, chain) = parse_certificate(body)?;
                self.transcript.extend_from_slice(message);
                let (trust, required) = self.config.client_auth.as_ref().unwrap();
                if chain.is_empty() {
                    if *required {
                        return Err(TlsError::alert(
                            ALERT_CERTIFICATE_REQUIRED,
                            "client certificate required",
                        ));
                    }
                    self.awaiting_client_cert = false;
                } else {
                    trust.verify_client(&chain, now()).map_err(cert_alert)?;
                    self.peer_chain = chain;
                }
                Ok(false)
            }
            CERTIFICATE_VERIFY if !self.peer_chain.is_empty() && self.awaiting_client_cert => {
                let th = hash.digest(&self.transcript);
                verify_certificate_verify(&self.peer_chain[0].public_key, body, &th, false)?;
                self.transcript.extend_from_slice(message);
                self.awaiting_client_cert = false;
                Ok(false)
            }
            FINISHED if !self.awaiting_client_cert => {
                let expected = schedule.finished(&self.client_handshake_secret, &self.transcript);
                if !crate::crypto::constant_time_eq(&expected, body) {
                    return Err(TlsError::alert(ALERT_DECRYPT_ERROR, "client Finished does not verify"));
                }
                self.transcript.extend_from_slice(message);
                self.done = true;
                Ok(true)
            }
            _ => {
                if self.awaiting_client_cert && self.config.client_auth.as_ref().is_some_and(|(_, r)| *r) {
                    return Err(TlsError::alert(
                        ALERT_CERTIFICATE_REQUIRED,
                        "client certificate required",
                    ));
                }
                Err(TlsError::alert(
                    ALERT_UNEXPECTED_MESSAGE,
                    "unexpected handshake message",
                ))
            }
        }
    }

    pub fn info(&self) -> TlsInfo {
        TlsInfo {
            version: "TLSv1.3",
            cipher_suite: self.suite.unwrap_or(CipherSuite::Aes128GcmSha256),
            group: self.group.unwrap_or(NamedGroup::X25519),
            alpn: self.alpn.as_ref().map(|p| String::from_utf8_lossy(p).into_owned()),
            server_name: self.hello.server_name.clone(),
            peer_certificates: self.peer_chain.clone(),
            signature: self.signature,
        }
    }
}

fn server_hello_message(random: &[u8; 32], session_id: &[u8], suite: CipherSuite, exts: &[u8]) -> Vec<u8> {
    let mut body = Vec::new();
    put_u16(&mut body, LEGACY_VERSION);
    body.extend_from_slice(random);
    body.extend(vec8(session_id));
    put_u16(&mut body, suite.code());
    body.push(0);
    body.extend(vec16(exts));
    handshake_message(SERVER_HELLO, &body)
}

// -------------------------------------------------------- handshake cliente

/// Handshake de cliente independiente del transporte.
pub struct ClientHandshake {
    config: TlsClientConfig,
    server_name: String,
    random: [u8; 32],
    session_id: Vec<u8>,
    shares: Vec<(NamedGroup, EphemeralSecret)>,
    transcript: Vec<u8>,
    first_hello: Vec<u8>,
    retried: bool,
    suite: Option<CipherSuite>,
    group: Option<NamedGroup>,
    schedule: Option<KeySchedule>,
    pub client_handshake_secret: Vec<u8>,
    pub server_handshake_secret: Vec<u8>,
    pub client_application_secret: Vec<u8>,
    pub server_application_secret: Vec<u8>,
    pub alpn: Option<Vec<u8>>,
    pub quic_transport_parameters: Option<Vec<u8>>,
    pub peer_quic_transport_parameters: Option<Vec<u8>>,
    state: ClientState,
    cert_requested: Option<Vec<u8>>,
    cert_request_schemes: Vec<u16>,
    peer_chain: Vec<Certificate>,
    signature: Option<SignatureAlgorithm>,
}

#[derive(PartialEq, Eq, Debug, Clone, Copy)]
enum ClientState {
    ServerHello,
    EncryptedExtensions,
    CertificateOrRequest,
    Certificate,
    CertificateVerify,
    Finished,
    Done,
}

/// Resultado de procesar ServerHello.
pub enum ClientStep {
    /// HelloRetryRequest: enviar este nuevo ClientHello.
    Retry(Vec<u8>),
    /// Claves de handshake listas; seguir leyendo mensajes cifrados.
    HandshakeKeys,
}

impl ClientHandshake {
    pub fn new(config: TlsClientConfig, server_name: &str) -> ClientHandshake {
        let mut random = [0u8; 32];
        crate::crypto::random_bytes(&mut random);
        let mut session_id = vec![0u8; 32];
        crate::crypto::random_bytes(&mut session_id);
        ClientHandshake {
            config,
            server_name: server_name.trim_end_matches('.').to_ascii_lowercase(),
            random,
            session_id,
            shares: Vec::new(),
            transcript: Vec::new(),
            first_hello: Vec::new(),
            retried: false,
            suite: None,
            group: None,
            schedule: None,
            client_handshake_secret: Vec::new(),
            server_handshake_secret: Vec::new(),
            client_application_secret: Vec::new(),
            server_application_secret: Vec::new(),
            alpn: None,
            quic_transport_parameters: None,
            peer_quic_transport_parameters: None,
            state: ClientState::ServerHello,
            cert_requested: None,
            cert_request_schemes: Vec::new(),
            peer_chain: Vec::new(),
            signature: None,
        }
    }

    pub fn suite(&self) -> Option<CipherSuite> {
        self.suite
    }

    fn build_hello(&mut self, share_groups: &[NamedGroup]) -> Vec<u8> {
        self.shares = share_groups.iter().map(|g| (*g, generate_share(*g))).collect();
        let mut body = Vec::new();
        put_u16(&mut body, LEGACY_VERSION);
        body.extend_from_slice(&self.random);
        body.extend(vec8(&self.session_id));
        let mut suites = Vec::new();
        for s in &self.config.cipher_suites {
            put_u16(&mut suites, s.code());
        }
        body.extend(vec16(&suites));
        body.extend_from_slice(&[1, 0]);
        let mut exts = Vec::new();
        if !self.server_name.is_empty() && self.server_name.parse::<std::net::IpAddr>().is_err() {
            let mut entry = vec![0u8];
            entry.extend(vec16(self.server_name.as_bytes()));
            exts.extend(extension(EXT_SERVER_NAME, &vec16(&entry)));
        }
        let mut groups = Vec::new();
        for g in &self.config.groups {
            put_u16(&mut groups, g.code());
        }
        exts.extend(extension(EXT_SUPPORTED_GROUPS, &vec16(&groups)));
        let mut algs = Vec::new();
        for s in VERIFY_SCHEMES.iter().chain(&[0x0401u16, 0x0501, 0x0601]) {
            put_u16(&mut algs, *s);
        }
        exts.extend(extension(EXT_SIGNATURE_ALGORITHMS, &vec16(&algs)));
        exts.extend(extension(EXT_SUPPORTED_VERSIONS, &vec8(&TLS13.to_be_bytes())));
        exts.extend(extension(EXT_PSK_MODES, &vec8(&[1])));
        let mut ks = Vec::new();
        for (g, s) in &self.shares {
            put_u16(&mut ks, g.code());
            ks.extend(vec16(&s.public));
        }
        exts.extend(extension(EXT_KEY_SHARE, &vec16(&ks)));
        if !self.config.alpn.is_empty() {
            exts.extend(extension(EXT_ALPN, &encode_alpn(&self.config.alpn)));
        }
        if let Some(tp) = &self.quic_transport_parameters {
            exts.extend(extension(EXT_QUIC_TRANSPORT_PARAMETERS, tp));
        }
        body.extend(vec16(&exts));
        handshake_message(CLIENT_HELLO, &body)
    }

    /// Primer ClientHello (con clave para el grupo preferido).
    pub fn client_hello(&mut self) -> Vec<u8> {
        if self.quic_transport_parameters.is_some() {
            // RFC 9001 8.4: QUIC no usa el modo de compatibilidad de TLS 1.3.
            self.session_id.clear();
        }
        let first = self.config.groups.first().copied().unwrap_or(NamedGroup::X25519);
        // Con un grupo poscuantico delante se ofrece tambien el primer
        // clasico (como Chrome y Firefox): un servidor sin ML-KEM contesta
        // sin HelloRetryRequest.
        let mut shares = vec![first];
        if first.is_post_quantum() {
            shares.extend(self.config.groups.iter().copied().find(|g| !g.is_post_quantum()));
        }
        let hello = self.build_hello(&shares);
        self.first_hello = hello.clone();
        hello
    }

    pub fn on_server_hello(&mut self, message: &[u8]) -> TlsResult<ClientStep> {
        let (kind, body) = split_message(message);
        if kind != SERVER_HELLO || self.state != ClientState::ServerHello {
            return Err(TlsError::alert(ALERT_UNEXPECTED_MESSAGE, "expected ServerHello"));
        }
        let mut c = Cursor::new(body, "ServerHello");
        let _ = c.u16()?;
        let random = c.take(32)?;
        let session_id = c.vec8()?;
        let suite = CipherSuite::from_code(c.u16()?)
            .filter(|s| self.config.cipher_suites.contains(s))
            .ok_or_else(|| TlsError::alert(ALERT_ILLEGAL_PARAMETER, "server chose a cipher suite we did not offer"))?;
        if c.u8()? != 0 || session_id != self.session_id.as_slice() {
            return Err(TlsError::alert(ALERT_ILLEGAL_PARAMETER, "invalid ServerHello"));
        }
        let exts = parse_extensions(c.vec16()?, "ServerHello")?;
        c.finish()?;
        let version = exts
            .iter()
            .find(|(k, _)| *k == EXT_SUPPORTED_VERSIONS)
            .map(|(_, b)| b.clone());
        if version.as_deref() != Some(&TLS13.to_be_bytes()[..]) {
            return Err(TlsError::alert(
                ALERT_PROTOCOL_VERSION,
                "server did not negotiate TLS 1.3",
            ));
        }
        if self.suite.is_some_and(|s| s != suite) {
            return Err(TlsError::alert(
                ALERT_ILLEGAL_PARAMETER,
                "cipher suite changed after retry",
            ));
        }
        self.suite = Some(suite);
        let hash = suite.hash();
        let key_share = exts
            .iter()
            .find(|(k, _)| *k == EXT_KEY_SHARE)
            .map(|(_, b)| b.clone())
            .ok_or_else(|| TlsError::alert(ALERT_MISSING_EXTENSION, "missing key_share"))?;

        if random == HRR_RANDOM {
            if self.retried {
                return Err(TlsError::alert(ALERT_UNEXPECTED_MESSAGE, "second HelloRetryRequest"));
            }
            self.retried = true;
            let code = u16::from_be_bytes(
                key_share
                    .get(..2)
                    .ok_or_else(|| TlsError::alert(ALERT_DECODE_ERROR, "malformed key_share"))?
                    .try_into()
                    .unwrap(),
            );
            let group = NamedGroup::from_code(code)
                .filter(|g| self.config.groups.contains(g) && !self.shares.iter().any(|(s, _)| s == g))
                .ok_or_else(|| TlsError::alert(ALERT_ILLEGAL_PARAMETER, "server requested an unusable group"))?;
            self.transcript = handshake_message(MESSAGE_HASH, &hash.digest(&self.first_hello));
            self.transcript.extend_from_slice(message);
            let hello = self.build_hello(&[group]);
            self.transcript.extend_from_slice(&hello);
            return Ok(ClientStep::Retry(hello));
        }
        if !self.retried {
            self.transcript = self.first_hello.clone();
        }
        let mut k = Cursor::new(&key_share, "key_share");
        let code = k.u16()?;
        let server_public = k.vec16()?;
        k.finish()?;
        let (group, secret) =
            self.shares.iter().find(|(g, _)| g.code() == code).ok_or_else(|| {
                TlsError::alert(ALERT_ILLEGAL_PARAMETER, "server key share for a group we did not offer")
            })?;
        let shared = client_shared(*group, secret, server_public)?;
        self.group = Some(*group);
        self.transcript.extend_from_slice(message);
        let schedule = KeySchedule::new(hash, &shared);
        let (c_hs, s_hs) = schedule.handshake_traffic(&self.transcript);
        self.client_handshake_secret = c_hs;
        self.server_handshake_secret = s_hs;
        self.schedule = Some(schedule);
        self.state = ClientState::EncryptedExtensions;
        Ok(ClientStep::HandshakeKeys)
    }

    /// Procesa un mensaje cifrado del servidor. Al llegar Finished devuelve
    /// el vuelo final del cliente (Certificate/CertificateVerify/Finished).
    pub fn on_server_message(&mut self, message: &[u8]) -> TlsResult<Option<Vec<u8>>> {
        let (kind, body) = split_message(message);
        let hash = self.suite.map(|s| s.hash()).unwrap_or(HashAlg::Sha256);
        match (self.state, kind) {
            (ClientState::EncryptedExtensions, ENCRYPTED_EXTENSIONS) => {
                let mut c = Cursor::new(body, "EncryptedExtensions");
                let exts = parse_extensions(c.vec16()?, "EncryptedExtensions")?;
                c.finish()?;
                for (k, b) in exts {
                    match k {
                        EXT_ALPN => {
                            let list = alpn_list(&b)?;
                            if list.len() != 1 || !self.config.alpn.contains(&list[0]) {
                                return Err(TlsError::alert(
                                    ALERT_ILLEGAL_PARAMETER,
                                    "server chose an unoffered ALPN",
                                ));
                            }
                            self.alpn = list.into_iter().next();
                        }
                        EXT_QUIC_TRANSPORT_PARAMETERS => self.peer_quic_transport_parameters = Some(b),
                        _ => {}
                    }
                }
                self.transcript.extend_from_slice(message);
                self.state = ClientState::CertificateOrRequest;
                Ok(None)
            }
            (ClientState::CertificateOrRequest, CERTIFICATE_REQUEST) => {
                let mut c = Cursor::new(body, "CertificateRequest");
                let context = c.vec8()?.to_vec();
                let exts = parse_extensions(c.vec16()?, "CertificateRequest")?;
                c.finish()?;
                if let Some((_, b)) = exts.iter().find(|(k, _)| *k == EXT_SIGNATURE_ALGORITHMS) {
                    let mut s = Cursor::new(b, "signature_algorithms");
                    self.cert_request_schemes = u16_list(s.vec16()?, "signature_algorithms")?;
                }
                self.cert_requested = Some(context);
                self.transcript.extend_from_slice(message);
                self.state = ClientState::Certificate;
                Ok(None)
            }
            (ClientState::CertificateOrRequest | ClientState::Certificate, CERTIFICATE) => {
                let (_, chain) = parse_certificate(body)?;
                if chain.is_empty() {
                    return Err(TlsError::alert(ALERT_DECODE_ERROR, "server sent no certificate"));
                }
                if !self.config.insecure_skip_verify {
                    self.config
                        .trust()
                        .verify_server(&chain, &self.server_name, now())
                        .map_err(cert_alert)?;
                }
                self.peer_chain = chain;
                self.transcript.extend_from_slice(message);
                self.state = ClientState::CertificateVerify;
                Ok(None)
            }
            (ClientState::CertificateVerify, CERTIFICATE_VERIFY) => {
                let th = hash.digest(&self.transcript);
                self.signature = Some(verify_certificate_verify(
                    &self.peer_chain[0].public_key,
                    body,
                    &th,
                    true,
                )?);
                self.transcript.extend_from_slice(message);
                self.state = ClientState::Finished;
                Ok(None)
            }
            (ClientState::Finished, FINISHED) => {
                let schedule = self.schedule.as_ref().unwrap();
                let expected = schedule.finished(&self.server_handshake_secret, &self.transcript);
                if !crate::crypto::constant_time_eq(&expected, body) {
                    return Err(TlsError::alert(ALERT_DECRYPT_ERROR, "server Finished does not verify"));
                }
                self.transcript.extend_from_slice(message);
                let (c_ap, s_ap) = schedule.application_traffic(&self.transcript);
                self.client_application_secret = c_ap;
                self.server_application_secret = s_ap;
                let mut flight = Vec::new();
                if let Some(context) = self.cert_requested.clone() {
                    match &self.config.client_certificate {
                        Some((chain, key)) => {
                            let scheme = choose_scheme(key, &self.cert_request_schemes).ok_or_else(|| {
                                TlsError::alert(ALERT_HANDSHAKE_FAILURE, "server does not accept our client key")
                            })?;
                            let cert = build_certificate(chain, &context);
                            self.transcript.extend_from_slice(&cert);
                            flight.extend(cert);
                            let content = certificate_verify_content(&hash.digest(&self.transcript), false);
                            let sig = key
                                .sign(scheme, &content)
                                .map_err(|e| TlsError::alert(ALERT_INTERNAL_ERROR, e.0))?;
                            let mut cv = scheme.tls_scheme().to_be_bytes().to_vec();
                            cv.extend(vec16(&sig));
                            let cv = handshake_message(CERTIFICATE_VERIFY, &cv);
                            self.transcript.extend_from_slice(&cv);
                            flight.extend(cv);
                        }
                        None => {
                            let cert = build_certificate(&[], &context);
                            self.transcript.extend_from_slice(&cert);
                            flight.extend(cert);
                        }
                    }
                }
                let schedule = self.schedule.as_ref().unwrap();
                let fin = handshake_message(
                    FINISHED,
                    &schedule.finished(&self.client_handshake_secret, &self.transcript),
                );
                self.transcript.extend_from_slice(&fin);
                flight.extend(fin);
                self.state = ClientState::Done;
                Ok(Some(flight))
            }
            _ => Err(TlsError::alert(
                ALERT_UNEXPECTED_MESSAGE,
                "unexpected handshake message",
            )),
        }
    }

    pub fn info(&self) -> TlsInfo {
        TlsInfo {
            version: "TLSv1.3",
            cipher_suite: self.suite.unwrap_or(CipherSuite::Aes128GcmSha256),
            group: self.group.unwrap_or(NamedGroup::X25519),
            alpn: self.alpn.as_ref().map(|p| String::from_utf8_lossy(p).into_owned()),
            server_name: Some(self.server_name.clone()),
            peer_certificates: self.peer_chain.clone(),
            signature: self.signature,
        }
    }
}

// ------------------------------------------------------- capa de registros

/// E/S de registros durante el handshake (bloqueante).
struct RecordIo {
    tcp: TcpStream,
    inbuf: Vec<u8>,
    read_keys: Option<RecordKeys>,
    write_keys: Option<RecordKeys>,
    /// Bytes de handshake recibidos y aun no consumidos.
    pending: Vec<u8>,
    ccs_allowed: bool,
}

impl RecordIo {
    fn new(tcp: TcpStream) -> RecordIo {
        RecordIo {
            tcp,
            inbuf: Vec::new(),
            read_keys: None,
            write_keys: None,
            pending: Vec::new(),
            ccs_allowed: true,
        }
    }

    fn fill(&mut self, need: usize) -> TlsResult<()> {
        let mut chunk = [0u8; 16 * 1024 + 512];
        while self.inbuf.len() < need {
            let n = match self.tcp.read(&mut chunk) {
                Ok(n) => n,
                Err(e) if e.kind() == io::ErrorKind::Interrupted => continue,
                Err(e) => return Err(e.into()),
            };
            if n == 0 {
                return Err(TlsError::Io(io::Error::new(
                    io::ErrorKind::UnexpectedEof,
                    "connection closed during the TLS handshake",
                )));
            }
            self.inbuf.extend_from_slice(&chunk[..n]);
        }
        Ok(())
    }

    /// Siguiente registro (descifrado si ya hay claves).
    fn read_record(&mut self) -> TlsResult<(u8, Vec<u8>)> {
        loop {
            self.fill(5)?;
            let header: [u8; 5] = self.inbuf[..5].try_into().unwrap();
            let len = u16::from_be_bytes([header[3], header[4]]) as usize;
            // Antes de esperar el cuerpo: un cliente HTTP en claro ("GET /")
            // no debe quedarse colgado esperando 8 KB que nunca llegaran.
            if !(CONTENT_CHANGE_CIPHER_SPEC..=CONTENT_APPLICATION_DATA).contains(&header[0]) || header[1] != 3 {
                return Err(TlsError::alert(
                    ALERT_DECODE_ERROR,
                    "not a TLS record (plain HTTP on a TLS port?)",
                ));
            }
            if len > MAX_CIPHERTEXT {
                return Err(TlsError::alert(ALERT_RECORD_OVERFLOW, "record too large"));
            }
            self.fill(5 + len)?;
            let payload = self.inbuf[5..5 + len].to_vec();
            self.inbuf.drain(..5 + len);
            match header[0] {
                CONTENT_CHANGE_CIPHER_SPEC => {
                    // Compatibilidad con middleboxes: un CCS en claro se ignora.
                    if !self.ccs_allowed || payload != [1] {
                        return Err(TlsError::alert(ALERT_UNEXPECTED_MESSAGE, "unexpected ChangeCipherSpec"));
                    }
                    continue;
                }
                CONTENT_ALERT if payload.len() == 2 => {
                    return Err(TlsError::PeerAlert(payload.get(1).copied().unwrap_or(0)));
                }
                CONTENT_APPLICATION_DATA if self.read_keys.is_some() => {
                    let (kind, data) = self.read_keys.as_mut().unwrap().open(&header, payload)?;
                    if kind == CONTENT_ALERT {
                        return Err(TlsError::PeerAlert(data.get(1).copied().unwrap_or(0)));
                    }
                    return Ok((kind, data));
                }
                CONTENT_HANDSHAKE if self.read_keys.is_none() => {
                    if payload.is_empty() {
                        return Err(TlsError::alert(ALERT_DECODE_ERROR, "empty handshake record"));
                    }
                    return Ok((CONTENT_HANDSHAKE, payload));
                }
                _ => return Err(TlsError::alert(ALERT_UNEXPECTED_MESSAGE, "unexpected record type")),
            }
        }
    }

    /// Siguiente mensaje de handshake completo (cabecera incluida).
    fn read_message(&mut self) -> TlsResult<Vec<u8>> {
        loop {
            if self.pending.len() >= 4 {
                let len =
                    ((self.pending[1] as usize) << 16) | ((self.pending[2] as usize) << 8) | self.pending[3] as usize;
                if len > MAX_HANDSHAKE_MESSAGE {
                    return Err(TlsError::alert(ALERT_DECODE_ERROR, "handshake message too large"));
                }
                if self.pending.len() >= 4 + len {
                    let msg: Vec<u8> = self.pending.drain(..4 + len).collect();
                    return Ok(msg);
                }
            }
            let (kind, data) = self.read_record()?;
            if kind != CONTENT_HANDSHAKE {
                return Err(TlsError::alert(
                    ALERT_UNEXPECTED_MESSAGE,
                    "expected a handshake message",
                ));
            }
            self.pending.extend_from_slice(&data);
        }
    }

    /// Un cambio de claves no puede caer en mitad de un mensaje (RFC 8446 5.1).
    fn ensure_boundary(&self) -> TlsResult<()> {
        if self.pending.is_empty() {
            Ok(())
        } else {
            Err(TlsError::alert(
                ALERT_UNEXPECTED_MESSAGE,
                "data left over at a key change",
            ))
        }
    }

    fn records(&mut self, content_type: u8, data: &[u8], out: &mut Vec<u8>) {
        for chunk in data.chunks(MAX_PLAINTEXT) {
            match &mut self.write_keys {
                Some(k) => k.seal(content_type, chunk, out),
                None => {
                    out.extend_from_slice(&[content_type, 0x03, 0x03]);
                    put_u16(out, chunk.len() as u16);
                    out.extend_from_slice(chunk);
                }
            }
        }
    }

    fn send_alert(&mut self, alert: u8) {
        let mut out = Vec::new();
        self.records(CONTENT_ALERT, &[2, alert], &mut out);
        let _ = self.tcp.write_all(&out);
    }
}

// -------------------------------------------------------------- TlsStream

struct ReadHalf {
    tcp: TcpStream,
    inbuf: Vec<u8>,
    keys: RecordKeys,
    plain: Vec<u8>,
    pos: usize,
    pending_handshake: Vec<u8>,
    eof: bool,
}

struct WriteHalf {
    tcp: TcpStream,
    keys: RecordKeys,
    closed: bool,
    out: Vec<u8>,
}

/// Conexion TLS establecida. Clonable: lectura y escritura tienen claves y
/// cerrojos separados, asi un hilo puede leer mientras otro escribe.
pub struct TlsStream {
    tcp: TcpStream,
    read: Arc<Mutex<ReadHalf>>,
    write: Arc<Mutex<WriteHalf>>,
    info: Arc<TlsInfo>,
}

fn lock<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    m.lock().unwrap_or_else(|p| p.into_inner())
}

impl TlsStream {
    fn from_io(io: RecordIo, read_keys: RecordKeys, write_keys: RecordKeys, info: TlsInfo) -> io::Result<TlsStream> {
        let r = io.tcp.try_clone()?;
        let w = io.tcp.try_clone()?;
        Ok(TlsStream {
            tcp: io.tcp,
            read: Arc::new(Mutex::new(ReadHalf {
                tcp: r,
                inbuf: io.inbuf,
                keys: read_keys,
                plain: Vec::new(),
                pos: 0,
                pending_handshake: io.pending,
                eof: false,
            })),
            write: Arc::new(Mutex::new(WriteHalf {
                tcp: w,
                keys: write_keys,
                closed: false,
                out: Vec::new(),
            })),
            info: Arc::new(info),
        })
    }

    pub fn info(&self) -> &Arc<TlsInfo> {
        &self.info
    }

    pub fn get_ref(&self) -> &TcpStream {
        &self.tcp
    }

    pub fn try_clone(&self) -> io::Result<TlsStream> {
        Ok(TlsStream {
            tcp: self.tcp.try_clone()?,
            read: Arc::clone(&self.read),
            write: Arc::clone(&self.write),
            info: Arc::clone(&self.info),
        })
    }

    pub fn peer_addr(&self) -> io::Result<SocketAddr> {
        self.tcp.peer_addr()
    }

    pub fn set_read_timeout(&self, t: Option<Duration>) -> io::Result<()> {
        self.tcp.set_read_timeout(t)
    }

    pub fn set_write_timeout(&self, t: Option<Duration>) -> io::Result<()> {
        self.tcp.set_write_timeout(t)
    }

    pub fn set_nodelay(&self, v: bool) -> io::Result<()> {
        self.tcp.set_nodelay(v)
    }

    /// Envia close_notify (una vez) antes de cerrar la escritura.
    pub fn shutdown(&self, how: Shutdown) -> io::Result<()> {
        if how != Shutdown::Read {
            let mut w = lock(&self.write);
            if !w.closed {
                w.closed = true;
                let mut out = Vec::new();
                w.keys.seal(CONTENT_ALERT, &[1, ALERT_CLOSE_NOTIFY], &mut out);
                let _ = w.tcp.write_all(&out);
            }
        }
        self.tcp.shutdown(how)
    }

    fn handle_post_handshake(&self, r: &mut ReadHalf) -> io::Result<()> {
        while r.pending_handshake.len() >= 4 {
            let p = &r.pending_handshake;
            let len = ((p[1] as usize) << 16) | ((p[2] as usize) << 8) | p[3] as usize;
            if len > MAX_HANDSHAKE_MESSAGE {
                return Err(TlsError::alert(ALERT_DECODE_ERROR, "handshake message too large").into());
            }
            if p.len() < 4 + len {
                break;
            }
            let msg: Vec<u8> = r.pending_handshake.drain(..4 + len).collect();
            match msg[0] {
                NEW_SESSION_TICKET => {} // sin reanudacion: se ignora
                KEY_UPDATE if len == 1 => {
                    if !r.pending_handshake.is_empty() {
                        return Err(
                            TlsError::alert(ALERT_UNEXPECTED_MESSAGE, "KeyUpdate not at a record boundary").into(),
                        );
                    }
                    r.keys = r.keys.updated();
                    if msg[4] == 1 {
                        let mut w = lock(&self.write);
                        let mut out = Vec::new();
                        w.keys
                            .seal(CONTENT_HANDSHAKE, &handshake_message(KEY_UPDATE, &[0]), &mut out);
                        w.keys = w.keys.updated();
                        w.tcp.write_all(&out)?;
                    }
                }
                _ => {
                    return Err(TlsError::alert(ALERT_UNEXPECTED_MESSAGE, "unexpected post-handshake message").into());
                }
            }
        }
        Ok(())
    }
}

impl Read for TlsStream {
    fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        let read = Arc::clone(&self.read);
        let mut r = lock(&read);
        loop {
            if r.pos < r.plain.len() {
                let n = buf.len().min(r.plain.len() - r.pos);
                buf[..n].copy_from_slice(&r.plain[r.pos..r.pos + n]);
                r.pos += n;
                if r.pos == r.plain.len() {
                    r.plain.clear();
                    r.pos = 0;
                }
                return Ok(n);
            }
            if r.eof || buf.is_empty() {
                return Ok(0);
            }
            // Registro completo en el buffer?
            if r.inbuf.len() >= 5 {
                let header: [u8; 5] = r.inbuf[..5].try_into().unwrap();
                let len = u16::from_be_bytes([header[3], header[4]]) as usize;
                if len > MAX_CIPHERTEXT {
                    return Err(TlsError::alert(ALERT_RECORD_OVERFLOW, "record too large").into());
                }
                if r.inbuf.len() >= 5 + len {
                    let payload = r.inbuf[5..5 + len].to_vec();
                    r.inbuf.drain(..5 + len);
                    if header[0] == CONTENT_CHANGE_CIPHER_SPEC {
                        continue;
                    }
                    if header[0] != CONTENT_APPLICATION_DATA {
                        return Err(TlsError::alert(ALERT_UNEXPECTED_MESSAGE, "unexpected record type").into());
                    }
                    let (kind, data) = r.keys.open(&header, payload)?;
                    match kind {
                        CONTENT_APPLICATION_DATA => {
                            r.plain = data;
                            r.pos = 0;
                        }
                        CONTENT_ALERT => {
                            if data.get(1) == Some(&ALERT_CLOSE_NOTIFY) {
                                r.eof = true;
                                return Ok(0);
                            }
                            return Err(TlsError::PeerAlert(data.get(1).copied().unwrap_or(0)).into());
                        }
                        CONTENT_HANDSHAKE => {
                            r.pending_handshake.extend_from_slice(&data);
                            self.handle_post_handshake(&mut r)?;
                        }
                        _ => return Err(TlsError::alert(ALERT_UNEXPECTED_MESSAGE, "unexpected content type").into()),
                    }
                    continue;
                }
            }
            let mut chunk = [0u8; 16 * 1024 + 512];
            let n = r.tcp.read(&mut chunk)?;
            if n == 0 {
                // Cierre TCP sin close_notify: se trata como fin del flujo;
                // HTTP ya delimita sus mensajes.
                r.eof = true;
                return Ok(0);
            }
            r.inbuf.extend_from_slice(&chunk[..n]);
        }
    }
}

impl Write for TlsStream {
    fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
        self.write_all(buf)?;
        Ok(buf.len())
    }

    fn write_all(&mut self, buf: &[u8]) -> io::Result<()> {
        self.write_shared(buf)
    }

    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}

impl TlsStream {
    /// Todo el bufer sale en registros de 16 KiB con una sola escritura.
    pub fn write_shared(&self, buf: &[u8]) -> io::Result<()> {
        let mut w = lock(&self.write);
        if w.closed {
            return Err(io::Error::new(io::ErrorKind::BrokenPipe, "TLS stream is closed"));
        }
        let mut out = std::mem::take(&mut w.out);
        out.clear();
        for chunk in buf.chunks(MAX_PLAINTEXT) {
            w.keys.seal(CONTENT_APPLICATION_DATA, chunk, &mut out);
        }
        let res = w.tcp.write_all(&out);
        w.out = out;
        res
    }
}

// ------------------------------------------------------------ conduccion

fn fail_handshake<T>(io: &mut RecordIo, e: TlsError) -> TlsResult<T> {
    if let TlsError::Alert { alert, .. } = &e {
        io.send_alert(*alert);
    }
    Err(e)
}

/// Handshake de servidor sobre una conexion TCP ya aceptada.
pub fn accept(tcp: TcpStream, config: Arc<TlsServerConfig>) -> TlsResult<TlsStream> {
    let mut io = RecordIo::new(tcp);
    let mut hs = ServerHandshake::new(config);
    match server_handshake(&mut io, &mut hs) {
        Ok(()) => {}
        Err(e) => {
            // HTTP en claro al puerto TLS: una respuesta legible en vez de una alerta binaria.
            let head = &io.inbuf[..io.inbuf.len().min(8)];
            if head.len() >= 4 && head.iter().take_while(|b| b.is_ascii_uppercase()).count() >= 3 {
                let body = "This server only speaks HTTPS.\n";
                let reply = format!(
                    "HTTP/1.1 400 Bad Request\r\nContent-Type: text/plain\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
                    body.len()
                );
                let _ = io.tcp.write_all(reply.as_bytes());
                return Err(e);
            }
            return fail_handshake(&mut io, e);
        }
    }
    let suite = hs.suite().unwrap();
    let read_keys = RecordKeys::new(suite, &hs.client_application_secret);
    let write_keys = RecordKeys::new(suite, &hs.server_application_secret);
    let info = hs.info();
    Ok(TlsStream::from_io(io, read_keys, write_keys, info)?)
}

fn server_handshake(io: &mut RecordIo, hs: &mut ServerHandshake) -> TlsResult<()> {
    let first = io.read_message()?;
    let flight = match hs.on_client_hello(&first)? {
        ServerFlight::Retry(hrr) => {
            let mut out = Vec::new();
            io.records(CONTENT_HANDSHAKE, &hrr, &mut out);
            if !hs.hello.session_id.is_empty() {
                out.extend_from_slice(&[CONTENT_CHANGE_CIPHER_SPEC, 3, 3, 0, 1, 1]);
            }
            io.tcp.write_all(&out)?;
            io.ensure_boundary()?;
            let second = io.read_message()?;
            match hs.on_client_hello(&second)? {
                ServerFlight::Retry(_) => unreachable!("only one retry"),
                f => f,
            }
        }
        f => f,
    };
    io.ensure_boundary()?;
    let ServerFlight::Hello {
        server_hello,
        encrypted,
    } = flight
    else {
        unreachable!()
    };
    let suite = hs.suite().unwrap();
    let mut out = Vec::new();
    io.records(CONTENT_HANDSHAKE, &server_hello, &mut out);
    if !hs.hello.session_id.is_empty() && !hs.retried {
        out.extend_from_slice(&[CONTENT_CHANGE_CIPHER_SPEC, 3, 3, 0, 1, 1]);
    }
    io.write_keys = Some(RecordKeys::new(suite, &hs.server_handshake_secret));
    io.records(CONTENT_HANDSHAKE, &encrypted, &mut out);
    io.tcp.write_all(&out)?;
    io.read_keys = Some(RecordKeys::new(suite, &hs.client_handshake_secret));
    loop {
        let msg = io.read_message()?;
        if hs.on_client_message(&msg)? {
            break;
        }
    }
    io.ensure_boundary()?;
    io.write_keys = Some(RecordKeys::new(suite, &hs.server_application_secret));
    Ok(())
}

/// Handshake de cliente: verifica la cadena para `server_name`.
pub fn connect(tcp: TcpStream, server_name: &str, config: TlsClientConfig) -> TlsResult<TlsStream> {
    let mut io = RecordIo::new(tcp);
    let mut hs = ClientHandshake::new(config, server_name);
    if let Err(e) = client_handshake(&mut io, &mut hs) {
        return fail_handshake(&mut io, e);
    }
    let suite = hs.suite().unwrap();
    let read_keys = RecordKeys::new(suite, &hs.server_application_secret);
    let write_keys = RecordKeys::new(suite, &hs.client_application_secret);
    let info = hs.info();
    Ok(TlsStream::from_io(io, read_keys, write_keys, info)?)
}

fn client_handshake(io: &mut RecordIo, hs: &mut ClientHandshake) -> TlsResult<()> {
    let hello = hs.client_hello();
    let mut out = Vec::new();
    io.records(CONTENT_HANDSHAKE, &hello, &mut out);
    io.tcp.write_all(&out)?;
    let mut sent_ccs = false;
    loop {
        let msg = io.read_message()?;
        match hs.on_server_hello(&msg)? {
            ClientStep::Retry(hello2) => {
                io.ensure_boundary()?;
                let mut out = vec![CONTENT_CHANGE_CIPHER_SPEC, 3, 3, 0, 1, 1];
                sent_ccs = true;
                io.records(CONTENT_HANDSHAKE, &hello2, &mut out);
                io.tcp.write_all(&out)?;
            }
            ClientStep::HandshakeKeys => break,
        }
    }
    io.ensure_boundary()?;
    let suite = hs.suite().unwrap();
    io.read_keys = Some(RecordKeys::new(suite, &hs.server_handshake_secret));
    // Desde aqui las alertas propias ya van cifradas.
    io.write_keys = Some(RecordKeys::new(suite, &hs.client_handshake_secret));
    let flight = loop {
        let msg = io.read_message()?;
        if let Some(flight) = hs.on_server_message(&msg)? {
            break flight;
        }
    };
    io.ensure_boundary()?;
    let mut out = Vec::new();
    if !sent_ccs {
        out.extend_from_slice(&[CONTENT_CHANGE_CIPHER_SPEC, 3, 3, 0, 1, 1]);
    }
    io.records(CONTENT_HANDSHAKE, &flight, &mut out);
    io.tcp.write_all(&out)?;
    io.ccs_allowed = false;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::x509::{issue_certificate, CertificateParams, Name, OID_CLIENT_AUTH, OID_SERVER_AUTH};
    use std::net::TcpListener;

    fn pki(key: PrivateKey) -> (Certificate, Certificate, PrivateKey) {
        pki_with(PrivateKey::generate_ec(), key)
    }

    fn pki_with(ca_key: PrivateKey, key: PrivateKey) -> (Certificate, Certificate, PrivateKey) {
        let t = now();
        let ca_params = CertificateParams {
            subject: Name::build("Test CA", None, None).unwrap(),
            not_before: t - 60,
            not_after: t + 3600,
            is_ca: true,
            path_len: Some(0),
            key_usage: vec![true, false, false, false, false, true, true],
            ext_key_usage: vec![],
            dns_names: vec![],
            ip_addresses: vec![],
        };
        let ca = issue_certificate(&ca_params, &ca_key.public_key(), None, Some(&ca_key)).unwrap();
        let leaf_params = CertificateParams {
            subject: Name::build("localhost", None, None).unwrap(),
            is_ca: false,
            path_len: None,
            key_usage: vec![true],
            ext_key_usage: vec![OID_SERVER_AUTH, OID_CLIENT_AUTH],
            dns_names: vec!["localhost".into()],
            ip_addresses: vec![],
            ..ca_params
        };
        let leaf = issue_certificate(&leaf_params, &key.public_key(), Some((&ca, &ca_key)), None).unwrap();
        (ca, leaf, key)
    }

    fn roundtrip(server_cfg: TlsServerConfig, client_cfg: TlsClientConfig) -> (TlsInfo, TlsInfo) {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let cfg = Arc::new(server_cfg);
        let server = std::thread::spawn(move || {
            let (tcp, _) = listener.accept().unwrap();
            let mut s = accept(tcp, cfg).unwrap();
            let mut buf = vec![0u8; 100_000];
            let mut got = 0;
            while got < buf.len() {
                let n = s.read(&mut buf[got..]).unwrap();
                assert!(n > 0);
                got += n;
            }
            s.write_all(&buf).unwrap();
            let info = (**s.info()).clone();
            s.shutdown(Shutdown::Both).ok();
            info
        });
        let tcp = TcpStream::connect(addr).unwrap();
        let mut c = connect(tcp, "localhost", client_cfg).unwrap();
        let data: Vec<u8> = (0..100_000u32).map(|i| (i * 7) as u8).collect();
        c.write_all(&data).unwrap();
        let mut back = Vec::new();
        c.read_to_end(&mut back).unwrap();
        assert_eq!(back, data);
        ((**c.info()).clone(), server.join().unwrap())
    }

    #[test]
    fn post_quantum_groups_and_policies() {
        let (ca, leaf, key) = pki(PrivateKey::generate_ec());
        let trust = CertificateTrust::new(vec![ca]);
        let server_cfg = TlsServerConfig::new(vec![leaf], key).unwrap();
        // Por defecto (hibrido en ambos lados): X25519MLKEM768.
        let (ci, si) = roundtrip(server_cfg.clone(), TlsClientConfig::with_trust(trust.clone()));
        assert_eq!(ci.group, NamedGroup::X25519MlKem768);
        assert_eq!(si.group, NamedGroup::X25519MlKem768);
        assert!(ci.post_quantum() && si.post_quantum());
        assert_eq!(
            si.to_json().get("key_exchange").and_then(|j| j.as_str()),
            Some("X25519MLKEM768")
        );
        assert_eq!(si.to_json().get("post_quantum"), Some(&crate::json::Json::Bool(true)));

        // Cada grupo por separado (el servidor acepta todos).
        for group in KeyExchange::Hybrid.groups() {
            let mut client = TlsClientConfig::with_trust(trust.clone());
            client.groups = vec![group];
            let (ci, si) = roundtrip(server_cfg.clone(), client);
            assert_eq!((ci.group, si.group), (group, group));
            assert_eq!(si.post_quantum(), group.is_post_quantum());
        }

        // Servidor clasico: el cliente hibrido ya ofrecio x25519, sin HRR.
        let mut classical = server_cfg.clone();
        classical.groups = KeyExchange::Classical.groups();
        let (ci, _) = roundtrip(classical.clone(), TlsClientConfig::with_trust(trust.clone()));
        assert_eq!(ci.group, NamedGroup::X25519);

        // Cliente "pq" contra servidor clasico: no hay grupo comun.
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let cfg = Arc::new(classical);
        let server = std::thread::spawn(move || {
            let (tcp, _) = listener.accept().unwrap();
            accept(tcp, cfg).map(|_| ()).unwrap_err().to_string()
        });
        let mut client = TlsClientConfig::with_trust(trust);
        client.groups = KeyExchange::PostQuantum.groups();
        let err = connect(TcpStream::connect(addr).unwrap(), "localhost", client)
            .map(|_| ())
            .unwrap_err();
        assert!(err.to_string().contains("handshake_failure"), "{err}");
        assert!(server.join().unwrap().contains("no common key exchange group"));
        assert_eq!(KeyExchange::parse("PQ"), Some(KeyExchange::PostQuantum));

        // Clave ML-KEM corrupta (coeficiente sin reducir): illegal_parameter.
        let mut share = generate_share(NamedGroup::X25519MlKem768).public;
        share[0] = 0xff;
        share[1] |= 0x0f;
        let err = server_share(NamedGroup::X25519MlKem768, &share).unwrap_err();
        assert!(err.to_string().contains("ML-KEM"), "{err}");
        assert!(server_share(NamedGroup::X25519MlKem768, &share[1..]).is_err());
    }

    #[test]
    fn ml_dsa_certificates_and_signatures() {
        use crate::mldsa::{ML_DSA_44, ML_DSA_65, ML_DSA_87};
        // Cadena completamente poscuantica: CA ML-DSA-87, hojas de cada nivel.
        let ca_key = PrivateKey::generate_mldsa(ML_DSA_87);
        for (dsa, alg) in [
            (ML_DSA_44, SignatureAlgorithm::MlDsa44),
            (ML_DSA_65, SignatureAlgorithm::MlDsa65),
            (ML_DSA_87, SignatureAlgorithm::MlDsa87),
        ] {
            let (ca, leaf, key) = pki_with(ca_key.clone(), PrivateKey::generate_mldsa(dsa));
            assert_eq!(ca.signature_algorithm, SignatureAlgorithm::MlDsa87);
            assert_eq!(leaf.signature_algorithm, SignatureAlgorithm::MlDsa87);
            let trust = CertificateTrust::new(vec![ca]);
            let server_cfg = TlsServerConfig::new(vec![leaf.clone()], key.clone()).unwrap();
            let (ci, si) = roundtrip(server_cfg, TlsClientConfig::with_trust(trust.clone()));
            assert_eq!((ci.signature, si.signature), (Some(alg), Some(alg)));
            assert!(ci.post_quantum() && ci.post_quantum_authentication());
            assert_eq!(ci.to_json().get("signature").and_then(|j| j.as_str()), Some(dsa.name));

            // mTLS: el cliente firma con ML-DSA y el servidor lo verifica.
            let srv = TlsServerConfig::new(vec![leaf.clone()], key.clone())
                .unwrap()
                .client_auth(trust.clone(), true);
            let client = TlsClientConfig::with_trust(trust).client_certificate(vec![leaf], key);
            let (_, si) = roundtrip(srv, client);
            assert_eq!(si.peer_certificates[0].public_key.kind(), dsa.name);
        }

        // Un cliente que no ofrece ML-DSA no puede hablar con este servidor.
        let (ca, leaf, key) = pki_with(ca_key, PrivateKey::generate_mldsa(ML_DSA_65));
        assert!(choose_scheme(&key, &[0x0403, 0x0804]).is_none());
        assert_eq!(
            choose_scheme(&key, &[0x0904, 0x0905]),
            Some(SignatureAlgorithm::MlDsa65)
        );
        // Una firma ML-DSA-65 presentada como ML-DSA-44 no verifica.
        let pk = leaf.public_key.clone();
        let sig = key.sign(SignatureAlgorithm::MlDsa65, b"msg").unwrap();
        assert!(pk.verify(SignatureAlgorithm::MlDsa65, b"msg", &sig));
        assert!(!pk.verify(SignatureAlgorithm::MlDsa44, b"msg", &sig));
        assert!(key.sign(SignatureAlgorithm::MlDsa44, b"msg").is_err());
        assert!(ca.is_signed_by(&ca.public_key));
    }

    #[test]
    fn handshake_suites_groups_retry_and_mtls() {
        let (ca, leaf, key) = pki(PrivateKey::generate_ec());
        let trust = CertificateTrust::new(vec![ca.clone()]);
        let server_cfg = TlsServerConfig::new(vec![leaf.clone()], key.clone()).unwrap();
        for suite in [
            CipherSuite::Aes128GcmSha256,
            CipherSuite::Aes256GcmSha384,
            CipherSuite::ChaCha20Poly1305Sha256,
        ] {
            let mut client = TlsClientConfig::with_trust(trust.clone()).alpn(&["h2"]);
            client.cipher_suites = vec![suite];
            let (ci, si) = roundtrip(server_cfg.clone(), client);
            assert_eq!((ci.cipher_suite, si.cipher_suite), (suite, suite));
            assert_eq!(ci.alpn.as_deref(), Some("h2"));
            assert_eq!(si.server_name.as_deref(), Some("localhost"));
        }
        // HelloRetryRequest: el cliente adelanta X25519, el servidor solo P-384.
        let mut srv = server_cfg.clone();
        srv.groups = vec![NamedGroup::Secp384r1];
        let (ci, _) = roundtrip(srv, TlsClientConfig::with_trust(trust.clone()));
        assert_eq!(ci.group, NamedGroup::Secp384r1);
        // mTLS obligatorio con una clave Ed25519 de cliente.
        let (_, client_leaf, client_key) = pki(PrivateKey::Ed25519(ec::Ed25519PrivateKey::generate()));
        let srv = TlsServerConfig::new(vec![leaf], key)
            .unwrap()
            .client_auth(CertificateTrust::new(vec![client_leaf.clone()]), true);
        let client = TlsClientConfig::with_trust(trust).client_certificate(vec![client_leaf], client_key);
        let (_, si) = roundtrip(srv, client);
        assert_eq!(si.peer_certificates.len(), 1);
    }

    #[test]
    fn untrusted_server_is_rejected() {
        let (_, leaf, key) = pki(PrivateKey::generate_ec());
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let cfg = Arc::new(TlsServerConfig::new(vec![leaf], key).unwrap());
        let server = std::thread::spawn(move || {
            let (tcp, _) = listener.accept().unwrap();
            accept(tcp, cfg).err().map(|e| e.to_string())
        });
        let err = connect(
            TcpStream::connect(addr).unwrap(),
            "localhost",
            TlsClientConfig::with_trust(CertificateTrust::default()),
        )
        .err()
        .unwrap();
        assert!(err.to_string().contains("unknown_ca"), "{err}");
        assert!(server.join().unwrap().unwrap().contains("unknown_ca"));
    }
}
