//! Transporte QUIC para HTTP/3 (RFC 9000, RFC 9001, RFC 9002).
//!
//! QUIC lleva sobre UDP lo que TCP y TLS hacian por separado: streams,
//! recuperacion de perdidas, control de flujo y cifrado forman un solo
//! protocolo. Los mensajes de handshake TLS no viajan en registros TLS sino en
//! frames CRYPTO, y las claves de proteccion de paquetes salen del key schedule
//! de TLS 1.3. Por eso este modulo reutiliza los handshakes de [`crate::tls`]
//! (independientes del transporte).
//!
//! | Modulo | Contenido |
//! |--------|-----------|
//! | [`varint`] | enteros de longitud variable (RFC 9000 16) |
//! | [`crypto`] | claves iniciales, proteccion de paquetes y de cabecera, Retry |
//! | [`packet`] | cabeceras larga y corta, numeros de paquete |
//! | [`frames`] | todos los frames de RFC 9000 |
//! | [`recovery`] | deteccion de perdidas, RTT, PTO y control de congestion NewReno |
//! | [`address`] | validacion de direcciones, tokens y antiamplificacion |
//! | [`connection`] | `QuicConnection`: maquina de estados de servidor y cliente |

pub mod address;
pub mod connection;
pub mod crypto;
pub mod frames;
pub mod packet;
pub mod recovery;
pub mod varint;

pub use connection::{QuicConfig, QuicConnection, QuicSender, StreamEvent};
pub use varint::{decode_varint, encode_varint, varint_length, MAX_VARINT};

use std::sync::OnceLock;
use std::time::Instant;

/// Error al decodificar un paquete, un frame o un varint.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct QuicError(pub String);

impl QuicError {
    pub fn new(message: impl Into<String>) -> QuicError {
        QuicError(message.into())
    }
}

impl std::fmt::Display for QuicError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for QuicError {}

pub type QuicResult<T> = Result<T, QuicError>;

/// Segundos monotonicos desde el primer uso (como `time.monotonic()`).
pub fn now() -> f64 {
    static START: OnceLock<Instant> = OnceLock::new();
    START.get_or_init(Instant::now).elapsed().as_secs_f64()
}

/// Nivel de cifrado y espacio de numeros de paquete.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum Level {
    Initial,
    Handshake,
    Application,
}

impl Level {
    pub const ALL: [Level; 3] = [Level::Initial, Level::Handshake, Level::Application];

    pub fn index(self) -> usize {
        self as usize
    }

    pub fn name(self) -> &'static str {
        match self {
            Level::Initial => "initial",
            Level::Handshake => "handshake",
            Level::Application => "application",
        }
    }
}

/// PKI de prueba: CA y hoja para `localhost` / 127.0.0.1.
#[cfg(test)]
pub(crate) mod testutil {
    use crate::tls::{TlsClientConfig, TlsServerConfig};
    use crate::x509::{
        issue_certificate, Certificate, CertificateParams, CertificateTrust, Name, PrivateKey, OID_CLIENT_AUTH,
        OID_SERVER_AUTH,
    };
    use std::sync::Arc;

    pub fn pki(key: PrivateKey) -> (Certificate, Certificate, PrivateKey) {
        let ca_key = PrivateKey::generate_ec();
        let t = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_secs() as i64;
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
            ip_addresses: vec!["127.0.0.1".parse().unwrap()],
            ..ca_params
        };
        let leaf = issue_certificate(&leaf_params, &key.public_key(), Some((&ca, &ca_key)), None).unwrap();
        (ca, leaf, key)
    }

    /// Configuraciones h3 de servidor y cliente que confian entre si.
    pub fn configs(key: PrivateKey) -> (Arc<TlsServerConfig>, TlsClientConfig) {
        let (ca, leaf, key) = pki(key);
        let server = TlsServerConfig::new(vec![leaf], key).unwrap().alpn(&["h3"]);
        let mut trust = CertificateTrust::default();
        trust.add(ca);
        let client = TlsClientConfig::with_trust(trust).alpn(&["h3"]);
        (Arc::new(server), client)
    }
}
