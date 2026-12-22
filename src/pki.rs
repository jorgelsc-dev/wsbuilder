//! Autoridad certificadora, emision y rotacion de material TLS.
//!
//! El TLS es propio: el material se usa directamente desde memoria y nunca
//! toca disco.
//!
//! - [`CertificateAuthority`]: raiz autofirmada que emite hojas.
//! - [`TlsMaterial`]: certificado + clave + cadena en PEM (lo que se guarda).
//! - [`CertificateManager`]: material vigente, estatico o rotativo; implementa
//!   [`TlsProvider`], asi que el servidor le pide la configuracion en cada
//!   conexion y un certificado rotado entra en vigor sin reiniciar.

use std::net::IpAddr;
use std::sync::{Arc, Mutex};

use crate::json::Json;
use crate::mldsa::{self, MlDsa};
use crate::obj;
use crate::timeutil::{civil_from_days, now_unix, round_to};
use crate::tls::{KeyExchange, TlsProvider, TlsServerConfig};
use crate::x509::{
    self, Certificate, CertificateParams, CertificateTrust, Name, PrivateKey, X509Error, OID_CLIENT_AUTH,
    OID_SERVER_AUTH,
};

pub const DEFAULT_CA_VALID_DAYS: f64 = 3650.0;
pub const DEFAULT_LEAF_VALID_DAYS: f64 = 397.0;
pub const DEFAULT_ROTATING_VALID_DAYS: f64 = 1.0;
/// Se renueva con este margen para que un certificado rotativo nunca caduque en uso.
pub const DEFAULT_RENEW_BEFORE_SECONDS: f64 = 3600.0;

pub const KEY_EC: &str = "ec";
pub const KEY_RSA: &str = "rsa";
pub const SUPPORTED_KEY_TYPES: [&str; 5] = [KEY_EC, KEY_RSA, "ml-dsa-44", "ml-dsa-65", "ml-dsa-87"];

type PkiResult<T> = Result<T, X509Error>;

fn fail<T>(message: impl Into<String>) -> PkiResult<T> {
    Err(X509Error(message.into()))
}

/// Tipo de clave de los certificados emitidos.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum KeyType {
    /// P-256 (`KEY_EC`, el valor por defecto).
    #[default]
    Ec,
    /// RSA con el tamano indicado (minimo 2048).
    Rsa(usize),
    /// ML-DSA-44/65/87 (FIPS 204): certificados y firmas TLS poscuanticos.
    MlDsa(MlDsa),
}

impl KeyType {
    /// `"ec"`, `"rsa"` (2048 bits) o `"ml-dsa-44"`/`"ml-dsa-65"`/`"ml-dsa-87"`,
    /// sin distinguir mayusculas.
    pub fn parse(name: &str) -> PkiResult<KeyType> {
        match name.trim().to_ascii_lowercase().as_str() {
            "" | KEY_EC => Ok(KeyType::Ec),
            KEY_RSA => Ok(KeyType::Rsa(2048)),
            other => match mldsa::get(other) {
                Some(dsa) if other.contains("dsa") => Ok(KeyType::MlDsa(dsa)),
                _ => fail(format!(
                    "Unsupported key type: '{other}'; use one of ('ec', 'rsa', 'ml-dsa-44', 'ml-dsa-65', 'ml-dsa-87')"
                )),
            },
        }
    }

    pub fn name(&self) -> &'static str {
        match self {
            KeyType::Ec => KEY_EC,
            KeyType::Rsa(_) => KEY_RSA,
            KeyType::MlDsa(dsa) => dsa.name,
        }
    }

    pub fn is_post_quantum(&self) -> bool {
        matches!(self, KeyType::MlDsa(_))
    }

    fn generate(&self) -> PkiResult<PrivateKey> {
        match *self {
            KeyType::Ec => Ok(PrivateKey::generate_ec()),
            KeyType::Rsa(bits) => PrivateKey::generate_rsa(bits),
            KeyType::MlDsa(dsa) => Ok(PrivateKey::generate_mldsa(dsa)),
        }
    }
}

/// `2026-12-21T10:30:00+00:00`, como `datetime.isoformat()` con tz UTC.
pub fn isoformat(ts: i64) -> String {
    let (y, mo, d) = civil_from_days(ts.div_euclid(86_400));
    let rem = ts.rem_euclid(86_400);
    format!(
        "{y:04}-{mo:02}-{d:02}T{:02}:{:02}:{:02}+00:00",
        rem / 3600,
        (rem % 3600) / 60,
        rem % 60
    )
}

fn validity(valid_days: f64, not_before: Option<i64>) -> PkiResult<(i64, i64)> {
    if valid_days.is_nan() || valid_days <= 0.0 {
        return fail("valid_days must be greater than zero");
    }
    let start = not_before.unwrap_or_else(|| now_unix() as i64 - 300);
    Ok((start, start + (valid_days * 86_400.0) as i64))
}

// ------------------------------------------------------------ material

/// Certificado, clave privada y cadena intermedia, en PEM.
///
/// Es el valor que se guarda y se recarga: los tres campos son texto, listos
/// para una columna de base de datos, un gestor de secretos o un fichero.
#[derive(Clone)]
pub struct TlsMaterial {
    pub certificate_pem: String,
    pub private_key_pem: String,
    pub chain_pem: String,
    certificate: Certificate,
    chain: Vec<Certificate>,
    key: PrivateKey,
}

impl std::fmt::Debug for TlsMaterial {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("TlsMaterial")
            .field("subject", &self.subject())
            .field("not_valid_after", &isoformat(self.not_valid_after()))
            .finish()
    }
}

impl TlsMaterial {
    /// Lee el PEM y rechaza una clave que no sea la del certificado: material
    /// guardado puede desincronizarse (una fila a medio escribir, dos
    /// rotaciones intercaladas) y conviene saberlo aqui y no en el handshake.
    pub fn new(certificate_pem: &str, private_key_pem: &str, chain_pem: &str) -> PkiResult<TlsMaterial> {
        let certificate = Certificate::from_pem(certificate_pem)?;
        let key = PrivateKey::from_pem(private_key_pem)?;
        let chain = if chain_pem.trim().is_empty() {
            Vec::new()
        } else {
            Certificate::all_from_pem(chain_pem)?
        };
        let material = TlsMaterial {
            certificate_pem: certificate_pem.to_string(),
            private_key_pem: private_key_pem.to_string(),
            chain_pem: chain_pem.to_string(),
            certificate,
            chain,
            key,
        };
        material.check_key_matches_certificate()?;
        Ok(material)
    }

    fn from_parts(certificate: Certificate, key: PrivateKey, chain: Vec<Certificate>) -> TlsMaterial {
        TlsMaterial {
            certificate_pem: certificate.to_pem(),
            private_key_pem: key.to_pem(),
            chain_pem: chain.iter().map(Certificate::to_pem).collect(),
            certificate,
            chain,
            key,
        }
    }

    fn check_key_matches_certificate(&self) -> PkiResult<()> {
        if self.key.public_key().to_spki() != self.certificate.spki {
            return fail(format!(
                "the private key does not match the certificate (subject {})",
                self.subject()
            ));
        }
        Ok(())
    }

    pub fn certificate(&self) -> &Certificate {
        &self.certificate
    }

    pub fn private_key(&self) -> &PrivateKey {
        &self.key
    }

    pub fn chain(&self) -> &[Certificate] {
        &self.chain
    }

    pub fn subject(&self) -> String {
        self.certificate.subject.rfc4514()
    }

    /// En decimal (128 bits no caben en un numero JSON).
    pub fn serial_number(&self) -> String {
        self.certificate.serial_decimal()
    }

    pub fn not_valid_before(&self) -> i64 {
        self.certificate.not_before
    }

    pub fn not_valid_after(&self) -> i64 {
        self.certificate.not_after
    }

    pub fn seconds_until_expiry(&self, now: f64) -> f64 {
        self.not_valid_after() as f64 - now
    }

    pub fn is_expired(&self, now: f64) -> bool {
        self.seconds_until_expiry(now) <= 0.0
    }

    pub fn dns_names(&self) -> Vec<String> {
        self.certificate.dns_names.clone()
    }

    pub fn describe(&self) -> Json {
        self.describe_at(now_unix())
    }

    fn describe_at(&self, now: f64) -> Json {
        obj! {
            "subject" => self.subject(),
            "serial_number" => self.serial_number(),
            "not_valid_before" => isoformat(self.not_valid_before()),
            "not_valid_after" => isoformat(self.not_valid_after()),
            "seconds_until_expiry" => round_to(self.seconds_until_expiry(now), 3),
            "dns_names" => self.dns_names(),
            "has_chain" => !self.chain.is_empty(),
        }
    }

    /// Configuracion de servidor con la hoja seguida de su cadena. `alpn`
    /// vacio deja los protocolos por defecto (`h2`, `http/1.1`).
    pub fn server_config(&self, alpn: &[String], client_auth: Option<(CertificateTrust, bool)>) -> TlsServerConfig {
        let mut chain = vec![self.certificate.clone()];
        chain.extend(self.chain.iter().cloned());
        let mut config =
            TlsServerConfig::new(chain, self.key.clone()).expect("key checked when the material was built");
        if !alpn.is_empty() {
            config.alpn = alpn.iter().map(|p| p.as_bytes().to_vec()).collect();
        }
        config.client_auth = client_auth;
        config
    }
}

// ------------------------------------------------------------ autoridad

/// Opciones de [`CertificateAuthority::create_with`].
#[derive(Clone, Debug)]
pub struct CaOptions {
    pub organization: Option<String>,
    pub country: Option<String>,
    pub valid_days: f64,
    pub key_type: KeyType,
    /// Inicio de validez (Unix); por defecto ahora menos 5 minutos.
    pub not_before: Option<i64>,
}

impl Default for CaOptions {
    fn default() -> Self {
        CaOptions {
            organization: None,
            country: None,
            valid_days: DEFAULT_CA_VALID_DAYS,
            key_type: KeyType::Ec,
            not_before: None,
        }
    }
}

/// Opciones de [`CertificateAuthority::issue_with`].
#[derive(Clone, Debug)]
pub struct IssueOptions {
    /// Sin nombres ni IPs se usa el common name como unico DNS del SAN.
    pub dns_names: Vec<String>,
    pub ip_addresses: Vec<IpAddr>,
    pub valid_days: f64,
    pub key_type: KeyType,
    pub client_auth: bool,
    pub server_auth: bool,
    pub not_before: Option<i64>,
}

impl Default for IssueOptions {
    fn default() -> Self {
        IssueOptions {
            dns_names: Vec::new(),
            ip_addresses: Vec::new(),
            valid_days: DEFAULT_LEAF_VALID_DAYS,
            key_type: KeyType::Ec,
            client_auth: false,
            server_auth: true,
            not_before: None,
        }
    }
}

/// Raiz autofirmada capaz de emitir certificados hoja.
#[derive(Clone)]
pub struct CertificateAuthority {
    certificate: Certificate,
    key: PrivateKey,
    certificate_pem: String,
    private_key_pem: String,
}

impl std::fmt::Debug for CertificateAuthority {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("CertificateAuthority")
            .field("subject", &self.subject())
            .finish()
    }
}

impl CertificateAuthority {
    /// `CertificateAuthority.create(common_name)` con los valores por defecto.
    pub fn create(common_name: &str) -> PkiResult<CertificateAuthority> {
        CertificateAuthority::create_with(common_name, &CaOptions::default())
    }

    pub fn create_with(common_name: &str, options: &CaOptions) -> PkiResult<CertificateAuthority> {
        let key = options.key_type.generate()?;
        let subject = Name::build(common_name, options.organization.as_deref(), options.country.as_deref())?;
        let (not_before, not_after) = validity(options.valid_days, options.not_before)?;
        let params = CertificateParams {
            subject,
            not_before,
            not_after,
            is_ca: true,
            path_len: Some(0),
            // digitalSignature, keyCertSign, cRLSign
            key_usage: vec![true, false, false, false, false, true, true],
            ext_key_usage: Vec::new(),
            dns_names: Vec::new(),
            ip_addresses: Vec::new(),
        };
        let certificate = x509::issue_certificate(&params, &key.public_key(), None, Some(&key))?;
        Ok(CertificateAuthority {
            certificate_pem: certificate.to_pem(),
            private_key_pem: key.to_pem(),
            certificate,
            key,
        })
    }

    /// Reconstruye una CA desde PEM guardado (por ejemplo dos columnas de una fila).
    pub fn load(certificate_pem: &str, private_key_pem: &str) -> PkiResult<CertificateAuthority> {
        let certificate = Certificate::from_pem(certificate_pem)?;
        let key = PrivateKey::from_pem(private_key_pem)?;
        if key.public_key().to_spki() != certificate.spki {
            return fail("the private key does not match the CA certificate");
        }
        if certificate.is_ca != Some(true) {
            return fail("the certificate is not a CA (basicConstraints cA=FALSE)");
        }
        Ok(CertificateAuthority {
            certificate,
            key,
            certificate_pem: certificate_pem.to_string(),
            private_key_pem: private_key_pem.to_string(),
        })
    }

    pub fn certificate_pem(&self) -> &str {
        &self.certificate_pem
    }

    pub fn private_key_pem(&self) -> &str {
        &self.private_key_pem
    }

    pub fn certificate(&self) -> &Certificate {
        &self.certificate
    }

    pub fn subject(&self) -> String {
        self.certificate.subject.rfc4514()
    }

    pub fn not_valid_after(&self) -> i64 {
        self.certificate.not_after
    }

    /// Raices de confianza que contienen solo esta CA (para clientes y mTLS).
    pub fn trust(&self) -> CertificateTrust {
        CertificateTrust::new(vec![self.certificate.clone()])
    }

    pub fn describe(&self) -> Json {
        obj! {
            "subject" => self.subject(),
            "serial_number" => self.certificate.serial_decimal(),
            "not_valid_after" => isoformat(self.not_valid_after()),
        }
    }

    /// Hoja de servidor para `common_name` con las opciones por defecto.
    pub fn issue(&self, common_name: &str) -> PkiResult<TlsMaterial> {
        self.issue_with(common_name, &IssueOptions::default())
    }

    /// Emite un certificado hoja firmado por esta CA.
    pub fn issue_with(&self, common_name: &str, options: &IssueOptions) -> PkiResult<TlsMaterial> {
        if (self.certificate.not_after as f64) <= now_unix() {
            return fail("the certificate authority has expired");
        }
        let mut eku = Vec::new();
        if options.server_auth {
            eku.push(OID_SERVER_AUTH);
        }
        if options.client_auth {
            eku.push(OID_CLIENT_AUTH);
        }
        if eku.is_empty() {
            return fail("a certificate needs server_auth, client_auth or both");
        }
        let (not_before, mut not_after) = validity(options.valid_days, options.not_before)?;
        // Una hoja que sobrevive a su emisor la rechaza cualquier verificador.
        not_after = not_after.min(self.certificate.not_after);

        let mut dns_names: Vec<String> = options
            .dns_names
            .iter()
            .map(|n| n.trim().to_string())
            .filter(|n| !n.is_empty())
            .collect();
        if dns_names.is_empty() && options.ip_addresses.is_empty() {
            // Desde RFC 6125 el CN no cuenta: sin SAN el certificado no vale para nada.
            dns_names.push(common_name.to_string());
        }
        let key = options.key_type.generate()?;
        let params = CertificateParams {
            subject: Name::build(common_name, None, None)?,
            not_before,
            not_after,
            is_ca: false,
            path_len: None,
            // digitalSignature (+ keyEncipherment para RSA)
            key_usage: vec![true, false, matches!(options.key_type, KeyType::Rsa(_))],
            ext_key_usage: eku,
            dns_names,
            ip_addresses: options.ip_addresses.clone(),
        };
        let certificate =
            x509::issue_certificate(&params, &key.public_key(), Some((&self.certificate, &self.key)), None)?;
        Ok(TlsMaterial::from_parts(
            certificate,
            key,
            vec![self.certificate.clone()],
        ))
    }
}

// ------------------------------------------------------------ gestor

/// Devuelve material guardado (o `None` si no hay); se consulta antes de emitir.
pub type MaterialProvider = Arc<dyn Fn() -> Option<TlsMaterial> + Send + Sync>;
/// Recibe cada certificado recien emitido, para guardarlo.
pub type RotateHook = Arc<dyn Fn(&TlsMaterial) + Send + Sync>;
/// Reloj en segundos Unix (inyectable en pruebas).
pub type TimeSource = Arc<dyn Fn() -> f64 + Send + Sync>;

/// Opciones de [`CertificateManager::new`].
#[derive(Clone)]
pub struct ManagerOptions {
    pub ca: Option<CertificateAuthority>,
    pub material: Option<TlsMaterial>,
    pub provider: Option<MaterialProvider>,
    pub common_name: String,
    pub dns_names: Vec<String>,
    pub ip_addresses: Vec<IpAddr>,
    pub rotate: bool,
    /// `None`: 1 dia si rota, 397 si no.
    pub valid_days: Option<f64>,
    pub renew_before_seconds: f64,
    pub on_rotate: Option<RotateHook>,
    pub key_type: KeyType,
    /// Vacio: `h2` y `http/1.1`.
    pub alpn_protocols: Vec<String>,
    /// Raices para verificar certificados de cliente (mTLS).
    pub client_ca_pem: Option<String>,
    pub require_client_cert: bool,
    pub time_source: Option<TimeSource>,
    /// Politica de intercambio de claves: hibrida con ML-KEM por defecto.
    pub key_exchange: KeyExchange,
}

impl Default for ManagerOptions {
    fn default() -> Self {
        ManagerOptions {
            ca: None,
            material: None,
            provider: None,
            common_name: "localhost".into(),
            dns_names: Vec::new(),
            ip_addresses: Vec::new(),
            rotate: false,
            valid_days: None,
            renew_before_seconds: DEFAULT_RENEW_BEFORE_SECONDS,
            on_rotate: None,
            key_type: KeyType::Ec,
            alpn_protocols: Vec::new(),
            client_ca_pem: None,
            require_client_cert: false,
            time_source: None,
            key_exchange: KeyExchange::Hybrid,
        }
    }
}

struct ManagerState {
    material: Option<TlsMaterial>,
    config: Option<Arc<TlsServerConfig>>,
    rotations: u64,
    closed: bool,
}

/// Material TLS en uso por un servidor, en uno de dos modos:
///
/// - **static**: se carga una vez y vale hasta que caduca.
/// - **rotating**: se reemite cuando le quedan menos de `renew_before_seconds`.
///
/// De donde sale el material es otra cuestion: primero se consulta
/// `provider` (asi se reutiliza material guardado); si no devuelve nada o lo
/// que devuelve esta por caducar, se emite uno nuevo con `ca` y se pasa a
/// `on_rotate` para guardarlo.
pub struct CertificateManager {
    ca: Option<CertificateAuthority>,
    provider: Option<MaterialProvider>,
    pub common_name: String,
    pub dns_names: Vec<String>,
    pub ip_addresses: Vec<IpAddr>,
    pub rotating: bool,
    pub valid_days: f64,
    pub renew_before_seconds: f64,
    on_rotate: Option<RotateHook>,
    pub key_type: KeyType,
    pub alpn_protocols: Vec<String>,
    client_trust: Option<CertificateTrust>,
    pub require_client_cert: bool,
    pub key_exchange: KeyExchange,
    now: TimeSource,
    state: Mutex<ManagerState>,
}

impl std::fmt::Debug for CertificateManager {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("CertificateManager")
            .field("common_name", &self.common_name)
            .field("rotating", &self.rotating)
            .finish()
    }
}

impl CertificateManager {
    pub fn new(options: ManagerOptions) -> PkiResult<CertificateManager> {
        if options.material.is_none() && options.provider.is_none() && options.ca.is_none() {
            return fail("a manager needs material, a provider or a ca to issue from");
        }
        let client_trust = match &options.client_ca_pem {
            Some(pem) => {
                let trust = CertificateTrust::from_pem(pem);
                if trust.is_empty() {
                    return fail("client_ca_pem holds no certificate");
                }
                Some(trust)
            }
            None => None,
        };
        let rotating = options.rotate;
        let valid_days = options.valid_days.unwrap_or(if rotating {
            DEFAULT_ROTATING_VALID_DAYS
        } else {
            DEFAULT_LEAF_VALID_DAYS
        });
        Ok(CertificateManager {
            ca: options.ca,
            provider: options.provider,
            common_name: options.common_name,
            dns_names: options.dns_names,
            ip_addresses: options.ip_addresses,
            rotating,
            valid_days,
            renew_before_seconds: options.renew_before_seconds.max(0.0),
            on_rotate: options.on_rotate,
            key_type: options.key_type,
            alpn_protocols: options.alpn_protocols,
            client_trust,
            require_client_cert: options.require_client_cert,
            key_exchange: options.key_exchange,
            now: options.time_source.unwrap_or_else(|| Arc::new(now_unix)),
            state: Mutex::new(ManagerState {
                material: options.material,
                config: None,
                rotations: 0,
                closed: false,
            }),
        })
    }

    pub fn ca(&self) -> Option<&CertificateAuthority> {
        self.ca.as_ref()
    }

    fn lock(&self) -> std::sync::MutexGuard<'_, ManagerState> {
        self.state.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// `true` si `material` (o el vigente con `None`) debe reemplazarse.
    pub fn needs_rotation(&self, material: Option<&TlsMaterial>) -> bool {
        match material {
            Some(m) => self.due(Some(m)),
            None => self.due(self.lock().material.as_ref()),
        }
    }

    fn due(&self, material: Option<&TlsMaterial>) -> bool {
        let Some(material) = material else { return true };
        let remaining = material.seconds_until_expiry((self.now)());
        if remaining <= 0.0 {
            return true;
        }
        self.rotating && remaining <= self.renew_before_seconds
    }

    pub fn rotations(&self) -> u64 {
        self.lock().rotations
    }

    pub fn describe(&self) -> Json {
        let state = self.lock();
        let now = (self.now)();
        obj! {
            "mode" => if self.rotating { "rotating" } else { "static" },
            "rotations" => state.rotations,
            "valid_days" => self.valid_days,
            "renew_before_seconds" => self.renew_before_seconds,
            "has_ca" => self.ca.is_some(),
            "has_provider" => self.provider.is_some(),
            "alpn_protocols" => self.alpn_protocols.clone(),
            "requires_client_certificate" => self.require_client_cert,
            "certificate" => state.material.as_ref().map(|m| m.describe_at(now)),
        }
    }

    fn issue(&self) -> PkiResult<TlsMaterial> {
        let Some(ca) = &self.ca else {
            return fail(
                "no certificate authority available to issue new material; \
                 pass ca or keep the provider returning valid material",
            );
        };
        let dns_names = if self.dns_names.is_empty() {
            vec![self.common_name.clone()]
        } else {
            self.dns_names.clone()
        };
        ca.issue_with(
            &self.common_name,
            &IssueOptions {
                dns_names,
                ip_addresses: self.ip_addresses.clone(),
                valid_days: self.valid_days,
                key_type: self.key_type,
                ..IssueOptions::default()
            },
        )
    }

    /// `true` cuando el material cambio.
    fn refresh_locked(&self, state: &mut ManagerState, force: bool) -> PkiResult<bool> {
        if !force && !self.due(state.material.as_ref()) {
            return Ok(false);
        }
        if let Some(provider) = &self.provider {
            // El material que otro ya guardo gana mientras dure.
            if let Some(supplied) = provider() {
                if !self.due(Some(&supplied)) {
                    state.material = Some(supplied);
                    state.config = None;
                    return Ok(true);
                }
            }
        }
        let material = self.issue()?;
        state.material = Some(material.clone());
        state.config = None;
        state.rotations += 1;
        if let Some(hook) = &self.on_rotate {
            hook(&material);
        }
        Ok(true)
    }

    fn open(&self) -> PkiResult<std::sync::MutexGuard<'_, ManagerState>> {
        let state = self.lock();
        if state.closed {
            return fail("certificate manager is closed");
        }
        Ok(state)
    }

    /// El material vigente, reemitido antes si toca.
    pub fn current(&self) -> PkiResult<TlsMaterial> {
        let mut state = self.open()?;
        self.refresh_locked(&mut state, false)?;
        Ok(state.material.clone().expect("refreshed"))
    }

    /// Reemite ya (`force`) o solo si toca. `true` si el material cambio.
    pub fn rotate(&self, force: bool) -> PkiResult<bool> {
        let mut state = self.open()?;
        self.refresh_locked(&mut state, force)
    }

    /// Configuracion para una conexion nueva; se reconstruye solo cuando
    /// cambia el material.
    pub fn server_config(&self) -> PkiResult<Arc<TlsServerConfig>> {
        let mut state = self.open()?;
        self.refresh_locked(&mut state, false)?;
        if state.config.is_none() {
            let material = state.material.as_ref().expect("refreshed");
            let client_auth = self.client_trust.clone().map(|t| (t, self.require_client_cert));
            let mut config = material.server_config(&self.alpn_protocols, client_auth);
            config.groups = self.key_exchange.groups();
            state.config = Some(Arc::new(config));
        }
        Ok(Arc::clone(state.config.as_ref().expect("built")))
    }

    pub fn close(&self) {
        let mut state = self.lock();
        state.closed = true;
        state.material = None;
        state.config = None;
    }
}

impl TlsProvider for CertificateManager {
    fn server_config(&self) -> Result<Arc<TlsServerConfig>, String> {
        CertificateManager::server_config(self).map_err(|e| e.0)
    }

    fn describe(&self) -> Option<Json> {
        Some(CertificateManager::describe(self))
    }
}

/// Opciones de [`crate::app::App::enable_tls_with`]: un gestor ya hecho o lo
/// necesario para construirlo (sin `ca` se crea una CA local desechable,
/// suficiente para servir HTTPS en desarrollo).
pub fn build_manager(mut options: ManagerOptions) -> PkiResult<CertificateManager> {
    if options.ca.is_none() && options.material.is_none() && options.provider.is_none() {
        // Con hojas ML-DSA la CA tambien firma con ML-DSA: una cadena
        // poscuantica de punta a punta.
        let ca_options = CaOptions {
            key_type: if options.key_type.is_post_quantum() {
                options.key_type
            } else {
                KeyType::Ec
            },
            ..CaOptions::default()
        };
        options.ca = Some(CertificateAuthority::create_with(
            &format!("{} Local CA", options.common_name),
            &ca_options,
        )?);
    }
    CertificateManager::new(options)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicU64, Ordering};

    #[test]
    fn ca_issues_verifiable_leaf() {
        let ca = CertificateAuthority::create("Test Local CA").unwrap();
        assert_eq!(ca.certificate().is_ca, Some(true));
        assert_eq!(ca.certificate().path_len, Some(0));
        assert_eq!(ca.subject(), "CN=Test Local CA");
        let leaf = ca
            .issue_with(
                "api.test",
                &IssueOptions {
                    dns_names: vec!["api.test".into(), "*.api.test".into()],
                    ip_addresses: vec!["127.0.0.1".parse().unwrap()],
                    ..IssueOptions::default()
                },
            )
            .unwrap();
        let cert = leaf.certificate();
        assert_eq!(cert.is_ca, Some(false));
        assert!(cert.matches_hostname("v1.api.test"));
        assert!(cert.matches_hostname("127.0.0.1"));
        assert!(cert.is_signed_by(&ca.certificate().public_key));
        let span = cert.not_after - cert.not_before;
        assert_eq!(span, 397 * 86_400);
        ca.trust()
            .verify_server(std::slice::from_ref(cert), "api.test", now_unix() as i64)
            .unwrap();

        // Ida y vuelta por PEM, y el chequeo de clave.
        let again = TlsMaterial::new(&leaf.certificate_pem, &leaf.private_key_pem, &leaf.chain_pem).unwrap();
        assert_eq!(again.serial_number(), leaf.serial_number());
        let other = ca.issue("other.test").unwrap();
        let err = TlsMaterial::new(&leaf.certificate_pem, &other.private_key_pem, "").unwrap_err();
        assert!(err.0.contains("does not match"));
        let d = leaf.describe();
        assert_eq!(d.get("subject").and_then(Json::as_str), Some("CN=api.test"));
        assert_eq!(d.get("has_chain"), Some(&Json::Bool(true)));
        assert!(d
            .get("not_valid_after")
            .and_then(Json::as_str)
            .unwrap()
            .ends_with("+00:00"));

        let loaded = CertificateAuthority::load(ca.certificate_pem(), ca.private_key_pem()).unwrap();
        assert!(loaded
            .issue("x.test")
            .unwrap()
            .certificate()
            .is_signed_by(&ca.certificate().public_key));
        assert!(ca
            .issue_with(
                "x",
                &IssueOptions {
                    server_auth: false,
                    ..Default::default()
                }
            )
            .is_err());
    }

    #[test]
    fn leaf_never_outlives_ca() {
        let ca = CertificateAuthority::create_with(
            "Short CA",
            &CaOptions {
                valid_days: 2.0,
                ..CaOptions::default()
            },
        )
        .unwrap();
        let leaf = ca.issue("short.test").unwrap();
        assert_eq!(leaf.not_valid_after(), ca.not_valid_after());
    }

    #[test]
    fn manager_rotates_and_prefers_provider() {
        let ca = CertificateAuthority::create("Rot CA").unwrap();
        let clock = Arc::new(AtomicU64::new(now_unix() as u64));
        let c = Arc::clone(&clock);
        let stored: Arc<Mutex<Option<TlsMaterial>>> = Arc::new(Mutex::new(None));
        let (s1, s2) = (Arc::clone(&stored), Arc::clone(&stored));
        let manager = CertificateManager::new(ManagerOptions {
            ca: Some(ca),
            common_name: "rot.test".into(),
            rotate: true,
            provider: Some(Arc::new(move || s1.lock().unwrap().clone())),
            on_rotate: Some(Arc::new(move |m: &TlsMaterial| *s2.lock().unwrap() = Some(m.clone()))),
            time_source: Some(Arc::new(move || c.load(Ordering::SeqCst) as f64)),
            ..ManagerOptions::default()
        })
        .unwrap();
        assert_eq!(manager.valid_days, 1.0);
        let first = manager.server_config().unwrap();
        assert_eq!(manager.rotations(), 1);
        assert!(stored.lock().unwrap().is_some(), "on_rotate stored the material");
        // Misma configuracion mientras no toque rotar.
        assert!(Arc::ptr_eq(&first, &manager.server_config().unwrap()));

        // Dentro de la ventana de renovacion: se reemite (lo guardado tambien caduca).
        clock.fetch_add(86_400 - 1800, Ordering::SeqCst);
        let second = manager.server_config().unwrap();
        assert!(!Arc::ptr_eq(&first, &second));
        assert_eq!(manager.rotations(), 2);

        // Material ajeno vigente en el proveedor gana sin contar rotacion.
        let fresh = manager.ca().unwrap().issue("rot.test").unwrap();
        let serial = fresh.serial_number();
        *stored.lock().unwrap() = Some(fresh);
        assert!(manager.rotate(true).unwrap());
        assert_eq!(manager.rotations(), 2);
        assert_eq!(manager.current().unwrap().serial_number(), serial);

        let d = manager.describe();
        assert_eq!(d.get("mode").and_then(Json::as_str), Some("rotating"));
        assert_eq!(d.get("has_provider"), Some(&Json::Bool(true)));
        manager.close();
        assert!(manager.server_config().is_err());
    }

    #[test]
    fn ml_dsa_pki_end_to_end() {
        let key_type = KeyType::parse("ML-DSA-65").unwrap();
        assert_eq!(key_type, KeyType::MlDsa(mldsa::ML_DSA_65));
        assert_eq!(key_type.name(), "ML-DSA-65");
        assert!(KeyType::parse("65").is_err() && KeyType::parse("ml-kem-768").is_err());
        let manager = build_manager(ManagerOptions {
            key_type,
            ..ManagerOptions::default()
        })
        .unwrap();
        let ca = manager.ca().unwrap();
        let material = manager.current().unwrap();
        assert_eq!(ca.certificate().public_key.kind(), "ML-DSA-65");
        assert_eq!(material.certificate().public_key.kind(), "ML-DSA-65");
        assert_eq!(material.certificate().key_usage.as_deref(), Some(&[true][..]));
        // El PEM de la clave (forma seed) se recarga en otro material.
        let again = TlsMaterial::new(&material.certificate_pem, &material.private_key_pem, "").unwrap();
        assert_eq!(again.serial_number(), material.serial_number());
        CertificateTrust::new(vec![ca.certificate().clone()])
            .verify_server(
                std::slice::from_ref(material.certificate()),
                "localhost",
                now_unix() as i64,
            )
            .unwrap();
    }

    #[test]
    fn static_manager_needs_source() {
        assert!(CertificateManager::new(ManagerOptions::default()).is_err());
        let ca = CertificateAuthority::create("S CA").unwrap();
        let material = ca.issue("static.test").unwrap();
        let manager = CertificateManager::new(ManagerOptions {
            material: Some(material.clone()),
            ..ManagerOptions::default()
        })
        .unwrap();
        assert!(!manager.needs_rotation(None));
        let config = manager.server_config().unwrap();
        assert_eq!(config.groups[0], crate::tls::NamedGroup::X25519MlKem768);
        assert_eq!(manager.rotations(), 0);
        assert_eq!(KeyType::parse("RSA").unwrap(), KeyType::Rsa(2048));
        assert!(KeyType::parse("dsa").is_err());
        assert_eq!(isoformat(0), "1970-01-01T00:00:00+00:00");
    }
}
