//! Criptografia poscuantica para aplicaciones:
//! claves autodescriptivas, cifrado hibrido X25519 + ML-KEM ([`seal`] /
//! [`open_sealed`]) y firmas ML-DSA ([`sign`] / [`verify`]). Los tokens
//! firmados estan en [`crate::tokens`].
//!
//! El formato de claves, mensajes sellados y tokens es estable: lo que se
//! guarda con una version se abre con las siguientes.
//!
//! # Claves
//!
//! ```text
//! b"WSPQ" | version (1) | tipo (1) | algoritmo (1) | material
//! ```
//!
//! y como texto, para variables de entorno y ficheros de configuracion:
//!
//! ```text
//! -----BEGIN WSBUILDER PQ PRIVATE KEY-----
//! ...base64...
//! -----END WSBUILDER PQ PRIVATE KEY-----
//! ```
//!
//! La clave privada guarda solo la semilla (32, 64 o 96 bytes) y se expande
//! al usarla.
//!
//! # Sellado
//!
//! El secreto combina ML-KEM y X25519 con SHA3-256 (la construccion del KEM
//! X-Wing): hay que romper los dos para leer el mensaje. HKDF-SHA256 deriva
//! la clave y el nonce de ChaCha20-Poly1305; cada [`seal`] encapsula de
//! nuevo, asi que los nonces nunca se repiten.
//!
//! ```text
//! b"WSPE" | version (1) | algoritmo (1) | encapsulacion KEM | salida AEAD
//! ```
//!
//! ```
//! use wsbuilder::pqc;
//! let private = pqc::generate_kem_key("X25519-ML-KEM-768").unwrap();
//! let public = private.public_key();
//! let blob = pqc::seal(&public, b"secreto", b"user:42").unwrap();
//! assert_eq!(pqc::open_sealed(&private, &blob, b"user:42").unwrap(), b"secreto");
//! assert!(pqc::open_sealed(&private, &blob, b"user:43").is_err());
//! ```

use std::sync::OnceLock;

use crate::aead::{Aead, AeadAlg};
use crate::crypto::{base64_decode, base64_encode, constant_time_eq, hex, random_bytes};
use crate::ec;
use crate::hash::{hkdf_expand, hkdf_extract, HashAlg};
use crate::json::Json;
use crate::mldsa::{self, MlDsa};
use crate::mlkem::{self, MlKem};
use crate::sha3::sha3_256;

pub const MAGIC: &[u8; 4] = b"WSPQ";
pub const VERSION: u8 = 1;
pub const KIND_PUBLIC: u8 = 1;
pub const KIND_PRIVATE: u8 = 2;

pub const SEALED_MAGIC: &[u8; 4] = b"WSPE";
pub const SEALED_VERSION: u8 = 1;
/// Etiqueta de separacion de dominio del combinador.
const COMBINER_LABEL: &[u8] = b"wsbuilder-pqc-hybrid-kem-v1";
const SEAL_INFO: &[u8] = b"wsbuilder-pqc-seal-v1";
pub const TAG_SIZE: usize = 16;

/// Error de clave, de formato o de autenticacion.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PqError(pub String);

impl std::fmt::Display for PqError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for PqError {}

pub type PqResult<T> = Result<T, PqError>;

fn fail<T>(msg: impl Into<String>) -> PqResult<T> {
    Err(PqError(msg.into()))
}

// ------------------------------------------------------------ algoritmos

/// Algoritmo de una clave; el valor es su id en la codificacion.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Algorithm {
    HybridX25519MlKem768 = 1,
    HybridX25519MlKem1024 = 2,
    MlKem768 = 3,
    MlKem1024 = 4,
    MlDsa44 = 16,
    MlDsa65 = 17,
    MlDsa87 = 18,
}

/// Algoritmos KEM, en orden de preferencia.
pub const KEM_ALGORITHMS: [Algorithm; 4] = [
    Algorithm::HybridX25519MlKem768,
    Algorithm::HybridX25519MlKem1024,
    Algorithm::MlKem768,
    Algorithm::MlKem1024,
];
pub const SIGNATURE_ALGORITHMS: [Algorithm; 3] = [Algorithm::MlDsa44, Algorithm::MlDsa65, Algorithm::MlDsa87];

impl Algorithm {
    pub fn id(self) -> u8 {
        self as u8
    }

    pub fn from_id(id: u8) -> Option<Algorithm> {
        KEM_ALGORITHMS
            .iter()
            .chain(&SIGNATURE_ALGORITHMS)
            .copied()
            .find(|a| a.id() == id)
    }

    pub fn name(self) -> &'static str {
        match self {
            Algorithm::HybridX25519MlKem768 => "X25519-ML-KEM-768",
            Algorithm::HybridX25519MlKem1024 => "X25519-ML-KEM-1024",
            Algorithm::MlKem768 => "ML-KEM-768",
            Algorithm::MlKem1024 => "ML-KEM-1024",
            Algorithm::MlDsa44 => "ML-DSA-44",
            Algorithm::MlDsa65 => "ML-DSA-65",
            Algorithm::MlDsa87 => "ML-DSA-87",
        }
    }

    /// `"ML-DSA-65"`, `"ml_dsa_65"`, `"x25519-ml-kem-768"`...
    pub fn parse(name: &str) -> PqResult<Algorithm> {
        let key = name.trim().to_ascii_uppercase().replace('_', "-");
        KEM_ALGORITHMS
            .iter()
            .chain(&SIGNATURE_ALGORITHMS)
            .copied()
            .find(|a| a.name() == key)
            .ok_or_else(|| PqError(format!("unknown post-quantum algorithm: '{name}'")))
    }

    pub fn is_kem(self) -> bool {
        self.kem().is_some()
    }

    pub fn is_signature(self) -> bool {
        self.dsa().is_some()
    }

    pub fn is_hybrid(self) -> bool {
        matches!(self, Algorithm::HybridX25519MlKem768 | Algorithm::HybridX25519MlKem1024)
    }

    pub fn kem(self) -> Option<MlKem> {
        match self {
            Algorithm::HybridX25519MlKem768 | Algorithm::MlKem768 => Some(mlkem::ML_KEM_768),
            Algorithm::HybridX25519MlKem1024 | Algorithm::MlKem1024 => Some(mlkem::ML_KEM_1024),
            _ => None,
        }
    }

    pub fn dsa(self) -> Option<MlDsa> {
        match self {
            Algorithm::MlDsa44 => Some(mldsa::ML_DSA_44),
            Algorithm::MlDsa65 => Some(mldsa::ML_DSA_65),
            Algorithm::MlDsa87 => Some(mldsa::ML_DSA_87),
            _ => None,
        }
    }

    fn x25519_size(self) -> usize {
        if self.is_hybrid() {
            32
        } else {
            0
        }
    }

    pub fn public_key_size(self) -> usize {
        match (self.kem(), self.dsa()) {
            (Some(kem), _) => kem.public_key_size() + self.x25519_size(),
            (_, Some(dsa)) => dsa.public_key_size(),
            _ => unreachable!(),
        }
    }

    /// Tamano de la semilla privada.
    pub fn private_key_size(self) -> usize {
        if self.is_signature() {
            32
        } else {
            64 + self.x25519_size()
        }
    }

    /// Bytes de la encapsulacion de [`encapsulate`].
    pub fn encapsulation_size(self) -> usize {
        self.kem().map_or(0, |k| k.ciphertext_size()) + self.x25519_size()
    }
}

// ------------------------------------------------------------- armadura

fn armor_label(kind: u8) -> &'static str {
    if kind == KIND_PUBLIC {
        "WSBUILDER PQ PUBLIC KEY"
    } else {
        "WSBUILDER PQ PRIVATE KEY"
    }
}

fn armor(kind: u8, data: &[u8]) -> String {
    let label = armor_label(kind);
    let body = base64_encode(data);
    let lines: Vec<&str> = body
        .as_bytes()
        .chunks(64)
        .map(|c| std::str::from_utf8(c).unwrap_or_default())
        .collect();
    format!("-----BEGIN {label}-----\n{}\n-----END {label}-----\n", lines.join("\n"))
}

fn dearmor(text: &str) -> PqResult<Vec<u8>> {
    let text = text.trim();
    let body: String = if text.starts_with("-----BEGIN ") {
        text.lines()
            .map(str::trim)
            .filter(|l| !l.is_empty() && !l.starts_with("-----"))
            .collect()
    } else {
        text.to_string()
    };
    base64_decode(&body).ok_or_else(|| PqError("not a wsbuilder post-quantum key".into()))
}

fn encode(kind: u8, algorithm: Algorithm, material: &[u8]) -> Vec<u8> {
    let mut out = MAGIC.to_vec();
    out.extend_from_slice(&[VERSION, kind, algorithm.id()]);
    out.extend_from_slice(material);
    out
}

// ---------------------------------------------------------------- claves

/// Clave publica: de encapsulacion (KEM) o de verificacion (ML-DSA).
#[derive(Clone, PartialEq, Eq, Hash)]
pub struct PublicKey {
    pub algorithm: Algorithm,
    pub material: Vec<u8>,
}

impl std::fmt::Debug for PublicKey {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "<PublicKey {} {}>", self.algorithm.name(), &self.fingerprint()[..16])
    }
}

impl PublicKey {
    pub fn new(algorithm: Algorithm, material: &[u8]) -> PqResult<PublicKey> {
        if material.len() != algorithm.public_key_size() {
            return fail(format!("{} key has the wrong length", algorithm.name()));
        }
        Ok(PublicKey {
            algorithm,
            material: material.to_vec(),
        })
    }

    pub fn algorithm_name(&self) -> &'static str {
        self.algorithm.name()
    }

    pub fn is_kem(&self) -> bool {
        self.algorithm.is_kem()
    }

    pub fn is_signature(&self) -> bool {
        self.algorithm.is_signature()
    }

    pub fn to_bytes(&self) -> Vec<u8> {
        encode(KIND_PUBLIC, self.algorithm, &self.material)
    }

    pub fn to_text(&self) -> String {
        armor(KIND_PUBLIC, &self.to_bytes())
    }

    /// SHA3-256 de la clave codificada, en hex: identificador estable.
    pub fn fingerprint(&self) -> String {
        hex(&sha3_256(&self.to_bytes()))
    }

    /// `(clave ML-KEM, clave X25519 si es hibrida)`.
    pub fn kem_parts(&self) -> PqResult<(&[u8], Option<&[u8]>)> {
        let Some(kem) = self.algorithm.kem() else {
            return fail(format!("{} is not a KEM key", self.algorithm.name()));
        };
        let (ml, x) = self.material.split_at(kem.public_key_size());
        Ok((ml, self.algorithm.is_hybrid().then_some(x)))
    }

    /// `true` si `signature` es valida (solo claves ML-DSA).
    pub fn verify(&self, message: &[u8], signature: &[u8], context: &[u8]) -> PqResult<bool> {
        match self.algorithm.dsa() {
            Some(dsa) => Ok(dsa.verify(&self.material, message, signature, context)),
            None => fail(format!("{} keys do not verify signatures", self.algorithm.name())),
        }
    }
}

#[derive(Clone)]
struct Expanded {
    public: Vec<u8>,
    secret: Vec<u8>,
    x_public: Option<[u8; 32]>,
    x_private: Option<[u8; 32]>,
}

/// Clave privada: una semilla de la que se reconstruye el par.
#[derive(Clone)]
pub struct PrivateKey {
    pub algorithm: Algorithm,
    material: Vec<u8>,
    expanded: OnceLock<Expanded>,
}

impl std::fmt::Debug for PrivateKey {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "<PrivateKey {}>", self.algorithm.name())
    }
}

impl PartialEq for PrivateKey {
    fn eq(&self, other: &Self) -> bool {
        self.algorithm == other.algorithm && constant_time_eq(&self.material, &other.material)
    }
}

impl PrivateKey {
    pub fn new(algorithm: Algorithm, seed: &[u8]) -> PqResult<PrivateKey> {
        if seed.len() != algorithm.private_key_size() {
            return fail(format!("{} key has the wrong length", algorithm.name()));
        }
        Ok(PrivateKey {
            algorithm,
            material: seed.to_vec(),
            expanded: OnceLock::new(),
        })
    }

    /// Clave nueva de `algorithm` (por nombre: `"X25519-ML-KEM-768"`...).
    pub fn generate(algorithm: &str) -> PqResult<PrivateKey> {
        let algorithm = Algorithm::parse(algorithm)?;
        let mut seed = vec![0u8; algorithm.private_key_size()];
        random_bytes(&mut seed);
        PrivateKey::new(algorithm, &seed)
    }

    pub fn algorithm_name(&self) -> &'static str {
        self.algorithm.name()
    }

    pub fn is_kem(&self) -> bool {
        self.algorithm.is_kem()
    }

    pub fn is_signature(&self) -> bool {
        self.algorithm.is_signature()
    }

    /// La semilla (secreta).
    pub fn seed(&self) -> &[u8] {
        &self.material
    }

    pub fn to_bytes(&self) -> Vec<u8> {
        encode(KIND_PRIVATE, self.algorithm, &self.material)
    }

    pub fn to_text(&self) -> String {
        armor(KIND_PRIVATE, &self.to_bytes())
    }

    fn expanded(&self) -> &Expanded {
        self.expanded.get_or_init(|| {
            if let Some(dsa) = self.algorithm.dsa() {
                let seed: [u8; 32] = self.material[..32].try_into().expect("checked length");
                let (public, secret) = dsa.keygen_from_seed(&seed);
                return Expanded {
                    public,
                    secret,
                    x_public: None,
                    x_private: None,
                };
            }
            let kem = self.algorithm.kem().expect("KEM or signature");
            let seed: [u8; 64] = self.material[..64].try_into().expect("checked length");
            let (public, secret) = kem.keygen_from_seed(&seed);
            let x_private: Option<[u8; 32]> = self
                .algorithm
                .is_hybrid()
                .then(|| self.material[64..96].try_into().expect("checked length"));
            Expanded {
                public,
                secret,
                x_public: x_private.map(|k| ec::x25519(&k, &X25519_BASE)),
                x_private,
            }
        })
    }

    pub fn public_key(&self) -> PublicKey {
        let e = self.expanded();
        let mut material = e.public.clone();
        if let Some(x) = e.x_public {
            material.extend_from_slice(&x);
        }
        PublicKey {
            algorithm: self.algorithm,
            material,
        }
    }

    /// Firma ML-DSA *hedged* de `message` con `context`.
    pub fn sign(&self, message: &[u8], context: &[u8]) -> PqResult<Vec<u8>> {
        self.sign_with(message, context, false)
    }

    pub fn sign_with(&self, message: &[u8], context: &[u8], deterministic: bool) -> PqResult<Vec<u8>> {
        let Some(dsa) = self.algorithm.dsa() else {
            return fail(format!("{} keys do not sign", self.algorithm.name()));
        };
        let sk = &self.expanded().secret;
        let result = if deterministic {
            dsa.sign_deterministic(sk, message, context)
        } else {
            dsa.sign(sk, message, context)
        };
        result.map_err(|e| PqError(e.to_string()))
    }
}

const X25519_BASE: [u8; 32] = {
    let mut b = [0u8; 32];
    b[0] = 9;
    b
};

/// Una clave cargada: publica o privada.
#[derive(Debug, Clone)]
pub enum Key {
    Public(PublicKey),
    Private(PrivateKey),
}

/// Carga una clave desde bytes `WSPQ`, base64 o el texto con armadura.
pub fn load_key(data: impl AsRef<[u8]>) -> PqResult<Key> {
    let data = data.as_ref();
    let raw = if data.starts_with(MAGIC) {
        data.to_vec()
    } else {
        let text = std::str::from_utf8(data).map_err(|_| PqError("not a wsbuilder post-quantum key".into()))?;
        dearmor(text)?
    };
    if raw.len() < 7 || !raw.starts_with(MAGIC) {
        return fail("not a wsbuilder post-quantum key");
    }
    let (version, kind, alg) = (raw[4], raw[5], raw[6]);
    if version != VERSION {
        return fail(format!("unsupported key version {version}"));
    }
    let algorithm =
        Algorithm::from_id(alg).ok_or_else(|| PqError(format!("unknown post-quantum algorithm id {alg}")))?;
    let material = &raw[7..];
    match kind {
        KIND_PUBLIC => PublicKey::new(algorithm, material).map(Key::Public),
        KIND_PRIVATE => PrivateKey::new(algorithm, material).map(Key::Private),
        _ => fail("unknown key kind"),
    }
}

/// Clave publica (de una privada se deriva la suya).
pub fn load_public_key(data: impl AsRef<[u8]>) -> PqResult<PublicKey> {
    Ok(match load_key(data)? {
        Key::Public(k) => k,
        Key::Private(k) => k.public_key(),
    })
}

pub fn load_private_key(data: impl AsRef<[u8]>) -> PqResult<PrivateKey> {
    match load_key(data)? {
        Key::Private(k) => Ok(k),
        Key::Public(_) => fail("expected a private key, got a public key"),
    }
}

/// Clave nueva para [`seal`]: `"X25519-ML-KEM-768"` (hibrida, la de por
/// defecto), `"X25519-ML-KEM-1024"`, `"ML-KEM-768"` o `"ML-KEM-1024"`.
pub fn generate_kem_key(algorithm: &str) -> PqResult<PrivateKey> {
    let key = PrivateKey::generate(algorithm)?;
    if !key.is_kem() {
        return fail(format!("{algorithm} is not a KEM algorithm"));
    }
    Ok(key)
}

/// Clave ML-DSA nueva (`"ML-DSA-44"`, `"ML-DSA-65"`, `"ML-DSA-87"`).
pub fn generate_signing_key(algorithm: &str) -> PqResult<PrivateKey> {
    let key = PrivateKey::generate(algorithm)?;
    if !key.is_signature() {
        return fail(format!("{algorithm} is not a signature algorithm"));
    }
    Ok(key)
}

pub fn sign(private_key: &PrivateKey, message: &[u8], context: &[u8]) -> PqResult<Vec<u8>> {
    private_key.sign(message, context)
}

pub fn verify(public_key: &PublicKey, message: &[u8], signature: &[u8], context: &[u8]) -> PqResult<bool> {
    public_key.verify(message, signature, context)
}

// ---------------------------------------------------------- KEM hibrido

fn combine(
    algorithm: Algorithm,
    mlkem_secret: &[u8],
    x: Option<(&[u8; 32], &[u8], &[u8])>, // (secreto, texto cifrado, publica)
) -> [u8; 32] {
    let mut material = COMBINER_LABEL.to_vec();
    material.push(algorithm.id());
    material.extend_from_slice(mlkem_secret);
    if let Some((secret, ciphertext, public)) = x {
        material.extend_from_slice(secret);
        material.extend_from_slice(ciphertext);
        material.extend_from_slice(public);
    }
    sha3_256(&material)
}

/// `(secreto compartido, encapsulacion)` para una clave publica KEM.
pub fn encapsulate(public_key: &PublicKey) -> PqResult<([u8; 32], Vec<u8>)> {
    let kem = public_key
        .algorithm
        .kem()
        .ok_or_else(|| PqError(format!("{} is not a KEM key", public_key.algorithm.name())))?;
    let (ml_public, x_public) = public_key.kem_parts()?;
    let (ml_secret, mut encapsulation) = kem.encapsulate(ml_public).map_err(|e| PqError(e.to_string()))?;
    let shared = match x_public {
        Some(x_public) => {
            let (ephemeral, x_ciphertext) = ec::x25519_keypair();
            let x_secret = ec::x25519_shared(&ephemeral, x_public)
                .ok_or_else(|| PqError("X25519 produced the all-zero secret (low-order peer point)".into()))?;
            encapsulation.extend_from_slice(&x_ciphertext);
            combine(
                public_key.algorithm,
                &ml_secret,
                Some((&x_secret, &x_ciphertext, x_public)),
            )
        }
        None => combine(public_key.algorithm, &ml_secret, None),
    };
    Ok((shared, encapsulation))
}

/// Recupera el secreto que produjo [`encapsulate`].
pub fn decapsulate(private_key: &PrivateKey, encapsulation: &[u8]) -> PqResult<[u8; 32]> {
    let algorithm = private_key.algorithm;
    let Some(kem) = algorithm.kem() else {
        return fail(format!("{} is not a KEM key", algorithm.name()));
    };
    if encapsulation.len() != algorithm.encapsulation_size() {
        return fail("encapsulation has the wrong length for this key");
    }
    let e = private_key.expanded();
    let (ml_ciphertext, x_ciphertext) = encapsulation.split_at(kem.ciphertext_size());
    let ml_secret = kem
        .decapsulate(&e.secret, ml_ciphertext)
        .map_err(|e| PqError(e.to_string()))?;
    match (e.x_private, e.x_public) {
        (Some(x_private), Some(x_public)) => {
            let x_secret = ec::x25519_shared(&x_private, x_ciphertext)
                .ok_or_else(|| PqError("X25519 produced the all-zero secret (low-order peer point)".into()))?;
            Ok(combine(
                algorithm,
                &ml_secret,
                Some((&x_secret, x_ciphertext, &x_public)),
            ))
        }
        _ => Ok(combine(algorithm, &ml_secret, None)),
    }
}

fn keys_for(shared: &[u8; 32], header: &[u8]) -> (Vec<u8>, [u8; 12]) {
    let prk = hkdf_extract(HashAlg::Sha256, &[], shared);
    let material = hkdf_expand(HashAlg::Sha256, &prk, &[SEAL_INFO, header].concat(), 44);
    let nonce: [u8; 12] = material[32..].try_into().expect("44 bytes");
    (material[..32].to_vec(), nonce)
}

/// Cifra `plaintext` para quien tenga la clave privada.
///
/// `aad` se autentica sin cifrarse: liga el texto cifrado a su contexto (un
/// id de usuario, la clave de un registro) para que no se pueda mover.
pub fn seal(public_key: &PublicKey, plaintext: &[u8], aad: &[u8]) -> PqResult<Vec<u8>> {
    let (shared, encapsulation) = encapsulate(public_key)?;
    let mut header = SEALED_MAGIC.to_vec();
    header.extend_from_slice(&[SEALED_VERSION, public_key.algorithm.id()]);
    header.extend_from_slice(&encapsulation);
    let (key, nonce) = keys_for(&shared, &header);
    let mut body = plaintext.to_vec();
    Aead::new(AeadAlg::ChaCha20Poly1305, &key).seal_in_place(&nonce, &[&header[..], aad].concat(), &mut body);
    header.extend_from_slice(&body);
    Ok(header)
}

/// Descifra lo que produjo [`seal`]; error si se altero algo.
pub fn open_sealed(private_key: &PrivateKey, sealed: &[u8], aad: &[u8]) -> PqResult<Vec<u8>> {
    if sealed.len() < 6 || !sealed.starts_with(SEALED_MAGIC) {
        return fail("not a wsbuilder sealed message");
    }
    if sealed[4] != SEALED_VERSION {
        return fail(format!("unsupported sealed message version {}", sealed[4]));
    }
    if sealed[5] != private_key.algorithm.id() {
        return fail("the message was sealed for a different kind of key");
    }
    if !private_key.is_kem() {
        return fail(format!("{} is not a KEM key", private_key.algorithm.name()));
    }
    let end = 6 + private_key.algorithm.encapsulation_size();
    if sealed.len() < end + TAG_SIZE {
        return fail("sealed message is truncated");
    }
    let header = &sealed[..end];
    let shared = decapsulate(private_key, &sealed[6..end])?;
    let (key, nonce) = keys_for(&shared, header);
    let mut body = sealed[end..].to_vec();
    if !Aead::new(AeadAlg::ChaCha20Poly1305, &key).open_in_place(&nonce, &[header, aad].concat(), &mut body) {
        return fail("authentication failed: wrong key or tampered data");
    }
    Ok(body)
}

/// Que proteccion poscuantica ofrece esta instalacion, por capa.
pub fn status() -> Json {
    let mut kem: Vec<&str> = vec!["ML-KEM-512", "ML-KEM-768", "ML-KEM-1024"];
    kem.sort_unstable();
    let mut signatures: Vec<&str> = SIGNATURE_ALGORITHMS.iter().map(|a| a.name()).collect();
    signatures.sort_unstable();
    let groups: Vec<&str> = crate::tls::KeyExchange::Hybrid
        .groups()
        .iter()
        .map(|g| g.name())
        .collect();
    crate::obj! {
        "implementation" => "wsbuilder (Rust, std only)",
        "kem" => kem,
        "signatures" => signatures,
        "application" => vec![
            "seal/open_sealed (X25519 + ML-KEM)",
            "ML-DSA signatures",
            "ML-DSA tokens",
            "ML-DSA X.509 certificates",
        ],
        "tcp_tls" => crate::obj! {
            "implementation" => "wsbuilder (own TLS 1.3)",
            "hybrid_by_default" => true,
            "can_select_groups" => true,
            "tls13" => true,
            "groups" => groups,
            "default_policy" => "hybrid",
            "signature_schemes" => vec!["0x0904", "0x0905", "0x0906"],
        },
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn keys_roundtrip_and_errors() {
        for name in [
            "X25519-ML-KEM-768",
            "x25519_ml_kem_1024",
            "ML-KEM-768",
            "ML-KEM-1024",
            "ml-dsa-44",
        ] {
            let key = PrivateKey::generate(name).unwrap();
            let public = key.public_key();
            assert_eq!(public.material.len(), key.algorithm.public_key_size());
            let back = load_private_key(key.to_text()).unwrap();
            assert_eq!(back, key);
            assert_eq!(back.public_key(), public);
            assert_eq!(load_public_key(public.to_text()).unwrap(), public);
            assert_eq!(load_public_key(public.to_bytes()).unwrap(), public);
            // base64 sin armadura y la publica derivada de la privada.
            assert_eq!(load_public_key(base64_encode(&key.to_bytes())).unwrap(), public);
            assert_eq!(public.fingerprint().len(), 64);
        }
        let public = PrivateKey::generate("ML-DSA-65").unwrap().public_key();
        assert_eq!(
            load_private_key(public.to_text()).unwrap_err().0,
            "expected a private key, got a public key"
        );
        assert!(load_key("hola").is_err());
        let mut raw = public.to_bytes();
        raw.pop();
        assert_eq!(load_key(&raw).unwrap_err().0, "ML-DSA-65 key has the wrong length");
        raw[4] = 2;
        assert_eq!(load_key(&raw).unwrap_err().0, "unsupported key version 2");
        assert!(Algorithm::parse("RSA").is_err());
        assert!(generate_kem_key("ML-DSA-65").is_err());
        assert!(generate_signing_key("ML-KEM-768").is_err());
    }

    #[test]
    fn seal_open_and_tampering() {
        for name in ["X25519-ML-KEM-768", "X25519-ML-KEM-1024", "ML-KEM-768", "ML-KEM-1024"] {
            let private = generate_kem_key(name).unwrap();
            let public = private.public_key();
            let blob = seal(&public, b"secreto", b"user:42").unwrap();
            assert_eq!(blob.len(), 6 + private.algorithm.encapsulation_size() + 7 + TAG_SIZE);
            assert_eq!(open_sealed(&private, &blob, b"user:42").unwrap(), b"secreto");
            // Dos sellos del mismo texto son distintos (encapsulacion nueva).
            assert_ne!(seal(&public, b"secreto", b"user:42").unwrap(), blob);
            assert!(open_sealed(&private, &blob, b"user:43").is_err());
            for i in [0, 4, 6, blob.len() / 2, blob.len() - 1] {
                let mut bad = blob.clone();
                bad[i] ^= 1;
                assert!(open_sealed(&private, &bad, b"user:42").is_err(), "byte {i}");
            }
            assert_eq!(
                open_sealed(&private, &blob[..blob.len() - 20], b"user:42")
                    .unwrap_err()
                    .0,
                "sealed message is truncated"
            );
            let other = generate_kem_key(name).unwrap();
            assert!(open_sealed(&other, &blob, b"user:42").is_err());
            let (secret, enc) = encapsulate(&public).unwrap();
            assert_eq!(decapsulate(&private, &enc).unwrap(), secret);
        }
        let a = generate_kem_key("ML-KEM-768").unwrap();
        let b = generate_kem_key("X25519-ML-KEM-768").unwrap();
        let blob = seal(&a.public_key(), b"", b"").unwrap();
        assert_eq!(
            open_sealed(&b, &blob, b"").unwrap_err().0,
            "the message was sealed for a different kind of key"
        );
        assert_eq!(open_sealed(&a, &blob, b"").unwrap(), b"");
        let signer = generate_signing_key("ML-DSA-44").unwrap();
        assert!(seal(&signer.public_key(), b"x", b"").is_err());
    }

    #[test]
    fn signatures() {
        let key = generate_signing_key("ML-DSA-44").unwrap();
        let public = key.public_key();
        let sig = sign(&key, b"hola", b"ctx").unwrap();
        assert!(verify(&public, b"hola", &sig, b"ctx").unwrap());
        assert!(!verify(&public, b"hola", &sig, b"otro").unwrap());
        assert_eq!(
            key.sign_with(b"hola", b"", true).unwrap(),
            key.sign_with(b"hola", b"", true).unwrap()
        );
        let kem = generate_kem_key("ML-KEM-768").unwrap();
        assert!(kem.sign(b"x", b"").is_err());
        assert!(kem.public_key().verify(b"x", b"y", b"").is_err());
        assert_eq!(status().get("kem").unwrap().as_array().unwrap().len(), 3);
    }
}
