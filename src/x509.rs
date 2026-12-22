//! X.509 (RFC 5280) y claves: parseo y emision de certificados, PKCS#8,
//! SEC1 y PKCS#1, verificacion de cadenas y comprobacion de nombres
//! (RFC 6125: solo SAN, comodin en la etiqueta izquierda).
//!
//! Algoritmos: ECDSA P-256/P-384, Ed25519 y RSA (PKCS#1 v1.5 y PSS). Una
//! extension critica desconocida invalida el certificado, como manda el RFC.

use std::net::IpAddr;
use std::sync::OnceLock;

use crate::asn1::{self, Oid, Tlv};
use crate::ec::{self, Curve, EcPrivateKey, EcPublicKey, Ed25519PrivateKey};
use crate::hash::HashAlg;
use crate::mldsa::{self, MlDsa};
use crate::rsa::{RsaComponents, RsaPrivateKey, RsaPublicKey};

pub const OID_EC_PUBLIC_KEY: &str = "1.2.840.10045.2.1";
pub const OID_P256: &str = "1.2.840.10045.3.1.7";
pub const OID_P384: &str = "1.3.132.0.34";
pub const OID_RSA: &str = "1.2.840.113549.1.1.1";
pub const OID_RSA_PSS: &str = "1.2.840.113549.1.1.10";
pub const OID_ED25519: &str = "1.3.101.112";
pub const OID_ML_DSA_44: &str = "2.16.840.1.101.3.4.3.17";
pub const OID_ML_DSA_65: &str = "2.16.840.1.101.3.4.3.18";
pub const OID_ML_DSA_87: &str = "2.16.840.1.101.3.4.3.19";
pub const OID_SHA256: &str = "2.16.840.1.101.3.4.2.1";
pub const OID_SHA384: &str = "2.16.840.1.101.3.4.2.2";
pub const OID_SHA512: &str = "2.16.840.1.101.3.4.2.3";

pub const OID_CN: &str = "2.5.4.3";
pub const OID_O: &str = "2.5.4.10";
pub const OID_C: &str = "2.5.4.6";
pub const OID_SAN: &str = "2.5.29.17";
pub const OID_BASIC_CONSTRAINTS: &str = "2.5.29.19";
pub const OID_KEY_USAGE: &str = "2.5.29.15";
pub const OID_EXT_KEY_USAGE: &str = "2.5.29.37";
pub const OID_SKI: &str = "2.5.29.14";
pub const OID_AKI: &str = "2.5.29.35";
pub const OID_NAME_CONSTRAINTS: &str = "2.5.29.30";
pub const OID_SERVER_AUTH: &str = "1.3.6.1.5.5.7.3.1";
pub const OID_CLIENT_AUTH: &str = "1.3.6.1.5.5.7.3.2";
pub const OID_ANY_EKU: &str = "2.5.29.37.0";

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct X509Error(pub String);

impl std::fmt::Display for X509Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for X509Error {}

impl From<asn1::Asn1Error> for X509Error {
    fn from(e: asn1::Asn1Error) -> Self {
        X509Error(e.to_string())
    }
}

pub type X509Result<T> = Result<T, X509Error>;

fn fail<T>(msg: impl Into<String>) -> X509Result<T> {
    Err(X509Error(msg.into()))
}

// ------------------------------------------------------------- algoritmos

/// Algoritmo de firma (de certificado o de `CertificateVerify`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum SignatureAlgorithm {
    EcdsaSha256,
    EcdsaSha384,
    EcdsaSha512,
    RsaPkcs1Sha256,
    RsaPkcs1Sha384,
    RsaPkcs1Sha512,
    RsaPssSha256,
    RsaPssSha384,
    RsaPssSha512,
    Ed25519,
    /// sha1WithRSAEncryption: solo se parsea (raices antiguas); nunca verifica.
    RsaPkcs1Sha1,
    /// ML-DSA (FIPS 204, RFC 9881): firma "pura" con contexto vacio.
    MlDsa44,
    MlDsa65,
    MlDsa87,
}

impl SignatureAlgorithm {
    pub fn hash(self) -> Option<HashAlg> {
        use SignatureAlgorithm::*;
        match self {
            EcdsaSha256 | RsaPkcs1Sha256 | RsaPssSha256 => Some(HashAlg::Sha256),
            EcdsaSha384 | RsaPkcs1Sha384 | RsaPssSha384 => Some(HashAlg::Sha384),
            EcdsaSha512 | RsaPkcs1Sha512 | RsaPssSha512 => Some(HashAlg::Sha512),
            Ed25519 | RsaPkcs1Sha1 | MlDsa44 | MlDsa65 | MlDsa87 => None,
        }
    }

    /// Conjunto de parametros si es una firma ML-DSA.
    pub fn ml_dsa(self) -> Option<MlDsa> {
        match self {
            SignatureAlgorithm::MlDsa44 => Some(mldsa::ML_DSA_44),
            SignatureAlgorithm::MlDsa65 => Some(mldsa::ML_DSA_65),
            SignatureAlgorithm::MlDsa87 => Some(mldsa::ML_DSA_87),
            _ => None,
        }
    }

    fn for_ml_dsa(dsa: MlDsa) -> SignatureAlgorithm {
        match dsa.name {
            "ML-DSA-44" => SignatureAlgorithm::MlDsa44,
            "ML-DSA-65" => SignatureAlgorithm::MlDsa65,
            _ => SignatureAlgorithm::MlDsa87,
        }
    }

    fn oid(self) -> &'static str {
        use SignatureAlgorithm::*;
        match self {
            EcdsaSha256 => "1.2.840.10045.4.3.2",
            EcdsaSha384 => "1.2.840.10045.4.3.3",
            EcdsaSha512 => "1.2.840.10045.4.3.4",
            RsaPkcs1Sha256 => "1.2.840.113549.1.1.11",
            RsaPkcs1Sha384 => "1.2.840.113549.1.1.12",
            RsaPkcs1Sha512 => "1.2.840.113549.1.1.13",
            RsaPssSha256 | RsaPssSha384 | RsaPssSha512 => OID_RSA_PSS,
            Ed25519 => OID_ED25519,
            RsaPkcs1Sha1 => "1.2.840.113549.1.1.5",
            MlDsa44 => OID_ML_DSA_44,
            MlDsa65 => OID_ML_DSA_65,
            MlDsa87 => OID_ML_DSA_87,
        }
    }

    pub fn name(self) -> &'static str {
        use SignatureAlgorithm::*;
        match self {
            EcdsaSha256 => "ecdsa-with-SHA256",
            EcdsaSha384 => "ecdsa-with-SHA384",
            EcdsaSha512 => "ecdsa-with-SHA512",
            RsaPkcs1Sha256 => "sha256WithRSAEncryption",
            RsaPkcs1Sha384 => "sha384WithRSAEncryption",
            RsaPkcs1Sha512 => "sha512WithRSAEncryption",
            RsaPssSha256 => "rsassa-pss-sha256",
            RsaPssSha384 => "rsassa-pss-sha384",
            RsaPssSha512 => "rsassa-pss-sha512",
            Ed25519 => "ed25519",
            RsaPkcs1Sha1 => "sha1WithRSAEncryption",
            MlDsa44 => "ML-DSA-44",
            MlDsa65 => "ML-DSA-65",
            MlDsa87 => "ML-DSA-87",
        }
    }

    /// `AlgorithmIdentifier` DER.
    pub fn to_der(self) -> Vec<u8> {
        use SignatureAlgorithm::*;
        let pss = |hash_oid: &str, mgf_hash: &str, salt: u64| {
            let h = asn1::seq(&[asn1::oid(hash_oid)]);
            asn1::seq(&[
                asn1::oid(OID_RSA_PSS),
                asn1::seq(&[
                    asn1::context(0, true, &h),
                    asn1::context(
                        1,
                        true,
                        &asn1::seq(&[asn1::oid("1.2.840.113549.1.1.8"), asn1::seq(&[asn1::oid(mgf_hash)])]),
                    ),
                    asn1::context(2, true, &asn1::small_uint(salt)),
                ]),
            ])
        };
        match self {
            EcdsaSha256 | EcdsaSha384 | EcdsaSha512 | Ed25519 | MlDsa44 | MlDsa65 | MlDsa87 => {
                asn1::seq(&[asn1::oid(self.oid())])
            }
            RsaPkcs1Sha256 | RsaPkcs1Sha384 | RsaPkcs1Sha512 | RsaPkcs1Sha1 => {
                asn1::seq(&[asn1::oid(self.oid()), asn1::null()])
            }
            RsaPssSha256 => pss(OID_SHA256, OID_SHA256, 32),
            RsaPssSha384 => pss(OID_SHA384, OID_SHA384, 48),
            RsaPssSha512 => pss(OID_SHA512, OID_SHA512, 64),
        }
    }

    pub fn from_der(tlv: &Tlv) -> X509Result<SignatureAlgorithm> {
        use SignatureAlgorithm::*;
        let mut r = tlv.expect(asn1::TAG_SEQUENCE)?.reader();
        let oid = r.read()?.oid()?.to_dotted();
        Ok(match oid.as_str() {
            "1.2.840.10045.4.3.2" => EcdsaSha256,
            "1.2.840.10045.4.3.3" => EcdsaSha384,
            "1.2.840.10045.4.3.4" => EcdsaSha512,
            "1.2.840.113549.1.1.11" => RsaPkcs1Sha256,
            "1.2.840.113549.1.1.12" => RsaPkcs1Sha384,
            "1.2.840.113549.1.1.13" => RsaPkcs1Sha512,
            "1.2.840.113549.1.1.5" => RsaPkcs1Sha1,
            OID_ED25519 => Ed25519,
            OID_ML_DSA_44 | OID_ML_DSA_65 | OID_ML_DSA_87 => {
                if !r.is_empty() {
                    return fail("ML-DSA AlgorithmIdentifier must not have parameters");
                }
                match oid.as_str() {
                    OID_ML_DSA_44 => MlDsa44,
                    OID_ML_DSA_65 => MlDsa65,
                    _ => MlDsa87,
                }
            }
            OID_RSA_PSS => {
                let params = r.read()?.expect(asn1::TAG_SEQUENCE)?;
                let mut p = params.reader();
                let mut hash = OID_SHA256.to_string();
                if let Some(h) = p.read_optional(0xa0)? {
                    hash = h.reader().read()?.reader().read()?.oid()?.to_dotted();
                }
                match hash.as_str() {
                    OID_SHA256 => RsaPssSha256,
                    OID_SHA384 => RsaPssSha384,
                    OID_SHA512 => RsaPssSha512,
                    _ => return fail("unsupported RSA-PSS hash"),
                }
            }
            other => return fail(format!("unsupported signature algorithm {other}")),
        })
    }

    /// Codigo `SignatureScheme` de TLS 1.3.
    pub fn tls_scheme(self) -> u16 {
        use SignatureAlgorithm::*;
        match self {
            EcdsaSha256 => 0x0403,
            EcdsaSha384 => 0x0503,
            EcdsaSha512 => 0x0603,
            RsaPkcs1Sha256 => 0x0401,
            RsaPkcs1Sha384 => 0x0501,
            RsaPkcs1Sha512 => 0x0601,
            RsaPssSha256 => 0x0804,
            RsaPssSha384 => 0x0805,
            RsaPssSha512 => 0x0806,
            Ed25519 => 0x0807,
            RsaPkcs1Sha1 => 0x0201,
            MlDsa44 => 0x0904,
            MlDsa65 => 0x0905,
            MlDsa87 => 0x0906,
        }
    }

    pub fn from_tls_scheme(code: u16) -> Option<SignatureAlgorithm> {
        use SignatureAlgorithm::*;
        Some(match code {
            0x0403 => EcdsaSha256,
            0x0503 => EcdsaSha384,
            0x0603 => EcdsaSha512,
            0x0401 => RsaPkcs1Sha256,
            0x0501 => RsaPkcs1Sha384,
            0x0601 => RsaPkcs1Sha512,
            0x0804 | 0x0809 => RsaPssSha256,
            0x0805 | 0x080a => RsaPssSha384,
            0x0806 | 0x080b => RsaPssSha512,
            0x0807 => Ed25519,
            0x0904 => MlDsa44,
            0x0905 => MlDsa65,
            0x0906 => MlDsa87,
            _ => return None,
        })
    }
}

// ------------------------------------------------------------------ claves

/// Clave publica de un certificado.
#[derive(Clone, Debug)]
pub enum PublicKey {
    Ec(EcPublicKey),
    Ed25519([u8; 32]),
    Rsa(RsaPublicKey),
    /// ML-DSA: parametros y clave publica codificada (FIPS 204).
    MlDsa(MlDsa, Vec<u8>),
    /// Algoritmo no soportado (p. ej. P-521 en una raiz): no verifica nada.
    Unsupported(String),
}

impl PublicKey {
    /// Desde `SubjectPublicKeyInfo` DER.
    pub fn from_spki(der: &[u8]) -> X509Result<PublicKey> {
        let spki = asn1::parse_single(der)?.expect(asn1::TAG_SEQUENCE)?;
        let mut r = spki.reader();
        let alg = r.read_tag(asn1::TAG_SEQUENCE)?;
        let key = r.read()?.bit_string()?;
        r.finish()?;
        let mut a = alg.reader();
        let oid = a.read()?.oid()?.to_dotted();
        match oid.as_str() {
            OID_EC_PUBLIC_KEY => {
                let curve = match a.read()?.oid()?.to_dotted().as_str() {
                    OID_P256 => Curve::P256,
                    OID_P384 => Curve::P384,
                    other => return Ok(PublicKey::Unsupported(format!("ec {other}"))),
                };
                EcPublicKey::from_sec1(curve, key)
                    .map(PublicKey::Ec)
                    .ok_or_else(|| X509Error("invalid EC public key".into()))
            }
            OID_ED25519 => Ok(PublicKey::Ed25519(
                key.try_into().map_err(|_| X509Error("invalid Ed25519 key".into()))?,
            )),
            OID_RSA | OID_RSA_PSS => {
                let rk = asn1::parse_single(key)?.expect(asn1::TAG_SEQUENCE)?;
                let mut k = rk.reader();
                let n = k.read()?.uint()?;
                let e = k.read()?.uint()?;
                RsaPublicKey::new(n, e)
                    .map(PublicKey::Rsa)
                    .ok_or_else(|| X509Error("unsupported RSA key".into()))
            }
            OID_ML_DSA_44 | OID_ML_DSA_65 | OID_ML_DSA_87 => {
                let dsa = ml_dsa_for_oid(&oid);
                if !a.is_empty() {
                    return fail("ML-DSA AlgorithmIdentifier must not have parameters");
                }
                if key.len() != dsa.public_key_size() {
                    return fail(format!("invalid {} public key", dsa.name));
                }
                Ok(PublicKey::MlDsa(dsa, key.to_vec()))
            }
            other => Ok(PublicKey::Unsupported(other.to_string())),
        }
    }

    pub fn to_spki(&self) -> Vec<u8> {
        match self {
            PublicKey::Ec(k) => asn1::seq(&[
                asn1::seq(&[asn1::oid(OID_EC_PUBLIC_KEY), asn1::oid(curve_oid(k.curve))]),
                asn1::bit_string(&k.point),
            ]),
            PublicKey::Ed25519(k) => asn1::seq(&[asn1::seq(&[asn1::oid(OID_ED25519)]), asn1::bit_string(k)]),
            PublicKey::Rsa(k) => asn1::seq(&[
                asn1::seq(&[asn1::oid(OID_RSA), asn1::null()]),
                asn1::bit_string(&asn1::seq(&[
                    asn1::uint(&k.modulus_bytes()),
                    asn1::uint(&k.exponent_bytes()),
                ])),
            ]),
            PublicKey::MlDsa(dsa, k) => {
                asn1::seq(&[SignatureAlgorithm::for_ml_dsa(*dsa).to_der(), asn1::bit_string(k)])
            }
            PublicKey::Unsupported(_) => Vec::new(),
        }
    }

    /// Los bytes de la clave dentro del BIT STRING (base del SKI).
    pub fn key_bytes(&self) -> Vec<u8> {
        let spki = self.to_spki();
        let top = asn1::parse_single(&spki).expect("own SPKI");
        let mut r = top.reader();
        let _ = r.read();
        r.read()
            .and_then(|t| t.bit_string().map(<[u8]>::to_vec))
            .unwrap_or_default()
    }

    pub fn kind(&self) -> &'static str {
        match self {
            PublicKey::Ec(k) => k.curve.name(),
            PublicKey::Ed25519(_) => "ed25519",
            PublicKey::Rsa(_) => "rsa",
            PublicKey::MlDsa(dsa, _) => dsa.name,
            PublicKey::Unsupported(_) => "unsupported",
        }
    }

    /// Verifica una firma (DER para ECDSA) con el algoritmo dado.
    pub fn verify(&self, alg: SignatureAlgorithm, message: &[u8], signature: &[u8]) -> bool {
        use SignatureAlgorithm::*;
        match (self, alg) {
            (PublicKey::Ec(k), EcdsaSha256 | EcdsaSha384 | EcdsaSha512) => {
                let Some((r, s)) = ecdsa_sig_from_der(signature) else {
                    return false;
                };
                k.verify(message, alg.hash().unwrap(), &r, &s)
            }
            (PublicKey::Ed25519(k), Ed25519) => ec::ed25519_verify(k, message, signature),
            (PublicKey::Rsa(k), RsaPkcs1Sha256 | RsaPkcs1Sha384 | RsaPkcs1Sha512) => {
                let h = alg.hash().unwrap();
                k.verify_pkcs1v15(h, &h.digest(message), signature)
            }
            (PublicKey::Rsa(k), RsaPssSha256 | RsaPssSha384 | RsaPssSha512) => {
                let h = alg.hash().unwrap();
                k.verify_pss(h, &h.digest(message), signature)
            }
            (PublicKey::MlDsa(dsa, k), MlDsa44 | MlDsa65 | MlDsa87) => {
                alg.ml_dsa() == Some(*dsa) && dsa.verify(k, message, signature, b"")
            }
            _ => false,
        }
    }
}

fn ml_dsa_for_oid(oid: &str) -> MlDsa {
    match oid {
        OID_ML_DSA_44 => mldsa::ML_DSA_44,
        OID_ML_DSA_65 => mldsa::ML_DSA_65,
        _ => mldsa::ML_DSA_87,
    }
}

fn curve_oid(c: Curve) -> &'static str {
    match c {
        Curve::P256 => OID_P256,
        Curve::P384 => OID_P384,
    }
}

pub fn ecdsa_sig_to_der(r: &[u8], s: &[u8]) -> Vec<u8> {
    asn1::seq(&[asn1::uint(r), asn1::uint(s)])
}

pub fn ecdsa_sig_from_der(der: &[u8]) -> Option<(Vec<u8>, Vec<u8>)> {
    let top = asn1::parse_single(der).ok()?.expect(asn1::TAG_SEQUENCE).ok()?;
    let mut r = top.reader();
    let a = r.read().ok()?.uint().ok()?.to_vec();
    let b = r.read().ok()?.uint().ok()?.to_vec();
    r.finish().ok()?;
    Some((a, b))
}

/// Clave privada para firmar certificados y handshakes.
#[derive(Clone, Debug)]
pub enum PrivateKey {
    Ec(EcPrivateKey),
    Ed25519(Ed25519PrivateKey),
    Rsa(Box<RsaPrivateKey>),
    MlDsa(Box<MlDsaPrivateKey>),
}

/// Clave privada ML-DSA: la semilla de 32 bytes (si se conoce) y la forma
/// expandida de FIPS 204 con su clave publica.
#[derive(Clone)]
pub struct MlDsaPrivateKey {
    pub dsa: MlDsa,
    pub seed: Option<[u8; 32]>,
    pub expanded: Vec<u8>,
    pub public: Vec<u8>,
}

impl std::fmt::Debug for MlDsaPrivateKey {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("MlDsaPrivateKey")
            .field("dsa", &self.dsa.name)
            .finish_non_exhaustive()
    }
}

impl MlDsaPrivateKey {
    pub fn from_seed(dsa: MlDsa, seed: [u8; 32]) -> MlDsaPrivateKey {
        let (public, expanded) = dsa.keygen_from_seed(&seed);
        MlDsaPrivateKey {
            dsa,
            seed: Some(seed),
            expanded,
            public,
        }
    }

    pub fn from_expanded(dsa: MlDsa, expanded: &[u8]) -> X509Result<MlDsaPrivateKey> {
        if expanded.len() != dsa.private_key_size() {
            return fail(format!("invalid {} private key", dsa.name));
        }
        let public = dsa
            .public_key_from_private(expanded)
            .map_err(|e| X509Error(e.to_string()))?;
        Ok(MlDsaPrivateKey {
            dsa,
            seed: None,
            expanded: expanded.to_vec(),
            public,
        })
    }

    pub fn generate(dsa: MlDsa) -> MlDsaPrivateKey {
        let mut seed = [0u8; 32];
        crate::crypto::random_bytes(&mut seed);
        MlDsaPrivateKey::from_seed(dsa, seed)
    }
}

impl PrivateKey {
    /// P-256, el tipo por defecto (`KEY_EC`).
    pub fn generate_ec() -> PrivateKey {
        PrivateKey::Ec(EcPrivateKey::generate(Curve::P256))
    }

    pub fn generate_rsa(bits: usize) -> X509Result<PrivateKey> {
        if bits < 2048 {
            return fail("RSA keys must be at least 2048 bits");
        }
        Ok(PrivateKey::Rsa(Box::new(RsaPrivateKey::generate(bits))))
    }

    /// ML-DSA-44/65/87 nueva (semilla aleatoria).
    pub fn generate_mldsa(dsa: MlDsa) -> PrivateKey {
        PrivateKey::MlDsa(Box::new(MlDsaPrivateKey::generate(dsa)))
    }

    pub fn public_key(&self) -> PublicKey {
        match self {
            PrivateKey::MlDsa(k) => PublicKey::MlDsa(k.dsa, k.public.clone()),
            PrivateKey::Ec(k) => PublicKey::Ec(k.public_key()),
            PrivateKey::Ed25519(k) => PublicKey::Ed25519(k.public_key()),
            PrivateKey::Rsa(k) => PublicKey::Rsa(k.public_key().clone()),
        }
    }

    /// Algoritmo con el que esta clave firma certificados.
    pub fn default_signature_algorithm(&self) -> SignatureAlgorithm {
        match self {
            PrivateKey::Ec(k) if k.curve == Curve::P384 => SignatureAlgorithm::EcdsaSha384,
            PrivateKey::Ec(_) => SignatureAlgorithm::EcdsaSha256,
            PrivateKey::Ed25519(_) => SignatureAlgorithm::Ed25519,
            PrivateKey::Rsa(_) => SignatureAlgorithm::RsaPkcs1Sha256,
            PrivateKey::MlDsa(k) => SignatureAlgorithm::for_ml_dsa(k.dsa),
        }
    }

    pub fn sign(&self, alg: SignatureAlgorithm, message: &[u8]) -> X509Result<Vec<u8>> {
        use SignatureAlgorithm::*;
        match (self, alg) {
            (PrivateKey::Ec(k), EcdsaSha256 | EcdsaSha384 | EcdsaSha512) => {
                let (r, s) = k.sign(message, alg.hash().unwrap());
                Ok(ecdsa_sig_to_der(&r, &s))
            }
            (PrivateKey::Ed25519(k), Ed25519) => Ok(k.sign(message).to_vec()),
            (PrivateKey::Rsa(k), RsaPkcs1Sha256 | RsaPkcs1Sha384 | RsaPkcs1Sha512) => {
                let h = alg.hash().unwrap();
                k.sign_pkcs1v15(h, &h.digest(message))
                    .ok_or_else(|| X509Error("RSA key too small".into()))
            }
            (PrivateKey::Rsa(k), RsaPssSha256 | RsaPssSha384 | RsaPssSha512) => {
                let h = alg.hash().unwrap();
                k.sign_pss(h, &h.digest(message))
                    .ok_or_else(|| X509Error("RSA key too small".into()))
            }
            (PrivateKey::MlDsa(k), MlDsa44 | MlDsa65 | MlDsa87) if alg.ml_dsa() == Some(k.dsa) => k
                .dsa
                .sign(&k.expanded, message, b"")
                .map_err(|e| X509Error(e.to_string())),
            _ => fail(format!("key cannot sign with {}", alg.name())),
        }
    }

    /// PKCS#8 `PrivateKeyInfo` DER.
    pub fn to_pkcs8_der(&self) -> Vec<u8> {
        match self {
            PrivateKey::Ec(k) => {
                let inner = asn1::seq(&[
                    asn1::small_uint(1),
                    asn1::octet_string(&k.to_bytes()),
                    asn1::context(1, true, &asn1::bit_string(&k.public_key().point)),
                ]);
                asn1::seq(&[
                    asn1::small_uint(0),
                    asn1::seq(&[asn1::oid(OID_EC_PUBLIC_KEY), asn1::oid(curve_oid(k.curve))]),
                    asn1::octet_string(&inner),
                ])
            }
            PrivateKey::Ed25519(k) => asn1::seq(&[
                asn1::small_uint(0),
                asn1::seq(&[asn1::oid(OID_ED25519)]),
                asn1::octet_string(&asn1::octet_string(k.seed())),
            ]),
            PrivateKey::Rsa(k) => {
                let c = k.components();
                let mut parts = vec![asn1::small_uint(0)];
                parts.extend(c.iter().map(|v| asn1::uint(v)));
                asn1::seq(&[
                    asn1::small_uint(0),
                    asn1::seq(&[asn1::oid(OID_RSA), asn1::null()]),
                    asn1::octet_string(&asn1::seq(&parts)),
                ])
            }
            // RFC 9881: la forma `seed` ([0] IMPLICIT) cuando se conoce la
            // semilla, como hace OpenSSL 3.5; si no, la expandida.
            PrivateKey::MlDsa(k) => {
                let inner = match &k.seed {
                    Some(seed) => asn1::tlv(0x80, seed),
                    None => asn1::octet_string(&k.expanded),
                };
                asn1::seq(&[
                    asn1::small_uint(0),
                    SignatureAlgorithm::for_ml_dsa(k.dsa).to_der(),
                    asn1::octet_string(&inner),
                ])
            }
        }
    }

    pub fn to_pem(&self) -> String {
        asn1::pem_encode("PRIVATE KEY", &self.to_pkcs8_der())
    }

    /// Primera clave de un PEM: PKCS#8, SEC1 (`EC PRIVATE KEY`) o PKCS#1.
    pub fn from_pem(pem: &str) -> X509Result<PrivateKey> {
        for (label, der) in asn1::pem_decode(pem) {
            match label.as_str() {
                "PRIVATE KEY" => return PrivateKey::from_pkcs8_der(&der),
                "EC PRIVATE KEY" => return parse_sec1(&der, None),
                "RSA PRIVATE KEY" => return parse_pkcs1(&der),
                "ENCRYPTED PRIVATE KEY" => return fail("encrypted private keys are not supported yet"),
                _ => {}
            }
        }
        fail("no private key found in PEM")
    }

    pub fn from_pkcs8_der(der: &[u8]) -> X509Result<PrivateKey> {
        let top = asn1::parse_single(der)?.expect(asn1::TAG_SEQUENCE)?;
        let mut r = top.reader();
        let version = r.read()?.small_uint()?;
        if version > 1 {
            return fail("unsupported PKCS#8 version");
        }
        let alg = r.read_tag(asn1::TAG_SEQUENCE)?;
        let key = r.read_tag(asn1::TAG_OCTET_STRING)?.value;
        let mut a = alg.reader();
        match a.read()?.oid()?.to_dotted().as_str() {
            OID_EC_PUBLIC_KEY => {
                let curve = a.read()?.oid()?;
                parse_sec1(key, Some(curve))
            }
            OID_ED25519 => {
                let seed = asn1::parse_single(key)?.expect(asn1::TAG_OCTET_STRING)?.value;
                let seed: [u8; 32] = seed.try_into().map_err(|_| X509Error("invalid Ed25519 key".into()))?;
                Ok(PrivateKey::Ed25519(Ed25519PrivateKey::from_seed(&seed)))
            }
            OID_RSA => parse_pkcs1(key),
            oid @ (OID_ML_DSA_44 | OID_ML_DSA_65 | OID_ML_DSA_87) => {
                parse_mldsa_private(ml_dsa_for_oid(oid), key).map(|k| PrivateKey::MlDsa(Box::new(k)))
            }
            other => fail(format!("unsupported key algorithm {other}")),
        }
    }
}

/// `ML-DSA-PrivateKey ::= CHOICE { seed [0] IMPLICIT OCTET STRING (32),
/// expandedKey OCTET STRING, both SEQUENCE { seed, expandedKey } }`.
fn parse_mldsa_private(dsa: MlDsa, der: &[u8]) -> X509Result<MlDsaPrivateKey> {
    let seed_of = |v: &[u8]| -> X509Result<[u8; 32]> {
        v.try_into()
            .map_err(|_| X509Error(format!("invalid {} seed", dsa.name)))
    };
    let tlv = asn1::parse_single(der)?;
    match tlv.tag {
        0x80 => Ok(MlDsaPrivateKey::from_seed(dsa, seed_of(tlv.value)?)),
        asn1::TAG_OCTET_STRING => MlDsaPrivateKey::from_expanded(dsa, tlv.value),
        asn1::TAG_SEQUENCE => {
            let mut r = tlv.reader();
            let seed = seed_of(r.read_tag(asn1::TAG_OCTET_STRING)?.value)?;
            let expanded = r.read_tag(asn1::TAG_OCTET_STRING)?.value;
            r.finish()?;
            let key = MlDsaPrivateKey::from_seed(dsa, seed);
            if !crate::crypto::constant_time_eq(&key.expanded, expanded) {
                return fail(format!("{} seed and expanded key do not match", dsa.name));
            }
            Ok(key)
        }
        _ => fail(format!("invalid {} private key encoding", dsa.name)),
    }
}

fn parse_sec1(der: &[u8], curve_oid_hint: Option<Oid>) -> X509Result<PrivateKey> {
    let top = asn1::parse_single(der)?.expect(asn1::TAG_SEQUENCE)?;
    let mut r = top.reader();
    if r.read()?.small_uint()? != 1 {
        return fail("unsupported EC key version");
    }
    let d = r.read_tag(asn1::TAG_OCTET_STRING)?.value;
    let mut oid = curve_oid_hint;
    if let Some(params) = r.read_optional(0xa0)? {
        oid = Some(params.reader().read()?.oid()?);
    }
    let curve = match oid.map(|o| o.to_dotted()).as_deref() {
        Some(OID_P256) => Curve::P256,
        Some(OID_P384) => Curve::P384,
        _ => return fail("unsupported or missing EC curve"),
    };
    EcPrivateKey::from_bytes(curve, d)
        .map(PrivateKey::Ec)
        .ok_or_else(|| X509Error("invalid EC private key".into()))
}

fn parse_pkcs1(der: &[u8]) -> X509Result<PrivateKey> {
    let top = asn1::parse_single(der)?.expect(asn1::TAG_SEQUENCE)?;
    let mut r = top.reader();
    r.read()?; // version
    let n = r.read()?.uint()?;
    let e = r.read()?.uint()?;
    let d = r.read()?.uint()?;
    let p = r.read()?.uint()?;
    let q = r.read()?.uint()?;
    RsaPrivateKey::from_components(&RsaComponents { n, e, d, p, q })
        .map(|k| PrivateKey::Rsa(Box::new(k)))
        .ok_or_else(|| X509Error("invalid RSA private key".into()))
}

// ---------------------------------------------------------------- nombres

/// Nombre distinguido: el DER original y sus atributos.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Name {
    pub der: Vec<u8>,
    pub attributes: Vec<(Oid, String)>,
}

impl Name {
    fn parse(tlv: &Tlv) -> X509Result<Name> {
        let seq = tlv.expect(asn1::TAG_SEQUENCE)?;
        let mut attributes = Vec::new();
        let mut rdns = seq.reader();
        while !rdns.is_empty() {
            let set = rdns.read_tag(asn1::TAG_SET)?;
            let mut atvs = set.reader();
            while !atvs.is_empty() {
                let atv = atvs.read_tag(asn1::TAG_SEQUENCE)?;
                let mut a = atv.reader();
                let oid = a.read()?.oid()?;
                let value = a.read()?;
                let text = value
                    .string()
                    .unwrap_or_else(|_| String::from_utf8_lossy(value.value).into_owned());
                attributes.push((oid, text));
            }
        }
        Ok(Name {
            der: tlv.raw.to_vec(),
            attributes,
        })
    }

    /// CN, O y C en ese orden (lo que emite [`crate::pki`]).
    pub fn build(common_name: &str, organization: Option<&str>, country: Option<&str>) -> X509Result<Name> {
        let mut rdns = vec![(OID_CN, asn1::utf8(common_name))];
        if let Some(o) = organization {
            rdns.push((OID_O, asn1::utf8(o)));
        }
        if let Some(c) = country {
            let c = c.trim().to_ascii_uppercase();
            if c.len() != 2 {
                return fail("country must be a two-letter code");
            }
            rdns.push((OID_C, asn1::printable(&c)));
        }
        let der = asn1::seq(
            &rdns
                .iter()
                .map(|(oid, value)| asn1::set(&[asn1::seq(&[asn1::oid(oid), value.clone()])]))
                .collect::<Vec<_>>(),
        );
        Name::parse(&asn1::parse_single(&der)?)
    }

    pub fn common_name(&self) -> Option<&str> {
        self.attributes
            .iter()
            .find(|(o, _)| o.is(OID_CN))
            .map(|(_, v)| v.as_str())
    }

    /// Forma RFC 4514 ("CN=x,O=y"), del RDN mas especifico al menos.
    pub fn rfc4514(&self) -> String {
        let label = |o: &Oid| match o.to_dotted().as_str() {
            OID_CN => "CN".to_string(),
            OID_O => "O".to_string(),
            OID_C => "C".to_string(),
            "2.5.4.11" => "OU".to_string(),
            "2.5.4.7" => "L".to_string(),
            "2.5.4.8" => "ST".to_string(),
            "2.5.4.5" => "serialNumber".to_string(),
            other => other.to_string(),
        };
        self.attributes
            .iter()
            .rev()
            .map(|(o, v)| {
                let escaped: String = v
                    .chars()
                    .flat_map(|c| {
                        if ",+\"\\<>;=".contains(c) {
                            vec!['\\', c]
                        } else {
                            vec![c]
                        }
                    })
                    .collect();
                format!("{}={}", label(o), escaped)
            })
            .collect::<Vec<_>>()
            .join(",")
    }
}

// ----------------------------------------------------------- certificados

#[derive(Clone, Debug, Default)]
pub struct NameConstraints {
    pub permitted_dns: Vec<String>,
    pub excluded_dns: Vec<String>,
    pub permitted_ip: Vec<(Vec<u8>, Vec<u8>)>,
    pub excluded_ip: Vec<(Vec<u8>, Vec<u8>)>,
}

/// Certificado parseado. `der` y `tbs` son los bytes exactos recibidos.
#[derive(Clone, Debug)]
pub struct Certificate {
    pub der: Vec<u8>,
    pub tbs: Vec<u8>,
    pub version: u64,
    pub serial: Vec<u8>,
    pub signature_algorithm: SignatureAlgorithm,
    pub signature: Vec<u8>,
    pub issuer: Name,
    pub subject: Name,
    pub not_before: i64,
    pub not_after: i64,
    pub spki: Vec<u8>,
    pub public_key: PublicKey,
    pub dns_names: Vec<String>,
    pub ip_addresses: Vec<IpAddr>,
    pub is_ca: Option<bool>,
    pub path_len: Option<u64>,
    pub key_usage: Option<Vec<bool>>,
    pub ext_key_usage: Option<Vec<String>>,
    pub subject_key_id: Option<Vec<u8>>,
    pub authority_key_id: Option<Vec<u8>>,
    pub name_constraints: Option<NameConstraints>,
    pub unknown_critical: Vec<String>,
}

const KU_DIGITAL_SIGNATURE: usize = 0;
const KU_KEY_CERT_SIGN: usize = 5;

impl Certificate {
    pub fn from_der(der: &[u8]) -> X509Result<Certificate> {
        let top = asn1::parse_single(der)?.expect(asn1::TAG_SEQUENCE)?;
        let mut r = top.reader();
        let tbs = r.read_tag(asn1::TAG_SEQUENCE)?;
        let outer_alg = SignatureAlgorithm::from_der(&r.read()?)?;
        let signature = r.read()?.bit_string()?.to_vec();
        r.finish()?;

        let mut t = tbs.reader();
        let version = match t.read_optional(0xa0)? {
            Some(v) => v.reader().read()?.small_uint()?,
            None => 0,
        };
        let serial_tlv = t.read_tag(asn1::TAG_INTEGER)?;
        let inner_alg = SignatureAlgorithm::from_der(&t.read()?)?;
        if inner_alg != outer_alg {
            return fail("signature algorithm mismatch");
        }
        let issuer = Name::parse(&t.read()?)?;
        let validity = t.read_tag(asn1::TAG_SEQUENCE)?;
        let mut v = validity.reader();
        let not_before = v.read()?.time()?;
        let not_after = v.read()?.time()?;
        let subject = Name::parse(&t.read()?)?;
        let spki_tlv = t.read_tag(asn1::TAG_SEQUENCE)?;
        let public_key = PublicKey::from_spki(spki_tlv.raw)?;
        let _ = t.read_optional(0x81)?;
        let _ = t.read_optional(0x82)?;
        let mut cert = Certificate {
            der: der.to_vec(),
            tbs: tbs.raw.to_vec(),
            version,
            serial: serial_tlv.value.to_vec(),
            signature_algorithm: outer_alg,
            signature,
            issuer,
            subject,
            not_before,
            not_after,
            spki: spki_tlv.raw.to_vec(),
            public_key,
            dns_names: Vec::new(),
            ip_addresses: Vec::new(),
            is_ca: None,
            path_len: None,
            key_usage: None,
            ext_key_usage: None,
            subject_key_id: None,
            authority_key_id: None,
            name_constraints: None,
            unknown_critical: Vec::new(),
        };
        if let Some(exts) = t.read_optional(0xa3)? {
            let list = exts.reader().read_tag(asn1::TAG_SEQUENCE)?;
            let mut l = list.reader();
            while !l.is_empty() {
                let ext = l.read_tag(asn1::TAG_SEQUENCE)?;
                let mut e = ext.reader();
                let oid = e.read()?.oid()?.to_dotted();
                let critical = match e.read_optional(asn1::TAG_BOOLEAN)? {
                    Some(b) => b.boolean()?,
                    None => false,
                };
                let value = e.read_tag(asn1::TAG_OCTET_STRING)?.value;
                cert.apply_extension(&oid, critical, value)?;
            }
        }
        t.finish()?;
        Ok(cert)
    }

    fn apply_extension(&mut self, oid: &str, critical: bool, value: &[u8]) -> X509Result<()> {
        let v = asn1::parse_single(value)?;
        match oid {
            OID_SAN => {
                let mut r = v.expect(asn1::TAG_SEQUENCE)?.reader();
                while !r.is_empty() {
                    let gn = r.read()?;
                    match gn.tag {
                        0x82 => self
                            .dns_names
                            .push(String::from_utf8_lossy(gn.value).to_ascii_lowercase()),
                        0x87 => {
                            if let Some(ip) = ip_from_bytes(gn.value) {
                                self.ip_addresses.push(ip);
                            }
                        }
                        _ => {}
                    }
                }
            }
            OID_BASIC_CONSTRAINTS => {
                let mut r = v.expect(asn1::TAG_SEQUENCE)?.reader();
                let mut ca = false;
                if let Some(b) = r.read_optional(asn1::TAG_BOOLEAN)? {
                    ca = b.boolean()?;
                }
                if let Some(p) = r.read_optional(asn1::TAG_INTEGER)? {
                    self.path_len = Some(p.small_uint()?);
                }
                self.is_ca = Some(ca);
            }
            OID_KEY_USAGE => self.key_usage = Some(v.bit_flags()?),
            OID_EXT_KEY_USAGE => {
                let mut r = v.expect(asn1::TAG_SEQUENCE)?.reader();
                let mut list = Vec::new();
                while !r.is_empty() {
                    list.push(r.read()?.oid()?.to_dotted());
                }
                self.ext_key_usage = Some(list);
            }
            OID_SKI => self.subject_key_id = Some(v.expect(asn1::TAG_OCTET_STRING)?.value.to_vec()),
            OID_AKI => {
                let mut r = v.expect(asn1::TAG_SEQUENCE)?.reader();
                if let Some(k) = r.read_optional(0x80)? {
                    self.authority_key_id = Some(k.value.to_vec());
                }
            }
            OID_NAME_CONSTRAINTS => {
                let mut nc = NameConstraints::default();
                let mut r = v.expect(asn1::TAG_SEQUENCE)?.reader();
                while !r.is_empty() {
                    let subtrees = r.read()?;
                    let permitted = subtrees.tag == 0xa0;
                    let mut s = subtrees.reader();
                    while !s.is_empty() {
                        let st = s.read_tag(asn1::TAG_SEQUENCE)?;
                        let base = st.reader().read()?;
                        match base.tag {
                            0x82 => {
                                let name = String::from_utf8_lossy(base.value).to_ascii_lowercase();
                                if permitted {
                                    nc.permitted_dns.push(name);
                                } else {
                                    nc.excluded_dns.push(name);
                                }
                            }
                            0x87 if base.value.len() == 8 || base.value.len() == 32 => {
                                let half = base.value.len() / 2;
                                let pair = (base.value[..half].to_vec(), base.value[half..].to_vec());
                                if permitted {
                                    nc.permitted_ip.push(pair);
                                } else {
                                    nc.excluded_ip.push(pair);
                                }
                            }
                            _ if critical => {
                                // Otras formas (email, DN...) no restringen nombres de servidor.
                            }
                            _ => {}
                        }
                    }
                }
                self.name_constraints = Some(nc);
            }
            _ if critical => self.unknown_critical.push(oid.to_string()),
            _ => {}
        }
        Ok(())
    }

    pub fn from_pem(pem: &str) -> X509Result<Certificate> {
        Certificate::all_from_pem(pem)?
            .into_iter()
            .next()
            .ok_or_else(|| X509Error("no certificate found in PEM".into()))
    }

    /// Todos los `CERTIFICATE` del PEM, en orden.
    pub fn all_from_pem(pem: &str) -> X509Result<Vec<Certificate>> {
        asn1::pem_decode(pem)
            .into_iter()
            .filter(|(label, _)| label == "CERTIFICATE")
            .map(|(_, der)| Certificate::from_der(&der))
            .collect()
    }

    pub fn to_pem(&self) -> String {
        asn1::pem_encode("CERTIFICATE", &self.der)
    }

    /// Numero de serie en decimal (como `serial_number` de cryptography).
    pub fn serial_decimal(&self) -> String {
        let mut digits = vec![0u32];
        for b in &self.serial {
            let mut carry = *b as u32;
            for d in digits.iter_mut() {
                let v = *d * 256 + carry;
                *d = v % 10;
                carry = v / 10;
            }
            while carry > 0 {
                digits.push(carry % 10);
                carry /= 10;
            }
        }
        while digits.len() > 1 && *digits.last().unwrap() == 0 {
            digits.pop();
        }
        digits.iter().rev().map(|d| char::from(b'0' + *d as u8)).collect()
    }

    pub fn is_self_issued(&self) -> bool {
        self.issuer.der == self.subject.der
    }

    /// ¿La firma de este certificado la hizo `issuer`?
    pub fn is_signed_by(&self, issuer: &PublicKey) -> bool {
        use SignatureAlgorithm::*;
        match (issuer, self.signature_algorithm) {
            // En X.509 la sal de PSS va en los parametros (OpenSSL usa la
            // maxima); su longitud no afecta a la seguridad de la firma.
            (PublicKey::Rsa(k), alg @ (RsaPssSha256 | RsaPssSha384 | RsaPssSha512)) => {
                let h = alg.hash().unwrap();
                k.verify_pss_salt(h, &h.digest(&self.tbs), &self.signature, None)
            }
            _ => issuer.verify(self.signature_algorithm, &self.tbs, &self.signature),
        }
    }

    pub fn is_valid_at(&self, now: i64) -> bool {
        self.not_before <= now && now <= self.not_after
    }

    /// Comprueba el nombre de servidor contra el SAN (DNS o IP).
    pub fn matches_hostname(&self, host: &str) -> bool {
        let host = host.trim_end_matches('.').to_ascii_lowercase();
        let bare = host.trim_start_matches('[').trim_end_matches(']');
        if let Ok(ip) = bare.parse::<IpAddr>() {
            return self.ip_addresses.contains(&ip);
        }
        self.dns_names
            .iter()
            .any(|pattern| dns_matches(pattern.trim_end_matches('.'), &host))
    }

    fn allows_usage(&self, eku: &str) -> bool {
        self.ext_key_usage
            .as_ref()
            .map_or(true, |list| list.iter().any(|o| o == eku || o == OID_ANY_EKU))
    }
}

fn ip_from_bytes(b: &[u8]) -> Option<IpAddr> {
    match b.len() {
        4 => Some(IpAddr::from(<[u8; 4]>::try_from(b).ok()?)),
        16 => Some(IpAddr::from(<[u8; 16]>::try_from(b).ok()?)),
        _ => None,
    }
}

fn ip_bytes(ip: &IpAddr) -> Vec<u8> {
    match ip {
        IpAddr::V4(v) => v.octets().to_vec(),
        IpAddr::V6(v) => v.octets().to_vec(),
    }
}

/// Coincidencia RFC 6125: comodin solo como etiqueta izquierda completa y
/// con al menos dos etiquetas detras ("*.com" no vale).
fn dns_matches(pattern: &str, host: &str) -> bool {
    if let Some(suffix) = pattern.strip_prefix("*.") {
        if suffix.split('.').count() < 2 || suffix.contains('*') {
            return false;
        }
        match host.split_once('.') {
            Some((label, rest)) => !label.is_empty() && rest == suffix,
            None => false,
        }
    } else {
        !pattern.contains('*') && pattern == host
    }
}

/// ¿`name` cae dentro del subarbol DNS `base` de una restriccion?
fn dns_within(name: &str, base: &str) -> bool {
    let base = base.trim_start_matches('.');
    base.is_empty() || name == base || name.ends_with(&format!(".{base}"))
}

fn ip_within(ip: &[u8], net: &(Vec<u8>, Vec<u8>)) -> bool {
    ip.len() == net.0.len() && ip.iter().zip(&net.0).zip(&net.1).all(|((a, n), m)| a & m == n & m)
}

impl NameConstraints {
    fn check(&self, leaf: &Certificate) -> X509Result<()> {
        for name in &leaf.dns_names {
            let n = name.trim_start_matches("*.");
            if self.excluded_dns.iter().any(|b| dns_within(n, b)) {
                return fail(format!("name {name} is excluded by a name constraint"));
            }
            if !self.permitted_dns.is_empty() && !self.permitted_dns.iter().any(|b| dns_within(n, b)) {
                return fail(format!("name {name} is not permitted by a name constraint"));
            }
        }
        for ip in &leaf.ip_addresses {
            let b = ip_bytes(ip);
            if self.excluded_ip.iter().any(|n| ip_within(&b, n)) {
                return fail(format!("address {ip} is excluded by a name constraint"));
            }
            let same_family: Vec<_> = self.permitted_ip.iter().filter(|n| n.0.len() == b.len()).collect();
            if !same_family.is_empty() && !same_family.iter().any(|n| ip_within(&b, n)) {
                return fail(format!("address {ip} is not permitted by a name constraint"));
            }
        }
        Ok(())
    }
}

// ----------------------------------------------------------------- emision

/// Lo que se puede pedir al emitir un certificado.
#[derive(Clone, Debug)]
pub struct CertificateParams {
    pub subject: Name,
    pub not_before: i64,
    pub not_after: i64,
    pub is_ca: bool,
    pub path_len: Option<u64>,
    /// digitalSignature, nonRepudiation, keyEncipherment, dataEncipherment,
    /// keyAgreement, keyCertSign, cRLSign.
    pub key_usage: Vec<bool>,
    pub ext_key_usage: Vec<&'static str>,
    pub dns_names: Vec<String>,
    pub ip_addresses: Vec<IpAddr>,
}

fn random_serial() -> Vec<u8> {
    let mut s = [0u8; 16];
    crate::crypto::random_bytes(&mut s);
    s[0] &= 0x7f; // positivo
    s[0] |= 0x01; // y sin ceros iniciales
    s.to_vec()
}

fn key_id(key: &PublicKey) -> Vec<u8> {
    crate::crypto::sha1(&key.key_bytes()).to_vec()
}

/// Construye y firma un certificado. Sin `issuer` es autofirmado.
pub fn issue_certificate(
    params: &CertificateParams,
    subject_key: &PublicKey,
    issuer: Option<(&Certificate, &PrivateKey)>,
    self_key: Option<&PrivateKey>,
) -> X509Result<Certificate> {
    let (issuer_name, signer, issuer_public) = match issuer {
        Some((cert, key)) => (cert.subject.der.clone(), key, cert.public_key.clone()),
        None => {
            let key = self_key.ok_or_else(|| X509Error("self-signed certificate needs its key".into()))?;
            (params.subject.der.clone(), key, key.public_key())
        }
    };
    let alg = signer.default_signature_algorithm();
    let ext = |oid: &str, critical: bool, value: Vec<u8>| {
        let mut parts = vec![asn1::oid(oid)];
        if critical {
            parts.push(asn1::boolean(true));
        }
        parts.push(asn1::octet_string(&value));
        asn1::seq(&parts)
    };
    let mut bc = Vec::new();
    if params.is_ca {
        bc.push(asn1::boolean(true));
        if let Some(n) = params.path_len {
            bc.push(asn1::small_uint(n));
        }
    }
    let mut exts = vec![
        ext(OID_BASIC_CONSTRAINTS, true, asn1::seq(&bc)),
        ext(OID_KEY_USAGE, true, asn1::bit_flags(&params.key_usage)),
    ];
    let mut san = Vec::new();
    for n in &params.dns_names {
        san.push(asn1::tlv(0x82, n.as_bytes()));
    }
    for ip in &params.ip_addresses {
        san.push(asn1::tlv(0x87, &ip_bytes(ip)));
    }
    if !san.is_empty() {
        exts.push(ext(OID_SAN, false, asn1::seq(&san)));
    }
    if !params.ext_key_usage.is_empty() {
        exts.push(ext(
            OID_EXT_KEY_USAGE,
            false,
            asn1::seq(&params.ext_key_usage.iter().map(|o| asn1::oid(o)).collect::<Vec<_>>()),
        ));
    }
    exts.push(ext(OID_SKI, false, asn1::octet_string(&key_id(subject_key))));
    if issuer.is_some() {
        exts.push(ext(
            OID_AKI,
            false,
            asn1::seq(&[asn1::tlv(0x80, &key_id(&issuer_public))]),
        ));
    }
    let tbs = asn1::seq(&[
        asn1::context(0, true, &asn1::small_uint(2)),
        asn1::uint(&random_serial()),
        alg.to_der(),
        issuer_name,
        asn1::seq(&[asn1::time(params.not_before), asn1::time(params.not_after)]),
        params.subject.der.clone(),
        subject_key.to_spki(),
        asn1::context(3, true, &asn1::seq(&exts)),
    ]);
    let signature = signer.sign(alg, &tbs)?;
    let der = asn1::seq(&[tbs, alg.to_der(), asn1::bit_string(&signature)]);
    Certificate::from_der(&der)
}

// ------------------------------------------------------------ confianza

/// Proposito que se verifica en la hoja.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Purpose {
    ServerAuth,
    ClientAuth,
}

/// Raices de confianza.
#[derive(Clone, Debug, Default)]
pub struct CertificateTrust {
    roots: Vec<Certificate>,
}

const SYSTEM_BUNDLES: &[&str] = &[
    "/etc/ssl/certs/ca-certificates.crt",
    "/etc/pki/tls/certs/ca-bundle.crt",
    "/etc/ssl/ca-bundle.pem",
    "/etc/pki/ca-trust/extracted/pem/tls-ca-bundle.pem",
    "/etc/ssl/cert.pem",
];

impl CertificateTrust {
    pub fn new(roots: Vec<Certificate>) -> CertificateTrust {
        CertificateTrust { roots }
    }

    /// Raices desde PEM; los bloques que no se entienden se ignoran.
    pub fn from_pem(pem: &str) -> CertificateTrust {
        let roots = asn1::pem_decode(pem)
            .into_iter()
            .filter(|(l, _)| l == "CERTIFICATE")
            .filter_map(|(_, der)| Certificate::from_der(&der).ok())
            .collect();
        CertificateTrust { roots }
    }

    /// Almacen del sistema (`SSL_CERT_FILE` o las rutas habituales de
    /// Debian, RHEL, SUSE y Alpine); se lee una vez por proceso.
    pub fn system() -> &'static CertificateTrust {
        static SYSTEM: OnceLock<CertificateTrust> = OnceLock::new();
        SYSTEM.get_or_init(|| {
            let mut paths: Vec<String> = Vec::new();
            if let Ok(p) = std::env::var("SSL_CERT_FILE") {
                paths.push(p);
            }
            paths.extend(SYSTEM_BUNDLES.iter().map(|s| s.to_string()));
            for p in paths {
                if let Ok(text) = std::fs::read_to_string(&p) {
                    let t = CertificateTrust::from_pem(&text);
                    if !t.roots.is_empty() {
                        return t;
                    }
                }
            }
            CertificateTrust::default()
        })
    }

    pub fn len(&self) -> usize {
        self.roots.len()
    }

    pub fn is_empty(&self) -> bool {
        self.roots.is_empty()
    }

    pub fn add(&mut self, cert: Certificate) {
        self.roots.push(cert);
    }

    pub fn roots(&self) -> &[Certificate] {
        &self.roots
    }

    /// Verifica una cadena (hoja primero) para un servidor llamado `name`.
    pub fn verify_server(&self, chain: &[Certificate], name: &str, now: i64) -> X509Result<()> {
        self.verify_chain(chain, Purpose::ServerAuth, now)?;
        if !chain[0].matches_hostname(name) {
            return fail(format!("certificate does not match {name}"));
        }
        Ok(())
    }

    pub fn verify_client(&self, chain: &[Certificate], now: i64) -> X509Result<()> {
        self.verify_chain(chain, Purpose::ClientAuth, now)
    }

    pub fn verify_chain(&self, chain: &[Certificate], purpose: Purpose, now: i64) -> X509Result<()> {
        let leaf = chain
            .first()
            .ok_or_else(|| X509Error("empty certificate chain".into()))?;
        let eku = match purpose {
            Purpose::ServerAuth => OID_SERVER_AUTH,
            Purpose::ClientAuth => OID_CLIENT_AUTH,
        };
        check_basic(leaf, now)?;
        if !leaf.allows_usage(eku) {
            return fail("certificate is not valid for this purpose");
        }
        if leaf
            .key_usage
            .as_ref()
            .is_some_and(|ku| !ku.get(KU_DIGITAL_SIGNATURE).copied().unwrap_or(false))
        {
            return fail("certificate key usage does not allow signatures");
        }
        if self.roots.iter().any(|r| r.der == leaf.der) {
            return Ok(()); // hoja anclada directamente
        }
        let mut current = leaf;
        for intermediates in 0..10u64 {
            // ¿Lo firma una raiz?
            for root in self.roots.iter().filter(|r| r.subject.der == current.issuer.der) {
                if current.is_signed_by(&root.public_key) && root.is_valid_at(now) {
                    if root.path_len.is_some_and(|n| intermediates > n) {
                        return fail("path length constraint exceeded");
                    }
                    if let Some(nc) = &root.name_constraints {
                        nc.check(leaf)?;
                    }
                    return Ok(());
                }
            }
            // Si no, un intermedio enviado por el par.
            let next = chain[1..].iter().find(|c| {
                c.subject.der == current.issuer.der && !std::ptr::eq(*c, current) && current.is_signed_by(&c.public_key)
            });
            let Some(issuer) = next else {
                return fail("certificate chain does not lead to a trusted root (unknown issuer)");
            };
            check_basic(issuer, now)?;
            if issuer.is_ca != Some(true) {
                return fail("issuer is not a certificate authority");
            }
            if issuer
                .key_usage
                .as_ref()
                .is_some_and(|ku| !ku.get(KU_KEY_CERT_SIGN).copied().unwrap_or(false))
            {
                return fail("issuer key usage does not allow certificate signing");
            }
            if issuer.path_len.is_some_and(|n| intermediates > n) {
                return fail("path length constraint exceeded");
            }
            if !issuer.allows_usage(eku) {
                return fail("issuer is not valid for this purpose");
            }
            if let Some(nc) = &issuer.name_constraints {
                nc.check(leaf)?;
            }
            current = issuer;
        }
        fail("certificate chain too long")
    }
}

fn check_basic(cert: &Certificate, now: i64) -> X509Result<()> {
    if !cert.unknown_critical.is_empty() {
        return fail(format!(
            "unsupported critical extension {}",
            cert.unknown_critical.join(", ")
        ));
    }
    if now < cert.not_before {
        return fail(format!("certificate {} is not yet valid", cert.subject.rfc4514()));
    }
    if now > cert.not_after {
        return fail(format!("certificate {} has expired", cert.subject.rfc4514()));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn now() -> i64 {
        crate::timeutil::now_unix() as i64
    }

    #[test]
    fn issue_parse_and_verify_chain() {
        let ca_key = PrivateKey::generate_ec();
        let ca_params = CertificateParams {
            subject: Name::build("Test CA", Some("wsbuilder"), Some("es")).unwrap(),
            not_before: now() - 60,
            not_after: now() + 86400,
            is_ca: true,
            path_len: Some(0),
            key_usage: vec![true, false, false, false, false, true, true],
            ext_key_usage: vec![],
            dns_names: vec![],
            ip_addresses: vec![],
        };
        let ca = issue_certificate(&ca_params, &ca_key.public_key(), None, Some(&ca_key)).unwrap();
        assert_eq!(ca.subject.rfc4514(), "C=ES,O=wsbuilder,CN=Test CA");
        assert!(ca.is_self_issued() && ca.is_signed_by(&ca.public_key));
        assert_eq!((ca.is_ca, ca.path_len), (Some(true), Some(0)));

        let leaf_key = PrivateKey::Ed25519(Ed25519PrivateKey::generate());
        let leaf_params = CertificateParams {
            subject: Name::build("api.test", None, None).unwrap(),
            is_ca: false,
            path_len: None,
            key_usage: vec![true],
            ext_key_usage: vec![OID_SERVER_AUTH],
            dns_names: vec!["api.test".into(), "*.svc.test".into()],
            ip_addresses: vec!["127.0.0.1".parse().unwrap()],
            ..ca_params.clone()
        };
        let leaf = issue_certificate(&leaf_params, &leaf_key.public_key(), Some((&ca, &ca_key)), None).unwrap();
        let reparsed = Certificate::from_pem(&leaf.to_pem()).unwrap();
        assert_eq!(reparsed.der, leaf.der);
        assert_eq!(reparsed.authority_key_id, ca.subject_key_id);

        let trust = CertificateTrust::new(vec![ca.clone()]);
        let chain = vec![leaf.clone()];
        trust.verify_server(&chain, "api.test", now()).unwrap();
        trust.verify_server(&chain, "a.svc.test", now()).unwrap();
        trust.verify_server(&chain, "127.0.0.1", now()).unwrap();
        assert!(trust.verify_server(&chain, "a.b.svc.test", now()).is_err());
        assert!(trust.verify_server(&chain, "otro.test", now()).is_err());
        assert!(trust.verify_client(&chain, now()).is_err()); // solo serverAuth
        assert!(trust.verify_server(&chain, "api.test", now() + 2 * 86400).is_err());
        assert!(CertificateTrust::default()
            .verify_server(&chain, "api.test", now())
            .is_err());

        // Claves: PKCS#8 de ida y vuelta.
        for key in [ca_key, leaf_key] {
            let back = PrivateKey::from_pem(&key.to_pem()).unwrap();
            assert_eq!(back.public_key().to_spki(), key.public_key().to_spki());
        }
        assert!(!dns_matches("*.com", "a.com"));
        assert!(dns_within("a.example.com", ".example.com"));
        assert!(!dns_within("aexample.com", "example.com"));
    }

    #[test]
    fn ml_dsa_keys_pkcs8_and_spki() {
        use crate::mldsa::ML_DSA_65;
        let seed = [7u8; 32];
        let key = PrivateKey::MlDsa(Box::new(MlDsaPrivateKey::from_seed(ML_DSA_65, seed)));
        // Forma `seed` ([0] IMPLICIT, 0x80): 54 bytes, como OpenSSL 3.5.
        let der = key.to_pkcs8_der();
        assert_eq!(der.len(), 54);
        assert_eq!(&der[der.len() - 34..der.len() - 32], &[0x80, 0x20]);
        let back = PrivateKey::from_pem(&key.to_pem()).unwrap();
        let (PrivateKey::MlDsa(a), PrivateKey::MlDsa(b)) = (&key, &back) else {
            panic!("not ML-DSA");
        };
        assert_eq!((a.seed, &a.expanded, &a.public), (b.seed, &b.expanded, &b.public));

        // Formas `expandedKey` y `both`.
        let alg = SignatureAlgorithm::MlDsa65.to_der();
        let wrap = |inner: Vec<u8>| asn1::seq(&[asn1::small_uint(0), alg.clone(), asn1::octet_string(&inner)]);
        let expanded = PrivateKey::from_pkcs8_der(&wrap(asn1::octet_string(&a.expanded))).unwrap();
        assert_eq!(expanded.public_key().to_spki(), key.public_key().to_spki());
        let both = asn1::seq(&[asn1::octet_string(&seed), asn1::octet_string(&a.expanded)]);
        assert!(PrivateKey::from_pkcs8_der(&wrap(both)).is_ok());
        let mut wrong = a.expanded.clone();
        wrong[100] ^= 1;
        let both = asn1::seq(&[asn1::octet_string(&seed), asn1::octet_string(&wrong)]);
        assert!(PrivateKey::from_pkcs8_der(&wrap(both)).is_err());
        // Una expandida que no corresponde a su `tr` se rechaza.
        assert!(PrivateKey::from_pkcs8_der(&wrap(asn1::octet_string(&wrong))).is_err());

        // SPKI: OID sin parametros y la clave cruda.
        let spki = key.public_key().to_spki();
        assert_eq!(spki.len(), 22 + ML_DSA_65.public_key_size());
        let pk = PublicKey::from_spki(&spki).unwrap();
        assert_eq!(pk.kind(), "ML-DSA-65");
        let mut bad = spki.clone();
        bad[17] = 17; // id-ml-dsa-44 con una clave de ML-DSA-65
        assert!(PublicKey::from_spki(&bad).is_err());
        assert_eq!(
            SignatureAlgorithm::from_der(&asn1::parse_single(&alg).unwrap()).unwrap(),
            SignatureAlgorithm::MlDsa65
        );
        let with_null = asn1::seq(&[asn1::oid(OID_ML_DSA_44), asn1::null()]);
        assert!(SignatureAlgorithm::from_der(&asn1::parse_single(&with_null).unwrap()).is_err());
        assert_eq!(
            SignatureAlgorithm::from_tls_scheme(0x0904),
            Some(SignatureAlgorithm::MlDsa44)
        );
        assert_eq!(SignatureAlgorithm::MlDsa44.tls_scheme(), 0x0904);
    }
}
