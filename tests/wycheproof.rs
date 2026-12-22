//! Vectores de Wycheproof (C2SP/wycheproof) contra la criptografia propia.
//!
//! Los vectores no se copian al repositorio: `WYCHEPROOF_DIR` apunta a la
//! carpeta `testvectors_v1` de un clon de <https://github.com/C2SP/wycheproof>.
//! Sin esa variable las pruebas no hacen nada; con `WYCHEPROOF_REQUIRED=1`
//! (lo que usa la CI) un archivo que falte es un fallo.
//!
//! ```text
//! git clone --depth 1 https://github.com/C2SP/wycheproof /tmp/wycheproof
//! WYCHEPROOF_DIR=/tmp/wycheproof/testvectors_v1 cargo test --release --test wycheproof -- --nocapture
//! ```
//!
//! Cada caso es `valid` (debe aceptarse y dar el resultado esperado),
//! `invalid` (debe rechazarse) o `acceptable` (cualquiera de las dos cosas,
//! pero si hay resultado debe ser el esperado).

use std::panic::{catch_unwind, AssertUnwindSafe};
use std::path::PathBuf;

use wsbuilder::aead::{Aead, AeadAlg};
use wsbuilder::crypto::constant_time_eq;
use wsbuilder::ec::{ed25519_verify, x25519, Curve, EcPrivateKey, EcPublicKey};
use wsbuilder::hash::{hkdf_expand, hkdf_extract, hmac, HashAlg};
use wsbuilder::json::Json;
use wsbuilder::rsa::RsaPublicKey;
use wsbuilder::x509::ecdsa_sig_from_der;
use wsbuilder::{mldsa, mlkem};

// ------------------------------------------------------------ utilidades

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Expect {
    Valid,
    Invalid,
    Acceptable,
}

/// Resultado de una familia: casos comprobados, omitidos y fallos.
struct Run {
    name: &'static str,
    checked: usize,
    skipped: Vec<String>,
    failures: Vec<String>,
}

impl Run {
    fn new(name: &'static str) -> Run {
        Run {
            name,
            checked: 0,
            skipped: Vec::new(),
            failures: Vec::new(),
        }
    }

    /// `accepted`: si la implementacion acepto la entrada y dio el resultado
    /// esperado (`None` si la acepto pero el resultado no coincide).
    fn check(&mut self, file: &str, t: &Json, accepted: Option<bool>) {
        self.checked += 1;
        let expect = expect(t);
        let ok = match (expect, accepted) {
            (_, None) => false,
            (Expect::Valid, Some(a)) => a,
            (Expect::Invalid, Some(a)) => !a,
            (Expect::Acceptable, Some(_)) => true,
        };
        if !ok {
            let what = match accepted {
                None => "resultado distinto del esperado",
                Some(true) => "aceptado",
                Some(false) => "rechazado",
            };
            self.failures.push(format!(
                "{file} tcId {} ({expect:?}, {}): {what} [{}]",
                t.get("tcId").and_then(Json::as_i64).unwrap_or(-1),
                t.get("comment").and_then(Json::as_str).unwrap_or(""),
                flags(t)
            ));
        }
    }

    fn skip(&mut self, file: &str, count: usize, why: &str) {
        if count > 0 {
            self.skipped.push(format!("{file}: {count} casos ({why})"));
        }
    }

    fn finish(self) {
        let skipped: usize = self
            .skipped
            .iter()
            .filter_map(|s| s.split(": ").nth(1)?.split(' ').next()?.parse::<usize>().ok())
            .sum();
        println!(
            "{}: {} casos comprobados, {} omitidos",
            self.name, self.checked, skipped
        );
        for s in &self.skipped {
            println!("  omitido {s}");
        }
        if !self.failures.is_empty() {
            for f in self.failures.iter().take(40) {
                eprintln!("  FALLO {f}");
            }
            panic!(
                "{}: {} de {} casos fallan",
                self.name,
                self.failures.len(),
                self.checked
            );
        }
    }
}

fn dir() -> Option<PathBuf> {
    match std::env::var_os("WYCHEPROOF_DIR") {
        Some(d) => Some(PathBuf::from(d)),
        None => {
            assert!(
                std::env::var_os("WYCHEPROOF_REQUIRED").is_none(),
                "WYCHEPROOF_REQUIRED sin WYCHEPROOF_DIR"
            );
            println!("WYCHEPROOF_DIR no definido: se omiten los vectores de Wycheproof");
            None
        }
    }
}

/// Lee un archivo de vectores; `None` si falta y no es obligatorio.
fn load(file: &str) -> Option<Json> {
    let path = dir()?.join(file);
    match std::fs::read_to_string(&path) {
        Ok(text) => Some(Json::parse(&text).unwrap_or_else(|e| panic!("{file}: {e}"))),
        Err(e) => {
            assert!(
                std::env::var_os("WYCHEPROOF_REQUIRED").is_none(),
                "{}: {e}",
                path.display()
            );
            println!("{file}: no encontrado, se omite");
            None
        }
    }
}

fn groups(doc: &Json) -> &[Json] {
    doc.get("testGroups").and_then(Json::as_array).expect("testGroups")
}

fn tests(group: &Json) -> &[Json] {
    group.get("tests").and_then(Json::as_array).expect("tests")
}

fn expect(t: &Json) -> Expect {
    match t.get("result").and_then(Json::as_str) {
        Some("valid") => Expect::Valid,
        Some("invalid") => Expect::Invalid,
        Some("acceptable") => Expect::Acceptable,
        other => panic!("result desconocido: {other:?}"),
    }
}

fn flags(t: &Json) -> String {
    t.get("flags")
        .and_then(Json::as_array)
        .map(|f| f.iter().filter_map(Json::as_str).collect::<Vec<_>>().join(","))
        .unwrap_or_default()
}

fn text<'a>(v: &'a Json, key: &str) -> &'a str {
    v.get(key)
        .and_then(Json::as_str)
        .unwrap_or_else(|| panic!("falta {key}"))
}

fn int(v: &Json, key: &str) -> usize {
    v.get(key)
        .and_then(Json::as_i64)
        .unwrap_or_else(|| panic!("falta {key}")) as usize
}

fn unhex(s: &str) -> Vec<u8> {
    assert!(s.len() % 2 == 0, "hex impar: {s:.40}");
    (0..s.len())
        .step_by(2)
        .map(|i| u8::from_str_radix(&s[i..i + 2], 16).expect("hex"))
        .collect()
}

/// Campo hexadecimal; `None` si no esta.
fn opt_bytes(v: &Json, key: &str) -> Option<Vec<u8>> {
    v.get(key).and_then(Json::as_str).map(unhex)
}

/// Campo hexadecimal obligatorio (puede ser la cadena vacia).
fn bytes(v: &Json, key: &str) -> Vec<u8> {
    unhex(text(v, key))
}

fn hash_alg(name: &str) -> Option<HashAlg> {
    match name {
        "SHA-256" => Some(HashAlg::Sha256),
        "SHA-384" => Some(HashAlg::Sha384),
        "SHA-512" => Some(HashAlg::Sha512),
        _ => None,
    }
}

fn strip_zeros(b: &[u8]) -> &[u8] {
    let first = b.iter().position(|&x| x != 0).unwrap_or(b.len());
    &b[first..]
}

// ------------------------------------------------------------------ AEAD

#[test]
fn aead_aes_gcm_and_chacha20_poly1305() {
    let mut run = Run::new("AEAD");
    for file in ["aes_gcm_test.json", "chacha20_poly1305_test.json"] {
        let Some(doc) = load(file) else { continue };
        let mut skipped = 0;
        for g in groups(&doc) {
            let (iv, key, tag) = (int(g, "ivSize"), int(g, "keySize"), int(g, "tagSize"));
            // Solo se exponen nonces de 96 bits (el tipo `[u8; 12]` impide
            // otros), claves de 128/256 bits y etiquetas de 128 bits.
            if iv != 96 || !(key == 128 || key == 256) || tag != 128 {
                skipped += tests(g).len();
                continue;
            }
            for t in tests(g) {
                let key = bytes(t, "key");
                let nonce: [u8; 12] = bytes(t, "iv").try_into().unwrap();
                let (aad, msg) = (bytes(t, "aad"), bytes(t, "msg"));
                let sealed = [bytes(t, "ct"), bytes(t, "tag")].concat();
                let alg = match (file.starts_with("aes"), key.len()) {
                    (false, _) => AeadAlg::ChaCha20Poly1305,
                    (true, 16) => AeadAlg::Aes128Gcm,
                    (true, _) => AeadAlg::Aes256Gcm,
                };
                let cipher = Aead::new(alg, &key);
                let mut buf = sealed.clone();
                let result = if cipher.open_in_place(&nonce, &aad, &mut buf) {
                    let again = cipher.seal(&nonce, &aad, &msg);
                    (buf == msg && again == sealed).then_some(true)
                } else {
                    // Al rechazar, el buffer debe quedar intacto.
                    (buf == sealed).then_some(false)
                };
                run.check(file, t, result);
            }
        }
        run.skip(
            file,
            skipped,
            "nonce distinto de 96 bits, AES-192 o etiqueta corta: sin API",
        );
    }
    run.finish();
}

// ------------------------------------------------------------ HMAC, HKDF

#[test]
fn hmac_and_hkdf() {
    let mut run = Run::new("HMAC/HKDF");
    for (file, alg) in [
        ("hmac_sha256_test.json", HashAlg::Sha256),
        ("hmac_sha384_test.json", HashAlg::Sha384),
        ("hmac_sha512_test.json", HashAlg::Sha512),
    ] {
        let Some(doc) = load(file) else { continue };
        for g in groups(&doc) {
            let tag_len = int(g, "tagSize") / 8;
            for t in tests(g) {
                let mac = hmac(alg, &bytes(t, "key"), &bytes(t, "msg"));
                run.check(file, t, Some(constant_time_eq(&mac[..tag_len], &bytes(t, "tag"))));
            }
        }
    }
    for (file, alg) in [
        ("hkdf_sha256_test.json", HashAlg::Sha256),
        ("hkdf_sha384_test.json", HashAlg::Sha384),
        ("hkdf_sha512_test.json", HashAlg::Sha512),
    ] {
        let Some(doc) = load(file) else { continue };
        for g in groups(&doc) {
            for t in tests(g) {
                let prk = hkdf_extract(alg, &bytes(t, "salt"), &bytes(t, "ikm"));
                let (info, size) = (bytes(t, "info"), int(t, "size"));
                // Una longitud mayor que 255 bloques debe rechazarse: la API
                // la rechaza con un panic, cuyo aviso "HKDF output too long"
                // es esperado en la salida.
                let out = catch_unwind(AssertUnwindSafe(|| hkdf_expand(alg, &prk, &info, size)));
                let result = match out {
                    Ok(okm) => Some(okm == bytes(t, "okm")).filter(|&same| same),
                    Err(_) => Some(false),
                };
                run.check(file, t, result);
            }
        }
    }
    run.finish();
}

// ------------------------------------------------------ X25519, Ed25519

#[test]
fn x25519_and_ed25519() {
    let mut run = Run::new("X25519/Ed25519");
    let file = "x25519_test.json";
    if let Some(doc) = load(file) {
        for g in groups(&doc) {
            for t in tests(g) {
                let sk: [u8; 32] = bytes(t, "private").try_into().unwrap();
                let pk: [u8; 32] = bytes(t, "public").try_into().unwrap();
                // RFC 7748 define el resultado tambien para puntos de orden
                // bajo y del twist: siempre debe coincidir.
                run.check(file, t, Some(x25519(&sk, &pk).to_vec() == bytes(t, "shared")));
            }
        }
    }
    let file = "ed25519_test.json";
    if let Some(doc) = load(file) {
        for g in groups(&doc) {
            let pk = bytes(g.get("publicKey").unwrap(), "pk");
            for t in tests(g) {
                let ok = ed25519_verify(&pk, &bytes(t, "msg"), &bytes(t, "sig"));
                run.check(file, t, Some(ok));
            }
        }
    }
    run.finish();
}

// ------------------------------------------------------- ECDSA y ECDH

fn curve(name: &str) -> Option<Curve> {
    match name {
        "secp256r1" => Some(Curve::P256),
        "secp384r1" => Some(Curve::P384),
        _ => None,
    }
}

#[test]
fn ecdsa_p256_p384() {
    let mut run = Run::new("ECDSA");
    for file in [
        "ecdsa_secp256r1_sha256_test.json",
        "ecdsa_secp256r1_sha512_test.json",
        "ecdsa_secp384r1_sha256_test.json",
        "ecdsa_secp384r1_sha384_test.json",
        "ecdsa_secp384r1_sha512_test.json",
        "ecdsa_secp256r1_sha256_p1363_test.json",
        "ecdsa_secp256r1_sha512_p1363_test.json",
        "ecdsa_secp384r1_sha384_p1363_test.json",
        "ecdsa_secp384r1_sha512_p1363_test.json",
    ] {
        let Some(doc) = load(file) else { continue };
        let p1363 = file.contains("p1363");
        for g in groups(&doc) {
            let key = g.get("publicKey").unwrap();
            let curve = curve(text(key, "curve")).unwrap();
            let hash = hash_alg(text(g, "sha")).unwrap();
            let public = EcPublicKey::from_sec1(curve, &bytes(key, "uncompressed")).expect("clave del grupo");
            for t in tests(g) {
                let (msg, sig) = (bytes(t, "msg"), bytes(t, "sig"));
                let rs = if p1363 {
                    (sig.len() == 2 * curve.scalar_len()).then(|| {
                        let (r, s) = sig.split_at(curve.scalar_len());
                        (r.to_vec(), s.to_vec())
                    })
                } else {
                    ecdsa_sig_from_der(&sig)
                };
                let ok = rs.is_some_and(|(r, s)| public.verify(&msg, hash, &r, &s));
                run.check(file, t, Some(ok));
            }
        }
    }
    run.finish();
}

#[test]
fn ecdh_p256_p384() {
    let mut run = Run::new("ECDH");
    for file in ["ecdh_secp256r1_ecpoint_test.json", "ecdh_secp384r1_ecpoint_test.json"] {
        let Some(doc) = load(file) else { continue };
        for g in groups(&doc) {
            let curve = curve(text(g, "curve")).unwrap();
            for t in tests(g) {
                let sk = EcPrivateKey::from_bytes(curve, strip_zeros(&bytes(t, "private"))).expect("clave privada");
                let result = match sk.diffie_hellman(&bytes(t, "public")) {
                    Some(shared) => (shared == bytes(t, "shared")).then_some(true),
                    None => Some(false),
                };
                run.check(file, t, result);
            }
        }
    }
    run.finish();
}

// ------------------------------------------------------------------- RSA

fn rsa_key(g: &Json) -> RsaPublicKey {
    let key = g.get("publicKey").unwrap();
    RsaPublicKey::new(&bytes(key, "modulus"), &bytes(key, "publicExponent")).expect("clave RSA")
}

#[test]
fn rsa_pkcs1v15_signatures() {
    let mut run = Run::new("RSA PKCS#1 v1.5");
    for bits in [2048, 3072, 4096] {
        for sha in [256, 384, 512] {
            let file = format!("rsa_signature_{bits}_sha{sha}_test.json");
            let Some(doc) = load(&file) else { continue };
            for g in groups(&doc) {
                let key = rsa_key(g);
                let hash = hash_alg(text(g, "sha")).unwrap();
                for t in tests(g) {
                    let digest = hash.digest(&bytes(t, "msg"));
                    run.check(&file, t, Some(key.verify_pkcs1v15(hash, &digest, &bytes(t, "sig"))));
                }
            }
        }
    }
    run.finish();
}

#[test]
fn rsa_pss_signatures() {
    let mut run = Run::new("RSA-PSS");
    for file in [
        "rsa_pss_2048_sha256_mgf1_0_test.json",
        "rsa_pss_2048_sha256_mgf1_32_test.json",
        "rsa_pss_2048_sha384_mgf1_48_test.json",
        "rsa_pss_3072_sha256_mgf1_32_test.json",
        "rsa_pss_4096_sha256_mgf1_32_test.json",
        "rsa_pss_4096_sha384_mgf1_48_test.json",
        "rsa_pss_4096_sha512_mgf1_32_test.json",
        "rsa_pss_4096_sha512_mgf1_64_test.json",
    ] {
        let Some(doc) = load(file) else { continue };
        let mut skipped = 0;
        for g in groups(&doc) {
            // La API usa MGF1 con el mismo hash que el mensaje.
            let hash = hash_alg(text(g, "sha"));
            if hash.is_none() || text(g, "mgf") != "MGF1" || text(g, "mgfSha") != text(g, "sha") {
                skipped += tests(g).len();
                continue;
            }
            let (key, hash, salt) = (rsa_key(g), hash.unwrap(), int(g, "sLen"));
            for t in tests(g) {
                let digest = hash.digest(&bytes(t, "msg"));
                run.check(
                    file,
                    t,
                    Some(key.verify_pss_salt(hash, &digest, &bytes(t, "sig"), Some(salt))),
                );
            }
        }
        run.skip(file, skipped, "MGF1 con otro hash: sin API");
    }
    run.finish();
}

// ---------------------------------------------------------------- ML-KEM

#[test]
fn ml_kem() {
    let mut run = Run::new("ML-KEM");
    for size in [512, 768, 1024] {
        let file = format!("mlkem_{size}_keygen_seed_test.json");
        if let Some(doc) = load(&file) {
            for g in groups(&doc) {
                let kem = mlkem::get(text(g, "parameterSet")).unwrap();
                for t in tests(g) {
                    let seed: [u8; 64] = bytes(t, "seed").try_into().unwrap();
                    let (ek, dk) = kem.keygen_from_seed(&seed);
                    run.check(&file, t, Some(ek == bytes(t, "ek") && dk == bytes(t, "dk")));
                }
            }
        }

        // Semilla -> claves, y desencapsulado de `c` (rechazo implicito
        // incluido).
        let file = format!("mlkem_{size}_test.json");
        if let Some(doc) = load(&file) {
            for g in groups(&doc) {
                let kem = mlkem::get(text(g, "parameterSet")).unwrap();
                for t in tests(g) {
                    let Ok(seed) = <[u8; 64]>::try_from(bytes(t, "seed")) else {
                        run.check(&file, t, Some(false));
                        continue;
                    };
                    let (ek, dk) = kem.keygen_from_seed(&seed);
                    if opt_bytes(t, "ek").is_some_and(|want| want != ek) {
                        run.check(&file, t, None);
                        continue;
                    }
                    let result = match kem.decapsulate(&dk, &bytes(t, "c")) {
                        Ok(k) => (opt_bytes(t, "K") == Some(k.to_vec())).then_some(true),
                        Err(_) => Some(false),
                    };
                    run.check(&file, t, result);
                }
            }
        }

        let file = format!("mlkem_{size}_encaps_test.json");
        if let Some(doc) = load(&file) {
            for g in groups(&doc) {
                let kem = mlkem::get(text(g, "parameterSet")).unwrap();
                for t in tests(g) {
                    let m: [u8; 32] = bytes(t, "m").try_into().unwrap();
                    let result = match kem.encapsulate_with(&bytes(t, "ek"), &m) {
                        Ok((k, c)) => (k.to_vec() == bytes(t, "K") && c == bytes(t, "c")).then_some(true),
                        Err(_) => Some(false),
                    };
                    run.check(&file, t, result);
                }
            }
        }

        let file = format!("mlkem_{size}_semi_expanded_decaps_test.json");
        if let Some(doc) = load(&file) {
            for g in groups(&doc) {
                let kem = mlkem::get(text(g, "parameterSet")).unwrap();
                for t in tests(g) {
                    let result = match kem.decapsulate(&bytes(t, "dk"), &bytes(t, "c")) {
                        Ok(k) => (opt_bytes(t, "K") == Some(k.to_vec())).then_some(true),
                        Err(_) => Some(false),
                    };
                    run.check(&file, t, result);
                }
            }
        }
    }
    run.finish();
}

// ---------------------------------------------------------------- ML-DSA

/// `M'` de FIPS 204 (algoritmo 2) para la firma pura con contexto.
fn formatted(msg: &[u8], ctx: &[u8]) -> Option<Vec<u8>> {
    let len = u8::try_from(ctx.len()).ok()?;
    Some([&[0, len][..], ctx, msg].concat())
}

/// Firma un caso de `mldsa_*_sign_*` y lo compara con `sig`.
fn mldsa_sign_case(dsa: &mldsa::MlDsa, sk: &[u8], pk: &[u8], t: &Json) -> Option<bool> {
    let rnd: [u8; 32] = opt_bytes(t, "rnd").map_or([0; 32], |r| r.try_into().unwrap());
    let ctx = opt_bytes(t, "ctx").unwrap_or_default();
    let (signed, verified) = match (opt_bytes(t, "msg"), opt_bytes(t, "mu")) {
        (Some(msg), _) => {
            let Some(m) = formatted(&msg, &ctx) else {
                // Contexto de mas de 255 bytes: la API publica debe fallar.
                return Some(dsa.sign_deterministic(sk, &msg, &ctx).is_ok());
            };
            let sig = dsa.sign_internal(sk, &m, &rnd);
            let ok = sig.as_ref().is_ok_and(|s| dsa.verify(pk, &msg, s, &ctx));
            (sig, ok)
        }
        (None, Some(mu)) => {
            let mu: [u8; 64] = mu.try_into().unwrap();
            let sig = dsa.sign_mu(sk, &mu, &rnd);
            let ok = sig.as_ref().is_ok_and(|s| dsa.verify_mu(pk, &mu, s));
            (sig, ok)
        }
        (None, None) => panic!("caso sin msg ni mu"),
    };
    match signed {
        Err(_) => Some(false),
        Ok(sig) => (opt_bytes(t, "sig").map_or(true, |want| want == sig) && verified).then_some(true),
    }
}

#[test]
fn ml_dsa() {
    let mut run = Run::new("ML-DSA");
    for size in [44, 65, 87] {
        let dsa = mldsa::get(&size.to_string()).unwrap();

        let file = format!("mldsa_{size}_verify_test.json");
        if let Some(doc) = load(&file) {
            for g in groups(&doc) {
                let pk = bytes(g, "publicKey");
                for t in tests(g) {
                    let ctx = opt_bytes(t, "ctx").unwrap_or_default();
                    let ok = dsa.verify(&pk, &bytes(t, "msg"), &bytes(t, "sig"), &ctx);
                    run.check(&file, t, Some(ok));
                }
            }
        }

        let file = format!("mldsa_{size}_sign_seed_test.json");
        if let Some(doc) = load(&file) {
            for g in groups(&doc) {
                let Ok(seed) = <[u8; 32]>::try_from(bytes(g, "privateSeed")) else {
                    // Semilla de longitud incorrecta: el tipo la rechaza.
                    for t in tests(g) {
                        run.check(&file, t, Some(false));
                    }
                    continue;
                };
                let (pk, sk) = dsa.keygen_from_seed(&seed);
                let same_pk = pk == bytes(g, "publicKey");
                for t in tests(g) {
                    let result = mldsa_sign_case(&dsa, &sk, &pk, t);
                    run.check(&file, t, result.filter(|_| same_pk));
                }
            }
        }

        let file = format!("mldsa_{size}_sign_noseed_test.json");
        if let Some(doc) = load(&file) {
            for g in groups(&doc) {
                let sk = bytes(g, "privateKey");
                let pk = opt_bytes(g, "publicKey").unwrap_or_default();
                for t in tests(g) {
                    run.check(&file, t, mldsa_sign_case(&dsa, &sk, &pk, t));
                }
            }
        }
    }
    run.finish();
}
