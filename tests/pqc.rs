//! ML-KEM y ML-DSA contra los vectores oficiales del NIST (ACVP, FIPS 203 y
//! 204), y claves, tokens y mensajes sellados guardados como vectores fijos.
//!
//! `tests/data/mlkem_acvp.txt` y `mldsa_acvp.txt` son subconjuntos; para el
//! juego completo: `MLKEM_ACVP=... MLDSA_ACVP=... cargo test --test pqc`.

use wsbuilder::crypto::hex;
use wsbuilder::json::Json;
use wsbuilder::sha3::sha3_256;
use wsbuilder::tokens::{self, SignOptions, VerifyOptions};
use wsbuilder::{mldsa, mlkem, pqc};

fn unhex(s: &str) -> Vec<u8> {
    (0..s.len())
        .step_by(2)
        .map(|i| u8::from_str_radix(&s[i..i + 2], 16).unwrap())
        .collect()
}

#[test]
fn mlkem_acvp_vectors() {
    let path = std::env::var("MLKEM_ACVP")
        .unwrap_or_else(|_| concat!(env!("CARGO_MANIFEST_DIR"), "/tests/data/mlkem_acvp.txt").into());
    let text = std::fs::read_to_string(&path).unwrap();
    let mut counts = std::collections::BTreeMap::<&str, usize>::new();
    for line in text.lines().filter(|l| !l.starts_with('#') && !l.is_empty()) {
        let f: Vec<&str> = line.split(' ').collect();
        let kem = mlkem::get(f[1]).unwrap();
        match f[0] {
            "keygen" => {
                let seed: [u8; 64] = [unhex(f[2]), unhex(f[3])].concat().try_into().unwrap();
                let (ek, dk) = kem.keygen_from_seed(&seed);
                assert_eq!(hex(&sha3_256(&ek)), f[4].to_lowercase(), "{line:.60}");
                assert_eq!(hex(&sha3_256(&dk)), f[5].to_lowercase(), "{line:.60}");
            }
            "encap" => {
                let m: [u8; 32] = unhex(f[3]).try_into().unwrap();
                let (k, c) = kem.encapsulate_with(&unhex(f[2]), &m).unwrap();
                assert_eq!(hex(&sha3_256(&c)), f[4].to_lowercase(), "{line:.60}");
                assert_eq!(hex(&k), f[5].to_lowercase(), "{line:.60}");
            }
            "decap" => {
                let k = kem.decapsulate(&unhex(f[2]), &unhex(f[3])).unwrap();
                assert_eq!(hex(&k), f[4].to_lowercase(), "{line:.60}");
            }
            "ekcheck" => assert_eq!(kem.check_public_key(&unhex(f[2])).is_ok(), f[3] == "1", "{line:.60}"),
            "dkcheck" => assert_eq!(kem.check_private_key(&unhex(f[2])).is_ok(), f[3] == "1", "{line:.60}"),
            other => panic!("unknown vector kind {other}"),
        }
        *counts.entry(f[0]).or_default() += 1;
    }
    println!("{counts:?}");
    assert!(counts.len() == 5);
}

fn field(s: &str) -> Vec<u8> {
    if s == "-" {
        Vec::new()
    } else {
        unhex(s)
    }
}

#[test]
fn mldsa_acvp_vectors() {
    let path = std::env::var("MLDSA_ACVP")
        .unwrap_or_else(|_| concat!(env!("CARGO_MANIFEST_DIR"), "/tests/data/mldsa_acvp.txt").into());
    let text = std::fs::read_to_string(&path).unwrap();
    let mut counts = std::collections::BTreeMap::<String, usize>::new();
    for line in text.lines().filter(|l| !l.starts_with('#') && !l.is_empty()) {
        let f: Vec<&str> = line.split(' ').collect();
        let dsa = mldsa::get(f[1]).unwrap();
        match f[0] {
            "keygen" => {
                let seed: [u8; 32] = unhex(f[2]).try_into().unwrap();
                let (pk, sk) = dsa.keygen_from_seed(&seed);
                assert_eq!(hex(&sha3_256(&pk)), f[3].to_lowercase(), "{line:.70}");
                assert_eq!(hex(&sha3_256(&sk)), f[4].to_lowercase(), "{line:.70}");
                assert_eq!(dsa.public_key_from_private(&sk).unwrap(), pk);
            }
            "sign" => {
                let (sk, m, ctx) = (unhex(f[3]), field(f[4]), field(f[5]));
                let rnd: [u8; 32] = if f[6] == "-" {
                    [0; 32]
                } else {
                    unhex(f[6]).try_into().unwrap()
                };
                let sig = match f[2] {
                    "pure" => {
                        let formatted = [&[0u8, ctx.len() as u8][..], &ctx, &m].concat();
                        dsa.sign_internal(&sk, &formatted, &rnd).unwrap()
                    }
                    "internal" => dsa.sign_internal(&sk, &m, &rnd).unwrap(),
                    _ => dsa.sign_mu(&sk, &m.try_into().unwrap(), &rnd).unwrap(),
                };
                assert_eq!(hex(&sha3_256(&sig)), f[7].to_lowercase(), "{line:.70}");
            }
            "verify" => {
                let (pk, m, ctx, sig) = (unhex(f[3]), field(f[4]), field(f[5]), unhex(f[6]));
                let ok = match f[2] {
                    "pure" => dsa.verify(&pk, &m, &sig, &ctx),
                    "internal" => dsa.verify_internal(&pk, &m, &sig),
                    _ => dsa.verify_mu(&pk, &m.try_into().unwrap(), &sig),
                };
                assert_eq!(ok, f[7] == "1", "{line:.70}");
            }
            other => panic!("unknown vector kind {other}"),
        }
        *counts
            .entry(format!("{}/{}", f[0], if f[0] == "keygen" { "" } else { f[2] }))
            .or_default() += 1;
    }
    println!("{counts:?}");
}

/// `tests/data/pqc_vectors.txt`: claves `WSPQ`, un token `wspq1` y mensajes
/// sellados con tres tipos de clave, guardados para que el formato no cambie.
#[test]
fn stored_keys_tokens_and_sealed_messages() {
    let text = include_str!("data/pqc_vectors.txt");
    let fields: Vec<(&str, &str)> = text.lines().filter_map(|l| l.split_once(' ')).collect();
    let get = |name: &'static str| fields.iter().filter(move |(k, _)| *k == name).map(|(_, v)| *v);
    let b64 = |s: &str| wsbuilder::crypto::base64_decode(s).unwrap();

    // ML-DSA: misma clave publica desde la semilla y el token verifica.
    let dsa = pqc::load_private_key(b64(get("dsa_private").next().unwrap())).unwrap();
    let public = dsa.public_key();
    assert_eq!(
        hex(&sha3_256(&public.to_bytes())),
        get("dsa_public_sha3").next().unwrap()
    );
    let token = get("token").next().unwrap();
    let verify = VerifyOptions {
        issuer: Some("auth.internal".into()),
        audience: Some("api".into()),
        now: Some(1_700_000_010.0),
        ..VerifyOptions::default()
    };
    let claims = tokens::verify_token(std::slice::from_ref(&public), token, &verify).unwrap();
    assert_eq!(claims.get("name").and_then(Json::as_str), Some("Peña 😀"));
    assert_eq!(claims.get("iat").and_then(Json::as_i64), Some(1_700_000_000));

    // Mismos claims en otro orden: el JSON firmado es identico al guardado.
    let ours =
        Json::parse(r#"{"sub":"ada","name":"Peña 😀","roles":["admin","ops"],"n":1.5,"nested":{"b":1,"a":null}}"#)
            .unwrap();
    let mine = tokens::sign_token(
        &dsa,
        &ours,
        &SignOptions {
            issuer: Some("auth.internal".into()),
            audience: Some(Json::from("api")),
            now: Some(1_700_000_000.0),
            ..SignOptions::default()
        },
    )
    .unwrap();
    assert_eq!(mine.split('.').nth(1), token.split('.').nth(1));
    assert!(tokens::verify_token(std::slice::from_ref(&public), &mine, &verify).is_ok());

    // Sellado: X25519-ML-KEM-768, ML-KEM-1024 y X25519-ML-KEM-1024.
    let keys: Vec<&str> = get("kem_private").collect();
    let publics: Vec<&str> = get("kem_public_sha3").collect();
    let sealed: Vec<&str> = get("sealed").collect();
    assert_eq!((keys.len(), publics.len(), sealed.len()), (3, 3, 3));
    for ((key, public), blob) in keys.iter().zip(&publics).zip(&sealed) {
        let key = pqc::load_private_key(b64(key)).unwrap();
        assert_eq!(
            hex(&sha3_256(&key.public_key().to_bytes())),
            *public,
            "{}",
            key.algorithm_name()
        );
        let opened = pqc::open_sealed(&key, &b64(blob), b"user:42").unwrap();
        assert_eq!(opened, "hola mundo ñ".as_bytes());
        assert!(pqc::open_sealed(&key, &b64(blob), b"user:43").is_err());
    }
}
