//! Microbenchmark de las primitivas propias: `cargo run --release --example crypto_bench`.

use std::time::Instant;

use wsbuilder::aead::{Aead, AeadAlg};
use wsbuilder::ec::{self, Curve, EcPrivateKey, Ed25519PrivateKey};
use wsbuilder::hash::{HashAlg, Sha256};

fn bench(name: &str, iters: u32, mut f: impl FnMut()) {
    f();
    let start = Instant::now();
    for _ in 0..iters {
        f();
    }
    let per = start.elapsed().as_secs_f64() / iters as f64;
    println!("{name:<28} {:>10.1} µs  {:>10.0} op/s", per * 1e6, 1.0 / per);
}

fn throughput(name: &str, bytes: usize, iters: u32, mut f: impl FnMut()) {
    let start = Instant::now();
    for _ in 0..iters {
        f();
    }
    let secs = start.elapsed().as_secs_f64();
    println!("{name:<28} {:>10.0} MB/s", (bytes as f64 * iters as f64) / secs / 1e6);
}

fn main() {
    let (sk, pk) = ec::x25519_keypair();
    bench("x25519 shared", 2000, || {
        ec::x25519_shared(&sk, &pk).unwrap();
    });
    for curve in [Curve::P256, Curve::P384] {
        let key = EcPrivateKey::generate(curve);
        let public = key.public_key();
        let digest = curve.hash().digest(b"hola");
        let peer = EcPrivateKey::generate(curve).public_key().point.clone();
        bench(&format!("{} keygen", curve.name()), 200, || {
            EcPrivateKey::generate(curve);
        });
        bench(&format!("{} ecdh", curve.name()), 200, || {
            key.diffie_hellman(&peer).unwrap();
        });
        bench(&format!("{} ecdsa sign", curve.name()), 200, || {
            key.sign_digest(&digest, curve.hash());
        });
        let (r, s) = key.sign_digest(&digest, curve.hash());
        bench(&format!("{} ecdsa verify", curve.name()), 200, || {
            assert!(public.verify_digest(&digest, &r, &s));
        });
    }
    let ed = Ed25519PrivateKey::generate();
    bench("ed25519 sign", 2000, || {
        ed.sign(b"hola");
    });
    let sig = ed.sign(b"hola");
    let edpub = ed.public_key();
    bench("ed25519 verify", 2000, || {
        assert!(ec::ed25519_verify(&edpub, b"hola", &sig));
    });

    for kem in [wsbuilder::mlkem::ML_KEM_768, wsbuilder::mlkem::ML_KEM_1024] {
        bench(&format!("{} keygen", kem.name), 2000, || {
            kem.keygen();
        });
        let (ek, dk) = kem.keygen();
        bench(&format!("{} encaps", kem.name), 2000, || {
            kem.encapsulate(&ek).unwrap();
        });
        let (_, ct) = kem.encapsulate(&ek).unwrap();
        bench(&format!("{} decaps", kem.name), 2000, || {
            kem.decapsulate(&dk, &ct).unwrap();
        });
    }

    for dsa in [
        wsbuilder::mldsa::ML_DSA_44,
        wsbuilder::mldsa::ML_DSA_65,
        wsbuilder::mldsa::ML_DSA_87,
    ] {
        bench(&format!("{} keygen", dsa.name), 500, || {
            dsa.keygen();
        });
        let (pk, sk) = dsa.keygen();
        bench(&format!("{} sign", dsa.name), 500, || {
            dsa.sign(&sk, b"hola", b"").unwrap();
        });
        let sig = dsa.sign(&sk, b"hola", b"").unwrap();
        bench(&format!("{} verify", dsa.name), 500, || {
            assert!(dsa.verify(&pk, b"hola", &sig, b""));
        });
    }

    let kem_key = wsbuilder::pqc::generate_kem_key("X25519-ML-KEM-768").unwrap();
    let kem_public = kem_key.public_key();
    bench("pqc seal 1K (X25519-ML-KEM-768)", 1000, || {
        wsbuilder::pqc::seal(&kem_public, &[1u8; 1024], b"aad").unwrap();
    });
    let blob = wsbuilder::pqc::seal(&kem_public, &[1u8; 1024], b"aad").unwrap();
    bench("pqc open_sealed 1K", 1000, || {
        wsbuilder::pqc::open_sealed(&kem_key, &blob, b"aad").unwrap();
    });
    let tokens = wsbuilder::tokens::TokenAuthority::new(wsbuilder::tokens::TokenOptions::default()).unwrap();
    let claims = wsbuilder::obj! { "sub" => "ada", "roles" => vec!["admin"] };
    bench("token issue (ML-DSA-65)", 500, || {
        tokens.issue(&claims).unwrap();
    });
    let token = tokens.issue(&claims).unwrap();
    bench("token verify (ML-DSA-65)", 500, || {
        tokens.verify(&token).unwrap();
    });

    let data = vec![7u8; 16 * 1024];
    throughput("sha256 16K", data.len(), 2000, || {
        let mut h = Sha256::new();
        h.update(&data);
        h.finalize();
    });
    let _ = HashAlg::Sha256;
    for alg in [AeadAlg::Aes128Gcm, AeadAlg::Aes256Gcm, AeadAlg::ChaCha20Poly1305] {
        let aead = Aead::new(alg, &vec![1u8; alg.key_len()]);
        throughput(&format!("{alg:?} seal 16K"), data.len(), 2000, || {
            aead.seal(&[0u8; 12], b"", &data);
        });
    }
    println!("AES por hardware: {}", wsbuilder::aead::aes_is_hardware_accelerated());
}
