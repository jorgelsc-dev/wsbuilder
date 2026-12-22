//! Propiedades de la criptografia con entradas pseudoaleatorias
//! deterministas: ida y vuelta, rechazo de cualquier bit alterado,
//! equivalencia entre la API incremental y la de una pasada, y
//! conmutatividad del intercambio de claves.
//!
//! El generador es fijo (xorshift64*), asi que un fallo se reproduce siempre
//! con la misma semilla, que aparece en el mensaje.

use wsbuilder::aead::{Aead, AeadAlg};
use wsbuilder::crypto::constant_time_eq;
use wsbuilder::ec::{ed25519_verify, x25519, Curve, EcPrivateKey, Ed25519PrivateKey, X25519_BASEPOINT};
use wsbuilder::hash::{hkdf_expand, hkdf_extract, hmac, HashAlg, Hmac};
use wsbuilder::{mldsa, mlkem};

struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        self.0.wrapping_mul(0x2545_f491_4f6c_dd1d)
    }

    fn below(&mut self, n: usize) -> usize {
        (self.next() % n as u64) as usize
    }

    fn bytes(&mut self, len: usize) -> Vec<u8> {
        (0..len).map(|_| self.next() as u8).collect()
    }

    /// Entre 0 y `max - 1` bytes.
    fn upto(&mut self, max: usize) -> Vec<u8> {
        let len = self.below(max);
        self.bytes(len)
    }

    fn array<const L: usize>(&mut self) -> [u8; L] {
        self.bytes(L).try_into().unwrap()
    }
}

/// Copia de `data` con un bit cambiado.
fn flip(data: &[u8], bit: usize) -> Vec<u8> {
    let mut out = data.to_vec();
    out[bit / 8] ^= 1 << (bit % 8);
    out
}

#[test]
fn aead_round_trip_and_tamper_rejection() {
    let mut rng = Rng(0x5eed_aead);
    for alg in [AeadAlg::Aes128Gcm, AeadAlg::Aes256Gcm, AeadAlg::ChaCha20Poly1305] {
        for len in [0, 1, 15, 16, 17, 63, 64, 65, 255, 1024] {
            let key = rng.bytes(alg.key_len());
            let nonce: [u8; 12] = rng.array();
            let (aad, msg) = (rng.upto(40), rng.bytes(len));
            let cipher = Aead::new(alg, &key);
            let sealed = cipher.seal(&nonce, &aad, &msg);
            assert_eq!(sealed.len(), msg.len() + AeadAlg::TAG_LEN);

            let mut buf = sealed.clone();
            assert!(cipher.open_in_place(&nonce, &aad, &mut buf), "{alg:?} len {len}");
            assert_eq!(buf, msg);

            // Cualquier bit alterado en cifrado, etiqueta o AAD se rechaza
            // y el buffer queda intacto.
            for _ in 0..16 {
                let mut bad = flip(&sealed, rng.below(sealed.len() * 8));
                let copy = bad.clone();
                assert!(!cipher.open_in_place(&nonce, &aad, &mut bad), "{alg:?} len {len}");
                assert_eq!(bad, copy);
            }
            if !aad.is_empty() {
                let bad_aad = flip(&aad, rng.below(aad.len() * 8));
                assert!(!cipher.open_in_place(&nonce, &bad_aad, &mut sealed.clone()));
            }
            let other_nonce: [u8; 12] = flip(&nonce, rng.below(96)).try_into().unwrap();
            assert!(!cipher.open_in_place(&other_nonce, &aad, &mut sealed.clone()));
            let other_key = Aead::new(alg, &flip(&key, rng.below(key.len() * 8)));
            assert!(!other_key.open_in_place(&nonce, &aad, &mut sealed.clone()));
            // Mas corto que la etiqueta: rechazo sin panic.
            assert!(!cipher.open_in_place(&nonce, &aad, &mut sealed[..sealed.len().min(15)].to_vec()));
        }
    }
}

#[test]
fn hashes_and_hmac_are_split_independent() {
    let mut rng = Rng(0x5eed_4a54);
    for alg in [HashAlg::Sha256, HashAlg::Sha384, HashAlg::Sha512] {
        for len in [0, 1, alg.block_len() - 1, alg.block_len(), alg.block_len() + 1, 1000] {
            let data = rng.bytes(len);
            let whole = alg.digest(&data);
            assert_eq!(whole.len(), alg.output_len());
            let key = rng.upto(2 * alg.block_len() + 1);
            let mac = hmac(alg, &key, &data);
            for _ in 0..8 {
                let cut = rng.below(len + 1);
                let mut h = alg.hasher();
                h.update(&data[..cut]);
                h.update(&data[cut..]);
                assert_eq!(h.finalize(), whole, "{alg:?} len {len} corte {cut}");
                assert_eq!(alg.digest_parts(&[&data[..cut], &data[cut..]]), whole);

                let mut m = Hmac::new(alg, &key);
                m.update(&data[..cut]);
                m.update(&data[cut..]);
                assert_eq!(m.finalize(), mac);
            }
            if len > 0 {
                assert_ne!(alg.digest(&flip(&data, rng.below(len * 8))), whole);
            }
        }
    }
}

#[test]
fn hkdf_prefix_property() {
    // HKDF-Expand con longitud L es prefijo de cualquier salida mas larga.
    let mut rng = Rng(0x5eed_0dcf);
    for alg in [HashAlg::Sha256, HashAlg::Sha384, HashAlg::Sha512] {
        let prk = hkdf_extract(alg, &rng.bytes(16), &rng.bytes(32));
        let info = rng.bytes(10);
        let max = 255 * alg.output_len();
        let full = hkdf_expand(alg, &prk, &info, max);
        for len in [
            0,
            1,
            alg.output_len() - 1,
            alg.output_len(),
            alg.output_len() + 1,
            1000,
            max,
        ] {
            assert_eq!(hkdf_expand(alg, &prk, &info, len), full[..len]);
        }
    }
}

#[test]
fn constant_time_eq_matches_equality() {
    let mut rng = Rng(0x5eed_c7e9);
    for len in 0..64 {
        let a = rng.bytes(len);
        assert!(constant_time_eq(&a, &a.clone()));
        if len > 0 {
            assert!(!constant_time_eq(&a, &flip(&a, rng.below(len * 8))));
            assert!(!constant_time_eq(&a, &a[..len - 1]));
        }
    }
}

#[test]
fn key_exchange_is_commutative() {
    let mut rng = Rng(0x5eed_d4e1);
    for _ in 0..16 {
        let (a, b): ([u8; 32], [u8; 32]) = (rng.array(), rng.array());
        let (pa, pb) = (x25519(&a, &X25519_BASEPOINT), x25519(&b, &X25519_BASEPOINT));
        assert_eq!(x25519(&a, &pb), x25519(&b, &pa));
    }
    for curve in [Curve::P256, Curve::P384] {
        for _ in 0..4 {
            let a = EcPrivateKey::from_bytes(curve, &rng.bytes(curve.scalar_len() - 1)).unwrap();
            let b = EcPrivateKey::from_bytes(curve, &rng.bytes(curve.scalar_len() - 1)).unwrap();
            let (pa, pb) = (a.public_key(), b.public_key());
            let ab = a.diffie_hellman(&pb.point).unwrap();
            assert_eq!(ab, b.diffie_hellman(&pa.point).unwrap());
            // Un punto alterado ya no esta en la curva (o da otro secreto).
            let bad = flip(&pb.point, 8 + rng.below((pb.point.len() - 1) * 8));
            assert_ne!(a.diffie_hellman(&bad), Some(ab));
        }
    }
}

#[test]
fn signatures_verify_and_reject_tampering() {
    let mut rng = Rng(0x5eed_5167);
    for _ in 0..8 {
        let key = Ed25519PrivateKey::from_seed(&rng.array());
        let msg = rng.upto(200);
        let sig = key.sign(&msg);
        let public = key.public_key();
        assert!(ed25519_verify(&public, &msg, &sig));
        assert!(!ed25519_verify(&public, &msg, &flip(&sig, rng.below(512))));
        assert!(!ed25519_verify(&flip(&public, rng.below(256)), &msg, &sig));
        if !msg.is_empty() {
            assert!(!ed25519_verify(&public, &flip(&msg, rng.below(msg.len() * 8)), &sig));
        }
    }
    for (curve, hash) in [(Curve::P256, HashAlg::Sha256), (Curve::P384, HashAlg::Sha384)] {
        for _ in 0..4 {
            let key = EcPrivateKey::from_bytes(curve, &rng.bytes(curve.scalar_len() - 1)).unwrap();
            let public = key.public_key();
            let msg = rng.upto(200);
            let (r, s) = key.sign(&msg, hash);
            assert!(public.verify(&msg, hash, &r, &s));
            // RFC 6979: la misma firma para el mismo mensaje.
            assert_eq!(key.sign(&msg, hash), (r.clone(), s.clone()));
            let bits = r.len() * 8;
            assert!(!public.verify(&msg, hash, &flip(&r, rng.below(bits)), &s));
            assert!(!public.verify(&msg, hash, &r, &flip(&s, rng.below(bits))));
            assert!(!public.verify(&[msg.as_slice(), b"x"].concat(), hash, &r, &s));
        }
    }
}

#[test]
fn ml_kem_round_trip_and_implicit_rejection() {
    let mut rng = Rng(0x5eed_4e11);
    for kem in [mlkem::ML_KEM_512, mlkem::ML_KEM_768, mlkem::ML_KEM_1024] {
        for _ in 0..4 {
            let (ek, dk) = kem.keygen_from_seed(&rng.array());
            assert_eq!(ek.len(), kem.public_key_size());
            assert_eq!(dk.len(), kem.private_key_size());
            assert!(kem.check_public_key(&ek).is_ok() && kem.check_private_key(&dk).is_ok());
            let (k, ct) = kem.encapsulate_with(&ek, &rng.array()).unwrap();
            assert_eq!(kem.decapsulate(&dk, &ct).unwrap(), k);
            // Rechazo implicito: un cifrado alterado da otra clave, sin error,
            // y siempre la misma.
            let bad = flip(&ct, rng.below(ct.len() * 8));
            let k_bad = kem.decapsulate(&dk, &bad).unwrap();
            assert_ne!(k_bad, k);
            assert_eq!(kem.decapsulate(&dk, &bad).unwrap(), k_bad);
            assert!(kem.decapsulate(&dk, &ct[1..]).is_err());
            assert!(kem.encapsulate(&ek[1..]).is_err());
        }
    }
}

#[test]
fn ml_dsa_sign_verify_and_tampering() {
    let mut rng = Rng(0x5eed_d5a0);
    for dsa in [mldsa::ML_DSA_44, mldsa::ML_DSA_65, mldsa::ML_DSA_87] {
        for _ in 0..3 {
            let (pk, sk) = dsa.keygen_from_seed(&rng.array());
            assert_eq!(dsa.public_key_from_private(&sk).unwrap(), pk);
            let (msg, ctx) = (rng.upto(100), rng.upto(8));
            let sig = dsa.sign_deterministic(&sk, &msg, &ctx).unwrap();
            assert_eq!(sig.len(), dsa.signature_size());
            assert!(dsa.verify(&pk, &msg, &sig, &ctx));
            assert_eq!(dsa.sign_deterministic(&sk, &msg, &ctx).unwrap(), sig);
            let hedged = dsa.sign(&sk, &msg, &ctx).unwrap();
            assert!(dsa.verify(&pk, &msg, &hedged, &ctx));

            assert!(!dsa.verify(&pk, &msg, &flip(&sig, rng.below(sig.len() * 8)), &ctx));
            assert!(!dsa.verify(&pk, &[msg.as_slice(), b"x"].concat(), &sig, &ctx));
            assert!(!dsa.verify(&pk, &msg, &sig, &[ctx.as_slice(), b"x"].concat()));
            assert!(!dsa.verify(&flip(&pk, rng.below(pk.len() * 8)), &msg, &sig, &ctx));
            assert!(dsa.sign_deterministic(&sk, &msg, &[0; 256]).is_err());
            assert!(dsa.sign_deterministic(&sk[1..], &msg, &ctx).is_err());
            // Coeficiente de s1 fuera de [-eta, eta] (bits a 1): clave invalida.
            let mut bad_sk = sk.clone();
            bad_sk[128] = 0xff;
            assert!(dsa.sign_deterministic(&bad_sk, &msg, &ctx).is_err());
        }
    }
}
