//! ML-KEM (FIPS 203), el KEM poscuantico basado en reticulos modulares
//! (antes Kyber):
//! claves y textos cifrados son bytes, la clave privada es la expandida
//! (`dk_pke || ek || H(ek) || z`).
//!
//! - Aritmetica en Z_q (q = 3329) con NTT de 7 capas.
//! - Decapsulacion con rechazo implicito en tiempo constante: un texto
//!   cifrado manipulado da un secreto pseudoaleatorio, nunca un error.

use crate::sha3::{sha3_256, sha3_512, shake256, Keccak};

pub const Q: u32 = 3329;
const N: usize = 256;

type Poly = [u16; N];

const fn bitrev7(v: usize) -> usize {
    let mut r = 0;
    let mut i = 0;
    while i < 7 {
        r |= ((v >> i) & 1) << (6 - i);
        i += 1;
    }
    r
}

const fn pow17(mut e: usize) -> u32 {
    let mut base = 17u32;
    let mut acc = 1u32;
    while e > 0 {
        if e & 1 == 1 {
            acc = acc * base % Q;
        }
        base = base * base % Q;
        e >>= 1;
    }
    acc
}

const fn zetas() -> [u16; 128] {
    let mut out = [0u16; 128];
    let mut i = 0;
    while i < 128 {
        out[i] = pow17(bitrev7(i)) as u16;
        i += 1;
    }
    out
}

const fn gammas() -> [u16; 128] {
    let mut out = [0u16; 128];
    let mut i = 0;
    while i < 128 {
        out[i] = pow17(2 * bitrev7(i) + 1) as u16;
        i += 1;
    }
    out
}

const ZETAS: [u16; 128] = zetas();
const GAMMAS: [u16; 128] = gammas();
/// 128^-1 mod q.
const INV128: u32 = 3303;

#[inline(always)]
fn mulq(a: u16, b: u16) -> u16 {
    ((a as u32 * b as u32) % Q) as u16
}

#[inline(always)]
fn addq(a: u16, b: u16) -> u16 {
    let s = a as u32 + b as u32;
    (if s >= Q { s - Q } else { s }) as u16
}

#[inline(always)]
fn subq(a: u16, b: u16) -> u16 {
    (if a >= b {
        a as u32 - b as u32
    } else {
        a as u32 + Q - b as u32
    }) as u16
}

/// Algoritmo 9.
fn ntt(f: &mut Poly) {
    let mut i = 1;
    let mut len = 128;
    while len >= 2 {
        for start in (0..N).step_by(2 * len) {
            let zeta = ZETAS[i];
            i += 1;
            for j in start..start + len {
                let t = mulq(zeta, f[j + len]);
                f[j + len] = subq(f[j], t);
                f[j] = addq(f[j], t);
            }
        }
        len /= 2;
    }
}

/// Algoritmo 10.
fn intt(f: &mut Poly) {
    let mut i = 127;
    let mut len = 2;
    while len <= 128 {
        for start in (0..N).step_by(2 * len) {
            let zeta = ZETAS[i];
            i -= 1;
            for j in start..start + len {
                let t = f[j];
                f[j] = addq(t, f[j + len]);
                f[j + len] = mulq(zeta, subq(f[j + len], t));
            }
        }
        len *= 2;
    }
    for c in f.iter_mut() {
        *c = ((*c as u32 * INV128) % Q) as u16;
    }
}

/// Algoritmos 11 y 12: producto en el dominio NTT, acumulado en `acc`.
fn mul_acc(acc: &mut Poly, f: &Poly, g: &Poly) {
    for i in 0..128 {
        let (a0, a1, b0, b1) = (
            f[2 * i] as u32,
            f[2 * i + 1] as u32,
            g[2 * i] as u32,
            g[2 * i + 1] as u32,
        );
        let c0 = (a0 * b0 + (a1 * b1 % Q) * GAMMAS[i] as u32) % Q;
        let c1 = (a0 * b1 + a1 * b0) % Q;
        acc[2 * i] = addq(acc[2 * i], c0 as u16);
        acc[2 * i + 1] = addq(acc[2 * i + 1], c1 as u16);
    }
}

fn add_assign(a: &mut Poly, b: &Poly) {
    for (x, y) in a.iter_mut().zip(b) {
        *x = addq(*x, *y);
    }
}

/// ByteEncode_d: 256 valores de d bits, orden de bits little-endian.
fn byte_encode(f: &Poly, d: usize, out: &mut Vec<u8>) {
    let mut acc: u64 = 0;
    let mut bits = 0;
    let mask = (1u64 << d) - 1;
    for &c in f.iter() {
        acc |= (c as u64 & mask) << bits;
        bits += d;
        while bits >= 8 {
            out.push(acc as u8);
            acc >>= 8;
            bits -= 8;
        }
    }
}

fn byte_decode(data: &[u8], d: usize) -> Poly {
    let mut f = [0u16; N];
    let mut acc: u64 = 0;
    let mut bits = 0;
    let mut bytes = data.iter();
    let mask = (1u64 << d) - 1;
    for c in f.iter_mut() {
        while bits < d {
            acc |= (*bytes.next().expect("length checked") as u64) << bits;
            bits += 8;
        }
        let v = (acc & mask) as u32;
        acc >>= d;
        bits -= d;
        *c = (if d == 12 { v % Q } else { v }) as u16;
    }
    f
}

fn compress(f: &mut Poly, d: usize) {
    let mask = (1u32 << d) - 1;
    for c in f.iter_mut() {
        *c = (((((*c as u32) << d) + Q / 2) / Q) & mask) as u16;
    }
}

fn decompress(f: &mut Poly, d: usize) {
    let half = 1u32 << (d - 1);
    for c in f.iter_mut() {
        *c = ((*c as u32 * Q + half) >> d) as u16;
    }
}

/// Algoritmo 7: muestreo por rechazo desde SHAKE128(rho || j || i).
fn sample_ntt(rho: &[u8], j: u8, i: u8) -> Poly {
    let mut xof = Keccak::shake128();
    xof.update(rho).update(&[j, i]);
    let mut f = [0u16; N];
    let mut n = 0;
    let mut block = [0u8; 168];
    while n < N {
        xof.squeeze(&mut block);
        for c in block.chunks_exact(3) {
            let d1 = c[0] as u16 | ((c[1] as u16 & 0x0f) << 8);
            let d2 = (c[1] as u16 >> 4) | ((c[2] as u16) << 4);
            if (d1 as u32) < Q && n < N {
                f[n] = d1;
                n += 1;
            }
            if (d2 as u32) < Q && n < N {
                f[n] = d2;
                n += 1;
            }
        }
    }
    f
}

/// Algoritmo 8: distribucion binomial centrada desde PRF_eta(s, b).
fn sample_cbd(seed: &[u8], nonce: u8, eta: usize) -> Poly {
    let mut input = seed.to_vec();
    input.push(nonce);
    let data = shake256(&input, 64 * eta);
    let bit = |k: usize| ((data[k / 8] >> (k % 8)) & 1) as u16;
    let mut f = [0u16; N];
    for (i, c) in f.iter_mut().enumerate() {
        let base = 2 * i * eta;
        let x: u16 = (0..eta).map(|j| bit(base + j)).sum();
        let y: u16 = (0..eta).map(|j| bit(base + eta + j)).sum();
        *c = subq(x, y);
    }
    f
}

fn g(data: &[&[u8]]) -> ([u8; 32], [u8; 32]) {
    let d = sha3_512(&data.concat());
    (d[..32].try_into().unwrap(), d[32..].try_into().unwrap())
}

/// Error de entrada (longitudes o clave publica no reducida).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct KemError(pub String);

impl std::fmt::Display for KemError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for KemError {}

/// Un conjunto de parametros de ML-KEM.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MlKem {
    pub name: &'static str,
    pub k: usize,
    eta1: usize,
    eta2: usize,
    du: usize,
    dv: usize,
}

pub const ML_KEM_512: MlKem = MlKem {
    name: "ML-KEM-512",
    k: 2,
    eta1: 3,
    eta2: 2,
    du: 10,
    dv: 4,
};
pub const ML_KEM_768: MlKem = MlKem {
    name: "ML-KEM-768",
    k: 3,
    eta1: 2,
    eta2: 2,
    du: 10,
    dv: 4,
};
pub const ML_KEM_1024: MlKem = MlKem {
    name: "ML-KEM-1024",
    k: 4,
    eta1: 2,
    eta2: 2,
    du: 11,
    dv: 5,
};

pub const SHARED_SECRET_SIZE: usize = 32;
pub const SEED_SIZE: usize = 64;

/// `"ML-KEM-768"`, `"mlkem768"`, `"768"`...
pub fn get(name: &str) -> Option<MlKem> {
    let key = name.to_ascii_uppercase().replace(['_', '-'], "");
    match key.trim_start_matches("MLKEM") {
        "512" => Some(ML_KEM_512),
        "768" => Some(ML_KEM_768),
        "1024" => Some(ML_KEM_1024),
        _ => None,
    }
}

impl MlKem {
    pub fn public_key_size(&self) -> usize {
        384 * self.k + 32
    }

    pub fn private_key_size(&self) -> usize {
        768 * self.k + 96
    }

    pub fn ciphertext_size(&self) -> usize {
        32 * (self.du * self.k + self.dv)
    }

    fn matrix(&self, rho: &[u8]) -> Vec<Vec<Poly>> {
        (0..self.k)
            .map(|i| (0..self.k).map(|j| sample_ntt(rho, j as u8, i as u8)).collect())
            .collect()
    }

    /// Algoritmo 13.
    fn pke_keygen(&self, d: &[u8]) -> (Vec<u8>, Vec<u8>) {
        let k = self.k;
        let (rho, sigma) = g(&[d, &[k as u8]]);
        let a = self.matrix(&rho);
        let mut nonce = 0u8;
        let mut sample = |eta| {
            let mut p = sample_cbd(&sigma, nonce, eta);
            nonce += 1;
            ntt(&mut p);
            p
        };
        let s: Vec<Poly> = (0..k).map(|_| sample(self.eta1)).collect();
        let e: Vec<Poly> = (0..k).map(|_| sample(self.eta1)).collect();
        let mut ek = Vec::with_capacity(self.public_key_size());
        let mut dk = Vec::with_capacity(384 * k);
        for i in 0..k {
            let mut t = e[i];
            for j in 0..k {
                mul_acc(&mut t, &a[i][j], &s[j]);
            }
            byte_encode(&t, 12, &mut ek);
            byte_encode(&s[i], 12, &mut dk);
        }
        ek.extend_from_slice(&rho);
        (ek, dk)
    }

    /// Algoritmo 14.
    fn pke_encrypt(&self, ek: &[u8], m: &[u8], r: &[u8]) -> Vec<u8> {
        let k = self.k;
        let t: Vec<Poly> = (0..k).map(|i| byte_decode(&ek[384 * i..384 * (i + 1)], 12)).collect();
        let a = self.matrix(&ek[384 * k..]);
        let mut nonce = 0u8;
        let mut y = Vec::with_capacity(k);
        for _ in 0..k {
            let mut p = sample_cbd(r, nonce, self.eta1);
            nonce += 1;
            ntt(&mut p);
            y.push(p);
        }
        let mut e1 = Vec::with_capacity(k);
        for _ in 0..k {
            e1.push(sample_cbd(r, nonce, self.eta2));
            nonce += 1;
        }
        let e2 = sample_cbd(r, nonce, self.eta2);
        let mut out = Vec::with_capacity(self.ciphertext_size());
        for i in 0..k {
            let mut u = [0u16; N];
            for j in 0..k {
                mul_acc(&mut u, &a[j][i], &y[j]);
            }
            intt(&mut u);
            add_assign(&mut u, &e1[i]);
            compress(&mut u, self.du);
            byte_encode(&u, self.du, &mut out);
        }
        let mut v = [0u16; N];
        for j in 0..k {
            mul_acc(&mut v, &t[j], &y[j]);
        }
        intt(&mut v);
        add_assign(&mut v, &e2);
        let mut mu = byte_decode(m, 1);
        decompress(&mut mu, 1);
        add_assign(&mut v, &mu);
        compress(&mut v, self.dv);
        byte_encode(&v, self.dv, &mut out);
        out
    }

    /// Algoritmo 15.
    fn pke_decrypt(&self, dk: &[u8], c: &[u8]) -> Vec<u8> {
        let (k, du, dv) = (self.k, self.du, self.dv);
        let step = 32 * du;
        let mut acc = [0u16; N];
        for i in 0..k {
            let mut u = byte_decode(&c[step * i..step * (i + 1)], du);
            decompress(&mut u, du);
            ntt(&mut u);
            let s = byte_decode(&dk[384 * i..384 * (i + 1)], 12);
            mul_acc(&mut acc, &s, &u);
        }
        intt(&mut acc);
        let mut v = byte_decode(&c[step * k..], dv);
        decompress(&mut v, dv);
        for (x, y) in v.iter_mut().zip(acc.iter()) {
            *x = subq(*x, *y);
        }
        compress(&mut v, 1);
        let mut m = Vec::with_capacity(32);
        byte_encode(&v, 1, &mut m);
        m
    }

    /// Claves `(ek, dk)` desde la semilla `d || z` de 64 bytes (deterministas).
    pub fn keygen_from_seed(&self, seed: &[u8; SEED_SIZE]) -> (Vec<u8>, Vec<u8>) {
        let (d, z) = seed.split_at(32);
        let (ek, mut dk) = self.pke_keygen(d);
        dk.extend_from_slice(&ek);
        dk.extend_from_slice(&sha3_256(&ek));
        dk.extend_from_slice(z);
        (ek, dk)
    }

    /// Claves nuevas: `(encapsulation_key, decapsulation_key)`.
    pub fn keygen(&self) -> (Vec<u8>, Vec<u8>) {
        let mut seed = [0u8; SEED_SIZE];
        crate::crypto::random_bytes(&mut seed);
        self.keygen_from_seed(&seed)
    }

    /// Comprobaciones de FIPS 203 sobre la clave publica (longitud y
    /// coeficientes reducidos modulo q).
    pub fn check_public_key(&self, ek: &[u8]) -> Result<(), KemError> {
        if ek.len() != self.public_key_size() {
            return Err(KemError(format!(
                "{} public keys are {} bytes",
                self.name,
                self.public_key_size()
            )));
        }
        for i in 0..self.k {
            let chunk = &ek[384 * i..384 * (i + 1)];
            let mut again = Vec::with_capacity(384);
            byte_encode(&byte_decode(chunk, 12), 12, &mut again);
            if again != chunk {
                return Err(KemError(format!("{} public key is not reduced modulo q", self.name)));
            }
        }
        Ok(())
    }

    pub fn check_private_key(&self, dk: &[u8]) -> Result<(), KemError> {
        if dk.len() != self.private_key_size() {
            return Err(KemError(format!(
                "{} private keys are {} bytes",
                self.name,
                self.private_key_size()
            )));
        }
        let k = self.k;
        let ek = &dk[384 * k..768 * k + 32];
        if !crate::crypto::constant_time_eq(&sha3_256(ek), &dk[768 * k + 32..768 * k + 64]) {
            return Err(KemError(format!("{} private key fails its hash check", self.name)));
        }
        Ok(())
    }

    /// La clave publica incluida en la privada expandida.
    pub fn public_key_from_private<'a>(&self, dk: &'a [u8]) -> Result<&'a [u8], KemError> {
        self.check_private_key(dk)?;
        Ok(&dk[384 * self.k..768 * self.k + 32])
    }

    /// Con el mensaje `m` fijo (solo para vectores de prueba).
    pub fn encapsulate_with(&self, ek: &[u8], m: &[u8; 32]) -> Result<([u8; 32], Vec<u8>), KemError> {
        self.check_public_key(ek)?;
        let (shared, r) = g(&[m, &sha3_256(ek)]);
        Ok((shared, self.pke_encrypt(ek, m, &r)))
    }

    /// `(shared_secret, ciphertext)` para la clave publica `ek`.
    pub fn encapsulate(&self, ek: &[u8]) -> Result<([u8; 32], Vec<u8>), KemError> {
        let mut m = [0u8; 32];
        crate::crypto::random_bytes(&mut m);
        self.encapsulate_with(ek, &m)
    }

    /// Recupera el secreto; un texto cifrado falsificado da uno aleatorio
    /// (rechazo implicito), elegido sin ramas dependientes del secreto.
    pub fn decapsulate(&self, dk: &[u8], ct: &[u8]) -> Result<[u8; 32], KemError> {
        self.check_private_key(dk)?;
        if ct.len() != self.ciphertext_size() {
            return Err(KemError(format!(
                "{} ciphertexts are {} bytes",
                self.name,
                self.ciphertext_size()
            )));
        }
        let k = self.k;
        let dk_pke = &dk[..384 * k];
        let ek = &dk[384 * k..768 * k + 32];
        let h = &dk[768 * k + 32..768 * k + 64];
        let z = &dk[768 * k + 64..];
        let m = self.pke_decrypt(dk_pke, ct);
        let (shared, r) = g(&[&m, h]);
        let rejected: [u8; 32] = shake256(&[z, ct].concat(), 32).try_into().unwrap();
        let again = self.pke_encrypt(ek, &m, &r);
        let mut diff = 0u8;
        for (a, b) in again.iter().zip(ct) {
            diff |= a ^ b;
        }
        // 0xff si son iguales, 0x00 si no.
        let equal = ((diff as u16).wrapping_sub(1) >> 8) as u8;
        let mut out = [0u8; 32];
        for i in 0..32 {
            out[i] = (shared[i] & equal) | (rejected[i] & !equal);
        }
        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::crypto::hex;

    /// Vectores fijos: semilla 0..64,
    /// mensaje 0x42 x 32. Columnas: SHA3-256(ek), SHA3-256(dk), secreto,
    /// SHA3-256(ct), secreto de rechazo con el primer byte alterado.
    const VECTORS: [(MlKem, [&str; 5]); 3] = [
        (
            ML_KEM_512,
            [
                "82f101ff648063b376e2bb6c5b7455f655a50c2feadade150efa0e0e6f365aea",
                "0bd3f5df01098ac9c29d687c7f1bd0588a5573feeef8f1e3b4573fa7f6ab57c8",
                "f5efd3b124fd64aa955dfccd56085bfa7dd633957a583ef2425c4faf7799d972",
                "a87df500822d8fae370255aa3b71c132756c4804b98b8ae6634a5a4bee685c12",
                "c1d81e9fb7422e549742297d2e03f030c542116cd4bb4cb7668c121d8f8befce",
            ],
        ),
        (
            ML_KEM_768,
            [
                "a24e16d8f8f9383a95b77050f4d9fd2f5733eec1d63ef3c23ebf9918173669a7",
                "1149f17c3c4ac6ab1e3e2d9d8bd0171355ac0fa31bb8855c48ceade874c0864b",
                "b83e7f23b33f909715c7a50b0d4b1f6684d53e1f4b9056f803b29f058ccb5566",
                "e9a0824664dba3f8f3c86ecb43a0c889030947ff01d276d04d46c204b62fc221",
                "3816af13752429d4e8b800fd2c691b3254d09ed953cf287c99453d3d8057b41e",
            ],
        ),
        (
            ML_KEM_1024,
            [
                "61349e5c131a7e116a0463861d7d18663c5627c38c7147ddaadfd48acd7a4535",
                "f0db5d938027fcd9bad87847d52c14cf0c4abcf0703b749793f212111ffb303b",
                "dde5bda1124813a06cdcc735df4926b412e014ec3271a3a2fb0340e667183279",
                "332ad96959499e023f53a96dcb106525deb6a3fbcb674324fe432acca9b3d545",
                "3cf76b5d88b6b780cb21a8724e3cdc32c1a79c23fb59f401f80f13cedb19fd1a",
            ],
        ),
    ];

    #[test]
    fn matches_fixed_vectors() {
        let mut seed = [0u8; 64];
        for (i, b) in seed.iter_mut().enumerate() {
            *b = i as u8;
        }
        for (kem, [ek_h, dk_h, ss_h, ct_h, rej_h]) in VECTORS {
            let (ek, dk) = kem.keygen_from_seed(&seed);
            assert_eq!(ek.len(), kem.public_key_size());
            assert_eq!(dk.len(), kem.private_key_size());
            assert_eq!(hex(&sha3_256(&ek)), ek_h, "{}", kem.name);
            assert_eq!(hex(&sha3_256(&dk)), dk_h, "{}", kem.name);
            let (ss, ct) = kem.encapsulate_with(&ek, &[0x42; 32]).unwrap();
            assert_eq!(hex(&ss), ss_h, "{}", kem.name);
            assert_eq!(hex(&sha3_256(&ct)), ct_h, "{}", kem.name);
            assert_eq!(kem.decapsulate(&dk, &ct).unwrap(), ss);
            let mut bad = ct.clone();
            bad[0] ^= 1;
            assert_eq!(hex(&kem.decapsulate(&dk, &bad).unwrap()), rej_h, "{}", kem.name);
            assert_eq!(kem.public_key_from_private(&dk).unwrap(), &ek[..]);
        }
    }

    #[test]
    fn random_roundtrip_and_checks() {
        let kem = ML_KEM_768;
        let (ek, dk) = kem.keygen();
        let (ss, ct) = kem.encapsulate(&ek).unwrap();
        assert_eq!(kem.decapsulate(&dk, &ct).unwrap(), ss);
        // Coeficiente sin reducir (0xfff >= q) en la clave publica.
        let mut bad = ek.clone();
        bad[0] = 0xff;
        bad[1] |= 0x0f;
        assert!(kem.check_public_key(&bad).is_err());
        assert!(kem.encapsulate(&ek[1..]).is_err());
        let mut bad_dk = dk.clone();
        bad_dk[384 * 3 + 5] ^= 1; // dentro del ek embebido: falla el hash
        assert!(kem.decapsulate(&bad_dk, &ct).is_err());
        assert!(kem.decapsulate(&dk, &ct[1..]).is_err());
        assert_eq!(get("mlkem768"), Some(ML_KEM_768));
        assert_eq!(get("ML-KEM-1024"), Some(ML_KEM_1024));
        assert_eq!(get("kyber"), None);
    }
}
