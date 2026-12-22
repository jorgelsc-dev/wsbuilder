//! ML-DSA (FIPS 204), la firma poscuantica sobre reticulos modulares (antes
//! Dilithium):
//! claves y firmas son bytes, la clave privada es el `sk` codificado del
//! estandar y `keygen_from_seed` toma la semilla `xi` de 32 bytes.
//!
//! | conjunto  | nivel NIST | publica | privada | firma |
//! |-----------|-----------:|--------:|--------:|------:|
//! | ML-DSA-44 | 2          | 1312    | 2560    | 2420  |
//! | ML-DSA-65 | 3          | 1952    | 4032    | 3309  |
//! | ML-DSA-87 | 5          | 2592    | 4896    | 4627  |
//!
//! Firmas "puras" con contexto opcional (hasta 255 bytes). Por defecto la
//! firma es *hedged* (mezcla aleatoriedad, protege frente a ataques de
//! fallos); `sign_deterministic` da la variante determinista.

use crate::sha3::Keccak;

pub const Q: u32 = 8_380_417;
const N: usize = 256;
const D: u32 = 13;
/// 256^-1 mod q.
const INV_256: u64 = 8_347_681;

type Poly = [u32; N];

const fn bitrev8(v: usize) -> usize {
    let mut r = 0;
    let mut i = 0;
    while i < 8 {
        r |= ((v >> i) & 1) << (7 - i);
        i += 1;
    }
    r
}

const fn zetas() -> [u32; 256] {
    let mut out = [0u32; 256];
    let mut i = 0;
    while i < 256 {
        let mut e = bitrev8(i);
        let mut base = 1753u64;
        let mut acc = 1u64;
        while e > 0 {
            if e & 1 == 1 {
                acc = acc * base % Q as u64;
            }
            base = base * base % Q as u64;
            e >>= 1;
        }
        out[i] = acc as u32;
        i += 1;
    }
    out
}

const ZETAS: [u32; 256] = zetas();

#[inline(always)]
fn mulq(a: u32, b: u32) -> u32 {
    (a as u64 * b as u64 % Q as u64) as u32
}

#[inline(always)]
fn addq(a: u32, b: u32) -> u32 {
    let s = a + b;
    if s >= Q {
        s - Q
    } else {
        s
    }
}

#[inline(always)]
fn subq(a: u32, b: u32) -> u32 {
    if a >= b {
        a - b
    } else {
        a + Q - b
    }
}

fn ntt(w: &mut Poly) {
    let mut m = 0;
    let mut len = 128;
    while len >= 1 {
        for start in (0..N).step_by(2 * len) {
            m += 1;
            let zeta = ZETAS[m];
            for j in start..start + len {
                let t = mulq(zeta, w[j + len]);
                w[j + len] = subq(w[j], t);
                w[j] = addq(w[j], t);
            }
        }
        len >>= 1;
    }
}

fn intt(w: &mut Poly) {
    let mut m = 256;
    let mut len = 1;
    while len < N {
        for start in (0..N).step_by(2 * len) {
            m -= 1;
            let zeta = Q - ZETAS[m];
            for j in start..start + len {
                let t = w[j];
                w[j] = addq(t, w[j + len]);
                w[j + len] = mulq(zeta, subq(t, w[j + len]));
            }
        }
        len <<= 1;
    }
    for x in w.iter_mut() {
        *x = (*x as u64 * INV_256 % Q as u64) as u32;
    }
}

fn pointwise(f: &Poly, g: &Poly) -> Poly {
    let mut out = [0u32; N];
    for i in 0..N {
        out[i] = mulq(f[i], g[i]);
    }
    out
}

fn mul_acc(acc: &mut Poly, f: &Poly, g: &Poly) {
    for i in 0..N {
        acc[i] = addq(acc[i], mulq(f[i], g[i]));
    }
}

fn add(f: &Poly, g: &Poly) -> Poly {
    let mut out = [0u32; N];
    for i in 0..N {
        out[i] = addq(f[i], g[i]);
    }
    out
}

fn sub(f: &Poly, g: &Poly) -> Poly {
    let mut out = [0u32; N];
    for i in 0..N {
        out[i] = subq(f[i], g[i]);
    }
    out
}

fn ntt_of(f: &Poly) -> Poly {
    let mut g = *f;
    ntt(&mut g);
    g
}

fn intt_of(f: Poly) -> Poly {
    let mut g = f;
    intt(&mut g);
    g
}

/// `r mod± m`: representante en (-m/2, m/2].
#[inline(always)]
fn centered(value: u32, m: u32) -> i64 {
    let r = (value % m) as i64;
    if r > (m >> 1) as i64 {
        r - m as i64
    } else {
        r
    }
}

fn inf_norm(polys: &[Poly]) -> u32 {
    let half = Q >> 1;
    polys
        .iter()
        .flat_map(|p| p.iter())
        .map(|&x| if x > half { Q - x } else { x })
        .max()
        .unwrap_or(0)
}

fn bitlen(v: u32) -> u32 {
    32 - v.leading_zeros()
}

fn shake256(parts: &[&[u8]], len: usize) -> Vec<u8> {
    let mut k = Keccak::shake256();
    for p in parts {
        k.update(p);
    }
    k.squeeze_vec(len)
}

/// Empaqueta valores de `bits` bits (little-endian).
fn pack_bits(values: impl Iterator<Item = u32>, bits: u32, out: &mut Vec<u8>) {
    let mut acc: u64 = 0;
    let mut n = 0;
    for v in values {
        acc |= (v as u64) << n;
        n += bits;
        while n >= 8 {
            out.push(acc as u8);
            acc >>= 8;
            n -= 8;
        }
    }
    if n > 0 {
        out.push(acc as u8);
    }
}

fn unpack_bits(data: &[u8], bits: u32) -> [u32; N] {
    let mut out = [0u32; N];
    let mut acc: u64 = 0;
    let mut n = 0;
    let mut bytes = data.iter();
    let mask = (1u64 << bits) - 1;
    for o in out.iter_mut() {
        while n < bits {
            acc |= (*bytes.next().unwrap_or(&0) as u64) << n;
            n += 8;
        }
        *o = (acc & mask) as u32;
        acc >>= bits;
        n -= bits;
    }
    out
}

/// Coeficientes en [-a, b], guardados como `b - w` en bitlen(a + b) bits.
fn bit_pack(poly: &Poly, a: u32, b: u32, out: &mut Vec<u8>) {
    pack_bits(
        poly.iter().map(|&x| (b as i64 - centered(x, Q)) as u32),
        bitlen(a + b),
        out,
    );
}

fn bit_unpack(data: &[u8], a: u32, b: u32) -> Poly {
    let mut p = unpack_bits(data, bitlen(a + b));
    for x in p.iter_mut() {
        *x = ((b as i64 - *x as i64).rem_euclid(Q as i64)) as u32;
    }
    p
}

/// Error de entrada (longitudes, contexto demasiado largo, clave incoherente).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DsaError(pub String);

impl std::fmt::Display for DsaError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for DsaError {}

/// Un conjunto de parametros de ML-DSA.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MlDsa {
    pub name: &'static str,
    tau: u32,
    lambda: usize,
    gamma1: u32,
    gamma2: u32,
    k: usize,
    l: usize,
    eta: u32,
    omega: usize,
}

pub const ML_DSA_44: MlDsa = MlDsa {
    name: "ML-DSA-44",
    tau: 39,
    lambda: 128,
    gamma1: 1 << 17,
    gamma2: (Q - 1) / 88,
    k: 4,
    l: 4,
    eta: 2,
    omega: 80,
};
pub const ML_DSA_65: MlDsa = MlDsa {
    name: "ML-DSA-65",
    tau: 49,
    lambda: 192,
    gamma1: 1 << 19,
    gamma2: (Q - 1) / 32,
    k: 6,
    l: 5,
    eta: 4,
    omega: 55,
};
pub const ML_DSA_87: MlDsa = MlDsa {
    name: "ML-DSA-87",
    tau: 60,
    lambda: 256,
    gamma1: 1 << 19,
    gamma2: (Q - 1) / 32,
    k: 8,
    l: 7,
    eta: 2,
    omega: 75,
};

pub const SEED_SIZE: usize = 32;

/// `"ML-DSA-65"`, `"mldsa65"`, `"65"`...
pub fn get(name: &str) -> Option<MlDsa> {
    let key = name.to_ascii_uppercase().replace(['_', '-'], "");
    match key.trim_start_matches("MLDSA") {
        "44" => Some(ML_DSA_44),
        "65" => Some(ML_DSA_65),
        "87" => Some(ML_DSA_87),
        _ => None,
    }
}

struct SecretKey {
    rho: Vec<u8>,
    key: Vec<u8>,
    tr: Vec<u8>,
    s1: Vec<Poly>,
    s2: Vec<Poly>,
    t0: Vec<Poly>,
}

impl MlDsa {
    fn beta(&self) -> u32 {
        self.tau * self.eta
    }

    fn c_tilde_size(&self) -> usize {
        self.lambda / 4
    }

    fn eta_bits(&self) -> usize {
        bitlen(2 * self.eta) as usize
    }

    fn z_bits(&self) -> usize {
        1 + bitlen(self.gamma1 - 1) as usize
    }

    fn w1_bits(&self) -> u32 {
        bitlen((Q - 1) / (2 * self.gamma2) - 1)
    }

    pub fn public_key_size(&self) -> usize {
        32 + 320 * self.k
    }

    pub fn private_key_size(&self) -> usize {
        128 + 32 * ((self.k + self.l) * self.eta_bits()) + 416 * self.k
    }

    pub fn signature_size(&self) -> usize {
        self.c_tilde_size() + self.l * 32 * self.z_bits() + self.omega + self.k
    }

    // -- muestreo

    /// SHAKE128(rho || s || r), rechazo de valores >= q.
    fn rej_ntt_poly(rho: &[u8], s: u8, r: u8) -> Poly {
        let mut xof = Keccak::shake128();
        xof.update(rho).update(&[s, r]);
        let mut out = [0u32; N];
        let mut n = 0;
        let mut block = [0u8; 168];
        while n < N {
            xof.squeeze(&mut block);
            for c in block.chunks_exact(3) {
                let v = c[0] as u32 | (c[1] as u32) << 8 | ((c[2] & 0x7f) as u32) << 16;
                if v < Q && n < N {
                    out[n] = v;
                    n += 1;
                }
            }
        }
        out
    }

    fn rej_bounded_poly(&self, seed: &[u8], nonce: u16) -> Poly {
        let mut xof = Keccak::shake256();
        xof.update(seed).update(&nonce.to_le_bytes());
        let mut out = [0u32; N];
        let mut n = 0;
        let mut block = [0u8; 136];
        while n < N {
            xof.squeeze(&mut block);
            for &byte in block.iter() {
                for half in [byte & 0x0f, byte >> 4] {
                    if n == N {
                        break;
                    }
                    let half = half as u32;
                    if self.eta == 2 && half < 15 {
                        out[n] = subq(2, half % 5);
                        n += 1;
                    } else if self.eta == 4 && half < 9 {
                        out[n] = subq(4, half);
                        n += 1;
                    }
                }
            }
        }
        out
    }

    /// Matriz A en el dominio NTT, por filas: `a[r][s]`.
    fn expand_a(&self, rho: &[u8]) -> Vec<Vec<Poly>> {
        (0..self.k)
            .map(|r| (0..self.l).map(|s| Self::rej_ntt_poly(rho, s as u8, r as u8)).collect())
            .collect()
    }

    fn expand_mask(&self, rho: &[u8], kappa: u16) -> Vec<Poly> {
        let bytes = 32 * self.z_bits();
        (0..self.l)
            .map(|r| {
                let data = shake256(&[rho, &(kappa + r as u16).to_le_bytes()], bytes);
                bit_unpack(&data, self.gamma1 - 1, self.gamma1)
            })
            .collect()
    }

    fn sample_in_ball(&self, seed: &[u8]) -> Poly {
        let mut xof = Keccak::shake256();
        xof.update(seed);
        let mut sign_bytes = [0u8; 8];
        xof.squeeze(&mut sign_bytes);
        let signs = u64::from_le_bytes(sign_bytes);
        let mut c = [0u32; N];
        let tau = self.tau as usize;
        let mut byte = [0u8; 1];
        for i in N - tau..N {
            let j = loop {
                xof.squeeze(&mut byte);
                if byte[0] as usize <= i {
                    break byte[0] as usize;
                }
            };
            c[i] = c[j];
            c[j] = if (signs >> (i + tau - N)) & 1 == 1 { Q - 1 } else { 1 };
        }
        c
    }

    // -- redondeo

    fn power2round(value: u32) -> (u32, u32) {
        let r0 = centered(value, 1 << D);
        (((value as i64 - r0) >> D) as u32, (r0.rem_euclid(Q as i64)) as u32)
    }

    fn decompose(&self, value: u32) -> (u32, i64) {
        let r0 = centered(value, 2 * self.gamma2);
        let diff = value as i64 - r0;
        if diff == (Q - 1) as i64 {
            (0, r0 - 1)
        } else {
            ((diff / (2 * self.gamma2) as i64) as u32, r0)
        }
    }

    fn high_bits(&self, value: u32) -> u32 {
        self.decompose(value).0
    }

    fn use_hint(&self, hint: bool, value: u32) -> u32 {
        let m = (Q - 1) / (2 * self.gamma2);
        let (r1, r0) = self.decompose(value);
        match (hint, r0 > 0) {
            (false, _) => r1,
            (true, true) => (r1 + 1) % m,
            (true, false) => (r1 + m - 1) % m,
        }
    }

    // -- codificaciones

    fn pk_encode(&self, rho: &[u8], t1: &[Poly]) -> Vec<u8> {
        let mut out = rho.to_vec();
        for p in t1 {
            pack_bits(p.iter().copied(), 10, &mut out);
        }
        out
    }

    fn pk_decode(&self, pk: &[u8]) -> Option<(Vec<u8>, Vec<Poly>)> {
        if pk.len() != self.public_key_size() {
            return None;
        }
        let t1 = (0..self.k)
            .map(|i| unpack_bits(&pk[32 + 320 * i..32 + 320 * (i + 1)], 10))
            .collect();
        Some((pk[..32].to_vec(), t1))
    }

    fn sk_encode(&self, sk: &SecretKey) -> Vec<u8> {
        let mut out = Vec::with_capacity(self.private_key_size());
        out.extend_from_slice(&sk.rho);
        out.extend_from_slice(&sk.key);
        out.extend_from_slice(&sk.tr);
        for p in sk.s1.iter().chain(&sk.s2) {
            bit_pack(p, self.eta, self.eta, &mut out);
        }
        let half = 1 << (D - 1);
        for p in &sk.t0 {
            bit_pack(p, half - 1, half, &mut out);
        }
        out
    }

    fn sk_decode(&self, sk: &[u8]) -> Result<SecretKey, DsaError> {
        if sk.len() != self.private_key_size() {
            return Err(DsaError(format!(
                "{} private keys are {} bytes",
                self.name,
                self.private_key_size()
            )));
        }
        let step = 32 * self.eta_bits();
        let mut offset = 128;
        let mut take = |len: usize| {
            let s = &sk[offset..offset + len];
            offset += len;
            s
        };
        // Los coeficientes de s1 y s2 estan en [-eta, eta]: un valor
        // empaquetado mayor que 2*eta es una clave malformada.
        let eta = self.eta;
        let eta_poly = |data: &[u8]| {
            if unpack_bits(data, bitlen(2 * eta)).iter().any(|&x| x > 2 * eta) {
                return Err(DsaError(
                    "ML-DSA private key has s1/s2 coefficients out of range".into(),
                ));
            }
            Ok(bit_unpack(data, eta, eta))
        };
        let s1 = (0..self.l)
            .map(|_| eta_poly(take(step)))
            .collect::<Result<Vec<_>, _>>()?;
        let s2 = (0..self.k)
            .map(|_| eta_poly(take(step)))
            .collect::<Result<Vec<_>, _>>()?;
        let half = 1 << (D - 1);
        let t0 = (0..self.k).map(|_| bit_unpack(take(416), half - 1, half)).collect();
        Ok(SecretKey {
            rho: sk[..32].to_vec(),
            key: sk[32..64].to_vec(),
            tr: sk[64..128].to_vec(),
            s1,
            s2,
            t0,
        })
    }

    fn w1_encode(&self, w1: &[Poly]) -> Vec<u8> {
        let mut out = Vec::new();
        for p in w1 {
            pack_bits(p.iter().copied(), self.w1_bits(), &mut out);
        }
        out
    }

    fn hint_unpack(&self, data: &[u8]) -> Option<Vec<[bool; N]>> {
        let omega = self.omega;
        let mut hints = vec![[false; N]; self.k];
        let mut index = 0;
        for (i, h) in hints.iter_mut().enumerate() {
            let end = data[omega + i] as usize;
            if end < index || end > omega {
                return None;
            }
            let first = index;
            while index < end {
                if index > first && data[index - 1] >= data[index] {
                    return None;
                }
                h[data[index] as usize] = true;
                index += 1;
            }
        }
        if data[index..omega].iter().any(|&b| b != 0) {
            return None;
        }
        Some(hints)
    }

    /// `A * v` con `v` ya en NTT: resultado en NTT.
    fn mat_vec(a: &[Vec<Poly>], v: &[Poly]) -> Vec<Poly> {
        a.iter()
            .map(|row| {
                let mut acc = [0u32; N];
                for (aij, vj) in row.iter().zip(v) {
                    mul_acc(&mut acc, aij, vj);
                }
                acc
            })
            .collect()
    }

    // -- algoritmos

    /// `(public_key, private_key)` desde la semilla `xi` (deterministas).
    pub fn keygen_from_seed(&self, seed: &[u8; SEED_SIZE]) -> (Vec<u8>, Vec<u8>) {
        let expanded = shake256(&[seed, &[self.k as u8, self.l as u8]], 128);
        let (rho, rho_prime, key) = (&expanded[..32], &expanded[32..96], &expanded[96..]);
        let a = self.expand_a(rho);
        let s1: Vec<Poly> = (0..self.l)
            .map(|r| self.rej_bounded_poly(rho_prime, r as u16))
            .collect();
        let s2: Vec<Poly> = (0..self.k)
            .map(|r| self.rej_bounded_poly(rho_prime, (r + self.l) as u16))
            .collect();
        let s1_hat: Vec<Poly> = s1.iter().map(ntt_of).collect();
        let mut t1 = Vec::with_capacity(self.k);
        let mut t0 = Vec::with_capacity(self.k);
        for (as1, s2i) in Self::mat_vec(&a, &s1_hat).into_iter().zip(&s2) {
            let t = add(&intt_of(as1), s2i);
            let (mut hi, mut lo) = ([0u32; N], [0u32; N]);
            for (j, &x) in t.iter().enumerate() {
                (hi[j], lo[j]) = Self::power2round(x);
            }
            t1.push(hi);
            t0.push(lo);
        }
        let pk = self.pk_encode(rho, &t1);
        let tr = shake256(&[&pk], 64);
        let sk = self.sk_encode(&SecretKey {
            rho: rho.to_vec(),
            key: key.to_vec(),
            tr,
            s1,
            s2,
            t0,
        });
        (pk, sk)
    }

    pub fn keygen(&self) -> (Vec<u8>, Vec<u8>) {
        let mut seed = [0u8; SEED_SIZE];
        crate::crypto::random_bytes(&mut seed);
        self.keygen_from_seed(&seed)
    }

    /// Reconstruye la clave publica desde la privada (y comprueba `tr`).
    pub fn public_key_from_private(&self, sk: &[u8]) -> Result<Vec<u8>, DsaError> {
        let s = self.sk_decode(sk)?;
        let a = self.expand_a(&s.rho);
        let s1_hat: Vec<Poly> = s.s1.iter().map(ntt_of).collect();
        let t1: Vec<Poly> = Self::mat_vec(&a, &s1_hat)
            .into_iter()
            .zip(&s.s2)
            .map(|(as1, s2i)| {
                let t = add(&intt_of(as1), s2i);
                let mut hi = [0u32; N];
                for (j, &x) in t.iter().enumerate() {
                    hi[j] = Self::power2round(x).0;
                }
                hi
            })
            .collect();
        let pk = self.pk_encode(&s.rho, &t1);
        if !crate::crypto::constant_time_eq(&shake256(&[&pk], 64), &s.tr) {
            return Err(DsaError(format!("{} private key is inconsistent", self.name)));
        }
        Ok(pk)
    }

    /// `M' = 0 || len(ctx) || ctx || M` (firma "pura" de FIPS 204).
    fn formatted(message: &[u8], context: &[u8]) -> Result<Vec<u8>, DsaError> {
        if context.len() > 255 {
            return Err(DsaError("an ML-DSA context string is at most 255 bytes".into()));
        }
        Ok([&[0u8, context.len() as u8][..], context, message].concat())
    }

    /// Firma *hedged* de `message` ligada a `context`.
    pub fn sign(&self, sk: &[u8], message: &[u8], context: &[u8]) -> Result<Vec<u8>, DsaError> {
        let mut rnd = [0u8; 32];
        crate::crypto::random_bytes(&mut rnd);
        self.sign_internal(sk, &Self::formatted(message, context)?, &rnd)
    }

    /// Variante determinista (`rnd` = 0).
    pub fn sign_deterministic(&self, sk: &[u8], message: &[u8], context: &[u8]) -> Result<Vec<u8>, DsaError> {
        self.sign_internal(sk, &Self::formatted(message, context)?, &[0u8; 32])
    }

    pub fn verify(&self, pk: &[u8], message: &[u8], signature: &[u8], context: &[u8]) -> bool {
        match Self::formatted(message, context) {
            Ok(m) => self.verify_internal(pk, &m, signature),
            Err(_) => false,
        }
    }

    /// ML-DSA.Sign_internal (algoritmo 7) sobre `M'` ya formateado.
    pub fn sign_internal(&self, sk: &[u8], message: &[u8], rnd: &[u8; 32]) -> Result<Vec<u8>, DsaError> {
        let tr = sk
            .get(64..128)
            .ok_or_else(|| DsaError("private key too short".into()))?;
        let mu: [u8; 64] = shake256(&[tr, message], 64).try_into().unwrap();
        self.sign_mu(sk, &mu, rnd)
    }

    /// Firma con `mu` calculado fuera ("external mu").
    pub fn sign_mu(&self, sk: &[u8], mu: &[u8; 64], rnd: &[u8; 32]) -> Result<Vec<u8>, DsaError> {
        let s = self.sk_decode(sk)?;
        let (k, l) = (self.k, self.l);
        let s1_hat: Vec<Poly> = s.s1.iter().map(ntt_of).collect();
        let s2_hat: Vec<Poly> = s.s2.iter().map(ntt_of).collect();
        let t0_hat: Vec<Poly> = s.t0.iter().map(ntt_of).collect();
        let a = self.expand_a(&s.rho);
        let rho_pp = shake256(&[&s.key, rnd, mu], 64);
        let (gamma1, gamma2, beta) = (self.gamma1, self.gamma2, self.beta());
        let mut kappa: u16 = 0;
        loop {
            let y = self.expand_mask(&rho_pp, kappa);
            kappa += l as u16;
            let y_hat: Vec<Poly> = y.iter().map(ntt_of).collect();
            let w: Vec<Poly> = Self::mat_vec(&a, &y_hat).into_iter().map(intt_of).collect();
            let mut w1 = vec![[0u32; N]; k];
            for i in 0..k {
                for j in 0..N {
                    w1[i][j] = self.high_bits(w[i][j]);
                }
            }
            let c_tilde = shake256(&[mu, &self.w1_encode(&w1)], self.c_tilde_size());
            let c_hat = ntt_of(&self.sample_in_ball(&c_tilde));
            let z: Vec<Poly> = (0..l)
                .map(|j| add(&y[j], &intt_of(pointwise(&c_hat, &s1_hat[j]))))
                .collect();
            if inf_norm(&z) >= gamma1 - beta {
                continue;
            }
            let r: Vec<Poly> = (0..k)
                .map(|i| sub(&w[i], &intt_of(pointwise(&c_hat, &s2_hat[i]))))
                .collect();
            let low_max = r
                .iter()
                .flat_map(|p| p.iter())
                .map(|&x| self.decompose(x).1.unsigned_abs())
                .max()
                .unwrap_or(0);
            if low_max >= (gamma2 - beta) as u64 {
                continue;
            }
            let ct0: Vec<Poly> = (0..k).map(|i| intt_of(pointwise(&c_hat, &t0_hat[i]))).collect();
            if inf_norm(&ct0) >= gamma2 {
                continue;
            }
            // MakeHint(-ct0, w - cs2 + ct0): sumar -ct0 cambia los bits altos?
            let mut hints = Vec::with_capacity(self.omega + k);
            let mut ends = Vec::with_capacity(k);
            for i in 0..k {
                for j in 0..N {
                    let base = addq(r[i][j], ct0[i][j]);
                    if self.high_bits(base) != self.high_bits(r[i][j]) {
                        hints.push(j as u8);
                    }
                }
                ends.push(hints.len() as u8);
            }
            if hints.len() > self.omega {
                continue;
            }
            let mut sig = c_tilde;
            for p in &z {
                bit_pack(p, gamma1 - 1, gamma1, &mut sig);
            }
            hints.resize(self.omega, 0);
            sig.extend(hints);
            sig.extend(ends);
            return Ok(sig);
        }
    }

    /// ML-DSA.Verify_internal (algoritmo 8) sobre `M'` ya formateado.
    pub fn verify_internal(&self, pk: &[u8], message: &[u8], signature: &[u8]) -> bool {
        let tr = shake256(&[pk], 64);
        let mu: [u8; 64] = shake256(&[&tr, message], 64).try_into().unwrap();
        self.verify_mu(pk, &mu, signature)
    }

    pub fn verify_mu(&self, pk: &[u8], mu: &[u8; 64], signature: &[u8]) -> bool {
        if signature.len() != self.signature_size() {
            return false;
        }
        let Some((rho, t1)) = self.pk_decode(pk) else {
            return false;
        };
        let size = self.c_tilde_size();
        let c_tilde = &signature[..size];
        let step = 32 * self.z_bits();
        let z: Vec<Poly> = (0..self.l)
            .map(|j| {
                bit_unpack(
                    &signature[size + step * j..size + step * (j + 1)],
                    self.gamma1 - 1,
                    self.gamma1,
                )
            })
            .collect();
        let Some(hints) = self.hint_unpack(&signature[size + step * self.l..]) else {
            return false;
        };
        if inf_norm(&z) >= self.gamma1 - self.beta() {
            return false;
        }
        let a = self.expand_a(&rho);
        let c_hat = ntt_of(&self.sample_in_ball(c_tilde));
        let z_hat: Vec<Poly> = z.iter().map(ntt_of).collect();
        let az = Self::mat_vec(&a, &z_hat);
        let mut w1 = vec![[0u32; N]; self.k];
        for i in 0..self.k {
            let mut t1_shift = [0u32; N];
            for j in 0..N {
                t1_shift[j] = ((t1[i][j] as u64) << D) as u32 % Q;
            }
            let approx = intt_of(sub(&az[i], &pointwise(&c_hat, &ntt_of(&t1_shift))));
            for j in 0..N {
                w1[i][j] = self.use_hint(hints[i][j], approx[j]);
            }
        }
        let expected = shake256(&[mu, &self.w1_encode(&w1)], size);
        crate::crypto::constant_time_eq(&expected, c_tilde)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sizes_and_roundtrip() {
        for (dsa, sizes) in [
            (ML_DSA_44, (1312, 2560, 2420)),
            (ML_DSA_65, (1952, 4032, 3309)),
            (ML_DSA_87, (2592, 4896, 4627)),
        ] {
            assert_eq!(
                (dsa.public_key_size(), dsa.private_key_size(), dsa.signature_size()),
                sizes
            );
            let (pk, sk) = dsa.keygen();
            assert_eq!((pk.len(), sk.len()), (sizes.0, sizes.1));
            let sig = dsa.sign(&sk, b"hola", b"ctx").unwrap();
            assert_eq!(sig.len(), sizes.2);
            assert!(dsa.verify(&pk, b"hola", &sig, b"ctx"));
            assert!(!dsa.verify(&pk, b"hola", &sig, b"otro"));
            assert!(!dsa.verify(&pk, b"hola!", &sig, b"ctx"));
            let mut bad = sig.clone();
            bad[10] ^= 1;
            assert!(!dsa.verify(&pk, b"hola", &bad, b"ctx"));
            assert_eq!(dsa.public_key_from_private(&sk).unwrap(), pk);
            // Determinista: misma firma dos veces; hedged: distinta.
            assert_eq!(
                dsa.sign_deterministic(&sk, b"m", b"").unwrap(),
                dsa.sign_deterministic(&sk, b"m", b"").unwrap()
            );
            assert_ne!(dsa.sign(&sk, b"m", b"").unwrap(), dsa.sign(&sk, b"m", b"").unwrap());
        }
        assert!(ML_DSA_65.sign(&ML_DSA_65.keygen().1, b"m", &[0u8; 256]).is_err());
        assert_eq!(get("mldsa65"), Some(ML_DSA_65));
    }

    /// Vectores fijos: semilla 0..32, firma determinista
    /// de "hola" con contexto "ctx". SHA3-256 de pk, sk y firma.
    #[test]
    fn matches_fixed_vectors() {
        let seed: [u8; 32] = core::array::from_fn(|i| i as u8);
        let h = |b: &[u8]| crate::crypto::hex(&crate::sha3::sha3_256(b));
        for (dsa, [pk_h, sk_h, sig_h]) in [
            (
                ML_DSA_44,
                [
                    "373c7bf2cac5bd2a6c35933bab0fa1c951f22247e1333383fcb618822080373f",
                    "da0665a6d807669d06aeb7010507aa6bd4640641055462e38e37344a274f36a6",
                    "c6f4bd40941c26d19102f5948f5ded41630c3b937b37af176822281f85e09505",
                ],
            ),
            (
                ML_DSA_65,
                [
                    "1800725067e388d837d911fe4f66101cc1961b1bb755030dc574272cfb00013f",
                    "4ecfbd119980b1090a7feda39c225539ffa3ef3ff673b239b60189bfd4541170",
                    "1e4b5203fdab62646105d771c2e852d1525d381310232bbf5de190c448b8378e",
                ],
            ),
            (
                ML_DSA_87,
                [
                    "e6cf50a9c2fa5234f59949ff61f8161db4d629532127f4aefa8bb10811ecfb1e",
                    "db6218a2eeae53e567d25222055251eab0ba85d1c69aeb8a62253d2096fd96a2",
                    "b59bb43da1fca6ea073d94b45ff5939a2d8a63404a174bb88e5bdfb28e0ef308",
                ],
            ),
        ] {
            let (pk, sk) = dsa.keygen_from_seed(&seed);
            assert_eq!(h(&pk), pk_h, "{}", dsa.name);
            assert_eq!(h(&sk), sk_h, "{}", dsa.name);
            let sig = dsa.sign_deterministic(&sk, b"hola", b"ctx").unwrap();
            assert_eq!(h(&sig), sig_h, "{}", dsa.name);
        }
    }
}
