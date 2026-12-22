//! RSA (RFC 8017): verificacion PKCS#1 v1.5 y PSS (las cadenas de la web
//! publica siguen firmadas mayoritariamente con RSA), firma PSS/PKCS#1 con
//! CRT y generacion de claves con Miller-Rabin.

use crate::bignum::{self, Modulus};
use crate::hash::{HashAlg, Hasher};

/// Prefijos DER de `DigestInfo` (RFC 8017 9.2, nota 1).
fn digest_info_prefix(hash: HashAlg) -> &'static [u8] {
    match hash {
        HashAlg::Sha256 => &[
            0x30, 0x31, 0x30, 0x0d, 0x06, 0x09, 0x60, 0x86, 0x48, 0x01, 0x65, 0x03, 0x04, 0x02, 0x01, 0x05, 0x00, 0x04,
            0x20,
        ],
        HashAlg::Sha384 => &[
            0x30, 0x41, 0x30, 0x0d, 0x06, 0x09, 0x60, 0x86, 0x48, 0x01, 0x65, 0x03, 0x04, 0x02, 0x02, 0x05, 0x00, 0x04,
            0x30,
        ],
        HashAlg::Sha512 => &[
            0x30, 0x51, 0x30, 0x0d, 0x06, 0x09, 0x60, 0x86, 0x48, 0x01, 0x65, 0x03, 0x04, 0x02, 0x03, 0x05, 0x00, 0x04,
            0x40,
        ],
    }
}

fn mgf1(hash: HashAlg, seed: &[u8], len: usize) -> Vec<u8> {
    let mut out = Vec::with_capacity(len + hash.output_len());
    let mut counter = 0u32;
    while out.len() < len {
        let mut h: Hasher = hash.hasher();
        h.update(seed);
        h.update(&counter.to_be_bytes());
        out.extend(h.finalize());
        counter += 1;
    }
    out.truncate(len);
    out
}

#[derive(Clone, Debug)]
pub struct RsaPublicKey {
    n: Modulus,
    e_bytes: Vec<u8>,
}

impl RsaPublicKey {
    /// Modulo y exponente en big-endian (como en `RSAPublicKey` DER).
    pub fn new(n: &[u8], e: &[u8]) -> Option<RsaPublicKey> {
        let n = strip(n);
        let e = strip(e);
        if n.len() < 128 || n.len() > 1024 || n[n.len() - 1] & 1 == 0 || e.is_empty() || e.len() > 8 {
            return None; // menos de 1024 bits no se acepta
        }
        Some(RsaPublicKey {
            n: Modulus::from_be(n),
            e_bytes: e.to_vec(),
        })
    }

    pub fn modulus_bytes(&self) -> Vec<u8> {
        bignum::to_be(&self.n.m, self.n.byte_len())
    }

    pub fn exponent_bytes(&self) -> Vec<u8> {
        self.e_bytes.clone()
    }

    pub fn bits(&self) -> usize {
        bignum::bit_len(&self.n.m)
    }

    fn size(&self) -> usize {
        self.n.byte_len()
    }

    /// s^e mod n como bytes de longitud k.
    fn encrypt_raw(&self, sig: &[u8]) -> Option<Vec<u8>> {
        if sig.len() != self.size() {
            return None;
        }
        let s = bignum::from_be(sig, self.n.limbs());
        if bignum::cmp(&s, &self.n.m) != std::cmp::Ordering::Less {
            return None;
        }
        let m = self.n.pow(&s, &self.e_bytes);
        Some(bignum::to_be(&m, self.size()))
    }

    pub fn verify_pkcs1v15(&self, hash: HashAlg, digest: &[u8], sig: &[u8]) -> bool {
        let Some(em) = self.encrypt_raw(sig) else { return false };
        let expected = pkcs1v15_encode(hash, digest, self.size());
        expected.is_some_and(|x| crate::crypto::constant_time_eq(&x, &em))
    }

    /// EMSA-PSS con MGF1 del mismo hash y sal de la longitud del hash
    /// (lo que exige TLS 1.3 para `rsa_pss_rsae_*`).
    pub fn verify_pss(&self, hash: HashAlg, digest: &[u8], sig: &[u8]) -> bool {
        self.verify_pss_salt(hash, digest, sig, Some(hash.output_len()))
    }

    /// Como [`verify_pss`](Self::verify_pss) con sal fija o (`None`) cualquiera.
    pub fn verify_pss_salt(&self, hash: HashAlg, digest: &[u8], sig: &[u8], salt_len: Option<usize>) -> bool {
        let Some(em_full) = self.encrypt_raw(sig) else {
            return false;
        };
        let em_bits = self.bits() - 1;
        let em_len = em_bits.div_ceil(8);
        let em = &em_full[em_full.len() - em_len..];
        if em_full.len() > em_len && em_full[0] != 0 {
            return false;
        }
        let hlen = hash.output_len();
        if digest.len() != hlen || em_len < hlen + 2 || em[em_len - 1] != 0xbc {
            return false;
        }
        let (masked_db, h) = em[..em_len - 1].split_at(em_len - hlen - 1);
        let top_bits = 8 * em_len - em_bits;
        if top_bits > 0 && masked_db[0] >> (8 - top_bits) != 0 {
            return false;
        }
        let mut db: Vec<u8> = masked_db
            .iter()
            .zip(mgf1(hash, h, masked_db.len()))
            .map(|(a, b)| a ^ b)
            .collect();
        if top_bits > 0 {
            db[0] &= 0xff >> top_bits;
        }
        let Some(one) = db.iter().position(|b| *b != 0) else {
            return false;
        };
        if db[one] != 1 {
            return false;
        }
        let salt = &db[one + 1..];
        if salt_len.is_some_and(|n| n != salt.len()) {
            return false;
        }
        let mut m = hash.hasher();
        m.update(&[0u8; 8]);
        m.update(digest);
        m.update(salt);
        crate::crypto::constant_time_eq(&m.finalize(), h)
    }
}

fn strip(v: &[u8]) -> &[u8] {
    let first = v.iter().position(|b| *b != 0).unwrap_or(v.len());
    &v[first..]
}

fn pkcs1v15_encode(hash: HashAlg, digest: &[u8], k: usize) -> Option<Vec<u8>> {
    let prefix = digest_info_prefix(hash);
    let t_len = prefix.len() + digest.len();
    if digest.len() != hash.output_len() || k < t_len + 11 {
        return None;
    }
    let mut em = vec![0x00, 0x01];
    em.resize(k - t_len - 1, 0xff);
    em.push(0);
    em.extend_from_slice(prefix);
    em.extend_from_slice(digest);
    Some(em)
}

/// Clave privada RSA con los parametros CRT.
#[derive(Clone)]
pub struct RsaPrivateKey {
    public: RsaPublicKey,
    d: Vec<u8>,
    p: Modulus,
    q: Modulus,
    dp: Vec<u8>,
    dq: Vec<u8>,
    qinv: Vec<u64>,
}

impl std::fmt::Debug for RsaPrivateKey {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "RsaPrivateKey({} bits, ..)", self.public.bits())
    }
}

/// Componentes de `RSAPrivateKey` (PKCS#1) en big-endian.
pub struct RsaComponents<'a> {
    pub n: &'a [u8],
    pub e: &'a [u8],
    pub d: &'a [u8],
    pub p: &'a [u8],
    pub q: &'a [u8],
}

impl RsaPrivateKey {
    pub fn from_components(c: &RsaComponents) -> Option<RsaPrivateKey> {
        let public = RsaPublicKey::new(c.n, c.e)?;
        let p_limbs = bignum::from_be(strip(c.p), 0);
        let q_limbs = bignum::from_be(strip(c.q), 0);
        if bignum::cmp(&bignum::mul(&p_limbs, &q_limbs), &public.n.m) != std::cmp::Ordering::Equal {
            return None;
        }
        let d = bignum::from_be(strip(c.d), 0);
        let one = [1u64];
        let mut pm1 = p_limbs.clone();
        bignum::sub_assign(&mut pm1, &one);
        let mut qm1 = q_limbs.clone();
        bignum::sub_assign(&mut qm1, &one);
        let dp = bignum::rem(&d, &pm1);
        let dq = bignum::rem(&d, &qm1);
        let qinv = bignum::mod_inverse(&q_limbs, &p_limbs)?;
        let p = Modulus::new(&p_limbs);
        let q = Modulus::new(&q_limbs);
        let key = RsaPrivateKey {
            dp: bignum::to_be(&dp, p.limbs() * 8),
            dq: bignum::to_be(&dq, q.limbs() * 8),
            d: strip(c.d).to_vec(),
            qinv,
            p,
            q,
            public,
        };
        // Comprobacion: firmar y verificar un valor fijo.
        let probe = vec![2u8; key.public.size() - 1];
        let mut padded = vec![0u8];
        padded.extend(probe);
        let s = key.decrypt_raw(&padded);
        (key.public.encrypt_raw(&s)? == padded).then_some(key)
    }

    /// Genera una clave de `bits` (2048, 3072 o 4096) con e = 65537.
    pub fn generate(bits: usize) -> RsaPrivateKey {
        assert!(bits >= 1024 && bits % 16 == 0, "unsupported RSA size");
        let e = [0x01, 0x00, 0x01];
        loop {
            let p = random_prime(bits / 2);
            let q = random_prime(bits / 2);
            if p == q {
                continue;
            }
            let (p, q) = if bignum::cmp(&p, &q) == std::cmp::Ordering::Greater {
                (p, q)
            } else {
                (q, p)
            };
            let n = bignum::mul(&p, &q);
            if bignum::bit_len(&n) != bits {
                continue;
            }
            let one = [1u64];
            let mut pm1 = p.clone();
            bignum::sub_assign(&mut pm1, &one);
            let mut qm1 = q.clone();
            bignum::sub_assign(&mut qm1, &one);
            let phi = bignum::mul(&pm1, &qm1);
            let Some(d) = bignum::mod_inverse(&bignum::from_be(&e, 0), &phi) else {
                continue;
            };
            let nb = bignum::to_be(&n, bits / 8);
            let db = bignum::to_be(&d, bits / 8);
            let pb = bignum::to_be(&p, bits / 16);
            let qb = bignum::to_be(&q, bits / 16);
            if let Some(k) = RsaPrivateKey::from_components(&RsaComponents {
                n: &nb,
                e: &e,
                d: &db,
                p: &pb,
                q: &qb,
            }) {
                return k;
            }
        }
    }

    pub fn public_key(&self) -> &RsaPublicKey {
        &self.public
    }

    /// (n, e, d, p, q, dp, dq, qinv) en big-endian, para serializar PKCS#1.
    pub fn components(&self) -> [Vec<u8>; 8] {
        let pb = bignum::to_be(&self.p.m, self.p.byte_len());
        let qb = bignum::to_be(&self.q.m, self.q.byte_len());
        [
            self.public.modulus_bytes(),
            self.public.exponent_bytes(),
            self.d.clone(),
            pb,
            qb,
            strip(&self.dp).to_vec(),
            strip(&self.dq).to_vec(),
            strip(&bignum::to_be(&self.qinv, self.p.byte_len())).to_vec(),
        ]
    }

    /// m^d mod n por CRT (Garner).
    fn decrypt_raw(&self, m: &[u8]) -> Vec<u8> {
        let c = bignum::from_be(m, 0);
        let m1 = self.p.pow(&c, &self.dp);
        let m2 = self.q.pow(&c, &self.dq);
        // h = qinv (m1 - m2) mod p
        let m2p = bignum::rem(&m2, &self.p.m);
        let diff = self.p.sub(&m1, &pad(&m2p, self.p.limbs()));
        let h = self.p.from_mont(&self.p.mul(
            &self.p.to_mont(&diff),
            &self.p.to_mont(&pad(&self.qinv, self.p.limbs())),
        ));
        let mut out = bignum::mul(&h, &self.q.m);
        out.push(0);
        bignum::add_assign(&mut out, &m2);
        bignum::to_be(&out, self.public.size())
    }

    pub fn sign_pkcs1v15(&self, hash: HashAlg, digest: &[u8]) -> Option<Vec<u8>> {
        let em = pkcs1v15_encode(hash, digest, self.public.size())?;
        Some(self.decrypt_raw(&em))
    }

    /// RSASSA-PSS con sal aleatoria de la longitud del hash.
    pub fn sign_pss(&self, hash: HashAlg, digest: &[u8]) -> Option<Vec<u8>> {
        let hlen = hash.output_len();
        let em_bits = self.public.bits() - 1;
        let em_len = em_bits.div_ceil(8);
        if digest.len() != hlen || em_len < 2 * hlen + 2 {
            return None;
        }
        let mut salt = vec![0u8; hlen];
        crate::crypto::random_bytes(&mut salt);
        let mut m = hash.hasher();
        m.update(&[0u8; 8]);
        m.update(digest);
        m.update(&salt);
        let h = m.finalize();
        let mut db = vec![0u8; em_len - hlen - hlen - 2];
        db.push(1);
        db.extend_from_slice(&salt);
        let mask = mgf1(hash, &h, db.len());
        for (a, b) in db.iter_mut().zip(mask) {
            *a ^= b;
        }
        let top_bits = 8 * em_len - em_bits;
        if top_bits > 0 {
            db[0] &= 0xff >> top_bits;
        }
        let mut em = db;
        em.extend_from_slice(&h);
        em.push(0xbc);
        let mut full = vec![0u8; self.public.size() - em_len];
        full.extend(em);
        Some(self.decrypt_raw(&full))
    }
}

fn pad(v: &[u64], n: usize) -> Vec<u64> {
    let mut x = v.to_vec();
    x.resize(n.max(x.len()), 0);
    x.truncate(n);
    x
}

const SMALL_PRIMES: [u64; 53] = [
    3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41, 43, 47, 53, 59, 61, 67, 71, 73, 79, 83, 89, 97, 101, 103, 107, 109,
    113, 127, 131, 137, 139, 149, 151, 157, 163, 167, 173, 179, 181, 191, 193, 197, 199, 211, 223, 227, 229, 233, 239,
    241, 251,
];

fn small_rem(a: &[u64], d: u64) -> u64 {
    let mut r = 0u128;
    for limb in a.iter().rev() {
        r = ((r << 64) | (*limb as u128)) % (d as u128);
    }
    r as u64
}

/// Miller-Rabin con bases aleatorias.
pub fn is_probable_prime(n: &[u64], rounds: usize) -> bool {
    if bignum::bit_len(n) < 2 || n[0] & 1 == 0 {
        return false;
    }
    for p in SMALL_PRIMES {
        if small_rem(n, p) == 0 {
            return bignum::cmp(n, &[p]) == std::cmp::Ordering::Equal;
        }
    }
    let m = Modulus::new(n);
    let mut nm1 = n.to_vec();
    bignum::sub_assign(&mut nm1, &[1]);
    let mut s = 0;
    while !bignum::bit(&nm1, s) {
        s += 1;
    }
    // d = (n-1) >> s
    let bits = bignum::bit_len(&nm1);
    let mut d = vec![0u64; nm1.len()];
    for i in s..bits {
        if bignum::bit(&nm1, i) {
            d[(i - s) / 64] |= 1 << ((i - s) % 64);
        }
    }
    let d_bytes = bignum::to_be(&d, d.len() * 8);
    let one = pad(&[1], n.len());
    let len = bignum::bit_len(n).div_ceil(8);
    'witness: for _ in 0..rounds {
        let mut raw = vec![0u8; len];
        crate::crypto::random_bytes(&mut raw);
        let mut a = bignum::rem(&bignum::from_be(&raw, 0), n);
        if bignum::cmp(&a, &[2]) == std::cmp::Ordering::Less {
            a = pad(&[2], n.len());
        }
        let mut x = pad(&m.pow(&a, &d_bytes), n.len());
        if x == one || x == pad(&nm1, n.len()) {
            continue;
        }
        let xm = m.to_mont(&x);
        let mut cur = xm;
        for _ in 1..s {
            cur = m.mul(&cur, &cur);
            x = m.from_mont(&cur);
            if x == pad(&nm1, n.len()) {
                continue 'witness;
            }
        }
        return false;
    }
    true
}

fn random_prime(bits: usize) -> Vec<u64> {
    loop {
        let mut raw = vec![0u8; bits / 8];
        crate::crypto::random_bytes(&mut raw);
        raw[0] |= 0xc0; // dos bits altos: n tiene exactamente 2*bits
        let last = raw.len() - 1;
        raw[last] |= 1;
        let cand = bignum::from_be(&raw, 0);
        if is_probable_prime(&cand, 24) {
            return cand;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn generate_sign_verify() {
        let key = RsaPrivateKey::generate(1024);
        let public = key.public_key();
        assert_eq!(public.bits(), 1024);
        for hash in [HashAlg::Sha256, HashAlg::Sha384] {
            let digest = hash.digest(b"mensaje");
            let s = key.sign_pkcs1v15(hash, &digest).unwrap();
            assert!(public.verify_pkcs1v15(hash, &digest, &s));
            assert!(!public.verify_pkcs1v15(hash, &hash.digest(b"otro"), &s));
            let p = key.sign_pss(hash, &digest).unwrap();
            assert!(public.verify_pss(hash, &digest, &p));
            assert!(public.verify_pss_salt(hash, &digest, &p, None));
            assert!(!public.verify_pkcs1v15(hash, &digest, &p));
        }
        let [n, e, d, p, q, ..] = key.components();
        let again = RsaPrivateKey::from_components(&RsaComponents {
            n: &n,
            e: &e,
            d: &d,
            p: &p,
            q: &q,
        })
        .unwrap();
        let digest = HashAlg::Sha256.digest(b"x");
        assert_eq!(
            again.sign_pkcs1v15(HashAlg::Sha256, &digest),
            key.sign_pkcs1v15(HashAlg::Sha256, &digest)
        );
        assert!(is_probable_prime(&[(1u64 << 61) - 1], 10));
        assert!(!is_probable_prime(&[561], 10)); // Carmichael
    }
}
