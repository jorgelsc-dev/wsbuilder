//! Enteros sin signo grandes y aritmetica modular de Montgomery, la base de
//! RSA y de las curvas P-256/P-384.
//!
//! Los numeros son limbs `u64` little-endian. La multiplicacion de
//! Montgomery (CIOS) escribe en un buffer del llamante y usa una pila fija:
//! ni reserva memoria ni ramifica segun los datos, y la resta final se elige
//! con mascaras. Soporta modulos de hasta 8192 bits.

use std::cmp::Ordering;

pub const MAX_LIMBS: usize = 128;

/// `a + b + carry` -> (resultado, acarreo).
#[inline(always)]
fn adc(a: u64, b: u64, carry: u64) -> (u64, u64) {
    let t = (a as u128) + (b as u128) + (carry as u128);
    (t as u64, (t >> 64) as u64)
}

/// `a - b - borrow` -> (resultado, prestamo 0/1).
#[inline(always)]
fn sbb(a: u64, b: u64, borrow: u64) -> (u64, u64) {
    let t = (a as u128).wrapping_sub(b as u128).wrapping_sub(borrow as u128);
    (t as u64, ((t >> 64) as u64) & 1)
}

/// `a + b*c + carry` -> (resultado, acarreo).
#[inline(always)]
fn mac(a: u64, b: u64, c: u64, carry: u64) -> (u64, u64) {
    let t = (a as u128) + (b as u128) * (c as u128) + (carry as u128);
    (t as u64, (t >> 64) as u64)
}

/// Big-endian -> limbs (rellena a `n` limbs; `n` 0 = lo justo).
pub fn from_be(bytes: &[u8], n: usize) -> Vec<u64> {
    let need = bytes.len().div_ceil(8).max(1);
    let mut out = vec![0u64; need.max(n)];
    for (i, b) in bytes.iter().rev().enumerate() {
        out[i / 8] |= (*b as u64) << ((i % 8) * 8);
    }
    out
}

/// Limbs -> big-endian de `len` bytes exactos (trunca los bytes altos).
pub fn to_be(limbs: &[u64], len: usize) -> Vec<u8> {
    let mut out = vec![0u8; len];
    for i in 0..len {
        let limb = i / 8;
        if limb < limbs.len() {
            out[len - 1 - i] = (limbs[limb] >> ((i % 8) * 8)) as u8;
        }
    }
    out
}

pub fn is_zero(a: &[u64]) -> bool {
    a.iter().fold(0u64, |acc, x| acc | x) == 0
}

/// Comparacion de magnitudes (longitudes distintas permitidas).
pub fn cmp(a: &[u64], b: &[u64]) -> Ordering {
    let n = a.len().max(b.len());
    for i in (0..n).rev() {
        let x = a.get(i).copied().unwrap_or(0);
        let y = b.get(i).copied().unwrap_or(0);
        match x.cmp(&y) {
            Ordering::Equal => {}
            other => return other,
        }
    }
    Ordering::Equal
}

pub fn bit_len(a: &[u64]) -> usize {
    for i in (0..a.len()).rev() {
        if a[i] != 0 {
            return i * 64 + 64 - a[i].leading_zeros() as usize;
        }
    }
    0
}

pub fn bit(a: &[u64], i: usize) -> bool {
    a.get(i / 64).is_some_and(|l| (l >> (i % 64)) & 1 == 1)
}

/// `a -= b` en sitio; devuelve el prestamo final.
pub fn sub_assign(a: &mut [u64], b: &[u64]) -> u64 {
    let mut borrow = 0;
    for (i, x) in a.iter_mut().enumerate() {
        let (v, br) = sbb(*x, b.get(i).copied().unwrap_or(0), borrow);
        *x = v;
        borrow = br;
    }
    borrow
}

/// `a += b` en sitio; devuelve el acarreo final.
pub fn add_assign(a: &mut [u64], b: &[u64]) -> u64 {
    let mut carry = 0;
    for (i, x) in a.iter_mut().enumerate() {
        let (v, c) = adc(*x, b.get(i).copied().unwrap_or(0), carry);
        *x = v;
        carry = c;
    }
    carry
}

/// Producto completo `a * b`.
pub fn mul(a: &[u64], b: &[u64]) -> Vec<u64> {
    let mut out = vec![0u64; a.len() + b.len()];
    for (i, &x) in a.iter().enumerate() {
        let mut carry = 0;
        for (j, &y) in b.iter().enumerate() {
            let (v, c) = mac(out[i + j], x, y, carry);
            out[i + j] = v;
            carry = c;
        }
        out[i + b.len()] = carry;
    }
    out
}

/// Elige `b` si `choice` es 1 y `a` si es 0, sin ramas.
#[inline(always)]
pub fn select(out: &mut [u64], a: &[u64], b: &[u64], choice: u64) {
    let mask = 0u64.wrapping_sub(choice & 1);
    for i in 0..out.len() {
        out[i] = (a[i] & !mask) | (b[i] & mask);
    }
}

/// Resto `a mod m` por desplazamiento y resta (lento: solo para preparar
/// constantes o claves, nunca en el camino caliente).
pub fn rem(a: &[u64], m: &[u64]) -> Vec<u64> {
    let n = m.len();
    let mut r = vec![0u64; n + 1];
    for i in (0..bit_len(a)).rev() {
        // r = 2r + bit
        let mut carry = bit(a, i) as u64;
        for limb in r.iter_mut() {
            let next = *limb >> 63;
            *limb = (*limb << 1) | carry;
            carry = next;
        }
        if cmp(&r, m) != Ordering::Less {
            sub_assign(&mut r, m);
        }
    }
    r.truncate(n);
    r
}

/// Modulo impar preparado para Montgomery con R = 2^(64 n).
#[derive(Clone, Debug)]
pub struct Modulus {
    pub m: Vec<u64>,
    m0inv: u64,
    /// R^2 mod m.
    pub r2: Vec<u64>,
    /// R mod m (el 1 en forma de Montgomery).
    pub one: Vec<u64>,
}

impl Modulus {
    /// `m` debe ser impar y mayor que 1.
    pub fn new(m: &[u64]) -> Modulus {
        let mut m = m.to_vec();
        while m.len() > 1 && *m.last().unwrap() == 0 {
            m.pop();
        }
        assert!(m[0] & 1 == 1, "Montgomery modulus must be odd");
        assert!(m.len() <= MAX_LIMBS, "modulus too large");
        let n = m.len();
        // -m^-1 mod 2^64 por Newton.
        let mut inv = 1u64;
        for _ in 0..6 {
            inv = inv.wrapping_mul(2u64.wrapping_sub(m[0].wrapping_mul(inv)));
        }
        let m0inv = inv.wrapping_neg();
        let mut r2_wide = vec![0u64; 2 * n + 1];
        r2_wide[2 * n] = 1;
        let r2 = rem(&r2_wide, &m);
        let mut r_wide = vec![0u64; n + 1];
        r_wide[n] = 1;
        let one = rem(&r_wide, &m);
        Modulus { m, m0inv, r2, one }
    }

    pub fn from_be(bytes: &[u8]) -> Modulus {
        Modulus::new(&from_be(bytes, 0))
    }

    pub fn limbs(&self) -> usize {
        self.m.len()
    }

    pub fn byte_len(&self) -> usize {
        bit_len(&self.m).div_ceil(8)
    }

    /// `out = a * b * R^-1 mod m` (CIOS). `a*b` debe ser menor que `m*R`.
    pub fn mont_mul(&self, out: &mut [u64], a: &[u64], b: &[u64]) {
        let n = self.m.len();
        let mut t = [0u64; MAX_LIMBS + 2];
        for &bi in &b[..n] {
            let mut c = 0;
            for j in 0..n {
                let (v, cc) = mac(t[j], a[j], bi, c);
                t[j] = v;
                c = cc;
            }
            let (v, cc) = adc(t[n], c, 0);
            t[n] = v;
            t[n + 1] = cc;
            let mq = t[0].wrapping_mul(self.m0inv);
            let (_, mut c) = mac(t[0], mq, self.m[0], 0);
            for j in 1..n {
                let (v, cc) = mac(t[j], mq, self.m[j], c);
                t[j - 1] = v;
                c = cc;
            }
            let (v, cc) = adc(t[n], c, 0);
            t[n - 1] = v;
            t[n] = t[n + 1] + cc;
        }
        // Resta condicional sin ramas.
        let mut d = [0u64; MAX_LIMBS];
        let mut borrow = 0;
        for j in 0..n {
            let (v, br) = sbb(t[j], self.m[j], borrow);
            d[j] = v;
            borrow = br;
        }
        let (_, br) = sbb(t[n], 0, borrow);
        // br == 1 -> t < m -> se queda t.
        select(&mut out[..n], &d[..n], &t[..n], br);
    }

    pub fn mul(&self, a: &[u64], b: &[u64]) -> Vec<u64> {
        let mut out = vec![0u64; self.m.len()];
        self.mont_mul(&mut out, a, b);
        out
    }

    /// Entra en el dominio de Montgomery (`a` < m).
    pub fn to_mont(&self, a: &[u64]) -> Vec<u64> {
        let mut x = a.to_vec();
        x.resize(self.m.len(), 0);
        self.mul(&x, &self.r2)
    }

    pub fn from_mont(&self, a: &[u64]) -> Vec<u64> {
        let mut one = vec![0u64; self.m.len()];
        one[0] = 1;
        self.mul(a, &one)
    }

    /// `a mod m` para `a` de hasta 2n limbs (Montgomery dos veces).
    pub fn reduce_wide(&self, a: &[u64]) -> Vec<u64> {
        let n = self.m.len();
        let mut lo = vec![0u64; n];
        let mut hi = vec![0u64; n];
        for (i, &v) in a.iter().enumerate().take(2 * n) {
            if i < n {
                lo[i] = v;
            } else {
                hi[i - n] = v;
            }
        }
        // lo, hi < R: lo*R2*R^-1 = lo*R; luego R^-1 otra vez -> lo mod m.
        let lo_m = self.from_mont(&self.mul(&lo, &self.r2));
        let hi_r = self.mul(&hi, &self.r2); // hi*R mod m
        self.add(&lo_m, &hi_r)
    }

    /// `(a + b) mod m` con `a, b < m`.
    pub fn add(&self, a: &[u64], b: &[u64]) -> Vec<u64> {
        let mut out = vec![0u64; self.m.len()];
        self.add_into(&mut out, a, b);
        out
    }

    pub fn add_into(&self, out: &mut [u64], a: &[u64], b: &[u64]) {
        let n = self.m.len();
        let mut s = [0u64; MAX_LIMBS];
        let mut carry = 0;
        for j in 0..n {
            let (v, c) = adc(a[j], b[j], carry);
            s[j] = v;
            carry = c;
        }
        let mut d = [0u64; MAX_LIMBS];
        let mut borrow = 0;
        for j in 0..n {
            let (v, br) = sbb(s[j], self.m[j], borrow);
            d[j] = v;
            borrow = br;
        }
        let (_, br) = sbb(carry, 0, borrow);
        select(&mut out[..n], &d[..n], &s[..n], br);
    }

    pub fn sub(&self, a: &[u64], b: &[u64]) -> Vec<u64> {
        let mut out = vec![0u64; self.m.len()];
        self.sub_into(&mut out, a, b);
        out
    }

    pub fn sub_into(&self, out: &mut [u64], a: &[u64], b: &[u64]) {
        let n = self.m.len();
        let mut d = [0u64; MAX_LIMBS];
        let mut borrow = 0;
        for j in 0..n {
            let (v, br) = sbb(a[j], b[j], borrow);
            d[j] = v;
            borrow = br;
        }
        // Si hubo prestamo se suma m.
        let mask = 0u64.wrapping_sub(borrow);
        let mut carry = 0;
        for j in 0..n {
            let (v, c) = adc(d[j], self.m[j] & mask, carry);
            out[j] = v;
            carry = c;
        }
    }

    /// `base^exp mod m` con `base` normal (no Montgomery) y exponente en
    /// big-endian. Ventana fija de 4 bits y lectura de la tabla completa en
    /// cada paso: el patron de accesos no depende del exponente.
    pub fn pow(&self, base: &[u64], exp: &[u8]) -> Vec<u64> {
        let n = self.m.len();
        let mut b = base.to_vec();
        if cmp(&b, &self.m) != Ordering::Less {
            b = rem(&b, &self.m);
        }
        b.resize(n, 0);
        let bm = self.to_mont(&b);
        let mut table = vec![self.one.clone(), bm.clone()];
        for i in 2..16 {
            let next = self.mul(&table[i - 1], &bm);
            table.push(next);
        }
        let mut acc = self.one.clone();
        let mut tmp = vec![0u64; n];
        let mut entry = vec![0u64; n];
        for byte in exp {
            for nibble in [byte >> 4, byte & 15] {
                for _ in 0..4 {
                    self.mont_mul(&mut tmp, &acc, &acc);
                    acc.copy_from_slice(&tmp);
                }
                for (i, t) in table.iter().enumerate() {
                    let hit = ((i as u8) == nibble) as u64;
                    let cur = entry.clone();
                    select(&mut entry, &cur, t, hit);
                }
                self.mont_mul(&mut tmp, &acc, &entry);
                acc.copy_from_slice(&tmp);
            }
        }
        self.from_mont(&acc)
    }

    /// Inverso modular de `a` para `m` primo (Fermat: a^(m-2)).
    pub fn inv_prime(&self, a: &[u64]) -> Vec<u64> {
        let mut e = self.m.clone();
        sub_assign(&mut e, &[2]);
        self.pow(a, &to_be(&e, self.m.len() * 8))
    }
}

/// Inverso modular general (Euclides extendido) para claves RSA; no es de
/// tiempo constante, solo se usa al generar o cargar claves.
pub fn mod_inverse(a: &[u64], m: &[u64]) -> Option<Vec<u64>> {
    // Trabaja con i128 en coeficientes? No: con numeros grandes y signo aparte.
    let n = m.len() + 1;
    let norm = |x: &[u64]| {
        let mut v = x.to_vec();
        v.resize(n, 0);
        v
    };
    let (mut r0, mut r1) = (norm(m), norm(&rem(a, m)));
    // t0 = 0, t1 = 1 con signos.
    let (mut t0, mut t1) = ((vec![0u64; n], false), (norm(&[1]), false));
    while !is_zero(&r1) {
        let (q, r) = divmod(&r0, &r1);
        // t2 = t0 - q*t1
        let qt1 = mul(&q, &t1.0);
        let qt1 = norm(&qt1[..n.min(qt1.len())]);
        let t2 = signed_sub(&t0, &(qt1, t1.1));
        r0 = r1;
        r1 = norm(&r);
        t0 = t1;
        t1 = t2;
    }
    if cmp(&r0, &[1]) != Ordering::Equal {
        return None;
    }
    let mut v = t0.0;
    if t0.1 {
        let mut mm = norm(m);
        sub_assign(&mut mm, &v);
        v = mm;
    }
    v.truncate(m.len());
    Some(rem(&v, m))
}

fn signed_sub(a: &(Vec<u64>, bool), b: &(Vec<u64>, bool)) -> (Vec<u64>, bool) {
    // a - b con magnitud y signo.
    let (am, an) = (a.0.clone(), a.1);
    let (bm, bn) = (b.0.clone(), !b.1);
    if an == bn {
        let mut s = am;
        add_assign(&mut s, &bm);
        (s, an)
    } else if cmp(&am, &bm) != Ordering::Less {
        let mut d = am;
        sub_assign(&mut d, &bm);
        (d, an)
    } else {
        let mut d = bm;
        sub_assign(&mut d, &am);
        (d, bn)
    }
}

/// Division larga bit a bit: (cociente, resto).
pub fn divmod(a: &[u64], b: &[u64]) -> (Vec<u64>, Vec<u64>) {
    let mut q = vec![0u64; a.len()];
    let mut r = vec![0u64; b.len() + 1];
    for i in (0..bit_len(a)).rev() {
        let mut carry = bit(a, i) as u64;
        for limb in r.iter_mut() {
            let next = *limb >> 63;
            *limb = (*limb << 1) | carry;
            carry = next;
        }
        if cmp(&r, b) != Ordering::Less {
            sub_assign(&mut r, b);
            q[i / 64] |= 1 << (i % 64);
        }
    }
    (q, r)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn montgomery_matches_naive() {
        let m = from_be(
            &[
                0xff, 0xff, 0xff, 0xff, 0x00, 0x00, 0x00, 0x01, 0x13, 0x37, 0xab, 0xcd, 0xef, 0x01,
            ],
            0,
        );
        let md = Modulus::new(&m);
        let a = rem(
            &from_be(&[0x12, 0x34, 0x56, 0x78, 0x9a, 0xbc, 0xde, 0xf0, 0x11, 0x22, 0x33], 0),
            &m,
        );
        let b = rem(&from_be(&[0xfe, 0xdc, 0xba, 0x98, 0x76, 0x54, 0x32, 0x10, 0x99], 0), &m);
        let prod = md.from_mont(&md.mul(&md.to_mont(&a), &md.to_mont(&b)));
        assert_eq!(prod, rem(&mul(&a, &b), &m));
        // a^5 por pow y por multiplicaciones.
        let p5 = md.pow(&a, &[5]);
        let mut naive = a.clone();
        for _ in 0..4 {
            naive = rem(&mul(&naive, &a), &m);
        }
        assert_eq!(p5, naive);
        // Fermat con un primo conocido (2^61 - 1).
        let p = Modulus::new(&[(1u64 << 61) - 1]);
        let inv = p.inv_prime(&[12345]);
        assert_eq!(rem(&mul(&inv, &[12345]), &p.m), vec![1]);
        assert_eq!(mod_inverse(&[12345], &[(1u64 << 61) - 1]), Some(inv));
        assert_eq!(mod_inverse(&[6], &[9]), None);
        // reduce_wide coincide con rem.
        let wide = from_be(&[0xab; 27], 0);
        assert_eq!(md.reduce_wide(&wide), rem(&wide, &m));
        assert_eq!(
            md.add(&a, &b),
            rem(
                &{
                    let mut s = a.clone();
                    s.push(0);
                    add_assign(&mut s, &b);
                    s
                },
                &m
            )
        );
        let d = md.sub(&b, &a);
        assert_eq!(md.add(&d, &a), b);
    }
}
