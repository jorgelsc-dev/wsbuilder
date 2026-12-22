//! Curvas elipticas: NIST P-256/P-384 (ECDSA y ECDH), X25519 (RFC 7748) y
//! Ed25519 (RFC 8032).
//!
//! - P-256/P-384 usan las formulas completas de Renes, Costello y Batina
//!   (2015) en coordenadas proyectivas: la misma secuencia de operaciones
//!   para cualquier par de puntos, incluido el infinito y P + P.
//! - Las multiplicaciones escalares secretas recorren todos los bits con
//!   seleccion por mascara (double-and-add-always / escalera de Montgomery).
//! - ECDSA genera el nonce de forma determinista (RFC 6979): una mala
//!   fuente aleatoria no puede filtrar la clave.

use crate::bignum::{self, Modulus};
use crate::hash::{HashAlg, Hmac, Sha512};

// ------------------------------------------------------------- P-256/P-384

type Fe = [u64; 6];

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Curve {
    P256,
    P384,
}

struct CurveParams {
    field: Modulus,
    order: Modulus,
    /// Aritmetica rapida (tamano fijo) del cuerpo y del orden.
    fx: Fx,
    ox: Fx,
    n: usize,
    bytes: usize,
    /// b en forma de Montgomery.
    b: Fe,
    /// Generador en proyectivas (Montgomery).
    g: Point,
    /// Tabla del generador para multiplicacion de base fija: la fila `i`
    /// guarda `j * 16^i * G` para `j` en 0..16.
    g_table: Vec<[Point; 16]>,
}

// ------------------------------------------------------------- aritmetica fija

#[inline(always)]
fn adc(a: u64, b: u64, carry: u64) -> (u64, u64) {
    let t = (a as u128) + (b as u128) + (carry as u128);
    (t as u64, (t >> 64) as u64)
}

#[inline(always)]
fn sbb(a: u64, b: u64, borrow: u64) -> (u64, u64) {
    let t = (a as u128).wrapping_sub(b as u128).wrapping_sub(borrow as u128);
    (t as u64, ((t >> 64) as u64) & 1)
}

#[inline(always)]
fn mac(a: u64, b: u64, c: u64, carry: u64) -> (u64, u64) {
    let t = (a as u128) + (b as u128) * (c as u128) + (carry as u128);
    (t as u64, (t >> 64) as u64)
}

/// Montgomery CIOS con `N` conocido en compilacion: bucles desenrollados y
/// sin memoria dinamica (la version generica de `bignum` es ~8x mas lenta).
#[inline(always)]
fn mont_mul_n<const N: usize>(m: &[u64; N], m0inv: u64, a: &[u64; N], b: &[u64; N]) -> [u64; N] {
    let mut t = [0u64; N];
    let mut hi = 0u64;
    for &bi in b.iter() {
        let mut c = 0;
        for j in 0..N {
            let (v, cc) = mac(t[j], a[j], bi, c);
            t[j] = v;
            c = cc;
        }
        let (v, top) = adc(hi, c, 0);
        hi = v;
        let mq = t[0].wrapping_mul(m0inv);
        let (_, mut c) = mac(t[0], mq, m[0], 0);
        for j in 1..N {
            let (v, cc) = mac(t[j], mq, m[j], c);
            t[j - 1] = v;
            c = cc;
        }
        let (v, cc) = adc(hi, c, 0);
        t[N - 1] = v;
        hi = top + cc;
    }
    reduce_once(m, &t, hi)
}

/// `t - m` si `hi:t >= m`, sin ramas.
#[inline(always)]
fn reduce_once<const N: usize>(m: &[u64; N], t: &[u64; N], hi: u64) -> [u64; N] {
    let mut d = [0u64; N];
    let mut borrow = 0;
    for j in 0..N {
        let (v, br) = sbb(t[j], m[j], borrow);
        d[j] = v;
        borrow = br;
    }
    let (_, br) = sbb(hi, 0, borrow);
    let keep = 0u64.wrapping_sub(br);
    for j in 0..N {
        d[j] = (t[j] & keep) | (d[j] & !keep);
    }
    d
}

#[inline(always)]
fn add_mod_n<const N: usize>(m: &[u64; N], a: &[u64; N], b: &[u64; N]) -> [u64; N] {
    let mut s = [0u64; N];
    let mut carry = 0;
    for j in 0..N {
        let (v, c) = adc(a[j], b[j], carry);
        s[j] = v;
        carry = c;
    }
    reduce_once(m, &s, carry)
}

#[inline(always)]
fn sub_mod_n<const N: usize>(m: &[u64; N], a: &[u64; N], b: &[u64; N]) -> [u64; N] {
    let mut d = [0u64; N];
    let mut borrow = 0;
    for j in 0..N {
        let (v, br) = sbb(a[j], b[j], borrow);
        d[j] = v;
        borrow = br;
    }
    let mask = 0u64.wrapping_sub(borrow);
    let mut carry = 0;
    for j in 0..N {
        let (v, c) = adc(d[j], m[j] & mask, carry);
        d[j] = v;
        carry = c;
    }
    d
}

#[inline(always)]
fn head<const N: usize>(a: &Fe) -> &[u64; N] {
    a[..N].try_into().expect("N <= 6")
}

#[inline(always)]
fn widen<const N: usize>(a: [u64; N]) -> Fe {
    let mut o = [0u64; 6];
    o[..N].copy_from_slice(&a);
    o
}

/// Modulo de 4 o 6 limbs en forma de Montgomery (cuerpo u orden de la curva).
struct Fx {
    m: Fe,
    m0inv: u64,
    n: usize,
    r2: Fe,
    one: Fe,
    /// m - 2 (exponente de Fermat), en limbs.
    m_minus_2: Fe,
}

impl Fx {
    fn new(modulus: &Modulus) -> Fx {
        let m = fe(&modulus.m);
        // -m^-1 mod 2^64 por Newton.
        let mut inv = 1u64;
        for _ in 0..6 {
            inv = inv.wrapping_mul(2u64.wrapping_sub(m[0].wrapping_mul(inv)));
        }
        let mut m_minus_2 = m;
        let (v, mut borrow) = sbb(m_minus_2[0], 2, 0);
        m_minus_2[0] = v;
        for limb in m_minus_2.iter_mut().skip(1) {
            let (v, br) = sbb(*limb, 0, borrow);
            *limb = v;
            borrow = br;
        }
        Fx {
            m,
            m0inv: inv.wrapping_neg(),
            n: modulus.m.len(),
            r2: fe(&modulus.r2),
            one: fe(&modulus.one),
            m_minus_2,
        }
    }

    #[inline(always)]
    fn mul(&self, a: &Fe, b: &Fe) -> Fe {
        if self.n == 4 {
            widen(mont_mul_n::<4>(head(&self.m), self.m0inv, head(a), head(b)))
        } else {
            mont_mul_n::<6>(&self.m, self.m0inv, a, b)
        }
    }

    #[inline(always)]
    fn add(&self, a: &Fe, b: &Fe) -> Fe {
        if self.n == 4 {
            widen(add_mod_n::<4>(head(&self.m), head(a), head(b)))
        } else {
            add_mod_n::<6>(&self.m, a, b)
        }
    }

    #[inline(always)]
    fn sub(&self, a: &Fe, b: &Fe) -> Fe {
        if self.n == 4 {
            widen(sub_mod_n::<4>(head(&self.m), head(a), head(b)))
        } else {
            sub_mod_n::<6>(&self.m, a, b)
        }
    }

    /// `a` (< m, forma normal) a Montgomery.
    fn to_mont(&self, a: &[u64]) -> Fe {
        self.mul(&fe(a), &self.r2)
    }

    /// Sale de Montgomery a forma normal.
    fn normal(&self, a: &Fe) -> Vec<u64> {
        let mut unit = [0u64; 6];
        unit[0] = 1;
        self.mul(a, &unit)[..self.n].to_vec()
    }

    /// Inverso en Montgomery por Fermat (`a^(m-2)`); el exponente es
    /// publico, asi que la secuencia de operaciones no depende de `a`.
    fn inv(&self, a: &Fe) -> Fe {
        let mut acc = self.one;
        for i in (0..self.n * 64).rev() {
            acc = self.mul(&acc, &acc);
            if (self.m_minus_2[i / 64] >> (i % 64)) & 1 == 1 {
                acc = self.mul(&acc, a);
            }
        }
        acc
    }
}

/// 1 si `a == b` (ambos < 16), 0 si no, sin ramas.
#[inline(always)]
fn ct_eq_small(a: u64, b: u64) -> u64 {
    ((a ^ b).wrapping_sub(1) >> 63) & 1
}

/// Nibble `i` (4 bits) del escalar en limbs little-endian.
#[inline(always)]
fn nibble(k: &[u64], i: usize) -> u64 {
    k.get(i / 16).map(|l| (l >> ((i % 16) * 4)) & 0xf).unwrap_or(0)
}

#[derive(Clone, Copy)]
struct Point {
    x: Fe,
    y: Fe,
    z: Fe,
}

fn hex_limbs(s: &str) -> Vec<u64> {
    let bytes: Vec<u8> = (0..s.len())
        .step_by(2)
        .map(|i| u8::from_str_radix(&s[i..i + 2], 16).unwrap())
        .collect();
    bignum::from_be(&bytes, 0)
}

fn fe(v: &[u64]) -> Fe {
    let mut out = [0u64; 6];
    out[..v.len()].copy_from_slice(v);
    out
}

impl CurveParams {
    fn new(p: &str, n: &str, b: &str, gx: &str, gy: &str, bytes: usize) -> CurveParams {
        let field = Modulus::new(&hex_limbs(p));
        let order = Modulus::new(&hex_limbs(n));
        let limbs = field.limbs();
        let to_m = |h: &str| fe(&field.to_mont(&hex_limbs(h)));
        let g = Point {
            x: to_m(gx),
            y: to_m(gy),
            z: fe(&field.one),
        };
        let mut params = CurveParams {
            b: to_m(b),
            g,
            n: limbs,
            bytes,
            fx: Fx::new(&field),
            ox: Fx::new(&order),
            field,
            order,
            g_table: Vec::new(),
        };
        params.g_table = params.build_g_table();
        params
    }

    fn build_g_table(&self) -> Vec<[Point; 16]> {
        let mut rows = Vec::with_capacity(self.bytes * 2);
        let mut base = self.g;
        for _ in 0..self.bytes * 2 {
            let mut row = [self.identity(); 16];
            for j in 1..16 {
                row[j] = self.point_add(&row[j - 1], &base);
            }
            rows.push(row);
            for _ in 0..4 {
                base = self.point_double(&base);
            }
        }
        rows
    }

    #[inline(always)]
    fn mul(&self, a: &Fe, b: &Fe) -> Fe {
        self.fx.mul(a, b)
    }

    #[inline(always)]
    fn add(&self, a: &Fe, b: &Fe) -> Fe {
        self.fx.add(a, b)
    }

    #[inline(always)]
    fn sub(&self, a: &Fe, b: &Fe) -> Fe {
        self.fx.sub(a, b)
    }

    fn identity(&self) -> Point {
        Point {
            x: [0; 6],
            y: fe(&self.field.one),
            z: [0; 6],
        }
    }

    /// Suma completa para a = -3 (RCB 2015, algoritmo 4).
    fn point_add(&self, p: &Point, q: &Point) -> Point {
        let (x1, y1, z1) = (&p.x, &p.y, &p.z);
        let (x2, y2, z2) = (&q.x, &q.y, &q.z);
        let mut t0 = self.mul(x1, x2);
        let mut t1 = self.mul(y1, y2);
        let mut t2 = self.mul(z1, z2);
        let mut t3 = self.add(x1, y1);
        let mut t4 = self.add(x2, y2);
        t3 = self.mul(&t3, &t4);
        t4 = self.add(&t0, &t1);
        t3 = self.sub(&t3, &t4);
        t4 = self.add(y1, z1);
        let mut x3 = self.add(y2, z2);
        t4 = self.mul(&t4, &x3);
        x3 = self.add(&t1, &t2);
        t4 = self.sub(&t4, &x3);
        x3 = self.add(x1, z1);
        let mut y3 = self.add(x2, z2);
        x3 = self.mul(&x3, &y3);
        y3 = self.add(&t0, &t2);
        y3 = self.sub(&x3, &y3);
        let mut z3 = self.mul(&self.b, &t2);
        x3 = self.sub(&y3, &z3);
        z3 = self.add(&x3, &x3);
        x3 = self.add(&x3, &z3);
        z3 = self.sub(&t1, &x3);
        x3 = self.add(&t1, &x3);
        y3 = self.mul(&self.b, &y3);
        t1 = self.add(&t2, &t2);
        t2 = self.add(&t1, &t2);
        y3 = self.sub(&y3, &t2);
        y3 = self.sub(&y3, &t0);
        t1 = self.add(&y3, &y3);
        y3 = self.add(&t1, &y3);
        t1 = self.add(&t0, &t0);
        t0 = self.add(&t1, &t0);
        t0 = self.sub(&t0, &t2);
        t1 = self.mul(&t4, &y3);
        t2 = self.mul(&t0, &y3);
        y3 = self.mul(&x3, &z3);
        y3 = self.add(&y3, &t2);
        x3 = self.mul(&t3, &x3);
        x3 = self.sub(&x3, &t1);
        z3 = self.mul(&t4, &z3);
        t1 = self.mul(&t3, &t0);
        z3 = self.add(&z3, &t1);
        Point { x: x3, y: y3, z: z3 }
    }

    /// Doblado completo para a = -3 (RCB 2015, algoritmo 6).
    fn point_double(&self, p: &Point) -> Point {
        let (x, y, z) = (&p.x, &p.y, &p.z);
        let mut t0 = self.mul(x, x);
        let t1 = self.mul(y, y);
        let mut t2 = self.mul(z, z);
        let mut t3 = self.mul(x, y);
        t3 = self.add(&t3, &t3);
        let mut z3 = self.mul(x, z);
        z3 = self.add(&z3, &z3);
        let mut y3 = self.mul(&self.b, &t2);
        y3 = self.sub(&y3, &z3);
        let mut x3 = self.add(&y3, &y3);
        y3 = self.add(&x3, &y3);
        x3 = self.sub(&t1, &y3);
        y3 = self.add(&t1, &y3);
        y3 = self.mul(&x3, &y3);
        x3 = self.mul(&x3, &t3);
        t3 = self.add(&t2, &t2);
        t2 = self.add(&t2, &t3);
        z3 = self.mul(&self.b, &z3);
        z3 = self.sub(&z3, &t2);
        z3 = self.sub(&z3, &t0);
        t3 = self.add(&z3, &z3);
        z3 = self.add(&z3, &t3);
        t3 = self.add(&t0, &t0);
        t0 = self.add(&t3, &t0);
        t0 = self.sub(&t0, &t2);
        t0 = self.mul(&t0, &z3);
        y3 = self.add(&y3, &t0);
        t0 = self.mul(y, z);
        t0 = self.add(&t0, &t0);
        z3 = self.mul(&t0, &z3);
        x3 = self.sub(&x3, &z3);
        z3 = self.mul(&t0, &t1);
        z3 = self.add(&z3, &z3);
        z3 = self.add(&z3, &z3);
        Point { x: x3, y: y3, z: z3 }
    }

    fn select(&self, a: &Point, b: &Point, choice: u64) -> Point {
        let mut out = *a;
        bignum::select(&mut out.x, &a.x, &b.x, choice);
        bignum::select(&mut out.y, &a.y, &b.y, choice);
        bignum::select(&mut out.z, &a.z, &b.z, choice);
        out
    }

    /// Entrada `idx` de una tabla de 16 puntos leyendo todas (tiempo constante).
    #[inline(always)]
    fn lookup(&self, table: &[Point; 16], idx: u64) -> Point {
        let mut out = table[0];
        for (j, entry) in table.iter().enumerate().skip(1) {
            out = self.select(&out, entry, ct_eq_small(j as u64, idx));
        }
        out
    }

    /// `k * P` con ventana fija de 4 bits (tiempo constante): 4 doblados y
    /// una suma por nibble, en vez de una suma por bit.
    fn scalar_mul(&self, p: &Point, k: &[u64]) -> Point {
        let mut table = [self.identity(); 16];
        for j in 1..16 {
            table[j] = if j % 2 == 0 {
                self.point_double(&table[j / 2])
            } else {
                self.point_add(&table[j - 1], p)
            };
        }
        let mut acc = self.identity();
        for i in (0..self.bytes * 2).rev() {
            for _ in 0..4 {
                acc = self.point_double(&acc);
            }
            let q = self.lookup(&table, nibble(k, i));
            acc = self.point_add(&acc, &q);
        }
        acc
    }

    /// `k * G` con la tabla precalculada: una suma por nibble y ningun doblado.
    fn base_mul(&self, k: &[u64]) -> Point {
        let mut acc = self.identity();
        for (i, row) in self.g_table.iter().enumerate() {
            let q = self.lookup(row, nibble(k, i));
            acc = self.point_add(&acc, &q);
        }
        acc
    }

    /// (x, y) afines en forma normal, o `None` para el infinito.
    fn to_affine(&self, p: &Point) -> Option<(Vec<u64>, Vec<u64>)> {
        if bignum::is_zero(&p.z[..self.n]) {
            return None;
        }
        let zinv = self.fx.inv(&p.z);
        let x = self.fx.normal(&self.mul(&p.x, &zinv));
        let y = self.fx.normal(&self.mul(&p.y, &zinv));
        Some((x, y))
    }

    fn encode_point(&self, p: &Point) -> Option<Vec<u8>> {
        let (x, y) = self.to_affine(p)?;
        let mut out = vec![4u8];
        out.extend(bignum::to_be(&x, self.bytes));
        out.extend(bignum::to_be(&y, self.bytes));
        Some(out)
    }

    /// Punto SEC1 sin comprimir, comprobado sobre la curva.
    fn decode_point(&self, data: &[u8]) -> Option<Point> {
        if data.len() != 1 + 2 * self.bytes || data[0] != 4 {
            return None;
        }
        let x = bignum::from_be(&data[1..1 + self.bytes], self.n);
        let y = bignum::from_be(&data[1 + self.bytes..], self.n);
        if bignum::cmp(&x, &self.field.m) != std::cmp::Ordering::Less
            || bignum::cmp(&y, &self.field.m) != std::cmp::Ordering::Less
        {
            return None;
        }
        let (xm, ym) = (fe(&self.field.to_mont(&x)), fe(&self.field.to_mont(&y)));
        // y^2 = x^3 - 3x + b
        let y2 = self.mul(&ym, &ym);
        let x3 = self.mul(&self.mul(&xm, &xm), &xm);
        let three_x = self.add(&self.add(&xm, &xm), &xm);
        let rhs = self.add(&self.sub(&x3, &three_x), &self.b);
        if y2[..self.n] != rhs[..self.n] {
            return None;
        }
        Some(Point {
            x: xm,
            y: ym,
            z: fe(&self.field.one),
        })
    }

    /// Escalar desde un hash: bits mas a la izquierda y reduccion modulo n.
    fn hash_to_scalar(&self, digest: &[u8]) -> Vec<u64> {
        let take = digest.len().min(self.bytes);
        let e = bignum::from_be(&digest[..take], self.n);
        self.order.reduce_wide(&e)
    }
}

fn params(curve: Curve) -> &'static CurveParams {
    use std::sync::OnceLock;
    static P256: OnceLock<CurveParams> = OnceLock::new();
    static P384: OnceLock<CurveParams> = OnceLock::new();
    match curve {
        Curve::P256 => P256.get_or_init(|| {
            CurveParams::new(
                "ffffffff00000001000000000000000000000000ffffffffffffffffffffffff",
                "ffffffff00000000ffffffffffffffffbce6faada7179e84f3b9cac2fc632551",
                "5ac635d8aa3a93e7b3ebbd55769886bc651d06b0cc53b0f63bce3c3e27d2604b",
                "6b17d1f2e12c4247f8bce6e563a440f277037d812deb33a0f4a13945d898c296",
                "4fe342e2fe1a7f9b8ee7eb4a7c0f9e162bce33576b315ececbb6406837bf51f5",
                32,
            )
        }),
        Curve::P384 => P384.get_or_init(|| {
            CurveParams::new(
                "fffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffeffffffff0000000000000000ffffffff",
                "ffffffffffffffffffffffffffffffffffffffffffffffffc7634d81f4372ddf581a0db248b0a77aecec196accc52973",
                "b3312fa7e23ee7e4988e056be3f82d19181d9c6efe8141120314088f5013875ac656398d8a2ed19d2a85c8edd3ec2aef",
                "aa87ca22be8b05378eb1c71ef320ad746e1d3b628ba79b9859f741e082542a385502f25dbf55296c3a545e3872760ab7",
                "3617de4a96262c6f5d9e98bf9292dc29f8f41dbd289a147ce9da3113b5f0b8c00a60b1ce1d7e819d7a431d7c90ea0e5f",
                48,
            )
        }),
    }
}

impl Curve {
    pub fn scalar_len(self) -> usize {
        params(self).bytes
    }

    /// Longitud del punto sin comprimir (`04 || X || Y`).
    pub fn point_len(self) -> usize {
        1 + 2 * self.scalar_len()
    }

    pub fn name(self) -> &'static str {
        match self {
            Curve::P256 => "secp256r1",
            Curve::P384 => "secp384r1",
        }
    }

    /// Hash que acompana a la curva en TLS 1.3 y X.509.
    pub fn hash(self) -> HashAlg {
        match self {
            Curve::P256 => HashAlg::Sha256,
            Curve::P384 => HashAlg::Sha384,
        }
    }
}

/// Clave privada ECDSA/ECDH.
#[derive(Clone)]
pub struct EcPrivateKey {
    pub curve: Curve,
    d: Vec<u64>,
}

impl std::fmt::Debug for EcPrivateKey {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "EcPrivateKey({:?}, ..)", self.curve)
    }
}

impl EcPrivateKey {
    /// Clave nueva con el generador del sistema (rechazo hasta 1 <= d < n).
    pub fn generate(curve: Curve) -> EcPrivateKey {
        let p = params(curve);
        loop {
            let mut raw = vec![0u8; p.bytes];
            crate::crypto::random_bytes(&mut raw);
            if let Some(k) = EcPrivateKey::from_bytes(curve, &raw) {
                return k;
            }
        }
    }

    pub fn from_bytes(curve: Curve, bytes: &[u8]) -> Option<EcPrivateKey> {
        let p = params(curve);
        if bytes.len() > p.bytes {
            return None;
        }
        let d = bignum::from_be(bytes, p.n);
        if bignum::is_zero(&d) || bignum::cmp(&d, &p.order.m) != std::cmp::Ordering::Less {
            return None;
        }
        Some(EcPrivateKey { curve, d })
    }

    pub fn to_bytes(&self) -> Vec<u8> {
        bignum::to_be(&self.d, params(self.curve).bytes)
    }

    pub fn public_key(&self) -> EcPublicKey {
        let p = params(self.curve);
        let point = p.base_mul(&self.d);
        EcPublicKey {
            curve: self.curve,
            point: p.encode_point(&point).expect("d < n gives a finite point"),
        }
    }

    /// ECDH: coordenada x de d * Q (falla si Q no es un punto valido).
    pub fn diffie_hellman(&self, peer: &[u8]) -> Option<Vec<u8>> {
        let p = params(self.curve);
        let q = p.decode_point(peer)?;
        let shared = p.scalar_mul(&q, &self.d);
        let (x, _) = p.to_affine(&shared)?;
        Some(bignum::to_be(&x, p.bytes))
    }

    /// Nonce de RFC 6979 3.2 para `digest` (el hash ya calculado).
    fn rfc6979_k(&self, digest: &[u8], hash: HashAlg) -> Vec<u64> {
        let p = params(self.curve);
        let x = self.to_bytes();
        let h1 = bignum::to_be(&p.hash_to_scalar(digest), p.bytes);
        let hlen = hash.output_len();
        let mut v = vec![1u8; hlen];
        let mut k = vec![0u8; hlen];
        for step in [0u8, 1] {
            let mut m = Hmac::new(hash, &k);
            m.update(&v);
            m.update(&[step]);
            m.update(&x);
            m.update(&h1);
            k = m.finalize();
            v = crate::hash::hmac(hash, &k, &v);
        }
        loop {
            let mut t = Vec::new();
            while t.len() < p.bytes {
                v = crate::hash::hmac(hash, &k, &v);
                t.extend_from_slice(&v);
            }
            let cand = bignum::from_be(&t[..p.bytes], p.n);
            if !bignum::is_zero(&cand) && bignum::cmp(&cand, &p.order.m) == std::cmp::Ordering::Less {
                return cand;
            }
            let mut m = Hmac::new(hash, &k);
            m.update(&v);
            m.update(&[0]);
            k = m.finalize();
            v = crate::hash::hmac(hash, &k, &v);
        }
    }

    /// Firma ECDSA de `digest` (hash del mensaje con `hash`): (r, s) de
    /// longitud fija.
    pub fn sign_digest(&self, digest: &[u8], hash: HashAlg) -> (Vec<u8>, Vec<u8>) {
        let p = params(self.curve);
        let e = p.hash_to_scalar(digest);
        let k = self.rfc6979_k(digest, hash);
        let rp = p.base_mul(&k);
        let (x, _) = p.to_affine(&rp).expect("k < n gives a finite point");
        let r = p.order.reduce_wide(&x);
        let o = &p.ox;
        // s = k^-1 (e + r d), todo en Montgomery modulo n.
        let kinv = o.inv(&o.to_mont(&k));
        let rd = o.mul(&o.to_mont(&r), &o.to_mont(&self.d));
        let s = o.normal(&o.mul(&kinv, &o.add(&o.to_mont(&e), &rd)));
        (bignum::to_be(&r, p.bytes), bignum::to_be(&s, p.bytes))
    }

    pub fn sign(&self, message: &[u8], hash: HashAlg) -> (Vec<u8>, Vec<u8>) {
        self.sign_digest(&hash.digest(message), hash)
    }
}

/// Clave publica: punto SEC1 sin comprimir.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct EcPublicKey {
    pub curve: Curve,
    pub point: Vec<u8>,
}

impl EcPublicKey {
    pub fn from_sec1(curve: Curve, data: &[u8]) -> Option<EcPublicKey> {
        params(curve).decode_point(data)?;
        Some(EcPublicKey {
            curve,
            point: data.to_vec(),
        })
    }

    pub fn verify_digest(&self, digest: &[u8], r: &[u8], s: &[u8]) -> bool {
        let p = params(self.curve);
        let Some(q) = p.decode_point(&self.point) else {
            return false;
        };
        let o = &p.order;
        let parse = |v: &[u8]| {
            let v = strip_zeros(v);
            if v.len() > p.bytes {
                return None;
            }
            let x = bignum::from_be(v, p.n);
            (!bignum::is_zero(&x) && bignum::cmp(&x, &o.m) == std::cmp::Ordering::Less).then_some(x)
        };
        let (Some(r), Some(s)) = (parse(r), parse(s)) else {
            return false;
        };
        let e = p.hash_to_scalar(digest);
        let ox = &p.ox;
        let w = ox.inv(&ox.to_mont(&s));
        let u1 = ox.normal(&ox.mul(&w, &ox.to_mont(&e)));
        let u2 = ox.normal(&ox.mul(&w, &ox.to_mont(&r)));
        let sum = p.point_add(&p.base_mul(&u1), &p.scalar_mul(&q, &u2));
        let Some((x, _)) = p.to_affine(&sum) else { return false };
        o.reduce_wide(&x) == r
    }

    pub fn verify(&self, message: &[u8], hash: HashAlg, r: &[u8], s: &[u8]) -> bool {
        self.verify_digest(&hash.digest(message), r, s)
    }
}

fn strip_zeros(v: &[u8]) -> &[u8] {
    let first = v.iter().position(|b| *b != 0).unwrap_or(v.len());
    &v[first..]
}

// --------------------------------------------------------- campo 2^255-19

/// Elemento de GF(2^255 - 19) en cinco limbs de 51 bits.
#[derive(Clone, Copy, Debug)]
struct F25519([u64; 5]);

const MASK51: u64 = (1 << 51) - 1;

impl F25519 {
    const ZERO: F25519 = F25519([0; 5]);
    const ONE: F25519 = F25519([1, 0, 0, 0, 0]);

    fn from_bytes(b: &[u8; 32]) -> F25519 {
        let load = |i: usize| u64::from_le_bytes(b[i..i + 8].try_into().unwrap());
        F25519([
            load(0) & MASK51,
            (load(6) >> 3) & MASK51,
            (load(12) >> 6) & MASK51,
            (load(19) >> 1) & MASK51,
            (load(24) >> 12) & MASK51,
        ])
    }

    fn to_bytes(self) -> [u8; 32] {
        let mut h = self.carry().0;
        // Reduccion completa: suma 19 para ver si h >= p.
        let mut q = (h[0] + 19) >> 51;
        q = (h[1] + q) >> 51;
        q = (h[2] + q) >> 51;
        q = (h[3] + q) >> 51;
        q = (h[4] + q) >> 51;
        h[0] += 19 * q;
        h[1] += h[0] >> 51;
        h[0] &= MASK51;
        h[2] += h[1] >> 51;
        h[1] &= MASK51;
        h[3] += h[2] >> 51;
        h[2] &= MASK51;
        h[4] += h[3] >> 51;
        h[3] &= MASK51;
        h[4] &= MASK51;
        let mut out = [0u8; 32];
        let words = [
            h[0] | (h[1] << 51),
            (h[1] >> 13) | (h[2] << 38),
            (h[2] >> 26) | (h[3] << 25),
            (h[3] >> 39) | (h[4] << 12),
        ];
        for (i, w) in words.iter().enumerate() {
            out[i * 8..i * 8 + 8].copy_from_slice(&w.to_le_bytes());
        }
        out
    }

    fn carry(self) -> F25519 {
        let mut h = self.0;
        for _ in 0..2 {
            for i in 0..4 {
                h[i + 1] += h[i] >> 51;
                h[i] &= MASK51;
            }
            h[0] += 19 * (h[4] >> 51);
            h[4] &= MASK51;
        }
        F25519(h)
    }

    fn add(self, o: F25519) -> F25519 {
        let mut h = [0u64; 5];
        for (i, v) in h.iter_mut().enumerate() {
            *v = self.0[i] + o.0[i];
        }
        F25519(h).carry()
    }

    fn sub(self, o: F25519) -> F25519 {
        // Se suma 4p para no bajar de cero.
        const FOUR_P: [u64; 5] = [
            0x1fffffffffffb4,
            0x1ffffffffffffc,
            0x1ffffffffffffc,
            0x1ffffffffffffc,
            0x1ffffffffffffc,
        ];
        let mut h = [0u64; 5];
        for (i, v) in h.iter_mut().enumerate() {
            *v = self.0[i] + FOUR_P[i] - o.0[i];
        }
        F25519(h).carry()
    }

    fn neg(self) -> F25519 {
        F25519::ZERO.sub(self)
    }

    fn mul(self, o: F25519) -> F25519 {
        let a = self.0;
        let b = o.0;
        let m = |x: u64, y: u64| (x as u128) * (y as u128);
        let b1 = b[1] * 19;
        let b2 = b[2] * 19;
        let b3 = b[3] * 19;
        let b4 = b[4] * 19;
        let c0 = m(a[0], b[0]) + m(a[1], b4) + m(a[2], b3) + m(a[3], b2) + m(a[4], b1);
        let mut c1 = m(a[0], b[1]) + m(a[1], b[0]) + m(a[2], b4) + m(a[3], b3) + m(a[4], b2);
        let mut c2 = m(a[0], b[2]) + m(a[1], b[1]) + m(a[2], b[0]) + m(a[3], b4) + m(a[4], b3);
        let mut c3 = m(a[0], b[3]) + m(a[1], b[2]) + m(a[2], b[1]) + m(a[3], b[0]) + m(a[4], b4);
        let mut c4 = m(a[0], b[4]) + m(a[1], b[3]) + m(a[2], b[2]) + m(a[3], b[1]) + m(a[4], b[0]);
        c1 += c0 >> 51;
        let r0 = (c0 as u64) & MASK51;
        c2 += c1 >> 51;
        let r1 = (c1 as u64) & MASK51;
        c3 += c2 >> 51;
        let r2 = (c2 as u64) & MASK51;
        c4 += c3 >> 51;
        let r3 = (c3 as u64) & MASK51;
        let carry = (c4 >> 51) as u64;
        let r4 = (c4 as u64) & MASK51;
        let r0 = r0 + carry * 19;
        F25519([r0 & MASK51, r1 + (r0 >> 51), r2, r3, r4])
    }

    fn square(self) -> F25519 {
        self.mul(self)
    }

    fn mul_small(self, k: u64) -> F25519 {
        let h = self.0.map(|x| (x as u128) * (k as u128));
        let mut out = [0u64; 5];
        let mut carry = 0u128;
        for i in 0..5 {
            let v = h[i] + carry;
            out[i] = (v as u64) & MASK51;
            carry = v >> 51;
        }
        out[0] += (carry as u64) * 19;
        F25519(out).carry()
    }

    fn pow(self, exp: &[u8; 32]) -> F25519 {
        // Exponente publico: cuadrado y multiplicacion por bit.
        let mut acc = F25519::ONE;
        for i in (0..255).rev() {
            acc = acc.square();
            if (exp[i / 8] >> (i % 8)) & 1 == 1 {
                acc = acc.mul(self);
            }
        }
        acc
    }

    fn invert(self) -> F25519 {
        // p - 2 = 2^255 - 21
        let mut e = [0xffu8; 32];
        e[0] = 0xeb;
        e[31] = 0x7f;
        self.pow(&e)
    }

    /// x^((p-5)/8) = x^(2^252 - 3).
    fn pow_p58(self) -> F25519 {
        let mut e = [0xffu8; 32];
        e[0] = 0xfd;
        e[31] = 0x0f;
        self.pow(&e)
    }

    fn cswap(a: &mut F25519, b: &mut F25519, swap: u64) {
        let mask = 0u64.wrapping_sub(swap);
        for i in 0..5 {
            let t = mask & (a.0[i] ^ b.0[i]);
            a.0[i] ^= t;
            b.0[i] ^= t;
        }
    }

    fn is_negative(self) -> bool {
        self.to_bytes()[0] & 1 == 1
    }

    fn ct_eq(self, o: F25519) -> bool {
        crate::crypto::constant_time_eq(&self.to_bytes(), &o.to_bytes())
    }
}

// -------------------------------------------------------------------- X25519

/// X25519 (RFC 7748 5): escalera de Montgomery con escalar recortado.
pub fn x25519(scalar: &[u8; 32], u: &[u8; 32]) -> [u8; 32] {
    let mut k = *scalar;
    k[0] &= 248;
    k[31] &= 127;
    k[31] |= 64;
    let mut ub = *u;
    ub[31] &= 127;
    let x1 = F25519::from_bytes(&ub);
    let (mut x2, mut z2, mut x3, mut z3) = (F25519::ONE, F25519::ZERO, x1, F25519::ONE);
    let mut swap = 0u64;
    for t in (0..255).rev() {
        let kt = ((k[t / 8] >> (t % 8)) & 1) as u64;
        swap ^= kt;
        F25519::cswap(&mut x2, &mut x3, swap);
        F25519::cswap(&mut z2, &mut z3, swap);
        swap = kt;
        let a = x2.add(z2);
        let aa = a.square();
        let b = x2.sub(z2);
        let bb = b.square();
        let e = aa.sub(bb);
        let c = x3.add(z3);
        let d = x3.sub(z3);
        let da = d.mul(a);
        let cb = c.mul(b);
        x3 = da.add(cb).square();
        z3 = x1.mul(da.sub(cb).square());
        x2 = aa.mul(bb);
        z2 = e.mul(aa.add(e.mul_small(121665)));
    }
    F25519::cswap(&mut x2, &mut x3, swap);
    F25519::cswap(&mut z2, &mut z3, swap);
    x2.mul(z2.invert()).to_bytes()
}

pub const X25519_BASEPOINT: [u8; 32] = {
    let mut b = [0u8; 32];
    b[0] = 9;
    b
};

/// Par efimero X25519: (privada, publica).
pub fn x25519_keypair() -> ([u8; 32], [u8; 32]) {
    let mut sk = [0u8; 32];
    crate::crypto::random_bytes(&mut sk);
    let pk = x25519(&sk, &X25519_BASEPOINT);
    (sk, pk)
}

/// Secreto compartido; `None` si sale todo ceros (punto de orden bajo).
pub fn x25519_shared(sk: &[u8; 32], peer: &[u8]) -> Option<[u8; 32]> {
    let peer: [u8; 32] = peer.try_into().ok()?;
    let out = x25519(sk, &peer);
    (!crate::crypto::constant_time_eq(&out, &[0u8; 32])).then_some(out)
}

// ------------------------------------------------------------------- Ed25519

#[derive(Clone, Copy)]
struct EdPoint {
    x: F25519,
    y: F25519,
    z: F25519,
    t: F25519,
}

struct EdParams {
    d2: F25519,
    d: F25519,
    sqrt_m1: F25519,
    base: EdPoint,
    order: Modulus,
}

fn ed() -> &'static EdParams {
    use std::sync::OnceLock;
    static P: OnceLock<EdParams> = OnceLock::new();
    P.get_or_init(|| {
        // d = -121665 / 121666
        let d = F25519::ONE
            .mul_small(121665)
            .neg()
            .mul(F25519::ONE.mul_small(121666).invert());
        // sqrt(-1) = 2^((p-1)/4)
        let mut e = [0xffu8; 32];
        e[0] = 0xfb;
        e[31] = 0x1f;
        let sqrt_m1 = F25519::ONE.mul_small(2).pow(&e);
        let mut params = EdParams {
            d2: d.add(d),
            d,
            sqrt_m1,
            base: EdPoint {
                x: F25519::ZERO,
                y: F25519::ONE,
                z: F25519::ONE,
                t: F25519::ZERO,
            },
            order: Modulus::new(&hex_limbs(
                "1000000000000000000000000000000014def9dea2f79cd65812631a5cf5d3ed",
            )),
        };
        let mut enc = [0x66u8; 32];
        enc[0] = 0x58;
        params.base = ed_decode_with(&params, &enc).expect("Ed25519 base point");
        params
    })
}

fn ed_identity() -> EdPoint {
    EdPoint {
        x: F25519::ZERO,
        y: F25519::ONE,
        z: F25519::ONE,
        t: F25519::ZERO,
    }
}

/// Suma unificada en coordenadas extendidas (add-2008-hwcd-3, a = -1).
fn ed_add(p: &EdPoint, q: &EdPoint) -> EdPoint {
    let e = ed();
    let a = p.y.sub(p.x).mul(q.y.sub(q.x));
    let b = p.y.add(p.x).mul(q.y.add(q.x));
    let c = p.t.mul(e.d2).mul(q.t);
    let d = p.z.add(p.z).mul(q.z);
    let ee = b.sub(a);
    let f = d.sub(c);
    let g = d.add(c);
    let h = b.add(a);
    EdPoint {
        x: ee.mul(f),
        y: g.mul(h),
        t: ee.mul(h),
        z: f.mul(g),
    }
}

fn ed_select(a: &EdPoint, b: &EdPoint, choice: u64) -> EdPoint {
    let mut x = *a;
    let mut bb = *b;
    let swap = choice & 1;
    F25519::cswap(&mut x.x, &mut bb.x, swap);
    F25519::cswap(&mut x.y, &mut bb.y, swap);
    F25519::cswap(&mut x.z, &mut bb.z, swap);
    F25519::cswap(&mut x.t, &mut bb.t, swap);
    x
}

fn ed_scalar_mul(p: &EdPoint, k: &[u8; 32]) -> EdPoint {
    let mut acc = ed_identity();
    for i in (0..256).rev() {
        acc = ed_add(&acc, &acc);
        let sum = ed_add(&acc, p);
        acc = ed_select(&acc, &sum, ((k[i / 8] >> (i % 8)) & 1) as u64);
    }
    acc
}

fn ed_encode(p: &EdPoint) -> [u8; 32] {
    let zinv = p.z.invert();
    let x = p.x.mul(zinv);
    let y = p.y.mul(zinv);
    let mut out = y.to_bytes();
    out[31] |= (x.is_negative() as u8) << 7;
    out
}

fn ed_decode_with(e: &EdParams, enc: &[u8; 32]) -> Option<EdPoint> {
    let sign = enc[31] >> 7;
    let mut yb = *enc;
    yb[31] &= 0x7f;
    let y = F25519::from_bytes(&yb);
    // y debe ser canonico (< p).
    if y.to_bytes() != yb {
        return None;
    }
    let y2 = y.square();
    let u = y2.sub(F25519::ONE);
    let v = e.d.mul(y2).add(F25519::ONE);
    let v3 = v.square().mul(v);
    let v7 = v3.square().mul(v);
    let mut x = u.mul(v3).mul(u.mul(v7).pow_p58());
    let vx2 = v.mul(x.square());
    if !vx2.ct_eq(u) {
        if vx2.ct_eq(u.neg()) {
            x = x.mul(e.sqrt_m1);
        } else {
            return None;
        }
    }
    if x.to_bytes() == [0u8; 32] && sign == 1 {
        return None;
    }
    if x.is_negative() as u8 != sign {
        x = x.neg();
    }
    Some(EdPoint {
        x,
        y,
        z: F25519::ONE,
        t: x.mul(y),
    })
}

fn ed_scalar_from_hash(h: &[u8]) -> [u8; 32] {
    let e = ed();
    let mut le = h.to_vec();
    le.reverse();
    let r = e.order.reduce_wide(&bignum::from_be(&le, 0));
    let mut out = [0u8; 32];
    let be = bignum::to_be(&r, 32);
    for i in 0..32 {
        out[i] = be[31 - i];
    }
    out
}

/// Clave Ed25519 a partir de su semilla de 32 bytes.
#[derive(Clone)]
pub struct Ed25519PrivateKey {
    seed: [u8; 32],
    scalar: [u8; 32],
    prefix: [u8; 32],
    public: [u8; 32],
}

impl std::fmt::Debug for Ed25519PrivateKey {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "Ed25519PrivateKey(..)")
    }
}

impl Ed25519PrivateKey {
    pub fn from_seed(seed: &[u8; 32]) -> Ed25519PrivateKey {
        let h = Sha512::digest(seed);
        let mut scalar = [0u8; 32];
        scalar.copy_from_slice(&h[..32]);
        scalar[0] &= 248;
        scalar[31] &= 127;
        scalar[31] |= 64;
        let mut prefix = [0u8; 32];
        prefix.copy_from_slice(&h[32..]);
        let public = ed_encode(&ed_scalar_mul(&ed().base, &scalar));
        Ed25519PrivateKey {
            seed: *seed,
            scalar,
            prefix,
            public,
        }
    }

    pub fn generate() -> Ed25519PrivateKey {
        let mut seed = [0u8; 32];
        crate::crypto::random_bytes(&mut seed);
        Ed25519PrivateKey::from_seed(&seed)
    }

    pub fn seed(&self) -> &[u8; 32] {
        &self.seed
    }

    pub fn public_key(&self) -> [u8; 32] {
        self.public
    }

    pub fn sign(&self, message: &[u8]) -> [u8; 64] {
        let e = ed();
        let mut h = Sha512::new();
        h.update(&self.prefix);
        h.update(message);
        let r = ed_scalar_from_hash(&h.finalize());
        let big_r = ed_encode(&ed_scalar_mul(&e.base, &r));
        let mut h = Sha512::new();
        h.update(&big_r);
        h.update(&self.public);
        h.update(message);
        let k = ed_scalar_from_hash(&h.finalize());
        // S = r + k*a mod L (escalares en little-endian).
        let le_to_limbs = |x: &[u8; 32]| {
            let mut be = *x;
            be.reverse();
            bignum::from_be(&be, 4)
        };
        let o = &e.order;
        let a = o.reduce_wide(&le_to_limbs(&self.scalar));
        let ka = o.from_mont(&o.mul(&o.to_mont(&le_to_limbs(&k)), &o.to_mont(&a)));
        let s = o.add(&ka, &le_to_limbs(&r));
        let mut s_le = bignum::to_be(&s, 32);
        s_le.reverse();
        let mut sig = [0u8; 64];
        sig[..32].copy_from_slice(&big_r);
        sig[32..].copy_from_slice(&s_le);
        sig
    }
}

/// Verificacion Ed25519 (RFC 8032 5.1.7, ecuacion sin cofactor).
pub fn ed25519_verify(public: &[u8], message: &[u8], sig: &[u8]) -> bool {
    let e = ed();
    let (Ok(public), Ok(sig)) = (<[u8; 32]>::try_from(public), <[u8; 64]>::try_from(sig)) else {
        return false;
    };
    let Some(a) = ed_decode_with(e, &public) else {
        return false;
    };
    let mut r_enc = [0u8; 32];
    r_enc.copy_from_slice(&sig[..32]);
    if ed_decode_with(e, &r_enc).is_none() {
        return false;
    }
    let mut s = [0u8; 32];
    s.copy_from_slice(&sig[32..]);
    let mut s_be = s;
    s_be.reverse();
    if bignum::cmp(&bignum::from_be(&s_be, 4), &e.order.m) != std::cmp::Ordering::Less {
        return false;
    }
    let mut h = Sha512::new();
    h.update(&r_enc);
    h.update(&public);
    h.update(message);
    let k = ed_scalar_from_hash(&h.finalize());
    let sb = ed_scalar_mul(&e.base, &s);
    let ka = ed_scalar_mul(&a, &k);
    let Some(r) = ed_decode_with(e, &r_enc) else {
        return false;
    };
    ed_encode(&sb) == ed_encode(&ed_add(&r, &ka))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::crypto::hex;

    fn unhex(s: &str) -> Vec<u8> {
        (0..s.len())
            .step_by(2)
            .map(|i| u8::from_str_radix(&s[i..i + 2], 16).unwrap())
            .collect()
    }

    #[test]
    fn x25519_rfc7748() {
        let k: [u8; 32] = unhex("a546e36bf0527c9d3b16154b82465edd62144c0ac1fc5a18506a2244ba449ac4")
            .try_into()
            .unwrap();
        let u: [u8; 32] = unhex("e6db6867583030db3594c1a424b15f7c726624ec26b3353b10a903a6d0ab1c4c")
            .try_into()
            .unwrap();
        assert_eq!(
            hex(&x25519(&k, &u)),
            "c3da55379de9c6908e94ea4df28d084f32eccf03491c71f754b4075577a28552"
        );
        // 6.1: Alice y Bob.
        let a: [u8; 32] = unhex("77076d0a7318a57d3c16c17251b26645df4c2f87ebc0992ab177fba51db92c2a")
            .try_into()
            .unwrap();
        let b: [u8; 32] = unhex("5dab087e624a8a4b79e17f8b83800ee66f3bb1292618b6fd1c2f8b27ff88e0eb")
            .try_into()
            .unwrap();
        let pa = x25519(&a, &X25519_BASEPOINT);
        assert_eq!(
            hex(&pa),
            "8520f0098930a754748b7ddcb43ef75a0dbf3a0d26381af4eba4a98eaa9b4e6a"
        );
        let pb = x25519(&b, &X25519_BASEPOINT);
        assert_eq!(
            hex(&x25519_shared(&a, &pb).unwrap()),
            "4a5d9d5ba4ce2de1728e3bf480350f25e07e21c947d19e3376f09b3c1e161742"
        );
        assert_eq!(x25519_shared(&b, &pa), x25519_shared(&a, &pb));
        assert!(x25519_shared(&a, &[0u8; 32]).is_none());
    }

    #[test]
    fn ed25519_rfc8032() {
        // Test 1 (mensaje vacio) y test 2.
        let cases = [
            (
                "9d61b19deffd5a60ba844af492ec2cc44449c5697b326919703bac031cae7f60",
                "d75a980182b10ab7d54bfed3c964073a0ee172f3daa62325af021a68f707511a",
                "",
                "e5564300c360ac729086e2cc806e828a84877f1eb8e5d974d873e065224901555fb8821590a33bacc61e39701cf9b46bd25bf5f0595bbe24655141438e7a100b",
            ),
            (
                "4ccd089b28ff96da9db6c346ec114e0f5b8a319f35aba624da8cf6ed4fb8a6fb",
                "3d4017c3e843895a92b70aa74d1b7ebc9c982ccf2ec4968cc0cd55f12af4660c",
                "72",
                "92a009a9f0d4cab8720e820b5f642540a2b27b5416503f8fb3762223ebdb69da085ac1e43e15996e458f3613d0f11d8c387b2eaeb4302aeeb00d291612bb0c00",
            ),
        ];
        for (seed, public, msg, sig) in cases {
            let key = Ed25519PrivateKey::from_seed(&unhex(seed).try_into().unwrap());
            assert_eq!(hex(&key.public_key()), public);
            let s = key.sign(&unhex(msg));
            assert_eq!(hex(&s), sig);
            assert!(ed25519_verify(&key.public_key(), &unhex(msg), &s));
            assert!(!ed25519_verify(&key.public_key(), b"otro", &s));
        }
    }

    #[test]
    fn p256_rfc6979_and_ecdh() {
        // RFC 6979 A.2.5, "sample" con SHA-256.
        let key = EcPrivateKey::from_bytes(
            Curve::P256,
            &unhex("c9afa9d845ba75166b5c215767b1d6934e50c3db36e89b127b8a622b120f6721"),
        )
        .unwrap();
        let public = key.public_key();
        assert_eq!(
            hex(&public.point),
            "0460fed4ba255a9d31c961eb74c6356d68c049b8923b61fa6ce669622e60f29fb67903fe1008b8bc99a41ae9e95628bc64f2f1b20c2d7e9f5177a3c294d4462299"
        );
        let (r, s) = key.sign(b"sample", HashAlg::Sha256);
        assert_eq!(
            hex(&r),
            "efd48b2aacb6a8fd1140dd9cd45e81d69d2c877b56aaf991c34d0ea84eaf3716"
        );
        assert_eq!(
            hex(&s),
            "f7cb1c942d657c41d436c7a1b6e29f65f3e900dbb9aff4064dc4ab2f843acda8"
        );
        assert!(public.verify(b"sample", HashAlg::Sha256, &r, &s));
        assert!(!public.verify(b"samplf", HashAlg::Sha256, &r, &s));
        // Doblado completo == suma consigo mismo.
        let p = params(Curve::P256);
        let d = p.point_double(&p.g);
        let a = p.point_add(&p.g, &p.g);
        assert_eq!(p.encode_point(&d), p.encode_point(&a));
        // ECDH simetrico en ambas curvas.
        for curve in [Curve::P256, Curve::P384] {
            let a = EcPrivateKey::generate(curve);
            let b = EcPrivateKey::generate(curve);
            let s1 = a.diffie_hellman(&b.public_key().point).unwrap();
            let s2 = b.diffie_hellman(&a.public_key().point).unwrap();
            assert_eq!(s1, s2);
            let (r, s) = a.sign(b"hola", curve.hash());
            assert!(a.public_key().verify(b"hola", curve.hash(), &r, &s));
        }
        // Un punto fuera de la curva se rechaza.
        let mut bad = public.point.clone();
        bad[40] ^= 1;
        assert!(key.diffie_hellman(&bad).is_none());
    }

    #[test]
    fn p384_rfc6979() {
        // RFC 6979 A.2.6, "sample" con SHA-384.
        let key = EcPrivateKey::from_bytes(
            Curve::P384,
            &unhex("6b9d3dad2e1b8c1c05b19875b6659f4de23c3b667bf297ba9aa47740787137d896d5724e4c70a825f872c9ea60d2edf5"),
        )
        .unwrap();
        let (r, s) = key.sign(b"sample", HashAlg::Sha384);
        assert_eq!(
            hex(&r),
            "94edbb92a5ecb8aad4736e56c691916b3f88140666ce9fa73d64c4ea95ad133c81a648152e44acf96e36dd1e80fabe46"
        );
        assert_eq!(
            hex(&s),
            "99ef4aeb15f178cea1fe40db2603138f130e740a19624526203b6351d0a3a94fa329c145786e679e7b82c71a38628ac8"
        );
    }
}
