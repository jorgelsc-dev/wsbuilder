//! Cifrados autenticados de TLS 1.3: AES-128/256-GCM (NIST SP 800-38D) y
//! ChaCha20-Poly1305 (RFC 8439).
//!
//! En x86_64 con AES-NI y PCLMULQDQ (cualquier servidor de la ultima decada)
//! AES y GHASH usan las instrucciones de la CPU via `std::arch`, detectadas en
//! tiempo de ejecucion: rapidas y en tiempo constante. Sin ellas hay una
//! implementacion portable; su AES usa la S-box en tabla, asi que en esas
//! maquinas conviene preferir ChaCha20-Poly1305 (todo aritmetica, tiempo
//! constante en cualquier CPU).

use crate::crypto::constant_time_eq;

// ------------------------------------------------------------------ AES

const SBOX: [u8; 256] = [
    0x63, 0x7c, 0x77, 0x7b, 0xf2, 0x6b, 0x6f, 0xc5, 0x30, 0x01, 0x67, 0x2b, 0xfe, 0xd7, 0xab, 0x76, 0xca, 0x82, 0xc9,
    0x7d, 0xfa, 0x59, 0x47, 0xf0, 0xad, 0xd4, 0xa2, 0xaf, 0x9c, 0xa4, 0x72, 0xc0, 0xb7, 0xfd, 0x93, 0x26, 0x36, 0x3f,
    0xf7, 0xcc, 0x34, 0xa5, 0xe5, 0xf1, 0x71, 0xd8, 0x31, 0x15, 0x04, 0xc7, 0x23, 0xc3, 0x18, 0x96, 0x05, 0x9a, 0x07,
    0x12, 0x80, 0xe2, 0xeb, 0x27, 0xb2, 0x75, 0x09, 0x83, 0x2c, 0x1a, 0x1b, 0x6e, 0x5a, 0xa0, 0x52, 0x3b, 0xd6, 0xb3,
    0x29, 0xe3, 0x2f, 0x84, 0x53, 0xd1, 0x00, 0xed, 0x20, 0xfc, 0xb1, 0x5b, 0x6a, 0xcb, 0xbe, 0x39, 0x4a, 0x4c, 0x58,
    0xcf, 0xd0, 0xef, 0xaa, 0xfb, 0x43, 0x4d, 0x33, 0x85, 0x45, 0xf9, 0x02, 0x7f, 0x50, 0x3c, 0x9f, 0xa8, 0x51, 0xa3,
    0x40, 0x8f, 0x92, 0x9d, 0x38, 0xf5, 0xbc, 0xb6, 0xda, 0x21, 0x10, 0xff, 0xf3, 0xd2, 0xcd, 0x0c, 0x13, 0xec, 0x5f,
    0x97, 0x44, 0x17, 0xc4, 0xa7, 0x7e, 0x3d, 0x64, 0x5d, 0x19, 0x73, 0x60, 0x81, 0x4f, 0xdc, 0x22, 0x2a, 0x90, 0x88,
    0x46, 0xee, 0xb8, 0x14, 0xde, 0x5e, 0x0b, 0xdb, 0xe0, 0x32, 0x3a, 0x0a, 0x49, 0x06, 0x24, 0x5c, 0xc2, 0xd3, 0xac,
    0x62, 0x91, 0x95, 0xe4, 0x79, 0xe7, 0xc8, 0x37, 0x6d, 0x8d, 0xd5, 0x4e, 0xa9, 0x6c, 0x56, 0xf4, 0xea, 0x65, 0x7a,
    0xae, 0x08, 0xba, 0x78, 0x25, 0x2e, 0x1c, 0xa6, 0xb4, 0xc6, 0xe8, 0xdd, 0x74, 0x1f, 0x4b, 0xbd, 0x8b, 0x8a, 0x70,
    0x3e, 0xb5, 0x66, 0x48, 0x03, 0xf6, 0x0e, 0x61, 0x35, 0x57, 0xb9, 0x86, 0xc1, 0x1d, 0x9e, 0xe1, 0xf8, 0x98, 0x11,
    0x69, 0xd9, 0x8e, 0x94, 0x9b, 0x1e, 0x87, 0xe9, 0xce, 0x55, 0x28, 0xdf, 0x8c, 0xa1, 0x89, 0x0d, 0xbf, 0xe6, 0x42,
    0x68, 0x41, 0x99, 0x2d, 0x0f, 0xb0, 0x54, 0xbb, 0x16,
];

fn xtime(b: u8) -> u8 {
    (b << 1) ^ (0x1b & 0u8.wrapping_sub(b >> 7))
}

/// AES-128 o AES-256 (solo cifrado: GCM no necesita descifrar bloques).
#[derive(Clone)]
pub struct Aes {
    round_keys: Vec<[u8; 16]>,
    #[cfg(target_arch = "x86_64")]
    ni: bool,
}

impl Aes {
    pub fn new(key: &[u8]) -> Aes {
        assert!(key.len() == 16 || key.len() == 32, "AES key must be 16 or 32 bytes");
        let nk = key.len() / 4;
        let rounds = nk + 6;
        let mut w: Vec<[u8; 4]> = key.chunks_exact(4).map(|c| [c[0], c[1], c[2], c[3]]).collect();
        let mut rcon = 1u8;
        for i in nk..4 * (rounds + 1) {
            let mut t = w[i - 1];
            if i % nk == 0 {
                t = [
                    SBOX[t[1] as usize],
                    SBOX[t[2] as usize],
                    SBOX[t[3] as usize],
                    SBOX[t[0] as usize],
                ];
                t[0] ^= rcon;
                rcon = xtime(rcon);
            } else if nk > 6 && i % nk == 4 {
                t = t.map(|b| SBOX[b as usize]);
            }
            let prev = w[i - nk];
            w.push([prev[0] ^ t[0], prev[1] ^ t[1], prev[2] ^ t[2], prev[3] ^ t[3]]);
        }
        let round_keys = w
            .chunks_exact(4)
            .map(|c| {
                let mut k = [0u8; 16];
                for (j, word) in c.iter().enumerate() {
                    k[j * 4..j * 4 + 4].copy_from_slice(word);
                }
                k
            })
            .collect();
        Aes {
            round_keys,
            #[cfg(target_arch = "x86_64")]
            ni: std::arch::is_x86_feature_detected!("aes") && std::arch::is_x86_feature_detected!("sse2"),
        }
    }

    fn encrypt_soft(&self, block: &mut [u8; 16]) {
        let rounds = self.round_keys.len() - 1;
        let mut s = *block;
        for (b, k) in s.iter_mut().zip(self.round_keys[0]) {
            *b ^= k;
        }
        for (round, round_key) in self.round_keys.iter().enumerate().skip(1) {
            for b in s.iter_mut() {
                *b = SBOX[*b as usize];
            }
            // ShiftRows: el estado va por columnas (s[c*4 + r]).
            let t = s;
            for c in 0..4 {
                for r in 0..4 {
                    s[c * 4 + r] = t[((c + r) % 4) * 4 + r];
                }
            }
            if round != rounds {
                for c in 0..4 {
                    let col = [s[c * 4], s[c * 4 + 1], s[c * 4 + 2], s[c * 4 + 3]];
                    let all = col[0] ^ col[1] ^ col[2] ^ col[3];
                    for r in 0..4 {
                        s[c * 4 + r] = col[r] ^ all ^ xtime(col[r] ^ col[(r + 1) % 4]);
                    }
                }
            }
            for (b, k) in s.iter_mut().zip(round_key) {
                *b ^= k;
            }
        }
        *block = s;
    }

    /// Cifra los bloques en sitio (con AES-NI, de cuatro en cuatro).
    pub fn encrypt_blocks(&self, blocks: &mut [[u8; 16]]) {
        #[cfg(target_arch = "x86_64")]
        if self.ni {
            // SAFETY: `ni` solo es true si la CPU anuncia AES-NI y SSE2.
            unsafe { ni::encrypt_blocks(&self.round_keys, blocks) };
            return;
        }
        for b in blocks {
            self.encrypt_soft(b);
        }
    }

    pub fn encrypt_block(&self, block: &mut [u8; 16]) {
        self.encrypt_blocks(std::slice::from_mut(block));
    }
}

#[cfg(target_arch = "x86_64")]
mod ni {
    use std::arch::x86_64::*;

    #[target_feature(enable = "aes,sse2")]
    pub unsafe fn encrypt_blocks(round_keys: &[[u8; 16]], blocks: &mut [[u8; 16]]) {
        let keys: Vec<__m128i> = round_keys
            .iter()
            .map(|k| _mm_loadu_si128(k.as_ptr() as *const __m128i))
            .collect();
        let last = keys.len() - 1;
        let mut chunks = blocks.chunks_exact_mut(4);
        for group in &mut chunks {
            let mut s = [_mm_setzero_si128(); 4];
            for (i, b) in group.iter().enumerate() {
                s[i] = _mm_xor_si128(_mm_loadu_si128(b.as_ptr() as *const __m128i), keys[0]);
            }
            for k in &keys[1..last] {
                for v in s.iter_mut() {
                    *v = _mm_aesenc_si128(*v, *k);
                }
            }
            for (i, b) in group.iter_mut().enumerate() {
                _mm_storeu_si128(b.as_mut_ptr() as *mut __m128i, _mm_aesenclast_si128(s[i], keys[last]));
            }
        }
        for b in chunks.into_remainder() {
            let mut v = _mm_xor_si128(_mm_loadu_si128(b.as_ptr() as *const __m128i), keys[0]);
            for k in &keys[1..last] {
                v = _mm_aesenc_si128(v, *k);
            }
            _mm_storeu_si128(b.as_mut_ptr() as *mut __m128i, _mm_aesenclast_si128(v, keys[last]));
        }
    }

    /// Multiplicacion en GF(2^128) de GHASH con PCLMULQDQ (Intel, "Carry-Less
    /// Multiplication and Its Usage for Computing the GCM Mode", figura 5).
    /// Entradas y salida con los bytes invertidos.
    #[target_feature(enable = "pclmulqdq,sse2")]
    unsafe fn gfmul(a: __m128i, b: __m128i) -> __m128i {
        let mut tmp3 = _mm_clmulepi64_si128(a, b, 0x00);
        let mut tmp4 = _mm_clmulepi64_si128(a, b, 0x10);
        let mut tmp5 = _mm_clmulepi64_si128(a, b, 0x01);
        let mut tmp6 = _mm_clmulepi64_si128(a, b, 0x11);
        tmp4 = _mm_xor_si128(tmp4, tmp5);
        tmp5 = _mm_slli_si128(tmp4, 8);
        tmp4 = _mm_srli_si128(tmp4, 8);
        tmp3 = _mm_xor_si128(tmp3, tmp5);
        tmp6 = _mm_xor_si128(tmp6, tmp4);
        let mut tmp7 = _mm_srli_epi32(tmp3, 31);
        let mut tmp8 = _mm_srli_epi32(tmp6, 31);
        tmp3 = _mm_slli_epi32(tmp3, 1);
        tmp6 = _mm_slli_epi32(tmp6, 1);
        let mut tmp9 = _mm_srli_si128(tmp7, 12);
        tmp8 = _mm_slli_si128(tmp8, 4);
        tmp7 = _mm_slli_si128(tmp7, 4);
        tmp3 = _mm_or_si128(tmp3, tmp7);
        tmp6 = _mm_or_si128(tmp6, tmp8);
        tmp6 = _mm_or_si128(tmp6, tmp9);
        tmp7 = _mm_slli_epi32(tmp3, 31);
        tmp8 = _mm_slli_epi32(tmp3, 30);
        tmp9 = _mm_slli_epi32(tmp3, 25);
        tmp7 = _mm_xor_si128(tmp7, tmp8);
        tmp7 = _mm_xor_si128(tmp7, tmp9);
        tmp8 = _mm_srli_si128(tmp7, 4);
        tmp7 = _mm_slli_si128(tmp7, 12);
        tmp3 = _mm_xor_si128(tmp3, tmp7);
        let mut tmp2 = _mm_srli_epi32(tmp3, 1);
        tmp4 = _mm_srli_epi32(tmp3, 2);
        tmp5 = _mm_srli_epi32(tmp3, 7);
        tmp2 = _mm_xor_si128(tmp2, tmp4);
        tmp2 = _mm_xor_si128(tmp2, tmp5);
        tmp2 = _mm_xor_si128(tmp2, tmp8);
        tmp3 = _mm_xor_si128(tmp3, tmp2);
        _mm_xor_si128(tmp6, tmp3)
    }

    #[target_feature(enable = "pclmulqdq,ssse3,sse2")]
    pub unsafe fn ghash_blocks(h: &[u8; 16], y: &mut [u8; 16], data: &[u8]) {
        let swap = _mm_set_epi8(0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15);
        let hv = _mm_shuffle_epi8(_mm_loadu_si128(h.as_ptr() as *const __m128i), swap);
        let mut acc = _mm_shuffle_epi8(_mm_loadu_si128(y.as_ptr() as *const __m128i), swap);
        let mut chunks = data.chunks_exact(16);
        for block in &mut chunks {
            let x = _mm_shuffle_epi8(_mm_loadu_si128(block.as_ptr() as *const __m128i), swap);
            acc = gfmul(_mm_xor_si128(acc, x), hv);
        }
        let rest = chunks.remainder();
        if !rest.is_empty() {
            let mut last = [0u8; 16];
            last[..rest.len()].copy_from_slice(rest);
            let x = _mm_shuffle_epi8(_mm_loadu_si128(last.as_ptr() as *const __m128i), swap);
            acc = gfmul(_mm_xor_si128(acc, x), hv);
        }
        _mm_storeu_si128(y.as_mut_ptr() as *mut __m128i, _mm_shuffle_epi8(acc, swap));
    }
}

// ----------------------------------------------------------------- GHASH

#[derive(Clone)]
struct Ghash {
    h: [u8; 16],
    hv: u128,
    #[cfg(target_arch = "x86_64")]
    clmul: bool,
}

impl Ghash {
    fn new(h: [u8; 16]) -> Ghash {
        Ghash {
            h,
            hv: u128::from_be_bytes(h),
            #[cfg(target_arch = "x86_64")]
            clmul: std::arch::is_x86_feature_detected!("pclmulqdq") && std::arch::is_x86_feature_detected!("ssse3"),
        }
    }

    /// Multiplicacion de SP 800-38D (algoritmo 1) sin ramas sobre los datos.
    fn mul_soft(&self, x: u128) -> u128 {
        let mut z = 0u128;
        let mut v = self.hv;
        for i in 0..128 {
            let bit = (x >> (127 - i)) & 1;
            z ^= v & 0u128.wrapping_sub(bit);
            let lsb = v & 1;
            v = (v >> 1) ^ (0xE1u128 << 120 & 0u128.wrapping_sub(lsb));
        }
        z
    }

    /// Acumula `data` (rellenado con ceros hasta 16) en `y`.
    fn update(&self, y: &mut [u8; 16], data: &[u8]) {
        if data.is_empty() {
            return;
        }
        #[cfg(target_arch = "x86_64")]
        if self.clmul {
            // SAFETY: `clmul` solo es true si la CPU anuncia PCLMULQDQ y SSSE3.
            unsafe { ni::ghash_blocks(&self.h, y, data) };
            return;
        }
        let mut acc = u128::from_be_bytes(*y);
        for block in data.chunks(16) {
            let mut b = [0u8; 16];
            b[..block.len()].copy_from_slice(block);
            acc = self.mul_soft(acc ^ u128::from_be_bytes(b));
        }
        *y = acc.to_be_bytes();
    }
}

/// AES-GCM con nonce de 96 bits y etiqueta de 128.
#[derive(Clone)]
pub struct AesGcm {
    aes: Aes,
    ghash: Ghash,
}

impl AesGcm {
    pub fn new(key: &[u8]) -> AesGcm {
        let aes = Aes::new(key);
        let mut h = [0u8; 16];
        aes.encrypt_block(&mut h);
        AesGcm {
            aes,
            ghash: Ghash::new(h),
        }
    }

    fn ctr(&self, nonce: &[u8; 12], data: &mut [u8]) {
        let mut counter = 2u32;
        let mut blocks: Vec<[u8; 16]> = Vec::with_capacity(64);
        for chunk in data.chunks_mut(16 * 64) {
            blocks.clear();
            for _ in 0..chunk.len().div_ceil(16) {
                let mut b = [0u8; 16];
                b[..12].copy_from_slice(nonce);
                b[12..].copy_from_slice(&counter.to_be_bytes());
                counter = counter.wrapping_add(1);
                blocks.push(b);
            }
            self.aes.encrypt_blocks(&mut blocks);
            for (piece, ks) in chunk.chunks_mut(16).zip(&blocks) {
                for (b, k) in piece.iter_mut().zip(ks) {
                    *b ^= k;
                }
            }
        }
    }

    fn tag(&self, nonce: &[u8; 12], aad: &[u8], ciphertext: &[u8]) -> [u8; 16] {
        let mut y = [0u8; 16];
        self.ghash.update(&mut y, aad);
        self.ghash.update(&mut y, ciphertext);
        let mut lens = [0u8; 16];
        lens[..8].copy_from_slice(&((aad.len() as u64) * 8).to_be_bytes());
        lens[8..].copy_from_slice(&((ciphertext.len() as u64) * 8).to_be_bytes());
        self.ghash.update(&mut y, &lens);
        let mut j0 = [0u8; 16];
        j0[..12].copy_from_slice(nonce);
        j0[15] = 1;
        self.aes.encrypt_block(&mut j0);
        for (a, b) in y.iter_mut().zip(j0) {
            *a ^= b;
        }
        y
    }

    pub fn seal_in_place(&self, nonce: &[u8; 12], aad: &[u8], buf: &mut Vec<u8>) {
        self.ctr(nonce, buf);
        let tag = self.tag(nonce, aad, buf);
        buf.extend_from_slice(&tag);
    }

    pub fn open_in_place(&self, nonce: &[u8; 12], aad: &[u8], buf: &mut Vec<u8>) -> bool {
        if buf.len() < 16 {
            return false;
        }
        let split = buf.len() - 16;
        let tag = self.tag(nonce, aad, &buf[..split]);
        if !constant_time_eq(&tag, &buf[split..]) {
            return false;
        }
        buf.truncate(split);
        self.ctr(nonce, buf);
        true
    }
}

// -------------------------------------------------------------- ChaCha20

fn quarter(s: &mut [u32; 16], a: usize, b: usize, c: usize, d: usize) {
    s[a] = s[a].wrapping_add(s[b]);
    s[d] = (s[d] ^ s[a]).rotate_left(16);
    s[c] = s[c].wrapping_add(s[d]);
    s[b] = (s[b] ^ s[c]).rotate_left(12);
    s[a] = s[a].wrapping_add(s[b]);
    s[d] = (s[d] ^ s[a]).rotate_left(8);
    s[c] = s[c].wrapping_add(s[d]);
    s[b] = (s[b] ^ s[c]).rotate_left(7);
}

/// Bloque ChaCha20 de 64 bytes (RFC 8439 2.3).
pub fn chacha20_block(key: &[u8; 32], counter: u32, nonce: &[u8; 12]) -> [u8; 64] {
    let mut state = [0u32; 16];
    state[..4].copy_from_slice(&[0x61707865, 0x3320646e, 0x79622d32, 0x6b206574]);
    for i in 0..8 {
        state[4 + i] = u32::from_le_bytes([key[i * 4], key[i * 4 + 1], key[i * 4 + 2], key[i * 4 + 3]]);
    }
    state[12] = counter;
    for i in 0..3 {
        state[13 + i] = u32::from_le_bytes([nonce[i * 4], nonce[i * 4 + 1], nonce[i * 4 + 2], nonce[i * 4 + 3]]);
    }
    let mut w = state;
    for _ in 0..10 {
        quarter(&mut w, 0, 4, 8, 12);
        quarter(&mut w, 1, 5, 9, 13);
        quarter(&mut w, 2, 6, 10, 14);
        quarter(&mut w, 3, 7, 11, 15);
        quarter(&mut w, 0, 5, 10, 15);
        quarter(&mut w, 1, 6, 11, 12);
        quarter(&mut w, 2, 7, 8, 13);
        quarter(&mut w, 3, 4, 9, 14);
    }
    let mut out = [0u8; 64];
    for i in 0..16 {
        out[i * 4..i * 4 + 4].copy_from_slice(&w[i].wrapping_add(state[i]).to_le_bytes());
    }
    out
}

pub fn chacha20_xor(key: &[u8; 32], mut counter: u32, nonce: &[u8; 12], data: &mut [u8]) {
    for chunk in data.chunks_mut(64) {
        let ks = chacha20_block(key, counter, nonce);
        for (b, k) in chunk.iter_mut().zip(ks.iter()) {
            *b ^= k;
        }
        counter = counter.wrapping_add(1);
    }
}

// -------------------------------------------------------------- Poly1305

/// Poly1305 con limbs de 44/44/42 bits y productos de 128 (estilo donna-64).
pub struct Poly1305 {
    r: [u64; 3],
    h: [u64; 3],
    pad: [u64; 2],
    buf: [u8; 16],
    len: usize,
}

impl Poly1305 {
    pub fn new(key: &[u8; 32]) -> Poly1305 {
        let t0 = u64::from_le_bytes(key[0..8].try_into().unwrap());
        let t1 = u64::from_le_bytes(key[8..16].try_into().unwrap());
        let r = [
            t0 & 0xffc0fffffff,
            ((t0 >> 44) | (t1 << 20)) & 0xfffffc0ffff,
            (t1 >> 24) & 0x00ffffffc0f,
        ];
        Poly1305 {
            r,
            h: [0; 3],
            pad: [
                u64::from_le_bytes(key[16..24].try_into().unwrap()),
                u64::from_le_bytes(key[24..32].try_into().unwrap()),
            ],
            buf: [0; 16],
            len: 0,
        }
    }

    fn block(&mut self, m: &[u8; 16], hibit: u64) {
        let [r0, r1, r2] = self.r;
        let s1 = r1 * (5 << 2);
        let s2 = r2 * (5 << 2);
        let t0 = u64::from_le_bytes(m[0..8].try_into().unwrap());
        let t1 = u64::from_le_bytes(m[8..16].try_into().unwrap());
        let mut h0 = self.h[0] + (t0 & 0xfffffffffff);
        let mut h1 = self.h[1] + (((t0 >> 44) | (t1 << 20)) & 0xfffffffffff);
        let mut h2 = self.h[2] + (((t1 >> 24) & 0x3ffffffffff) | hibit);
        let m = |a: u64, b: u64| (a as u128) * (b as u128);
        let d0 = m(h0, r0) + m(h1, s2) + m(h2, s1);
        let mut d1 = m(h0, r1) + m(h1, r0) + m(h2, s2);
        let mut d2 = m(h0, r2) + m(h1, r1) + m(h2, r0);
        let mut c = (d0 >> 44) as u64;
        h0 = (d0 as u64) & 0xfffffffffff;
        d1 += c as u128;
        c = (d1 >> 44) as u64;
        h1 = (d1 as u64) & 0xfffffffffff;
        d2 += c as u128;
        c = (d2 >> 42) as u64;
        h2 = (d2 as u64) & 0x3ffffffffff;
        h0 += c * 5;
        c = h0 >> 44;
        h0 &= 0xfffffffffff;
        h1 += c;
        self.h = [h0, h1, h2];
    }

    pub fn update(&mut self, mut data: &[u8]) {
        if self.len > 0 {
            let take = (16 - self.len).min(data.len());
            self.buf[self.len..self.len + take].copy_from_slice(&data[..take]);
            self.len += take;
            data = &data[take..];
            if self.len < 16 {
                return;
            }
            let b = self.buf;
            self.block(&b, 1 << 40);
            self.len = 0;
        }
        let mut chunks = data.chunks_exact(16);
        for c in &mut chunks {
            self.block(c.try_into().unwrap(), 1 << 40);
        }
        let rest = chunks.remainder();
        self.buf[..rest.len()].copy_from_slice(rest);
        self.len = rest.len();
    }

    /// Rellena con ceros hasta multiplo de 16 (como pide el AEAD).
    fn pad16(&mut self) {
        if self.len > 0 {
            let zeros = [0u8; 16];
            let n = 16 - self.len;
            self.update(&zeros[..n]);
        }
    }

    pub fn finalize(mut self) -> [u8; 16] {
        if self.len > 0 {
            let mut b = [0u8; 16];
            b[..self.len].copy_from_slice(&self.buf[..self.len]);
            b[self.len] = 1;
            self.block(&b, 0);
        }
        let [mut h0, mut h1, mut h2] = self.h;
        let mut c = h1 >> 44;
        h1 &= 0xfffffffffff;
        h2 += c;
        c = h2 >> 42;
        h2 &= 0x3ffffffffff;
        h0 += c * 5;
        c = h0 >> 44;
        h0 &= 0xfffffffffff;
        h1 += c;
        c = h1 >> 44;
        h1 &= 0xfffffffffff;
        h2 += c;
        c = h2 >> 42;
        h2 &= 0x3ffffffffff;
        h0 += c * 5;
        c = h0 >> 44;
        h0 &= 0xfffffffffff;
        h1 += c;
        // h - p, elegido sin ramas.
        let mut g0 = h0 + 5;
        c = g0 >> 44;
        g0 &= 0xfffffffffff;
        let mut g1 = h1 + c;
        c = g1 >> 44;
        g1 &= 0xfffffffffff;
        let g2 = h2.wrapping_add(c).wrapping_sub(1 << 42);
        let mask = (g2 >> 63).wrapping_sub(1);
        h0 = (h0 & !mask) | (g0 & mask);
        h1 = (h1 & !mask) | (g1 & mask);
        h2 = (h2 & !mask) | (g2 & mask);
        let t0 = self.pad[0];
        let t1 = self.pad[1];
        h0 += t0 & 0xfffffffffff;
        c = h0 >> 44;
        h0 &= 0xfffffffffff;
        h1 += (((t0 >> 44) | (t1 << 20)) & 0xfffffffffff) + c;
        c = h1 >> 44;
        h1 &= 0xfffffffffff;
        h2 += ((t1 >> 24) & 0x3ffffffffff) + c;
        h2 &= 0x3ffffffffff;
        let a = h0 | (h1 << 44);
        let b = (h1 >> 20) | (h2 << 24);
        let mut out = [0u8; 16];
        out[..8].copy_from_slice(&a.to_le_bytes());
        out[8..].copy_from_slice(&b.to_le_bytes());
        out
    }
}

pub fn poly1305(key: &[u8; 32], data: &[u8]) -> [u8; 16] {
    let mut p = Poly1305::new(key);
    p.update(data);
    p.finalize()
}

#[derive(Clone)]
pub struct ChaCha20Poly1305 {
    key: [u8; 32],
}

impl ChaCha20Poly1305 {
    pub fn new(key: &[u8]) -> ChaCha20Poly1305 {
        let mut k = [0u8; 32];
        k.copy_from_slice(key);
        ChaCha20Poly1305 { key: k }
    }

    fn tag(&self, nonce: &[u8; 12], aad: &[u8], ciphertext: &[u8]) -> [u8; 16] {
        let block0 = chacha20_block(&self.key, 0, nonce);
        let mut otk = [0u8; 32];
        otk.copy_from_slice(&block0[..32]);
        let mut p = Poly1305::new(&otk);
        p.update(aad);
        p.pad16();
        p.update(ciphertext);
        p.pad16();
        let mut lens = [0u8; 16];
        lens[..8].copy_from_slice(&(aad.len() as u64).to_le_bytes());
        lens[8..].copy_from_slice(&(ciphertext.len() as u64).to_le_bytes());
        p.update(&lens);
        p.finalize()
    }

    pub fn seal_in_place(&self, nonce: &[u8; 12], aad: &[u8], buf: &mut Vec<u8>) {
        chacha20_xor(&self.key, 1, nonce, buf);
        let tag = self.tag(nonce, aad, buf);
        buf.extend_from_slice(&tag);
    }

    pub fn open_in_place(&self, nonce: &[u8; 12], aad: &[u8], buf: &mut Vec<u8>) -> bool {
        if buf.len() < 16 {
            return false;
        }
        let split = buf.len() - 16;
        let tag = self.tag(nonce, aad, &buf[..split]);
        if !constant_time_eq(&tag, &buf[split..]) {
            return false;
        }
        buf.truncate(split);
        chacha20_xor(&self.key, 1, nonce, buf);
        true
    }
}

// ------------------------------------------------------------------ AEAD

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum AeadAlg {
    Aes128Gcm,
    Aes256Gcm,
    ChaCha20Poly1305,
}

impl AeadAlg {
    pub fn key_len(self) -> usize {
        match self {
            AeadAlg::Aes128Gcm => 16,
            _ => 32,
        }
    }

    pub const NONCE_LEN: usize = 12;
    pub const TAG_LEN: usize = 16;

    pub fn name(self) -> &'static str {
        match self {
            AeadAlg::Aes128Gcm => "aes-128-gcm",
            AeadAlg::Aes256Gcm => "aes-256-gcm",
            AeadAlg::ChaCha20Poly1305 => "chacha20-poly1305",
        }
    }
}

/// `true` si AES-GCM corre con instrucciones de la CPU (tiempo constante).
pub fn aes_is_hardware_accelerated() -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        std::arch::is_x86_feature_detected!("aes") && std::arch::is_x86_feature_detected!("pclmulqdq")
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        false
    }
}

/// Clave AEAD lista para sellar/abrir.
#[derive(Clone)]
pub enum Aead {
    Gcm(Box<AesGcm>),
    ChaCha(ChaCha20Poly1305),
}

impl Aead {
    pub fn new(alg: AeadAlg, key: &[u8]) -> Aead {
        assert_eq!(key.len(), alg.key_len(), "wrong AEAD key length");
        match alg {
            AeadAlg::ChaCha20Poly1305 => Aead::ChaCha(ChaCha20Poly1305::new(key)),
            _ => Aead::Gcm(Box::new(AesGcm::new(key))),
        }
    }

    /// Cifra `buf` y le anade la etiqueta.
    pub fn seal_in_place(&self, nonce: &[u8; 12], aad: &[u8], buf: &mut Vec<u8>) {
        match self {
            Aead::Gcm(g) => g.seal_in_place(nonce, aad, buf),
            Aead::ChaCha(c) => c.seal_in_place(nonce, aad, buf),
        }
    }

    /// Verifica y descifra; `false` (y `buf` intacto) si la etiqueta no cuadra.
    pub fn open_in_place(&self, nonce: &[u8; 12], aad: &[u8], buf: &mut Vec<u8>) -> bool {
        match self {
            Aead::Gcm(g) => g.open_in_place(nonce, aad, buf),
            Aead::ChaCha(c) => c.open_in_place(nonce, aad, buf),
        }
    }

    pub fn seal(&self, nonce: &[u8; 12], aad: &[u8], plaintext: &[u8]) -> Vec<u8> {
        let mut buf = Vec::with_capacity(plaintext.len() + 16);
        buf.extend_from_slice(plaintext);
        self.seal_in_place(nonce, aad, &mut buf);
        buf
    }

    pub fn open(&self, nonce: &[u8; 12], aad: &[u8], sealed: &[u8]) -> Option<Vec<u8>> {
        let mut buf = sealed.to_vec();
        self.open_in_place(nonce, aad, &mut buf).then_some(buf)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::crypto::hex;

    fn unhex(s: &str) -> Vec<u8> {
        let s: String = s.split_whitespace().collect();
        (0..s.len())
            .step_by(2)
            .map(|i| u8::from_str_radix(&s[i..i + 2], 16).unwrap())
            .collect()
    }

    #[test]
    fn aes_block_vectors_soft_and_hw() {
        // FIPS-197 apendice C.
        let pt: [u8; 16] = unhex("00112233445566778899aabbccddeeff").try_into().unwrap();
        for (key, ct) in [
            ("000102030405060708090a0b0c0d0e0f", "69c4e0d86a7b0430d8cdb78070b4c55a"),
            (
                "000102030405060708090a0b0c0d0e0f101112131415161718191a1b1c1d1e1f",
                "8ea2b7ca516745bfeafc49904b496089",
            ),
        ] {
            let aes = Aes::new(&unhex(key));
            let mut b = pt;
            aes.encrypt_soft(&mut b);
            assert_eq!(hex(&b), ct);
            let mut many = [pt; 6];
            aes.encrypt_blocks(&mut many);
            assert!(many.iter().all(|x| hex(x) == ct));
        }
    }

    #[test]
    fn gcm_vectors() {
        // GCM spec (McGrew/Viega) casos 4 y 16.
        let cases = [
            (
                "feffe9928665731c6d6a8f9467308308",
                "cafebabefacedbaddecaf888",
                "d9313225f88406e5a55909c5aff5269a86a7a9531534f7da2e4c303d8a318a721c3c0c95956809532fcf0e2449a6b525b16aedf5aa0de657ba637b39",
                "feedfacedeadbeeffeedfacedeadbeefabaddad2",
                "42831ec2217774244b7221b784d0d49ce3aa212f2c02a4e035c17e2329aca12e21d514b25466931c7d8f6a5aac84aa051ba30b396a0aac973d58e091",
                "5bc94fbc3221a5db94fae95ae7121a47",
            ),
            (
                "feffe9928665731c6d6a8f9467308308feffe9928665731c6d6a8f9467308308",
                "cafebabefacedbaddecaf888",
                "d9313225f88406e5a55909c5aff5269a86a7a9531534f7da2e4c303d8a318a721c3c0c95956809532fcf0e2449a6b525b16aedf5aa0de657ba637b39",
                "feedfacedeadbeeffeedfacedeadbeefabaddad2",
                "522dc1f099567d07f47f37a32a84427d643a8cdcbfe5c0c97598a2bd2555d1aa8cb08e48590dbb3da7b08b1056828838c5f61e6393ba7a0abcc9f662",
                "76fc6ece0f4e1768cddf8853bb2d551b",
            ),
        ];
        for (k, iv, pt, aad, ct, tag) in cases {
            let alg = if k.len() == 32 {
                AeadAlg::Aes128Gcm
            } else {
                AeadAlg::Aes256Gcm
            };
            let aead = Aead::new(alg, &unhex(k));
            let nonce: [u8; 12] = unhex(iv).try_into().unwrap();
            let sealed = aead.seal(&nonce, &unhex(aad), &unhex(pt));
            assert_eq!(hex(&sealed), format!("{ct}{tag}"));
            assert_eq!(aead.open(&nonce, &unhex(aad), &sealed).unwrap(), unhex(pt));
            let mut bad = sealed.clone();
            bad[3] ^= 1;
            assert!(aead.open(&nonce, &unhex(aad), &bad).is_none());
        }
        // El GHASH software coincide con el de PCLMULQDQ en datos largos.
        let g = AesGcm::new(&[7u8; 16]);
        let data: Vec<u8> = (0..1000u32).map(|i| (i * 31) as u8).collect();
        let mut fast = [0u8; 16];
        g.ghash.update(&mut fast, &data);
        let mut soft = 0u128;
        for block in data.chunks(16) {
            let mut b = [0u8; 16];
            b[..block.len()].copy_from_slice(block);
            soft = g.ghash.mul_soft(soft ^ u128::from_be_bytes(b));
        }
        assert_eq!(fast, soft.to_be_bytes());
    }

    #[test]
    fn chacha20_poly1305_rfc8439() {
        // 2.5.2 Poly1305.
        let key: [u8; 32] = unhex("85d6be7857556d337f4452fe42d506a80103808afb0db2fd4abff6af4149f51b")
            .try_into()
            .unwrap();
        assert_eq!(
            hex(&poly1305(&key, b"Cryptographic Forum Research Group")),
            "a8061dc1305136c6c22b8baf0c0127a9"
        );
        // 2.8.2 AEAD.
        let key = unhex("808182838485868788898a8b8c8d8e8f909192939495969798999a9b9c9d9e9f");
        let nonce: [u8; 12] = unhex("070000004041424344454647").try_into().unwrap();
        let aad = unhex("50515253c0c1c2c3c4c5c6c7");
        let pt = b"Ladies and Gentlemen of the class of '99: If I could offer you only one tip for the future, sunscreen would be it.";
        let aead = Aead::new(AeadAlg::ChaCha20Poly1305, &key);
        let sealed = aead.seal(&nonce, &aad, pt);
        assert_eq!(
            hex(&sealed),
            "d31a8d34648e60db7b86afbc53ef7ec2a4aded51296e08fea9e2b5a736ee62d63dbea45e8ca9671282fafb69da92728b1a71de0a9e060b2905d6a5b67ecd3b3692ddbd7f2d778b8c9803aee328091b58fab324e4fad675945585808b4831d7bc3ff4def08e4b7a9de576d26586cec64b6116\
             1ae10b594f09e26a7e902ecbd0600691"
        );
        assert_eq!(aead.open(&nonce, &aad, &sealed).unwrap(), pt.to_vec());
        assert!(aead.open(&nonce, b"otro", &sealed).is_none());
    }
}
