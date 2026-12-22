//! BLAKE2b (RFC 7693) en streaming, con tamaño de salida de 1 a 64 bytes y
//! clave opcional, igual que `hashlib.blake2b(digest_size=..., key=...)`.
//!
//! ```
//! use wsbuilder::blake2::Blake2b;
//! let digest = Blake2b::digest(b"abc", 8);
//! assert_eq!(digest.len(), 8);
//! ```

const IV: [u64; 8] = [
    0x6a09e667f3bcc908,
    0xbb67ae8584caa73b,
    0x3c6ef372fe94f82b,
    0xa54ff53a5f1d36f1,
    0x510e527fade682d1,
    0x9b05688c2b3e6c1f,
    0x1f83d9abfb41bd6b,
    0x5be0cd19137e2179,
];

const SIGMA: [[usize; 16]; 12] = [
    [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15],
    [14, 10, 4, 8, 9, 15, 13, 6, 1, 12, 0, 2, 11, 7, 5, 3],
    [11, 8, 12, 0, 5, 2, 15, 13, 10, 14, 3, 6, 7, 1, 9, 4],
    [7, 9, 3, 1, 13, 12, 11, 14, 2, 6, 5, 10, 4, 0, 15, 8],
    [9, 0, 5, 7, 2, 4, 10, 15, 14, 1, 11, 12, 6, 8, 3, 13],
    [2, 12, 6, 10, 0, 11, 8, 3, 4, 13, 7, 5, 15, 14, 1, 9],
    [12, 5, 1, 15, 14, 13, 4, 10, 0, 7, 6, 3, 9, 2, 8, 11],
    [13, 11, 7, 14, 12, 1, 3, 9, 5, 0, 15, 4, 8, 6, 2, 10],
    [6, 15, 14, 9, 11, 3, 0, 8, 12, 2, 13, 7, 1, 4, 10, 5],
    [10, 2, 8, 4, 7, 6, 1, 5, 15, 11, 9, 14, 3, 12, 13, 0],
    [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15],
    [14, 10, 4, 8, 9, 15, 13, 6, 1, 12, 0, 2, 11, 7, 5, 3],
];

/// Estado de BLAKE2b.
#[derive(Clone)]
pub struct Blake2b {
    h: [u64; 8],
    t: u128,
    buf: [u8; 128],
    buf_len: usize,
    out_len: usize,
}

impl std::fmt::Debug for Blake2b {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Blake2b")
            .field("digest_size", &self.out_len)
            .finish_non_exhaustive()
    }
}

#[inline(always)]
fn g(v: &mut [u64; 16], a: usize, b: usize, c: usize, d: usize, x: u64, y: u64) {
    v[a] = v[a].wrapping_add(v[b]).wrapping_add(x);
    v[d] = (v[d] ^ v[a]).rotate_right(32);
    v[c] = v[c].wrapping_add(v[d]);
    v[b] = (v[b] ^ v[c]).rotate_right(24);
    v[a] = v[a].wrapping_add(v[b]).wrapping_add(y);
    v[d] = (v[d] ^ v[a]).rotate_right(16);
    v[c] = v[c].wrapping_add(v[d]);
    v[b] = (v[b] ^ v[c]).rotate_right(63);
}

impl Blake2b {
    /// Hash sin clave de `digest_size` bytes (1..=64).
    ///
    /// # Panics
    /// Si `digest_size` está fuera de 1..=64.
    pub fn new(digest_size: usize) -> Blake2b {
        Blake2b::with_key(digest_size, &[])
    }

    /// Hash con clave (hasta 64 bytes) de `digest_size` bytes (1..=64).
    ///
    /// # Panics
    /// Si `digest_size` está fuera de 1..=64 o la clave pasa de 64 bytes.
    pub fn with_key(digest_size: usize, key: &[u8]) -> Blake2b {
        assert!((1..=64).contains(&digest_size), "digest_size must be between 1 and 64");
        assert!(key.len() <= 64, "maximum key length is 64 bytes");
        let mut h = IV;
        h[0] ^= 0x0101_0000 ^ ((key.len() as u64) << 8) ^ digest_size as u64;
        let mut state = Blake2b {
            h,
            t: 0,
            buf: [0; 128],
            buf_len: 0,
            out_len: digest_size,
        };
        if !key.is_empty() {
            state.buf[..key.len()].copy_from_slice(key);
            state.buf_len = 128;
        }
        state
    }

    fn compress(&mut self, block: &[u8; 128], last: bool) {
        let mut m = [0u64; 16];
        for (i, word) in m.iter_mut().enumerate() {
            *word = u64::from_le_bytes(block[i * 8..i * 8 + 8].try_into().unwrap());
        }
        let mut v = [0u64; 16];
        v[..8].copy_from_slice(&self.h);
        v[8..].copy_from_slice(&IV);
        v[12] ^= self.t as u64;
        v[13] ^= (self.t >> 64) as u64;
        if last {
            v[14] = !v[14];
        }
        for s in &SIGMA {
            g(&mut v, 0, 4, 8, 12, m[s[0]], m[s[1]]);
            g(&mut v, 1, 5, 9, 13, m[s[2]], m[s[3]]);
            g(&mut v, 2, 6, 10, 14, m[s[4]], m[s[5]]);
            g(&mut v, 3, 7, 11, 15, m[s[6]], m[s[7]]);
            g(&mut v, 0, 5, 10, 15, m[s[8]], m[s[9]]);
            g(&mut v, 1, 6, 11, 12, m[s[10]], m[s[11]]);
            g(&mut v, 2, 7, 8, 13, m[s[12]], m[s[13]]);
            g(&mut v, 3, 4, 9, 14, m[s[14]], m[s[15]]);
        }
        for i in 0..8 {
            self.h[i] ^= v[i] ^ v[i + 8];
        }
    }

    /// Añade datos.
    pub fn update(&mut self, mut data: &[u8]) {
        while !data.is_empty() {
            if self.buf_len == 128 {
                // El último bloque se comprime en `finalize`, con la marca final.
                self.t += 128;
                let block = self.buf;
                self.compress(&block, false);
                self.buf_len = 0;
            }
            let take = (128 - self.buf_len).min(data.len());
            self.buf[self.buf_len..self.buf_len + take].copy_from_slice(&data[..take]);
            self.buf_len += take;
            data = &data[take..];
        }
    }

    /// Devuelve el resumen (`digest_size` bytes).
    pub fn finalize(mut self) -> Vec<u8> {
        self.t += self.buf_len as u128;
        self.buf[self.buf_len..].fill(0);
        let block = self.buf;
        self.compress(&block, true);
        let mut out = Vec::with_capacity(64);
        for word in self.h {
            out.extend_from_slice(&word.to_le_bytes());
        }
        out.truncate(self.out_len);
        out
    }

    /// Resumen de una vez.
    pub fn digest(data: &[u8], digest_size: usize) -> Vec<u8> {
        let mut state = Blake2b::new(digest_size);
        state.update(data);
        state.finalize()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn hex(bytes: &[u8]) -> String {
        bytes.iter().map(|b| format!("{b:02x}")).collect()
    }

    #[test]
    fn rfc7693_and_reference_vectors() {
        assert_eq!(
            hex(&Blake2b::digest(b"abc", 64)),
            "ba80a53f981c4d0d6a2797b69f12f6e94c212f14685ac4b74b12bb6fdbffa2d1\
             7d87c5392aab792dc252d5de4533cc9518d38aa8dbf1925ab92386edd4009923"
        );
        // hashlib.blake2b(b"", digest_size=8).hexdigest()
        assert_eq!(hex(&Blake2b::digest(b"", 8)), "e4a6a0577479b2b4");
        // hashlib.blake2b(b"a"*300, digest_size=32, key=b"k").hexdigest()
        let mut keyed = Blake2b::with_key(32, b"k");
        keyed.update(&[b'a'; 100]);
        keyed.update(&[b'a'; 200]);
        assert_eq!(
            hex(&keyed.finalize()),
            "8c9f2ea1a4bb1316608f3a3f8156f79ef15d55fdc6b2348254984d8172295114"
        );
        assert_eq!(
            hex(&Blake2b::digest(&[b'a'; 128], 16)),
            "1271d28e731afb57bdfba6bdaf3501be"
        );
    }
}
