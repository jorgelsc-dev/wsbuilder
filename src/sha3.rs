//! SHA-3 y SHAKE (FIPS 202): la permutacion Keccak-f\[1600\] con esponja.
//!
//! ML-KEM y ML-DSA la usan para todo (G, H, J, PRF, muestreo de matrices),
//! asi que el XOF admite exprimir en varias llamadas.

const RC: [u64; 24] = [
    0x0000_0000_0000_0001,
    0x0000_0000_0000_8082,
    0x8000_0000_0000_808a,
    0x8000_0000_8000_8000,
    0x0000_0000_0000_808b,
    0x0000_0000_8000_0001,
    0x8000_0000_8000_8081,
    0x8000_0000_0000_8009,
    0x0000_0000_0000_008a,
    0x0000_0000_0000_0088,
    0x0000_0000_8000_8009,
    0x0000_0000_8000_000a,
    0x0000_0000_8000_808b,
    0x8000_0000_0000_008b,
    0x8000_0000_0000_8089,
    0x8000_0000_0000_8003,
    0x8000_0000_0000_8002,
    0x8000_0000_0000_0080,
    0x0000_0000_0000_800a,
    0x8000_0000_8000_000a,
    0x8000_0000_8000_8081,
    0x8000_0000_0000_8080,
    0x0000_0000_8000_0001,
    0x8000_0000_8000_8008,
];

/// Rotaciones (rho) en el orden del recorrido pi.
const RHO: [u32; 24] = [
    1, 3, 6, 10, 15, 21, 28, 36, 45, 55, 2, 14, 27, 41, 56, 8, 25, 43, 62, 18, 39, 61, 20, 44,
];
const PI: [usize; 24] = [
    10, 7, 11, 17, 18, 3, 5, 16, 8, 21, 24, 4, 15, 23, 19, 13, 12, 2, 20, 14, 22, 9, 6, 1,
];

/// Keccak-f\[1600\] sobre 25 palabras little-endian.
pub fn keccak_f(a: &mut [u64; 25]) {
    for rc in RC {
        // theta
        let mut c = [0u64; 5];
        for x in 0..5 {
            c[x] = a[x] ^ a[x + 5] ^ a[x + 10] ^ a[x + 15] ^ a[x + 20];
        }
        for x in 0..5 {
            let d = c[(x + 4) % 5] ^ c[(x + 1) % 5].rotate_left(1);
            for y in 0..5 {
                a[5 * y + x] ^= d;
            }
        }
        // rho + pi
        let mut last = a[1];
        for i in 0..24 {
            let j = PI[i];
            let tmp = a[j];
            a[j] = last.rotate_left(RHO[i]);
            last = tmp;
        }
        // chi
        for y in 0..5 {
            let row = [a[5 * y], a[5 * y + 1], a[5 * y + 2], a[5 * y + 3], a[5 * y + 4]];
            for x in 0..5 {
                a[5 * y + x] = row[x] ^ (!row[(x + 1) % 5] & row[(x + 2) % 5]);
            }
        }
        // iota
        a[0] ^= rc;
    }
}

/// Esponja Keccak: absorbe con `update`, exprime con `squeeze` (XOF) o
/// `finalize` (hash de longitud fija).
#[derive(Clone)]
pub struct Keccak {
    state: [u64; 25],
    rate: usize,
    pos: usize,
    domain: u8,
    squeezing: bool,
}

impl Keccak {
    fn new(rate: usize, domain: u8) -> Keccak {
        Keccak {
            state: [0; 25],
            rate,
            pos: 0,
            domain,
            squeezing: false,
        }
    }

    pub fn sha3_256() -> Keccak {
        Keccak::new(136, 0x06)
    }

    pub fn sha3_512() -> Keccak {
        Keccak::new(72, 0x06)
    }

    pub fn shake128() -> Keccak {
        Keccak::new(168, 0x1f)
    }

    pub fn shake256() -> Keccak {
        Keccak::new(136, 0x1f)
    }

    #[inline(always)]
    fn xor_byte(&mut self, pos: usize, byte: u8) {
        self.state[pos / 8] ^= (byte as u64) << (8 * (pos % 8));
    }

    pub fn update(&mut self, mut data: &[u8]) -> &mut Keccak {
        assert!(!self.squeezing, "Keccak: update after squeeze");
        // Bloques completos palabra a palabra cuando la posicion esta alineada.
        while !data.is_empty() {
            if self.pos % 8 == 0 && data.len() >= 8 && self.pos + 8 <= self.rate {
                let word = u64::from_le_bytes(data[..8].try_into().unwrap());
                self.state[self.pos / 8] ^= word;
                self.pos += 8;
                data = &data[8..];
            } else {
                self.xor_byte(self.pos, data[0]);
                self.pos += 1;
                data = &data[1..];
            }
            if self.pos == self.rate {
                keccak_f(&mut self.state);
                self.pos = 0;
            }
        }
        self
    }

    fn pad(&mut self) {
        self.xor_byte(self.pos, self.domain);
        self.xor_byte(self.rate - 1, 0x80);
        keccak_f(&mut self.state);
        self.pos = 0;
        self.squeezing = true;
    }

    /// Exprime `out.len()` bytes; puede llamarse varias veces (XOF).
    pub fn squeeze(&mut self, out: &mut [u8]) {
        if !self.squeezing {
            self.pad();
        }
        for byte in out.iter_mut() {
            if self.pos == self.rate {
                keccak_f(&mut self.state);
                self.pos = 0;
            }
            *byte = (self.state[self.pos / 8] >> (8 * (self.pos % 8))) as u8;
            self.pos += 1;
        }
    }

    pub fn squeeze_vec(&mut self, len: usize) -> Vec<u8> {
        let mut out = vec![0u8; len];
        self.squeeze(&mut out);
        out
    }
}

pub fn sha3_256(data: &[u8]) -> [u8; 32] {
    let mut out = [0u8; 32];
    Keccak::sha3_256().update(data).squeeze(&mut out);
    out
}

pub fn sha3_512(data: &[u8]) -> [u8; 64] {
    let mut out = [0u8; 64];
    Keccak::sha3_512().update(data).squeeze(&mut out);
    out
}

pub fn shake128(data: &[u8], len: usize) -> Vec<u8> {
    Keccak::shake128().update(data).squeeze_vec(len)
}

pub fn shake256(data: &[u8], len: usize) -> Vec<u8> {
    Keccak::shake256().update(data).squeeze_vec(len)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::crypto::hex;

    #[test]
    fn fips202_vectors() {
        assert_eq!(
            hex(&sha3_256(b"")),
            "a7ffc6f8bf1ed76651c14756a061d662f580ff4de43b49fa82d80a4b80f8434a"
        );
        assert_eq!(
            hex(&sha3_256(b"abc")),
            "3a985da74fe225b2045c172d6bd390bd855f086e3e9d525b46bfe24511431532"
        );
        assert_eq!(
            hex(&sha3_512(b"abc")),
            "b751850b1a57168a5693cd924b6b096e08f621827444f70d884f5d0240d2712e\
             10e116e9192af3c91a7ec57647e3934057340b4cf408d5a56592f8274eec53f0"
        );
        assert_eq!(
            hex(&shake128(b"", 32)),
            "7f9c2ba4e88f827d616045507605853ed73b8093f6efbc88eb1a6eacfa66ef26"
        );
        assert_eq!(
            hex(&shake256(b"", 32)),
            "46b9dd2b0ba88d13233b3feb743eeb243fcd52ea62b81b82b50c27646ed5762f"
        );
    }

    #[test]
    fn split_updates_and_squeezes_match() {
        let data: Vec<u8> = (0..1000u32).map(|i| (i * 7) as u8).collect();
        let whole = shake128(&data, 600);
        let mut k = Keccak::shake128();
        for chunk in data.chunks(13) {
            k.update(chunk);
        }
        let mut parts = vec![0u8; 600];
        let (a, b) = parts.split_at_mut(171);
        k.squeeze(a);
        k.squeeze(b);
        assert_eq!(whole, parts);
        // Bloques justo del tamano de la tasa (SHA3-256: 136 bytes).
        let block = vec![0x61u8; 136];
        let mut k = Keccak::sha3_256();
        k.update(&block[..100]).update(&block[100..]);
        let mut out = [0u8; 32];
        k.squeeze(&mut out);
        assert_eq!(out, sha3_256(&block));
    }
}
