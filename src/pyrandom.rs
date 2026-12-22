//! Generador pseudoaleatorio Mersenne Twister MT19937 con semilla entera.
//!
//! La misma semilla da siempre la misma secuencia en `random()`, `uniform()`,
//! `gauss()`, `getrandbits()`, `randbelow`, `shuffle()` y `choices()`; es el
//! algoritmo de referencia de MT19937 (`init_by_array`, 53 bits por flotante).
//! Asi una red entrenada con `seed=7` parte siempre de los mismos pesos. No es
//! criptografico.

const N: usize = 624;
const M: usize = 397;
const MATRIX_A: u32 = 0x9908_b0df;
const UPPER_MASK: u32 = 0x8000_0000;
const LOWER_MASK: u32 = 0x7fff_ffff;

/// Generador MT19937 con semilla entera.
#[derive(Clone)]
pub struct PyRandom {
    state: [u32; N],
    index: usize,
    gauss_next: Option<f64>,
}

impl std::fmt::Debug for PyRandom {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("PyRandom").field("index", &self.index).finish()
    }
}

impl PyRandom {
    /// `random.Random(seed)`; `None` siembra con bytes del sistema.
    pub fn new(seed: Option<u64>) -> PyRandom {
        match seed {
            Some(s) => PyRandom::from_seed(s),
            None => {
                let mut bytes = vec![0u8; N * 4];
                crate::crypto::random_bytes(&mut bytes);
                let key: Vec<u32> = bytes
                    .chunks_exact(4)
                    .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                    .collect();
                PyRandom::from_key(&key)
            }
        }
    }

    /// Semilla entera (se usa su valor absoluto).
    pub fn from_seed(seed: u64) -> PyRandom {
        let mut key = vec![seed as u32];
        if seed >> 32 != 0 {
            key.push((seed >> 32) as u32);
        }
        PyRandom::from_key(&key)
    }

    /// Semilla con signo, como `random.Random(-5)` (= 5).
    pub fn from_i64(seed: i64) -> PyRandom {
        PyRandom::from_seed(seed.unsigned_abs())
    }

    fn init_genrand(s: u32) -> [u32; N] {
        let mut mt = [0u32; N];
        mt[0] = s;
        for i in 1..N {
            mt[i] = 1_812_433_253u32
                .wrapping_mul(mt[i - 1] ^ (mt[i - 1] >> 30))
                .wrapping_add(i as u32);
        }
        mt
    }

    fn from_key(key: &[u32]) -> PyRandom {
        let mut mt = PyRandom::init_genrand(19_650_218);
        let mut i = 1usize;
        let mut j = 0usize;
        let key_len = key.len().max(1);
        let key_at = |j: usize| key.get(j).copied().unwrap_or(0);
        let mut k = N.max(key_len);
        while k > 0 {
            mt[i] = (mt[i] ^ (mt[i - 1] ^ (mt[i - 1] >> 30)).wrapping_mul(1_664_525))
                .wrapping_add(key_at(j))
                .wrapping_add(j as u32);
            i += 1;
            j += 1;
            if i >= N {
                mt[0] = mt[N - 1];
                i = 1;
            }
            if j >= key_len {
                j = 0;
            }
            k -= 1;
        }
        k = N - 1;
        while k > 0 {
            mt[i] = (mt[i] ^ (mt[i - 1] ^ (mt[i - 1] >> 30)).wrapping_mul(1_566_083_941)).wrapping_sub(i as u32);
            i += 1;
            if i >= N {
                mt[0] = mt[N - 1];
                i = 1;
            }
            k -= 1;
        }
        mt[0] = 0x8000_0000;
        PyRandom {
            state: mt,
            index: N,
            gauss_next: None,
        }
    }

    fn twist(&mut self) {
        let mt = &mut self.state;
        for kk in 0..N {
            let y = (mt[kk] & UPPER_MASK) | (mt[(kk + 1) % N] & LOWER_MASK);
            let mag = if y & 1 == 1 { MATRIX_A } else { 0 };
            mt[kk] = mt[(kk + M) % N] ^ (y >> 1) ^ mag;
        }
        self.index = 0;
    }

    /// 32 bits aleatorios (`genrand_uint32`).
    pub fn next_u32(&mut self) -> u32 {
        if self.index >= N {
            self.twist();
        }
        let mut y = self.state[self.index];
        self.index += 1;
        y ^= y >> 11;
        y ^= (y << 7) & 0x9d2c_5680;
        y ^= (y << 15) & 0xefc6_0000;
        y ^= y >> 18;
        y
    }

    /// Un float en [0, 1) con 53 bits.
    pub fn random(&mut self) -> f64 {
        let a = f64::from(self.next_u32() >> 5);
        let b = f64::from(self.next_u32() >> 6);
        (a * 67_108_864.0 + b) * (1.0 / 9_007_199_254_740_992.0)
    }

    pub fn uniform(&mut self, a: f64, b: f64) -> f64 {
        a + (b - a) * self.random()
    }

    /// Normal con Box-Muller, guardando el segundo valor para la siguiente llamada.
    pub fn gauss(&mut self, mu: f64, sigma: f64) -> f64 {
        let z = match self.gauss_next.take() {
            Some(z) => z,
            None => {
                let x2pi = self.random() * std::f64::consts::TAU;
                let g2rad = (-2.0 * (1.0 - self.random()).ln()).sqrt();
                self.gauss_next = Some(x2pi.sin() * g2rad);
                x2pi.cos() * g2rad
            }
        };
        mu + z * sigma
    }

    /// `getrandbits(k)` para `k` de 0 a 64.
    pub fn getrandbits(&mut self, k: u32) -> u64 {
        match k {
            0 => 0,
            1..=32 => u64::from(self.next_u32() >> (32 - k)),
            _ => {
                let low = u64::from(self.next_u32());
                let high = u64::from(self.next_u32() >> (64 - k));
                low | (high << 32)
            }
        }
    }

    /// Entero en [0, n) sin sesgo (`_randbelow`); `n` debe ser > 0.
    pub fn randbelow(&mut self, n: u64) -> u64 {
        if n <= 1 {
            return 0;
        }
        let k = 64 - n.leading_zeros();
        loop {
            let r = self.getrandbits(k);
            if r < n {
                return r;
            }
        }
    }

    /// `randrange(a, b)`.
    pub fn randrange(&mut self, a: i64, b: i64) -> i64 {
        if b <= a {
            return a;
        }
        a + self.randbelow((b - a) as u64) as i64
    }

    /// Fisher-Yates del ultimo al primero.
    pub fn shuffle<T>(&mut self, items: &mut [T]) {
        for i in (1..items.len()).rev() {
            let j = self.randbelow(i as u64 + 1) as usize;
            items.swap(i, j);
        }
    }

    /// Indice elegido con probabilidad proporcional a `weights`
    /// (`choices(range(len(w)), weights=w)[0]`). `None` si no suman > 0.
    pub fn choice_weighted(&mut self, weights: &[f64]) -> Option<usize> {
        let mut cumulative = Vec::with_capacity(weights.len());
        let mut total = 0.0;
        for w in weights {
            total += w;
            cumulative.push(total);
        }
        if weights.is_empty() || !total.is_finite() || total <= 0.0 {
            return None;
        }
        let x = self.random() * total;
        let hi = weights.len() - 1;
        // bisect_right(cumulative, x, 0, hi)
        let (mut lo, mut hi) = (0usize, hi);
        while lo < hi {
            let mid = (lo + hi) / 2;
            if x < cumulative[mid] {
                hi = mid;
            } else {
                lo = mid + 1;
            }
        }
        Some(lo)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn matches_reference_sequence() {
        // Secuencia de referencia de MT19937 con la semilla 42.
        let mut r = PyRandom::from_seed(42);
        assert_eq!(r.random(), 0.6394267984578837);
        assert_eq!(r.random(), 0.025010755222666936);
        let mut r = PyRandom::from_seed(0);
        assert_eq!(r.random(), 0.8444218515250481);
        // random.Random(7): shuffle(list(range(10)))
        let mut r = PyRandom::from_seed(7);
        let mut v: Vec<u32> = (0..10).collect();
        r.shuffle(&mut v);
        assert_eq!(v, [8, 3, 1, 4, 7, 0, 9, 6, 2, 5]);
        // random.Random(1): gauss(0, 1) x2, uniform(-1, 1)
        let mut r = PyRandom::from_seed(1);
        assert_eq!(r.gauss(0.0, 1.0), 1.2881847531554629);
        assert_eq!(r.gauss(0.0, 1.0), 1.449445608699771);
        assert_eq!(r.uniform(-1.0, 1.0), 0.5275492379532281);
        // Semilla de mas de 32 bits.
        let mut r = PyRandom::from_seed(1 << 40);
        assert_eq!(r.random(), 0.1036394562812375);
        // choices(range(4), weights=[1, 2, 3, 4])[0] con Random(3)
        let mut r = PyRandom::from_seed(3);
        assert_eq!(r.choice_weighted(&[1.0, 2.0, 3.0, 4.0]), Some(1));
        let mut r = PyRandom::from_seed(9);
        let v: Vec<i64> = (0..5).map(|_| r.randrange(0, 1000)).collect();
        assert_eq!(v, [474, 627, 382, 273, 141]);
        assert_eq!(r.getrandbits(40), 949_987_258_887);
        assert_eq!(r.getrandbits(64), 118_705_820_861_498_206);
    }
}
