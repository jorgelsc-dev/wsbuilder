//! Productos en int8 para varios vectores a la vez: los pesos de
//! [`ROWS`] filas se entrelazan de cuatro en cuatro bytes, de modo que cada
//! registro lleva los de todas las filas y cada suma se hace en vertical, sin
//! juntar al final las mitades de un registro.
//!
//! Hay un panel para los bloques de 256 pesos ([`Panel`]) y otro para los de 32
//! ([`SmallPanel`]). Los primeros se entrelazan comprimidos, como están en la matriz, y
//! se desempaquetan después, las filas a la vez. Aun así cuesta más o menos lo que un
//! producto, de modo que los paneles se usan con varios vectores: leer un prompt,
//! comprobar una propuesta o varias conversaciones a la vez. Las sumas de cada bloque
//! son enteras y las de coma flotante llevan el orden de
//! [`Row::dot`](super::int8::Row::dot): los bits son los mismos.
//!
//! Hay dos versiones de las sumas enteras: AVX2 y AVX-512 con VNNI. La segunda
//! va en ensamblador porque Rust 1.75 no tiene estables sus intrínsecos, y solo
//! usa los registros 16 a 31, que el compilador no toca en una función AVX2 y
//! que no obligan a un `vzeroupper`. (AVX-VNNI, de 256 bits, no mejora a AVX2.)

use std::arch::asm;
use std::arch::x86_64::*;

use super::int8::{
    each_group, k_fields, k_group, prefetch, prefetch_at, table_at, unpack_small, wide, Q8Activations, GROUP, TABLE,
};
use super::{read_u16, Matrix, MatrixDtype, Simd};
use crate::weights::IQ4_VALUES;

/// Filas de un panel.
pub(super) const ROWS: usize = 16;
/// Grupos de cuatro pesos de un bloque.
const GROUPS: usize = 64;

/// Instrucciones que suman a un registro un grupo de cuatro pesos de cada fila, en
/// `w`, por los mismos cuatro valores de `q`.
macro_rules! four_rows {
    ($sum:literal, $at:literal) => {
        concat!(
            "vmovdqa64 zmm18, zmmword ptr [{w} + 64 * ",
            $at,
            "]\n",
            "vpdpbusd ",
            $sum,
            ", zmm18, dword ptr [{q} + 4 * ",
            $at,
            "]{{1to16}}\n",
        )
    };
}

/// `true` si la CPU y el sistema tienen AVX-512 con VNNI.
pub(super) fn avx512_detected() -> bool {
    std::arch::is_x86_feature_detected!("avx2")
        && std::arch::is_x86_feature_detected!("avx512f")
        && std::arch::is_x86_feature_detected!("avx512bw")
        && std::arch::is_x86_feature_detected!("avx512vl")
        && std::arch::is_x86_feature_detected!("avx512vnni")
}

/// Un bloque de 256 columnas de las [`ROWS`] filas.
#[repr(C, align(64))]
struct Block {
    /// Pesos: el grupo `g` de la fila `r` en `w[g][r]`.
    w: [[[u8; 4]; ROWS]; GROUPS],
    /// Dos escalas de 16 bits: las de los 32 pesos `j` de la fila `r`, en `sc[j][r]`.
    sc: [[u32; ROWS]; 8],
    /// Mínimos, igual.
    mn: [[u32; ROWS]; 8],
    d: [f64; ROWS],
    m: [f64; ROWS],
}

/// Lo que se suma de un bloque y un vector: los productos y los mínimos.
#[repr(C, align(64))]
struct Sums {
    products: [i32; ROWS],
    minimums: [i32; ROWS],
}

/// [`ROWS`] filas de una matriz de bloques de 256, listas para multiplicar.
pub(super) struct Panel<'a> {
    matrix: &'a Matrix,
    simd: Simd,
    packed: Box<Packed>,
    block: Box<Block>,
    /// Los grupos con segunda parte y su vector, por bloques, y dónde empieza cada
    /// bloque.
    lows: Vec<(usize, usize)>,
    starts: Vec<usize>,
    /// Las sumas enteras de un bloque por cada vector.
    sums: Vec<Sums>,
    /// Las cuatro sumas parciales de cada vector.
    acc: Vec<[[f64; ROWS]; 4]>,
}

impl<'a> Panel<'a> {
    /// `true` si conviene un panel para `count` vectores.
    pub(super) fn suits(matrix: &Matrix, simd: Simd, count: usize) -> bool {
        simd >= Simd::Avx2 && count > 1 && matrix.dtype.block().0 == 256
    }

    /// Un panel para los vectores `xs`. `simd` debe ser un nivel de esta CPU, de
    /// AVX2 en adelante, y la matriz, de bloques de 256 (ver [`suits`](Self::suits)).
    pub(super) fn new(matrix: &'a Matrix, simd: Simd, xs: &[Q8Activations]) -> Panel<'a> {
        let count = xs.len();
        assert!(Panel::suits(matrix, simd, count.max(2)) && simd <= Simd::best());
        let all = xs.iter().enumerate();
        let mut lows: Vec<(usize, usize)> = all
            .flat_map(|(v, x)| x.spikes.iter().map(move |&g| (g as usize, v)))
            .collect();
        lows.sort_unstable();
        let starts = (0..=matrix.cols / 256)
            .map(|b| lows.partition_point(|low| low.0 < 8 * b))
            .collect();
        let empty = || Sums {
            products: [0; ROWS],
            minimums: [0; ROWS],
        };
        Panel {
            matrix,
            simd,
            lows,
            starts,
            sums: (0..count).map(|_| empty()).collect(),
            packed: Box::new(Packed([[0; ROWS]; PACKED])),
            block: Box::new(Block {
                w: [[[0; 4]; ROWS]; GROUPS],
                sc: [[0; ROWS]; 8],
                mn: [[0; ROWS]; 8],
                d: [0.0; ROWS],
                m: [0.0; ROWS],
            }),
            acc: vec![[[0.0; ROWS]; 4]; count],
        }
    }

    /// El producto de las filas `first..first + held` por cada vector de `xs`:
    /// llama a `put(vector, fila, valor)`.
    pub(super) fn multiply(
        &mut self,
        first: usize,
        held: usize,
        xs: &[Q8Activations],
        mut put: impl FnMut(usize, usize, f64),
    ) {
        let (cols, dtype) = (self.matrix.cols, self.matrix.dtype);
        let count = cols / 256;
        assert!(held > 0 && held <= ROWS && xs.len() == self.acc.len());
        assert!(xs
            .iter()
            .all(|x| x.q.len() == cols && x.low.len() == cols && x.d.len() == count && x.bsum.len() == 16 * count));
        assert!(xs.iter().all(|x| x.times.len() == 16 * count));
        self.acc.fill([[0.0; ROWS]; 4]);
        // Las filas que faltan repiten la última: su resultado no se usa.
        let rows: [&[u8]; ROWS] = std::array::from_fn(|r| self.matrix.row_data(first + r.min(held - 1)));
        // SAFETY: la CPU tiene las instrucciones de `simd` (comprobado en `new`), y las
        // longitudes se comprueban arriba.
        unsafe {
            match dtype {
                MatrixDtype::Q2_K => self.add_rows::<2>(&rows, xs),
                MatrixDtype::Q3_K => self.add_rows::<3>(&rows, xs),
                MatrixDtype::Q4_K => self.add_rows::<4>(&rows, xs),
                MatrixDtype::Q5_K => self.add_rows::<5>(&rows, xs),
                MatrixDtype::IQ4_XS => self.add_rows::<TABLE>(&rows, xs),
                _ => self.add_rows::<6>(&rows, xs),
            }
        }
        for (v, acc) in self.acc.iter().enumerate() {
            for r in 0..held {
                put(v, first + r, (acc[0][r] + acc[1][r]) + (acc[2][r] + acc[3][r]));
            }
        }
    }

    /// Suma a `acc` las filas `rows`, del formato de `BITS` bits, por cada vector.
    ///
    /// # Safety
    /// La CPU debe tener las instrucciones de `simd`, y cada vector, tantos bloques como
    /// las filas.
    #[target_feature(enable = "avx2,f16c")]
    unsafe fn add_rows<const BITS: usize>(&mut self, rows: &[&[u8]; ROWS], xs: &[Q8Activations]) {
        let bytes = self.matrix.dtype.block().1;
        for b in 0..self.matrix.cols / 256 {
            let rows = rows.map(|row| &row[b * bytes..][..bytes]);
            for row in rows {
                // Las filas siguientes: las de ahora ya están llegando.
                prefetch_at(row, ROWS * self.matrix.row_bytes);
            }
            weave::<BITS>(&rows, &mut self.packed, &mut self.block);
            if BITS == TABLE {
                // Con AVX-512 los pesos pasan a no tener signo sumándoles 128, que se
                // resta con los mínimos. Con AVX2 dos productos no cabrían en 16 bits.
                let bias = if self.simd == Simd::Avx512 { i8::MIN } else { 0 };
                table_weights(&self.packed, bias, &mut self.block);
            }
            match (self.simd, wide(BITS)) {
                (Simd::Avx512, true) => self.add_block::<true, true, false>(b, xs),
                (Simd::Avx512, false) => self.add_block::<true, false, false>(b, xs),
                _ if BITS == TABLE => self.add_block::<false, true, true>(b, xs),
                (_, true) => self.add_block::<false, true, false>(b, xs),
                (_, false) => self.add_block::<false, false, false>(b, xs),
            }
        }
    }

    /// Suma el bloque `b` por cada vector. `WIDE`: cada escala vale para 32
    /// pesos (Q4_K, Q5_K e IQ4_XS), no para 16. `SIGNED`: los pesos tienen signo.
    ///
    /// # Safety
    /// La CPU debe tener AVX2 y, con `VNNI`, AVX-512 F, BW, VL y VNNI; cada
    /// vector, más de `b` bloques.
    #[target_feature(enable = "avx2")]
    unsafe fn add_block<const VNNI: bool, const WIDE: bool, const SIGNED: bool>(
        &mut self,
        b: usize,
        xs: &[Q8Activations],
    ) {
        let block = &*self.block;
        // No tienen mínimos: son lo que se ha sumado a los pesos.
        let fold = matches!(
            self.matrix.dtype,
            MatrixDtype::Q3_K | MatrixDtype::Q6_K | MatrixDtype::IQ4_XS
        );
        for (x, sums) in xs.iter().zip(&mut self.sums) {
            let (q, bsum) = (x.q.as_ptr().add(256 * b), x.bsum.as_ptr().add(16 * b));
            let times = x.times.as_ptr().add(16 * b);
            if VNNI {
                sums_avx512::<WIDE>(block, q, times, bsum, sums);
            } else {
                sums_avx2::<WIDE, SIGNED>(block, q, times, bsum, sums);
            }
        }
        // La segunda parte de todos los vectores seguida: un solo bucle, en vez de un
        // salto por vector que la CPU no acierta.
        for &(g, v) in &self.lows[self.starts[b]..self.starts[b + 1]] {
            let (low, out) = (xs[v].low.as_ptr().add(GROUP * g), &mut self.sums[v].products);
            if VNNI {
                add_low_avx512::<WIDE>(block, g % 8, low, out);
            } else {
                add_low_avx2::<WIDE, SIGNED>(block, g % 8, low, out);
            }
        }
        for ((x, sums), acc) in xs.iter().zip(&self.sums).zip(&mut self.acc) {
            let dx = _mm256_set1_pd(x.d[b]);
            for (k, slot) in acc[b & 3].chunks_exact_mut(4).enumerate() {
                // SAFETY: cuatro valores de cada vector de `ROWS`.
                let products = _mm_loadu_si128(sums.products.as_ptr().add(4 * k).cast());
                let minimums = _mm_loadu_si128(sums.minimums.as_ptr().add(4 * k).cast());
                let d = _mm256_mul_pd(_mm256_loadu_pd(block.d.as_ptr().add(4 * k)), dx);
                let value = if fold {
                    _mm256_mul_pd(d, _mm256_cvtepi32_pd(_mm_sub_epi32(products, minimums)))
                } else {
                    let m = _mm256_mul_pd(_mm256_loadu_pd(block.m.as_ptr().add(4 * k)), dx);
                    _mm256_sub_pd(
                        _mm256_mul_pd(d, _mm256_cvtepi32_pd(products)),
                        _mm256_mul_pd(m, _mm256_cvtepi32_pd(minimums)),
                    )
                };
                _mm256_storeu_pd(slot.as_mut_ptr(), _mm256_add_pd(_mm256_loadu_pd(slot.as_ptr()), value));
            }
        }
    }
}

/// Un bloque de las [`ROWS`] filas, como está en la matriz, entrelazado: los bytes
/// `4 * k..4 * (k + 1)` de la fila `r`, en `[k][r]`.
#[repr(C, align(64))]
struct Packed([[u32; ROWS]; PACKED]);

/// Grupos de cuatro bytes del bloque más largo, el de Q6_K.
const PACKED: usize = 52;

/// Entrelaza un bloque de cada fila, del formato de `BITS` bits, y lo desempaqueta.
///
/// Entrelazar antes de desempaquetar mueve la mitad de bytes, y las escalas salen de las
/// [`ROWS`] filas a la vez.
///
/// # Safety
/// La CPU debe tener AVX2 y F16C.
#[inline]
#[target_feature(enable = "avx2,f16c")]
unsafe fn weave<const BITS: usize>(rows: &[&[u8]; ROWS], packed: &mut Packed, block: &mut Block) {
    // Hasta dónde llegan los trozos de 16 bytes; lo que queda son `d` y `m`.
    let bytes = rows[0].len();
    assert!(rows.iter().all(|row| row.len() == bytes) && bytes / 4 <= PACKED);
    for at in 0..bytes / 16 {
        for half in 0..2 {
            // SAFETY: 16 bytes de cada fila y cuatro grupos de `ROWS` valores.
            transpose::<false>(
                std::array::from_fn(|r| rows[8 * half + r].as_ptr().add(16 * at)),
                0,
                packed.0[4 * at][8 * half..].as_mut_ptr().cast(),
            );
        }
    }
    // Un último trozo que pisa al anterior: el final de las escalas de Q3_K, que son los
    // bytes 96 a 108 de 110, o de los pesos de IQ4_XS, que llegan al 136.
    if let Some((from, to)) = match BITS {
        3 => Some((92, 24)),
        TABLE => Some((120, 30)),
        _ => None,
    } {
        for half in 0..2 {
            // SAFETY: 16 bytes de cada fila y cuatro grupos de `ROWS` valores.
            transpose::<false>(
                std::array::from_fn(|r| rows[8 * half + r].as_ptr().add(from)),
                0,
                packed.0[to][8 * half..].as_mut_ptr().cast(),
            );
        }
    }
    if BITS == TABLE {
        // Los pesos los pone `table_weights`.
        return halves_to_f64(&packed.0[0].map(|both| both as u16), &mut block.d);
    }
    // SAFETY: los mismos bytes, sin huecos.
    let data: &[u8; 4 * ROWS * PACKED] = &*std::ptr::addr_of!(packed.0).cast();
    let w: &mut [[u8; 32 * ROWS]; 8] = &mut *std::ptr::addr_of_mut!(block.w).cast();
    each_group!(S => {
        k_group(k_fields(BITS, S), data, &mut w[S]);
    });
    each_group!(J => {
        for r in 0..ROWS {
            let (first, second) = scales::<BITS>(&packed.0, r, J);
            block.sc[J][r] = first;
            block.mn[J][r] = second;
        }
    });
    let (mut d, mut m) = ([0u16; ROWS], [0u16; ROWS]);
    if wide(BITS) {
        for ((d, m), both) in d.iter_mut().zip(&mut m).zip(packed.0[0]) {
            (*d, *m) = (both as u16, (both >> 16) as u16);
        }
    } else {
        for ((d, m), row) in d.iter_mut().zip(&mut m).zip(rows) {
            let at = if BITS == 2 { 80 } else { bytes - 2 };
            *d = u16::from_le_bytes([row[at], row[at + 1]]);
            *m = if BITS == 2 {
                u16::from_le_bytes([row[82], row[83]])
            } else {
                *d
            };
        }
    }
    halves_to_f64(&d, &mut block.d);
    halves_to_f64(&m, &mut block.m);
}

/// Los valores de los `f16` de `halves`.
///
/// # Safety
/// La CPU debe tener AVX2 y F16C.
#[inline]
#[target_feature(enable = "avx2,f16c")]
unsafe fn halves_to_f64(halves: &[u16; ROWS], out: &mut [f64; ROWS]) {
    for (out, halves) in out.chunks_exact_mut(4).zip(halves.chunks_exact(4)) {
        // SAFETY: cuatro `f16` y cuatro `f64`.
        let value = _mm_cvtph_ps(_mm_loadl_epi64(halves.as_ptr().cast()));
        _mm256_storeu_pd(out.as_mut_ptr(), _mm256_cvtps_pd(value));
    }
}

/// Los pesos de un bloque entrelazado de IQ4_XS, más `bias` (0 o -128, lo mismo que 128
/// en un byte sin signo), y sus escalas. En los mínimos, las escalas por 128.
///
/// # Safety
/// La CPU debe tener AVX2.
#[inline]
#[target_feature(enable = "avx2")]
unsafe fn table_weights(packed: &Packed, bias: i8, block: &mut Block) {
    // SAFETY: 16 bytes.
    let values = _mm256_broadcastsi128_si256(_mm_loadu_si128(IQ4_VALUES.as_ptr().cast()));
    let values = _mm256_add_epi8(values, _mm256_set1_epi8(bias));
    let nibble = _mm256_set1_epi8(15);
    for (s, groups) in block.w.chunks_exact_mut(8).enumerate() {
        let (low, high) = groups.split_at_mut(4);
        let data = &packed.0[table_at(s) / 4..][..4];
        for ((data, low), high) in data.iter().zip(low).zip(high) {
            for half in 0..2 {
                // SAFETY: ocho grupos de cuatro bytes de cada uno.
                let bytes = _mm256_loadu_si256(data[8 * half..].as_ptr().cast());
                let places = [bytes, _mm256_srli_epi16::<4>(bytes)];
                let [a, b] = places.map(|v| _mm256_shuffle_epi8(values, _mm256_and_si256(v, nibble)));
                _mm256_storeu_si256(low[8 * half..].as_mut_ptr().cast(), a);
                _mm256_storeu_si256(high[8 * half..].as_mut_ptr().cast(), b);
            }
        }
    }
    // Seis bits por escala: los dos altos, en los bytes 2 y 3, y los cuatro bajos, en los
    // cuatro siguientes. La misma para los 32 pesos.
    for (s, (sc, mn)) in block.sc.iter_mut().zip(&mut block.mn).enumerate() {
        for r in 0..ROWS {
            let low = (packed.0[1][r] >> (4 * s)) & 15;
            let high = (packed.0[0][r] >> (16 + 2 * s)) & 3;
            let scale = (low | high << 4) as i32 - 32;
            sc[r] = (scale as u32 & 0xffff) | (scale as u32) << 16;
            mn[r] = ((scale << 7) as u32 & 0xffff) | ((scale << 7) as u32) << 16;
        }
    }
}

/// Las dos escalas de los 32 pesos `j` de la fila `r` y sus dos mínimos, como
/// [`k_scales`](super::int8), en un bloque entrelazado.
#[inline(always)]
fn scales<const BITS: usize>(packed: &[[u32; ROWS]; PACKED], r: usize, j: usize) -> (u32, u32) {
    // Dos valores de 16 bits en uno de 32.
    let pair = |first: i32, second: i32| (first as u32 & 0xffff) | (second as u32) << 16;
    let at = 8 * (j % 4);
    match BITS {
        4 | 5 => {
            let [a, b, c] = [packed[1][r], packed[2][r], packed[3][r]];
            let join = |low: u32, nibbles: u32| {
                if j < 4 {
                    (low >> at) & 0x3f
                } else {
                    ((nibbles >> at) & 0x0f) | ((low >> (at + 6)) & 3) << 4
                }
            };
            // La misma para los 32 pesos.
            (join(a, c) * 0x1_0001, join(b, c >> 4) * 0x1_0001)
        }
        3 => {
            let (low, high) = (packed[25 + (j / 2) % 2], packed[27][r]);
            let low = low[r];
            let value = |k: usize| {
                let (second, k) = (k / 8, k % 8);
                let low = (low >> (8 * (k % 4) + 4 * second)) & 15;
                let high = (high >> (8 * (k % 4) + 4 * second + 2 * (k / 4))) & 3;
                (low | high << 4) as i32 - 32
            };
            let (a, b) = (value(2 * j), value(2 * j + 1));
            (pair(a, b), pair(a << 2, b << 2))
        }
        _ => {
            // Un byte por escala: las de Q6_K, con signo; en Q2_K, los cuatro bits
            // altos son el mínimo.
            let both = packed[if BITS == 2 { 0 } else { 48 } + j / 2][r] >> (16 * (j % 2));
            if BITS == 2 {
                let (a, b) = (both & 0xff, (both >> 8) & 0xff);
                ((a & 15) | (b & 15) << 16, (a >> 4) | (b >> 4) << 16)
            } else {
                let (a, b) = (both as i8 as i32, (both >> 8) as i8 as i32);
                (pair(a, b), pair(a << 5, b << 5))
            }
        }
    }
}

/// Traspone cuatro valores de 32 bits de ocho filas: los de salida distan 64 bytes.
/// `BIASED` suma `bias` a cada byte.
///
/// # Safety
/// La CPU debe tener AVX2 y los punteros llegar a esos valores.
#[inline]
#[target_feature(enable = "avx2")]
unsafe fn transpose<const BIASED: bool>(from: [*const u8; 8], bias: i8, to: *mut u8) {
    let bias = _mm256_set1_epi8(bias);
    // Cada registro junta las filas `r` y `r + 4`.
    let pair = |r: usize| {
        let (low, high) = (_mm_loadu_si128(from[r].cast()), _mm_loadu_si128(from[r + 4].cast()));
        _mm256_inserti128_si256::<1>(_mm256_castsi128_si256(low), high)
    };
    let (a, b, c, d) = (pair(0), pair(1), pair(2), pair(3));
    let (ab, cd) = (_mm256_unpacklo_epi32(a, b), _mm256_unpacklo_epi32(c, d));
    let (ef, gh) = (_mm256_unpackhi_epi32(a, b), _mm256_unpackhi_epi32(c, d));
    let out = [
        _mm256_unpacklo_epi64(ab, cd),
        _mm256_unpackhi_epi64(ab, cd),
        _mm256_unpacklo_epi64(ef, gh),
        _mm256_unpackhi_epi64(ef, gh),
    ];
    for (k, value) in out.into_iter().enumerate() {
        let value = if BIASED { _mm256_add_epi8(value, bias) } else { value };
        _mm256_storeu_si256(to.add(64 * k).cast(), value);
    }
}

/// De cada par de escalas, la primera dos veces o, con `SECOND`, la segunda.
#[inline(always)]
unsafe fn one_of_two(pair: __m256i, second: bool) -> __m256i {
    if second {
        _mm256_shufflehi_epi16::<0b11_11_01_01>(_mm256_shufflelo_epi16::<0b11_11_01_01>(pair))
    } else {
        _mm256_shufflehi_epi16::<0b10_10_00_00>(_mm256_shufflelo_epi16::<0b10_10_00_00>(pair))
    }
}

/// La suma en 16 bits de los productos de `groups` por `low`, para ocho filas desde
/// la `8 * half`. `|low| <= 4`: caben los de ocho grupos, también con pesos de 8
/// bits. `SIGNED`: los pesos tienen signo.
///
/// # Safety
/// La CPU debe tener AVX2 y `low`, cuatro valores por grupo.
#[inline(always)]
unsafe fn low_sums<const SIGNED: bool>(groups: &[[[u8; 4]; ROWS]], low: *const i8, half: usize) -> __m256i {
    let mut sum = _mm256_setzero_si256();
    for (g, group) in groups.iter().enumerate() {
        let w = _mm256_loadu_si256(group[8 * half..].as_ptr().cast());
        let x = _mm256_set1_epi32(low.add(4 * g).cast::<i32>().read_unaligned());
        let (w, x) = if SIGNED {
            (_mm256_abs_epi8(w), _mm256_sign_epi8(x, w))
        } else {
            (w, x)
        };
        sum = _mm256_add_epi16(sum, _mm256_maddubs_epi16(w, x));
    }
    sum
}

/// Suma a `products` la segunda parte del grupo `j` de un bloque de 256.
///
/// # Safety
/// La CPU debe tener AVX2 y `low`, [`GROUP`] valores.
#[target_feature(enable = "avx2")]
unsafe fn add_low_avx2<const WIDE: bool, const SIGNED: bool>(
    block: &Block,
    j: usize,
    low: *const i8,
    products: &mut [i32; ROWS],
) {
    let groups = &block.w[8 * j..8 * (j + 1)];
    for half in 0..2 {
        // SAFETY: ocho filas de las [`ROWS`].
        let pair = _mm256_loadu_si256(block.sc[j][8 * half..].as_ptr().cast());
        let value = if WIDE {
            _mm256_madd_epi16(low_sums::<SIGNED>(groups, low, half), pair)
        } else {
            let first = low_sums::<SIGNED>(&groups[..4], low, half);
            let second = low_sums::<SIGNED>(&groups[4..], low.add(16), half);
            _mm256_add_epi32(
                _mm256_madd_epi16(first, one_of_two(pair, false)),
                _mm256_madd_epi16(second, one_of_two(pair, true)),
            )
        };
        let slot = products[8 * half..].as_mut_ptr().cast::<__m256i>();
        _mm256_storeu_si256(slot, _mm256_add_epi32(_mm256_loadu_si256(slot), value));
    }
}

/// Lo mismo con AVX-512.
///
/// # Safety
/// La CPU debe tener AVX-512 F, BW, VL y VNNI, y `low`, [`GROUP`] valores.
#[target_feature(enable = "avx2")]
unsafe fn add_low_avx512<const WIDE: bool>(block: &Block, j: usize, low: *const i8, products: &mut [i32; ROWS]) {
    macro_rules! sums {
        ($($middle:literal),*) => {
            asm!(
                "vpxord zmm16, zmm16, zmm16",
                "vpxord zmm17, zmm17, zmm17",
                four_rows!("zmm16", "0"), four_rows!("zmm16", "1"), four_rows!("zmm16", "2"), four_rows!("zmm16", "3"),
                four_rows!("zmm17", "4"), four_rows!("zmm17", "5"), four_rows!("zmm17", "6"), four_rows!("zmm17", "7"),
                "vpsrad zmm19, zmmword ptr [{sc}], 16",
                $($middle,)*
                "vpmulld zmm17, zmm17, zmm19",
                "vpaddd zmm17, zmm17, zmmword ptr [{out}]",
                "vmovdqu64 zmmword ptr [{out}], zmm17",
                w = in(reg) block.w.as_ptr().add(8 * j),
                q = in(reg) low,
                sc = in(reg) block.sc.as_ptr().add(j),
                out = in(reg) products.as_mut_ptr(),
                out("zmm16") _, out("zmm17") _, out("zmm18") _, out("zmm19") _, out("zmm20") _,
                options(nostack),
            )
        };
    }
    if WIDE {
        sums!("vpaddd zmm17, zmm17, zmm16");
    } else {
        sums!(
            "vpslld zmm20, zmmword ptr [{sc}], 16",
            "vpsrad zmm20, zmm20, 16",
            "vpmulld zmm16, zmm16, zmm20",
            "vpaddd zmm16, zmm16, zmmword ptr [{out}]",
            "vmovdqu64 zmmword ptr [{out}], zmm16"
        );
    }
}

/// Las sumas de un bloque con AVX2, sin la segunda parte de los valores.
///
/// # Safety
/// La CPU debe tener AVX2, `q` 256 valores, y `times` y `bsum`, 16.
#[target_feature(enable = "avx2")]
unsafe fn sums_avx2<const WIDE: bool, const SIGNED: bool>(
    block: &Block,
    q: *const i8,
    times: *const i16,
    bsum: *const i16,
    out: &mut Sums,
) {
    let groups = if WIDE { 8 } else { 4 };
    for half in 0..2 {
        let at = |row: *const u8| _mm256_loadu_si256(row.add(32 * half).cast());
        let (mut products, mut minimums) = (_mm256_setzero_si256(), _mm256_setzero_si256());
        for s in 0..GROUPS / groups {
            // Las escalas de dos en dos: una sola si es para 32 pesos.
            let pair = at(block.sc[if WIDE { s } else { s / 2 }].as_ptr().cast());
            let group = |g: usize| {
                let g = s * groups + g;
                let value = _mm256_set1_epi32(q.add(4 * g).cast::<i32>().read_unaligned());
                (at(block.w[g].as_ptr().cast()), value)
            };
            let scale = if WIDE { pair } else { one_of_two(pair, s % 2 == 1) };
            let scale = _mm256_mullo_epi16(scale, _mm256_set1_epi16(*times.add(s * groups / 4)));
            // Sin desbordar 16 bits: ocho sumas de dos productos de 31 * 127, o
            // dos de 63 * 127. Con signo los pesos llegan a 127 y solo cabe una.
            let run = match (SIGNED, WIDE) {
                (true, _) => 1,
                (_, true) => 4,
                (_, false) => 2,
            };
            for start in (0..groups).step_by(run) {
                let mut sum = _mm256_setzero_si256();
                for g in start..start + run {
                    let (w, x) = group(g);
                    let (w, x) = if SIGNED {
                        (_mm256_abs_epi8(w), _mm256_sign_epi8(x, w))
                    } else {
                        (w, x)
                    };
                    sum = _mm256_add_epi16(sum, _mm256_maddubs_epi16(w, x));
                }
                products = _mm256_add_epi32(products, _mm256_madd_epi16(sum, scale));
            }
        }
        for (j, pair) in block.mn.iter().enumerate().take(if SIGNED { 0 } else { 8 }) {
            let sums = _mm256_set1_epi32(bsum.add(2 * j).cast::<i32>().read_unaligned());
            minimums = _mm256_add_epi32(minimums, _mm256_madd_epi16(at(pair.as_ptr().cast()), sums));
        }
        // SAFETY: ocho valores de los `ROWS` de cada suma.
        _mm256_storeu_si256(out.products.as_mut_ptr().add(8 * half).cast(), products);
        _mm256_storeu_si256(out.minimums.as_mut_ptr().add(8 * half).cast(), minimums);
    }
}

/// Las sumas de un bloque con AVX-512 VNNI, sin la segunda parte de los valores.
///
/// # Safety
/// La CPU debe tener AVX-512 F, BW, VL y VNNI, `q` 256 valores, y `times` y `bsum`,
/// 16.
#[target_feature(enable = "avx2")]
unsafe fn sums_avx512<const WIDE: bool>(
    block: &Block,
    q: *const i8,
    times: *const i16,
    bsum: *const i16,
    out: &mut Sums,
) {
    macro_rules! minimums {
        ($j:literal) => {
            concat!(
                "vmovdqa64 zmm18, zmmword ptr [{mn} + 64 * ",
                $j,
                "]\n",
                "vpdpwssd zmm17, zmm18, dword ptr [{bsum} + 4 * ",
                $j,
                "]{{1to16}}\n",
            )
        };
    }
    // 32 pesos por vuelta: una escala para los ocho grupos, o una por mitad.
    macro_rules! sums {
        ($($middle:literal),*; $last:literal) => {
            asm!(
                "vpxord zmm16, zmm16, zmm16",
                "vpxord zmm17, zmm17, zmm17",
                minimums!("0"), minimums!("1"), minimums!("2"), minimums!("3"),
                minimums!("4"), minimums!("5"), minimums!("6"), minimums!("7"),
                "2:",
                "vpxord zmm19, zmm19, zmm19",
                "vpxord zmm20, zmm20, zmm20",
                four_rows!("zmm19", "0"), four_rows!("zmm19", "1"), four_rows!("zmm19", "2"), four_rows!("zmm19", "3"),
                four_rows!("zmm20", "4"), four_rows!("zmm20", "5"), four_rows!("zmm20", "6"), four_rows!("zmm20", "7"),
                "vpbroadcastw zmm22, word ptr [{times}]",
                "vpmullw zmm22, zmm22, zmmword ptr [{sc}]",
                "vpsrad zmm21, zmm22, 16",
                $($middle,)*
                "vpmulld zmm20, zmm20, zmm21",
                $last,
                "vpaddd zmm16, zmm16, zmm20",
                "add {w}, 512",
                "add {q}, 32",
                "add {sc}, 64",
                "add {times}, 4",
                "dec {n:e}",
                "jnz 2b",
                "vmovdqa64 zmmword ptr [{out}], zmm16",
                "vmovdqa64 zmmword ptr [{out} + 64], zmm17",
                w = inout(reg) block.w.as_ptr() => _,
                sc = inout(reg) block.sc.as_ptr() => _,
                mn = in(reg) block.mn.as_ptr(),
                q = inout(reg) q => _,
                times = inout(reg) times => _,
                bsum = in(reg) bsum,
                out = in(reg) out as *mut Sums,
                n = inout(reg) 8u32 => _,
                out("zmm16") _, out("zmm17") _, out("zmm18") _, out("zmm19") _,
                out("zmm20") _, out("zmm21") _, out("zmm22") _,
                options(nostack),
            )
        };
    }
    if WIDE {
        sums!("vpaddd zmm20, zmm20, zmm19"; "");
    } else {
        sums!(
            "vpslld zmm22, zmm22, 16", "vpsrad zmm22, zmm22, 16", "vpmulld zmm19, zmm19, zmm22";
            "vpaddd zmm16, zmm16, zmm19"
        );
    }
}

// ------------------------------------------------------------ bloques de 32

/// Bloques de 32 pesos que se entrelazan y suman juntos: cada uno va a una de
/// las cuatro sumas parciales.
const RUN: usize = 4;

/// [`RUN`] bloques de 32 columnas de las [`ROWS`] filas.
#[repr(C, align(64))]
struct SmallBlocks {
    w: [[[u8; 4]; ROWS]; 8 * RUN],
    d: [[f64; ROWS]; RUN],
    /// Mínimos de cada bloque, solo en Q4_1 y Q5_1.
    m: [[f64; ROWS]; RUN],
}

/// Lo que se usa de un vector en [`RUN`] bloques.
#[repr(C, align(64))]
#[derive(Clone)]
struct SmallInput {
    q: [i8; 32 * RUN],
    /// Lo que sobra de cada suma por el `bias` de los pesos, cambiado de signo.
    shift: [i32; RUN],
    d: [f64; RUN],
    /// La suma de los valores del bloque.
    sum: [f64; RUN],
}

/// La segunda parte de los valores de un bloque.
struct SmallLow {
    /// El bloque y el vector.
    at: (usize, usize),
    /// El lugar del bloque entre los de ese vector: su suma parcial.
    slot: usize,
    q: [i8; GROUP],
    shift: i32,
    d: f64,
    sum: f64,
}

/// Sumas parciales de un vector.
#[repr(C, align(64))]
#[derive(Clone)]
struct SmallSums([[f64; ROWS]; RUN]);

/// [`ROWS`] filas de una matriz de bloques de 32, listas para multiplicar.
pub(super) struct SmallPanel<'a> {
    matrix: &'a Matrix,
    simd: Simd,
    xs: &'a [Q8Activations],
    bias: i8,
    /// Pesos y escalas (`f16`) de las filas; con bloques de ceros al final si
    /// los de una fila no son múltiplo de [`RUN`].
    w: Vec<u8>,
    d: Vec<u16>,
    m: Vec<u16>,
    blocks: Box<SmallBlocks>,
    /// Cada vector en trozos de [`RUN`] bloques, los de un mismo trozo juntos.
    inputs: Vec<SmallInput>,
    /// La segunda parte de los que la tienen, por bloques.
    lows: Vec<SmallLow>,
    /// Las sumas de cada vector y, si hay segunda parte, las de la segunda.
    acc: Vec<SmallSums>,
    mins: Vec<[f64; ROWS]>,
}

impl<'a> SmallPanel<'a> {
    /// `true` si hay un panel para `matrix`.
    pub(super) fn suits(matrix: &Matrix, simd: Simd) -> bool {
        simd >= Simd::Avx2 && matrix.dtype.block().0 == 32
    }

    /// Un panel para los vectores `xs`. `simd` debe ser un nivel de esta CPU, de
    /// AVX2 en adelante, y la matriz, de bloques de 32 (ver [`suits`](Self::suits)).
    pub(super) fn new(matrix: &'a Matrix, simd: Simd, xs: &'a [Q8Activations]) -> SmallPanel<'a> {
        assert!(SmallPanel::suits(matrix, simd) && simd <= Simd::best());
        // Los pesos pasan a no tener signo sumando `bias`. Con AVX2 los de Q8_0
        // e IQ4_NL se quedan como están: sin signo, dos productos no cabrían en 16 bits.
        let bias = match matrix.dtype {
            MatrixDtype::Q4_0 => 8,
            MatrixDtype::Q5_0 => 16,
            MatrixDtype::Q8_0 | MatrixDtype::IQ4_NL if simd == Simd::Avx512 => i8::MIN,
            _ => 0,
        };
        let count = matrix.cols / 32;
        let runs = count.div_ceil(RUN);
        let empty = SmallInput {
            q: [0; 32 * RUN],
            shift: [0; RUN],
            d: [0.0; RUN],
            sum: [0.0; RUN],
        };
        let mut inputs = vec![empty; runs * xs.len()];
        for (v, x) in xs.iter().enumerate() {
            assert!(
                x.q.len() == matrix.cols
                    && x.low.len() == matrix.cols
                    && x.d.len() == count
                    && x.bsum.len() == 2 * count
            );
            for b in 0..count {
                let (input, k) = (&mut inputs[b / RUN * xs.len() + v], b % RUN);
                input.q[32 * k..32 * (k + 1)].copy_from_slice(&x.q[32 * b..32 * (b + 1)]);
                let sum = x.bsum[2 * b] as i32 + x.bsum[2 * b + 1] as i32;
                input.shift[k] = -(bias as u8 as i32) * sum;
                input.d[k] = x.d[b];
                input.sum[k] = sum as f64;
            }
        }
        let mut lows = Vec::new();
        for (v, x) in xs.iter().enumerate() {
            for (slot, &b) in x.spikes.iter().enumerate() {
                let b = b as usize;
                let q: [i8; GROUP] = x.low[GROUP * b..GROUP * (b + 1)].try_into().unwrap();
                let sum: i32 = q.iter().map(|&v| i32::from(v)).sum();
                lows.push(SmallLow {
                    at: (b, v),
                    slot: slot % RUN,
                    q,
                    shift: -(bias as u8 as i32) * sum,
                    d: x.d[b] * 0.125,
                    sum: f64::from(sum),
                });
            }
        }
        lows.sort_by_key(|low| low.at);
        let sums = if lows.is_empty() { xs.len() } else { 2 * xs.len() };
        SmallPanel {
            matrix,
            simd,
            xs,
            bias,
            w: vec![0; ROWS * runs * 32 * RUN],
            d: vec![0; runs * RUN * ROWS],
            m: vec![0; runs * RUN * ROWS],
            blocks: Box::new(SmallBlocks {
                w: [[[0; 4]; ROWS]; 8 * RUN],
                d: [[0.0; ROWS]; RUN],
                m: [[0.0; ROWS]; RUN],
            }),
            inputs,
            lows,
            acc: vec![SmallSums([[0.0; ROWS]; RUN]); sums],
            mins: vec![[0.0; ROWS]; sums],
        }
    }

    /// El producto de las filas `first..first + held` por cada vector: llama a
    /// `put(vector, fila, valor)`.
    pub(super) fn multiply(&mut self, first: usize, held: usize, mut put: impl FnMut(usize, usize, f64)) {
        let (cols, dtype) = (self.matrix.cols, self.matrix.dtype);
        let (bytes, stride) = (dtype.block().1, self.w.len() / ROWS);
        let minimum = matches!(dtype, MatrixDtype::Q4_1 | MatrixDtype::Q5_1);
        assert!(held <= ROWS);
        for r in 0..held {
            let row = self.matrix.row_data(first + r);
            prefetch(row);
            let w = &mut self.w[r * stride..r * stride + cols];
            if dtype == MatrixDtype::Q8_0 {
                for (data, w) in row.chunks_exact(bytes).zip(w.chunks_exact_mut(32)) {
                    w.copy_from_slice(&data[2..34]);
                }
            } else {
                unpack_small(self.simd, dtype, row, w);
            }
            for (data, d) in row.chunks_exact(bytes).zip(self.d.chunks_exact_mut(ROWS)) {
                d[r] = read_u16(data, 0);
            }
            if minimum {
                for (data, m) in row.chunks_exact(bytes).zip(self.m.chunks_exact_mut(ROWS)) {
                    m[r] = read_u16(data, 2);
                }
            }
        }
        self.acc.fill(SmallSums([[0.0; ROWS]; RUN]));
        self.mins.fill([0.0; ROWS]);
        let vectors = self.acc.len() / if self.lows.is_empty() { 1 } else { 2 };
        let mut lows = self.lows.iter().peekable();
        for (run, inputs) in self.inputs.chunks_exact(vectors.max(1)).enumerate() {
            // SAFETY: la CPU tiene las instrucciones de `simd` (comprobado en
            // `new`), y `w`, `d` y `m` tienen sitio para todos los `run`.
            unsafe {
                let w = self.w.as_ptr().add(run * 32 * RUN);
                weave_small(
                    &mut self.blocks,
                    w,
                    stride,
                    self.bias,
                    &self.d[run * RUN * ROWS..],
                    false,
                );
                if minimum {
                    weave_small(
                        &mut self.blocks,
                        w,
                        stride,
                        self.bias,
                        &self.m[run * RUN * ROWS..],
                        true,
                    );
                }
                for (input, acc) in inputs.iter().zip(&mut self.acc) {
                    match (self.simd, dtype) {
                        (Simd::Avx512, _) => small_sums_avx512(&self.blocks, input, acc),
                        (_, MatrixDtype::Q8_0 | MatrixDtype::IQ4_NL) => {
                            small_sums_avx2::<true>(&self.blocks, input, acc)
                        }
                        _ => small_sums_avx2::<false>(&self.blocks, input, acc),
                    }
                }
                while let Some(low) = lows.next_if(|low| low.at.0 / RUN == run) {
                    let (k, v) = (low.at.0 % RUN, vectors + low.at.1);
                    let out = &mut self.acc[v].0[low.slot];
                    match (self.simd, dtype) {
                        (Simd::Avx512, _) => small_low_avx512(&self.blocks, k, low, out),
                        (_, MatrixDtype::Q8_0 | MatrixDtype::IQ4_NL) => {
                            small_low_avx2::<true>(&self.blocks, k, low, out)
                        }
                        _ => small_low_avx2::<false>(&self.blocks, k, low, out),
                    }
                    if minimum {
                        for (slot, m) in self.mins[v].iter_mut().zip(&self.blocks.m[k]) {
                            *slot += m * low.d * low.sum;
                        }
                    }
                }
                if minimum {
                    for (input, mins) in inputs.iter().zip(&mut self.mins) {
                        add_minimums(&self.blocks, input, mins);
                    }
                }
            }
        }
        let total = |v: usize, r: usize| {
            let (SmallSums(acc), mins) = (&self.acc[v], &self.mins[v]);
            mins[r] + ((acc[0][r] + acc[1][r]) + (acc[2][r] + acc[3][r]))
        };
        for (v, x) in self.xs.iter().enumerate() {
            for r in 0..held {
                let main = total(v, r);
                let value = if x.spikes.is_empty() {
                    main
                } else {
                    main + total(vectors + v, r)
                };
                put(v, first + r, value);
            }
        }
    }
}

/// Entrelaza [`RUN`] bloques: los pesos de `w` (filas cada `stride` bytes) y sus
/// escalas, o solo los mínimos si `minimums`.
///
/// # Safety
/// La CPU debe tener AVX2 y F16C; cada una de las [`ROWS`] filas de `w`, 32 por
/// [`RUN`] bytes.
#[target_feature(enable = "avx2,f16c")]
unsafe fn weave_small(blocks: &mut SmallBlocks, w: *const u8, stride: usize, bias: i8, scales: &[u16], minimums: bool) {
    let out = if minimums { &mut blocks.m } else { &mut blocks.d };
    for (out, scales) in out.iter_mut().zip(scales.chunks_exact(ROWS)) {
        for (out, scales) in out.chunks_exact_mut(4).zip(scales.chunks_exact(4)) {
            // SAFETY: cuatro `f16` y cuatro `f64`.
            let value = _mm_cvtph_ps(_mm_loadl_epi64(scales.as_ptr().cast()));
            _mm256_storeu_pd(out.as_mut_ptr(), _mm256_cvtps_pd(value));
        }
    }
    if minimums {
        return;
    }
    for (k, groups) in blocks.w.chunks_exact_mut(8).enumerate() {
        for half in 0..2 {
            // SAFETY: ocho filas de 32 bytes y ocho grupos de 64.
            for part in 0..2 {
                let from = w.add(8 * half * stride + 32 * k + 16 * part);
                transpose::<true>(
                    std::array::from_fn(|r| from.add(r * stride)),
                    bias,
                    groups[4 * part][8 * half..].as_mut_ptr().cast(),
                );
            }
        }
    }
}

/// Suma a `mins` el mínimo de cada bloque por la suma de sus valores.
#[target_feature(enable = "avx2")]
unsafe fn add_minimums(blocks: &SmallBlocks, input: &SmallInput, mins: &mut [f64; ROWS]) {
    for ((m, dx), sum) in blocks.m.iter().zip(input.d).zip(input.sum) {
        for (slot, m) in mins.iter_mut().zip(m) {
            *slot += m * dx * sum;
        }
    }
}

/// Suma a `acc` la segunda parte de un bloque, el `k` de `blocks`, con AVX2.
///
/// # Safety
/// La CPU debe tener AVX2.
#[target_feature(enable = "avx2")]
unsafe fn small_low_avx2<const SIGNED: bool>(blocks: &SmallBlocks, k: usize, low: &SmallLow, acc: &mut [f64; ROWS]) {
    for half in 0..2 {
        // SAFETY: `q` tiene 32 valores.
        let sum = low_sums::<SIGNED>(&blocks.w[8 * k..8 * (k + 1)], low.q.as_ptr(), half);
        let total = _mm256_add_epi32(
            _mm256_madd_epi16(sum, _mm256_set1_epi16(1)),
            _mm256_set1_epi32(low.shift),
        );
        add_scaled(total, &blocks.d[k][8 * half..], low.d, &mut acc[8 * half..]);
    }
}

/// Lo mismo con AVX-512.
///
/// # Safety
/// La CPU debe tener AVX-512 F, BW, VL y VNNI.
#[target_feature(enable = "avx2")]
unsafe fn small_low_avx512(blocks: &SmallBlocks, k: usize, low: &SmallLow, acc: &mut [f64; ROWS]) {
    let mut sums = [0i32; ROWS];
    asm!(
        "vpbroadcastd zmm16, {shift:e}",
        four_rows!("zmm16", "0"), four_rows!("zmm16", "1"), four_rows!("zmm16", "2"), four_rows!("zmm16", "3"),
        four_rows!("zmm16", "4"), four_rows!("zmm16", "5"), four_rows!("zmm16", "6"), four_rows!("zmm16", "7"),
        "vmovdqu64 zmmword ptr [{out}], zmm16",
        shift = in(reg) low.shift,
        w = in(reg) blocks.w.as_ptr().add(8 * k),
        q = in(reg) low.q.as_ptr(),
        out = in(reg) sums.as_mut_ptr(),
        out("zmm16") _, out("zmm18") _,
        options(nostack),
    );
    for half in 0..2 {
        // SAFETY: ocho sumas.
        let total = _mm256_loadu_si256(sums[8 * half..].as_ptr().cast());
        add_scaled(total, &blocks.d[k][8 * half..], low.d, &mut acc[8 * half..]);
    }
}

/// Suma a `acc` ocho `sums`, cada una por su `d` y todas por `dx`.
///
/// # Safety
/// La CPU debe tener AVX2.
#[inline]
#[target_feature(enable = "avx2")]
unsafe fn add_scaled(sums: __m256i, d: &[f64], dx: f64, acc: &mut [f64]) {
    assert!(d.len() >= 8 && acc.len() >= 8);
    let parts = [_mm256_castsi256_si128(sums), _mm256_extracti128_si256::<1>(sums)];
    for (j, part) in parts.into_iter().enumerate() {
        // SAFETY: cuatro valores de los ocho de cada una.
        let d = _mm256_mul_pd(_mm256_loadu_pd(d.as_ptr().add(4 * j)), _mm256_set1_pd(dx));
        let slot = acc.as_mut_ptr().add(4 * j);
        let value = _mm256_mul_pd(d, _mm256_cvtepi32_pd(part));
        _mm256_storeu_pd(slot, _mm256_add_pd(_mm256_loadu_pd(slot), value));
    }
}

/// Suma [`RUN`] bloques con AVX2. `SIGNED`: los pesos (de Q8_0 e IQ4_NL) tienen signo.
///
/// # Safety
/// La CPU debe tener AVX2.
#[target_feature(enable = "avx2")]
unsafe fn small_sums_avx2<const SIGNED: bool>(blocks: &SmallBlocks, input: &SmallInput, acc: &mut SmallSums) {
    let ones = _mm256_set1_epi16(1);
    for (k, groups) in blocks.w.chunks_exact(8).enumerate() {
        for half in 0..2 {
            let mut total = _mm256_set1_epi32(input.shift[k]);
            // Sin desbordar 16 bits: cuatro sumas de dos productos de 31 * 127.
            // Con signo, `|w| <= 128` y solo cabe una.
            for (part, groups) in groups.chunks_exact(4).enumerate() {
                let mut sum = _mm256_setzero_si256();
                for (g, group) in groups.iter().enumerate() {
                    // SAFETY: 32 bytes de pesos y cuatro valores de la entrada.
                    let w = _mm256_loadu_si256(group[8 * half..].as_ptr().cast());
                    let x = input.q.as_ptr().add(32 * k + 16 * part + 4 * g);
                    let x = _mm256_set1_epi32(x.cast::<i32>().read_unaligned());
                    if SIGNED {
                        let pairs = _mm256_maddubs_epi16(_mm256_abs_epi8(w), _mm256_sign_epi8(x, w));
                        total = _mm256_add_epi32(total, _mm256_madd_epi16(pairs, ones));
                    } else {
                        sum = _mm256_add_epi16(sum, _mm256_maddubs_epi16(w, x));
                    }
                }
                if !SIGNED {
                    total = _mm256_add_epi32(total, _mm256_madd_epi16(sum, ones));
                }
            }
            add_scaled(total, &blocks.d[k][8 * half..], input.d[k], &mut acc.0[k][8 * half..]);
        }
    }
}

/// Suma [`RUN`] bloques con AVX-512 VNNI.
///
/// # Safety
/// La CPU debe tener AVX-512 F, BW, VL y VNNI.
#[target_feature(enable = "avx2")]
unsafe fn small_sums_avx512(blocks: &SmallBlocks, input: &SmallInput, acc: &mut SmallSums) {
    macro_rules! group {
        ($at:literal) => {
            concat!(
                "vmovdqa64 zmm17, zmmword ptr [{w} + 64 * ",
                $at,
                "]\n",
                "vpdpbusd zmm16, zmm17, dword ptr [{q} + 4 * ",
                $at,
                "]{{1to16}}\n",
            )
        };
    }
    asm!(
        "2:",
        "vpbroadcastd zmm16, dword ptr [{shift}]",
        "vbroadcastsd zmm20, qword ptr [{dx}]",
        group!("0"), group!("1"), group!("2"), group!("3"),
        group!("4"), group!("5"), group!("6"), group!("7"),
        "vextracti64x4 ymm17, zmm16, 1",
        "vmulpd zmm18, zmm20, zmmword ptr [{d}]",
        "vmulpd zmm19, zmm20, zmmword ptr [{d} + 64]",
        "vcvtdq2pd zmm16, ymm16",
        "vcvtdq2pd zmm17, ymm17",
        "vmulpd zmm16, zmm18, zmm16",
        "vmulpd zmm17, zmm19, zmm17",
        "vaddpd zmm16, zmm16, zmmword ptr [{acc}]",
        "vaddpd zmm17, zmm17, zmmword ptr [{acc} + 64]",
        "vmovapd zmmword ptr [{acc}], zmm16",
        "vmovapd zmmword ptr [{acc} + 64], zmm17",
        "add {w}, 512",
        "add {q}, 32",
        "add {shift}, 4",
        "add {dx}, 8",
        "add {d}, 128",
        "add {acc}, 128",
        "dec {n:e}",
        "jnz 2b",
        w = inout(reg) blocks.w.as_ptr() => _,
        q = inout(reg) input.q.as_ptr() => _,
        shift = inout(reg) input.shift.as_ptr() => _,
        dx = inout(reg) input.d.as_ptr() => _,
        d = inout(reg) blocks.d.as_ptr() => _,
        acc = inout(reg) acc.0.as_mut_ptr() => _,
        n = inout(reg) RUN as u32 => _,
        out("zmm16") _, out("zmm17") _, out("zmm18") _, out("zmm19") _, out("zmm20") _,
        options(nostack),
    );
}
