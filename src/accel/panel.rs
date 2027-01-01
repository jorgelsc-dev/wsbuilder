//! Productos del modo rápido para varios vectores a la vez: los pesos de
//! [`ROWS`] filas se entrelazan de cuatro en cuatro bytes, de modo que cada
//! registro lleva los de todas las filas y cada suma se hace en vertical, sin
//! juntar al final las mitades de un registro.
//!
//! Entrelazar cuesta más o menos lo que un producto, así que compensa a partir
//! de dos vectores (leer un prompt o comprobar una propuesta). Las sumas de cada
//! bloque son enteras y las de coma flotante llevan el orden de `dot_row_k`: los
//! bits son los mismos.
//!
//! Hay dos versiones de las sumas enteras: AVX2 y AVX-512 con VNNI. La segunda
//! va en ensamblador porque Rust 1.75 no tiene estables sus intrínsecos, y solo
//! usa los registros 16 a 31, que el compilador no toca en una función AVX2 y
//! que no obligan a un `vzeroupper`. (AVX-VNNI, de 256 bits, no mejora a AVX2.)

use std::arch::asm;
use std::arch::x86_64::*;

use super::{unpack_row, Matrix, MatrixDtype, Q8Activations, QBlock, Simd};

/// Filas de un panel.
pub(super) const ROWS: usize = 16;
/// Grupos de cuatro pesos de un bloque.
const GROUPS: usize = 64;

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
    /// Escalas de dos en dos: las de los 32 pesos `j` de la fila `r`, en `sc[j][r]`.
    sc: [[[i16; 2]; ROWS]; 8],
    /// Mínimos, igual.
    mn: [[[i16; 2]; ROWS]; 8],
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
    w: Vec<u8>,
    blocks: Vec<QBlock>,
    block: Box<Block>,
    /// Las cuatro sumas parciales de cada vector.
    acc: Vec<[[f64; ROWS]; 4]>,
}

impl<'a> Panel<'a> {
    /// `true` si conviene un panel para `count` vectores.
    pub(super) fn suits(matrix: &Matrix, simd: Simd, count: usize) -> bool {
        simd >= Simd::Avx2 && count > 1 && matrix.dtype.block().0 == 256
    }

    /// Un panel para `count` vectores. `simd` debe ser un nivel de esta CPU, de
    /// AVX2 en adelante, y la matriz, de bloques de 256 (ver [`suits`](Self::suits)).
    pub(super) fn new(matrix: &'a Matrix, simd: Simd, count: usize) -> Panel<'a> {
        assert!(Panel::suits(matrix, simd, count.max(2)) && simd <= Simd::best());
        Panel {
            matrix,
            simd,
            w: vec![0; ROWS * matrix.cols],
            blocks: vec![QBlock::default(); ROWS * (matrix.cols / 256)],
            block: Box::new(Block {
                w: [[[0; 4]; ROWS]; GROUPS],
                sc: [[[0; 2]; ROWS]; 8],
                mn: [[[0; 2]; ROWS]; 8],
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
        assert!(held <= ROWS && xs.len() == self.acc.len());
        assert!(xs
            .iter()
            .all(|x| x.q.len() == cols && x.d.len() == count && x.bsum.len() == 16 * count));
        for r in 0..held {
            let row = self.matrix.row_data(first + r);
            let blocks = &mut self.blocks[r * count..(r + 1) * count];
            unpack_row(true, dtype, row, blocks, &mut self.w[r * cols..(r + 1) * cols]);
        }
        self.acc.fill([[0.0; ROWS]; 4]);
        for b in 0..count {
            // SAFETY: la CPU tiene las instrucciones de `simd` (comprobado en
            // `new`); `b < count`, y las longitudes se comprueban arriba.
            unsafe {
                self.weave(b);
                match (self.simd, matches!(dtype, MatrixDtype::Q4_K | MatrixDtype::Q5_K)) {
                    (Simd::Avx512, true) => self.add_block::<true, true>(b, xs),
                    (Simd::Avx512, false) => self.add_block::<true, false>(b, xs),
                    (_, true) => self.add_block::<false, true>(b, xs),
                    (_, false) => self.add_block::<false, false>(b, xs),
                }
            }
        }
        for (v, acc) in self.acc.iter().enumerate() {
            for r in 0..held {
                put(v, first + r, (acc[0][r] + acc[1][r]) + (acc[2][r] + acc[3][r]));
            }
        }
    }

    /// Entrelaza el bloque `b` de todas las filas.
    ///
    /// # Safety
    /// La CPU debe tener AVX2, y la matriz, más de `b` bloques por fila.
    #[target_feature(enable = "avx2")]
    unsafe fn weave(&mut self, b: usize) {
        let (cols, count) = (self.matrix.cols, self.matrix.cols / 256);
        let block = &mut *self.block;
        let step = count * std::mem::size_of::<QBlock>();
        for half in 0..2 {
            let rows = self.w.as_ptr().add(8 * half * cols + 256 * b);
            for (k, groups) in block.w.chunks_exact_mut(8).enumerate() {
                // SAFETY: ocho filas de 32 bytes y ocho grupos de 64.
                transpose(rows.add(32 * k), cols, groups[0][8 * half..].as_mut_ptr().cast());
            }
            let scales = self.blocks.as_ptr().add(8 * half * count + b);
            // SAFETY: `sc` y `mn` tienen 32 bytes por fila, y su copia entrelazada,
            // ocho grupos de 64. `addr_of!` no crea referencias.
            transpose(
                std::ptr::addr_of!((*scales).sc).cast(),
                step,
                block.sc[0][8 * half..].as_mut_ptr().cast(),
            );
            transpose(
                std::ptr::addr_of!((*scales).mn).cast(),
                step,
                block.mn[0][8 * half..].as_mut_ptr().cast(),
            );
        }
        for r in 0..ROWS {
            let scales = &self.blocks[r * count + b];
            (block.d[r], block.m[r]) = (scales.d as f64, scales.m as f64);
        }
    }

    /// Suma el bloque `b` por cada vector. `WIDE`: cada escala vale para 32
    /// pesos (Q4_K y Q5_K), no para 16.
    ///
    /// # Safety
    /// La CPU debe tener AVX2 y, con `VNNI`, AVX-512 F, BW, VL y VNNI; cada
    /// vector, más de `b` bloques.
    #[target_feature(enable = "avx2")]
    unsafe fn add_block<const VNNI: bool, const WIDE: bool>(&mut self, b: usize, xs: &[Q8Activations]) {
        let block = &*self.block;
        let fold = self.blocks[b].fold;
        for (x, acc) in xs.iter().zip(&mut self.acc) {
            let (q, bsum) = (x.q.as_ptr().add(256 * b), x.bsum.as_ptr().add(16 * b));
            let mut sums = Sums {
                products: [0; ROWS],
                minimums: [0; ROWS],
            };
            if VNNI {
                sums_avx512::<WIDE>(block, q, bsum, &mut sums);
            } else {
                sums_avx2::<WIDE>(block, q, bsum, &mut sums);
            }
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

/// Traspone ocho filas de ocho valores de 32 bits: las filas de `from` distan
/// `step` bytes y las de `to`, 64.
///
/// # Safety
/// La CPU debe tener AVX2 y los punteros llegar a esos valores.
#[inline]
#[target_feature(enable = "avx2")]
unsafe fn transpose(from: *const u8, step: usize, to: *mut u8) {
    // Cada registro junta la misma mitad de las filas `r` y `r + 4`.
    let pair = |r: usize, half: usize| {
        let low = _mm_loadu_si128(from.add(r * step + 16 * half).cast());
        let high = _mm_loadu_si128(from.add((r + 4) * step + 16 * half).cast());
        _mm256_inserti128_si256::<1>(_mm256_castsi128_si256(low), high)
    };
    for half in 0..2 {
        let (a, b, c, d) = (pair(0, half), pair(1, half), pair(2, half), pair(3, half));
        let (ab, cd) = (_mm256_unpacklo_epi32(a, b), _mm256_unpacklo_epi32(c, d));
        let (ef, gh) = (_mm256_unpackhi_epi32(a, b), _mm256_unpackhi_epi32(c, d));
        let out = [
            _mm256_unpacklo_epi64(ab, cd),
            _mm256_unpackhi_epi64(ab, cd),
            _mm256_unpacklo_epi64(ef, gh),
            _mm256_unpackhi_epi64(ef, gh),
        ];
        for (k, value) in out.into_iter().enumerate() {
            _mm256_storeu_si256(to.add(64 * (4 * half + k)).cast(), value);
        }
    }
}

/// Las sumas de un bloque con AVX2.
///
/// # Safety
/// La CPU debe tener AVX2, `q` 256 valores y `bsum`, 16.
#[target_feature(enable = "avx2")]
unsafe fn sums_avx2<const WIDE: bool>(block: &Block, q: *const i8, bsum: *const i16, out: &mut Sums) {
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
            let scale = if WIDE {
                pair
            } else if s % 2 == 0 {
                _mm256_shufflehi_epi16::<0b10_10_00_00>(_mm256_shufflelo_epi16::<0b10_10_00_00>(pair))
            } else {
                _mm256_shufflehi_epi16::<0b11_11_01_01>(_mm256_shufflelo_epi16::<0b11_11_01_01>(pair))
            };
            // Sin desbordar 16 bits: ocho sumas de dos productos de 31 * 127, o
            // dos de 63 * 127.
            let run = match WIDE {
                true => 4,
                false => 2,
            };
            for start in (0..groups).step_by(run) {
                let mut sum = _mm256_setzero_si256();
                for g in start..start + run {
                    let (w, x) = group(g);
                    sum = _mm256_add_epi16(sum, _mm256_maddubs_epi16(w, x));
                }
                products = _mm256_add_epi32(products, _mm256_madd_epi16(sum, scale));
            }
        }
        for (j, pair) in block.mn.iter().enumerate() {
            let sums = _mm256_set1_epi32(bsum.add(2 * j).cast::<i32>().read_unaligned());
            minimums = _mm256_add_epi32(minimums, _mm256_madd_epi16(at(pair.as_ptr().cast()), sums));
        }
        // SAFETY: ocho valores de los `ROWS` de cada suma.
        _mm256_storeu_si256(out.products.as_mut_ptr().add(8 * half).cast(), products);
        _mm256_storeu_si256(out.minimums.as_mut_ptr().add(8 * half).cast(), minimums);
    }
}

/// Las sumas de un bloque con AVX-512 VNNI.
///
/// # Safety
/// La CPU debe tener AVX-512 F, BW, VL y VNNI, `q` 256 valores y `bsum`, 16.
#[target_feature(enable = "avx2")]
unsafe fn sums_avx512<const WIDE: bool>(block: &Block, q: *const i8, bsum: *const i16, out: &mut Sums) {
    // Un grupo de cuatro pesos de cada fila por los mismos cuatro valores.
    macro_rules! group {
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
                group!("zmm19", "0"), group!("zmm19", "1"), group!("zmm19", "2"), group!("zmm19", "3"),
                group!("zmm20", "4"), group!("zmm20", "5"), group!("zmm20", "6"), group!("zmm20", "7"),
                "vpsrad zmm21, zmmword ptr [{sc}], 16",
                $($middle,)*
                "vpmulld zmm20, zmm20, zmm21",
                $last,
                "vpaddd zmm16, zmm16, zmm20",
                "add {w}, 512",
                "add {q}, 32",
                "add {sc}, 64",
                "dec {n:e}",
                "jnz 2b",
                "vmovdqa64 zmmword ptr [{out}], zmm16",
                "vmovdqa64 zmmword ptr [{out} + 64], zmm17",
                w = inout(reg) block.w.as_ptr() => _,
                sc = inout(reg) block.sc.as_ptr() => _,
                mn = in(reg) block.mn.as_ptr(),
                q = inout(reg) q => _,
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
            "vpslld zmm22, zmmword ptr [{sc}], 16", "vpsrad zmm22, zmm22, 16", "vpmulld zmm19, zmm19, zmm22";
            "vpaddd zmm16, zmm16, zmm19"
        );
    }
}
