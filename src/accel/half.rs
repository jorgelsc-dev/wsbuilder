//! La caché KV en `f16` y su atención, para `native`.
//!
//! Un trozo del prompt son muchas consultas sobre las mismas claves: se pasan a
//! `f32` una vez, de [`CHUNK`] en [`CHUNK`] posiciones para que no salgan de la
//! caché L1, y sirven a todas. Cada producto lleva [`LANES`] sumas parciales en
//! `f32` y cada mezcla suma las posiciones en orden: los bits no dependen del
//! nivel SIMD ni de cuántas consultas vayan juntas.

use super::{fast_softmax, half_to_f32, AttendScratch, Attention, KvValue, Query, Simd};

/// Un `f16`: lo que guarda la caché de `native`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(transparent)]
pub(crate) struct Half(pub(crate) u16);

/// Posiciones que se convierten a `f32` de una vez.
const CHUNK: usize = 32;
/// Sumas parciales de un producto escalar.
pub(super) const LANES: usize = 16;

impl Half {
    /// El `f16` más cercano, y al par en los empates, como
    /// [`f64_to_f16_bits`](crate::weights::f64_to_f16_bits), pero sin saltos: se
    /// vectoriza. Fuera del rango de `f16`, el valor mayor con su signo.
    #[inline(always)]
    pub(super) fn from_f64(value: f64) -> Half {
        /// 2^28: su último bit vale 2^-24, lo mismo que el de un `f16` subnormal.
        const SMALL: f64 = (1u64 << 28) as f64;
        /// 2^-14, el menor `f16` normal.
        const NORMAL: f64 = 1.0 / (1u64 << 14) as f64;
        let bits = value.to_bits();
        let size = bits & (u64::MAX >> 1);
        // Normal: redondea al bit 42 y cambia el sesgo del exponente.
        let rounded = (size + ((1 << 41) - 1) + ((size >> 42) & 1)) >> 42;
        let normal = rounded.wrapping_sub((1023 - 15) << 10);
        let small = (f64::from_bits(size) + SMALL).to_bits() - SMALL.to_bits();
        let half = if size < NORMAL.to_bits() { small } else { normal };
        let half = if half > 0x7bff { 0x7bff } else { half };
        let half = if size == f64::INFINITY.to_bits() { 0x7c00 } else { half };
        let half = if size > f64::INFINITY.to_bits() { 0x7e00 } else { half };
        Half((half | ((bits >> 48) & 0x8000)) as u16)
    }
}

#[inline(always)]
fn append_body(row: &mut Vec<Half>, values: &[f64]) {
    let start = row.len();
    row.resize(start + values.len(), Half(0));
    for (slot, &value) in row[start..].iter_mut().zip(values) {
        *slot = Half::from_f64(value);
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn append_avx2(row: &mut Vec<Half>, values: &[f64]) {
    append_body(row, values)
}

impl KvValue for Half {
    fn append(simd: Simd, row: &mut Vec<Half>, values: &[f64]) {
        #[cfg(target_arch = "x86_64")]
        if simd >= Simd::Avx2 {
            // SAFETY: la CPU tiene AVX2 (comprobado al crear el backend).
            return unsafe { append_avx2(row, values) };
        }
        let _ = simd;
        append_body(row, values)
    }

    fn attend(how: &Attention, queries: &mut [Query<'_>], keys: &[Half], values: &[Half], scratch: &mut AttendScratch) {
        let simd = how.simd;
        let Some(width) = queries.first().map(|query| query.q.len()) else {
            return;
        };
        let first = queries.iter().map(|query| query.start).min().unwrap_or(0);
        let end = queries.iter().map(|query| query.end).max().unwrap_or(0);
        let chunks = || (first..end).step_by(CHUNK).map(|from| from..end.min(from + CHUNK));
        // Las posiciones de un trozo que ve una consulta.
        let seen = |query: &Query<'_>, chunk: &std::ops::Range<usize>| {
            let from = query.start.max(chunk.start);
            from..query.end.min(chunk.end).max(from)
        };
        let span = end - first;
        let AttendScratch {
            scores,
            rows,
            floats,
            weights,
            mixes,
        } = scratch;
        rows.resize(CHUNK * width, 0.0);
        scores.resize(queries.len() * span, 0.0);
        weights.resize(queries.len() * span, 0.0);
        floats.clear();
        floats.extend(queries.iter().flat_map(|query| query.q).map(|&v| v as f32));
        for chunk in chunks() {
            let rows = &mut rows[..chunk.len() * width];
            widen(simd, &keys[chunk.start * width..chunk.end * width], rows);
            for (j, query) in queries.iter().enumerate() {
                let seen = seen(query, &chunk);
                let rows = &rows[(seen.start - chunk.start) * width..(seen.end - chunk.start) * width];
                let scores = &mut scores[j * span..][seen.start - first..seen.end - first];
                dots(simd, &floats[j * width..(j + 1) * width], rows, scores);
            }
        }
        for (j, query) in queries.iter().enumerate() {
            let held = j * span + query.start - first..j * span + query.end - first;
            let scores = &mut scores[held.clone()];
            for score in scores.iter_mut() {
                *score *= how.scale;
            }
            if let Some(cap) = how.softcap {
                for score in scores.iter_mut() {
                    *score = (*score / cap).tanh() * cap;
                }
            }
            fast_softmax(simd, scores, &mut weights[held]);
        }
        mixes.clear();
        mixes.resize(queries.len() * width, 0.0);
        for chunk in chunks() {
            let rows = &mut rows[..chunk.len() * width];
            widen(simd, &values[chunk.start * width..chunk.end * width], rows);
            for (j, query) in queries.iter().enumerate() {
                let seen = seen(query, &chunk);
                let rows = &rows[(seen.start - chunk.start) * width..(seen.end - chunk.start) * width];
                let weights = &weights[j * span..][seen.start - first..seen.end - first];
                mix(simd, &mut mixes[j * width..(j + 1) * width], weights, rows);
            }
        }
        for (query, mix) in queries.iter_mut().zip(mixes.chunks_exact(width)) {
            for (slot, &v) in query.out.iter_mut().zip(mix) {
                *slot = v as f64;
            }
        }
    }
}

/// Pasa `halves` a `f32`.
pub(super) fn widen(simd: Simd, halves: &[Half], out: &mut [f32]) {
    assert_eq!(halves.len(), out.len());
    let done = match simd {
        #[cfg(target_arch = "x86_64")]
        // SAFETY: la CPU tiene AVX2 y F16C (comprobado al crear el backend).
        Simd::Avx2 | Simd::AvxVnni | Simd::Avx512 => unsafe { x86::widen(halves, out) },
        #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
        Simd::Sse4 | Simd::Neon | Simd::Dotprod | Simd::I8mm => super::narrow::widen(halves, out),
        _ => 0,
    };
    for (slot, half) in out[done..].iter_mut().zip(&halves[done..]) {
        *slot = half_to_f32(half.0);
    }
}

/// El producto de `q` por cada fila de `rows`, en `out`.
pub(super) fn dots(simd: Simd, q: &[f32], rows: &[f32], out: &mut [f64]) {
    let width = q.len();
    assert!(width > 0 && rows.len() == out.len() * width);
    // Las filas que multiplican los registros, de cuatro en cuatro.
    let mut done = 0;
    if width % LANES == 0 {
        for (rows, out) in rows.chunks_exact(4 * width).zip(out.chunks_exact_mut(4)) {
            let sums = match simd {
                #[cfg(target_arch = "x86_64")]
                // SAFETY: la CPU tiene AVX-512 (comprobado al crear el backend).
                Simd::Avx512 => unsafe { x86::dot_4_avx512(q, rows) },
                #[cfg(target_arch = "x86_64")]
                // SAFETY: la CPU tiene AVX2 (comprobado al crear el backend).
                Simd::Avx2 | Simd::AvxVnni => unsafe { x86::dot_4(q, rows) },
                #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
                Simd::Sse4 | Simd::Neon | Simd::Dotprod | Simd::I8mm => super::narrow::dot_4(q, rows),
                _ => break,
            };
            for (slot, sum) in out.iter_mut().zip(sums) {
                *slot = sum as f64;
            }
            done += 4;
        }
    }
    for (row, slot) in rows.chunks_exact(width).zip(out.iter_mut()).skip(done) {
        *slot = dot(q, row) as f64;
    }
}

/// Un producto escalar: el valor `k` va a la suma parcial `k % LANES`, y la cola
/// de menos de [`LANES`], a la primera.
fn dot(a: &[f32], b: &[f32]) -> f32 {
    let full = a.len() / LANES * LANES;
    let ((a, a_tail), (b, b_tail)) = (a.split_at(full), b.split_at(full));
    let mut acc = [0.0f32; LANES];
    for (a, b) in a.chunks_exact(LANES).zip(b.chunks_exact(LANES)) {
        for ((slot, x), y) in acc.iter_mut().zip(a).zip(b) {
            *slot += x * y;
        }
    }
    for (x, y) in a_tail.iter().zip(b_tail) {
        acc[0] += x * y;
    }
    let half: [f32; 8] = std::array::from_fn(|k| acc[k] + acc[k + 8]);
    let quarter: [f32; 4] = std::array::from_fn(|k| half[k] + half[k + 4]);
    (quarter[0] + quarter[1]) + (quarter[2] + quarter[3])
}

/// Suma a `mix` cada fila de `rows` por su peso, en orden.
pub(super) fn mix(simd: Simd, mix: &mut [f32], weights: &[f32], rows: &[f32]) {
    assert_eq!(rows.len(), weights.len() * mix.len());
    // Las columnas que suman los registros: de 64 en 64, y de ocho en ocho.
    let (wide, done) = match simd {
        Simd::None => (0, 0),
        _ => (mix.len() / 64 * 64, mix.len() / 8 * 8),
    };
    match simd {
        #[cfg(target_arch = "x86_64")]
        // SAFETY: la CPU tiene AVX2, y AVX-512 en su nivel (comprobado al crear
        // el backend).
        Simd::Avx2 | Simd::AvxVnni | Simd::Avx512 => unsafe {
            if simd == Simd::Avx512 {
                x86::mix_64_avx512(mix, 0..wide, weights, rows);
            } else {
                x86::mix_columns::<8>(mix, 0..wide, weights, rows);
            }
            x86::mix_columns::<1>(mix, wide..done, weights, rows);
        },
        #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
        Simd::Sse4 | Simd::Neon | Simd::Dotprod | Simd::I8mm => {
            super::narrow::mix_columns::<8>(mix, 0..wide, weights, rows);
            super::narrow::mix_columns::<2>(mix, wide..done, weights, rows);
        }
        _ => {}
    }
    for (row, weight) in rows.chunks_exact(mix.len().max(1)).zip(weights) {
        for (slot, v) in mix[done..].iter_mut().zip(&row[done..]) {
            *slot += weight * v;
        }
    }
}

#[cfg(target_arch = "x86_64")]
mod x86 {
    use super::{Half, LANES};
    use std::arch::asm;
    use std::arch::x86_64::*;

    /// Convierte los valores de ocho en ocho y devuelve cuántos.
    ///
    /// # Safety
    /// La CPU debe tener AVX2 y F16C.
    #[target_feature(enable = "avx2,f16c")]
    pub(super) unsafe fn widen(halves: &[Half], out: &mut [f32]) -> usize {
        for (halves, out) in halves.chunks_exact(8).zip(out.chunks_exact_mut(8)) {
            // SAFETY: ocho valores en cada trozo; `Half` es un `u16`.
            let value = _mm256_cvtph_ps(_mm_loadu_si128(halves.as_ptr().cast()));
            _mm256_storeu_ps(out.as_mut_ptr(), value);
        }
        halves.len() / 8 * 8
    }

    /// El producto de `q`, que mide un múltiplo de [`LANES`], por cuatro filas.
    ///
    /// # Safety
    /// La CPU debe tener AVX2.
    #[target_feature(enable = "avx2")]
    pub(super) unsafe fn dot_4(q: &[f32], rows: &[f32]) -> [f32; 4] {
        let width = q.len();
        assert!(width % LANES == 0 && rows.len() == 4 * width);
        let mut acc = [[_mm256_setzero_ps(); 2]; 4];
        for at in (0..width).step_by(LANES) {
            // SAFETY: 16 valores de `q` y de cada fila.
            let (low, high) = (
                _mm256_loadu_ps(q.as_ptr().add(at)),
                _mm256_loadu_ps(q.as_ptr().add(at + 8)),
            );
            for (r, acc) in acc.iter_mut().enumerate() {
                let row = rows.as_ptr().add(r * width + at);
                acc[0] = _mm256_add_ps(acc[0], _mm256_mul_ps(low, _mm256_loadu_ps(row)));
                acc[1] = _mm256_add_ps(acc[1], _mm256_mul_ps(high, _mm256_loadu_ps(row.add(8))));
            }
        }
        reduce(acc)
    }

    /// La suma de las 16 sumas parciales de cada producto.
    #[inline]
    #[target_feature(enable = "avx2")]
    unsafe fn reduce(acc: [[__m256; 2]; 4]) -> [f32; 4] {
        let mut quarters = [_mm_setzero_ps(); 4];
        for (slot, [low, high]) in quarters.iter_mut().zip(acc) {
            let half = _mm256_add_ps(low, high);
            *slot = _mm_add_ps(_mm256_castps256_ps128(half), _mm256_extractf128_ps::<1>(half));
        }
        let [a, b, c, d] = quarters;
        let mut out = [0.0; 4];
        // SAFETY: `out` tiene cuatro valores.
        _mm_storeu_ps(out.as_mut_ptr(), _mm_hadd_ps(_mm_hadd_ps(a, b), _mm_hadd_ps(c, d)));
        out
    }

    /// [`dot_4`] con las 16 sumas parciales en un registro. En ensamblador: los
    /// intrínsecos de AVX-512 no están en la versión mínima de Rust.
    ///
    /// # Safety
    /// La CPU debe tener AVX-512 F.
    #[target_feature(enable = "avx2")]
    pub(super) unsafe fn dot_4_avx512(q: &[f32], rows: &[f32]) -> [f32; 4] {
        let width = q.len();
        assert!(width > 0 && width % LANES == 0 && rows.len() == 4 * width);
        let mut acc = [[_mm256_setzero_ps(); 2]; 4];
        // SAFETY: cada vuelta lee 16 valores de `q` y de cada fila, y son
        // `width / 16` vueltas; `acc` mide cuatro registros.
        asm!(
            "vpxord zmm16, zmm16, zmm16",
            "vpxord zmm17, zmm17, zmm17",
            "vpxord zmm18, zmm18, zmm18",
            "vpxord zmm19, zmm19, zmm19",
            "2:",
            "vmovups zmm20, zmmword ptr [{q}]",
            "vmulps zmm21, zmm20, zmmword ptr [{row}]",
            "vmulps zmm22, zmm20, zmmword ptr [{row} + {stride}]",
            "vmulps zmm23, zmm20, zmmword ptr [{row} + 2 * {stride}]",
            "vmulps zmm20, zmm20, zmmword ptr [{last}]",
            "vaddps zmm16, zmm16, zmm21",
            "vaddps zmm17, zmm17, zmm22",
            "vaddps zmm18, zmm18, zmm23",
            "vaddps zmm19, zmm19, zmm20",
            "add {q}, 64",
            "add {row}, 64",
            "add {last}, 64",
            "dec {n}",
            "jnz 2b",
            "vmovups zmmword ptr [{acc}], zmm16",
            "vmovups zmmword ptr [{acc} + 64], zmm17",
            "vmovups zmmword ptr [{acc} + 128], zmm18",
            "vmovups zmmword ptr [{acc} + 192], zmm19",
            q = inout(reg) q.as_ptr() => _,
            row = inout(reg) rows.as_ptr() => _,
            last = inout(reg) rows.as_ptr().add(3 * width) => _,
            stride = in(reg) 4 * width,
            n = inout(reg) width / LANES => _,
            acc = in(reg) acc.as_mut_ptr(),
            out("zmm16") _, out("zmm17") _, out("zmm18") _, out("zmm19") _,
            out("zmm20") _, out("zmm21") _, out("zmm22") _, out("zmm23") _,
            options(nostack),
        );
        reduce(acc)
    }

    /// [`mix_columns`] de 64 en 64 columnas, en cuatro registros.
    ///
    /// # Safety
    /// La CPU debe tener AVX-512 F.
    #[target_feature(enable = "avx2")]
    pub(super) unsafe fn mix_64_avx512(
        mix: &mut [f32],
        columns: std::ops::Range<usize>,
        weights: &[f32],
        rows: &[f32],
    ) {
        let width = mix.len();
        assert!(columns.end <= width && columns.len() % 64 == 0 && rows.len() == weights.len() * width);
        if weights.is_empty() {
            return;
        }
        for first in columns.step_by(64) {
            // SAFETY: las columnas `first..first + 64` están en `mix` y en cada
            // fila de `rows`, que tiene una por peso.
            asm!(
                "vmovups zmm16, zmmword ptr [{mix}]",
                "vmovups zmm17, zmmword ptr [{mix} + 64]",
                "vmovups zmm18, zmmword ptr [{mix} + 128]",
                "vmovups zmm19, zmmword ptr [{mix} + 192]",
                "2:",
                "vbroadcastss zmm20, dword ptr [{weight}]",
                "vmulps zmm21, zmm20, zmmword ptr [{row}]",
                "vmulps zmm22, zmm20, zmmword ptr [{row} + 64]",
                "vmulps zmm23, zmm20, zmmword ptr [{row} + 128]",
                "vmulps zmm20, zmm20, zmmword ptr [{row} + 192]",
                "vaddps zmm16, zmm16, zmm21",
                "vaddps zmm17, zmm17, zmm22",
                "vaddps zmm18, zmm18, zmm23",
                "vaddps zmm19, zmm19, zmm20",
                "add {weight}, 4",
                "add {row}, {stride}",
                "dec {n}",
                "jnz 2b",
                "vmovups zmmword ptr [{mix}], zmm16",
                "vmovups zmmword ptr [{mix} + 64], zmm17",
                "vmovups zmmword ptr [{mix} + 128], zmm18",
                "vmovups zmmword ptr [{mix} + 192], zmm19",
                mix = in(reg) mix.as_mut_ptr().add(first),
                weight = inout(reg) weights.as_ptr() => _,
                // La última suma puede salirse de `rows`: por eso es un registro.
                row = inout(reg) rows.as_ptr().add(first) => _,
                stride = in(reg) 4 * width,
                n = inout(reg) weights.len() => _,
                out("zmm16") _, out("zmm17") _, out("zmm18") _, out("zmm19") _,
                out("zmm20") _, out("zmm21") _, out("zmm22") _, out("zmm23") _,
                options(nostack),
            );
        }
    }

    /// Las columnas `columns` de [`mix`](super::mix), de `8 * N` en `8 * N`: cada
    /// grupo recorre todas las filas sin salir de los registros.
    ///
    /// # Safety
    /// La CPU debe tener AVX2.
    #[target_feature(enable = "avx2")]
    pub(super) unsafe fn mix_columns<const N: usize>(
        mix: &mut [f32],
        columns: std::ops::Range<usize>,
        weights: &[f32],
        rows: &[f32],
    ) {
        let width = mix.len();
        assert!(columns.end <= width && columns.len() % (8 * N) == 0 && rows.len() == weights.len() * width);
        for first in columns.step_by(8 * N) {
            let mut sums = [_mm256_setzero_ps(); N];
            for (k, sum) in sums.iter_mut().enumerate() {
                // SAFETY: ocho valores dentro de `columns`.
                *sum = _mm256_loadu_ps(mix.as_ptr().add(first + 8 * k));
            }
            for (r, &weight) in weights.iter().enumerate() {
                let scale = _mm256_set1_ps(weight);
                let row = rows.as_ptr().add(r * width + first);
                for (k, sum) in sums.iter_mut().enumerate() {
                    // SAFETY: las mismas columnas de la fila `r`.
                    *sum = _mm256_add_ps(*sum, _mm256_mul_ps(scale, _mm256_loadu_ps(row.add(8 * k))));
                }
            }
            for (k, sum) in sums.into_iter().enumerate() {
                _mm256_storeu_ps(mix.as_mut_ptr().add(first + 8 * k), sum);
            }
        }
    }
}
