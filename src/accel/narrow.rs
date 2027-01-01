//! Las cuentas en coma flotante con registros de 128 bits, para las CPU ARM y
//! las x86-64 sin AVX2: las mismas operaciones y en el mismo orden que las demás
//! versiones, así que los mismos bits.
//!
//! Solo usa instrucciones que tienen todas las CPU de su arquitectura (SSE2 o
//! NEON): no hay nada que comprobar antes de llamarla.

use super::half::{Half, LANES};
use ops::*;

#[cfg(target_arch = "aarch64")]
pub(super) use ops::load_half;

#[cfg(target_arch = "x86_64")]
mod ops {
    pub(super) use std::arch::x86_64::__m128 as F32x4;
    use std::arch::x86_64::*;

    /// Filas que se multiplican a la vez: hay 16 registros.
    pub(super) const GROUP: usize = 1;

    macro_rules! ops {
        ($($name:ident = $op:ident($($arg:ident: $type:ty),*) -> $out:ty;)*) => {
            $(#[inline(always)]
            pub(super) unsafe fn $name($($arg: $type),*) -> $out {
                $op($($arg),*)
            })*
        };
    }
    ops! {
        load = _mm_loadu_ps(at: *const f32) -> F32x4;
        splat = _mm_set1_ps(v: f32) -> F32x4;
        add = _mm_add_ps(a: F32x4, b: F32x4) -> F32x4;
        mul = _mm_mul_ps(a: F32x4, b: F32x4) -> F32x4;
    }

    #[inline(always)]
    pub(super) unsafe fn store(at: *mut f32, v: F32x4) {
        _mm_storeu_ps(at, v)
    }

    /// Las sumas de los pares seguidos de `a`, y luego los de `b`.
    #[inline(always)]
    pub(super) unsafe fn pairs(a: F32x4, b: F32x4) -> F32x4 {
        _mm_add_ps(
            _mm_shuffle_ps::<0b10_00_10_00>(a, b),
            _mm_shuffle_ps::<0b11_01_11_01>(a, b),
        )
    }

    /// Cuatro `f16`, como `half_to_f32`.
    #[inline(always)]
    pub(super) unsafe fn load_half(at: *const u16) -> F32x4 {
        let bits = _mm_unpacklo_epi16(_mm_loadl_epi64(at.cast()), _mm_setzero_si128());
        let size = _mm_and_si128(bits, _mm_set1_epi32(0x7fff));
        let sign = _mm_slli_epi32::<16>(_mm_xor_si128(bits, size));
        let wide = _mm_slli_epi32::<13>(size);
        let least = _mm_set1_epi32(0x3880_0000);
        let small = _mm_sub_ps(_mm_castsi128_ps(_mm_add_epi32(wide, least)), _mm_castsi128_ps(least));
        let subnormal = _mm_cmplt_epi32(size, _mm_set1_epi32(0x400));
        let special = _mm_and_si128(
            _mm_cmpgt_epi32(size, _mm_set1_epi32(0x7bff)),
            _mm_set1_epi32(0x7f80_0000),
        );
        let normal = _mm_or_si128(_mm_add_epi32(wide, _mm_set1_epi32(112 << 23)), special);
        let value = _mm_or_si128(
            _mm_and_si128(subnormal, _mm_castps_si128(small)),
            _mm_andnot_si128(subnormal, normal),
        );
        _mm_castsi128_ps(_mm_or_si128(value, sign))
    }
}

#[cfg(target_arch = "aarch64")]
mod ops {
    pub(super) use std::arch::aarch64::float32x4_t as F32x4;
    use std::arch::aarch64::*;

    /// Filas que se multiplican a la vez: hay 32 registros.
    pub(super) const GROUP: usize = 4;

    macro_rules! ops {
        ($($name:ident = $op:ident($($arg:ident: $type:ty),*) -> $out:ty;)*) => {
            $(#[inline(always)]
            pub(super) unsafe fn $name($($arg: $type),*) -> $out {
                $op($($arg),*)
            })*
        };
    }
    ops! {
        load = vld1q_f32(at: *const f32) -> F32x4;
        splat = vdupq_n_f32(v: f32) -> F32x4;
        add = vaddq_f32(a: F32x4, b: F32x4) -> F32x4;
        mul = vmulq_f32(a: F32x4, b: F32x4) -> F32x4;
    }

    #[inline(always)]
    pub(super) unsafe fn store(at: *mut f32, v: F32x4) {
        vst1q_f32(at, v)
    }

    /// Las sumas de los pares seguidos de `a`, y luego los de `b`.
    #[inline(always)]
    pub(super) unsafe fn pairs(a: F32x4, b: F32x4) -> F32x4 {
        vpaddq_f32(a, b)
    }

    /// Cuatro `f16`. En ensamblador: Rust no tiene estable su intrínseco.
    #[inline(always)]
    pub(in crate::accel) unsafe fn load_half(at: *const u16) -> F32x4 {
        let out: F32x4;
        std::arch::asm!(
            "fcvtl {0:v}.4s, {1:v}.4h",
            out(vreg) out, in(vreg) vld1_u16(at),
            options(pure, nomem, nostack, preserves_flags),
        );
        out
    }
}

/// Pasa los `f16` a `f32` de cuatro en cuatro y devuelve cuántos.
pub(super) fn widen(halves: &[Half], out: &mut [f32]) -> usize {
    for (halves, out) in halves.chunks_exact(4).zip(out.chunks_exact_mut(4)) {
        // SAFETY: cuatro valores en cada trozo; `Half` es un `u16`.
        unsafe { store(out.as_mut_ptr(), load_half(halves.as_ptr().cast())) };
    }
    halves.len() / 4 * 4
}

/// El producto de `q`, que mide un múltiplo de [`LANES`], por cuatro filas.
pub(super) fn dot_4(q: &[f32], rows: &[f32]) -> [f32; 4] {
    let width = q.len();
    assert!(width % LANES == 0 && rows.len() == 4 * width);
    let mut out = [0.0; 4];
    // SAFETY: las longitudes se comprueban arriba.
    unsafe {
        let mut quarters = [splat(0.0); 4];
        for first in (0..4).step_by(GROUP) {
            let mut acc = [[splat(0.0); LANES / 4]; GROUP];
            for at in (0..width).step_by(LANES) {
                for (r, acc) in acc.iter_mut().enumerate() {
                    let row = rows.as_ptr().add((first + r) * width + at);
                    for (j, sum) in acc.iter_mut().enumerate() {
                        *sum = add(*sum, mul(load(q.as_ptr().add(at + 4 * j)), load(row.add(4 * j))));
                    }
                }
            }
            for (slot, [a, b, c, d]) in quarters[first..].iter_mut().zip(acc) {
                *slot = add(add(a, c), add(b, d));
            }
        }
        let [a, b, c, d] = quarters;
        store(out.as_mut_ptr(), pairs(pairs(a, b), pairs(c, d)));
    }
    out
}

/// Suma a las columnas `columns` de `mix`, de `4 * N` en `4 * N`, cada fila de
/// `rows` por su peso, sin salir de los registros.
pub(super) fn mix_columns<const N: usize>(
    mix: &mut [f32],
    columns: std::ops::Range<usize>,
    weights: &[f32],
    rows: &[f32],
) {
    let width = mix.len();
    assert!(columns.end <= width && columns.len() % (4 * N) == 0 && rows.len() == weights.len() * width);
    for first in columns.step_by(4 * N) {
        // SAFETY: las columnas `first..first + 4 * N` están en `mix` y en cada
        // fila de `rows`.
        unsafe {
            let mut sums = [splat(0.0); N];
            for (k, sum) in sums.iter_mut().enumerate() {
                *sum = load(mix.as_ptr().add(first + 4 * k));
            }
            for (r, &weight) in weights.iter().enumerate() {
                let (scale, row) = (splat(weight), rows.as_ptr().add(r * width + first));
                for (k, sum) in sums.iter_mut().enumerate() {
                    *sum = add(*sum, mul(scale, load(row.add(4 * k))));
                }
            }
            for (k, sum) in sums.into_iter().enumerate() {
                store(mix.as_mut_ptr().add(first + 4 * k), sum);
            }
        }
    }
}
