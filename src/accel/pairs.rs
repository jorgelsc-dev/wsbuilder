//! Productos en int8 para varios vectores a la vez en ARM de 64 bits: dos filas por
//! dos vectores en cada registro.
//!
//! Los pesos de cada dos filas se entrelazan de ocho en ocho bytes, y los valores de
//! cada dos vectores, igual. Así `smmla` (i8mm, ARMv8.6) hace de una vez los 32
//! productos de las cuatro combinaciones; sin ella, lo hacen dos `sdot`. Además, los
//! pesos se desempaquetan una vez para todos los vectores.
//!
//! Las sumas de cada bloque son enteras y las de coma flotante llevan el orden de
//! [`Row::dot`](super::int8::Row::dot): los bits son los mismos.

use std::arch::aarch64::*;

use super::int8::{
    factor, k_row, pack_large, pack_small, prefetch_at, sdot, signed, wide, Q8Activations, QBlock, GROUP, TABLE,
};
use super::narrow::load_half;
use super::{read_u16, Matrix, MatrixDtype, Simd};
use crate::weights::grids;

/// Filas de un panel.
pub(super) const ROWS: usize = 8;
/// Parejas de filas.
const PAIRS: usize = ROWS / 2;
/// Sumas parciales de cada producto.
const RUN: usize = 4;

/// 32 valores de dos filas o de dos vectores, entrelazados.
#[derive(Clone)]
#[repr(C, align(64))]
struct Line([i8; 2 * GROUP]);

impl Line {
    const ZERO: Line = Line([0; 2 * GROUP]);

    /// Pone los valores del vector `side` (0 o 1).
    fn set(&mut self, side: usize, values: &[i8]) {
        for (slot, values) in self.0.chunks_exact_mut(16).zip(values.chunks_exact(8)) {
            slot[8 * side..8 * side + 8].copy_from_slice(values);
        }
    }
}

/// La segunda parte de los valores de un grupo de 32 (ver [`Q8Activations`]).
struct Low {
    group: usize,
    q: Line,
    /// Con bloques de 32, lo que hace falta de cada vector que la tiene.
    sides: [Option<Side>; 2],
}

struct Side {
    /// El lugar del grupo entre los de ese vector: su suma parcial.
    slot: usize,
    d: f64,
    sum: f64,
}

/// Dos vectores de entrada entrelazados. Si son impares, el último va con ceros.
#[derive(Default)]
pub(super) struct Pair {
    /// Uno por cada 32 valores.
    q: Vec<Line>,
    /// Con bloques de 256, las veces de cada grupo: dos del primero y dos del segundo.
    times: Vec<[i32; 4]>,
    /// Con bloques de 256, las sumas de cada 16 valores de un bloque y un vector; si
    /// las escalas valen para 32, las de cada 32.
    sums: Vec<[[i16; 16]; 2]>,
    /// Con bloques de 32, la suma de cada uno.
    totals: Vec<[f64; 2]>,
    d: Vec<[f64; 2]>,
    lows: Vec<Low>,
    /// Si el vector tiene segunda parte en sus propias sumas.
    split: [bool; 2],
}

impl Pair {
    /// Los vectores de `xs`, uno o dos, para multiplicar `matrix`.
    pub(super) fn new(matrix: &Matrix, xs: &[Q8Activations]) -> Pair {
        let (size, cols) = (matrix.dtype.block().0, matrix.cols);
        let (large, count) = (size == 256, cols / size);
        let wide = matches!(
            matrix.dtype,
            MatrixDtype::Q4_K
                | MatrixDtype::Q5_K
                | MatrixDtype::IQ1_S
                | MatrixDtype::IQ2_XXS
                | MatrixDtype::IQ3_XXS
                | MatrixDtype::IQ3_S
                | MatrixDtype::IQ4_XS
        );
        assert!(matches!(xs.len(), 1 | 2));
        let mut pair = Pair {
            q: vec![Line::ZERO; cols / GROUP],
            times: vec![[1; 4]; if large { cols / GROUP } else { 0 }],
            sums: vec![[[0; 16]; 2]; if large { count } else { 0 }],
            totals: vec![[0.0; 2]; if large { 0 } else { count }],
            d: vec![[0.0; 2]; count],
            lows: Vec::new(),
            split: [false; 2],
        };
        for (side, x) in xs.iter().enumerate() {
            assert!(x.q.len() == cols && x.low.len() == cols && x.d.len() == count && x.bsum.len() == cols / 16);
            for (line, q) in pair.q.iter_mut().zip(x.q.chunks_exact(GROUP)) {
                line.set(side, q);
            }
            for (slot, &d) in pair.d.iter_mut().zip(&x.d) {
                slot[side] = d;
            }
            // Las dos mitades de un grupo comparten `times`.
            for (slot, times) in pair.times.iter_mut().zip(x.times.chunks_exact(2)) {
                slot[2 * side..2 * side + 2].fill(times[0].into());
            }
            for (slot, sums) in pair.sums.iter_mut().zip(x.bsum.chunks_exact(16)) {
                if wide {
                    // No pasan de 32 * 1020, que cabe.
                    for (slot, sums) in slot[side].iter_mut().zip(sums.chunks_exact(2)) {
                        *slot = sums[0] + sums[1];
                    }
                } else {
                    slot[side].copy_from_slice(sums);
                }
            }
            for (slot, sums) in pair.totals.iter_mut().zip(x.bsum.chunks_exact(2)) {
                slot[side] = f64::from(i32::from(sums[0]) + i32::from(sums[1]));
            }
            pair.split[side] = !large && !x.spikes.is_empty();
        }
        // Los grupos de los dos vectores, en orden y sin repetir.
        let mut groups: Vec<usize> = xs.iter().flat_map(|x| &x.spikes).map(|&g| g as usize).collect();
        groups.sort_unstable();
        groups.dedup();
        for group in groups {
            let (mut q, mut sides) = (Line::ZERO, [None, None]);
            for (side, x) in xs.iter().enumerate() {
                let Ok(slot) = x.spikes.binary_search(&(group as u32)) else {
                    continue;
                };
                let low = &x.low[GROUP * group..GROUP * (group + 1)];
                q.set(side, low);
                if !large {
                    sides[side] = Some(Side {
                        slot: slot % RUN,
                        d: x.d[group] * 0.125,
                        sum: low.iter().map(|&v| f64::from(v)).sum(),
                    });
                }
            }
            pair.lows.push(Low { group, q, sides });
        }
        pair
    }
}

/// `sum` más los productos de las dos filas de ocho bytes de `a` por las dos de `b`:
/// `a0 b0, a0 b1, a1 b0, a1 b1`. En ensamblador: Rust 1.75 no tiene estable su
/// intrínseco.
#[inline]
#[target_feature(enable = "neon,i8mm")]
unsafe fn smmla(mut sum: int32x4_t, a: int8x16_t, b: int8x16_t) -> int32x4_t {
    std::arch::asm!(
        "smmla {0:v}.4s, {1:v}.16b, {2:v}.16b",
        inout(vreg) sum, in(vreg) a, in(vreg) b,
        options(pure, nomem, nostack, preserves_flags),
    );
    sum
}

/// Los productos de los registros `from..to` de una pareja de filas, `w`, por otra de
/// vectores, `x`: las dos filas por el primer vector y las dos por el segundo.
///
/// # Safety
/// La CPU debe tener `dotprod` y, con `MM`, i8mm.
#[inline(always)]
unsafe fn square<const MM: bool>(w: &Line, x: &Line, from: usize, to: usize) -> int32x4_t {
    debug_assert!(from <= to && to <= 4);
    let (w, x) = (w.0.as_ptr(), x.0.as_ptr());
    // SAFETY: cuatro registros de 16 bytes en cada una.
    if MM {
        let mut sum = vdupq_n_s32(0);
        for k in from..to {
            sum = smmla(sum, vld1q_s8(x.add(16 * k)), vld1q_s8(w.add(16 * k)));
        }
        return sum;
    }
    let (mut first, mut second) = (vdupq_n_s32(0), vdupq_n_s32(0));
    for k in from..to {
        let w = vld1q_s8(w.add(16 * k));
        let twice = |at: usize| vreinterpretq_s8_s64(vld1q_dup_s64(x.add(at).cast()));
        first = sdot(first, w, twice(16 * k));
        second = sdot(second, w, twice(16 * k + 8));
    }
    vpaddq_s32(first, second)
}

/// Las escalas de un bloque de 256 de una pareja de filas.
#[derive(Clone, Copy, Default)]
struct Scales {
    /// Las de los pesos, de las dos filas juntas.
    sc: [[i32; 2]; 16],
    /// Los mínimos de cada fila; si valen para 32 pesos, en los ocho primeros.
    mn: [[i16; 16]; 2],
}

impl Scales {
    /// # Safety
    /// La CPU debe tener NEON, como todas.
    #[inline(always)]
    unsafe fn new<const BITS: usize>(rows: &[QBlock; 2]) -> Scales {
        let mut out = Scales::default();
        // SAFETY: 16 valores en cada vector.
        for half in 0..2 {
            let a = vld1q_s16(rows[0].sc.as_ptr().add(8 * half));
            let b = vld1q_s16(rows[1].sc.as_ptr().add(8 * half));
            let to = out.sc.as_mut_ptr().add(8 * half).cast::<i32>();
            for (k, both) in [vzip1q_s16(a, b), vzip2q_s16(a, b)].into_iter().enumerate() {
                vst1q_s32(to.add(8 * k), vmovl_s16(vget_low_s16(both)));
                vst1q_s32(to.add(8 * k + 4), vmovl_high_s16(both));
            }
        }
        for (row, mn) in rows.iter().zip(&mut out.mn) {
            if wide(BITS) {
                // Van por parejas iguales.
                let (a, b) = (vld1q_s16(row.mn.as_ptr()), vld1q_s16(row.mn.as_ptr().add(8)));
                vst1q_s16(mn.as_mut_ptr(), vuzp1q_s16(a, b));
            } else {
                *mn = row.mn;
            }
        }
        out
    }

    /// `sum` más los productos del grupo `g`, cada uno por su escala y por `times`.
    ///
    /// # Safety
    /// Como en [`square`]; `g < 8`.
    #[inline(always)]
    unsafe fn add<const MM: bool, const BITS: usize>(
        &self,
        sum: int32x4_t,
        g: usize,
        w: &Line,
        x: &Line,
        times: int32x4_t,
    ) -> int32x4_t {
        // SAFETY: dos valores de `sc`.
        let scale = |j: usize| vreinterpretq_s32_s64(vld1q_dup_s64(self.sc.as_ptr().add(j).cast()));
        if wide(BITS) {
            return vmlaq_s32(sum, vmulq_s32(square::<MM>(w, x, 0, 4), times), scale(2 * g));
        }
        let sum = vmlaq_s32(sum, vmulq_s32(square::<MM>(w, x, 0, 2), times), scale(2 * g));
        vmlaq_s32(sum, vmulq_s32(square::<MM>(w, x, 2, 4), times), scale(2 * g + 1))
    }

    /// Los mínimos de las dos filas por las sumas de los dos vectores, en el orden de
    /// [`square`].
    ///
    /// # Safety
    /// La CPU debe tener NEON, como todas.
    #[inline(always)]
    unsafe fn minimums<const BITS: usize>(&self, sums: &[[i16; 16]; 2]) -> int32x4_t {
        #[inline(always)]
        unsafe fn one<const BITS: usize>(mn: &[i16; 16], sums: &[i16; 16]) -> int32x4_t {
            // SAFETY: 16 valores cada uno.
            let (a, x) = (vld1q_s16(mn.as_ptr()), vld1q_s16(sums.as_ptr()));
            let sum = vmlal_high_s16(vmull_s16(vget_low_s16(a), vget_low_s16(x)), a, x);
            if wide(BITS) {
                return sum;
            }
            let (b, y) = (vld1q_s16(mn.as_ptr().add(8)), vld1q_s16(sums.as_ptr().add(8)));
            vmlal_high_s16(vmlal_s16(sum, vget_low_s16(b), vget_low_s16(y)), b, y)
        }
        if signed(BITS) {
            return vdupq_n_s32(0);
        }
        let first = vpaddq_s32(one::<BITS>(&self.mn[0], &sums[0]), one::<BITS>(&self.mn[1], &sums[0]));
        let second = vpaddq_s32(one::<BITS>(&self.mn[0], &sums[1]), one::<BITS>(&self.mn[1], &sums[1]));
        vpaddq_s32(first, second)
    }
}

/// Los dos primeros enteros de `v` o, con `side` 1, los dos últimos.
#[inline(always)]
unsafe fn half(v: int32x4_t, side: usize) -> float64x2_t {
    let half = if side == 0 { vget_low_s32(v) } else { vget_high_s32(v) };
    vcvtq_f64_s64(vmovl_s32(half))
}

/// Cada `f16` de `bits`.
#[inline(always)]
unsafe fn halves(bits: &[u16; ROWS]) -> [float64x2_t; PAIRS] {
    // SAFETY: cuatro valores cada vez.
    let (a, b) = (load_half(bits.as_ptr()), load_half(bits.as_ptr().add(4)));
    [
        vcvt_f64_f32(vget_low_f32(a)),
        vcvt_high_f64_f32(a),
        vcvt_f64_f32(vget_low_f32(b)),
        vcvt_high_f64_f32(b),
    ]
}

/// Suma `value` a los dos valores de `slot`.
///
/// # Safety
/// `slot` debe tenerlos.
#[inline(always)]
unsafe fn add_to(slot: *mut f64, value: float64x2_t) {
    vst1q_f64(slot, vaddq_f64(vld1q_f64(slot), value));
}

/// Las sumas parciales de un vector, por cada fila.
type Sums = [[f64; ROWS]; RUN];

/// [`ROWS`] filas de una matriz, listas para multiplicar.
pub(super) struct Panel<'a> {
    matrix: &'a Matrix,
    simd: Simd,
    xs: &'a [Pair],
    /// Los pesos de un bloque: ocho grupos, o uno, por cada pareja de filas.
    w: Box<[[Line; 8]; PAIRS]>,
    /// La siguiente de las [`Low`] de cada pareja de vectores.
    next: Vec<usize>,
    acc: Vec<[Sums; 2]>,
    /// Con bloques de 32, las de la segunda parte.
    low: Vec<[Sums; 2]>,
    /// Los mínimos, y los de la segunda parte.
    mins: Vec<[[[f64; ROWS]; 2]; 2]>,
}

impl<'a> Panel<'a> {
    /// `true` si conviene un panel para `count` vectores.
    pub(super) fn suits(simd: Simd, count: usize) -> bool {
        matches!(simd, Simd::Dotprod | Simd::I8mm) && count > 1
    }

    /// Un panel para los vectores `xs`, hechos para `matrix`. `simd` debe ser un nivel
    /// de esta CPU (ver [`suits`](Self::suits)).
    pub(super) fn new(matrix: &'a Matrix, simd: Simd, xs: &'a [Pair]) -> Panel<'a> {
        assert!(Panel::suits(simd, 2) && simd <= Simd::best());
        let count = matrix.cols / matrix.dtype.block().0;
        assert!(xs
            .iter()
            .all(|x| x.q.len() == matrix.cols / GROUP && x.d.len() == count));
        let zero = [[[0.0; ROWS]; RUN]; 2];
        let large = matrix.dtype.block().0 == 256;
        assert!(xs
            .iter()
            .all(|x| if large { x.sums.len() } else { x.totals.len() } == count));
        Panel {
            matrix,
            simd,
            xs,
            w: Box::new([0; PAIRS].map(|_| [0; 8].map(|_| Line::ZERO))),
            next: vec![0; xs.len()],
            acc: vec![zero; xs.len()],
            low: vec![zero; if large { 0 } else { xs.len() }],
            mins: vec![[[[0.0; ROWS]; 2]; 2]; if large { 0 } else { xs.len() }],
        }
    }

    /// El producto de las filas `first..first + held` por cada vector: llama a
    /// `put(vector, fila, valor)`. Si los vectores son impares, también con el que
    /// sobra.
    pub(super) fn multiply(&mut self, first: usize, held: usize, mut put: impl FnMut(usize, usize, f64)) {
        assert!((1..=ROWS).contains(&held) && first + held <= self.matrix.rows);
        // SAFETY: la CPU tiene las instrucciones de `simd` (comprobado en `new`).
        unsafe {
            match self.simd {
                Simd::I8mm => self.add_i8mm(first, held),
                _ => self.add_dotprod(first, held),
            }
        }
        let total = |acc: &Sums, r: usize| (acc[0][r] + acc[1][r]) + (acc[2][r] + acc[3][r]);
        for (v, x) in self.xs.iter().enumerate() {
            for side in 0..2 {
                for r in 0..held {
                    let mut value = total(&self.acc[v][side], r);
                    if let Some(mins) = self.mins.get(v) {
                        value += mins[0][side][r];
                        if x.split[side] {
                            value += mins[1][side][r] + total(&self.low[v][side], r);
                        }
                    }
                    put(2 * v + side, first + r, value);
                }
            }
        }
    }

    /// # Safety
    /// La CPU debe tener las instrucciones.
    #[target_feature(enable = "neon,dotprod,i8mm")]
    unsafe fn add_i8mm(&mut self, first: usize, held: usize) {
        self.add::<true>(first, held)
    }

    /// # Safety
    /// La CPU debe tener las instrucciones.
    #[target_feature(enable = "neon,dotprod")]
    unsafe fn add_dotprod(&mut self, first: usize, held: usize) {
        self.add::<false>(first, held)
    }

    #[inline(always)]
    unsafe fn add<const MM: bool>(&mut self, first: usize, held: usize) {
        // Las filas de cada pareja. Las que faltan repiten la última.
        let rows: [[&[u8]; 2]; PAIRS] =
            std::array::from_fn(|p| [0, 1].map(|k| self.matrix.row_data(first + (2 * p + k).min(held - 1))));
        match self.matrix.dtype {
            MatrixDtype::Q2_K => self.add_large::<MM, 2>(&rows),
            MatrixDtype::Q3_K => self.add_large::<MM, 3>(&rows),
            MatrixDtype::Q4_K => self.add_large::<MM, 4>(&rows),
            MatrixDtype::Q5_K => self.add_large::<MM, 5>(&rows),
            MatrixDtype::Q6_K => self.add_large::<MM, 6>(&rows),
            MatrixDtype::IQ1_S => self.add_large::<MM, { grids::IQ1_S }>(&rows),
            MatrixDtype::IQ1_M => self.add_large::<MM, { grids::IQ1_M }>(&rows),
            MatrixDtype::IQ2_XXS => self.add_large::<MM, { grids::IQ2_XXS }>(&rows),
            MatrixDtype::IQ2_XS => self.add_large::<MM, { grids::IQ2_XS }>(&rows),
            MatrixDtype::IQ2_S => self.add_large::<MM, { grids::IQ2_S }>(&rows),
            MatrixDtype::IQ3_XXS => self.add_large::<MM, { grids::IQ3_XXS }>(&rows),
            MatrixDtype::IQ3_S => self.add_large::<MM, { grids::IQ3_S }>(&rows),
            MatrixDtype::IQ4_XS => self.add_large::<MM, TABLE>(&rows),
            MatrixDtype::Q4_0 => self.add_small::<MM, 4, false>(&rows),
            MatrixDtype::Q4_1 => self.add_small::<MM, 4, true>(&rows),
            MatrixDtype::Q5_0 => self.add_small::<MM, 5, false>(&rows),
            MatrixDtype::Q5_1 => self.add_small::<MM, 5, true>(&rows),
            MatrixDtype::IQ4_NL => self.add_small::<MM, TABLE, false>(&rows),
            _ => self.add_small::<MM, 8, false>(&rows),
        }
    }

    /// Suma todos los bloques de 256 de las filas.
    #[inline(always)]
    unsafe fn add_large<const MM: bool, const BITS: usize>(&mut self, rows: &[[&[u8]; 2]; PAIRS]) {
        let bytes = self.matrix.dtype.block().1;
        self.acc.fill([[[0.0; ROWS]; RUN]; 2]);
        self.next.fill(0);
        for b in 0..self.matrix.cols / 256 {
            let mut scales = [Scales::default(); PAIRS];
            let (mut d, mut m, mut fold) = ([0u16; ROWS], [0u16; ROWS], false);
            for (p, rows) in rows.iter().enumerate() {
                let data = rows.map(|row| &row[b * bytes..(b + 1) * bytes]);
                let mut blocks = [QBlock::default(); 2];
                for (k, (data, block)) in data.iter().zip(&mut blocks).enumerate() {
                    prefetch_at(data, ROWS * rows[0].len());
                    k_row::<BITS>(data, block);
                    (d[2 * p + k], m[2 * p + k], fold) = (block.d, block.m, block.fold);
                }
                // SAFETY: dos bloques enteros, y ocho grupos de 64 bytes.
                pack_large::<BITS>(data[0].as_ptr(), data[1].as_ptr(), self.w[p].as_mut_ptr().cast());
                scales[p] = Scales::new::<BITS>(&blocks);
            }
            let (d, m) = (halves(&d), halves(&m));
            for (v, x) in self.xs.iter().enumerate() {
                let mut sums = [vdupq_n_s32(0); PAIRS];
                let q: &[Line; 8] = x.q[8 * b..8 * (b + 1)].try_into().unwrap();
                let times: &[[i32; 4]; 8] = x.times[8 * b..8 * (b + 1)].try_into().unwrap();
                for (sum, (w, scales)) in sums.iter_mut().zip(self.w.iter().zip(&scales)) {
                    for g in 0..8 {
                        *sum = scales.add::<MM, BITS>(*sum, g, &w[g], &q[g], vld1q_s32(times[g].as_ptr()));
                    }
                }
                while let Some(low) = x.lows.get(self.next[v]).filter(|low| low.group < 8 * (b + 1)) {
                    let g = low.group % 8;
                    for (sum, (w, scales)) in sums.iter_mut().zip(self.w.iter().zip(&scales)) {
                        *sum = scales.add::<MM, BITS>(*sum, g, &w[g], &low.q, vdupq_n_s32(1));
                    }
                    self.next[v] += 1;
                }
                let dx = [
                    vdupq_n_f64(x.d[b][0] * factor(BITS)),
                    vdupq_n_f64(x.d[b][1] * factor(BITS)),
                ];
                for p in 0..PAIRS {
                    let minimums = scales[p].minimums::<BITS>(&x.sums[b]);
                    for side in 0..2 {
                        let scale = vmulq_f64(d[p], dx[side]);
                        let value = if fold {
                            vmulq_f64(scale, half(vsubq_s32(sums[p], minimums), side))
                        } else {
                            let minimum = vmulq_f64(vmulq_f64(m[p], dx[side]), half(minimums, side));
                            vsubq_f64(vmulq_f64(scale, half(sums[p], side)), minimum)
                        };
                        add_to(self.acc[v][side][b % RUN].as_mut_ptr().add(2 * p), value);
                    }
                }
            }
        }
    }

    /// Suma todos los bloques de 32 de las filas.
    #[inline(always)]
    unsafe fn add_small<const MM: bool, const BITS: usize, const MIN: bool>(&mut self, rows: &[[&[u8]; 2]; PAIRS]) {
        let bytes = self.matrix.dtype.block().1;
        self.acc.fill([[[0.0; ROWS]; RUN]; 2]);
        self.low.fill([[[0.0; ROWS]; RUN]; 2]);
        self.mins.fill([[[0.0; ROWS]; 2]; 2]);
        self.next.fill(0);
        for b in 0..self.matrix.cols / 32 {
            let (mut d, mut m) = ([0u16; ROWS], [0u16; ROWS]);
            for (p, rows) in rows.iter().enumerate() {
                let data = rows.map(|row| &row[b * bytes..(b + 1) * bytes]);
                for (k, data) in data.iter().enumerate() {
                    prefetch_at(data, ROWS * rows[0].len());
                    d[2 * p + k] = read_u16(data, 0);
                    if MIN {
                        m[2 * p + k] = read_u16(data, 2);
                    }
                }
                // SAFETY: dos bloques enteros, y 64 bytes.
                pack_small::<BITS, MIN>(data[0].as_ptr(), data[1].as_ptr(), self.w[p][0].0.as_mut_ptr().cast());
            }
            let (d, m) = (halves(&d), halves(&m));
            for (v, x) in self.xs.iter().enumerate() {
                let (q, dx, totals) = (&x.q[b], x.d[b], x.totals[b]);
                for p in 0..PAIRS {
                    let sum = square::<MM>(&self.w[p][0], q, 0, 4);
                    for side in 0..2 {
                        let value = vmulq_f64(vmulq_f64(d[p], vdupq_n_f64(dx[side])), half(sum, side));
                        add_to(self.acc[v][side][b % RUN].as_mut_ptr().add(2 * p), value);
                        if MIN {
                            let value = vmulq_f64(vmulq_f64(m[p], vdupq_n_f64(dx[side])), vdupq_n_f64(totals[side]));
                            add_to(self.mins[v][0][side].as_mut_ptr().add(2 * p), value);
                        }
                    }
                }
                let Some(low) = x.lows.get(self.next[v]).filter(|low| low.group == b) else {
                    continue;
                };
                self.next[v] += 1;
                for p in 0..PAIRS {
                    let sum = square::<MM>(&self.w[p][0], &low.q, 0, 4);
                    for (side, low) in low.sides.iter().enumerate() {
                        let Some(low) = low else { continue };
                        let value = vmulq_f64(vmulq_f64(d[p], vdupq_n_f64(low.d)), half(sum, side));
                        add_to(self.low[v][side][low.slot].as_mut_ptr().add(2 * p), value);
                        if MIN {
                            let value = vmulq_f64(vmulq_f64(m[p], vdupq_n_f64(low.d)), vdupq_n_f64(low.sum));
                            add_to(self.mins[v][1][side].as_mut_ptr().add(2 * p), value);
                        }
                    }
                }
            }
        }
    }
}
