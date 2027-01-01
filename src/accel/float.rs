//! Productos de las matrices sin cuantizar (F32, F16 y BF16) en `f32`, con las
//! [`LANES`](super::half::LANES) sumas parciales por fila de la atención.
//!
//! Cada suma redondea a 24 bits: el error relativo es de una millonésima, mil
//! veces menor que el de pasar la entrada a int8. Los pesos se convierten de
//! [`RUN`] en [`RUN`] filas, para que no salgan de la caché L1, y sirven a todos
//! los vectores. Los bits no dependen del nivel SIMD ni del lote.

use super::half::{dots, widen, Half};
use super::{Matrix, MatrixDtype, Simd};

/// Filas que se convierten y multiplican juntas.
pub(super) const RUN: usize = 4;

/// Las filas convertidas de un hilo.
#[derive(Default)]
pub(super) struct Rows {
    weights: Vec<f32>,
    halves: Vec<Half>,
}

/// Pasa una fila a `f32`, sin perder nada.
fn load(simd: Simd, dtype: MatrixDtype, row: &[u8], halves: &mut Vec<Half>, out: &mut [f32]) {
    match dtype {
        MatrixDtype::F32 => {
            for (slot, v) in out.iter_mut().zip(row.chunks_exact(4)) {
                *slot = f32::from_le_bytes([v[0], v[1], v[2], v[3]]);
            }
        }
        MatrixDtype::BF16 => {
            for (slot, v) in out.iter_mut().zip(row.chunks_exact(2)) {
                *slot = f32::from_bits((u16::from_le_bytes([v[0], v[1]]) as u32) << 16);
            }
        }
        _ => {
            // Los bytes de un fichero pueden no estar alineados.
            halves.clear();
            halves.extend(row.chunks_exact(2).map(|v| Half(u16::from_le_bytes([v[0], v[1]]))));
            widen(simd, halves, out);
        }
    }
}

impl Rows {
    /// Los productos de las filas `first..first + held` (como mucho [`RUN`]) por
    /// cada vector, con `put(vector, fila, valor)`.
    pub(super) fn multiply(
        &mut self,
        matrix: &Matrix,
        simd: Simd,
        first: usize,
        held: usize,
        xs: &[Vec<f32>],
        put: impl Fn(usize, usize, f64),
    ) {
        let cols = matrix.cols;
        self.weights.resize(RUN * cols, 0.0);
        let weights = &mut self.weights[..held * cols];
        for (r, out) in weights.chunks_exact_mut(cols).enumerate() {
            load(simd, matrix.dtype, matrix.row_data(first + r), &mut self.halves, out);
        }
        for (v, x) in xs.iter().enumerate() {
            let mut values = [0.0; RUN];
            dots(simd, x, weights, &mut values[..held]);
            for (r, &value) in values[..held].iter().enumerate() {
                put(v, first + r, value);
            }
        }
    }
}
