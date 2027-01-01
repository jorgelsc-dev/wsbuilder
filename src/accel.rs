//! Álgebra del motor de grafos: productos matriz-vector, atención y
//! operaciones elemento a elemento, en Rust y con hilos propios.
//!
//! Dos núcleos, cada uno con resultados exactos y reproducibles:
//!
//! * `native` (y `auto`): el rápido. Cada peso pasa a su
//!   valor exacto (`f32`, o `f64` en F64) y se multiplica por la entrada en
//!   `f64` con **ocho sumas parciales** por fila (el valor `j` va a la suma
//!   `j & 7`; Q4_0 alterna las mitades de cada bloque) que se combinan como
//!   `((a0 + a1) + (a2 + a3)) + ((a4 + a5) + (a6 + a7))`. La atención suma
//!   de izquierda a derecha. Sin FMA: Rust nunca contrae `a * b + c`, así
//!   que las versiones AVX2 (el mismo código compilado para esa CPU) dan los
//!   mismos bits.
//! * `reference` (y `process`): la referencia, un producto escalar con la
//!   suma compensada de Neumaier ([`py_sum`]) y una atención sin agrupar.
//!
//! Las operaciones elemento a elemento ([`rms_norm`], [`rope`]...) son las
//! mismas para los dos núcleos.
//!
//! `fast` (solo `native`, o `$WSBUILDER_ACCEL_FAST=1`) multiplica las
//! matrices cuantizadas en bloques como llama.cpp: la entrada pasa a int8
//! por bloques y los productos son sumas enteras escaladas. Más rápido y ya
//! no idéntico a la referencia (≈1e-3 de error relativo), pero los mismos
//! dobles con cualquier número de hilos y con o sin AVX2: las sumas dentro de
//! cada bloque son enteras y las de coma flotante tienen un orden fijo. En
//! este modo la caché KV del grafo guarda `f16` en lugar de `f64`.
//!
//! Las matrices guardan los bytes de su fichero (F32, F64, F16, BF16, Q8_0,
//! Q4_0, Q4_1, Q5_0, Q5_1, Q2_K..Q6_K) o, para un GGUF proyectado en memoria,
//! los usan donde están (sin copia: [`Matrix::mapped_bytes`]). Un producto se
//! reparte en bloques de filas que el hilo que llama y los del pool toman de
//! un contador atómico: el resultado no depende del número de hilos.

use std::fmt;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex, MutexGuard, OnceLock};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

use crate::ia::{py_max, py_sum};
use crate::json::Json;
use crate::weights::{self, Mapping};

#[cfg(target_arch = "x86_64")]
mod panel;

/// Nombres de backend que acepta [`create_backend`].
pub const ACCEL_BACKENDS: &[&str] = &["auto", "native", "process", "reference"];
/// Variable de entorno con el backend por defecto.
pub const ENV_ACCEL: &str = "WSBUILDER_ACCEL";
/// Variable de entorno con el nivel SIMD (uno de [`SIMD_LEVELS`]).
pub const ENV_SIMD: &str = "WSBUILDER_ACCEL_SIMD";
/// Variable de entorno del modo rápido (`1`/`true`/`yes`/`on`).
pub const ENV_FAST: &str = "WSBUILDER_ACCEL_FAST";
/// Niveles SIMD: todos dan los mismos dobles. `avx512` (con VNNI) solo cambia
/// los productos del modo rápido; `auto` elige el mejor de la CPU.
pub const SIMD_LEVELS: &[&str] = &["auto", "avx512", "avx2", "none"];
/// Multiplicaciones por bloque de trabajo del pool.
pub const NATIVE_CHUNK_MACS: usize = 1 << 14;
/// Multiplicaciones por bloque de trabajo de los productos del modo rápido, que
/// hace decenas por nanosegundo.
pub const FAST_CHUNK_MACS: usize = 1 << 17;
/// Posiciones que crece de una vez cada fila de la caché KV.
const KV_GROWTH: usize = 256;
/// Hilos como mucho por defecto.
pub const MAX_THREADS: usize = 32;
/// Operaciones elemento a elemento del motor.
pub const VECTOR_OPS: &[&str] = &[
    "rms_norm",
    "head_rms_norm",
    "silu",
    "swiglu",
    "add",
    "mul",
    "scale",
    "rope",
    "argmax",
];

/// Error de un backend: argumentos incorrectos (`ValueError`) o
/// un backend que no puede funcionar aquí (`AccelError`).
#[derive(Clone, Debug, PartialEq)]
pub enum AccelError {
    /// Forma o valor incorrecto.
    Value(String),
    /// El backend no está disponible.
    Unavailable(String),
}

impl fmt::Display for AccelError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            AccelError::Value(m) | AccelError::Unavailable(m) => f.write_str(m),
        }
    }
}

impl std::error::Error for AccelError {}

/// Resultado de este módulo.
pub type AccelResult<T> = Result<T, AccelError>;

fn value_err<T>(message: impl Into<String>) -> AccelResult<T> {
    Err(AccelError::Value(message.into()))
}

// ------------------------------------------------------------ tipos de matriz

/// Tipo de los bytes de una matriz.
#[allow(non_camel_case_types)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum MatrixDtype {
    F32,
    F64,
    F16,
    BF16,
    Q8_0,
    Q4_0,
    Q4_1,
    Q5_0,
    Q5_1,
    Q2_K,
    Q3_K,
    Q4_K,
    Q5_K,
    Q6_K,
}

impl MatrixDtype {
    const ALL: [MatrixDtype; 14] = [
        MatrixDtype::F32,
        MatrixDtype::F64,
        MatrixDtype::F16,
        MatrixDtype::BF16,
        MatrixDtype::Q8_0,
        MatrixDtype::Q4_0,
        MatrixDtype::Q4_1,
        MatrixDtype::Q5_0,
        MatrixDtype::Q5_1,
        MatrixDtype::Q2_K,
        MatrixDtype::Q3_K,
        MatrixDtype::Q4_K,
        MatrixDtype::Q5_K,
        MatrixDtype::Q6_K,
    ];

    /// El tipo de un nombre (`"Q4_K"`), si las matrices lo admiten.
    pub fn from_name(name: &str) -> Option<MatrixDtype> {
        MatrixDtype::ALL.into_iter().find(|d| d.name() == name)
    }

    /// Nombre del tipo.
    pub fn name(self) -> &'static str {
        match self {
            MatrixDtype::F32 => "F32",
            MatrixDtype::F64 => "F64",
            MatrixDtype::F16 => "F16",
            MatrixDtype::BF16 => "BF16",
            MatrixDtype::Q8_0 => "Q8_0",
            MatrixDtype::Q4_0 => "Q4_0",
            MatrixDtype::Q4_1 => "Q4_1",
            MatrixDtype::Q5_0 => "Q5_0",
            MatrixDtype::Q5_1 => "Q5_1",
            MatrixDtype::Q2_K => "Q2_K",
            MatrixDtype::Q3_K => "Q3_K",
            MatrixDtype::Q4_K => "Q4_K",
            MatrixDtype::Q5_K => "Q5_K",
            MatrixDtype::Q6_K => "Q6_K",
        }
    }

    /// (valores, bytes) por bloque; `(1, tamaño)` en los tipos planos.
    pub fn block(self) -> (usize, usize) {
        match self {
            MatrixDtype::F32 => (1, 4),
            MatrixDtype::F64 => (1, 8),
            MatrixDtype::F16 | MatrixDtype::BF16 => (1, 2),
            MatrixDtype::Q8_0 => (32, 34),
            MatrixDtype::Q4_0 => (32, 18),
            MatrixDtype::Q4_1 => (32, 20),
            MatrixDtype::Q5_0 => (32, 22),
            MatrixDtype::Q5_1 => (32, 24),
            MatrixDtype::Q2_K => (256, 84),
            MatrixDtype::Q3_K => (256, 110),
            MatrixDtype::Q4_K => (256, 144),
            MatrixDtype::Q5_K => (256, 176),
            MatrixDtype::Q6_K => (256, 210),
        }
    }

    /// `true` en los bloques cuantizados (los que multiplica el modo rápido).
    pub fn quantized(self) -> bool {
        self.block().0 > 1
    }

    /// Bytes de una fila de `cols` valores.
    pub fn row_bytes(self, cols: usize) -> AccelResult<usize> {
        let (block, bytes) = self.block();
        if cols % block != 0 {
            return value_err(format!("{} rows must hold a multiple of {block} values", self.name()));
        }
        Ok(cols / block * bytes)
    }
}

// ------------------------------------------------------------ matrices

/// Un trozo de filas enteras de una matriz.
pub enum MatrixPart {
    /// Bytes propios.
    Owned(Vec<u8>),
    /// `len` bytes de una proyección desde `offset` (un GGUF, sin copia).
    Mapped {
        mapping: Arc<Mapping>,
        offset: usize,
        len: usize,
    },
}

impl MatrixPart {
    fn bytes(&self) -> &[u8] {
        match self {
            MatrixPart::Owned(data) => data,
            MatrixPart::Mapped { mapping, offset, len } => &mapping.bytes()[*offset..*offset + *len],
        }
    }

    fn len(&self) -> usize {
        match self {
            MatrixPart::Owned(data) => data.len(),
            MatrixPart::Mapped { len, .. } => *len,
        }
    }
}

/// Una matriz preparada para el backend: sus bytes en trozos de filas.
pub struct Matrix {
    /// Filas.
    pub rows: usize,
    /// Columnas.
    pub cols: usize,
    dtype: MatrixDtype,
    row_bytes: usize,
    parts: Vec<MatrixPart>,
    ends: Vec<usize>,
    /// Bytes usados en su sitio desde un fichero proyectado.
    pub mapped_bytes: usize,
}

impl fmt::Debug for Matrix {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "<Matrix {}x{} {}>", self.rows, self.cols, self.dtype.name())
    }
}

impl Matrix {
    /// Una matriz de `rows` x `cols` valores `dtype` a partir de sus trozos.
    pub fn from_parts(rows: usize, cols: usize, dtype: &str, parts: Vec<MatrixPart>) -> AccelResult<Matrix> {
        let Some(kind) = MatrixDtype::from_name(dtype) else {
            return value_err(format!("matrices of {dtype} values are not supported"));
        };
        let row_bytes = kind.row_bytes(cols)?;
        let mut ends = Vec::with_capacity(parts.len());
        let mut total = 0;
        let mut mapped = 0;
        for part in &parts {
            let size = part.len();
            if size == 0 || row_bytes == 0 || size % row_bytes != 0 {
                return value_err(format!(
                    "a part of the tensor has {size} bytes, not whole rows of {row_bytes}"
                ));
            }
            if let MatrixPart::Mapped { mapping, offset, len } = part {
                if offset.checked_add(*len).map_or(true, |end| end > mapping.len()) {
                    return value_err("a part of the tensor is outside its file");
                }
                mapped += len;
            }
            total += size / row_bytes;
            ends.push(total);
        }
        if total != rows {
            return value_err(format!("the tensor has {total} rows of bytes, expected {rows}"));
        }
        Ok(Matrix {
            rows,
            cols,
            dtype: kind,
            row_bytes,
            parts,
            ends,
            mapped_bytes: mapped,
        })
    }

    /// Una matriz de bytes little-endian propios.
    pub fn from_bytes(rows: usize, cols: usize, dtype: &str, data: Vec<u8>) -> AccelResult<Matrix> {
        let Some(kind) = MatrixDtype::from_name(dtype) else {
            return value_err(format!("matrices of {dtype} values are not supported"));
        };
        let expected = kind.row_bytes(cols)? * rows;
        if data.len() != expected {
            return value_err(if data.len() > expected {
                "the tensor has more bytes than its shape"
            } else {
                "the tensor has fewer bytes than its shape"
            });
        }
        if rows == 0 {
            return value_err("the matrix has no rows");
        }
        Matrix::from_parts(rows, cols, dtype, vec![MatrixPart::Owned(data)])
    }

    /// Una matriz F64 de filas de dobles.
    pub fn from_rows(rows: &[Vec<f64>]) -> AccelResult<Matrix> {
        let Some(first) = rows.first() else {
            return value_err("the matrix has no rows");
        };
        let cols = first.len();
        let mut data = Vec::with_capacity(rows.len() * cols * 8);
        for row in rows {
            if row.len() != cols {
                return value_err(format!("a matrix row has {} values, expected {cols}", row.len()));
            }
            for value in row {
                data.extend_from_slice(&value.to_le_bytes());
            }
        }
        Matrix::from_bytes(rows.len(), cols, "F64", data)
    }

    /// Una matriz F32 de valores planos.
    pub fn from_f32(rows: usize, cols: usize, values: &[f32]) -> AccelResult<Matrix> {
        if values.len() != rows * cols {
            return value_err(format!(
                "the matrix has {} values, expected {}",
                values.len(),
                rows * cols
            ));
        }
        let data = values.iter().flat_map(|v| v.to_le_bytes()).collect();
        Matrix::from_bytes(rows, cols, "F32", data)
    }

    /// Una matriz F64 de valores planos.
    pub fn from_f64(rows: usize, cols: usize, values: &[f64]) -> AccelResult<Matrix> {
        if values.len() != rows * cols {
            return value_err(format!(
                "the matrix has {} values, expected {}",
                values.len(),
                rows * cols
            ));
        }
        let data = values.iter().flat_map(|v| v.to_le_bytes()).collect();
        Matrix::from_bytes(rows, cols, "F64", data)
    }

    /// Nombre del tipo de los bytes.
    pub fn dtype(&self) -> &'static str {
        self.dtype.name()
    }

    /// Bytes de la matriz.
    pub fn nbytes(&self) -> usize {
        self.rows * self.row_bytes
    }

    fn row_data(&self, index: usize) -> &[u8] {
        let part = self.ends.partition_point(|&end| end <= index);
        let first = if part == 0 { 0 } else { self.ends[part - 1] };
        let start = (index - first) * self.row_bytes;
        &self.parts[part].bytes()[start..start + self.row_bytes]
    }

    /// La fila `index` como dobles (los valores exactos de los pesos).
    pub fn row(&self, index: usize) -> AccelResult<Vec<f64>> {
        if index >= self.rows {
            return value_err(format!("row {index} is out of range"));
        }
        let mut out = vec![0.0; self.cols];
        decode_row(self.dtype, self.row_data(index), self.cols, &mut out, &mut Vec::new());
        Ok(out)
    }
}

// ------------------------------------------------------------ decodificación

fn f16_table() -> &'static [f32] {
    static TABLE: OnceLock<Vec<f32>> = OnceLock::new();
    TABLE.get_or_init(|| (0..=u16::MAX).map(weights::f16_to_f32).collect())
}

fn read_u16(bytes: &[u8], at: usize) -> u16 {
    u16::from_le_bytes([bytes[at], bytes[at + 1]])
}

/// Búferes de [`decode`].
#[derive(Default)]
struct DecodeScratch {
    values: Vec<f32>,
    w: Vec<u8>,
    blocks: Vec<QBlock>,
}

/// [`decode_row`] con AVX2 si la hay para ese tipo: los mismos valores.
fn decode(avx2: bool, dtype: MatrixDtype, row: &[u8], out: &mut [f64], scratch: &mut DecodeScratch) {
    #[cfg(target_arch = "x86_64")]
    if avx2 && !matches!(dtype, MatrixDtype::F32 | MatrixDtype::F64 | MatrixDtype::BF16) {
        // SAFETY: la CPU tiene AVX2 y F16C (comprobado al crear el backend).
        return unsafe { decode_row_avx2(dtype, row, out, scratch) };
    }
    let _ = avx2;
    decode_row(dtype, row, out.len(), out, &mut scratch.values);
}

/// Las cuentas de [`weights::dequantize`] en `f64`, redondeadas a `f32`, sobre
/// los pesos que desempaqueta el modo rápido.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,f16c")]
unsafe fn decode_row_avx2(dtype: MatrixDtype, row: &[u8], out: &mut [f64], scratch: &mut DecodeScratch) {
    use std::arch::x86_64::*;
    let cols = out.len();
    let (size, bytes) = dtype.block();
    assert!(cols % size == 0 && row.len() == cols / size * bytes);
    if dtype == MatrixDtype::F16 {
        let full = cols / 4 * 4;
        for (slot, half) in out[..full].chunks_exact_mut(4).zip(row.chunks_exact(8)) {
            // SAFETY: cuatro `f16` de entrada y cuatro `f64` de salida.
            let value = _mm_cvtph_ps(_mm_loadl_epi64(half.as_ptr().cast()));
            _mm256_storeu_pd(slot.as_mut_ptr(), _mm256_cvtps_pd(value));
        }
        for (k, slot) in out.iter_mut().enumerate().skip(full) {
            *slot = half_at(row, 2 * k) as f64;
        }
        return;
    }
    /// `w * factor + offset` (sin sumar nada si no hay `offset`) de unos pesos.
    #[inline]
    #[target_feature(enable = "avx2")]
    unsafe fn affine(w: &[u8], signed: bool, zero: i32, factor: f64, offset: Option<f64>, out: &mut [f64]) {
        let (factor, zero) = (_mm256_set1_pd(factor), _mm_set1_epi32(zero));
        let shift = _mm256_set1_pd(offset.unwrap_or(0.0));
        for (w, out) in w.chunks_exact(4).zip(out.chunks_exact_mut(4)) {
            let w = _mm_cvtsi32_si128(i32::from_le_bytes([w[0], w[1], w[2], w[3]]));
            let w = if signed {
                _mm_cvtepi8_epi32(w)
            } else {
                _mm_cvtepu8_epi32(w)
            };
            let value = _mm256_mul_pd(_mm256_cvtepi32_pd(_mm_sub_epi32(w, zero)), factor);
            let value = if offset.is_some() {
                _mm256_add_pd(value, shift)
            } else {
                value
            };
            // SAFETY: `out` tiene cuatro `f64`.
            _mm256_storeu_pd(out.as_mut_ptr(), _mm256_cvtps_pd(_mm256_cvtpd_ps(value)));
        }
    }
    if dtype == MatrixDtype::Q8_0 {
        for (data, out) in row.chunks_exact(bytes).zip(out.chunks_exact_mut(size)) {
            affine(&data[2..], true, 0, half_f16c(data, 0) as f64, None, out);
        }
        return;
    }
    scratch.w.resize(cols, 0);
    if size == 32 {
        unpack_row_32_avx2(dtype, row, &mut scratch.w);
        let minimum = matches!(dtype, MatrixDtype::Q4_1 | MatrixDtype::Q5_1);
        let blocks = row.chunks_exact(bytes).zip(scratch.w.chunks_exact(size));
        for ((data, w), out) in blocks.zip(out.chunks_exact_mut(size)) {
            let offset = minimum.then(|| half_f16c(data, 2) as f64);
            affine(w, !minimum, 0, half_f16c(data, 0) as f64, offset, out);
        }
        return;
    }
    scratch.blocks.resize(cols / size, QBlock::default());
    unpack_row_k_avx2(dtype, row, &mut scratch.blocks, &mut scratch.w);
    let zero = match dtype {
        MatrixDtype::Q6_K => 32,
        MatrixDtype::Q3_K => 4,
        _ => 0,
    };
    let blocks = scratch.blocks.iter().zip(scratch.w.chunks_exact(size));
    for ((p, w), out) in blocks.zip(out.chunks_exact_mut(size)) {
        for (s, (w, out)) in w.chunks_exact(16).zip(out.chunks_exact_mut(16)).enumerate() {
            let offset = (!p.fold).then(|| -(p.m as f64 * p.mn[s] as f64));
            affine(w, false, zero, p.d as f64 * p.sc[s] as f64, offset, out);
        }
    }
}

/// Los valores exactos de una fila (en `f64`).
fn decode_row(dtype: MatrixDtype, row: &[u8], cols: usize, out: &mut [f64], scratch: &mut Vec<f32>) {
    match dtype {
        MatrixDtype::F32 => {
            for (value, chunk) in out.iter_mut().zip(row.chunks_exact(4)) {
                *value = f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]) as f64;
            }
        }
        MatrixDtype::F64 => {
            for (value, chunk) in out.iter_mut().zip(row.chunks_exact(8)) {
                *value = f64::from_le_bytes(chunk.try_into().unwrap());
            }
        }
        MatrixDtype::F16 => {
            let table = f16_table();
            for (value, chunk) in out.iter_mut().zip(row.chunks_exact(2)) {
                *value = table[u16::from_le_bytes([chunk[0], chunk[1]]) as usize] as f64;
            }
        }
        MatrixDtype::BF16 => {
            for (value, chunk) in out.iter_mut().zip(row.chunks_exact(2)) {
                *value = weights::bf16_to_f32(u16::from_le_bytes([chunk[0], chunk[1]])) as f64;
            }
        }
        _ => {
            let (block, _) = dtype.block();
            scratch.clear();
            weights::dequantize_into(dtype.name(), row, cols / block, scratch);
            for (value, &decoded) in out.iter_mut().zip(scratch.iter()) {
                *value = decoded as f64;
            }
        }
    }
}

// ------------------------------------------------------------ productos

fn sum8(acc: &[f64; 8]) -> f64 {
    ((acc[0] + acc[1]) + (acc[2] + acc[3])) + ((acc[4] + acc[5]) + (acc[6] + acc[7]))
}

/// Producto escalar del núcleo nativo: el valor `j` a la suma `j & 7`; la cola
/// (filas de longitud no múltiplo de 8) a la suma 0.
#[inline(always)]
fn dot8_body(w: &[f64], x: &[f64]) -> f64 {
    let mut acc = [0.0f64; 8];
    let full = w.len() / 8 * 8;
    for (wc, xc) in w[..full].chunks_exact(8).zip(x[..full].chunks_exact(8)) {
        for k in 0..8 {
            acc[k] += wc[k] * xc[k];
        }
    }
    for j in full..w.len() {
        acc[0] += w[j] * x[j];
    }
    sum8(&acc)
}

/// `dot_q4_0`: en cada bloque de 32, el valor `k` y luego `k + 16` a la suma `k & 7`.
#[inline(always)]
fn dot_q4_0_body(w: &[f64], x: &[f64]) -> f64 {
    let mut acc = [0.0f64; 8];
    for (wb, xb) in w.chunks_exact(32).zip(x.chunks_exact(32)) {
        for k in 0..16 {
            acc[k & 7] += wb[k] * xb[k];
            acc[k & 7] += wb[k + 16] * xb[k + 16];
        }
    }
    sum8(&acc)
}

fn avx2_available() -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        static AVX2: OnceLock<bool> = OnceLock::new();
        *AVX2.get_or_init(|| std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("f16c"))
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        false
    }
}

/// Instrucciones que usan los núcleos, de menos a más.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
enum Simd {
    None,
    Avx2,
    Avx512,
}

impl Simd {
    /// El mejor nivel de esta CPU.
    fn best() -> Simd {
        #[cfg(target_arch = "x86_64")]
        {
            static BEST: OnceLock<Simd> = OnceLock::new();
            *BEST.get_or_init(|| match avx2_available() {
                true if panel::avx512_detected() => Simd::Avx512,
                true => Simd::Avx2,
                false => Simd::None,
            })
        }
        #[cfg(not(target_arch = "x86_64"))]
        {
            Simd::None
        }
    }

    fn name(self) -> &'static str {
        match self {
            Simd::None => "none",
            Simd::Avx2 => "avx2",
            Simd::Avx512 => "avx512",
        }
    }
}

/// Núcleo de los productos.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kernel {
    /// Ocho sumas parciales.
    Native,
    /// Producto escalar con suma compensada (Neumaier).
    Reference,
}

#[derive(Clone, Copy)]
struct Dot {
    kernel: Kernel,
    q4_0: bool,
    avx2: bool,
}

impl Dot {
    fn apply(self, w: &[f64], x: &[f64]) -> f64 {
        match self.kernel {
            Kernel::Reference => py_sum(w.iter().zip(x).map(|(a, b)| a * b)),
            Kernel::Native if self.q4_0 => dot_q4_0_body(w, x),
            Kernel::Native => dot8_body(w, x),
        }
    }

    /// El producto de las `held` primeras filas de `w` (todas seguidas) por `x`.
    fn rows(self, w: &[f64], held: usize, x: &[f64]) -> [f64; TILE] {
        let cols = x.len();
        #[cfg(target_arch = "x86_64")]
        if self.avx2 && self.kernel == Kernel::Native && cols > 0 {
            // SAFETY: la CPU tiene AVX2 (comprobado al crear el backend).
            return unsafe {
                if self.q4_0 {
                    dot_rows_avx2::<true>(w, x)
                } else {
                    dot_rows_avx2::<false>(w, x)
                }
            };
        }
        let mut out = [0.0; TILE];
        for (slot, row) in out.iter_mut().zip(w.chunks_exact(cols.max(1))).take(held) {
            *slot = self.apply(row, x);
        }
        out
    }
}

/// [`dot8_body`] (o [`dot_q4_0_body`] si `Q4_0`) de [`TILE`] filas a la vez: una
/// suma tarda varios ciclos y mientras tanto avanzan las demás filas. Las
/// mismas ocho sumas por fila, en el mismo orden.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn dot_rows_avx2<const Q4_0: bool>(w: &[f64], x: &[f64]) -> [f64; TILE] {
    use std::arch::x86_64::*;
    let cols = x.len();
    assert!(w.len() == TILE * cols && (!Q4_0 || cols % 32 == 0));
    let mut acc = [(_mm256_setzero_pd(), _mm256_setzero_pd()); TILE];
    let full = cols / 8 * 8;
    for k in 0..full / 8 {
        // Q4_0 alterna las dos mitades de cada bloque de 32.
        let at = 8 * if Q4_0 { (k & !3) + [0, 2, 1, 3][k & 3] } else { k };
        // SAFETY: `at + 8 <= cols`, y `w` tiene TILE filas de `cols` valores.
        let (first, second) = (
            _mm256_loadu_pd(x.as_ptr().add(at)),
            _mm256_loadu_pd(x.as_ptr().add(at + 4)),
        );
        for (r, (low, high)) in acc.iter_mut().enumerate() {
            let row = w.as_ptr().add(r * cols + at);
            *low = _mm256_add_pd(*low, _mm256_mul_pd(_mm256_loadu_pd(row), first));
            *high = _mm256_add_pd(*high, _mm256_mul_pd(_mm256_loadu_pd(row.add(4)), second));
        }
    }
    let mut out = [0.0; TILE];
    for (r, (slot, (low, high))) in out.iter_mut().zip(acc).enumerate() {
        let mut lanes = [0.0f64; 8];
        // SAFETY: cada mitad de `lanes` tiene cuatro `f64`.
        _mm256_storeu_pd(lanes.as_mut_ptr(), low);
        _mm256_storeu_pd(lanes.as_mut_ptr().add(4), high);
        for j in full..cols {
            lanes[0] += w[r * cols + j] * x[j];
        }
        *slot = sum8(&lanes);
    }
    out
}

// ------------------------------------------------------------ pool de hilos

type Job<'a> = dyn Fn() + Sync + 'a;

#[derive(Clone, Copy)]
struct JobPtr(*const Job<'static>);

// SAFETY: el trabajo es `Sync` y vive mientras `Pool::run` espera a que todos
// los hilos lo terminen.
unsafe impl Send for JobPtr {}

struct PoolState {
    /// El trabajo abierto: `None` cuando ya no quedan bloques que tomar.
    job: Option<JobPtr>,
    /// Hilos del pool que aún se pueden unir a él.
    places: usize,
    /// Hilos del pool dormidos en `wake`.
    asleep: usize,
    stop: bool,
}

struct PoolShared {
    state: Mutex<PoolState>,
    wake: Condvar,
    done: Condvar,
    /// Trabajos abiertos hasta ahora: los hilos que esperan lo miran sin cerrojo.
    generation: AtomicUsize,
    /// Hilos del pool que ejecutan el trabajo (cambia con el cerrojo tomado).
    active: AtomicUsize,
}

/// Cuánto espera un hilo despierto antes de dormirse. Entre dos productos de un
/// token pasan unos microsegundos y despertar a un hilo cuesta decenas.
const POOL_SPIN: Duration = Duration::from_micros(40);

/// Espera despierto a que `ready` se cumpla, como mucho [`POOL_SPIN`].
fn spin_until(ready: impl Fn() -> bool) {
    let mut start = None;
    loop {
        for _ in 0..32 {
            if ready() {
                return;
            }
            std::hint::spin_loop();
        }
        if start.get_or_insert_with(Instant::now).elapsed() >= POOL_SPIN {
            return;
        }
    }
}

/// Pool de hilos: cada trabajo lo ejecutan a la vez el hilo que llama y los
/// del pool (el trabajo reparte sus bloques con un contador atómico). El que
/// llama no espera a los hilos que aún no han empezado: cuando se queda sin
/// bloques cierra el trabajo y solo espera a los que se unieron. Una llamada
/// que encuentra el pool ocupado trabaja sola en su hilo.
struct Pool {
    shared: Arc<PoolShared>,
    handles: Vec<JoinHandle<()>>,
    busy: Mutex<()>,
}

impl Pool {
    fn new(workers: usize) -> Pool {
        let shared = Arc::new(PoolShared {
            state: Mutex::new(PoolState {
                job: None,
                places: 0,
                asleep: 0,
                stop: false,
            }),
            wake: Condvar::new(),
            done: Condvar::new(),
            generation: AtomicUsize::new(0),
            active: AtomicUsize::new(0),
        });
        let mut handles = Vec::new();
        for index in 0..workers {
            let shared = shared.clone();
            let spawned = std::thread::Builder::new()
                .name(format!("wsb-accel-{index}"))
                .spawn(move || Pool::worker(&shared));
            match spawned {
                Ok(handle) => handles.push(handle),
                Err(_) => break, // menos hilos si el sistema no da más
            }
        }
        Pool {
            shared,
            handles,
            busy: Mutex::new(()),
        }
    }

    fn worker(shared: &PoolShared) {
        let mut seen = 0;
        loop {
            spin_until(|| shared.generation.load(Ordering::Acquire) != seen);
            let job = {
                let mut state = shared.lock();
                while shared.generation.load(Ordering::Relaxed) == seen && !state.stop {
                    state.asleep += 1;
                    state = shared.wake.wait(state).unwrap_or_else(|p| p.into_inner());
                    state.asleep -= 1;
                }
                if state.stop {
                    return;
                }
                seen = shared.generation.load(Ordering::Relaxed);
                match state.job {
                    Some(job) if state.places > 0 => {
                        state.places -= 1;
                        shared.active.fetch_add(1, Ordering::Relaxed);
                        job
                    }
                    _ => continue,
                }
            };
            // SAFETY: `run` no vuelve mientras `active` cuente este hilo, y el
            // trabajo estaba abierto al contarlo, con el cerrojo tomado.
            let call = unsafe { &*job.0 };
            let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(call));
            let _state = shared.lock();
            if shared.active.fetch_sub(1, Ordering::Release) == 1 {
                shared.done.notify_all();
            }
        }
    }

    fn threads(&self) -> usize {
        self.handles.len() + 1
    }

    /// Ejecuta `job` en este hilo y, como mucho, en `helpers` del pool.
    fn run(&self, helpers: usize, job: &Job<'_>) {
        let helpers = helpers.min(self.handles.len());
        let guard = if helpers == 0 { None } else { self.busy.try_lock().ok() };
        if guard.is_none() {
            job();
            return;
        }
        // SAFETY: se borra la vida del cierre; los hilos lo usan solo si se
        // unen mientras está abierto, y esperamos a todos ellos antes de volver.
        let erased: &'static Job<'static> = unsafe { std::mem::transmute::<&Job<'_>, &'static Job<'static>>(job) };
        let asleep = {
            let mut state = self.shared.lock();
            state.job = Some(JobPtr(erased as *const Job<'static>));
            state.places = helpers;
            self.shared.generation.fetch_add(1, Ordering::Release);
            state.asleep
        };
        for _ in 0..helpers.min(asleep) {
            self.shared.wake.notify_one();
        }
        let outcome = std::panic::catch_unwind(std::panic::AssertUnwindSafe(job));
        self.shared.lock().job = None;
        let idle = || self.shared.active.load(Ordering::Acquire) == 0;
        spin_until(idle);
        if !idle() {
            let mut state = self.shared.lock();
            while !idle() {
                state = self.shared.done.wait(state).unwrap_or_else(|p| p.into_inner());
            }
        }
        if let Err(panic) = outcome {
            std::panic::resume_unwind(panic);
        }
    }
}

impl PoolShared {
    fn lock(&self) -> MutexGuard<'_, PoolState> {
        self.state.lock().unwrap_or_else(|p| p.into_inner())
    }
}

impl Drop for Pool {
    fn drop(&mut self) {
        self.shared.lock().stop = true;
        self.shared.wake.notify_all();
        for handle in self.handles.drain(..) {
            let _ = handle.join();
        }
    }
}

/// Puntero de salida compartido: cada hilo escribe índices distintos.
#[derive(Clone, Copy)]
struct OutPtr(*mut f64);

// SAFETY: los bloques de trabajo escriben posiciones disjuntas.
unsafe impl Send for OutPtr {}
unsafe impl Sync for OutPtr {}

impl OutPtr {
    /// # Safety
    /// `index` dentro del búfer y escrito por un solo hilo.
    unsafe fn write(self, index: usize, value: f64) {
        *self.0.add(index) = value;
    }
}

// ------------------------------------------------------------ backend

/// Los elementos de un `&mut [T]` que se reparten los hilos.
struct ItemPtr<T>(*mut T);

// SAFETY: cada hilo recibe elementos distintos (ver `Accel::for_each`).
unsafe impl<T: Send> Sync for ItemPtr<T> {}

impl<T> ItemPtr<T> {
    /// # Safety
    /// `index` debe estar dentro del slice y no pedirse dos veces.
    #[allow(clippy::mut_from_ref)]
    unsafe fn get(&self, index: usize) -> &mut T {
        &mut *self.0.add(index)
    }
}

/// `values` en vectores de `width`; uno solo no se copia (los logits ocupan más
/// de un mega).
fn split_rows(values: Vec<f64>, width: usize) -> Vec<Vec<f64>> {
    if values.len() == width {
        return vec![values];
    }
    values.chunks(width).map(<[f64]>::to_vec).collect()
}

/// Hilos por defecto: las CPU que puede usar el proceso, como mucho 32.
pub fn default_threads() -> usize {
    std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(1)
        .clamp(1, MAX_THREADS)
}

fn env_choice(name: &str) -> Option<String> {
    std::env::var(name).ok().filter(|v| !v.is_empty())
}

/// `fast` pedido: `None` lee `$WSBUILDER_ACCEL_FAST` (apagado por defecto).
pub fn requested_fast(fast: Option<bool>) -> AccelResult<bool> {
    if let Some(value) = fast {
        return Ok(value);
    }
    let value = std::env::var(ENV_FAST).unwrap_or_default().trim().to_lowercase();
    match value.as_str() {
        "1" | "true" | "yes" | "on" => Ok(true),
        "" | "0" | "false" | "no" | "off" => Ok(false),
        _ => value_err(format!(
            "{ENV_FAST} must be one of 1, true, yes, on, 0, false, no, off, not {}",
            crate::unicode::py_repr(&value)
        )),
    }
}

fn requested_name(name: Option<&str>) -> AccelResult<String> {
    let name = name
        .map(str::to_string)
        .or_else(|| env_choice(ENV_ACCEL))
        .unwrap_or_else(|| "auto".into());
    let clean = name.trim().to_lowercase();
    if !ACCEL_BACKENDS.contains(&clean.as_str()) {
        return value_err(format!(
            "accel must be one of {}, not {}",
            ACCEL_BACKENDS.join(", "),
            crate::unicode::py_repr(&name)
        ));
    }
    Ok(clean)
}

fn requested_simd(simd: Option<&str>) -> AccelResult<String> {
    let simd = simd
        .map(str::to_string)
        .or_else(|| env_choice(ENV_SIMD))
        .unwrap_or_else(|| "auto".into());
    let clean = simd.trim().to_lowercase();
    if !SIMD_LEVELS.contains(&clean.as_str()) {
        return value_err(format!(
            "simd must be one of {}, not {}",
            SIMD_LEVELS.join(", "),
            crate::unicode::py_repr(&simd)
        ));
    }
    Ok(clean)
}

/// Opciones de [`Accel::with_options`].
#[derive(Clone, Debug, Default)]
pub struct AccelOptions {
    /// Hilos (por defecto [`default_threads`]).
    pub threads: Option<usize>,
    /// Multiplicaciones por bloque de trabajo (por defecto [`NATIVE_CHUNK_MACS`] y,
    /// en los productos del modo rápido, [`FAST_CHUNK_MACS`]).
    pub chunk_macs: Option<usize>,
    /// Uno de [`SIMD_LEVELS`] (por defecto `$WSBUILDER_ACCEL_SIMD` o `auto`).
    pub simd: Option<String>,
    /// Modo rápido int8 (`None`: `$WSBUILDER_ACCEL_FAST`).
    pub fast: Option<bool>,
}

/// Un backend de álgebra: núcleo, hilos y modo.
pub struct Accel {
    name: &'static str,
    kernel: Kernel,
    fast: bool,
    simd: Simd,
    chunk_macs: usize,
    fast_chunk_macs: usize,
    pool: Option<Pool>,
    threads: usize,
}

impl fmt::Debug for Accel {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "<Accel {} threads={} fast={}>", self.name, self.threads, self.fast)
    }
}

/// Un backend por nombre: `auto` (por defecto o `$WSBUILDER_ACCEL`),
/// `native`, `process` o `reference`.
///
/// `fast` pide el modo int8, que solo tiene `native` (`auto` lo usa como
/// `native`); `reference` y `process` lo rechazan con `ValueError`.
pub fn create_backend(name: Option<&str>, threads: Option<usize>, fast: Option<bool>) -> AccelResult<Accel> {
    let name = requested_name(name)?;
    if let Some(true) = fast {
        if name == "reference" || name == "process" {
            return value_err(format!("fast needs the native backend, not '{name}'"));
        }
    }
    let options = AccelOptions {
        threads,
        fast,
        ..AccelOptions::default()
    };
    Accel::with_options(&name, options)
}

impl Accel {
    /// El backend `native` con sus opciones por defecto.
    pub fn native() -> AccelResult<Accel> {
        Accel::with_options("native", AccelOptions::default())
    }

    /// El backend `reference` (el núcleo de referencia).
    pub fn reference() -> Accel {
        Accel::with_options(
            "reference",
            AccelOptions {
                fast: Some(false),
                ..AccelOptions::default()
            },
        )
        .expect("reference backend")
    }

    /// Un backend por nombre con `options`.
    pub fn with_options(name: &str, options: AccelOptions) -> AccelResult<Accel> {
        let name = requested_name(Some(name))?;
        let (label, kernel) = match name.as_str() {
            "reference" => ("reference", Kernel::Reference),
            "process" => ("process", Kernel::Reference),
            _ => ("native", Kernel::Native),
        };
        let fast = if kernel == Kernel::Native {
            requested_fast(options.fast)?
        } else {
            if options.fast == Some(true) {
                return value_err(format!("fast needs the native backend, not '{label}'"));
            }
            false
        };
        let simd = requested_simd(options.simd.as_deref())?;
        let simd = match simd.as_str() {
            "none" => Simd::None,
            "avx2" => Simd::Avx2,
            "avx512" => Simd::Avx512,
            _ => Simd::best(),
        };
        if simd > Simd::best() {
            return Err(AccelError::Unavailable(format!(
                "the {} kernels need an x86-64 CPU with {}",
                simd.name(),
                match simd {
                    Simd::Avx512 => "AVX-512 F, BW, VL and VNNI",
                    _ => "AVX2 and F16C",
                }
            )));
        }
        let threads = match options.threads {
            Some(0) => return value_err("threads must be a positive integer"),
            Some(n) => n,
            None => default_threads(),
        };
        let pool = (threads > 1).then(|| Pool::new(threads - 1));
        let threads = pool.as_ref().map_or(1, Pool::threads);
        Ok(Accel {
            name: label,
            kernel,
            fast,
            simd,
            chunk_macs: options.chunk_macs.unwrap_or(NATIVE_CHUNK_MACS).max(1),
            fast_chunk_macs: options.chunk_macs.unwrap_or(FAST_CHUNK_MACS).max(1),
            pool,
            threads,
        })
    }

    /// `native`, `process` o `reference`.
    pub fn name(&self) -> &'static str {
        self.name
    }

    /// El núcleo de los productos.
    pub fn kernel(&self) -> Kernel {
        self.kernel
    }

    /// `true` si los productos cuantizados usan el modo int8.
    pub fn fast(&self) -> bool {
        self.fast
    }

    /// Hilos que trabajan en cada producto.
    pub fn threads(&self) -> usize {
        self.threads
    }

    /// Nivel SIMD en uso (uno de [`SIMD_LEVELS`]): los resultados no cambian.
    pub fn simd(&self) -> &'static str {
        match self.kernel {
            Kernel::Native if self.fast => self.simd.name(),
            Kernel::Native => self.simd.min(Simd::Avx2).name(),
            Kernel::Reference => "none",
        }
    }

    fn avx2(&self) -> bool {
        self.simd >= Simd::Avx2
    }

    /// Descripción para `describe()`.
    pub fn describe(&self) -> Json {
        crate::obj!(
            "name" => self.name,
            "threads" => self.threads as i64,
            "simd" => self.simd(),
            "fast" => self.fast,
            "vector_ops" => Json::Array(VECTOR_OPS.iter().map(|&op| Json::from(op)).collect()),
        )
    }

    /// Ejecuta `job` en todos los hilos que pueden tomar alguno de sus `blocks`.
    fn parallel(&self, blocks: usize, job: &Job<'_>) {
        match &self.pool {
            Some(pool) if blocks > 1 => pool.run(blocks - 1, job),
            _ => job(),
        }
    }

    fn dot(&self, dtype: MatrixDtype) -> Dot {
        Dot {
            kernel: self.kernel,
            q4_0: dtype == MatrixDtype::Q4_0,
            avx2: self.avx2(),
        }
    }

    /// `f(i, elemento)` para cada elemento, repartidos entre los hilos. Si `f`
    /// entra en pánico en cualquiera de ellos, también lo hace esta llamada.
    pub(crate) fn for_each<T: Send>(&self, items: &mut [T], f: impl Fn(usize, &mut T) + Sync) {
        let count = items.len();
        let next = AtomicUsize::new(0);
        let finished = AtomicUsize::new(0);
        let target = ItemPtr(items.as_mut_ptr());
        self.parallel(count, &|| loop {
            let i = next.fetch_add(1, Ordering::Relaxed);
            if i >= count {
                break;
            }
            // SAFETY: i < count y el contador entrega cada índice una sola vez.
            f(i, unsafe { target.get(i) });
            finished.fetch_add(1, Ordering::Relaxed);
        });
        // El pool descarta los pánicos de sus hilos: que no pasen por buenos.
        assert_eq!(finished.into_inner(), count, "a worker thread panicked");
    }

    /// [`softmax`] con las exponenciales repartidas entre los hilos: los mismos
    /// bits.
    pub fn softmax(&self, scores: &[f64]) -> Vec<f64> {
        const CHUNK: usize = 1 << 13;
        if scores.len() <= CHUNK {
            return softmax(scores);
        }
        let peak = py_max(scores);
        let mut out = vec![0.0; scores.len()];
        let mut chunks: Vec<&mut [f64]> = out.chunks_mut(CHUNK).collect();
        self.for_each(&mut chunks, |i, chunk| {
            for (slot, score) in chunk.iter_mut().zip(&scores[i * CHUNK..]) {
                *slot = (score - peak).exp();
            }
        });
        let total = py_sum(out.iter().copied());
        out.iter_mut().for_each(|v| *v /= total);
        out
    }

    /// Prepara una matriz de bytes (ver [`Matrix::from_bytes`]).
    pub fn prepare_matrix(&self, rows: usize, cols: usize, dtype: &str, data: Vec<u8>) -> AccelResult<Arc<Matrix>> {
        Matrix::from_bytes(rows, cols, dtype, data).map(Arc::new)
    }

    /// `matrix · x (+ bias)`.
    pub fn matvec(&self, matrix: &Matrix, x: &[f64], bias: Option<&[f64]>) -> AccelResult<Vec<f64>> {
        let mut out = self.matmul(matrix, &[x], bias)?;
        Ok(out.pop().unwrap_or_default())
    }

    /// `matvec` de cada vector de `xs`: cada fila se decodifica una vez para
    /// todos y cada resultado es el de `matvec`, bit a bit.
    pub fn matmul(&self, matrix: &Matrix, xs: &[&[f64]], bias: Option<&[f64]>) -> AccelResult<Vec<Vec<f64>>> {
        let (rows, cols) = (matrix.rows, matrix.cols);
        for x in xs {
            if x.len() != cols {
                return value_err(format!("the vector has {} values, expected {cols}", x.len()));
            }
        }
        if let Some(bias) = bias {
            if bias.len() != rows {
                return value_err(format!("the bias has {} values, expected {rows}", bias.len()));
            }
        }
        if xs.is_empty() {
            return Ok(Vec::new());
        }
        let count = xs.len();
        let mut out = vec![0.0f64; rows * count];
        if self.fast && matrix.dtype.quantized() {
            self.fast_product(matrix, xs, bias, &mut out);
        } else {
            let dot = self.dot(matrix.dtype);
            let block_rows = (self.chunk_macs / (cols * count).max(1)).max(1).next_multiple_of(TILE);
            let blocks = rows.div_ceil(block_rows);
            let next = AtomicUsize::new(0);
            let target = OutPtr(out.as_mut_ptr());
            let job = || {
                let mut decoded = vec![0.0f64; TILE * cols];
                let mut scratch = DecodeScratch::default();
                loop {
                    let block = next.fetch_add(1, Ordering::Relaxed);
                    if block >= blocks {
                        break;
                    }
                    let end = rows.min((block + 1) * block_rows);
                    for first in (block * block_rows..end).step_by(TILE) {
                        let held = TILE.min(end - first);
                        for (r, out) in decoded.chunks_exact_mut(cols.max(1)).enumerate().take(held) {
                            let row = matrix.row_data(first + r);
                            prefetch(row);
                            decode(dot.avx2, matrix.dtype, row, out, &mut scratch);
                        }
                        for (v, x) in xs.iter().enumerate() {
                            let values = dot.rows(&decoded, held, x);
                            for (r, value) in (first..first + held).zip(values) {
                                let value = bias.map_or(value, |b| value + b[r]);
                                // SAFETY: la fila r de cada vector solo la escribe este bloque.
                                unsafe { target.write(v * rows + r, value) };
                            }
                        }
                    }
                }
            };
            self.parallel(blocks, &job);
        }
        Ok(split_rows(out, rows))
    }

    /// Atención de una consulta (`heads x head_dim`) sobre la caché: las
    /// posiciones desde `start` de las filas `keys[h]`/`values[h]` de cada
    /// cabeza KV.
    #[allow(clippy::too_many_arguments)]
    pub fn attend(
        &self,
        q: &[f64],
        keys: &[Vec<f64>],
        values: &[Vec<f64>],
        heads: usize,
        kv_heads: usize,
        head_dim: usize,
        start: usize,
        scale: f64,
        softcap: Option<f64>,
    ) -> AccelResult<Vec<f64>> {
        self.attend_rows(q, keys, values, heads, kv_heads, head_dim, start, scale, softcap)
    }

    /// [`attend`](Self::attend) con filas de cualquier precisión.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn attend_rows<T: KvValue>(
        &self,
        q: &[f64],
        keys: &[Vec<T>],
        values: &[Vec<T>],
        heads: usize,
        kv_heads: usize,
        head_dim: usize,
        start: usize,
        scale: f64,
        softcap: Option<f64>,
    ) -> AccelResult<Vec<f64>> {
        let length = check_attention(q, keys, values, heads, kv_heads, head_dim, start)?;
        let mut out = self.attention(
            &[q],
            keys,
            values,
            heads,
            kv_heads,
            head_dim,
            &[start],
            &[length],
            scale,
            softcap,
        );
        Ok(out.pop().unwrap_or_default())
    }

    /// [`attend`](Self::attend) de cada consulta de un lote: la `j` mira las
    /// posiciones `starts[j]..lengths[j]` (la caché puede tener ya las de las
    /// consultas siguientes).
    #[allow(clippy::too_many_arguments)]
    pub fn attend_batch(
        &self,
        qs: &[&[f64]],
        keys: &[Vec<f64>],
        values: &[Vec<f64>],
        heads: usize,
        kv_heads: usize,
        head_dim: usize,
        starts: &[usize],
        lengths: &[usize],
        scale: f64,
        softcap: Option<f64>,
    ) -> AccelResult<Vec<Vec<f64>>> {
        self.attend_batch_rows(
            qs, keys, values, heads, kv_heads, head_dim, starts, lengths, scale, softcap,
        )
    }

    /// [`attend_batch`](Self::attend_batch) con filas de cualquier precisión.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn attend_batch_rows<T: KvValue>(
        &self,
        qs: &[&[f64]],
        keys: &[Vec<T>],
        values: &[Vec<T>],
        heads: usize,
        kv_heads: usize,
        head_dim: usize,
        starts: &[usize],
        lengths: &[usize],
        scale: f64,
        softcap: Option<f64>,
    ) -> AccelResult<Vec<Vec<f64>>> {
        check_batch(qs.len(), keys, values, head_dim, starts, lengths)?;
        for q in qs {
            check_attention(q, keys, values, heads, kv_heads, head_dim, 0)?;
        }
        Ok(self.attention(
            qs, keys, values, heads, kv_heads, head_dim, starts, lengths, scale, softcap,
        ))
    }

    #[allow(clippy::too_many_arguments)]
    fn attention<T: KvValue>(
        &self,
        qs: &[&[f64]],
        keys: &[Vec<T>],
        values: &[Vec<T>],
        heads: usize,
        kv_heads: usize,
        head_dim: usize,
        starts: &[usize],
        lengths: &[usize],
        scale: f64,
        softcap: Option<f64>,
    ) -> Vec<Vec<f64>> {
        let count = qs.len();
        let width = heads * head_dim;
        let group = heads / kv_heads;
        let items = count * kv_heads;
        let mut out = vec![0.0f64; count * width];
        let longest = (0..count).map(|j| lengths[j] - starts[j]).max().unwrap_or(1);
        let per_item = (longest * head_dim * group * 2).max(1);
        let block_items = (self.chunk_macs / per_item).max(1);
        let blocks = items.div_ceil(block_items);
        let next = AtomicUsize::new(0);
        let target = OutPtr(out.as_mut_ptr());
        let (kernel, avx2) = (self.kernel, self.avx2());
        let job = || {
            let mut scores = Vec::with_capacity(longest);
            let mut result = vec![0.0f64; head_dim];
            loop {
                let block = next.fetch_add(1, Ordering::Relaxed);
                if block >= blocks {
                    break;
                }
                for item in block * block_items..items.min((block + 1) * block_items) {
                    let (query, kv) = (item / kv_heads, item % kv_heads);
                    for head in kv * group..(kv + 1) * group {
                        let q = &qs[query][head * head_dim..(head + 1) * head_dim];
                        let (k_rows, v_rows) = (&keys[kv], &values[kv]);
                        let (start, end) = (starts[query], lengths[query]);
                        let span = Span {
                            start,
                            end,
                            scale,
                            softcap,
                        };
                        T::attend(kernel, avx2, q, k_rows, v_rows, &span, &mut scores, &mut result);
                        let base = query * width + head * head_dim;
                        for (d, &value) in result.iter().enumerate() {
                            // SAFETY: cada (consulta, cabeza) la escribe un solo bloque.
                            unsafe { target.write(base + d, value) };
                        }
                    }
                }
            }
        };
        self.parallel(blocks, &job);
        split_rows(out, width)
    }

    /// Añade las claves `ks` y valores `vs` de unos tokens (`kv_heads x
    /// head_dim` cada uno) a las filas de la caché.
    pub fn append_kv(
        &self,
        keys: &mut [Vec<f64>],
        values: &mut [Vec<f64>],
        ks: &[&[f64]],
        vs: &[&[f64]],
        kv_heads: usize,
        head_dim: usize,
    ) -> AccelResult<()> {
        self.append_rows(keys, values, ks, vs, kv_heads, head_dim)
    }

    /// [`append_kv`](Self::append_kv) con filas de cualquier precisión.
    pub(crate) fn append_rows<T: KvValue>(
        &self,
        keys: &mut [Vec<T>],
        values: &mut [Vec<T>],
        ks: &[&[f64]],
        vs: &[&[f64]],
        kv_heads: usize,
        head_dim: usize,
    ) -> AccelResult<()> {
        for vector in ks.iter().chain(vs) {
            if vector.len() != kv_heads * head_dim {
                return value_err(format!(
                    "a key or value has {} values, expected {}",
                    vector.len(),
                    kv_heads * head_dim
                ));
            }
        }
        if ks.len() != vs.len() || keys.len() != kv_heads || values.len() != kv_heads {
            return value_err("give one key and one value per token, and kv_heads cache rows");
        }
        for (rows, vectors) in [(keys, ks), (values, vs)] {
            for vector in vectors {
                for (head, row) in rows.iter_mut().enumerate() {
                    if row.capacity() - row.len() < head_dim {
                        // De tramo en tramo: duplicar reservaría memoria de más.
                        row.reserve_exact(KV_GROWTH * head_dim);
                    }
                    T::append(self.avx2(), row, &vector[head * head_dim..(head + 1) * head_dim]);
                }
            }
        }
        Ok(())
    }

    // -------------------------------------------------------- modo rápido

    fn fast_product(&self, matrix: &Matrix, xs: &[&[f64]], bias: Option<&[f64]>, out: &mut [f64]) {
        let (rows, cols) = (matrix.rows, matrix.cols);
        let size = matrix.dtype.block().0;
        let (count, avx2) = (xs.len(), self.avx2());
        let mut acts: Vec<Q8Activations> = xs.iter().map(|_| Q8Activations::default()).collect();
        self.for_each(&mut acts, |v, act| *act = Q8Activations::new(avx2, xs[v], size));
        #[cfg(target_arch = "x86_64")]
        let woven = panel::Panel::suits(matrix, self.simd, count);
        #[cfg(not(target_arch = "x86_64"))]
        let woven = false;
        // Grupos enteros de filas: comparten cada lectura de la entrada.
        let group = if woven { 4 * TILE } else { TILE };
        let block_rows = (self.fast_chunk_macs / (cols * count).max(1))
            .max(1)
            .next_multiple_of(group);
        let blocks = rows.div_ceil(block_rows);
        let next = AtomicUsize::new(0);
        let target = OutPtr(out.as_mut_ptr());
        let acts = &acts;
        #[cfg(target_arch = "x86_64")]
        if woven {
            self.parallel(blocks, &|| {
                let mut panel = panel::Panel::new(matrix, self.simd, count);
                loop {
                    let block = next.fetch_add(1, Ordering::Relaxed);
                    if block >= blocks {
                        break;
                    }
                    let end = rows.min((block + 1) * block_rows);
                    for first in (block * block_rows..end).step_by(panel::ROWS) {
                        panel.multiply(first, panel::ROWS.min(end - first), acts, |v, r, value| {
                            let value = bias.map_or(value, |b| value + b[r]);
                            // SAFETY: la fila r de cada vector solo la escribe este bloque.
                            unsafe { target.write(v * rows + r, value) };
                        });
                    }
                }
            });
            return;
        }
        let job = || {
            let mut tile = Tile::new(matrix);
            loop {
                let block = next.fetch_add(1, Ordering::Relaxed);
                if block >= blocks {
                    break;
                }
                let end = rows.min((block + 1) * block_rows);
                for first in (block * block_rows..end).step_by(TILE) {
                    let held = TILE.min(end - first);
                    tile.unpack(avx2, first, held);
                    for (v, act) in acts.iter().enumerate() {
                        let values = tile.dot(avx2, act);
                        for (r, value) in (first..first + held).zip(values) {
                            let value = bias.map_or(value, |b| value + b[r]);
                            // SAFETY: la fila r de cada vector solo la escribe este bloque.
                            unsafe { target.write(v * rows + r, value) };
                        }
                    }
                }
            }
        };
        self.parallel(blocks, &job);
    }
}

fn check_attention<T>(
    q: &[f64],
    keys: &[Vec<T>],
    values: &[Vec<T>],
    heads: usize,
    kv_heads: usize,
    head_dim: usize,
    start: usize,
) -> AccelResult<usize> {
    for (name, value) in [("heads", heads), ("kv_heads", kv_heads), ("head_dim", head_dim)] {
        if value < 1 {
            return value_err(format!("{name} must be a positive integer"));
        }
    }
    if heads % kv_heads != 0 {
        return value_err("heads must be a multiple of kv_heads");
    }
    if q.len() != heads * head_dim {
        return value_err(format!(
            "the query has {} values, expected {}",
            q.len(),
            heads * head_dim
        ));
    }
    if keys.len() != kv_heads || values.len() != kv_heads {
        return value_err(format!("the cache must have {kv_heads} key and value rows"));
    }
    let length = keys[0].len() / head_dim;
    for rows in keys.iter().chain(values) {
        if rows.len() != length * head_dim {
            return value_err("every KV head must hold the same positions of head_dim values");
        }
    }
    if start >= length {
        return value_err(format!("start must be in [0, {length})"));
    }
    Ok(length)
}

fn check_batch<T>(
    count: usize,
    keys: &[Vec<T>],
    values: &[Vec<T>],
    head_dim: usize,
    starts: &[usize],
    lengths: &[usize],
) -> AccelResult<usize> {
    if head_dim < 1 {
        return value_err("head_dim must be a positive integer");
    }
    if keys.is_empty() || keys.len() != values.len() {
        return value_err("the cache must have as many key rows as value rows");
    }
    let held = keys[0].len() / head_dim;
    for rows in keys.iter().chain(values) {
        if rows.len() != held * head_dim {
            return value_err("every KV head must hold the same positions of head_dim values");
        }
    }
    if count != starts.len() || count != lengths.len() {
        return value_err("give one start and one length per query");
    }
    for (&start, &length) in starts.iter().zip(lengths) {
        if !(start < length && length <= held) {
            return value_err(format!("each query must attend positions within [0, {held})"));
        }
    }
    Ok(held)
}

/// Posiciones que mira una consulta y cómo se escalan sus puntuaciones.
pub(crate) struct Span {
    start: usize,
    end: usize,
    scale: f64,
    softcap: Option<f64>,
}

/// Un valor de la caché KV: `f64` (exacto) o [`Half`] (modo rápido).
pub(crate) trait KvValue: Copy + Send + Sync {
    /// Añade `values` a `row`.
    fn append(avx2: bool, row: &mut Vec<Self>, values: &[f64]);

    /// Atención de una cabeza: deja en `result` la mezcla de `values`.
    #[allow(clippy::too_many_arguments)]
    fn attend(
        kernel: Kernel,
        avx2: bool,
        q: &[f64],
        keys: &[Self],
        values: &[Self],
        span: &Span,
        scores: &mut Vec<f64>,
        result: &mut [f64],
    );
}

impl KvValue for f64 {
    fn append(_avx2: bool, row: &mut Vec<f64>, values: &[f64]) {
        row.extend_from_slice(values);
    }

    fn attend(
        kernel: Kernel,
        _avx2: bool,
        q: &[f64],
        keys: &[f64],
        values: &[f64],
        span: &Span,
        scores: &mut Vec<f64>,
        result: &mut [f64],
    ) {
        let attend = match kernel {
            Kernel::Native => attend_native,
            Kernel::Reference => attend_reference,
        };
        let head_dim = q.len();
        attend(
            q,
            keys,
            values,
            head_dim,
            span.start,
            span.end,
            span.scale,
            span.softcap,
            scores,
            result,
        );
    }
}

/// Un `f16`: la caché del modo rápido.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(transparent)]
pub(crate) struct Half(pub(crate) u16);

impl Half {
    fn get(self) -> f32 {
        f16_table()[self.0 as usize]
    }

    /// El `f16` más cercano, y al par en los empates, como
    /// [`weights::f64_to_f16_bits`], pero sin saltos: se vectoriza. Fuera del
    /// rango de `f16`, el valor mayor con su signo.
    #[inline(always)]
    fn from_f64(value: f64) -> Half {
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
fn append_half_body(row: &mut Vec<Half>, values: &[f64]) {
    let start = row.len();
    row.resize(start + values.len(), Half(0));
    for (slot, &value) in row[start..].iter_mut().zip(values) {
        *slot = Half::from_f64(value);
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn append_half_avx2(row: &mut Vec<Half>, values: &[f64]) {
    append_half_body(row, values)
}

impl KvValue for Half {
    fn append(avx2: bool, row: &mut Vec<Half>, values: &[f64]) {
        #[cfg(target_arch = "x86_64")]
        if avx2 {
            // SAFETY: la CPU tiene AVX2 (comprobado al crear el backend).
            return unsafe { append_half_avx2(row, values) };
        }
        let _ = avx2;
        append_half_body(row, values)
    }

    fn attend(
        _kernel: Kernel,
        avx2: bool,
        q: &[f64],
        keys: &[Half],
        values: &[Half],
        span: &Span,
        scores: &mut Vec<f64>,
        result: &mut [f64],
    ) {
        let head_dim = q.len();
        let query: Vec<f32> = q.iter().map(|&v| v as f32).collect();
        let rows = span.start * head_dim..span.end * head_dim;
        scores.clear();
        let keys = keys[rows.clone()].chunks_exact(4 * head_dim);
        let rest = keys.remainder().chunks_exact(head_dim);
        scores.extend(keys.flat_map(|keys| dot_half_4(avx2, &query, keys)));
        scores.extend(rest.map(|key| dot_half(avx2, &query, key)));
        for score in scores.iter_mut() {
            *score *= span.scale;
            if let Some(cap) = span.softcap {
                *score = (*score / cap).tanh() * cap;
            }
        }
        let peak = scores.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let mut total = 0.0;
        for score in scores.iter_mut() {
            *score = (*score - peak).exp();
            total += *score;
        }
        let mut mix = vec![0.0f32; head_dim];
        let weights: Vec<f32> = scores.iter().map(|score| (score / total) as f32).collect();
        mix_half(avx2, &mut mix, &weights, &values[rows]);
        for (slot, v) in result.iter_mut().zip(mix) {
            *slot = v as f64;
        }
    }
}

/// Sumas parciales del producto escalar en `f32`.
const F32_LANES: usize = 16;

/// Producto escalar en `f32`, con un orden de sumas fijo.
fn dot_half(avx2: bool, a: &[f32], b: &[Half]) -> f64 {
    let mut acc = [0.0f32; F32_LANES];
    let full = a.len().min(b.len()) / F32_LANES * F32_LANES;
    let ((a, a_tail), (b, b_tail)) = (a.split_at(full), b.split_at(full));
    #[cfg(target_arch = "x86_64")]
    if avx2 {
        // SAFETY: la CPU tiene AVX2 y F16C (comprobado al crear el backend).
        unsafe { dot_half_avx2(&mut acc, a, b) };
    }
    if !avx2 {
        for (a, b) in a.chunks_exact(F32_LANES).zip(b.chunks_exact(F32_LANES)) {
            for ((slot, x), y) in acc.iter_mut().zip(a).zip(b) {
                *slot += x * y.get();
            }
        }
    }
    for (x, y) in a_tail.iter().zip(b_tail) {
        acc[0] += x * y.get();
    }
    acc.iter().map(|&v| v as f64).sum()
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,f16c")]
unsafe fn dot_half_avx2(acc: &mut [f32; F32_LANES], a: &[f32], b: &[Half]) {
    use std::arch::x86_64::*;
    let (mut low, mut high) = (_mm256_setzero_ps(), _mm256_setzero_ps());
    for (a, b) in a.chunks_exact(F32_LANES).zip(b.chunks_exact(F32_LANES)) {
        // SAFETY: 16 valores en cada trozo; `Half` es un `u16`.
        let first = _mm256_cvtph_ps(_mm_loadu_si128(b.as_ptr().cast()));
        let second = _mm256_cvtph_ps(_mm_loadu_si128(b.as_ptr().add(8).cast()));
        low = _mm256_add_ps(low, _mm256_mul_ps(_mm256_loadu_ps(a.as_ptr()), first));
        high = _mm256_add_ps(high, _mm256_mul_ps(_mm256_loadu_ps(a.as_ptr().add(8)), second));
    }
    // SAFETY: `acc` tiene sitio para los dos vectores de ocho `f32`.
    _mm256_storeu_ps(acc.as_mut_ptr(), low);
    _mm256_storeu_ps(acc.as_mut_ptr().add(8), high);
}

/// [`dot_half`] de las cuatro filas de `rows`, con los mismos bits.
fn dot_half_4(avx2: bool, a: &[f32], rows: &[Half]) -> [f64; 4] {
    #[cfg(target_arch = "x86_64")]
    if avx2 && a.len() % F32_LANES == 0 && rows.len() == 4 * a.len() {
        // SAFETY: la CPU tiene AVX2 y F16C (comprobado al crear el backend).
        return unsafe { dot_half_4_avx2(a, rows) };
    }
    std::array::from_fn(|r| dot_half(avx2, a, &rows[r * a.len()..(r + 1) * a.len()]))
}

/// # Safety
/// La CPU debe tener AVX2 y F16C, `a` medir un múltiplo de 16 y `rows`, cuatro
/// veces más.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,f16c")]
unsafe fn dot_half_4_avx2(a: &[f32], rows: &[Half]) -> [f64; 4] {
    use std::arch::x86_64::*;
    let width = a.len();
    let mut acc = [[_mm256_setzero_ps(); 4]; 2];
    for first in (0..width).step_by(F32_LANES) {
        for (half, acc) in acc.iter_mut().enumerate() {
            // SAFETY: ocho valores de `a` y de cada fila; `Half` es un `u16`.
            let x = _mm256_loadu_ps(a.as_ptr().add(first + 8 * half));
            for (r, sum) in acc.iter_mut().enumerate() {
                let y = _mm_loadu_si128(rows.as_ptr().add(r * width + first + 8 * half).cast());
                *sum = _mm256_add_ps(*sum, _mm256_mul_ps(x, _mm256_cvtph_ps(y)));
            }
        }
    }
    // Las 16 sumas de cada fila, en orden, pero las cuatro filas a la vez.
    let mut total = _mm256_setzero_pd();
    for [a, b, c, d] in acc {
        let (ab, cd) = (_mm256_unpacklo_ps(a, b), _mm256_unpacklo_ps(c, d));
        let (ef, gh) = (_mm256_unpackhi_ps(a, b), _mm256_unpackhi_ps(c, d));
        let lanes = [
            _mm256_shuffle_ps::<0b01_00_01_00>(ab, cd),
            _mm256_shuffle_ps::<0b11_10_11_10>(ab, cd),
            _mm256_shuffle_ps::<0b01_00_01_00>(ef, gh),
            _mm256_shuffle_ps::<0b11_10_11_10>(ef, gh),
        ];
        for lane in lanes {
            total = _mm256_add_pd(total, _mm256_cvtps_pd(_mm256_castps256_ps128(lane)));
        }
        for lane in lanes {
            total = _mm256_add_pd(total, _mm256_cvtps_pd(_mm256_extractf128_ps::<1>(lane)));
        }
    }
    let mut out = [0.0; 4];
    // SAFETY: `out` tiene sitio para cuatro `f64`.
    _mm256_storeu_pd(out.as_mut_ptr(), total);
    out
}

/// Suma a `mix` cada fila de `values` por su peso, en orden.
fn mix_half(avx2: bool, mix: &mut [f32], weights: &[f32], values: &[Half]) {
    assert_eq!(values.len(), weights.len() * mix.len());
    let mut done = 0;
    #[cfg(target_arch = "x86_64")]
    if avx2 {
        done = mix.len() / 8 * 8;
        // SAFETY: la CPU tiene AVX2 y F16C (comprobado al crear el backend) y
        // `values` tiene una fila de `mix.len()` por peso.
        unsafe {
            let wide = done / 64 * 64;
            mix_columns_avx2::<8>(mix, 0..wide, weights, values);
            mix_columns_avx2::<1>(mix, wide..done, weights, values);
        }
    }
    let _ = avx2;
    for (row, weight) in values.chunks_exact(mix.len().max(1)).zip(weights) {
        for (slot, v) in mix[done..].iter_mut().zip(&row[done..]) {
            *slot += weight * v.get();
        }
    }
}

/// Las columnas `columns` de [`mix_half`], de `8 * N` en `8 * N`: cada grupo
/// recorre todas las filas sin salir de los registros.
///
/// # Safety
/// La CPU debe tener AVX2 y F16C; `columns` debe estar en `mix`, medir un
/// múltiplo de `8 * N`, y `values` tener una fila de `mix.len()` por peso.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,f16c")]
unsafe fn mix_columns_avx2<const N: usize>(
    mix: &mut [f32],
    columns: std::ops::Range<usize>,
    weights: &[f32],
    values: &[Half],
) {
    use std::arch::x86_64::*;
    let width = mix.len();
    for first in columns.step_by(8 * N) {
        let mut sums = [_mm256_setzero_ps(); N];
        for (k, sum) in sums.iter_mut().enumerate() {
            // SAFETY: ocho valores dentro de `columns`.
            *sum = _mm256_loadu_ps(mix.as_ptr().add(first + 8 * k));
        }
        for (row, &weight) in weights.iter().enumerate() {
            let scale = _mm256_set1_ps(weight);
            for (k, sum) in sums.iter_mut().enumerate() {
                // SAFETY: las mismas columnas de la fila `row`; `Half` es un `u16`.
                let value = values.as_ptr().add(row * width + first + 8 * k);
                let value = _mm256_cvtph_ps(_mm_loadu_si128(value.cast()));
                *sum = _mm256_add_ps(*sum, _mm256_mul_ps(scale, value));
            }
        }
        for (k, sum) in sums.into_iter().enumerate() {
            _mm256_storeu_ps(mix.as_mut_ptr().add(first + 8 * k), sum);
        }
    }
}

/// Atención nativa de una cabeza: sumas de izquierda a derecha.
#[allow(clippy::too_many_arguments)]
fn attend_native(
    q: &[f64],
    keys: &[f64],
    values: &[f64],
    head_dim: usize,
    start: usize,
    length: usize,
    scale: f64,
    softcap: Option<f64>,
    scores: &mut Vec<f64>,
    result: &mut [f64],
) {
    scores.clear();
    let mut peak = f64::NEG_INFINITY;
    for i in start..length {
        let key = &keys[i * head_dim..(i + 1) * head_dim];
        let mut score = 0.0;
        for d in 0..head_dim {
            score += q[d] * key[d];
        }
        score *= scale;
        if let Some(cap) = softcap {
            score = (score / cap).tanh() * cap;
        }
        scores.push(score);
        if score > peak {
            peak = score;
        }
    }
    let mut total = 0.0;
    for score in scores.iter_mut() {
        *score = (*score - peak).exp();
        total += *score;
    }
    for score in scores.iter_mut() {
        *score /= total;
    }
    result.iter_mut().for_each(|v| *v = 0.0);
    for (i, &weight) in (start..length).zip(scores.iter()) {
        let value = &values[i * head_dim..(i + 1) * head_dim];
        for d in 0..head_dim {
            result[d] += weight * value[d];
        }
    }
}

/// Atención de referencia para una cabeza.
#[allow(clippy::too_many_arguments)]
fn attend_reference(
    q: &[f64],
    keys: &[f64],
    values: &[f64],
    head_dim: usize,
    start: usize,
    length: usize,
    scale: f64,
    softcap: Option<f64>,
    scores: &mut Vec<f64>,
    result: &mut [f64],
) {
    scores.clear();
    for i in start..length {
        let key = &keys[i * head_dim..(i + 1) * head_dim];
        let mut score = py_sum(q.iter().zip(key).map(|(a, b)| a * b)) * scale;
        if let Some(cap) = softcap {
            score = (score / cap).tanh() * cap;
        }
        scores.push(score);
    }
    let weights = softmax(scores);
    for (d, slot) in result.iter_mut().enumerate() {
        *slot = py_sum(
            weights
                .iter()
                .enumerate()
                .map(|(n, w)| w * values[(start + n) * head_dim + d]),
        );
    }
}

// ------------------------------------------------------------ modo rápido int8

/// Un vector de entrada en int8: valores, escala por bloque y suma de cada 16.
#[derive(Default)]
struct Q8Activations {
    q: Vec<i8>,
    d: Vec<f64>,
    bsum: Vec<i16>,
}

impl Q8Activations {
    fn new(avx2: bool, x: &[f64], block: usize) -> Q8Activations {
        let mut act = Q8Activations {
            q: vec![0; x.len()],
            d: vec![0.0; x.len() / block],
            bsum: vec![0; x.len() / 16],
        };
        quantize_q8(avx2, x, block, &mut act.q, &mut act.d, &mut act.bsum);
        act
    }
}

fn quantize_q8(avx2: bool, x: &[f64], block: usize, q: &mut [i8], d: &mut [f64], bsum: &mut [i16]) {
    #[cfg(target_arch = "x86_64")]
    if avx2 {
        // SAFETY: la CPU tiene AVX2 (comprobado al crear el backend).
        return unsafe { quantize_q8_avx2(x, block, q, d, bsum) };
    }
    let _ = avx2;
    for b in 0..x.len() / block {
        let xs = &x[b * block..(b + 1) * block];
        let qs = &mut q[b * block..(b + 1) * block];
        let mut amax = 0.0f64;
        let mut bad = false;
        for &value in xs {
            let a = value.abs();
            if a.is_nan() || a.is_infinite() {
                bad = true;
            } else if a > amax {
                amax = a;
            }
        }
        if bad || amax == 0.0 {
            qs.iter_mut().for_each(|v| *v = 0);
            d[b] = if bad { f64::NAN } else { 0.0 };
        } else {
            for (slot, &value) in qs.iter_mut().zip(xs) {
                let v = value / amax * 127.0;
                let rounded = (if v < 0.0 { v - 0.5 } else { v + 0.5 }) as i32;
                *slot = rounded.clamp(-127, 127) as i8;
            }
            d[b] = amax / 127.0;
        }
    }
    for (j, slot) in bsum.iter_mut().enumerate() {
        *slot = q[16 * j..16 * j + 16].iter().map(|&v| v as i32).sum::<i32>() as i16;
    }
}

/// [`quantize_q8`] con AVX2: las mismas operaciones en el mismo orden.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn quantize_q8_avx2(x: &[f64], block: usize, q: &mut [i8], d: &mut [f64], bsum: &mut [i16]) {
    use std::arch::x86_64::*;
    assert!(block % 16 == 0 && q.len() == x.len() && d.len() == x.len() / block && bsum.len() == x.len() / 16);
    let sign = _mm256_set1_pd(-0.0);
    let bounds = (_mm256_set1_pd(f64::MAX), _mm256_set1_pd(0.5), _mm256_set1_pd(127.0));
    let (largest, half, top) = bounds;
    let blocks = x.chunks_exact(block).zip(q.chunks_exact_mut(block)).zip(d.iter_mut());
    for (b, ((xs, qs), d)) in blocks.enumerate() {
        let (mut peak, mut good) = (_mm256_setzero_pd(), _mm256_castsi256_pd(_mm256_set1_epi64x(-1)));
        for values in xs.chunks_exact(4) {
            // SAFETY: `values` tiene cuatro `f64`.
            let size = _mm256_andnot_pd(sign, _mm256_loadu_pd(values.as_ptr()));
            good = _mm256_and_pd(good, _mm256_cmp_pd::<_CMP_LE_OQ>(size, largest));
            peak = _mm256_max_pd(peak, size);
        }
        let mut peaks = [0.0f64; 4];
        _mm256_storeu_pd(peaks.as_mut_ptr(), peak);
        let amax = peaks.iter().copied().fold(0.0, f64::max);
        let sums = &mut bsum[b * (block / 16)..(b + 1) * (block / 16)];
        if _mm256_movemask_pd(good) != 0b1111 || amax == 0.0 {
            qs.fill(0);
            sums.fill(0);
            *d = if amax == 0.0 && _mm256_movemask_pd(good) == 0b1111 {
                0.0
            } else {
                f64::NAN
            };
            continue;
        }
        *d = amax / 127.0;
        let scale = _mm256_set1_pd(amax);
        for ((xs, qs), sum) in xs.chunks_exact(16).zip(qs.chunks_exact_mut(16)).zip(sums) {
            let mut parts = [_mm_setzero_si128(); 4];
            for (part, values) in parts.iter_mut().zip(xs.chunks_exact(4)) {
                // SAFETY: `values` tiene cuatro `f64`. |v| <= 127,5: cabe en `i32`.
                let v = _mm256_mul_pd(_mm256_div_pd(_mm256_loadu_pd(values.as_ptr()), scale), top);
                let away = _mm256_or_pd(half, _mm256_and_pd(v, sign));
                *part = _mm256_cvttpd_epi32(_mm256_add_pd(v, away));
            }
            let (low, high) = (_mm_packs_epi32(parts[0], parts[1]), _mm_packs_epi32(parts[2], parts[3]));
            // `|x| <= amax`, así que ningún valor pasa de 127: no hace falta recortar.
            // SAFETY: `qs` tiene 16 bytes.
            _mm_storeu_si128(qs.as_mut_ptr().cast(), _mm_packs_epi16(low, high));
            let pairs = _mm_madd_epi16(_mm_add_epi16(low, high), _mm_set1_epi16(1));
            let pairs = _mm_add_epi32(pairs, _mm_shuffle_epi32::<0b01_00_11_10>(pairs));
            *sum = _mm_cvtsi128_si32(_mm_add_epi32(pairs, _mm_shuffle_epi32::<0b10_11_00_01>(pairs))) as i16;
        }
    }
}

#[derive(Clone, Copy, Default)]
struct QBlock {
    d: f32,
    m: f32,
    fold: bool,
    sc: [i16; 16],
    mn: [i16; 16],
}

fn half_at(data: &[u8], at: usize) -> f32 {
    f16_table()[read_u16(data, at) as usize]
}

fn read_u32(data: &[u8], at: usize) -> u32 {
    u32::from_le_bytes([data[at], data[at + 1], data[at + 2], data[at + 3]])
}

/// Los pesos de un bloque de 32 (Q4_0, Q4_1, Q5_0 o Q5_1).
#[inline(always)]
fn unpack_32(dtype: MatrixDtype, data: &[u8], w: &mut [u8]) {
    let mut put = |k: usize, value: i32| w[k] = value as i8 as u8;
    match dtype {
        MatrixDtype::Q4_0 => {
            for k in 0..16 {
                put(k, (data[2 + k] & 0x0f) as i32 - 8);
                put(k + 16, (data[2 + k] >> 4) as i32 - 8);
            }
        }
        MatrixDtype::Q4_1 => {
            for k in 0..16 {
                put(k, (data[4 + k] & 0x0f) as i32);
                put(k + 16, (data[4 + k] >> 4) as i32);
            }
        }
        MatrixDtype::Q5_0 => {
            let qh = read_u32(data, 2);
            for k in 0..16 {
                put(k, ((data[6 + k] & 0x0f) as u32 | (((qh >> k) << 4) & 0x10)) as i32 - 16);
                put(
                    k + 16,
                    ((data[6 + k] >> 4) as u32 | ((qh >> (k + 12)) & 0x10)) as i32 - 16,
                );
            }
        }
        _ => {
            let qh = read_u32(data, 4);
            for k in 0..16 {
                put(k, ((data[8 + k] & 0x0f) as u32 | (((qh >> k) << 4) & 0x10)) as i32);
                put(k + 16, ((data[8 + k] >> 4) as u32 | ((qh >> (k + 12)) & 0x10)) as i32);
            }
        }
    }
}

fn scale_min_k4(j: usize, q: &[u8]) -> (i16, i16) {
    if j < 4 {
        ((q[j] & 63) as i16, (q[j + 4] & 63) as i16)
    } else {
        (
            ((q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4)) as i16,
            ((q[j + 4] >> 4) | ((q[j] >> 6) << 4)) as i16,
        )
    }
}

fn k_scales(dtype: MatrixDtype, data: &[u8], p: &mut QBlock) {
    p.fold = false;
    match dtype {
        MatrixDtype::Q2_K => {
            p.d = half_at(data, 80);
            p.m = half_at(data, 82);
            for (k, &byte) in data[..16].iter().enumerate() {
                p.sc[k] = (byte & 0x0f) as i16;
                p.mn[k] = (byte >> 4) as i16;
            }
        }
        MatrixDtype::Q3_K => {
            let packed = &data[96..108];
            let mut scales = [0i32; 16];
            for k in 0..4 {
                scales[k] = ((packed[k] & 0x0f) as i32 | ((packed[8 + k] & 3) as i32) << 4) - 32;
                scales[4 + k] = ((packed[4 + k] & 0x0f) as i32 | (((packed[8 + k] >> 2) & 3) as i32) << 4) - 32;
                scales[8 + k] = ((packed[k] >> 4) as i32 | (((packed[8 + k] >> 4) & 3) as i32) << 4) - 32;
                scales[12 + k] = ((packed[4 + k] >> 4) as i32 | (((packed[8 + k] >> 6) & 3) as i32) << 4) - 32;
            }
            p.d = half_at(data, 108);
            p.m = p.d;
            p.fold = true;
            for (k, &scale) in scales.iter().enumerate() {
                p.sc[k] = scale as i16;
                p.mn[k] = (4 * scale) as i16;
            }
        }
        MatrixDtype::Q4_K | MatrixDtype::Q5_K => {
            p.d = half_at(data, 0);
            p.m = half_at(data, 2);
            for k in 0..8 {
                let (sc, mn) = scale_min_k4(k, &data[4..16]);
                p.sc[2 * k] = sc;
                p.sc[2 * k + 1] = sc;
                p.mn[2 * k] = mn;
                p.mn[2 * k + 1] = mn;
            }
        }
        _ => {
            p.d = half_at(data, 208);
            p.m = p.d;
            p.fold = true;
            for k in 0..16 {
                p.sc[k] = data[192 + k] as i8 as i16;
                p.mn[k] = 32 * p.sc[k];
            }
        }
    }
}

fn k_quants(dtype: MatrixDtype, data: &[u8], w: &mut [u8]) {
    let mut at = 0;
    let mut push = |value: u8| {
        w[at] = value;
        at += 1;
    };
    match dtype {
        MatrixDtype::Q2_K => {
            for n in 0..2 {
                let q = &data[16 + 32 * n..48 + 32 * n];
                for j in 0..4 {
                    for &byte in q {
                        push((byte >> (2 * j)) & 3);
                    }
                }
            }
        }
        MatrixDtype::Q3_K => {
            let hm = &data[..32];
            let mut bit = 1u8;
            for n in 0..2 {
                let q = &data[32 + 32 * n..64 + 32 * n];
                for j in 0..4 {
                    for (l, &byte) in q.iter().enumerate() {
                        push(((byte >> (2 * j)) & 3) + if hm[l] & bit != 0 { 4 } else { 0 });
                    }
                    bit = bit.wrapping_shl(1);
                }
            }
        }
        MatrixDtype::Q4_K => {
            for chunk in 0..4 {
                let q = &data[16 + 32 * chunk..48 + 32 * chunk];
                for &byte in q {
                    push(byte & 0x0f);
                }
                for &byte in q {
                    push(byte >> 4);
                }
            }
        }
        MatrixDtype::Q5_K => {
            let qh = &data[16..48];
            for chunk in 0..4 {
                let q = &data[48 + 32 * chunk..80 + 32 * chunk];
                for (l, &byte) in q.iter().enumerate() {
                    push((byte & 0x0f) + (((qh[l] >> (2 * chunk)) & 1) << 4));
                }
                for (l, &byte) in q.iter().enumerate() {
                    push((byte >> 4) + (((qh[l] >> (2 * chunk + 1)) & 1) << 4));
                }
            }
        }
        _ => {
            for n in 0..2 {
                let ql = &data[64 * n..64 * n + 64];
                let qh = &data[128 + 32 * n..160 + 32 * n];
                let out = &mut w[128 * n..128 * n + 128];
                for l in 0..32 {
                    out[l] = (ql[l] & 0x0f) | ((qh[l] & 3) << 4);
                    out[l + 32] = (ql[l + 32] & 0x0f) | (((qh[l] >> 2) & 3) << 4);
                    out[l + 64] = (ql[l] >> 4) | (((qh[l] >> 4) & 3) << 4);
                    out[l + 96] = (ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4);
                }
            }
        }
    }
}

fn unpack_row_k(dtype: MatrixDtype, row: &[u8], blocks: &mut [QBlock], w: &mut [u8]) {
    let rows = row
        .chunks_exact(dtype.block().1)
        .zip(blocks)
        .zip(w.chunks_exact_mut(256));
    for ((data, block), out) in rows {
        k_scales(dtype, data, block);
        k_quants(dtype, data, out);
    }
}

#[inline(always)]
fn unpack_row_32(dtype: MatrixDtype, row: &[u8], w: &mut [u8]) {
    for (data, out) in row.chunks_exact(dtype.block().1).zip(w.chunks_exact_mut(32)) {
        unpack_32(dtype, data, out);
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn unpack_row_32_avx2(dtype: MatrixDtype, row: &[u8], w: &mut [u8]) {
    unpack_row_32(dtype, row, w)
}

/// Bytes que se piden a la memoria antes de necesitarlos.
const PREFETCH_BYTES: usize = 4096;

/// Pide los bytes que siguen a `row` a [`PREFETCH_BYTES`]. Los pesos no caben
/// en la caché y la precarga de la CPU se para en cada página de 4 KiB.
#[inline(always)]
fn prefetch(row: &[u8]) {
    #[cfg(target_arch = "x86_64")]
    for at in (0..row.len()).step_by(64) {
        use std::arch::x86_64::*;
        // SAFETY: una precarga no lee ni falla con ninguna dirección.
        unsafe { _mm_prefetch::<_MM_HINT_T0>(row.as_ptr().wrapping_add(PREFETCH_BYTES + at).cast()) };
    }
    #[cfg(not(target_arch = "x86_64"))]
    let _ = (row, PREFETCH_BYTES);
}

/// Filas que se desempaquetan y multiplican juntas en el modo rápido.
const TILE: usize = 4;

/// [`TILE`] filas de una matriz con sus pesos en int8, listas para multiplicar.
struct Tile<'a> {
    matrix: &'a Matrix,
    /// Bloques por fila.
    count: usize,
    first: usize,
    held: usize,
    /// Escalas de los bloques de 256, una fila tras otra.
    blocks: Vec<QBlock>,
    /// Pesos, una fila tras otra. Los de Q8_0 se leen de la matriz.
    w: Vec<u8>,
    /// `d` y `m` de cada bloque, en `f64` y juntos los de las [`TILE`] filas.
    d: Vec<[f64; TILE]>,
    m: Vec<[f64; TILE]>,
}

impl<'a> Tile<'a> {
    fn new(matrix: &'a Matrix) -> Tile<'a> {
        let (size, _) = matrix.dtype.block();
        let count = matrix.cols / size;
        let copied = matrix.dtype != MatrixDtype::Q8_0;
        Tile {
            matrix,
            count,
            first: 0,
            held: 0,
            blocks: vec![QBlock::default(); if size == 256 { TILE * count } else { 0 }],
            w: vec![0; if copied { TILE * matrix.cols } else { 0 }],
            d: vec![[0.0; TILE]; count],
            m: vec![[0.0; TILE]; count],
        }
    }

    /// Prepara `held` filas desde `first`.
    fn unpack(&mut self, avx2: bool, first: usize, held: usize) {
        (self.first, self.held) = (first, held);
        let (dtype, cols, count) = (self.matrix.dtype, self.matrix.cols, self.count);
        let (size, bytes) = dtype.block();
        for r in 0..held {
            let row = self.matrix.row_data(first + r);
            prefetch(row);
            if size == 256 {
                let blocks = &mut self.blocks[r * count..(r + 1) * count];
                unpack_row(avx2, dtype, row, blocks, &mut self.w[r * cols..(r + 1) * cols]);
                for (b, block) in blocks.iter().enumerate() {
                    (self.d[b][r], self.m[b][r]) = (block.d as f64, block.m as f64);
                }
                continue;
            }
            let minimum = matches!(dtype, MatrixDtype::Q4_1 | MatrixDtype::Q5_1);
            for (b, data) in row.chunks_exact(bytes).enumerate() {
                self.d[b][r] = half_at(data, 0) as f64;
                self.m[b][r] = if minimum { half_at(data, 2) as f64 } else { 0.0 };
            }
            if dtype != MatrixDtype::Q8_0 {
                unpack_row(avx2, dtype, row, &mut [], &mut self.w[r * cols..(r + 1) * cols]);
            }
        }
    }

    /// Los pesos de una fila y cuántos bytes separan el principio de dos bloques.
    fn weights(&self, r: usize) -> (&[u8], usize) {
        let (cols, dtype) = (self.matrix.cols, self.matrix.dtype);
        let (size, bytes) = dtype.block();
        if dtype == MatrixDtype::Q8_0 {
            (&self.matrix.row_data(self.first + r)[2..], bytes)
        } else {
            (&self.w[r * cols..(r + 1) * cols], size)
        }
    }

    /// El producto de cada fila por `x`: solo valen los `held` primeros.
    fn dot(&self, avx2: bool, x: &Q8Activations) -> [f64; TILE] {
        let large = self.matrix.dtype.block().0 == 256;
        #[cfg(target_arch = "x86_64")]
        if avx2 {
            // SAFETY: la CPU tiene AVX2 (comprobado al crear el backend) y las
            // funciones comprueban la longitud de los datos.
            return unsafe {
                if matches!(self.matrix.dtype, MatrixDtype::Q4_K | MatrixDtype::Q5_K) {
                    dot_tile_k_avx2::<true>(self, x)
                } else if large {
                    dot_tile_k_avx2::<false>(self, x)
                } else {
                    dot_tile_32_avx2(self, x)
                }
            };
        }
        let _ = avx2;
        let mut out = [0.0; TILE];
        for (r, slot) in out.iter_mut().enumerate().take(self.held) {
            *slot = if large {
                dot_row_k(self, r, x)
            } else {
                dot_row_32(self, r, x)
            };
        }
        out
    }
}

/// Desempaqueta una fila con la mejor versión para la CPU. `blocks` recibe las
/// escalas de los bloques de 256; los de 32 no lo usan.
fn unpack_row(avx2: bool, dtype: MatrixDtype, row: &[u8], blocks: &mut [QBlock], w: &mut [u8]) {
    let large = dtype.block().0 == 256;
    #[cfg(target_arch = "x86_64")]
    if avx2 {
        // SAFETY: la CPU tiene AVX2 (comprobado al crear el backend).
        return unsafe {
            if large {
                unpack_row_k_avx2(dtype, row, blocks, w)
            } else {
                unpack_row_32_avx2(dtype, row, w)
            }
        };
    }
    let _ = avx2;
    if large {
        unpack_row_k(dtype, row, blocks, w);
    } else {
        unpack_row_32(dtype, row, w);
    }
}

/// [`dot_row_k`] de [`TILE`] filas a la vez con AVX2: cada trozo de la entrada
/// se lee una vez para todas. Las mismas sumas enteras y el mismo orden en las
/// de coma flotante, así que los mismos bits. `WIDE`: cada escala vale para 32
/// pesos (Q4_K y Q5_K), no para 16.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn dot_tile_k_avx2<const WIDE: bool>(tile: &Tile<'_>, x: &Q8Activations) -> [f64; TILE] {
    use std::arch::x86_64::*;
    let (cols, count, held) = (tile.matrix.cols, tile.count, tile.held);
    assert!(
        cols == 256 * count
            && (1..=TILE).contains(&held)
            && tile.w.len() == TILE * cols
            && tile.blocks.len() == TILE * count
    );
    assert!(x.q.len() == cols && x.d.len() == count && x.bsum.len() == 16 * count);
    // Las filas que faltan repiten la última: su resultado no se usa.
    let rows: [usize; TILE] = std::array::from_fn(|r| r.min(held - 1));
    let fold = tile.blocks.first().is_some_and(|p| p.fold);
    // Del par de escalas (a, b): ocho `a` y ocho `b`.
    let spread = _mm256_broadcastsi128_si256(_mm_set1_epi16(0x0100));
    let spread = _mm256_add_epi8(spread, _mm256_set_m128i(_mm_set1_epi8(2), _mm_setzero_si128()));
    let mut acc = [_mm256_setzero_pd(); 4];
    for b in 0..count {
        let mut sums = [_mm256_setzero_si256(); TILE];
        for s in 0..8 {
            let at = 256 * b + 32 * s;
            // SAFETY: `at + 32 <= cols`, y cada fila ocupa `cols` bytes de `w`.
            let values = _mm256_loadu_si256(x.q.as_ptr().add(at).cast());
            for (r, sum) in rows.into_iter().zip(&mut sums) {
                let weights = _mm256_loadu_si256(tile.w.as_ptr().add(r * cols + at).cast());
                // SAFETY: `r * count + b` está en `blocks` y `sc` tiene 16 valores.
                let pair = tile.blocks.as_ptr().add(r * count + b);
                let pair = (*pair).sc.as_ptr().add(2 * s).cast::<i32>().read_unaligned();
                let scale = _mm256_set1_epi32(pair);
                let scale = if WIDE {
                    scale
                } else {
                    _mm256_shuffle_epi8(scale, spread)
                };
                let pairs = _mm256_maddubs_epi16(weights, values);
                *sum = _mm256_add_epi32(*sum, _mm256_madd_epi16(pairs, scale));
            }
        }
        // SAFETY: `bsum` y `mn` tienen 16 valores de 16 bits por bloque.
        let bsum = _mm256_loadu_si256(x.bsum.as_ptr().add(16 * b).cast());
        let mut mins = [_mm256_setzero_si256(); TILE];
        for (r, min) in rows.into_iter().zip(&mut mins) {
            let mn = _mm256_loadu_si256(tile.blocks[r * count + b].mn.as_ptr().cast());
            *min = _mm256_madd_epi16(mn, bsum);
        }
        let (isum, msum) = (sum_rows(sums), sum_rows(mins));
        let dx = _mm256_set1_pd(x.d[b]);
        // SAFETY: `d` y `m` guardan cuatro `f64` por bloque.
        let d = _mm256_mul_pd(_mm256_loadu_pd(tile.d[b].as_ptr()), dx);
        let value = if fold {
            _mm256_mul_pd(d, _mm256_cvtepi32_pd(_mm_sub_epi32(isum, msum)))
        } else {
            let m = _mm256_mul_pd(_mm256_loadu_pd(tile.m[b].as_ptr()), dx);
            _mm256_sub_pd(
                _mm256_mul_pd(d, _mm256_cvtepi32_pd(isum)),
                _mm256_mul_pd(m, _mm256_cvtepi32_pd(msum)),
            )
        };
        acc[b & 3] = _mm256_add_pd(acc[b & 3], value);
    }
    let total = _mm256_add_pd(_mm256_add_pd(acc[0], acc[1]), _mm256_add_pd(acc[2], acc[3]));
    let mut out = [0.0; TILE];
    // SAFETY: `out` tiene sitio para cuatro `f64`.
    _mm256_storeu_pd(out.as_mut_ptr(), total);
    out
}

/// La suma de los ocho `i32` de cada vector.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn sum_rows(v: [std::arch::x86_64::__m256i; TILE]) -> std::arch::x86_64::__m128i {
    use std::arch::x86_64::*;
    let sums = _mm256_hadd_epi32(_mm256_hadd_epi32(v[0], v[1]), _mm256_hadd_epi32(v[2], v[3]));
    _mm_add_epi32(_mm256_castsi256_si128(sums), _mm256_extracti128_si256::<1>(sums))
}

/// [`dot_row_32`] de [`TILE`] filas a la vez con AVX2: las mismas sumas enteras
/// y las ocho sumas parciales en el mismo orden, así que los mismos bits.
///
/// `|w| <= 128` y `|q| <= 127`: `maddubs` no satura.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn dot_tile_32_avx2(tile: &Tile<'_>, x: &Q8Activations) -> [f64; TILE] {
    use std::arch::x86_64::*;
    let (count, held) = (tile.count, tile.held);
    assert!(x.q.len() == 32 * count && x.d.len() == count && x.bsum.len() == 2 * count);
    assert!((1..=TILE).contains(&held) && tile.d.len() == count && tile.m.len() == count);
    // Las filas que faltan repiten la última: su resultado no se usa.
    let rows: [(&[u8], usize); TILE] = std::array::from_fn(|r| tile.weights(r.min(held - 1)));
    for (w, stride) in rows {
        assert!(count == 0 || w.len() >= stride * (count - 1) + 32);
    }
    let ones = _mm256_set1_epi16(1);
    let mut acc = [[0.0f64; 8]; TILE];
    let mut mins = _mm256_setzero_pd();
    /// Bloques por tanda: sus escalas caben en la pila.
    const RUN: usize = 64;
    for begin in (0..count).step_by(RUN) {
        let run = RUN.min(count - begin);
        let mut scales = [[0.0f64; TILE]; RUN];
        for (b, scale) in (begin..begin + run).zip(&mut scales) {
            let dx = _mm256_set1_pd(x.d[b]);
            // SAFETY: `scale`, `d` y `m` tienen cuatro `f64`.
            let d = _mm256_mul_pd(_mm256_loadu_pd(tile.d[b].as_ptr()), dx);
            _mm256_storeu_pd(scale.as_mut_ptr(), d);
            let bsum = (x.bsum[2 * b] as i32 + x.bsum[2 * b + 1] as i32) as f64;
            let m = _mm256_mul_pd(_mm256_loadu_pd(tile.m[b].as_ptr()), dx);
            mins = _mm256_add_pd(mins, _mm256_mul_pd(m, _mm256_set1_pd(bsum)));
        }
        for (r, ((w, stride), lanes)) in rows.iter().zip(&mut acc).enumerate() {
            // SAFETY: cada mitad de `lanes` tiene cuatro `f64`.
            let mut low = _mm256_loadu_pd(lanes.as_ptr());
            let mut high = _mm256_loadu_pd(lanes.as_ptr().add(4));
            for (b, scale) in (begin..begin + run).zip(&scales) {
                // SAFETY: `q` y `w` llegan hasta el final del último bloque.
                let values = _mm256_loadu_si256(x.q.as_ptr().add(32 * b).cast());
                let weights = _mm256_loadu_si256(w.as_ptr().add(stride * b).cast());
                let (size, signed) = (_mm256_abs_epi8(weights), _mm256_sign_epi8(values, weights));
                let sums = _mm256_madd_epi16(_mm256_maddubs_epi16(size, signed), ones);
                let scale = _mm256_broadcast_sd(&scale[r]);
                let first = _mm256_cvtepi32_pd(_mm256_castsi256_si128(sums));
                let second = _mm256_cvtepi32_pd(_mm256_extracti128_si256::<1>(sums));
                low = _mm256_add_pd(low, _mm256_mul_pd(scale, first));
                high = _mm256_add_pd(high, _mm256_mul_pd(scale, second));
            }
            _mm256_storeu_pd(lanes.as_mut_ptr(), low);
            _mm256_storeu_pd(lanes.as_mut_ptr().add(4), high);
        }
    }
    let mut out = [0.0f64; TILE];
    // SAFETY: `out` tiene sitio para cuatro `f64`.
    _mm256_storeu_pd(out.as_mut_ptr(), mins);
    for (slot, lanes) in out.iter_mut().zip(&acc) {
        *slot += sum8(lanes);
    }
    out
}

/// [`k_scales`] de Q4_K y Q5_K: las ocho escalas y los ocho mínimos de 6 bits
/// se separan con máscaras de 32 bits, y cada uno vale para 32 pesos.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,f16c")]
unsafe fn k4_scales_avx2(data: &[u8], p: &mut QBlock) {
    use std::arch::x86_64::*;
    let (a, b, c) = (read_u32(data, 4), read_u32(data, 8), read_u32(data, 12));
    let high = |v: u32| ((v >> 6) & 0x0303_0303) << 4;
    let words = [
        a & 0x3f3f_3f3f,
        (c & 0x0f0f_0f0f) | high(a),
        b & 0x3f3f_3f3f,
        ((c >> 4) & 0x0f0f_0f0f) | high(b),
    ];
    // Cada byte `k` de la mitad elegida, dos veces y en 16 bits.
    let twice = _mm256_setr_epi8(
        0, -1, 0, -1, 1, -1, 1, -1, 2, -1, 2, -1, 3, -1, 3, -1, 4, -1, 4, -1, 5, -1, 5, -1, 6, -1, 6, -1, 7, -1, 7, -1,
    );
    // SAFETY: `words` ocupa 16 bytes y `sc` y `mn`, 32 cada uno.
    let words = _mm256_broadcastsi128_si256(_mm_loadu_si128(words.as_ptr().cast()));
    _mm256_storeu_si256(p.sc.as_mut_ptr().cast(), _mm256_shuffle_epi8(words, twice));
    let minimums = _mm256_shuffle_epi8(_mm256_srli_si256::<8>(words), twice);
    _mm256_storeu_si256(p.mn.as_mut_ptr().cast(), minimums);
    (p.d, p.m) = (half_f16c(data, 0), half_f16c(data, 2));
    p.fold = false;
}

/// [`k_scales`] de Q6_K.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,f16c")]
unsafe fn k6_scales_avx2(data: &[u8], p: &mut QBlock) {
    use std::arch::x86_64::*;
    let scales = &data[192..208];
    // SAFETY: `scales` tiene 16 bytes y `sc` y `mn`, 32 cada uno.
    let scales = _mm256_cvtepi8_epi16(_mm_loadu_si128(scales.as_ptr().cast()));
    _mm256_storeu_si256(p.sc.as_mut_ptr().cast(), scales);
    _mm256_storeu_si256(p.mn.as_mut_ptr().cast(), _mm256_slli_epi16::<5>(scales));
    p.d = half_f16c(data, 208);
    (p.m, p.fold) = (p.d, true);
}

/// [`half_at`] con la instrucción de F16C: la tabla no cabe en la caché L1.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,f16c")]
unsafe fn half_f16c(data: &[u8], at: usize) -> f32 {
    use std::arch::x86_64::*;
    _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(read_u16(data, at) as i32)))
}

/// [`unpack_row_k`] con los formatos más usados escritos para vectorizarse.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,f16c")]
unsafe fn unpack_row_k_avx2(dtype: MatrixDtype, row: &[u8], blocks: &mut [QBlock], w: &mut [u8]) {
    let bytes = dtype.block().1;
    let rows = row
        .chunks_exact(bytes)
        .zip(blocks.iter_mut())
        .zip(w.chunks_exact_mut(256));
    match dtype {
        MatrixDtype::Q4_K => {
            for ((data, block), out) in rows {
                k4_scales_avx2(data, block);
                for (packed, out) in data[16..].chunks_exact(32).zip(out.chunks_exact_mut(64)) {
                    let (low, high) = out.split_at_mut(32);
                    for ((l, h), &byte) in low.iter_mut().zip(high).zip(packed) {
                        *l = byte & 0x0f;
                        *h = byte >> 4;
                    }
                }
            }
        }
        MatrixDtype::Q6_K => {
            use std::arch::x86_64::*;
            let (nibble, two) = (_mm256_set1_epi8(0x0f), _mm256_set1_epi8(0x30));
            for ((data, block), out) in rows {
                k6_scales_avx2(data, block);
                for (half, out) in out.chunks_exact_mut(128).enumerate() {
                    // SAFETY: el bloque tiene 128 bytes de nibbles y 64 de bits
                    // altos, y `out`, 128 bytes: 64 y 32 por mitad, y 4 x 32.
                    let low = _mm256_loadu_si256(data.as_ptr().add(64 * half).cast());
                    let next = _mm256_loadu_si256(data.as_ptr().add(64 * half + 32).cast());
                    let high = _mm256_loadu_si256(data.as_ptr().add(128 + 32 * half).cast());
                    let values = [
                        (low, _mm256_slli_epi16::<4>(high)),
                        (next, _mm256_slli_epi16::<2>(high)),
                        (_mm256_srli_epi16::<4>(low), high),
                        (_mm256_srli_epi16::<4>(next), _mm256_srli_epi16::<2>(high)),
                    ];
                    for (k, (nibbles, bits)) in values.into_iter().enumerate() {
                        let value = _mm256_or_si256(_mm256_and_si256(nibbles, nibble), _mm256_and_si256(bits, two));
                        _mm256_storeu_si256(out.as_mut_ptr().add(32 * k).cast(), value);
                    }
                }
            }
        }
        MatrixDtype::Q5_K => {
            for ((data, block), out) in rows {
                k4_scales_avx2(data, block);
                let (high, packed) = data[16..].split_at(32);
                for (n, (packed, out)) in packed.chunks_exact(32).zip(out.chunks_exact_mut(64)).enumerate() {
                    let (first, second) = out.split_at_mut(32);
                    for (((a, b), &byte), &bits) in first.iter_mut().zip(second).zip(packed).zip(high) {
                        let bits = bits >> (2 * n);
                        *a = (byte & 0x0f) | ((bits & 1) << 4);
                        *b = (byte >> 4) | ((bits & 2) << 3);
                    }
                }
            }
        }
        _ => unpack_row_k(dtype, row, blocks, w),
    }
}

/// El producto de la fila `r` por `x`, con bloques de 32.
fn dot_row_32(tile: &Tile<'_>, r: usize, x: &Q8Activations) -> f64 {
    let (w, stride) = tile.weights(r);
    let mut acc = [0.0f64; 8];
    let mut mins = 0.0f64;
    let vectors = w.chunks(stride).zip(x.q.chunks_exact(32)).zip(x.bsum.chunks_exact(2));
    for (b, ((w, q), bsum)) in vectors.enumerate() {
        let dwx = tile.d[b][r] * x.d[b];
        for ((slot, w), q) in acc.iter_mut().zip(w.chunks_exact(4)).zip(q.chunks_exact(4)) {
            let sum: i32 = w.iter().zip(q).map(|(&w, &q)| (w as i8 as i32) * (q as i32)).sum();
            *slot += dwx * sum as f64;
        }
        mins += (tile.m[b][r] * x.d[b]) * (bsum[0] as i32 + bsum[1] as i32) as f64;
    }
    mins + sum8(&acc)
}

/// El producto de la fila `r` por `x`, con bloques de 256.
fn dot_row_k(tile: &Tile<'_>, r: usize, x: &Q8Activations) -> f64 {
    let w = tile.weights(r).0;
    let blocks = &tile.blocks[r * tile.count..(r + 1) * tile.count];
    let mut acc = [0.0f64; 4];
    for (b, p) in blocks.iter().enumerate() {
        let (mut isum, mut msum) = (0i32, 0i32);
        for s in 0..16 {
            let at = 256 * b + 16 * s;
            let sum: i32 = (at..at + 16).map(|k| w[k] as i32 * x.q[k] as i32).sum();
            isum += p.sc[s] as i32 * sum;
            msum += p.mn[s] as i32 * x.bsum[16 * b + s] as i32;
        }
        let (d, m) = (tile.d[b][r] * x.d[b], tile.m[b][r] * x.d[b]);
        acc[b & 3] += if p.fold {
            d * (isum - msum) as f64
        } else {
            d * isum as f64 - m * msum as f64
        };
    }
    (acc[0] + acc[1]) + (acc[2] + acc[3])
}

// ------------------------------------------------------------ elemento a elemento

/// Softmax: `exp(s - max)` normalizado con la suma compensada.
pub fn softmax(scores: &[f64]) -> Vec<f64> {
    let peak = py_max(scores);
    let exps: Vec<f64> = scores.iter().map(|s| (s - peak).exp()).collect();
    let total = py_sum(exps.iter().copied());
    exps.into_iter().map(|v| v / total).collect()
}

fn inverse_rms(x: &[f64], eps: f64) -> f64 {
    1.0 / (py_sum(x.iter().map(|v| v * v)) / x.len() as f64 + eps).sqrt()
}

/// `ref_rms_norm`: `x / rms(x) * weight`.
pub fn rms_norm(x: &[f64], weight: &[f64], eps: f64) -> Vec<f64> {
    let inverse = inverse_rms(x, eps);
    x.iter().zip(weight).map(|(v, w)| v * inverse * w).collect()
}

/// `ref_head_rms_norm`: [`rms_norm`] de cada tramo de `head_dim` valores.
pub fn head_rms_norm(x: &[f64], weight: &[f64], eps: f64, head_dim: usize) -> Vec<f64> {
    let mut out = Vec::with_capacity(x.len());
    for chunk in x.chunks(head_dim) {
        let inverse = inverse_rms(chunk, eps);
        out.extend(chunk.iter().zip(weight).map(|(v, w)| v * inverse * w));
    }
    out
}

/// `ref_silu_value`.
pub fn silu_value(value: f64) -> f64 {
    if value > -700.0 {
        value / (1.0 + (-value).exp())
    } else {
        0.0
    }
}

/// `ref_silu`.
pub fn silu(x: &[f64]) -> Vec<f64> {
    x.iter().map(|&v| silu_value(v)).collect()
}

/// `ref_swiglu`: `silu(a) * b`.
pub fn swiglu(a: &[f64], b: &[f64]) -> Vec<f64> {
    a.iter().zip(b).map(|(&x, y)| silu_value(x) * y).collect()
}

/// `ref_add`.
pub fn add(a: &[f64], b: &[f64]) -> Vec<f64> {
    a.iter().zip(b).map(|(x, y)| x + y).collect()
}

/// `ref_mul`.
pub fn mul(a: &[f64], b: &[f64]) -> Vec<f64> {
    a.iter().zip(b).map(|(x, y)| x * y).collect()
}

/// `ref_scale`.
pub fn scale(x: &[f64], factor: f64) -> Vec<f64> {
    x.iter().map(|v| v * factor).collect()
}

/// `ref_rope`: giro de los pares `(i, i + half)` (`neox`) o `(2i, 2i + 1)`
/// (`interleaved`) de cada cabeza por los ángulos de `cos`/`sin`.
pub fn rope(x: &[f64], cos: &[f64], sin: &[f64], head_dim: usize, half: usize, interleaved: bool) -> Vec<f64> {
    let mut out = x.to_vec();
    for start in (0..out.len()).step_by(head_dim.max(1)) {
        for i in 0..half.min(cos.len()).min(sin.len()) {
            let (first, second) = if interleaved {
                (start + 2 * i, start + 2 * i + 1)
            } else {
                (start + i, start + i + half)
            };
            let (a, b) = (out[first], out[second]);
            out[first] = a * cos[i] - b * sin[i];
            out[second] = b * cos[i] + a * sin[i];
        }
    }
    out
}

/// `ref_argmax`: el primer índice del mayor valor.
pub fn argmax(x: &[f64]) -> usize {
    let mut best = 0;
    for i in 1..x.len() {
        if x[i] > x[best] {
            best = i;
        }
    }
    best
}

#[cfg(test)]
mod tests {
    use super::*;

    fn lcg(seed: &mut u64) -> f64 {
        *seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        ((*seed >> 11) as f64 / (1u64 << 53) as f64) * 2.0 - 1.0
    }

    #[test]
    fn products_do_not_depend_on_threads() {
        let mut seed = 7;
        let (rows, cols) = (37, 64);
        let values: Vec<f64> = (0..rows * cols).map(|_| lcg(&mut seed)).collect();
        let x: Vec<f64> = (0..cols).map(|_| lcg(&mut seed)).collect();
        let matrix = Matrix::from_f64(rows, cols, &values).unwrap();
        let one = Accel::with_options(
            "native",
            AccelOptions {
                threads: Some(1),
                fast: Some(false),
                ..AccelOptions::default()
            },
        )
        .unwrap();
        let many = Accel::with_options(
            "native",
            AccelOptions {
                threads: Some(4),
                chunk_macs: Some(64),
                fast: Some(false),
                ..AccelOptions::default()
            },
        )
        .unwrap();
        let a = one.matvec(&matrix, &x, None).unwrap();
        let b = many.matvec(&matrix, &x, None).unwrap();
        assert_eq!(a, b);
        let batch = many.matmul(&matrix, &[&x, &x], None).unwrap();
        assert_eq!(batch[1], a);
        for (r, value) in a.iter().enumerate() {
            let row = &values[r * cols..(r + 1) * cols];
            let mut acc = [0.0; 8];
            for j in 0..cols {
                acc[j & 7] += row[j] * x[j];
            }
            assert_eq!(*value, sum8(&acc));
        }
        let reference = Accel::reference().matvec(&matrix, &x, None).unwrap();
        for (r, value) in reference.iter().enumerate() {
            let row = &values[r * cols..(r + 1) * cols];
            assert_eq!(*value, py_sum(row.iter().zip(&x).map(|(a, b)| a * b)));
        }
    }

    #[test]
    fn attention_matches_the_batch() {
        let mut seed = 3;
        let (heads, kv_heads, head_dim, positions) = (4, 2, 8, 5);
        let keys: Vec<Vec<f64>> = (0..kv_heads)
            .map(|_| (0..positions * head_dim).map(|_| lcg(&mut seed)).collect())
            .collect();
        let values: Vec<Vec<f64>> = (0..kv_heads)
            .map(|_| (0..positions * head_dim).map(|_| lcg(&mut seed)).collect())
            .collect();
        let q: Vec<f64> = (0..heads * head_dim).map(|_| lcg(&mut seed)).collect();
        for accel in [Accel::native().unwrap(), Accel::reference()] {
            let one = accel
                .attend(&q, &keys, &values, heads, kv_heads, head_dim, 1, 0.3, Some(5.0))
                .unwrap();
            let batch = accel
                .attend_batch(
                    &[&q],
                    &keys,
                    &values,
                    heads,
                    kv_heads,
                    head_dim,
                    &[1],
                    &[positions],
                    0.3,
                    Some(5.0),
                )
                .unwrap();
            assert_eq!(batch[0], one);
        }
    }

    #[test]
    fn fast_products_do_not_depend_on_simd() {
        let mut seed = 11;
        // 9 filas: un grupo incompleto. 2304: más de una tanda de bloques de 32.
        let (rows, cols) = (9, 2304);
        let levels = [Simd::Avx2, Simd::Avx512];
        let levels: Vec<&str> = levels
            .iter()
            .filter(|&&l| l <= Simd::best())
            .map(|l| l.name())
            .collect();
        let backend = |simd: &str| {
            let options = AccelOptions {
                threads: Some(2),
                simd: Some(simd.into()),
                fast: Some(true),
                ..AccelOptions::default()
            };
            Accel::with_options("native", options).unwrap()
        };
        // Dónde está cada escala `f16` del bloque: los demás bytes son libres.
        for (dtype, scales) in [
            ("Q8_0", &[0][..]),
            ("Q4_0", &[0]),
            ("Q4_1", &[0, 2]),
            ("Q5_0", &[0]),
            ("Q5_1", &[0, 2]),
            ("Q2_K", &[80, 82]),
            ("Q3_K", &[108]),
            ("Q4_K", &[0, 2]),
            ("Q5_K", &[0, 2]),
            ("Q6_K", &[208]),
        ] {
            let (size, bytes) = MatrixDtype::from_name(dtype).unwrap().block();
            for extreme in [false, true] {
                let mut data: Vec<u8> = (0..rows * cols / size * bytes)
                    .map(|_| match extreme {
                        // Los valores mayores, por si alguna suma satura.
                        true if dtype == "Q8_0" => 0x80,
                        true => 0xff,
                        false => (lcg(&mut seed) * 128.0) as i32 as u8,
                    })
                    .collect();
                for block in data.chunks_exact_mut(bytes) {
                    for &at in scales {
                        block[at..at + 2].copy_from_slice(&0x1555u16.to_le_bytes());
                    }
                }
                let matrix = Matrix::from_bytes(rows, cols, dtype, data).unwrap();
                let x: Vec<f64> = (0..cols).map(|_| if extreme { -1.0 } else { lcg(&mut seed) }).collect();
                let plain = backend("none").matmul(&matrix, &[&x, &x], None).unwrap();
                assert!(plain[0].iter().all(|v| v.is_finite()), "{dtype}");
                for level in levels.iter().copied().chain(["auto"]) {
                    let got = backend(level).matmul(&matrix, &[&x, &x], None).unwrap();
                    assert_eq!(plain, got, "{dtype} {level} extreme={extreme}");
                }
            }
        }
    }

    #[test]
    fn exact_products_do_not_depend_on_avx2() {
        let mut seed = 17;
        let (rows, cols) = (7, 768);
        for kind in MatrixDtype::ALL {
            let dtype = kind.name();
            // Bytes al azar; los `NaN` e infinitos de las escalas, fuera.
            let mut data: Vec<u8> = (0..rows * kind.row_bytes(cols).unwrap())
                .map(|_| (lcg(&mut seed) * 128.0) as i32 as u8)
                .collect();
            let (_, bytes) = kind.block();
            for block in data.chunks_exact_mut(bytes) {
                match kind {
                    MatrixDtype::F32 | MatrixDtype::F64 | MatrixDtype::BF16 => block[bytes - 1] &= 0xbf,
                    _ => {
                        for at in [0, 2, 80, 82, 108, 208] {
                            if at + 2 <= bytes {
                                block[at + 1] &= 0xbf;
                            }
                        }
                    }
                }
            }
            let matrix = Matrix::from_bytes(rows, cols, dtype, data).unwrap();
            let x: Vec<f64> = (0..cols).map(|_| lcg(&mut seed)).collect();
            let run = |simd: &str| {
                let options = AccelOptions {
                    threads: Some(2),
                    simd: Some(simd.into()),
                    fast: Some(false),
                    ..AccelOptions::default()
                };
                let accel = Accel::with_options("native", options).unwrap();
                accel.matmul(&matrix, &[&x, &x], None).unwrap()
            };
            let plain = run("none");
            assert_eq!(plain, run("auto"), "{dtype}");
            let (mut slow, mut quick) = (vec![0.0; cols], vec![0.0; cols]);
            for r in 0..rows {
                let row = matrix.row_data(r);
                decode(false, kind, row, &mut slow, &mut DecodeScratch::default());
                decode(avx2_available(), kind, row, &mut quick, &mut DecodeScratch::default());
                for (a, b) in slow.iter().zip(&quick) {
                    assert_eq!(a.to_bits(), b.to_bits(), "{dtype}");
                }
            }
        }
    }

    #[test]
    fn half_precision_attention_is_close_and_repeatable() {
        let mut seed = 5;
        // Una cabeza de 20: 16 sumas parciales y una cola. Con 9 posiciones, dos
        // grupos de cuatro claves y otra suelta.
        let (heads, kv_heads, positions) = (4, 2, 11);
        for head_dim in [20, 32] {
            let mut rows = || -> Vec<Vec<f64>> {
                (0..kv_heads)
                    .map(|_| (0..positions * head_dim).map(|_| lcg(&mut seed)).collect())
                    .collect()
            };
            let (keys, values) = (rows(), rows());
            let half = |rows: &[Vec<f64>]| -> Vec<Vec<Half>> {
                rows.iter()
                    .map(|r| r.iter().map(|&v| Half::from_f64(v)).collect())
                    .collect()
            };
            let (keys16, values16) = (half(&keys), half(&values));
            let q: Vec<f64> = (0..heads * head_dim).map(|_| lcg(&mut seed)).collect();
            for cap in [None, Some(2.0)] {
                let exact = Accel::native()
                    .unwrap()
                    .attend(&q, &keys, &values, heads, kv_heads, head_dim, 2, 0.4, cap)
                    .unwrap();
                let run = |threads: usize, simd: &str| {
                    let options = AccelOptions {
                        threads: Some(threads),
                        chunk_macs: Some(1),
                        simd: Some(simd.into()),
                        fast: Some(true),
                    };
                    let accel = Accel::with_options("native", options).unwrap();
                    accel
                        .attend_rows(&q, &keys16, &values16, heads, kv_heads, head_dim, 2, 0.4, cap)
                        .unwrap()
                };
                let got = run(1, "none");
                assert_eq!(got, run(4, "auto"));
                for (a, b) in exact.iter().zip(&got) {
                    assert!((a - b).abs() < 1e-3, "{a} {b}");
                }
            }
        }
    }

    #[test]
    fn half_values_saturate_and_convert_like_the_cpu() {
        assert_eq!(Half::from_f64(1e9).get(), 65504.0);
        assert_eq!(Half::from_f64(-1e9).get(), -65504.0);
        assert!(Half::from_f64(f64::NAN).get().is_nan());
        // Todos los `f16` finitos: la tabla y F16C dan los mismos bits.
        let finite: Vec<Half> = (0..=u16::MAX).filter(|v| v & 0x7c00 != 0x7c00).map(Half).collect();
        for values in finite.chunks(16) {
            let ones = vec![1.0f32; values.len()];
            let (mut plain, mut best) = (vec![0.0f32; values.len()], vec![0.0f32; values.len()]);
            mix_half(false, &mut plain, &[1.0], values);
            mix_half(avx2_available(), &mut best, &[1.0], values);
            assert_eq!(plain, best);
            assert_eq!(
                dot_half(false, &ones, values),
                dot_half(avx2_available(), &ones, values)
            );
        }
    }

    #[test]
    fn half_values_round_like_the_exact_conversion() {
        let mut values = vec![0.0, f64::INFINITY, f64::NAN, 5e-324, 65519.999, 65520.0, 1e300];
        // Alrededor de cada `f16`, su vecino y el punto medio entre los dos.
        for bits in (0..0x7bffu16).step_by(7).chain(1020..1030) {
            let (a, b) = (Half(bits).get() as f64, Half(bits + 1).get() as f64);
            for v in [a, (a + b) / 2.0] {
                let near = |step: i64| f64::from_bits((v.to_bits() as i64 + step).max(0) as u64);
                values.extend([near(-1), v, near(1)]);
            }
        }
        values.extend(values.clone().iter().map(|v| -v));
        let expected: Vec<Half> = values
            .iter()
            .map(|&v| Half(weights::f64_to_f16_bits(v).unwrap_or(if v < 0.0 { 0xfbff } else { 0x7bff })))
            .collect();
        for avx2 in [false, avx2_available()] {
            let mut got = Vec::new();
            Half::append(avx2, &mut got, &values);
            for ((v, a), b) in values.iter().zip(&expected).zip(&got) {
                assert_eq!(a, b, "{v:e} avx2={avx2}");
            }
        }
    }

    #[test]
    fn inputs_become_the_same_bytes_with_avx2() {
        let mut seed = 13;
        let mut x: Vec<f64> = (0..1024).map(|_| 3.0 * lcg(&mut seed)).collect();
        x[256..288].fill(0.0);
        x[300] = f64::NAN;
        x[330] = f64::NEG_INFINITY;
        x[400] = -127.0;
        x[401] = 0.5;
        for block in [32, 256] {
            let plain = Q8Activations::new(false, &x, block);
            let best = Q8Activations::new(avx2_available(), &x, block);
            assert_eq!((&plain.q, &plain.bsum), (&best.q, &best.bsum));
            assert!(plain.d.iter().zip(&best.d).all(|(a, b)| a.to_bits() == b.to_bits()));
        }
    }

    #[test]
    fn jobs_from_many_threads_share_the_pool() {
        let options = AccelOptions {
            threads: Some(4),
            ..AccelOptions::default()
        };
        let accel = Accel::with_options("native", options).unwrap();
        std::thread::scope(|scope| {
            for _ in 0..3 {
                scope.spawn(|| {
                    for round in 0..2000usize {
                        let mut items = vec![0usize; 1 + round % 9];
                        accel.for_each(&mut items, |i, item| *item = i + round);
                        assert!(items.iter().enumerate().all(|(i, &v)| v == i + round));
                        if round % 500 == 0 {
                            // Que los hilos lleguen a dormirse.
                            std::thread::sleep(Duration::from_millis(1));
                        }
                    }
                });
            }
        });
    }

    #[test]
    fn a_panic_in_any_thread_is_not_lost() {
        let options = AccelOptions {
            threads: Some(4),
            ..AccelOptions::default()
        };
        let accel = Accel::with_options("native", options).unwrap();
        let mut items = vec![0usize; 100];
        accel.for_each(&mut items, |i, item| *item = i + 1);
        assert!(items.iter().enumerate().all(|(i, &v)| v == i + 1));
        for bad in [0, 50, 99] {
            let run = std::panic::AssertUnwindSafe(|| {
                accel.for_each(&mut items, |i, _| {
                    std::thread::sleep(std::time::Duration::from_micros(50));
                    assert!(i != bad);
                })
            });
            assert!(std::panic::catch_unwind(run).is_err());
        }
    }
}
