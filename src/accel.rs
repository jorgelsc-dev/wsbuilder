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
//!   que las versiones SIMD (las mismas operaciones en el mismo orden) dan los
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
//! dobles con cualquier número de hilos y nivel SIMD: las sumas dentro de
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

mod half;
mod int8;
#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
mod narrow;
#[cfg(target_arch = "x86_64")]
mod panel;

pub(crate) use half::Half;
use int8::{Q8Activations, Row};

/// Filas que se decodifican y multiplican juntas en el núcleo exacto.
const TILE: usize = 4;

/// Nombres de backend que acepta [`create_backend`].
pub const ACCEL_BACKENDS: &[&str] = &["auto", "native", "process", "reference"];
/// Variable de entorno con el backend por defecto.
pub const ENV_ACCEL: &str = "WSBUILDER_ACCEL";
/// Variable de entorno con el nivel SIMD (uno de [`SIMD_LEVELS`]).
pub const ENV_SIMD: &str = "WSBUILDER_ACCEL_SIMD";
/// Variable de entorno del modo rápido (`1`/`true`/`yes`/`on`).
pub const ENV_FAST: &str = "WSBUILDER_ACCEL_FAST";
/// Niveles SIMD: todos dan los mismos dobles; `auto` elige el mejor de la CPU.
/// En x86-64, `avx512` (con VNNI), `avx2` y `sse4`; en ARM de 64 bits, `dotprod`
/// y `neon`. `avx512` y `dotprod` solo cambian el modo rápido.
pub const SIMD_LEVELS: &[&str] = &["auto", "avx512", "avx2", "sse4", "dotprod", "neon", "none"];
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

/// El `f32` de un `f16`, sin tablas ni saltos: se vectoriza. Ninguna cuenta pasa
/// por un `f32` subnormal, que en muchas CPU cuesta más de cien ciclos.
#[inline(always)]
fn half_to_f32(bits: u16) -> f32 {
    /// Los bits de 2^-14, el menor `f16` normal.
    const NORMAL: u32 = 0x3880_0000;
    let size = (bits & 0x7fff) as u32;
    let normal = (size << 13) + ((127 - 15) << 23);
    // Un subnormal es `size * 2^-24`.
    let small = f32::from_bits(NORMAL + (size << 13)) - f32::from_bits(NORMAL);
    let value = if size < 0x400 { small.to_bits() } else { normal };
    // Infinitos y `NaN`.
    let value = if size >= 0x7c00 { value | 0x7f80_0000 } else { value };
    f32::from_bits(value | ((bits & 0x8000) as u32) << 16)
}

#[inline(always)]
fn read_u16(bytes: &[u8], at: usize) -> u16 {
    u16::from_le_bytes([bytes[at], bytes[at + 1]])
}

/// Búferes de [`decode`].
#[derive(Default)]
struct DecodeScratch {
    values: Vec<f32>,
    w: Vec<u8>,
    blocks: Vec<int8::QBlock>,
}

/// [`decode_row`] con las instrucciones de la CPU: los mismos valores.
fn decode(simd: Simd, dtype: MatrixDtype, row: &[u8], out: &mut [f64], scratch: &mut DecodeScratch) {
    let plain = matches!(dtype, MatrixDtype::F32 | MatrixDtype::F64 | MatrixDtype::BF16);
    if simd == Simd::None || plain {
        return decode_row(dtype, row, out.len(), out, &mut scratch.values);
    }
    #[cfg(target_arch = "x86_64")]
    if simd >= Simd::Avx2 {
        // SAFETY: la CPU tiene AVX2 (comprobado al crear el backend).
        return unsafe { decode_wide_avx2(simd, dtype, row, out, scratch) };
    }
    decode_wide(simd, dtype, row, out, scratch)
}

/// [`decode_wide`] compilado con AVX2.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn decode_wide_avx2(simd: Simd, dtype: MatrixDtype, row: &[u8], out: &mut [f64], scratch: &mut DecodeScratch) {
    decode_wide(simd, dtype, row, out, scratch)
}

/// Las cuentas de [`weights::dequantize`] en `f64`, redondeadas a `f32`, sobre
/// los pesos que desempaqueta el modo rápido: el compilador las vectoriza.
#[inline(always)]
fn decode_wide(simd: Simd, dtype: MatrixDtype, row: &[u8], out: &mut [f64], scratch: &mut DecodeScratch) {
    /// `(w - zero) * factor`, y `+ offset` si lo hay, de unos pesos: de 16 en 16,
    /// para que el compilador no tenga que preguntarse cuántos son.
    #[inline(always)]
    fn affine(w: &[u8], signed: bool, zero: i32, factor: f64, offset: Option<f64>, out: &mut [f64]) {
        for (w, out) in w.chunks_exact(16).zip(out.chunks_exact_mut(16)) {
            let (Ok(w), Ok(out)) = (<&[u8; 16]>::try_from(w), <&mut [f64; 16]>::try_from(out)) else {
                continue;
            };
            let mut value = [0.0f64; 16];
            for (value, &w) in value.iter_mut().zip(w) {
                let w = if signed { w as i8 as i32 } else { w as i32 - zero };
                *value = w as f64 * factor;
            }
            if let Some(offset) = offset {
                value.iter_mut().for_each(|value| *value += offset);
            }
            for (out, value) in out.iter_mut().zip(value) {
                *out = value as f32 as f64;
            }
        }
    }
    let (size, bytes) = dtype.block();
    assert!(out.len() % size == 0 && row.len() == out.len() / size * bytes);
    if dtype == MatrixDtype::F16 {
        for (slot, half) in out.iter_mut().zip(row.chunks_exact(2)) {
            *slot = half_to_f32(u16::from_le_bytes([half[0], half[1]])) as f64;
        }
        return;
    }
    let half = |data: &[u8], at: usize| half_to_f32(read_u16(data, at)) as f64;
    if dtype == MatrixDtype::Q8_0 {
        for (data, out) in row.chunks_exact(bytes).zip(out.chunks_exact_mut(size)) {
            int8::prefetch(data);
            affine(&data[2..], true, 0, half(data, 0), None, out);
        }
        return;
    }
    scratch.w.resize(out.len(), 0);
    if size == 32 {
        int8::unpack_small(simd, dtype, row, &mut scratch.w);
        let minimum = matches!(dtype, MatrixDtype::Q4_1 | MatrixDtype::Q5_1);
        let blocks = row.chunks_exact(bytes).zip(scratch.w.chunks_exact(size));
        for ((data, w), out) in blocks.zip(out.chunks_exact_mut(size)) {
            int8::prefetch(data);
            let offset = minimum.then(|| half(data, 2));
            affine(w, !minimum, 0, half(data, 0), offset, out);
        }
        return;
    }
    scratch.blocks.resize(out.len() / size, int8::QBlock::default());
    int8::unpack_k(simd, dtype, row, &mut scratch.blocks, &mut scratch.w);
    let zero = match dtype {
        MatrixDtype::Q6_K => 32,
        MatrixDtype::Q3_K => 4,
        _ => 0,
    };
    let blocks = scratch.blocks.iter().zip(scratch.w.chunks_exact(size));
    for ((p, w), out) in blocks.zip(out.chunks_exact_mut(size)) {
        let (d, m) = (half_to_f32(p.d) as f64, half_to_f32(p.m) as f64);
        for (s, (w, out)) in w.chunks_exact(16).zip(out.chunks_exact_mut(16)).enumerate() {
            let offset = (!p.fold).then(|| -(m * p.mn[s] as f64));
            affine(w, false, zero, d * p.sc[s] as f64, offset, out);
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
            for (value, chunk) in out.iter_mut().zip(row.chunks_exact(2)) {
                *value = weights::f16_to_f32(u16::from_le_bytes([chunk[0], chunk[1]])) as f64;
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

/// Instrucciones que usan los núcleos. Dentro de cada arquitectura, de menos a más.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) enum Simd {
    None,
    /// ARM de 64 bits: todas lo tienen.
    Neon,
    /// NEON con productos escalares de int8 (ARMv8.2 en adelante).
    Dotprod,
    /// x86-64 con SSSE3 y SSE4.1 (128 bits).
    Sse4,
    Avx2,
    /// AVX-512 F, BW, VL y VNNI.
    Avx512,
}

impl Simd {
    const ALL: [Simd; 6] = [
        Simd::None,
        Simd::Neon,
        Simd::Dotprod,
        Simd::Sse4,
        Simd::Avx2,
        Simd::Avx512,
    ];

    /// `true` si esta CPU tiene el nivel.
    fn available(self) -> bool {
        match self {
            Simd::None => true,
            #[cfg(target_arch = "x86_64")]
            Simd::Sse4 => std::arch::is_x86_feature_detected!("ssse3") && std::arch::is_x86_feature_detected!("sse4.1"),
            #[cfg(target_arch = "x86_64")]
            Simd::Avx2 => std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("f16c"),
            #[cfg(target_arch = "x86_64")]
            Simd::Avx512 => Simd::Avx2.available() && panel::avx512_detected(),
            #[cfg(target_arch = "aarch64")]
            Simd::Neon => true,
            #[cfg(target_arch = "aarch64")]
            Simd::Dotprod => std::arch::is_aarch64_feature_detected!("dotprod"),
            #[allow(unreachable_patterns)]
            _ => false,
        }
    }

    /// El mejor nivel de esta CPU.
    fn best() -> Simd {
        static BEST: OnceLock<Simd> = OnceLock::new();
        *BEST.get_or_init(|| {
            let levels = Simd::ALL.into_iter().rev();
            levels.into_iter().find(|level| level.available()).unwrap_or(Simd::None)
        })
    }

    /// El nivel que usan las cuentas en coma flotante.
    fn floats(self) -> Simd {
        match self {
            Simd::Avx512 => Simd::Avx2,
            Simd::Dotprod => Simd::Neon,
            _ => self,
        }
    }

    fn name(self) -> &'static str {
        match self {
            Simd::None => "none",
            Simd::Neon => "neon",
            Simd::Dotprod => "dotprod",
            Simd::Sse4 => "sse4",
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
    simd: Simd,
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
        if self.simd >= Simd::Avx2 && self.kernel == Kernel::Native && cols > 0 {
            // SAFETY: la CPU tiene AVX2 (comprobado al crear el backend).
            return unsafe {
                if self.q4_0 {
                    dot_rows_avx2::<true>(w, x)
                } else {
                    dot_rows_avx2::<false>(w, x)
                }
            };
        }
        #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
        if self.simd != Simd::None && self.kernel == Kernel::Native && cols > 0 {
            return narrow::dot_rows(self.q4_0, w, x);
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

/// Hilos por defecto: los núcleos que puede usar el proceso, como mucho 32.
///
/// Dos hilos del mismo núcleo (SMT) comparten sus unidades de cálculo y su
/// acceso a la memoria: el segundo gasta casi lo mismo y adelanta poco. Y si la
/// CPU tiene núcleos grandes y pequeños, solo cuentan los grandes: cada producto
/// espera al último hilo, y los pequeños llegan tarde.
pub fn default_threads() -> usize {
    let allowed = std::thread::available_parallelism().map_or(1, |n| n.get());
    static CORES: OnceLock<Option<usize>> = OnceLock::new();
    let cores = CORES
        .get_or_init(|| fast_cores_macos().or_else(|| fast_cores(std::path::Path::new("/sys/devices/system/cpu"))));
    cores.map_or(allowed, |cores| allowed.min(cores)).clamp(1, MAX_THREADS)
}

/// Núcleos físicos rápidos según la carpeta `cpu` de Linux, si los dice: los que
/// llegan a dos tercios de la capacidad del mayor.
fn fast_cores(root: &std::path::Path) -> Option<usize> {
    let mut cpus = Vec::new();
    for entry in std::fs::read_dir(root).ok()?.flatten() {
        let name = entry.file_name();
        let number = name.to_str().and_then(|name| name.strip_prefix("cpu"));
        if number.map_or(true, |n| n.is_empty() || !n.bytes().all(|b| b.is_ascii_digit())) {
            continue;
        }
        let read = |file: &str| std::fs::read_to_string(entry.path().join(file)).ok();
        // Una CPU apagada no tiene `topology`, y si todas son iguales puede no
        // haber `cpu_capacity`.
        if let Some(siblings) = read("topology/thread_siblings_list") {
            let capacity = read("cpu_capacity").and_then(|v| v.trim().parse::<u64>().ok());
            cpus.push((siblings.trim().to_string(), capacity));
        }
    }
    let largest = cpus.iter().filter_map(|(_, capacity)| *capacity).max().unwrap_or(0);
    let fast = |capacity: Option<u64>| capacity.map_or(true, |c| c.saturating_mul(3) >= largest.saturating_mul(2));
    let cores: std::collections::HashSet<String> = cpus
        .into_iter()
        .filter(|(_, capacity)| fast(*capacity))
        .map(|(siblings, _)| siblings)
        .collect();
    (!cores.is_empty()).then_some(cores.len())
}

/// Núcleos de rendimiento de un Mac.
#[cfg(target_os = "macos")]
fn fast_cores_macos() -> Option<usize> {
    use std::ffi::{c_char, c_int, c_void};
    extern "C" {
        fn sysctlbyname(
            name: *const c_char,
            old: *mut c_void,
            old_len: *mut usize,
            new: *mut c_void,
            new_len: usize,
        ) -> c_int;
    }
    // `perflevel0` es el nivel más rápido; los Mac de Intel no lo tienen.
    for name in ["hw.perflevel0.physicalcpu\0", "hw.physicalcpu\0"] {
        let (mut value, mut size) = (0 as c_int, std::mem::size_of::<c_int>());
        // SAFETY: el nombre acaba en cero y `value` tiene los `size` bytes.
        let status = unsafe {
            sysctlbyname(
                name.as_ptr().cast(),
                std::ptr::addr_of_mut!(value).cast(),
                &mut size,
                std::ptr::null_mut(),
                0,
            )
        };
        if status == 0 && value > 0 {
            return usize::try_from(value).ok();
        }
    }
    None
}

#[cfg(not(target_os = "macos"))]
fn fast_cores_macos() -> Option<usize> {
    None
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
            "auto" => Simd::best(),
            name => Simd::ALL
                .into_iter()
                .find(|level| level.name() == name)
                .unwrap_or(Simd::None),
        };
        if !simd.available() {
            return Err(AccelError::Unavailable(format!(
                "the {} kernels need {}",
                simd.name(),
                match simd {
                    Simd::Avx512 => "an x86-64 CPU with AVX-512 F, BW, VL and VNNI",
                    Simd::Avx2 => "an x86-64 CPU with AVX2 and F16C",
                    Simd::Sse4 => "an x86-64 CPU with SSSE3 and SSE4.1",
                    Simd::Dotprod => "a 64-bit ARM CPU with dotprod",
                    _ => "a 64-bit ARM CPU",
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
            Kernel::Native => self.simd.floats().name(),
            Kernel::Reference => "none",
        }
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
            simd: self.simd,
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

    /// [`swiglu`] con la precisión del backend: en el modo rápido, con una
    /// exponencial propia (error relativo menor que 1e-12).
    pub fn swiglu(&self, a: &[f64], b: &[f64]) -> Vec<f64> {
        if !self.fast {
            return swiglu(a, b);
        }
        let mut out = vec![0.0; a.len().min(b.len())];
        #[cfg(target_arch = "x86_64")]
        if self.simd >= Simd::Avx2 {
            // SAFETY: la CPU tiene AVX2 (comprobado al crear el backend).
            unsafe { fast_swiglu_avx2(a, b, &mut out) };
            return out;
        }
        fast_swiglu_body(a, b, &mut out);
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
                            decode(dot.simd, matrix.dtype, row, out, &mut scratch);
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
        // Cada tarea es una cabeza de la caché con unas pocas consultas seguidas.
        let batches = count.div_ceil(ATTEND_QUERIES);
        let items = batches * kv_heads;
        let mut out = vec![0.0f64; count * width];
        let longest = (0..count).map(|j| lengths[j] - starts[j]).max().unwrap_or(1);
        let per_item = (longest * head_dim * group * 2 * count.min(ATTEND_QUERIES)).max(1);
        let block_items = (self.chunk_macs / per_item).max(1);
        let blocks = items.div_ceil(block_items);
        let next = AtomicUsize::new(0);
        let target = OutPtr(out.as_mut_ptr());
        let how = Attention {
            kernel: self.kernel,
            simd: self.simd,
            scale,
            softcap,
        };
        let job = || {
            let mut scratch = AttendScratch::default();
            let mut results = vec![0.0f64; ATTEND_QUERIES * group * head_dim];
            loop {
                let block = next.fetch_add(1, Ordering::Relaxed);
                if block >= blocks {
                    break;
                }
                for item in block * block_items..items.min((block + 1) * block_items) {
                    let (batch, kv) = (item / kv_heads, item % kv_heads);
                    let asked = batch * ATTEND_QUERIES..count.min((batch + 1) * ATTEND_QUERIES);
                    // (consulta, cabeza) de cada resultado.
                    let pairs = || {
                        asked
                            .clone()
                            .flat_map(|j| (kv * group..(kv + 1) * group).map(move |h| (j, h)))
                    };
                    let mut queries: Vec<Query> = pairs()
                        .zip(results.chunks_exact_mut(head_dim))
                        .map(|((j, head), out)| Query {
                            q: &qs[j][head * head_dim..(head + 1) * head_dim],
                            start: starts[j],
                            end: lengths[j],
                            out,
                        })
                        .collect();
                    T::attend(&how, &mut queries, &keys[kv], &values[kv], &mut scratch);
                    for ((j, head), result) in pairs().zip(results.chunks_exact(head_dim)) {
                        let base = j * width + head * head_dim;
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
                    T::append(self.simd, row, &vector[head * head_dim..(head + 1) * head_dim]);
                }
            }
        }
        Ok(())
    }

    // -------------------------------------------------------- modo rápido

    fn fast_product(&self, matrix: &Matrix, xs: &[&[f64]], bias: Option<&[f64]>, out: &mut [f64]) {
        let (rows, cols) = (matrix.rows, matrix.cols);
        let size = matrix.dtype.block().0;
        let (count, simd) = (xs.len(), self.simd);
        let mut acts: Vec<Q8Activations> = xs.iter().map(|_| Q8Activations::default()).collect();
        self.for_each(&mut acts, |v, act| *act = Q8Activations::new(simd, xs[v], size));
        #[cfg(target_arch = "x86_64")]
        let woven = simd >= Simd::Avx2 && count > 1;
        #[cfg(not(target_arch = "x86_64"))]
        let woven = false;
        // Grupos enteros de filas.
        let group = if woven { 16 } else { 1 };
        let block_rows = (self.fast_chunk_macs / (cols * count).max(1))
            .max(1)
            .next_multiple_of(group);
        let blocks = rows.div_ceil(block_rows);
        let next = AtomicUsize::new(0);
        let target = OutPtr(out.as_mut_ptr());
        let acts = &acts;
        let put = |v: usize, r: usize, value: f64| {
            let value = bias.map_or(value, |b| value + b[r]);
            // SAFETY: la fila r de cada vector solo la escribe un bloque.
            unsafe { target.write(v * rows + r, value) };
        };
        #[cfg(target_arch = "x86_64")]
        if woven {
            // Llama a `multiply(primera fila, filas)` con cada grupo de filas.
            let share = |multiply: &mut dyn FnMut(usize, usize)| loop {
                let block = next.fetch_add(1, Ordering::Relaxed);
                if block >= blocks {
                    break;
                }
                let end = rows.min((block + 1) * block_rows);
                for first in (block * block_rows..end).step_by(panel::ROWS) {
                    multiply(first, panel::ROWS.min(end - first));
                }
            };
            self.parallel(blocks, &|| {
                if size == 32 {
                    let mut panel = panel::SmallPanel::new(matrix, self.simd, acts);
                    share(&mut |first, held| panel.multiply(first, held, put));
                } else {
                    let mut panel = panel::Panel::new(matrix, self.simd, count);
                    share(&mut |first, held| panel.multiply(first, held, acts, put));
                }
            });
            return;
        }
        let job = || loop {
            let block = next.fetch_add(1, Ordering::Relaxed);
            if block >= blocks {
                break;
            }
            let end = rows.min((block + 1) * block_rows);
            // Unas pocas filas por cada vector: con muchos, así no hay que volver
            // a traer la entrada a la caché en cada fila.
            for first in (block * block_rows..end).step_by(8) {
                for (v, act) in acts.iter().enumerate() {
                    for r in first..end.min(first + 8) {
                        let (dtype, data) = (matrix.dtype, matrix.row_data(r));
                        put(v, r, Row { dtype, data }.dot(simd, act));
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

/// Consultas que una tarea de atención lleva juntas.
const ATTEND_QUERIES: usize = 16;

/// Una consulta de una cabeza: mira las posiciones `start..end` y deja en `out`
/// la mezcla de sus valores.
pub(crate) struct Query<'a> {
    q: &'a [f64],
    start: usize,
    end: usize,
    out: &'a mut [f64],
}

/// Cómo se hace la atención: lo que no cambia de una consulta a otra.
pub(crate) struct Attention {
    kernel: Kernel,
    simd: Simd,
    scale: f64,
    softcap: Option<f64>,
}

/// Memoria que la atención reutiliza de una llamada a otra.
#[derive(Default)]
pub(crate) struct AttendScratch {
    scores: Vec<f64>,
    rows: Vec<f32>,
    floats: Vec<f32>,
    weights: Vec<f32>,
    mixes: Vec<f32>,
}

/// Un valor de la caché KV: `f64` (exacto) o [`Half`] (modo rápido).
pub(crate) trait KvValue: Copy + Send + Sync {
    /// Añade `values` a `row`.
    fn append(simd: Simd, row: &mut Vec<Self>, values: &[f64]);

    /// Atención de unas consultas sobre las mismas claves y valores.
    fn attend(how: &Attention, queries: &mut [Query<'_>], keys: &[Self], values: &[Self], scratch: &mut AttendScratch);
}

impl KvValue for f64 {
    fn append(_simd: Simd, row: &mut Vec<f64>, values: &[f64]) {
        row.extend_from_slice(values);
    }

    fn attend(how: &Attention, queries: &mut [Query<'_>], keys: &[f64], values: &[f64], scratch: &mut AttendScratch) {
        let attend = match how.kernel {
            Kernel::Native => attend_native,
            Kernel::Reference => attend_reference,
        };
        for Query { q, start, end, out } in queries {
            attend(
                q,
                keys,
                values,
                q.len(),
                *start,
                *end,
                how.scale,
                how.softcap,
                &mut scratch.scores,
                out,
            );
        }
    }
}

/// `e^x` con un error relativo menor que 1e-12, sin la libm ni saltos: el
/// compilador la vectoriza y da los mismos bits en cualquier sistema. Fuera de
/// `-708..709` da el valor del extremo, y de un `NaN`, otro.
#[inline(always)]
fn fast_exp(x: f64) -> f64 {
    /// 1,5 * 2^52: al sumarlo, los bits bajos son el entero más cercano.
    const ROUND: f64 = 6_755_399_441_055_744.0;
    /// ln 2 en dos partes: la primera por un entero de 11 bits es exacta.
    const LN_2: (f64, f64) = (0.693_147_180_369_123_8, 1.908_214_929_270_587_7e-10);
    let x = if x < -708.0 { -708.0 } else { x };
    let x = if x > 709.0 { 709.0 } else { x };
    let shifted = x * std::f64::consts::LOG2_E + ROUND;
    let n = shifted - ROUND;
    let r = (x - n * LN_2.0) - n * LN_2.1;
    // Serie de Taylor hasta `r^11 / 11!`, con `|r| <= ln 2 / 2`, por parejas.
    let (r2, r4) = (r * r, (r * r) * (r * r));
    let low = (1.0 + r) + r2 * (1.0 / 2.0 + r * (1.0 / 6.0));
    let middle = (1.0 / 24.0 + r * (1.0 / 120.0)) + r2 * (1.0 / 720.0 + r * (1.0 / 5040.0));
    let high = (1.0 / 40_320.0 + r * (1.0 / 362_880.0)) + r2 * (1.0 / 3_628_800.0 + r * (1.0 / 39_916_800.0));
    let value = low + r4 * (middle + r4 * high);
    // 2^n, con el entero de los bits bajos de `shifted`.
    value * f64::from_bits(shifted.to_bits().wrapping_add(1023) << 52)
}

/// El softmax de `scores` en `weights`, con [`fast_exp`] y ocho sumas parciales.
#[inline(always)]
fn fast_softmax_body(scores: &[f64], weights: &mut [f32]) {
    let (mut peaks, mut sums) = ([f64::NEG_INFINITY; 8], [0.0f64; 8]);
    for scores in scores.chunks(8) {
        for (peak, &score) in peaks.iter_mut().zip(scores) {
            *peak = if score > *peak { score } else { *peak };
        }
    }
    let peak = peaks.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    for (scores, weights) in scores.chunks(8).zip(weights.chunks_mut(8)) {
        for ((sum, &score), weight) in sums.iter_mut().zip(scores).zip(weights) {
            let value = fast_exp(score - peak);
            *sum += value;
            *weight = value as f32;
        }
    }
    let scale = (1.0 / sum8(&sums)) as f32;
    weights.iter_mut().for_each(|weight| *weight *= scale);
}

/// `silu(a) * b` con [`fast_exp`].
#[inline(always)]
fn fast_swiglu_body(a: &[f64], b: &[f64], out: &mut [f64]) {
    for ((slot, &x), y) in out.iter_mut().zip(a).zip(b) {
        *slot = x / (1.0 + fast_exp(-x)) * y;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn fast_softmax_avx2(scores: &[f64], weights: &mut [f32]) {
    fast_softmax_body(scores, weights)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn fast_swiglu_avx2(a: &[f64], b: &[f64], out: &mut [f64]) {
    fast_swiglu_body(a, b, out)
}

fn fast_softmax(simd: Simd, scores: &[f64], weights: &mut [f32]) {
    #[cfg(target_arch = "x86_64")]
    if simd >= Simd::Avx2 {
        // SAFETY: la CPU tiene AVX2 (comprobado al crear el backend).
        return unsafe { fast_softmax_avx2(scores, weights) };
    }
    let _ = simd;
    fast_softmax_body(scores, weights)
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

    /// Los niveles SIMD de esta CPU, menos el portátil.
    fn levels() -> impl Iterator<Item = Simd> {
        let all = Simd::ALL.into_iter();
        all.filter(|level| *level != Simd::None && level.available())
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
        // 21 filas: un panel entero y otro incompleto.
        let rows = 21;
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
            // Un número de bloques que no es múltiplo de los que van juntos.
            let cols = size * 9;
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
                let other: Vec<f64> = x.iter().rev().map(|v| 0.5 * v).collect();
                let plain = backend("none").matmul(&matrix, &[&x, &other], None).unwrap();
                assert!(plain[0].iter().all(|v| v.is_finite()), "{dtype}");
                for level in levels().map(Simd::name).chain(["auto"]) {
                    let accel = backend(level);
                    let got = accel.matmul(&matrix, &[&x, &other], None).unwrap();
                    assert_eq!(plain, got, "{dtype} {level} extreme={extreme}");
                    let one = accel.matvec(&matrix, &other, None).unwrap();
                    assert_eq!(plain[1], one, "{dtype} {level} extreme={extreme}");
                }
            }
        }
    }

    #[test]
    fn exact_products_do_not_depend_on_simd() {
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
            for level in levels() {
                assert_eq!(plain, run(level.name()), "{dtype} {level:?}");
            }
            let (mut slow, mut quick) = (vec![0.0; cols], vec![0.0; cols]);
            for r in 0..rows {
                let row = matrix.row_data(r);
                decode(Simd::None, kind, row, &mut slow, &mut DecodeScratch::default());
                for level in levels() {
                    decode(level, kind, row, &mut quick, &mut DecodeScratch::default());
                    for (a, b) in slow.iter().zip(&quick) {
                        assert_eq!(a.to_bits(), b.to_bits(), "{dtype} {level:?}");
                    }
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
                for level in levels() {
                    assert_eq!(got, run(4, level.name()), "{level:?}");
                }
                for (a, b) in exact.iter().zip(&got) {
                    assert!((a - b).abs() < 1e-3, "{a} {b}");
                }
            }
        }
    }

    #[test]
    fn half_values_saturate_and_convert_like_the_cpu() {
        assert_eq!(half_to_f32(Half::from_f64(1e9).0), 65504.0);
        assert_eq!(half_to_f32(Half::from_f64(-1e9).0), -65504.0);
        assert!(half_to_f32(Half::from_f64(f64::NAN).0).is_nan());
        // Todos los `f16` finitos: todas las conversiones dan los mismos bits.
        let finite: Vec<Half> = (0..=u16::MAX).filter(|v| v & 0x7c00 != 0x7c00).map(Half).collect();
        for values in finite.chunks(31) {
            for level in levels().chain([Simd::None]) {
                let mut got = vec![0.0f32; values.len()];
                half::widen(level, values, &mut got);
                for (value, half) in got.iter().zip(values) {
                    assert_eq!(value.to_bits(), weights::f16_to_f32(half.0).to_bits(), "{level:?}");
                }
            }
        }
    }

    #[test]
    fn queries_attend_the_same_alone_or_together() {
        let (mut seed, positions) = (29, 75);
        // Anchos con y sin cola, y más posiciones que un trozo de conversión.
        for width in [3, 20, 64, 88] {
            let mut row = |len: usize| -> Vec<f64> { (0..len).map(|_| lcg(&mut seed)).collect() };
            let (mut keys, mut values) = (Vec::new(), Vec::new());
            Half::append(Simd::None, &mut keys, &row(positions * width));
            Half::append(Simd::None, &mut values, &row(positions * width));
            let asked = row(5 * width);
            let spans = [(0, 1), (0, 40), (3, 64), (31, 33), (20, positions)];
            let run = |simd: Simd, together: usize| {
                let how = Attention {
                    kernel: Kernel::Native,
                    simd,
                    scale: 0.3,
                    softcap: None,
                };
                let (mut out, mut scratch) = (vec![0.0; 5 * width], AttendScratch::default());
                let mut queries: Vec<Query> = asked
                    .chunks(width)
                    .zip(out.chunks_mut(width))
                    .zip(spans)
                    .map(|((q, out), (start, end))| Query { q, start, end, out })
                    .collect();
                for queries in queries.chunks_mut(together) {
                    Half::attend(&how, queries, &keys, &values, &mut scratch);
                }
                out
            };
            let plain = run(Simd::None, 1);
            for level in levels().chain([Simd::None]) {
                for together in [1, 2, 5] {
                    assert_eq!(plain, run(level, together), "{width} {level:?} {together}");
                }
            }
        }
    }

    #[test]
    fn half_values_round_like_the_exact_conversion() {
        let mut values = vec![0.0, f64::INFINITY, f64::NAN, 5e-324, 65519.999, 65520.0, 1e300];
        // Alrededor de cada `f16`, su vecino y el punto medio entre los dos.
        for bits in (0..0x7bffu16).step_by(7).chain(1020..1030) {
            let (a, b) = (half_to_f32(bits) as f64, half_to_f32(bits + 1) as f64);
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
        for simd in levels().chain([Simd::None]) {
            let mut got = Vec::new();
            Half::append(simd, &mut got, &values);
            for ((v, a), b) in values.iter().zip(&expected).zip(&got) {
                assert_eq!(a, b, "{v:e} {simd:?}");
            }
        }
    }

    #[test]
    fn inputs_become_the_same_bytes_with_simd() {
        let mut seed = 13;
        let mut x: Vec<f64> = (0..1024).map(|_| 3.0 * lcg(&mut seed)).collect();
        x[256..288].fill(0.0);
        x[300] = f64::NAN;
        x[330] = f64::NEG_INFINITY;
        x[400] = -127.0;
        x[401] = 0.5;
        for block in [32, 256] {
            let plain = Q8Activations::new(Simd::None, &x, block);
            // Un bloque con `NaN` o infinitos no da ningún valor; uno de ceros, ceros.
            let bad: Vec<bool> = x.chunks(block).map(|x| x.iter().any(|v| !v.is_finite())).collect();
            assert!(plain.d.iter().zip(&bad).all(|(d, &bad)| d.is_nan() == bad));
            let scaled = plain.q.iter().enumerate().map(|(k, &q)| q as f64 * plain.d[k / block]);
            assert!(scaled
                .zip(&x)
                .all(|(got, v)| !got.is_finite() || (got - v).abs() <= 127.0 / 253.0));
            for level in levels() {
                let best = Q8Activations::new(level, &x, block);
                assert_eq!((&plain.q, &plain.bsum), (&best.q, &best.bsum));
                assert!(plain.d.iter().zip(&best.d).all(|(a, b)| a.to_bits() == b.to_bits()));
            }
        }
    }

    #[test]
    fn the_fast_exponential_is_close_and_repeatable() {
        let close = |x: f64| {
            let (got, want) = (fast_exp(x), x.exp());
            assert!((got / want - 1.0).abs() < 1e-12, "{x}: {got} {want}");
        };
        (-70_799..=70_899).for_each(|k| close(k as f64 / 100.0 + 0.001 * (k % 7) as f64 / 7.0));
        assert_eq!(fast_exp(0.0), 1.0);
        assert!(fast_exp(f64::NAN).is_nan());
        assert!(fast_exp(f64::NEG_INFINITY) < 1e-300 && fast_exp(1e300) > 1e300);
        let mut seed = 23;
        let a: Vec<f64> = (0..101)
            .map(|_| 30.0 * lcg(&mut seed))
            .chain([-1e3, 1e3, 0.0])
            .collect();
        let b: Vec<f64> = a.iter().rev().copied().collect();
        let exact = swiglu(&a, &b);
        let weights = softmax(&a);
        let (mut plain, mut plain_weights) = (vec![0.0; a.len()], vec![0.0; a.len()]);
        fast_swiglu_body(&a, &b, &mut plain);
        fast_softmax(Simd::None, &a, &mut plain_weights);
        assert!(exact
            .iter()
            .zip(&plain)
            .all(|(a, b)| (a - b).abs() <= 1e-11 * a.abs() + 1e-280));
        let near = |(a, b): (&f64, &f32)| (a - *b as f64).abs() < 1e-6;
        assert!(weights.iter().zip(&plain_weights).all(near));
        for level in levels() {
            let options = AccelOptions {
                threads: Some(1),
                simd: Some(level.name().into()),
                fast: Some(true),
                ..AccelOptions::default()
            };
            let accel = Accel::with_options("native", options).unwrap();
            assert_eq!(accel.swiglu(&a, &b), plain, "{level:?}");
            let mut got = vec![0.0; a.len()];
            fast_softmax(level, &a, &mut got);
            assert_eq!(got, plain_weights, "{level:?}");
        }
    }

    #[test]
    fn only_fast_physical_cores_count() {
        let root = std::env::temp_dir().join(format!("wsb-cpus-{}", std::process::id()));
        for (cpu, siblings) in [
            ("cpu0", "0-1\n"),
            ("cpu1", "0-1\n"),
            ("cpu2", "2\n"),
            ("cpufreq", "9\n"),
        ] {
            let dir = root.join(cpu).join("topology");
            std::fs::create_dir_all(&dir).unwrap();
            std::fs::write(dir.join("thread_siblings_list"), siblings).unwrap();
        }
        std::fs::create_dir_all(root.join("cpu3")).unwrap();
        let cores = fast_cores(&root);
        // Con capacidades, los núcleos pequeños no cuentan.
        std::fs::write(root.join("cpu0/cpu_capacity"), "1024\n").unwrap();
        std::fs::write(root.join("cpu1/cpu_capacity"), "1024\n").unwrap();
        std::fs::write(root.join("cpu2/cpu_capacity"), "800\n").unwrap();
        let close = fast_cores(&root);
        std::fs::write(root.join("cpu2/cpu_capacity"), "380\n").unwrap();
        let small = fast_cores(&root);
        std::fs::remove_dir_all(&root).unwrap();
        assert_eq!((cores, close, small), (Some(2), Some(2), Some(1)));
        assert_eq!(fast_cores(&root), None);
        assert!((1..=MAX_THREADS).contains(&default_threads()));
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
