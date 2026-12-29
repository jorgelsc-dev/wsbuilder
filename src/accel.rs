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
//! este modo la caché KV del grafo guarda `f32` en lugar de `f64`.
//!
//! Las matrices guardan los bytes de su fichero (F32, F64, F16, BF16, Q8_0,
//! Q4_0, Q4_1, Q5_0, Q5_1, Q2_K..Q6_K) o, para un GGUF proyectado en memoria,
//! los usan donde están (sin copia: [`Matrix::mapped_bytes`]). Un producto se
//! reparte en bloques de filas que el hilo que llama y los del pool toman de
//! un contador atómico: el resultado no depende del número de hilos.

use std::fmt;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex, OnceLock};
use std::thread::JoinHandle;

use crate::ia::{py_max, py_sum};
use crate::json::Json;
use crate::weights::{self, Mapping};

/// Nombres de backend que acepta [`create_backend`].
pub const ACCEL_BACKENDS: &[&str] = &["auto", "native", "process", "reference"];
/// Variable de entorno con el backend por defecto.
pub const ENV_ACCEL: &str = "WSBUILDER_ACCEL";
/// Variable de entorno con el nivel SIMD (`auto`, `avx2` o `none`).
pub const ENV_SIMD: &str = "WSBUILDER_ACCEL_SIMD";
/// Variable de entorno del modo rápido (`1`/`true`/`yes`/`on`).
pub const ENV_FAST: &str = "WSBUILDER_ACCEL_FAST";
/// Niveles SIMD: los tres dan los mismos dobles.
pub const SIMD_LEVELS: &[&str] = &["auto", "avx2", "none"];
/// Multiplicaciones por bloque de trabajo del pool.
pub const NATIVE_CHUNK_MACS: usize = 1 << 14;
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

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn dot8_avx2(w: &[f64], x: &[f64]) -> f64 {
    dot8_body(w, x)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn dot_q4_0_avx2(w: &[f64], x: &[f64]) -> f64 {
    dot_q4_0_body(w, x)
}

fn avx2_available() -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        static AVX2: OnceLock<bool> = OnceLock::new();
        *AVX2.get_or_init(|| std::arch::is_x86_feature_detected!("avx2"))
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        false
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
            Kernel::Native => {
                #[cfg(target_arch = "x86_64")]
                if self.avx2 {
                    // SAFETY: la CPU tiene AVX2 (comprobado en tiempo de ejecución).
                    return unsafe {
                        if self.q4_0 {
                            dot_q4_0_avx2(w, x)
                        } else {
                            dot8_avx2(w, x)
                        }
                    };
                }
                if self.q4_0 {
                    dot_q4_0_body(w, x)
                } else {
                    dot8_body(w, x)
                }
            }
        }
    }
}

// ------------------------------------------------------------ pool de hilos

type Job<'a> = dyn Fn() + Sync + 'a;

#[derive(Clone, Copy)]
struct JobPtr(*const Job<'static>);

// SAFETY: el trabajo es `Sync` y vive mientras `Pool::run` espera a que todos
// los hilos lo terminen.
unsafe impl Send for JobPtr {}

struct PoolState {
    job: Option<JobPtr>,
    generation: u64,
    pending: usize,
    stop: bool,
}

struct PoolShared {
    state: Mutex<PoolState>,
    wake: Condvar,
    done: Condvar,
}

/// Pool de hilos: cada trabajo lo ejecutan a la vez el hilo que llama y los
/// del pool (el trabajo reparte sus bloques con un contador atómico). Una
/// llamada que encuentra el pool ocupado trabaja sola en su hilo.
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
                generation: 0,
                pending: 0,
                stop: false,
            }),
            wake: Condvar::new(),
            done: Condvar::new(),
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
        let mut seen = 0u64;
        loop {
            let job = {
                let mut state = shared.state.lock().unwrap_or_else(|p| p.into_inner());
                while state.generation == seen && !state.stop {
                    state = shared.wake.wait(state).unwrap_or_else(|p| p.into_inner());
                }
                if state.stop {
                    return;
                }
                seen = state.generation;
                state.job
            };
            if let Some(job) = job {
                // SAFETY: `run` no vuelve hasta que `pending` llega a 0.
                let call = unsafe { &*job.0 };
                let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(call));
            }
            let mut state = shared.state.lock().unwrap_or_else(|p| p.into_inner());
            state.pending -= 1;
            if state.pending == 0 {
                shared.done.notify_all();
            }
        }
    }

    fn threads(&self) -> usize {
        self.handles.len() + 1
    }

    fn run(&self, job: &Job<'_>) {
        let Ok(_guard) = self.busy.try_lock() else {
            job();
            return;
        };
        if self.handles.is_empty() {
            job();
            return;
        }
        // SAFETY: se borra la vida del cierre; los hilos lo usan solo hasta
        // que `pending` llega a 0, y esperamos a eso antes de volver.
        let erased: &'static Job<'static> = unsafe { std::mem::transmute::<&Job<'_>, &'static Job<'static>>(job) };
        {
            let mut state = self.shared.state.lock().unwrap_or_else(|p| p.into_inner());
            state.job = Some(JobPtr(erased as *const Job<'static>));
            state.generation += 1;
            state.pending = self.handles.len();
            self.shared.wake.notify_all();
        }
        let outcome = std::panic::catch_unwind(std::panic::AssertUnwindSafe(job));
        let mut state = self.shared.state.lock().unwrap_or_else(|p| p.into_inner());
        while state.pending > 0 {
            state = self.shared.done.wait(state).unwrap_or_else(|p| p.into_inner());
        }
        state.job = None;
        drop(state);
        if let Err(panic) = outcome {
            std::panic::resume_unwind(panic);
        }
    }
}

impl Drop for Pool {
    fn drop(&mut self) {
        {
            let mut state = self.shared.state.lock().unwrap_or_else(|p| p.into_inner());
            state.stop = true;
            self.shared.wake.notify_all();
        }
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
    /// Multiplicaciones por bloque de trabajo (por defecto [`NATIVE_CHUNK_MACS`]).
    pub chunk_macs: Option<usize>,
    /// `auto`, `avx2` o `none` (por defecto `$WSBUILDER_ACCEL_SIMD` o `auto`).
    pub simd: Option<String>,
    /// Modo rápido int8 (`None`: `$WSBUILDER_ACCEL_FAST`).
    pub fast: Option<bool>,
}

/// Un backend de álgebra: núcleo, hilos y modo.
pub struct Accel {
    name: &'static str,
    kernel: Kernel,
    fast: bool,
    avx2: bool,
    chunk_macs: usize,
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
        let avx2 = match simd.as_str() {
            "none" => false,
            "avx2" if !avx2_available() => {
                return Err(AccelError::Unavailable(
                    "the AVX2 kernels need an x86-64 CPU with AVX2 and F16C and GCC 5+ or Clang".into(),
                ))
            }
            _ => avx2_available(),
        };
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
            avx2,
            chunk_macs: options.chunk_macs.unwrap_or(NATIVE_CHUNK_MACS).max(1),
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

    /// Nivel SIMD en uso (`avx2` o `none`): los resultados no cambian.
    pub fn simd(&self) -> &'static str {
        if self.avx2 && self.kernel == Kernel::Native {
            "avx2"
        } else {
            "none"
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

    /// Ejecuta `job` en todos los hilos si hay al menos dos bloques.
    fn parallel(&self, blocks: usize, job: &Job<'_>) {
        match &self.pool {
            Some(pool) if blocks > 1 => pool.run(job),
            _ => job(),
        }
    }

    fn dot(&self, dtype: MatrixDtype) -> Dot {
        Dot {
            kernel: self.kernel,
            q4_0: dtype == MatrixDtype::Q4_0,
            avx2: self.avx2,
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
            let block_rows = (self.chunk_macs / (cols * count).max(1)).max(1);
            let blocks = rows.div_ceil(block_rows);
            let next = AtomicUsize::new(0);
            let target = OutPtr(out.as_mut_ptr());
            let job = || {
                let mut decoded = vec![0.0f64; cols];
                let mut scratch = Vec::new();
                loop {
                    let block = next.fetch_add(1, Ordering::Relaxed);
                    if block >= blocks {
                        break;
                    }
                    let end = rows.min((block + 1) * block_rows);
                    for r in block * block_rows..end {
                        decode_row(matrix.dtype, matrix.row_data(r), cols, &mut decoded, &mut scratch);
                        for (v, x) in xs.iter().enumerate() {
                            let value = dot.apply(&decoded, x);
                            let value = bias.map_or(value, |b| value + b[r]);
                            // SAFETY: la fila r de cada vector solo la escribe este bloque.
                            unsafe { target.write(v * rows + r, value) };
                        }
                    }
                }
            };
            self.parallel(blocks, &job);
        }
        Ok(out.chunks(rows).map(<[f64]>::to_vec).collect())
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
        let (kernel, avx2) = (self.kernel, self.avx2);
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
        out.chunks(width).map(<[f64]>::to_vec).collect()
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
                    row.extend(
                        vector[head * head_dim..(head + 1) * head_dim]
                            .iter()
                            .map(|&v| T::from_f64(v)),
                    );
                }
            }
        }
        Ok(())
    }

    // -------------------------------------------------------- modo rápido

    fn fast_product(&self, matrix: &Matrix, xs: &[&[f64]], bias: Option<&[f64]>, out: &mut [f64]) {
        let (rows, cols) = (matrix.rows, matrix.cols);
        let size = matrix.dtype.block().0;
        let count = xs.len();
        let mut acts: Vec<Q8Activations> = xs.iter().map(|_| Q8Activations::default()).collect();
        self.for_each(&mut acts, |v, act| *act = Q8Activations::new(xs[v], size));
        let block_rows = (self.chunk_macs / (cols * count).max(1)).max(1);
        let blocks = rows.div_ceil(block_rows);
        let next = AtomicUsize::new(0);
        let target = OutPtr(out.as_mut_ptr());
        let (acts, avx2) = (&acts, self.avx2);
        let job = || {
            let mut unpacked = vec![QBlock::default(); cols / size];
            let mut w = vec![0u8; cols];
            loop {
                let block = next.fetch_add(1, Ordering::Relaxed);
                if block >= blocks {
                    break;
                }
                for r in block * block_rows..rows.min((block + 1) * block_rows) {
                    unpack_row(avx2, matrix.dtype, matrix.row_data(r), cols, &mut unpacked, &mut w);
                    for (v, act) in acts.iter().enumerate() {
                        let value = dot_row(avx2, size, &unpacked, &w, act, cols);
                        let value = bias.map_or(value, |b| value + b[r]);
                        // SAFETY: la fila r de cada vector solo la escribe este bloque.
                        unsafe { target.write(v * rows + r, value) };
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

/// Un valor de la caché KV: `f64` (exacto) o `f32` (modo rápido).
pub(crate) trait KvValue: Copy + Send + Sync {
    fn from_f64(value: f64) -> Self;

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
    fn from_f64(value: f64) -> f64 {
        value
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

impl KvValue for f32 {
    fn from_f64(value: f64) -> f32 {
        value as f32
    }

    fn attend(
        _kernel: Kernel,
        avx2: bool,
        q: &[f64],
        keys: &[f32],
        values: &[f32],
        span: &Span,
        scores: &mut Vec<f64>,
        result: &mut [f64],
    ) {
        #[cfg(target_arch = "x86_64")]
        if avx2 {
            // SAFETY: la CPU tiene AVX2 (comprobado al crear el backend).
            return unsafe { attend_f32_avx2(q, keys, values, span, scores, result) };
        }
        let _ = avx2;
        attend_f32_body(q, keys, values, span, scores, result);
    }
}

/// Sumas parciales del producto escalar en `f32`.
const F32_LANES: usize = 16;

#[inline(always)]
fn dot_f32(a: &[f32], b: &[f32]) -> f64 {
    let mut acc = [0.0f32; F32_LANES];
    let (a_chunks, b_chunks) = (a.chunks_exact(F32_LANES), b.chunks_exact(F32_LANES));
    let (a_tail, b_tail) = (a_chunks.remainder(), b_chunks.remainder());
    for (ac, bc) in a_chunks.zip(b_chunks) {
        for k in 0..F32_LANES {
            acc[k] += ac[k] * bc[k];
        }
    }
    for (x, y) in a_tail.iter().zip(b_tail) {
        acc[0] += x * y;
    }
    acc.iter().map(|&v| v as f64).sum()
}

/// Atención de una cabeza sobre filas `f32`, con un orden de sumas fijo.
#[inline(always)]
fn attend_f32_body(q: &[f64], keys: &[f32], values: &[f32], span: &Span, scores: &mut Vec<f64>, result: &mut [f64]) {
    let head_dim = q.len();
    let query: Vec<f32> = q.iter().map(|&v| v as f32).collect();
    let rows = span.start * head_dim..span.end * head_dim;
    scores.clear();
    scores.extend(keys[rows.clone()].chunks_exact(head_dim).map(|key| {
        let score = dot_f32(&query, key) * span.scale;
        span.softcap.map_or(score, |cap| (score / cap).tanh() * cap)
    }));
    let peak = scores.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let mut total = 0.0;
    for score in scores.iter_mut() {
        *score = (*score - peak).exp();
        total += *score;
    }
    let mut mix = vec![0.0f32; head_dim];
    for (value, score) in values[rows].chunks_exact(head_dim).zip(scores.iter()) {
        let weight = (score / total) as f32;
        for (slot, &v) in mix.iter_mut().zip(value) {
            *slot += weight * v;
        }
    }
    for (slot, v) in result.iter_mut().zip(mix) {
        *slot = v as f64;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn attend_f32_avx2(
    q: &[f64],
    keys: &[f32],
    values: &[f32],
    span: &Span,
    scores: &mut Vec<f64>,
    result: &mut [f64],
) {
    attend_f32_body(q, keys, values, span, scores, result)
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
    fn new(x: &[f64], block: usize) -> Q8Activations {
        let mut act = Q8Activations {
            q: vec![0; x.len()],
            d: vec![0.0; x.len() / block],
            bsum: vec![0; x.len() / 16],
        };
        quantize_q8(x, block, &mut act.q, &mut act.d, &mut act.bsum);
        act
    }
}

fn quantize_q8(x: &[f64], block: usize, q: &mut [i8], d: &mut [f64], bsum: &mut [i16]) {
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

fn unpack_32(dtype: MatrixDtype, data: &[u8], w: &mut [u8], p: &mut QBlock) {
    p.m = 0.0;
    p.d = half_at(data, 0);
    let mut put = |k: usize, value: i32| w[k] = value as i8 as u8;
    match dtype {
        MatrixDtype::Q8_0 => {
            for k in 0..32 {
                put(k, data[2 + k] as i8 as i32);
            }
        }
        MatrixDtype::Q4_0 => {
            for k in 0..16 {
                put(k, (data[2 + k] & 0x0f) as i32 - 8);
                put(k + 16, (data[2 + k] >> 4) as i32 - 8);
            }
        }
        MatrixDtype::Q4_1 => {
            p.m = half_at(data, 2);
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
            p.m = half_at(data, 2);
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

fn unpack_row_q8(dtype: MatrixDtype, row: &[u8], cols: usize, blocks: &mut [QBlock], w: &mut [u8]) {
    let (size, bytes) = dtype.block();
    for b in 0..cols / size {
        let data = &row[bytes * b..bytes * (b + 1)];
        if size == 32 {
            unpack_32(dtype, data, &mut w[32 * b..32 * (b + 1)], &mut blocks[b]);
        } else {
            k_scales(dtype, data, &mut blocks[b]);
            k_quants(dtype, data, &mut w[256 * b..256 * (b + 1)]);
        }
    }
}

/// [`unpack_row_q8`] con la mejor versión para la CPU.
fn unpack_row(avx2: bool, dtype: MatrixDtype, row: &[u8], cols: usize, blocks: &mut [QBlock], w: &mut [u8]) {
    #[cfg(target_arch = "x86_64")]
    if avx2 {
        // SAFETY: la CPU tiene AVX2 (comprobado al crear el backend).
        return unsafe { unpack_row_avx2(dtype, row, cols, blocks, w) };
    }
    let _ = avx2;
    unpack_row_q8(dtype, row, cols, blocks, w);
}

/// El producto de una fila desempaquetada por `x`, con la mejor versión para la CPU.
fn dot_row(avx2: bool, size: usize, blocks: &[QBlock], w: &[u8], x: &Q8Activations, cols: usize) -> f64 {
    #[cfg(target_arch = "x86_64")]
    if avx2 {
        // SAFETY: la CPU tiene AVX2 (comprobado al crear el backend) y las
        // funciones comprueban la longitud de los datos.
        return unsafe {
            if size == 256 {
                dot_row_k_avx2(blocks, w, x, cols)
            } else {
                dot_row_32_avx2(blocks, w, x, cols)
            }
        };
    }
    let _ = avx2;
    if size == 256 {
        dot_row_k(blocks, w, &x.q, &x.d, &x.bsum, cols)
    } else {
        dot_row_32(blocks, w, &x.q, &x.d, &x.bsum, cols)
    }
}

/// [`unpack_row_q8`] con los formatos más usados escritos para vectorizarse.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn unpack_row_avx2(dtype: MatrixDtype, row: &[u8], cols: usize, blocks: &mut [QBlock], w: &mut [u8]) {
    let (size, bytes) = dtype.block();
    let rows = row
        .chunks_exact(bytes)
        .zip(blocks.iter_mut())
        .zip(w.chunks_exact_mut(size));
    match dtype {
        MatrixDtype::Q4_K => {
            for ((data, block), out) in rows {
                k_scales(dtype, data, block);
                for (packed, out) in data[16..].chunks_exact(32).zip(out.chunks_exact_mut(64)) {
                    let (low, high) = out.split_at_mut(32);
                    for ((l, h), &byte) in low.iter_mut().zip(high).zip(packed) {
                        *l = byte & 0x0f;
                        *h = byte >> 4;
                    }
                }
            }
        }
        MatrixDtype::Q8_0 => {
            for ((data, block), out) in rows {
                block.m = 0.0;
                block.d = half_at(data, 0);
                out.copy_from_slice(&data[2..]);
            }
        }
        _ => unpack_row_q8(dtype, row, cols, blocks, w),
    }
}

/// [`dot_row_k`] con AVX2: las mismas sumas enteras, así que los mismos bits.
///
/// Los pesos desempaquetados no pasan de 63: `maddubs` no satura.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn dot_row_k_avx2(blocks: &[QBlock], w: &[u8], x: &Q8Activations, cols: usize) -> f64 {
    use std::arch::x86_64::*;
    let mut acc = [0.0f64; 4];
    let vectors = w[..cols].chunks_exact(256).zip(x.q[..cols].chunks_exact(256));
    let scales = blocks.iter().zip(&x.d).zip(x.bsum.chunks_exact(16));
    for (b, ((w, q), ((p, &dx), bsum))) in vectors.zip(scales).enumerate() {
        let mut sum = _mm256_setzero_si256();
        for s in 0..8 {
            // SAFETY: `w` y `q` tienen 256 bytes y `32 * s + 32 <= 256`.
            let weights = _mm256_loadu_si256(w.as_ptr().add(32 * s).cast());
            let values = _mm256_loadu_si256(q.as_ptr().add(32 * s).cast());
            let scale = _mm256_set_m128i(_mm_set1_epi16(p.sc[2 * s + 1]), _mm_set1_epi16(p.sc[2 * s]));
            let pairs = _mm256_maddubs_epi16(weights, values);
            sum = _mm256_add_epi32(sum, _mm256_madd_epi16(pairs, scale));
        }
        // SAFETY: `mn` y `bsum` tienen 16 valores de 16 bits.
        let mins = _mm256_madd_epi16(
            _mm256_loadu_si256(p.mn.as_ptr().cast()),
            _mm256_loadu_si256(bsum.as_ptr().cast()),
        );
        let (isum, msum) = (sum_epi32(sum), sum_epi32(mins));
        acc[b & 3] += if p.fold {
            (p.d as f64 * dx) * (isum - msum) as f64
        } else {
            (p.d as f64 * dx) * isum as f64 - (p.m as f64 * dx) * msum as f64
        };
    }
    (acc[0] + acc[1]) + (acc[2] + acc[3])
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn sum_epi32(v: std::arch::x86_64::__m256i) -> i32 {
    let mut lanes = [0i32; 8];
    // SAFETY: `lanes` ocupa los 32 bytes que se escriben.
    std::arch::x86_64::_mm256_storeu_si256(lanes.as_mut_ptr().cast(), v);
    lanes.iter().sum()
}

/// [`dot_row_32`] con AVX2: las mismas sumas enteras y las ocho sumas
/// parciales en el mismo orden, así que los mismos bits.
///
/// `|w| <= 128` y `|q| <= 127`: `maddubs` no satura.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn dot_row_32_avx2(blocks: &[QBlock], w: &[u8], x: &Q8Activations, cols: usize) -> f64 {
    use std::arch::x86_64::*;
    let (mut low, mut high) = (_mm256_setzero_pd(), _mm256_setzero_pd());
    let mut mins = 0.0f64;
    let ones = _mm256_set1_epi16(1);
    let vectors = w[..cols].chunks_exact(32).zip(x.q[..cols].chunks_exact(32));
    let scales = blocks.iter().zip(&x.d).zip(x.bsum.chunks_exact(2));
    for ((w, q), ((p, &dx), bsum)) in vectors.zip(scales) {
        // SAFETY: `w` y `q` tienen 32 bytes.
        let weights = _mm256_loadu_si256(w.as_ptr().cast());
        let values = _mm256_loadu_si256(q.as_ptr().cast());
        let pairs = _mm256_maddubs_epi16(_mm256_abs_epi8(weights), _mm256_sign_epi8(values, weights));
        let sums = _mm256_madd_epi16(pairs, ones);
        let scale = _mm256_set1_pd(p.d as f64 * dx);
        let first = _mm256_cvtepi32_pd(_mm256_castsi256_si128(sums));
        let second = _mm256_cvtepi32_pd(_mm256_extracti128_si256::<1>(sums));
        low = _mm256_add_pd(low, _mm256_mul_pd(scale, first));
        high = _mm256_add_pd(high, _mm256_mul_pd(scale, second));
        if p.m != 0.0 {
            mins += (p.m as f64 * dx) * (bsum[0] as i32 + bsum[1] as i32) as f64;
        }
    }
    let mut acc = [0.0f64; 8];
    // SAFETY: `acc` tiene sitio para los dos vectores de cuatro `f64`.
    _mm256_storeu_pd(acc.as_mut_ptr(), low);
    _mm256_storeu_pd(acc.as_mut_ptr().add(4), high);
    sum8(&acc) + mins
}

fn dot_row_32(blocks: &[QBlock], w: &[u8], x: &[i8], dx: &[f64], bsum: &[i16], cols: usize) -> f64 {
    let mut acc = [0.0f64; 8];
    let mut mins = 0.0f64;
    for b in 0..cols / 32 {
        let dwx = blocks[b].d as f64 * dx[b];
        for (l, slot) in acc.iter_mut().enumerate() {
            let mut sum = 0i32;
            for t in 0..4 {
                let k = 32 * b + 4 * l + t;
                sum += (w[k] as i8 as i32) * (x[k] as i32);
            }
            *slot += dwx * sum as f64;
        }
        if blocks[b].m != 0.0 {
            mins += (blocks[b].m as f64 * dx[b]) * (bsum[2 * b] as i32 + bsum[2 * b + 1] as i32) as f64;
        }
    }
    sum8(&acc) + mins
}

fn dot_row_k(blocks: &[QBlock], w: &[u8], x: &[i8], dx: &[f64], bsum: &[i16], cols: usize) -> f64 {
    let mut acc = [0.0f64; 4];
    for b in 0..cols / 256 {
        let p = &blocks[b];
        let (mut isum, mut msum) = (0i32, 0i32);
        for s in 0..16 {
            let mut sum = 0i32;
            for e in 0..16 {
                let k = 256 * b + 16 * s + e;
                sum += w[k] as i32 * x[k] as i32;
            }
            isum += p.sc[s] as i32 * sum;
            msum += p.mn[s] as i32 * bsum[16 * b + s] as i32;
        }
        if p.fold {
            acc[b & 3] += (p.d as f64 * dx[b]) * (isum - msum) as f64;
        } else {
            acc[b & 3] += (p.d as f64 * dx[b]) * isum as f64 - (p.m as f64 * dx[b]) * msum as f64;
        }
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

/// `ref_rms_norm`: `x / rms(x) * weight`.
pub fn rms_norm(x: &[f64], weight: &[f64], eps: f64) -> Vec<f64> {
    let inverse = 1.0 / (py_sum(x.iter().map(|v| v * v)) / x.len() as f64 + eps).sqrt();
    x.iter().zip(weight).map(|(v, w)| v * inverse * w).collect()
}

/// `ref_head_rms_norm`: [`rms_norm`] de cada tramo de `head_dim` valores.
pub fn head_rms_norm(x: &[f64], weight: &[f64], eps: f64, head_dim: usize) -> Vec<f64> {
    x.chunks(head_dim)
        .flat_map(|chunk| rms_norm(chunk, weight, eps))
        .collect()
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
    fn fast_products_do_not_depend_on_avx2() {
        let mut seed = 11;
        let (rows, cols) = (9, 512);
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
                let best = backend("auto").matmul(&matrix, &[&x, &x], None).unwrap();
                assert!(plain[0].iter().all(|v| v.is_finite()), "{dtype}");
                assert_eq!(plain, best, "{dtype} extreme={extreme}");
            }
        }
    }

    #[test]
    fn half_precision_attention_is_close_and_repeatable() {
        let mut seed = 5;
        // Una cabeza de 20: 16 sumas parciales y una cola.
        let (heads, kv_heads, head_dim, positions) = (4, 2, 20, 9);
        let mut rows = || -> Vec<Vec<f64>> {
            (0..kv_heads)
                .map(|_| (0..positions * head_dim).map(|_| lcg(&mut seed)).collect())
                .collect()
        };
        let (keys, values) = (rows(), rows());
        let half = |rows: &[Vec<f64>]| -> Vec<Vec<f32>> {
            rows.iter().map(|r| r.iter().map(|&v| v as f32).collect()).collect()
        };
        let (keys32, values32) = (half(&keys), half(&values));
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
                    .attend_rows(&q, &keys32, &values32, heads, kv_heads, head_dim, 2, 0.4, cap)
                    .unwrap()
            };
            let got = run(1, "none");
            assert_eq!(got, run(4, "auto"));
            for (a, b) in exact.iter().zip(&got) {
                assert!((a - b).abs() < 1e-5, "{a} {b}");
            }
        }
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
