//! Los productos de las matrices cuantizadas: la entrada en int8 y sumas enteras
//! por bloques de ggml.
//!
//! Redondear la entrada es casi todo el error de un modelo, y se debe a unos pocos
//! valores mucho mayores que los demás: con una sola escala por bloque, los que
//! comparten bloque con uno de ellos se quedan en dos o tres bits. Por eso la
//! escala es por cada [`GROUP`] valores, y los grupos con alguno de esos valores
//! llevan tres bits más en una segunda parte (ver [`Q8Activations`]). Las sumas de
//! un bloque siguen siendo enteras de 32 bits, sin desbordar.
//!
//! Cada formato dice en un solo sitio dónde están sus pesos ([`k_fields`] los de
//! 256 por bloque, [`small_weights`] los de 32). [`Row::dot`] multiplica una fila
//! leyendo los pesos empaquetados, sin escribirlos antes en memoria, y es la
//! misma función para todas las CPU: cada una solo aporta las sumas enteras de
//! un bloque ([`Int8`]). Como son enteras y las de coma flotante tienen un orden
//! fijo (el bloque `b` va a la suma parcial `b & 3`), el nivel no cambia los bits.
//!
//! Con AVX2 o más y varios vectores, los productos van por [`super::panel`].

use super::{half_to_f32, read_u16, MatrixDtype, Simd};
use crate::weights::{grids, IQ4_VALUES};
use std::mem::MaybeUninit;

// ------------------------------------------------------------ entrada

/// Valores que comparten escala: los 32 de un bloque pequeño o la octava parte de
/// uno de 256.
pub(super) const GROUP: usize = 32;
/// Partes enteras, como mucho, de un valor: `8 * 127`. Con pesos de 6 bits, escalas
/// de 8 y 256 valores, las sumas caben en 32 bits.
const TOP: f64 = 1016.0;
/// Un grupo lleva más bits si su máximo pasa de estas veces la media de los valores
/// absolutos del vector. En un vector sin valores atípicos no llega ninguno.
/// Con bloques de 32, donde un valor atípico afecta a menos y la segunda parte
/// cuesta más, el doble.
const SPIKE: f64 = 8.0;

/// Un vector de entrada en enteros, en bloques de 32 o de 256. El valor `k`, del
/// grupo `g` y el bloque `b`, es:
///
/// - con bloques de 256, `d[b] * (times[k / 16] * q[k] + low[k])`. Un bloque sin
///   valores atípicos no usa `times` ni `low`;
/// - con bloques de 32, `d[b] * (q[k] + low[k] / 8)`.
#[derive(Default)]
pub(super) struct Q8Activations {
    pub(super) q: Vec<i8>,
    /// Ceros salvo en los grupos de `spikes`.
    pub(super) low: Vec<i8>,
    /// 1, 2, 4 u 8, por cada 16 valores. Solo con bloques de 256.
    pub(super) times: Vec<i16>,
    /// Los grupos con segunda parte, en orden.
    pub(super) spikes: Vec<u32>,
    /// Los enteros enteros, `times * q + low`, de los bloques de `mixed`. Solo para
    /// [`Portable`]: así no los calcula en cada fila.
    pub(super) whole: Vec<i16>,
    /// Los bloques de 256 con valores atípicos.
    pub(super) mixed: Vec<bool>,
    pub(super) d: Vec<f64>,
    /// La suma de los enteros de cada 16 valores: con bloques de 256, los enteros
    /// enteros; con bloques de 32, solo los `q`.
    pub(super) bsum: Vec<i16>,
}

impl Q8Activations {
    pub(super) fn new(simd: Simd, x: &[f64], block: usize) -> Q8Activations {
        let mut act = Q8Activations {
            q: vec![0; x.len()],
            low: vec![0; x.len()],
            times: vec![1; if block == GROUP { 0 } else { x.len() / 16 }],
            whole: Vec::new(),
            spikes: Vec::new(),
            mixed: vec![false; if block == GROUP { 0 } else { x.len() / block }],
            d: vec![0.0; x.len() / block],
            bsum: vec![0; x.len() / 16],
        };
        #[cfg(target_arch = "x86_64")]
        if simd >= Simd::Avx2 {
            // SAFETY: la CPU tiene AVX2 (comprobado al crear el backend).
            unsafe { quantize_avx2(x, block, &mut act) };
            return act;
        }
        quantize(x, block, &mut act);
        if simd == Simd::None && act.mixed.contains(&true) {
            act.whole = vec![0; x.len()];
            for (b, _) in act.mixed.iter().enumerate().filter(|(_, &mixed)| mixed) {
                for k in b * block..(b + 1) * block {
                    act.whole[k] = act.times[k / 16] * i16::from(act.q[k]) + i16::from(act.low[k]);
                }
            }
        }
        act
    }
}

/// [`quantize`] compilado con AVX2.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn quantize_avx2(x: &[f64], block: usize, act: &mut Q8Activations) {
    quantize(x, block, act)
}

/// El entero más cercano a `v` (los empates, lejos del cero).
///
/// # Safety
/// Debe caber en un `i32`.
#[inline(always)]
unsafe fn nearest(v: f64) -> i32 {
    (v + 0.5f64.copysign(v)).to_int_unchecked::<i32>()
}

/// Los enteros de un grupo, en `qs`: los más cercanos a `x * factor`, que no pasa de
/// 127. En `sums`, las sumas de cada 16.
#[inline(always)]
fn split(xs: &[f64], factor: f64, qs: &mut [i8], sums: &mut [i16]) {
    for ((xs, qs), sum) in xs.chunks_exact(16).zip(qs.chunks_exact_mut(16)).zip(sums) {
        let mut values = [0i32; 16];
        for (slot, x) in values.iter_mut().zip(xs) {
            // SAFETY: no pasa de 127,5.
            *slot = unsafe { nearest(x * factor) };
        }
        for (q, v) in qs.iter_mut().zip(values) {
            *q = v as i8;
        }
        *sum = values.iter().sum::<i32>() as i16;
    }
}

/// Lo que les falta a los enteros de [`split`], en octavos.
#[inline(always)]
fn rest(xs: &[f64], factor: f64, qs: &[i8], low: &mut [i8]) {
    for ((low, x), &q) in low.iter_mut().zip(xs).zip(qs) {
        // SAFETY: no pasa de 4.
        *low = unsafe { nearest((x * factor - f64::from(q)) * 8.0) } as i8;
    }
}

/// Pasa `x` a enteros. Un bloque con algún `NaN` o infinito da `NaN`. Sin saltos
/// dentro de cada 16 valores: el compilador lo vectoriza.
#[inline(always)]
fn quantize(x: &[f64], block: usize, act: &mut Q8Activations) {
    assert!(block % GROUP == 0 && x.len() % block == 0);
    // El máximo de cada grupo, y la suma de todos los valores absolutos.
    let mut peaks = vec![0.0f64; x.len() / GROUP];
    let mut total = [0.0f64; 8];
    for (xs, slot) in x.chunks_exact(GROUP).zip(&mut peaks) {
        let (mut peaks, mut sums) = ([0.0f64; 8], [0.0f64; 8]);
        for xs in xs.chunks_exact(8) {
            for k in 0..8 {
                let size = xs[k].abs();
                peaks[k] = if size > peaks[k] { size } else { peaks[k] };
                sums[k] += size;
            }
        }
        // Una suma finita solo lleva valores finitos.
        let finite = sums.iter().sum::<f64>().is_finite() || xs.iter().all(|v| v.is_finite());
        *slot = if finite {
            peaks.iter().copied().fold(0.0, f64::max)
        } else {
            f64::NAN
        };
        if finite {
            for (total, sum) in total.iter_mut().zip(sums) {
                *total += sum;
            }
        }
    }
    let spike = if block == GROUP { 2.0 * SPIKE } else { SPIKE };
    let limit = spike * total.iter().sum::<f64>() / x.len() as f64;
    let groups = block / GROUP;
    for (b, d) in act.d.iter_mut().enumerate() {
        let first = b * groups;
        let peak = (peaks[first..first + groups].iter()).fold(0.0, |a, &b| if b > a || b.is_nan() { b } else { a });
        let finite = !peaks[first..first + groups].iter().any(|v| v.is_nan());
        // No es finito con ceros, ni con números tan pequeños que dan igual.
        let factor = 127.0 / peak;
        if !finite || !factor.is_finite() {
            *d = if finite { 0.0 } else { f64::NAN };
            continue;
        }
        let mixed = groups > 1 && peak > limit;
        *d = peak / if mixed { TOP } else { 127.0 };
        for g in first..first + groups {
            let values = g * GROUP..(g + 1) * GROUP;
            let (xs, qs, low) = (&x[values.clone()], &mut act.q[values.clone()], &mut act.low[values]);
            let sums = &mut act.bsum[2 * g..2 * (g + 1)];
            let mut fine = peaks[g] > limit;
            if !mixed {
                split(xs, factor, qs, sums);
                if fine {
                    act.spikes.push(g as u32);
                    rest(xs, factor, qs, low);
                }
                continue;
            }
            let size = peaks[g] / peak * TOP;
            let mut times = match size {
                size if size <= 127.0 => 1,
                size if size <= 254.0 => 2,
                size if size <= 508.0 => 4,
                _ => 8,
            };
            fine &= times > 1;
            if fine {
                times = 8;
            }
            split(xs, factor * f64::from(8 / times), qs, sums);
            sums.iter_mut().for_each(|sum| *sum *= times);
            act.times[2 * g..2 * (g + 1)].fill(times);
            if fine {
                act.spikes.push(g as u32);
                rest(xs, factor, qs, low);
                for (sum, low) in sums.iter_mut().zip(low.chunks_exact(16)) {
                    *sum += low.iter().map(|&v| i16::from(v)).sum::<i16>();
                }
            }
        }
        if mixed {
            act.mixed[b] = true;
        }
    }
}

// ------------------------------------------------------------ bloques de 256

/// Las escalas de un bloque de 256: las de cada 16 pesos, en `sc`, y sus
/// mínimos, en `mn`; `d` y `m`, las del bloque, en `f16`. Con `fold`, `m` es
/// igual a `d`.
#[derive(Clone, Copy, Default)]
pub(super) struct QBlock {
    pub(super) d: u16,
    pub(super) m: u16,
    pub(super) fold: bool,
    pub(super) sc: [i16; 16],
    pub(super) mn: [i16; 16],
}

#[inline(always)]
fn half_at(data: &[u8], at: usize) -> f32 {
    half_to_f32(read_u16(data, at))
}

#[inline(always)]
fn read_u32(data: &[u8], at: usize) -> u32 {
    u32::from_le_bytes([data[at], data[at + 1], data[at + 2], data[at + 3]])
}

#[inline(always)]
fn read_u64(data: &[u8], at: usize) -> u64 {
    read_u32(data, at) as u64 | (read_u32(data, at + 4) as u64) << 32
}

/// Las escalas de un bloque de 256 con `BITS` bits por peso. Separa los campos
/// de ocho en ocho bytes, y el paso a 16 bits es de cada CPU: enseguida se van a
/// leer, y solo adelanta las escrituras enteras.
///
/// # Safety
/// La CPU debe tener las instrucciones de `I`.
#[inline(always)]
unsafe fn k_scales<I: Int8, const BITS: usize>(data: &[u8], p: &mut QBlock) {
    /// El mismo byte, ocho veces.
    const fn all(byte: u8) -> u64 {
        0x0101_0101_0101_0101 * byte as u64
    }
    (p.d, p.m, p.fold) = match BITS {
        _ if grid(BITS) => (grids::scale::<BITS>(data), 0, true),
        TABLE => (read_u16(data, 0), 0, true),
        2 => (read_u16(data, 80), read_u16(data, 82), false),
        3 => (read_u16(data, 108), read_u16(data, 108), true),
        4 | 5 => (read_u16(data, 0), read_u16(data, 2), false),
        _ => (read_u16(data, 208), read_u16(data, 208), true),
    };
    match BITS {
        TABLE => I::twice::<32>(table_scales(read_u32(data, 4), read_u16(data, 2)), &mut p.sc),
        _ if grid(BITS) => {
            let scales = grids::scales::<BITS>(data);
            if wide(BITS) {
                I::twice::<0>(scales[0], &mut p.sc);
            } else {
                I::widen::<0>(scales, &mut p.sc);
            }
        }
        2 => {
            // Cuatro bits para la escala y cuatro para el mínimo.
            let (a, b) = (read_u64(data, 0), read_u64(data, 8));
            I::widen::<0>([a & all(15), b & all(15)], &mut p.sc);
            I::widen::<0>([(a >> 4) & all(15), (b >> 4) & all(15)], &mut p.mn);
        }
        3 => {
            // Seis bits: cuatro en ocho bytes, de dos en dos, y los altos, en
            // otros cuatro, de cuatro en cuatro. Valen de -32 a 31.
            let (low, high) = (read_u64(data, 96), read_u32(data, 104));
            let high =
                |at: u32| ((high >> at) & 0x0303_0303) as u64 | (((high >> (at + 2)) & 0x0303_0303) as u64) << 32;
            let first = (low & all(15)) | high(0) << 4;
            let second = ((low >> 4) & all(15)) | high(4) << 4;
            // Restar 32 a seis bits es invertir el sexto y extender el signo.
            let signed = |v: u64| {
                let v = v ^ all(32);
                v | ((v & all(32)) * 6)
            };
            let scales = [signed(first), signed(second)];
            I::widen::<0>(scales, &mut p.sc);
            I::widen::<2>(scales, &mut p.mn);
        }
        4 | 5 => {
            // Ocho escalas y ocho mínimos de seis bits, cada uno para 32 pesos.
            let (a, b, c) = (read_u32(data, 4), read_u32(data, 8), read_u32(data, 12));
            let join = |low: u32, nibbles: u32| {
                let high = (nibbles & 0x0f0f_0f0f) | ((low >> 6) & 0x0303_0303) << 4;
                (low & 0x3f3f_3f3f) as u64 | (high as u64) << 32
            };
            I::twice::<0>(join(a, c), &mut p.sc);
            I::twice::<0>(join(b, c >> 4), &mut p.mn);
        }
        _ => {
            let scales = [read_u64(data, 192), read_u64(data, 200)];
            I::widen::<0>(scales, &mut p.sc);
            I::widen::<5>(scales, &mut p.mn);
        }
    }
}

/// En lugar de los bits por peso, IQ4_NL e IQ4_XS: los cuatro bits de un peso son su
/// lugar en [`IQ4_VALUES`]. Los pesos tienen signo, y no hay mínimos.
pub(super) const TABLE: usize = 0;

/// `true` en IQ1, IQ2 e IQ3, que también van en lugar de los bits por peso: un índice da los
/// tamaños de varios pesos, y los signos van aparte (ver [`grids`]). Los pesos no pasan
/// de 62.
pub(super) const fn grid(bits: usize) -> bool {
    bits >= grids::IQ1_S
}

/// `true` si los pesos salen con signo, y el bloque no lleva mínimos.
pub(super) const fn signed(bits: usize) -> bool {
    bits == TABLE || grid(bits)
}

/// Lo que multiplica a la escala de un bloque de 256.
pub(super) const fn factor(bits: usize) -> f64 {
    if grid(bits) {
        grids::factor(bits)
    } else {
        1.0
    }
}

/// Las ocho escalas de un bloque de IQ4_XS, en un byte cada una y sin restarles 32, con
/// los cuatro bits bajos de todas en `low` y los dos altos en `high`.
#[inline(always)]
fn table_scales(low: u32, high: u16) -> u64 {
    let (mut low, mut high) = (u64::from(low), u64::from(high));
    for (shift, nibbles, pairs) in [
        (16, 0x0000_ffff_0000_ffff, 0x0000_00ff_0000_00ff),
        (8, 0x00ff_00ff_00ff_00ff, 0x000f_000f_000f_000f),
        (4, 0x0f0f_0f0f_0f0f_0f0f, 0x0303_0303_0303_0303),
    ] {
        low = (low | low << shift) & nibbles;
        high = (high | high << (shift + shift / 2)) & pairs;
    }
    low | high << 4
}

/// Dónde están los 32 pesos `s` de un bloque de IQ4_XS: 16 bytes, los cuatro bits bajos
/// de los 16 primeros y los altos de los demás.
pub(super) const fn table_at(s: usize) -> usize {
    8 + 16 * s
}

/// Los 32 pesos de 16 bytes de IQ4_NL o IQ4_XS.
#[inline(always)]
fn table_weights(data: &[u8; 16], out: &mut [u8; 32]) {
    let (low, high) = out.split_at_mut(16);
    for ((low, high), &byte) in low.iter_mut().zip(high).zip(data) {
        *low = IQ4_VALUES[(byte & 0x0f) as usize] as u8;
        *high = IQ4_VALUES[(byte >> 4) as usize] as u8;
    }
}

/// Los signos de un bloque de IQ1, IQ2 o IQ3 (ver [`grids::signs`]); nada en los demás.
///
/// # Safety
/// `data` debe ser un bloque entero.
#[inline(always)]
pub(super) unsafe fn block_signs<const BITS: usize>(data: *const u8) -> [u32; 8] {
    if grid(BITS) {
        // SAFETY: quien llama da un bloque entero.
        grids::signs::<BITS>(std::slice::from_raw_parts(data, large_bytes(BITS)))
    } else {
        [0; 8]
    }
}

/// Los 32 pesos `s` de un bloque de IQ4_XS, IQ1, IQ2 o IQ3, con signo. `signs`, de
/// [`block_signs`].
#[inline(always)]
fn signed_weights<const BITS: usize>(data: &[u8], s: usize, signs: &[u32; 8], out: &mut [u8; 32]) {
    if BITS == TABLE {
        return table_weights(data[table_at(s)..][..16].try_into().unwrap(), out);
    }
    let eights = grids::sizes::<BITS>(data, s).into_iter().zip(signs[s].to_le_bytes());
    for (out, (sizes, signs)) in out.chunks_exact_mut(8).zip(eights) {
        out.copy_from_slice(&grids::with_signs::<BITS>(sizes, signs).to_le_bytes());
    }
}

/// Dónde están 32 pesos seguidos de un bloque de 256. El peso `k` es
/// `(data[low.at + k] >> low.shift) & low.mask`, más
/// `((data[high.at + k] >> high.shift) & high.mask) << high.left`.
#[derive(Clone, Copy)]
pub(super) struct Field {
    at: usize,
    shift: u32,
    mask: u8,
    left: u32,
}

/// Las dos partes de los pesos `32 * s..32 * (s + 1)` de un bloque de 256 con
/// `bits` bits por peso: el número de Q2_K a Q6_K.
#[inline(always)]
pub(super) const fn k_fields(bits: usize, s: usize) -> (Field, Field) {
    const fn field(at: usize, shift: usize, mask: u8, left: u32) -> Field {
        let shift = shift as u32;
        Field { at, shift, mask, left }
    }
    let none = field(0, 0, 0, 0);
    let (half, part) = (s / 4, s % 4);
    match bits {
        2 => (field(16 + 32 * half, 2 * part, 3, 0), none),
        3 => (field(32 + 32 * half, 2 * part, 3, 0), field(0, s, 1, 2)),
        4 => (field(16 + 32 * (s / 2), 4 * (s % 2), 15, 0), none),
        5 => (field(48 + 32 * (s / 2), 4 * (s % 2), 15, 0), field(16, s, 1, 4)),
        _ => (
            field(64 * half + 32 * (part % 2), 4 * (part / 2), 15, 0),
            field(128 + 32 * half, 2 * part, 3, 4),
        ),
    }
}

/// `true` si cada escala vale para 32 pesos seguidos y no para 16.
pub(super) const fn wide(bits: usize) -> bool {
    matches!(
        bits,
        4 | 5 | TABLE | grids::IQ1_S | grids::IQ2_XXS | grids::IQ3_XXS | grids::IQ3_S
    )
}

/// Ejecuta `$body` ocho veces con la constante `$s` de 0 a 7. Con los
/// desplazamientos de [`k_fields`] constantes, el compilador vectoriza.
macro_rules! each_group {
    ($s:ident => $body:block) => {
        each_group!(@ $s $body 0 1 2 3 4 5 6 7)
    };
    (@ $s:ident $body:block $($value:literal)*) => {
        $({
            const $s: usize = $value;
            $body
        })*
    };
}

#[cfg(target_arch = "x86_64")]
pub(super) use each_group;

/// Los 32 pesos de un [`k_fields`], en un byte cada uno. Con `N` mayor que 32, los de
/// `N / 32` filas entrelazadas.
#[inline(always)]
pub(super) fn k_group<const N: usize>((low, high): (Field, Field), data: &[u8], out: &mut [u8; N]) {
    let part = |field: Field| &data[field.at * (N / 32)..][..N];
    let (lows, highs) = (part(low), part(high));
    for ((slot, &a), &b) in out.iter_mut().zip(lows).zip(highs) {
        *slot = ((a >> low.shift) & low.mask) | (((b >> high.shift) & high.mask) << high.left);
    }
}

// ------------------------------------------------------------ bloques de 32

/// Los pesos de un bloque de 32, con signo. `MIN`: el bloque lleva también un
/// mínimo (Q4_1 y Q5_1) y los pesos no son negativos.
#[inline(always)]
fn small_weights<const BITS: usize, const MIN: bool>(data: &[u8], out: &mut [u8; 32]) {
    let data = &data[if MIN { 4 } else { 2 }..];
    if BITS == 8 {
        return out.copy_from_slice(&data[..32]);
    }
    if BITS == TABLE {
        return table_weights(data[..16].try_into().unwrap(), out);
    }
    let bias = small_bias::<BITS, MIN>() as u8;
    let (low, high) = out.split_at_mut(16);
    for ((low, high), &byte) in low
        .iter_mut()
        .zip(high)
        .zip(&data[if BITS == 5 { 4 } else { 0 }..][..16])
    {
        *low = (byte & 0x0f).wrapping_sub(bias);
        *high = (byte >> 4).wrapping_sub(bias);
    }
    if BITS == 5 {
        for (k, slot) in out.iter_mut().enumerate() {
            *slot = slot.wrapping_add(((data[k / 8] >> (k % 8)) & 1) << 4);
        }
    }
}

/// Lo que se resta a los pesos sin signo de un bloque de 32.
const fn small_bias<const BITS: usize, const MIN: bool>() -> i8 {
    match (BITS, MIN) {
        (4, false) => 8,
        (5, false) => 16,
        _ => 0,
    }
}

// ------------------------------------------------------------ una fila

/// Bytes que se piden a la memoria antes de necesitarlos: unas dos veces lo que
/// llega mientras tarda una lectura.
const PREFETCH_BYTES: usize = 4096;

/// Pide los bytes que van [`PREFETCH_BYTES`] después de `data`. Los pesos no
/// caben en la caché y la precarga de la CPU se para en cada página de 4 KiB.
/// Hay que llamarla poco a poco: la CPU solo atiende unas diez a la vez.
#[inline(always)]
pub(super) fn prefetch(data: &[u8]) {
    prefetch_at(data, PREFETCH_BYTES);
}

/// Pide los bytes que van `ahead` después de `data`.
#[inline(always)]
pub(super) fn prefetch_at(data: &[u8], ahead: usize) {
    for at in (0..data.len()).step_by(64) {
        let _ahead = data.as_ptr().wrapping_add(ahead + at);
        // SAFETY: una precarga no lee ni falla con ninguna dirección.
        #[cfg(target_arch = "x86_64")]
        unsafe {
            use std::arch::x86_64::*;
            _mm_prefetch::<_MM_HINT_T0>(_ahead.cast());
        }
        // SAFETY: lo mismo.
        #[cfg(target_arch = "aarch64")]
        unsafe {
            std::arch::asm!("prfm pldl1keep, [{}]", in(reg) _ahead, options(nostack, readonly, preserves_flags));
        }
    }
}

/// La segunda parte de los valores de un bloque de 256.
#[derive(Clone, Copy)]
struct Low<'a> {
    q: *const i8,
    /// Las escalas de los pesos.
    scales: &'a [i16; 16],
    /// Los valores del bloque en [`Q8Activations::whole`], si los hay.
    whole: Option<&'a [i16; 256]>,
}

trait Int8 {
    /// Un registro de sumas parciales de 32 bits.
    type Sums: Copy;

    /// # Safety
    /// La CPU debe tener las instrucciones del nivel.
    unsafe fn zero() -> Self::Sums;

    /// Sumas parciales de `escala * peso * valor` de un bloque de 256 con `BITS`
    /// bits por peso (ver [`k_fields`]); `scales[j]` vale para los 16 pesos `j`.
    /// Y, si se da, más la segunda parte de los valores: en todos los grupos, que los
    /// ceros cuestan menos que un salto que la CPU no acierta.
    ///
    /// # Safety
    /// La CPU debe tener las instrucciones del nivel, `data` el bloque entero, y
    /// `q` y `low`, 256 valores.
    unsafe fn large<const BITS: usize>(
        data: *const u8,
        q: *const i8,
        scales: &[i16; 16],
        low: Option<Low<'_>>,
    ) -> Self::Sums;

    /// [`large`](Self::large) de un bloque con valores atípicos: `times[j]`
    /// multiplica la escala `j` en la primera parte. Aparte, y sin integrarse en la
    /// función de la fila, para no frenar a los demás bloques.
    ///
    /// # Safety
    /// Como en [`large`](Self::large).
    unsafe fn mixed<const BITS: usize>(data: *const u8, q: *const i8, times: &[i16; 16], low: Low<'_>) -> Self::Sums;

    /// Sumas parciales de `mínimo * suma` de un bloque de 256.
    ///
    /// # Safety
    /// La CPU debe tener las instrucciones del nivel.
    unsafe fn minimums(mn: &[i16; 16], sums: &[i16; 16]) -> Self::Sums;

    /// La suma de cada registro.
    ///
    /// # Safety
    /// La CPU debe tener las instrucciones del nivel.
    unsafe fn totals(sums: [Self::Sums; RUN]) -> [i32; RUN];

    /// La suma de cada registro de [`block`](Self::block), ya sin `bias` veces la de
    /// los valores; `sums` son las de cada 16.
    ///
    /// # Safety
    /// La CPU debe tener las instrucciones del nivel.
    #[inline(always)]
    unsafe fn totals_less(parts: [Self::Sums; RUN], _bias: i8, _sums: &[i16; 2 * RUN]) -> [i32; RUN] {
        Self::totals(parts)
    }

    /// [`half_to_f32`] de cada valor.
    ///
    /// # Safety
    /// La CPU debe tener las instrucciones del nivel.
    #[inline(always)]
    unsafe fn halves(bits: [u16; RUN]) -> [f32; RUN] {
        let mut out = [0.0; RUN];
        for (slot, bits) in out.iter_mut().zip(bits) {
            *slot = half_to_f32(bits);
        }
        out
    }

    /// Los productos de `a` y `b`, que deben caber en 16 bits.
    ///
    /// # Safety
    /// La CPU debe tener las instrucciones del nivel.
    #[inline(always)]
    unsafe fn multiply(a: &[i16; 16], b: &[i16; 16], out: &mut [i16; 16]) {
        for ((slot, a), b) in out.iter_mut().zip(a).zip(b) {
            *slot = a * b;
        }
        // Sin esto el compilador puede no guardar el vector y sacar cada escala por
        // separado, y todo el producto tarda un 50 % más.
        std::hint::black_box(out);
    }

    /// Cada byte (con signo) de `bytes`, por `2^LEFT`.
    ///
    /// # Safety
    /// La CPU debe tener las instrucciones del nivel.
    unsafe fn widen<const LEFT: i32>(bytes: [u64; 2], out: &mut [i16; 16]);

    /// Cada byte (sin signo) de `bytes` menos `LESS`, dos veces.
    ///
    /// # Safety
    /// La CPU debe tener las instrucciones del nivel.
    unsafe fn twice<const LESS: i16>(bytes: u64, out: &mut [i16; 16]);

    /// Sumas parciales de `peso * q` del bloque `b` de 32 (ver [`small_weights`]).
    /// Puede usar los pesos sin restarles [`small_bias`]: entonces lo hace
    /// [`totals_less`](Self::totals_less).
    ///
    /// # Safety
    /// La CPU debe tener las instrucciones del nivel, `data` más de `b` bloques y
    /// `q`, 32 valores de cada uno.
    unsafe fn block<const BITS: usize, const MIN: bool>(data: *const u8, q: *const i8, b: usize) -> Self::Sums;
}

/// Bloques de 32 que se suman juntos: cada uno va a una suma parcial.
const RUN: usize = 4;

/// Bytes de un bloque de 32.
pub(super) const fn small_bytes<const BITS: usize, const MIN: bool>() -> usize {
    4 * if BITS == TABLE { 4 } else { BITS } + if MIN { 4 } else { 2 }
}

/// Una fila de una matriz.
pub(super) struct Row<'a> {
    pub(super) dtype: MatrixDtype,
    pub(super) data: &'a [u8],
}

impl Row<'_> {
    /// El producto de la fila por `x`. `simd` debe ser un nivel de esta CPU.
    pub(super) fn dot(&self, simd: Simd, x: &Q8Activations) -> f64 {
        // SAFETY: cada nivel se comprueba al crear el backend.
        match simd {
            #[cfg(target_arch = "x86_64")]
            Simd::Avx2 | Simd::AvxVnni | Simd::Avx512 => unsafe { x86::dot_avx2(self, x) },
            #[cfg(target_arch = "x86_64")]
            Simd::Sse4 => unsafe { x86::dot_sse4(self, x) },
            #[cfg(target_arch = "aarch64")]
            Simd::Dotprod | Simd::I8mm => unsafe { arm::dot_dotprod(self, x) },
            #[cfg(target_arch = "aarch64")]
            Simd::Neon => unsafe { self.dot_with::<arm::Neon<false>>(x) },
            _ => unsafe { self.dot_with::<Portable>(x) },
        }
    }

    /// # Safety
    /// La CPU debe tener las instrucciones de `I`.
    #[inline(always)]
    unsafe fn dot_with<I: Int8>(&self, x: &Q8Activations) -> f64 {
        match self.dtype {
            MatrixDtype::Q2_K => self.large::<I, 2>(x),
            MatrixDtype::Q3_K => self.large::<I, 3>(x),
            MatrixDtype::Q4_K => self.large::<I, 4>(x),
            MatrixDtype::Q5_K => self.large::<I, 5>(x),
            MatrixDtype::Q6_K => self.large::<I, 6>(x),
            MatrixDtype::IQ1_S => self.large::<I, { grids::IQ1_S }>(x),
            MatrixDtype::IQ1_M => self.large::<I, { grids::IQ1_M }>(x),
            MatrixDtype::IQ2_XXS => self.large::<I, { grids::IQ2_XXS }>(x),
            MatrixDtype::IQ2_XS => self.large::<I, { grids::IQ2_XS }>(x),
            MatrixDtype::IQ2_S => self.large::<I, { grids::IQ2_S }>(x),
            MatrixDtype::IQ3_XXS => self.large::<I, { grids::IQ3_XXS }>(x),
            MatrixDtype::IQ3_S => self.large::<I, { grids::IQ3_S }>(x),
            MatrixDtype::IQ4_XS => self.large::<I, TABLE>(x),
            MatrixDtype::Q4_0 => self.small::<I, 4, false>(x),
            MatrixDtype::Q4_1 => self.small::<I, 4, true>(x),
            MatrixDtype::Q5_0 => self.small::<I, 5, false>(x),
            MatrixDtype::Q5_1 => self.small::<I, 5, true>(x),
            MatrixDtype::IQ4_NL => self.small::<I, TABLE, false>(x),
            _ => self.small::<I, 8, false>(x),
        }
    }

    #[inline(always)]
    unsafe fn large<I: Int8, const BITS: usize>(&self, x: &Q8Activations) -> f64 {
        let (count, bytes) = (x.d.len(), self.dtype.block().1);
        assert!(self.data.len() == count * bytes);
        assert!(x.q.len() == 256 * count && x.low.len() == x.q.len() && x.bsum.len() == 16 * count);
        assert!(x.times.len() == 16 * count && x.mixed.len() == count);
        let mut acc = [0.0f64; RUN];
        let mut scales = QBlock::default();
        for first in (0..count).step_by(RUN) {
            let run = first..count.min(first + RUN);
            let (mut d, mut m, mut dx) = ([0u16; RUN], [0u16; RUN], [0.0f64; RUN]);
            for (slot, d) in dx.iter_mut().zip(&x.d[run.clone()]) {
                *slot = d * factor(BITS);
            }
            let mut fold = false;
            // Los bloques que faltan suman ceros.
            let (mut products, mut minimums) = ([I::zero(); RUN], [I::zero(); RUN]);
            for (k, b) in run.enumerate() {
                let data = &self.data[b * bytes..(b + 1) * bytes];
                prefetch(data);
                k_scales::<I, BITS>(data, &mut scales);
                // SAFETY: `data` es un bloque entero, y las longitudes se comprueban
                // arriba.
                let q = x.q.as_ptr().add(256 * b);
                products[k] = if x.mixed[b] {
                    let low = Low {
                        q: x.low.as_ptr().add(256 * b),
                        scales: &scales.sc,
                        whole: x.whole.get(256 * b..256 * (b + 1)).map(|v| v.try_into().unwrap()),
                    };
                    I::mixed::<BITS>(data.as_ptr(), q, x.times[16 * b..16 * b + 16].try_into().unwrap(), low)
                } else {
                    I::large::<BITS>(data.as_ptr(), q, &scales.sc, None)
                };
                if !signed(BITS) {
                    minimums[k] = I::minimums(&scales.mn, x.bsum[16 * b..16 * b + 16].try_into().unwrap());
                }
                (d[k], m[k], fold) = (scales.d, scales.m, scales.fold);
            }
            let (products, minimums) = (I::totals(products), I::totals(minimums));
            let (d, m) = (I::halves(d), I::halves(m));
            if fold {
                for k in 0..RUN {
                    acc[k] += (d[k] as f64 * dx[k]) * (products[k] - minimums[k]) as f64;
                }
            } else {
                for k in 0..RUN {
                    let (d, m) = (d[k] as f64 * dx[k], m[k] as f64 * dx[k]);
                    acc[k] += d * products[k] as f64 - m * minimums[k] as f64;
                }
            }
        }
        (acc[0] + acc[1]) + (acc[2] + acc[3])
    }

    #[inline(always)]
    unsafe fn small<I: Int8, const BITS: usize, const MIN: bool>(&self, x: &Q8Activations) -> f64 {
        let (count, bytes) = (x.d.len(), small_bytes::<BITS, MIN>());
        assert!(self.data.len() == count * bytes && x.q.len() == 32 * count && x.bsum.len() == 2 * count);
        assert!(x.low.len() == x.q.len());
        let (mut acc, mut mins) = ([0.0f64; RUN], 0.0f64);
        let full = count / RUN * RUN;
        for b in (0..full).step_by(RUN) {
            let data = &self.data[b * bytes..(b + RUN) * bytes];
            prefetch(data);
            add_run::<I, BITS, MIN>(data, x, b, &mut acc, &mut mins);
        }
        if full < count {
            // Los últimos, con bloques de ceros detrás: no suman nada.
            let mut data = [0u8; RUN * 36];
            data[..(count - full) * bytes].copy_from_slice(&self.data[full * bytes..]);
            let mut last = Q8Activations {
                q: x.q[32 * full..].to_vec(),
                d: x.d[full..].to_vec(),
                bsum: x.bsum[2 * full..].to_vec(),
                ..Q8Activations::default()
            };
            last.q.resize(32 * RUN, 0);
            last.d.resize(RUN, 0.0);
            last.bsum.resize(2 * RUN, 0);
            add_run::<I, BITS, MIN>(&data[..RUN * bytes], &last, 0, &mut acc, &mut mins);
        }
        let main = mins + ((acc[0] + acc[1]) + (acc[2] + acc[3]));
        if x.spikes.is_empty() {
            return main;
        }
        // La segunda parte, en sus propias sumas: los grupos van de cuatro en
        // cuatro, sin dejar huecos.
        (acc, mins) = ([0.0; RUN], 0.0);
        for spikes in x.spikes.chunks(RUN) {
            let (mut parts, mut sums) = ([I::zero(); RUN], [0i16; 2 * RUN]);
            let (mut d, mut dx, mut minimum) = ([0u16; RUN], [0.0; RUN], [0.0; RUN]);
            for (k, &b) in spikes.iter().enumerate() {
                let b = b as usize;
                let low = &x.low[32 * b..32 * (b + 1)];
                let data = &self.data[b * bytes..(b + 1) * bytes];
                // SAFETY: un bloque y sus 32 valores.
                parts[k] = I::block::<BITS, MIN>(data.as_ptr(), low.as_ptr(), 0);
                sums[2 * k] = low.iter().map(|&v| i16::from(v)).sum();
                (d[k], dx[k]) = (read_u16(data, 0), x.d[b] * 0.125);
                if MIN {
                    minimum[k] = half_at(data, 2) as f64;
                }
            }
            let isum = I::totals_less(parts, small_bias::<BITS, MIN>(), &sums);
            let d = I::halves(d);
            for k in 0..RUN {
                acc[k] += (d[k] as f64 * dx[k]) * isum[k] as f64;
                if MIN {
                    mins += (minimum[k] * dx[k]) * sums[2 * k] as f64;
                }
            }
        }
        main + (mins + ((acc[0] + acc[1]) + (acc[2] + acc[3])))
    }
}

/// Suma [`RUN`] bloques de 32, los de `data` por los de `x` desde el `first`: cada
/// uno, a su suma parcial de `acc`, y sus mínimos, a `mins`.
///
/// # Safety
/// La CPU debe tener las instrucciones de `I`.
#[inline(always)]
unsafe fn add_run<I: Int8, const BITS: usize, const MIN: bool>(
    data: &[u8],
    x: &Q8Activations,
    first: usize,
    acc: &mut [f64; RUN],
    mins: &mut f64,
) {
    let bytes = small_bytes::<BITS, MIN>();
    let q = &x.q[32 * first..32 * (first + RUN)];
    let sums: &[i16; 2 * RUN] = x.bsum[2 * first..2 * (first + RUN)].try_into().unwrap();
    let dx = &x.d[first..first + RUN];
    assert!(data.len() == RUN * bytes);
    // SAFETY: las longitudes se comprueban arriba.
    let parts = [
        I::block::<BITS, MIN>(data.as_ptr(), q.as_ptr(), 0),
        I::block::<BITS, MIN>(data.as_ptr(), q.as_ptr(), 1),
        I::block::<BITS, MIN>(data.as_ptr(), q.as_ptr(), 2),
        I::block::<BITS, MIN>(data.as_ptr(), q.as_ptr(), 3),
    ];
    let isum = I::totals_less(parts, small_bias::<BITS, MIN>(), sums);
    let mut d = [0u16; RUN];
    for (k, d) in d.iter_mut().enumerate() {
        *d = read_u16(data, k * bytes);
    }
    let d = I::halves(d);
    for k in 0..RUN {
        acc[k] += (d[k] as f64 * dx[k]) * isum[k] as f64;
    }
    if MIN {
        for (k, data) in data.chunks_exact(bytes).enumerate() {
            let sum = sums[2 * k] as i32 + sums[2 * k + 1] as i32;
            *mins += (half_at(data, 2) as f64 * dx[k]) * sum as f64;
        }
    }
}

/// Los bytes de un bloque de 256 por bits de los pesos.
pub(super) const fn large_bytes(bits: usize) -> usize {
    match bits {
        TABLE => 136,
        2 => 84,
        3 => 110,
        4 => 144,
        5 => 176,
        6 => 210,
        grids::IQ1_S => 50,
        grids::IQ1_M => 56,
        grids::IQ2_XXS => 66,
        grids::IQ2_XS => 74,
        grids::IQ2_S => 82,
        grids::IQ3_XXS => 98,
        _ => 110,
    }
}

#[cfg(target_arch = "x86_64")]
pub(super) use x86::Avx2;

/// Las sumas en Rust, para cualquier CPU.
struct Portable;

/// La suma de `w * q` de cada mitad. Cada producto cabe en 16 bits, y con tamaños
/// fijos el compilador lo vectoriza.
#[inline(always)]
fn products(w: &[u8; 32], q: &[i8; 32]) -> [i32; 2] {
    let mut all = [0i16; 32];
    for ((slot, &w), &q) in all.iter_mut().zip(w).zip(q) {
        *slot = w as i8 as i16 * q as i16;
    }
    let (low, high) = all.split_at(16);
    let sum = |half: &[i16]| half.iter().map(|&v| v as i32).sum::<i32>();
    [sum(low), sum(high)]
}

/// Los pesos de un bloque de 256. Aparte de las sumas: juntas, el compilador no
/// vectoriza los formatos que tienen los pesos en dos partes.
///
/// # Safety
/// `data` debe ser un bloque entero.
#[inline(never)]
unsafe fn weights_portable<const BITS: usize>(data: *const u8, w: &mut MaybeUninit<[[u8; 32]; 8]>) -> &[[u8; 32]; 8] {
    // SAFETY: lo garantiza quien llama.
    let (signs, data) = (
        block_signs::<BITS>(data),
        std::slice::from_raw_parts(data, large_bytes(BITS)),
    );
    let out = w.as_mut_ptr().cast::<[u8; 32]>();
    each_group!(S => {
        let mut group = [0; 32];
        if signed(BITS) {
            signed_weights::<BITS>(data, S, &signs, &mut group);
        } else {
            k_group(k_fields(BITS, S), data, &mut group);
        }
        // SAFETY: `S < 8`.
        out.add(S).write(group);
    });
    // SAFETY: se han escrito los ocho grupos.
    w.assume_init_ref()
}

/// [`Int8::large`] con los pesos guardados. Van de 0 a 63, y extenderlos con ceros es
/// más rápido que con el signo, como en [`products`].
///
/// # Safety
/// Como en [`Int8::large`].
#[inline(never)]
unsafe fn plain_portable<const BITS: usize>(data: *const u8, q: *const i8, scales: &[i16; 16]) -> i32 {
    let (mut total, mut w) = (0, MaybeUninit::uninit());
    for (s, w) in weights_portable::<BITS>(data, &mut w).iter().enumerate() {
        // SAFETY: `s < 8`, y `q` tiene 256 valores.
        let q = &*q.add(32 * s).cast::<[i8; 32]>();
        let mut all = [0i16; 32];
        for ((slot, &w), &q) in all.iter_mut().zip(w).zip(q) {
            *slot = w as i16 * q as i16;
        }
        let (first, second) = all.split_at(16);
        let sum = |half: &[i16]| half.iter().map(|&v| v as i32).sum::<i32>();
        total += scales[2 * s] as i32 * sum(first) + scales[2 * s + 1] as i32 * sum(second);
    }
    total
}

/// [`Int8::mixed`] con los enteros enteros, que no pasan de 1020.
///
/// # Safety
/// `data` debe ser un bloque entero.
#[inline(never)]
unsafe fn whole_portable<const BITS: usize>(data: *const u8, values: &[i16; 256], scales: &[i16; 16]) -> i32 {
    let (mut total, mut w) = (0, MaybeUninit::uninit());
    for (s, w) in weights_portable::<BITS>(data, &mut w).iter().enumerate() {
        // SAFETY: `s < 8`.
        let values = &*values.as_ptr().add(32 * s).cast::<[i16; 32]>();
        let weight = |k: usize| if signed(BITS) { w[k] as i8 as i32 } else { w[k] as i32 };
        let sum = |at: usize| (at..at + 16).map(|k| weight(k) * values[k] as i32).sum::<i32>();
        total += scales[2 * s] as i32 * sum(0) + scales[2 * s + 1] as i32 * sum(16);
    }
    total
}

impl Int8 for Portable {
    type Sums = i32;

    #[inline(always)]
    unsafe fn zero() -> i32 {
        0
    }

    #[inline(always)]
    unsafe fn mixed<const BITS: usize>(data: *const u8, _: *const i8, _: &[i16; 16], low: Low<'_>) -> i32 {
        // `Q8Activations::new` los guarda si no hay SIMD.
        whole_portable::<BITS>(data, low.whole.unwrap(), low.scales)
    }

    #[inline(always)]
    unsafe fn minimums(mn: &[i16; 16], sums: &[i16; 16]) -> i32 {
        mn.iter().zip(sums).map(|(&m, &s)| m as i32 * s as i32).sum()
    }

    #[inline(always)]
    unsafe fn totals(sums: [i32; RUN]) -> [i32; RUN] {
        sums
    }

    #[inline(always)]
    unsafe fn widen<const LEFT: i32>(bytes: [u64; 2], out: &mut [i16; 16]) {
        let bytes = (bytes[0] as u128 | (bytes[1] as u128) << 64).to_le_bytes();
        *out = bytes.map(|v| (v as i8 as i16) << LEFT);
    }

    #[inline(always)]
    unsafe fn twice<const LESS: i16>(bytes: u64, out: &mut [i16; 16]) {
        let bytes = bytes.to_le_bytes();
        *out = std::array::from_fn(|k| bytes[k / 2] as i16 - LESS);
    }

    #[inline(always)]
    unsafe fn large<const BITS: usize>(data: *const u8, q: *const i8, scales: &[i16; 16], _: Option<Low<'_>>) -> i32 {
        if !wide(BITS) && !signed(BITS) {
            return plain_portable::<BITS>(data, q, scales);
        }
        // Los pesos salen con pocas operaciones: se suman sin guardarlos.
        // SAFETY: quien llama da un bloque entero.
        let signs = block_signs::<BITS>(data);
        let data = std::slice::from_raw_parts(data, large_bytes(BITS));
        let (mut total, mut w) = (0, [0u8; 32]);
        each_group!(S => {
            if signed(BITS) {
                signed_weights::<BITS>(data, S, &signs, &mut w);
            } else {
                k_group(k_fields(BITS, S), data, &mut w);
            }
            // SAFETY: `q` tiene 256 valores.
            let [first, second] = products(&w, &*q.add(32 * S).cast::<[i8; 32]>());
            total += scales[2 * S] as i32 * first + scales[2 * S + 1] as i32 * second;
        });
        total
    }

    #[inline(always)]
    unsafe fn block<const BITS: usize, const MIN: bool>(data: *const u8, q: *const i8, b: usize) -> i32 {
        let bytes = small_bytes::<BITS, MIN>();
        // SAFETY: quien llama da el bloque `b` y sus 32 valores.
        let data = std::slice::from_raw_parts(data.add(b * bytes), bytes);
        let q = &*q.add(32 * b).cast::<[i8; 32]>();
        let mut w = [0u8; 32];
        small_weights::<BITS, MIN>(data, &mut w);
        let [low, high] = products(&w, q);
        low + high
    }
}

/// AVX2 y SSE4.1.
#[cfg(target_arch = "x86_64")]
mod x86 {
    use super::*;
    use std::arch::x86_64::*;

    /// # Safety
    /// La CPU debe tener AVX2 y F16C.
    #[target_feature(enable = "avx2,f16c")]
    pub(super) unsafe fn dot_avx2(row: &Row<'_>, x: &Q8Activations) -> f64 {
        row.dot_with::<Avx2>(x)
    }

    /// # Safety
    /// La CPU debe tener SSSE3 y SSE4.1.
    #[target_feature(enable = "ssse3,sse4.1")]
    pub(super) unsafe fn dot_sse4(row: &Row<'_>, x: &Q8Activations) -> f64 {
        row.dot_with::<Sse4>(x)
    }

    /// Un registro de 128 o 256 bits con las operaciones que hacen falta.
    macro_rules! weights {
        ($load:ident, $set8:ident, $and:ident, $or:ident, $srl:ident, $sll:ident, $vector:ty) => {
            /// Los pesos de un [`k_fields`], desde el peso `skip`.
            #[inline(always)]
            unsafe fn weights((low, high): (Field, Field), data: *const u8, skip: usize) -> $vector {
                // SAFETY: los dos tramos de 32 bytes están en el bloque.
                let value = $srl(
                    $load(data.add(low.at + skip).cast()),
                    _mm_cvtsi32_si128(low.shift as i32),
                );
                let value = $and(value, $set8(low.mask as i8));
                if high.mask == 0 {
                    return value;
                }
                let bits = $load(data.add(high.at + skip).cast());
                let bits = if high.shift > high.left {
                    $srl(bits, _mm_cvtsi32_si128((high.shift - high.left) as i32))
                } else {
                    $sll(bits, _mm_cvtsi32_si128((high.left - high.shift) as i32))
                };
                $or(value, $and(bits, $set8((high.mask << high.left) as i8)))
            }
        };
    }

    pub(in crate::accel) struct Avx2;

    impl Avx2 {
        /// Los 32 pesos de 16 bytes de IQ4_NL o IQ4_XS.
        #[inline(always)]
        pub(super) unsafe fn table(data: *const u8) -> __m256i {
            // SAFETY: 16 bytes cada uno.
            let values = _mm256_broadcastsi128_si256(_mm_loadu_si128(IQ4_VALUES.as_ptr().cast()));
            let packed = _mm_loadu_si128(data.cast());
            let places = _mm256_set_m128i(_mm_srli_epi16::<4>(packed), packed);
            _mm256_shuffle_epi8(values, _mm256_and_si256(places, _mm256_set1_epi8(15)))
        }

        /// [`block_signs`], con los de los ocho grupos a la vez. En IQ1, lo que hay que sumar a
        /// los tamaños de cada ocho pesos, en un byte: -7 o -9.
        ///
        /// # Safety
        /// La CPU debe tener AVX2, y `data`, el bloque entero.
        #[inline(always)]
        pub(in crate::accel) unsafe fn signs<const BITS: usize>(data: *const u8) -> [u32; 8] {
            if grids::ternary(BITS) {
                // SAFETY: los dos bloques llegan a los 16 bytes que se leen.
                let at = if BITS == grids::IQ1_S { 34 } else { 32 };
                let both = _mm256_cvtepu16_epi32(_mm_loadu_si128(data.add(at).cast()));
                // El byte de cada bit, y el bit.
                let (bytes, bit) = if BITS == grids::IQ1_S {
                    (0x0101_0101, 0x8080_8080u32)
                } else {
                    (0x0101_0000, 0x8008_8008)
                };
                let each = _mm256_broadcastsi128_si256(_mm_add_epi32(
                    _mm_set1_epi32(bytes),
                    _mm_set_epi32(0x0c0c_0c0c, 0x0808_0808, 0x0404_0404, 0),
                ));
                let bit = _mm256_set1_epi32(bit as i32);
                let bits = _mm256_and_si256(_mm256_shuffle_epi8(both, each), bit);
                let negative = _mm256_cmpeq_epi8(bits, bit);
                let less = _mm256_add_epi8(_mm256_set1_epi8(-7), _mm256_add_epi8(negative, negative));
                let mut out = [0; 8];
                _mm256_storeu_si256(out.as_mut_ptr().cast(), less);
                return out;
            }
            if !matches!(BITS, grids::IQ2_XXS | grids::IQ2_XS | grids::IQ3_XXS) {
                return block_signs::<BITS>(data);
            }
            let field = |v: __m256i, mask: i32| _mm256_and_si256(v, _mm256_set1_epi32(mask));
            let or = |a: __m256i, b: __m256i| _mm256_or_si256(a, b);
            // SAFETY: los tres bloques llegan a los bytes que se leen.
            let load = |at: usize| _mm256_loadu_si256(data.add(at).cast());
            let (x, y) = if BITS == grids::IQ3_XXS {
                (load(66), load(66))
            } else {
                // De cada ocho bytes, los cuatro bajos y los cuatro altos.
                let (x, y) = (_mm256_castsi256_ps(load(2)), _mm256_castsi256_ps(load(34)));
                let low = _mm256_castps_si256(_mm256_shuffle_ps::<0b10_00_10_00>(x, y));
                let high = _mm256_castps_si256(_mm256_shuffle_ps::<0b11_01_11_01>(x, y));
                let order = |v: __m256i| _mm256_permute4x64_epi64::<0b11_01_10_00>(v);
                (order(low), order(high))
            };
            // Siete signos en cada byte.
            let sevens = if BITS == grids::IQ2_XS {
                // Los altos de cada 16 bits: los de `x`, a los dos bytes bajos.
                let (x, y) = (_mm256_srli_epi16::<9>(x), _mm256_srli_epi16::<9>(y));
                let bytes = _mm256_packus_epi16(x, y);
                // Dentro de cada mitad quedan los cuatro pares de `x` y los de `y`.
                _mm256_unpacklo_epi16(bytes, _mm256_unpackhi_epi64(bytes, bytes))
            } else {
                let low = or(field(y, 0x7f), field(_mm256_slli_epi32::<1>(y), 0x7f00));
                let high = or(
                    field(_mm256_slli_epi32::<2>(y), 0x7f_0000),
                    field(_mm256_slli_epi32::<3>(y), 0x7f00_0000),
                );
                or(low, high)
            };
            // El octavo es su paridad: la de los cuatro bits altos y la de los bajos.
            let parity = _mm256_broadcastsi128_si256(_mm_set_epi64x(
                0x0080_8000_8000_0080u64 as i64,
                0x8000_0080_0080_8000u64 as i64,
            ));
            let nibble = |v: __m256i| _mm256_and_si256(v, _mm256_set1_epi8(15));
            let odd = _mm256_xor_si256(nibble(sevens), nibble(_mm256_srli_epi16::<4>(sevens)));
            let signs = or(sevens, _mm256_shuffle_epi8(parity, odd));
            let mut out = [0; 8];
            _mm256_storeu_si256(out.as_mut_ptr().cast(), signs);
            out
        }

        /// Los tamaños de los 32 pesos `s` de un bloque con pesos con signo, y el signo:
        /// un byte negativo o no.
        ///
        /// # Safety
        /// La CPU debe tener AVX2, y `data`, el bloque entero. `signs`, de [`block_signs`].
        #[inline(always)]
        pub(in crate::accel) unsafe fn sizes<const BITS: usize>(
            data: *const u8,
            s: usize,
            signs: u32,
        ) -> (__m256i, __m256i) {
            if BITS == TABLE {
                let w = Self::table(data.add(table_at(s)));
                return (_mm256_abs_epi8(w), w);
            }
            let data = std::slice::from_raw_parts(data, large_bytes(BITS));
            let sizes = grids::sizes::<BITS>(data, s);
            let [a, b, c, d] = sizes.map(|v| v as i64);
            let sizes = _mm256_set_epi64x(d, c, b, a);
            // Cada byte de `signs`, a ocho.
            let bytes = _mm256_set_epi64x(0x0303_0303_0303_0303, 0x0202_0202_0202_0202, 0x0101_0101_0101_0101, 0);
            let signs = _mm256_shuffle_epi8(_mm256_set1_epi32(signs as i32), bytes);
            if grids::ternary(BITS) {
                let w = _mm256_add_epi8(sizes, signs);
                return (_mm256_abs_epi8(w), w);
            }
            let bit = _mm256_set1_epi64x(0x8040_2010_0804_0201u64 as i64);
            let negative = _mm256_cmpeq_epi8(_mm256_and_si256(signs, bit), bit);
            (sizes, _mm256_or_si256(negative, _mm256_set1_epi8(1)))
        }

        weights!(
            _mm256_loadu_si256,
            _mm256_set1_epi8,
            _mm256_and_si256,
            _mm256_or_si256,
            _mm256_srl_epi16,
            _mm256_sll_epi16,
            __m256i
        );
    }

    /// La suma de los ocho `i32` de cada registro.
    #[inline(always)]
    unsafe fn totals_avx2(v: [__m256i; RUN]) -> __m128i {
        let all = _mm256_hadd_epi32(_mm256_hadd_epi32(v[0], v[1]), _mm256_hadd_epi32(v[2], v[3]));
        _mm_add_epi32(_mm256_castsi256_si128(all), _mm256_extracti128_si256::<1>(all))
    }

    /// La suma de los cuatro `i32` de cada registro.
    #[inline(always)]
    unsafe fn totals_sse4(v: [__m128i; RUN]) -> __m128i {
        _mm_hadd_epi32(_mm_hadd_epi32(v[0], v[1]), _mm_hadd_epi32(v[2], v[3]))
    }

    /// `-bias` por la suma de los valores de cada bloque de 32.
    #[inline(always)]
    unsafe fn excess(bias: i8, sums: &[i16; 2 * RUN]) -> __m128i {
        // SAFETY: ocho sumas.
        let sums = _mm_loadu_si128(sums.as_ptr().cast());
        _mm_madd_epi16(sums, _mm_set1_epi16(-i16::from(bias)))
    }

    #[inline(always)]
    unsafe fn array(v: __m128i) -> [i32; RUN] {
        let mut out = [0; RUN];
        // SAFETY: `out` tiene 16 bytes.
        _mm_storeu_si128(out.as_mut_ptr().cast(), v);
        out
    }

    /// # Safety
    /// La CPU debe tener las instrucciones; lo demás, como en [`Int8::large`].
    #[inline]
    #[target_feature(enable = "avx2,f16c")]
    unsafe fn mixed_avx2<const BITS: usize>(data: *const u8, q: *const i8, times: &[i16; 16], low: Low<'_>) -> __m256i {
        let mut scales = [0; 16];
        Avx2::multiply(low.scales, times, &mut scales);
        Avx2::large::<BITS>(data, q, &scales, Some(low))
    }

    impl Int8 for Avx2 {
        type Sums = __m256i;

        #[inline(always)]
        unsafe fn zero() -> __m256i {
            _mm256_setzero_si256()
        }

        #[inline(always)]
        unsafe fn widen<const LEFT: i32>(bytes: [u64; 2], out: &mut [i16; 16]) {
            let bytes = _mm_set_epi64x(bytes[1] as i64, bytes[0] as i64);
            // SAFETY: `out` tiene 32 bytes.
            _mm256_storeu_si256(
                out.as_mut_ptr().cast(),
                _mm256_slli_epi16::<LEFT>(_mm256_cvtepi8_epi16(bytes)),
            );
        }

        #[inline(always)]
        unsafe fn twice<const LESS: i16>(bytes: u64, out: &mut [i16; 16]) {
            let both = _mm256_cvtepu8_epi32(_mm_cvtsi64_si128(bytes as i64));
            // SAFETY: `out` tiene 32 bytes.
            _mm256_storeu_si256(
                out.as_mut_ptr().cast(),
                _mm256_sub_epi16(
                    _mm256_or_si256(both, _mm256_slli_epi32::<16>(both)),
                    _mm256_set1_epi16(LESS),
                ),
            );
        }

        #[inline(always)]
        unsafe fn multiply(a: &[i16; 16], b: &[i16; 16], out: &mut [i16; 16]) {
            // SAFETY: 32 bytes cada uno.
            let (a, b) = (
                _mm256_loadu_si256(a.as_ptr().cast()),
                _mm256_loadu_si256(b.as_ptr().cast()),
            );
            _mm256_storeu_si256(out.as_mut_ptr().cast(), _mm256_mullo_epi16(a, b));
            // Como en la de arriba.
            std::hint::black_box(out);
        }

        #[inline(always)]
        unsafe fn mixed<const BITS: usize>(data: *const u8, q: *const i8, times: &[i16; 16], low: Low<'_>) -> __m256i {
            mixed_avx2::<BITS>(data, q, times, low)
        }

        #[inline(always)]
        unsafe fn minimums(mn: &[i16; 16], sums: &[i16; 16]) -> __m256i {
            // SAFETY: 32 bytes cada uno.
            let mn = _mm256_loadu_si256(mn.as_ptr().cast());
            _mm256_madd_epi16(mn, _mm256_loadu_si256(sums.as_ptr().cast()))
        }

        #[inline(always)]
        unsafe fn totals(sums: [__m256i; RUN]) -> [i32; RUN] {
            array(totals_avx2(sums))
        }

        #[inline(always)]
        unsafe fn totals_less(parts: [__m256i; RUN], bias: i8, sums: &[i16; 2 * RUN]) -> [i32; RUN] {
            array(_mm_add_epi32(totals_avx2(parts), excess(bias, sums)))
        }

        #[inline(always)]
        unsafe fn halves(bits: [u16; RUN]) -> [f32; RUN] {
            let bits = bits.map(|bits| bits as u64);
            let bits = bits[0] | bits[1] << 16 | bits[2] << 32 | bits[3] << 48;
            let mut out = [0.0; RUN];
            // SAFETY: `out` tiene 16 bytes.
            _mm_storeu_ps(out.as_mut_ptr(), _mm_cvtph_ps(_mm_cvtsi64_si128(bits as i64)));
            out
        }

        #[inline(always)]
        unsafe fn large<const BITS: usize>(
            data: *const u8,
            q: *const i8,
            scales: &[i16; 16],
            low: Option<Low<'_>>,
        ) -> __m256i {
            // Del par de escalas (a, b): ocho `a` y ocho `b`.
            let spread = _mm256_broadcastsi128_si256(_mm_set1_epi16(0x0100));
            let spread = _mm256_add_epi8(spread, _mm256_set_m128i(_mm_set1_epi8(2), _mm_setzero_si128()));
            let mut sum = _mm256_setzero_si256();
            let signs = Self::signs::<BITS>(data);
            each_group!(S => {
                let (size, sign) = if signed(BITS) {
                    Self::sizes::<BITS>(data, S, signs[S])
                } else {
                    let w = Self::weights(k_fields(BITS, S), data, 0);
                    (w, w)
                };
                macro_rules! add {
                    ($q:expr, $scales:expr) => {{
                    // SAFETY: `$q` tiene 256 valores y `$scales`, 16.
                    let values = _mm256_loadu_si256($q.add(32 * S).cast());
                    let scale = _mm256_set1_epi32($scales.as_ptr().add(2 * S).cast::<i32>().read_unaligned());
                    let scale = if wide(BITS) { scale } else { _mm256_shuffle_epi8(scale, spread) };
                    // El signo de los pesos, a los valores.
                    let values = if signed(BITS) { _mm256_sign_epi8(values, sign) } else { values };
                    sum = _mm256_add_epi32(sum, _mm256_madd_epi16(_mm256_maddubs_epi16(size, values), scale));
                    }};
                }
                add!(q, scales);
                if let Some(low) = low {
                    add!(low.q, low.scales);
                }
            });
            sum
        }

        #[inline(always)]
        unsafe fn block<const BITS: usize, const MIN: bool>(data: *const u8, q: *const i8, b: usize) -> __m256i {
            let (ones, from) = (_mm256_set1_epi16(1), if MIN { 4 } else { 2 });
            // SAFETY: el bloque `b` está en `data`, y sus valores, en `q`.
            let data = data.add(b * small_bytes::<BITS, MIN>() + from);
            let x = _mm256_loadu_si256(q.add(32 * b).cast());
            if BITS == 8 || BITS == TABLE {
                let w = if BITS == 8 {
                    _mm256_loadu_si256(data.cast())
                } else {
                    Self::table(data)
                };
                let pairs = _mm256_maddubs_epi16(_mm256_abs_epi8(w), _mm256_sign_epi8(x, w));
                return _mm256_madd_epi16(pairs, ones);
            }
            let packed = _mm_loadu_si128(data.add(if BITS == 5 { 4 } else { 0 }).cast());
            let w = _mm256_set_m128i(_mm_srli_epi16::<4>(packed), packed);
            let mut w = _mm256_and_si256(w, _mm256_set1_epi8(15));
            if BITS == 5 {
                // Cada bit, a todos los de su byte.
                let bits = _mm256_set1_epi32(data.cast::<i32>().read_unaligned());
                let bytes = _mm256_set_epi64x(0x0303_0303_0303_0303, 0x0202_0202_0202_0202, 0x0101_0101_0101_0101, 0);
                let bit = _mm256_set1_epi64x(0x8040_2010_0804_0201u64 as i64);
                let bits = _mm256_and_si256(_mm256_shuffle_epi8(bits, bytes), bit);
                let bits = _mm256_and_si256(_mm256_cmpeq_epi8(bits, bit), _mm256_set1_epi8(16));
                w = _mm256_or_si256(w, bits);
            }
            _mm256_madd_epi16(_mm256_maddubs_epi16(w, x), ones)
        }
    }

    /// 16 en cada byte cuyo bit, de los de `bits` desde el byte `from`, es uno.
    #[inline(always)]
    unsafe fn spread(bits: __m128i, from: i8) -> __m128i {
        let bit = _mm_set1_epi64x(0x8040_2010_0804_0201u64 as i64);
        let bytes = _mm_unpacklo_epi64(_mm_set1_epi8(from), _mm_set1_epi8(from + 1));
        let bits = _mm_and_si128(_mm_shuffle_epi8(bits, bytes), bit);
        _mm_and_si128(_mm_cmpeq_epi8(bits, bit), _mm_set1_epi8(16))
    }

    struct Sse4;

    impl Sse4 {
        /// Los 32 pesos de 16 bytes de IQ4_NL o IQ4_XS.
        #[inline(always)]
        unsafe fn table(data: *const u8) -> (__m128i, __m128i) {
            // SAFETY: 16 bytes cada uno.
            let values = _mm_loadu_si128(IQ4_VALUES.as_ptr().cast());
            let (packed, nibble) = (_mm_loadu_si128(data.cast()), _mm_set1_epi8(15));
            let (low, high) = (packed, _mm_srli_epi16::<4>(packed));
            (
                _mm_shuffle_epi8(values, _mm_and_si128(low, nibble)),
                _mm_shuffle_epi8(values, _mm_and_si128(high, nibble)),
            )
        }

        /// Los tamaños de los 32 pesos `s` de un bloque con pesos con signo, y los signos:
        /// un byte negativo o no.
        #[inline(always)]
        unsafe fn sizes<const BITS: usize>(data: *const u8, s: usize, signs: u32) -> ([__m128i; 2], [__m128i; 2]) {
            if BITS == TABLE {
                let (w, v) = Self::table(data.add(table_at(s)));
                return ([_mm_abs_epi8(w), _mm_abs_epi8(v)], [w, v]);
            }
            // SAFETY: quien llama da un bloque entero.
            let data = std::slice::from_raw_parts(data, large_bytes(BITS));
            let sizes = grids::sizes::<BITS>(data, s);
            let [a, b, c, d] = sizes.map(|v| v as i64);
            let signs = _mm_cvtsi32_si128(signs as i32);
            let sizes = [_mm_set_epi64x(b, a), _mm_set_epi64x(d, c)];
            // `spread` da 16 donde es negativo.
            if grids::ternary(BITS) {
                // Menos 7, o menos 9.
                let less = |from: i8| _mm_add_epi8(_mm_set1_epi8(7), _mm_srli_epi16::<3>(spread(signs, from)));
                let (w, v) = (_mm_sub_epi8(sizes[0], less(0)), _mm_sub_epi8(sizes[1], less(2)));
                return ([_mm_abs_epi8(w), _mm_abs_epi8(v)], [w, v]);
            }
            let sign = |from: i8| _mm_sub_epi8(_mm_set1_epi8(8), spread(signs, from));
            (sizes, [sign(0), sign(2)])
        }

        weights!(
            _mm_loadu_si128,
            _mm_set1_epi8,
            _mm_and_si128,
            _mm_or_si128,
            _mm_srl_epi16,
            _mm_sll_epi16,
            __m128i
        );
    }

    /// # Safety
    /// La CPU debe tener las instrucciones; lo demás, como en [`Int8::large`].
    #[inline]
    #[target_feature(enable = "ssse3,sse4.1")]
    unsafe fn mixed_sse4<const BITS: usize>(data: *const u8, q: *const i8, times: &[i16; 16], low: Low<'_>) -> __m128i {
        let mut scales = [0; 16];
        Sse4::multiply(low.scales, times, &mut scales);
        Sse4::large::<BITS>(data, q, &scales, Some(low))
    }

    impl Int8 for Sse4 {
        type Sums = __m128i;

        #[inline(always)]
        unsafe fn zero() -> __m128i {
            _mm_setzero_si128()
        }

        #[inline(always)]
        unsafe fn widen<const LEFT: i32>(bytes: [u64; 2], out: &mut [i16; 16]) {
            let out = out.as_mut_ptr().cast::<__m128i>();
            for (k, bytes) in bytes.into_iter().enumerate() {
                let value = _mm_cvtepi8_epi16(_mm_cvtsi64_si128(bytes as i64));
                // SAFETY: `out` tiene dos registros.
                _mm_storeu_si128(out.add(k), _mm_slli_epi16::<LEFT>(value));
            }
        }

        #[inline(always)]
        unsafe fn twice<const LESS: i16>(bytes: u64, out: &mut [i16; 16]) {
            let (out, v) = (
                out.as_mut_ptr().cast::<__m128i>(),
                _mm_cvtepu8_epi16(_mm_cvtsi64_si128(bytes as i64)),
            );
            // SAFETY: `out` tiene dos registros.
            let v = _mm_sub_epi16(v, _mm_set1_epi16(LESS));
            _mm_storeu_si128(out, _mm_unpacklo_epi16(v, v));
            _mm_storeu_si128(out.add(1), _mm_unpackhi_epi16(v, v));
        }

        #[inline(always)]
        unsafe fn multiply(a: &[i16; 16], b: &[i16; 16], out: &mut [i16; 16]) {
            let (a, b) = (a.as_ptr().cast::<__m128i>(), b.as_ptr().cast::<__m128i>());
            for k in 0..2 {
                // SAFETY: dos registros cada uno.
                let value = _mm_mullo_epi16(_mm_loadu_si128(a.add(k)), _mm_loadu_si128(b.add(k)));
                _mm_storeu_si128(out.as_mut_ptr().cast::<__m128i>().add(k), value);
            }
            // Como en la de arriba.
            std::hint::black_box(out);
        }

        #[inline(always)]
        unsafe fn mixed<const BITS: usize>(data: *const u8, q: *const i8, times: &[i16; 16], low: Low<'_>) -> __m128i {
            mixed_sse4::<BITS>(data, q, times, low)
        }

        #[inline(always)]
        unsafe fn minimums(mn: &[i16; 16], sums: &[i16; 16]) -> __m128i {
            let (mn, sums) = (mn.as_ptr().cast::<__m128i>(), sums.as_ptr().cast::<__m128i>());
            // SAFETY: 32 bytes cada uno.
            let low = _mm_madd_epi16(_mm_loadu_si128(mn), _mm_loadu_si128(sums));
            let high = _mm_madd_epi16(_mm_loadu_si128(mn.add(1)), _mm_loadu_si128(sums.add(1)));
            _mm_add_epi32(low, high)
        }

        #[inline(always)]
        unsafe fn totals(sums: [__m128i; RUN]) -> [i32; RUN] {
            array(totals_sse4(sums))
        }

        #[inline(always)]
        unsafe fn totals_less(parts: [__m128i; RUN], bias: i8, sums: &[i16; 2 * RUN]) -> [i32; RUN] {
            array(_mm_add_epi32(totals_sse4(parts), excess(bias, sums)))
        }

        #[inline(always)]
        unsafe fn large<const BITS: usize>(
            data: *const u8,
            q: *const i8,
            scales: &[i16; 16],
            low: Option<Low<'_>>,
        ) -> __m128i {
            let mut sum = _mm_setzero_si128();
            let signs = block_signs::<BITS>(data);
            each_group!(S => {
                let (sizes, sign) = if signed(BITS) {
                    Self::sizes::<BITS>(data, S, signs[S])
                } else {
                    let fields = k_fields(BITS, S);
                    let w = [Self::weights(fields, data, 0), Self::weights(fields, data, 16)];
                    (w, w)
                };
                macro_rules! add {
                    ($q:expr, $scales:expr) => {{
                    // SAFETY: `$q` tiene 256 valores.
                    let (x, y) = (_mm_loadu_si128($q.add(32 * S).cast()), _mm_loadu_si128($q.add(32 * S + 16).cast()));
                    // El signo de los pesos, a los valores.
                    let (x, y) = if signed(BITS) { (_mm_sign_epi8(x, sign[0]), _mm_sign_epi8(y, sign[1])) } else { (x, y) };
                    let (low, high) = (_mm_maddubs_epi16(sizes[0], x), _mm_maddubs_epi16(sizes[1], y));
                    let (a, b) = (_mm_set1_epi16($scales[2 * S]), _mm_set1_epi16($scales[2 * S + 1]));
                    if wide(BITS) && BITS != TABLE {
                        // Cuatro productos de 62 * 127 caben en 16 bits.
                        sum = _mm_add_epi32(sum, _mm_madd_epi16(_mm_add_epi16(low, high), a));
                    } else {
                        sum = _mm_add_epi32(sum, _mm_madd_epi16(low, a));
                        sum = _mm_add_epi32(sum, _mm_madd_epi16(high, b));
                    }
                    }};
                }
                add!(q, scales);
                if let Some(low) = low {
                    add!(low.q, low.scales);
                }
            });
            sum
        }

        #[inline(always)]
        unsafe fn block<const BITS: usize, const MIN: bool>(data: *const u8, q: *const i8, b: usize) -> __m128i {
            let (ones, from) = (_mm_set1_epi16(1), if MIN { 4 } else { 2 });
            // SAFETY: el bloque `b` está en `data`, y sus valores, en `q`.
            let data = data.add(b * small_bytes::<BITS, MIN>() + from);
            let (x, y) = (
                _mm_loadu_si128(q.add(32 * b).cast()),
                _mm_loadu_si128(q.add(32 * b + 16).cast()),
            );
            if BITS == 8 || BITS == TABLE {
                let (w, v) = if BITS == 8 {
                    (_mm_loadu_si128(data.cast()), _mm_loadu_si128(data.add(16).cast()))
                } else {
                    Self::table(data)
                };
                let low = _mm_maddubs_epi16(_mm_abs_epi8(w), _mm_sign_epi8(x, w));
                let high = _mm_maddubs_epi16(_mm_abs_epi8(v), _mm_sign_epi8(y, v));
                return _mm_add_epi32(_mm_madd_epi16(low, ones), _mm_madd_epi16(high, ones));
            }
            let nibble = _mm_set1_epi8(15);
            let packed = _mm_loadu_si128(data.add(if BITS == 5 { 4 } else { 0 }).cast());
            let mut low = _mm_and_si128(packed, nibble);
            let mut high = _mm_and_si128(_mm_srli_epi16::<4>(packed), nibble);
            if BITS == 5 {
                // Cada bit, a todos los de su byte.
                let bits = _mm_cvtsi32_si128(data.cast::<i32>().read_unaligned());
                (low, high) = (_mm_or_si128(low, spread(bits, 0)), _mm_or_si128(high, spread(bits, 2)));
            }
            let pairs = _mm_add_epi16(_mm_maddubs_epi16(low, x), _mm_maddubs_epi16(high, y));
            _mm_madd_epi16(pairs, ones)
        }
    }
}

#[cfg(target_arch = "aarch64")]
pub(super) use arm::{k_row, pack_large, pack_small, sdot};

/// NEON, con `sdot` si la CPU la tiene (`DOT`).
#[cfg(target_arch = "aarch64")]
mod arm {
    use super::*;
    use std::arch::aarch64::*;

    /// # Safety
    /// La CPU debe tener las instrucciones `dotprod`.
    #[target_feature(enable = "neon,dotprod")]
    pub(super) unsafe fn dot_dotprod(row: &Row<'_>, x: &Q8Activations) -> f64 {
        row.dot_with::<Neon<true>>(x)
    }

    /// `sum` más los productos de cada cuatro bytes. En ensamblador: Rust 1.75
    /// no tiene estable su intrínseco.
    #[inline]
    #[target_feature(enable = "neon,dotprod")]
    pub(in crate::accel) unsafe fn sdot(mut sum: int32x4_t, a: int8x16_t, b: int8x16_t) -> int32x4_t {
        std::arch::asm!(
            "sdot {0:v}.4s, {1:v}.16b, {2:v}.16b",
            inout(vreg) sum, in(vreg) a, in(vreg) b,
            options(pure, nomem, nostack, preserves_flags),
        );
        sum
    }

    pub(super) struct Neon<const DOT: bool>;

    impl<const DOT: bool> Neon<DOT> {
        /// Los pesos de un [`k_fields`], desde el peso `skip`.
        #[inline(always)]
        unsafe fn weights((low, high): (Field, Field), data: *const u8, skip: usize) -> int8x16_t {
            // SAFETY: los dos tramos de 32 bytes están en el bloque. Un
            // desplazamiento negativo va a la derecha.
            let value = vshlq_u8(vld1q_u8(data.add(low.at + skip)), vdupq_n_s8(-(low.shift as i8)));
            let value = vandq_u8(value, vdupq_n_u8(low.mask));
            if high.mask == 0 {
                return vreinterpretq_s8_u8(value);
            }
            let bits = vld1q_u8(data.add(high.at + skip));
            let bits = vshlq_u8(bits, vdupq_n_s8(high.left as i8 - high.shift as i8));
            let bits = vandq_u8(bits, vdupq_n_u8(high.mask << high.left));
            vreinterpretq_s8_u8(vorrq_u8(value, bits))
        }

        /// Los 32 pesos `s` de un bloque de 256. `signs`, de [`block_signs`].
        #[inline(always)]
        unsafe fn group<const BITS: usize>(data: *const u8, s: usize, signs: &[u32; 8]) -> (int8x16_t, int8x16_t) {
            if BITS == TABLE {
                return table(data.add(table_at(s)));
            }
            if grid(BITS) {
                // SAFETY: quien llama da un bloque entero.
                let data = std::slice::from_raw_parts(data, large_bytes(BITS));
                let sizes = grids::sizes::<BITS>(data, s);
                let signs = signs[s].to_le_bytes();
                let half = |k: usize| {
                    let sizes = vcombine_s8(vcreate_s8(sizes[k]), vcreate_s8(sizes[k + 1]));
                    let bit = vreinterpretq_u8_u64(vdupq_n_u64(0x8040_2010_0804_0201));
                    let bits = vcombine_u8(vdup_n_u8(signs[k]), vdup_n_u8(signs[k + 1]));
                    let negative = vreinterpretq_s8_u8(vtstq_u8(bits, bit));
                    if grids::ternary(BITS) {
                        // Menos 7, o menos 9.
                        return vaddq_s8(vaddq_s8(sizes, vdupq_n_s8(-7)), vaddq_s8(negative, negative));
                    }
                    vsubq_s8(veorq_s8(sizes, negative), negative)
                };
                return (half(0), half(2));
            }
            let fields = k_fields(BITS, s);
            (Self::weights(fields, data, 0), Self::weights(fields, data, 16))
        }

        /// Cuatro sumas parciales de `w * x` y `v * y`. Sin `sdot`, `SMALL` dice
        /// que cuatro productos caben en 16 bits; si no, solo dos.
        #[inline(always)]
        unsafe fn pair<const SMALL: bool>(w: int8x16_t, x: int8x16_t, v: int8x16_t, y: int8x16_t) -> int32x4_t {
            if DOT {
                return sdot(sdot(vdupq_n_s32(0), w, x), v, y);
            }
            let first = vmlal_high_s8(vmull_s8(vget_low_s8(w), vget_low_s8(x)), w, x);
            if SMALL {
                let both = vmlal_high_s8(vmlal_s8(first, vget_low_s8(v), vget_low_s8(y)), v, y);
                return vpaddlq_s16(both);
            }
            let second = vmlal_high_s8(vmull_s8(vget_low_s8(v), vget_low_s8(y)), v, y);
            vpadalq_s16(vpaddlq_s16(first), second)
        }

        /// Cuatro sumas parciales de 16 productos.
        #[inline(always)]
        unsafe fn single(w: int8x16_t, x: int8x16_t) -> int32x4_t {
            if DOT {
                return sdot(vdupq_n_s32(0), w, x);
            }
            vpaddlq_s16(vmlal_high_s8(vmull_s8(vget_low_s8(w), vget_low_s8(x)), w, x))
        }
    }

    /// Los 32 pesos de 16 bytes de IQ4_NL o IQ4_XS.
    #[inline(always)]
    unsafe fn table(data: *const u8) -> (int8x16_t, int8x16_t) {
        // SAFETY: 16 bytes cada uno.
        let (values, packed) = (vld1q_s8(IQ4_VALUES.as_ptr()), vld1q_u8(data));
        (
            vqtbl1q_s8(values, vandq_u8(packed, vdupq_n_u8(15))),
            vqtbl1q_s8(values, vshrq_n_u8::<4>(packed)),
        )
    }

    /// 16 en cada byte cuyo bit, de los 16 de `data`, es uno.
    #[inline(always)]
    unsafe fn spread(data: *const u8) -> uint8x16_t {
        let bit = vreinterpretq_u8_u64(vdupq_n_u64(0x8040_2010_0804_0201));
        // SAFETY: quien llama da dos bytes.
        let bits = vcombine_u8(vdup_n_u8(*data), vdup_n_u8(*data.add(1)));
        vandq_u8(vtstq_u8(bits, bit), vdupq_n_u8(16))
    }

    /// [`k_scales`] con NEON.
    ///
    /// # Safety
    /// La CPU debe tener NEON, como todas.
    #[inline(always)]
    pub(in crate::accel) unsafe fn k_row<const BITS: usize>(data: &[u8], block: &mut QBlock) {
        k_scales::<Neon<true>, BITS>(data, block)
    }

    /// Guarda los 32 pesos de dos filas de ocho en ocho: ocho de la primera, ocho de
    /// la segunda...
    #[inline(always)]
    unsafe fn store_pair(a: (int8x16_t, int8x16_t), b: (int8x16_t, int8x16_t), out: *mut u8) {
        for (k, (a, b)) in [(a.0, b.0), (a.1, b.1)].into_iter().enumerate() {
            let (a, b) = (vreinterpretq_u64_s8(a), vreinterpretq_u64_s8(b));
            // SAFETY: quien llama da 64 bytes.
            vst1q_u8(out.add(32 * k), vreinterpretq_u8_u64(vzip1q_u64(a, b)));
            vst1q_u8(out.add(32 * k + 16), vreinterpretq_u8_u64(vzip2q_u64(a, b)));
        }
    }

    /// Los pesos de un bloque de 256 de dos filas, entrelazados.
    ///
    /// # Safety
    /// `a` y `b` deben ser bloques enteros de `BITS` bits por peso, y `out`, 512 bytes.
    #[inline(always)]
    pub(in crate::accel) unsafe fn pack_large<const BITS: usize>(a: *const u8, b: *const u8, out: *mut u8) {
        let signs = [block_signs::<BITS>(a), block_signs::<BITS>(b)];
        each_group!(S => {
            store_pair(
                Neon::<true>::group::<BITS>(a, S, &signs[0]),
                Neon::<true>::group::<BITS>(b, S, &signs[1]),
                out.add(64 * S),
            );
        });
    }

    /// Los pesos de un bloque de 32 de dos filas, entrelazados.
    ///
    /// # Safety
    /// `a` y `b` deben ser bloques enteros, y `out`, 64 bytes.
    #[inline(always)]
    pub(in crate::accel) unsafe fn pack_small<const BITS: usize, const MIN: bool>(
        a: *const u8,
        b: *const u8,
        out: *mut u8,
    ) {
        store_pair(small::<BITS, MIN>(a), small::<BITS, MIN>(b), out);
    }

    /// Los pesos de un bloque de 32 (ver [`small_weights`]).
    #[inline(always)]
    unsafe fn small<const BITS: usize, const MIN: bool>(data: *const u8) -> (int8x16_t, int8x16_t) {
        // SAFETY: quien llama da un bloque entero.
        let data = data.add(if MIN { 4 } else { 2 });
        if BITS == 8 {
            return (vld1q_s8(data.cast()), vld1q_s8(data.add(16).cast()));
        }
        if BITS == TABLE {
            return table(data);
        }
        let packed = vld1q_u8(data.add(if BITS == 5 { 4 } else { 0 }));
        let (mut low, mut high) = (vandq_u8(packed, vdupq_n_u8(15)), vshrq_n_u8::<4>(packed));
        if BITS == 5 {
            // Cada bit, a todos los de su byte.
            (low, high) = (vorrq_u8(low, spread(data)), vorrq_u8(high, spread(data.add(2))));
        }
        let bias = vdupq_n_s8(small_bias::<BITS, MIN>());
        (
            vsubq_s8(vreinterpretq_s8_u8(low), bias),
            vsubq_s8(vreinterpretq_s8_u8(high), bias),
        )
    }

    /// Las sumas de cada uno de los cuatro vectores.
    #[inline(always)]
    unsafe fn totals(v: [int32x4_t; 4]) -> int32x4_t {
        vpaddq_s32(vpaddq_s32(v[0], v[1]), vpaddq_s32(v[2], v[3]))
    }

    /// Las sumas de cada grupo por sus escalas.
    #[inline(always)]
    unsafe fn scale_groups<const BITS: usize>(groups: &[[int32x4_t; 4]; 4], scales: &[i16; 16]) -> int32x4_t {
        // SAFETY: `scales` tiene 16 valores.
        let (a, b) = (vld1q_s16(scales.as_ptr()), vld1q_s16(scales.as_ptr().add(8)));
        if wide(BITS) {
            // Las escalas van por parejas iguales.
            let scales = vuzp1q_s16(a, b);
            let low = vmulq_s32(totals(groups[0]), vmovl_s16(vget_low_s16(scales)));
            vmlaq_s32(low, totals(groups[1]), vmovl_high_s16(scales))
        } else {
            let low = vmulq_s32(totals(groups[0]), vmovl_s16(vget_low_s16(a)));
            let low = vmlaq_s32(low, totals(groups[1]), vmovl_high_s16(a));
            let low = vmlaq_s32(low, totals(groups[2]), vmovl_s16(vget_low_s16(b)));
            vmlaq_s32(low, totals(groups[3]), vmovl_high_s16(b))
        }
    }

    /// # Safety
    /// La CPU debe tener las instrucciones; lo demás, como en [`Int8::large`].
    #[inline]
    #[target_feature(enable = "neon,dotprod")]
    unsafe fn mixed_dotprod<const BITS: usize>(
        data: *const u8,
        q: *const i8,
        times: &[i16; 16],
        low: Low<'_>,
    ) -> int32x4_t {
        let mut scales = [0; 16];
        Neon::<true>::multiply(low.scales, times, &mut scales);
        Neon::<true>::large::<BITS>(data, q, &scales, Some(low))
    }

    /// # Safety
    /// La CPU debe tener las instrucciones; lo demás, como en [`Int8::large`].
    #[inline]
    #[target_feature(enable = "neon")]
    unsafe fn mixed_neon<const BITS: usize>(
        data: *const u8,
        q: *const i8,
        times: &[i16; 16],
        low: Low<'_>,
    ) -> int32x4_t {
        let mut scales = [0; 16];
        Neon::<false>::multiply(low.scales, times, &mut scales);
        Neon::<false>::large::<BITS>(data, q, &scales, Some(low))
    }

    impl<const DOT: bool> Int8 for Neon<DOT> {
        type Sums = int32x4_t;

        #[inline(always)]
        unsafe fn zero() -> int32x4_t {
            vdupq_n_s32(0)
        }

        #[inline(always)]
        unsafe fn widen<const LEFT: i32>(bytes: [u64; 2], out: &mut [i16; 16]) {
            for (k, bytes) in bytes.into_iter().enumerate() {
                let value = vmovl_s8(vcreate_s8(bytes));
                // SAFETY: `out` tiene 16 valores.
                vst1q_s16(out.as_mut_ptr().add(8 * k), vshlq_s16(value, vdupq_n_s16(LEFT as i16)));
            }
        }

        #[inline(always)]
        unsafe fn twice<const LESS: i16>(bytes: u64, out: &mut [i16; 16]) {
            let v = vreinterpretq_s16_u16(vmovl_u8(vcreate_u8(bytes)));
            let v = vsubq_s16(v, vdupq_n_s16(LESS));
            // SAFETY: `out` tiene 16 valores.
            vst1q_s16(out.as_mut_ptr(), vzip1q_s16(v, v));
            vst1q_s16(out.as_mut_ptr().add(8), vzip2q_s16(v, v));
        }

        #[inline(always)]
        unsafe fn mixed<const BITS: usize>(
            data: *const u8,
            q: *const i8,
            times: &[i16; 16],
            low: Low<'_>,
        ) -> int32x4_t {
            if DOT {
                mixed_dotprod::<BITS>(data, q, times, low)
            } else {
                mixed_neon::<BITS>(data, q, times, low)
            }
        }

        #[inline(always)]
        unsafe fn minimums(mn: &[i16; 16], sums: &[i16; 16]) -> int32x4_t {
            // SAFETY: 16 valores cada uno.
            let (a, b) = (vld1q_s16(mn.as_ptr()), vld1q_s16(mn.as_ptr().add(8)));
            let (x, y) = (vld1q_s16(sums.as_ptr()), vld1q_s16(sums.as_ptr().add(8)));
            let low = vmlal_high_s16(vmull_s16(vget_low_s16(a), vget_low_s16(x)), a, x);
            vmlal_high_s16(vmlal_s16(low, vget_low_s16(b), vget_low_s16(y)), b, y)
        }

        #[inline(always)]
        unsafe fn totals(sums: [int32x4_t; RUN]) -> [i32; RUN] {
            let mut out = [0; RUN];
            // SAFETY: `out` tiene cuatro valores.
            vst1q_s32(out.as_mut_ptr(), totals(sums));
            out
        }

        #[inline(always)]
        unsafe fn halves(bits: [u16; RUN]) -> [f32; RUN] {
            let mut out = [0.0; RUN];
            // SAFETY: cuatro valores en cada una.
            vst1q_f32(out.as_mut_ptr(), crate::accel::narrow::load_half(bits.as_ptr()));
            out
        }

        #[inline(always)]
        unsafe fn large<const BITS: usize>(
            data: *const u8,
            q: *const i8,
            scales: &[i16; 16],
            low: Option<Low<'_>>,
        ) -> int32x4_t {
            let empty = [[vdupq_n_s32(0); 4]; 4];
            let (mut groups, mut lows) = (empty, empty);
            let signs = block_signs::<BITS>(data);
            each_group!(S => {
                let (w, v) = Self::group::<BITS>(data, S, &signs);
                macro_rules! add {
                    ($q:expr, $groups:ident) => {{
                    // SAFETY: `$q` tiene 256 valores.
                    let (x, y) = (vld1q_s8($q.add(32 * S)), vld1q_s8($q.add(32 * S + 16)));
                    if BITS == TABLE {
                        $groups[S / 4][S % 4] = Self::pair::<false>(w, x, v, y);
                    } else if wide(BITS) {
                        $groups[S / 4][S % 4] = Self::pair::<true>(w, x, v, y);
                    } else {
                        $groups[S / 2][2 * (S % 2)] = Self::single(w, x);
                        $groups[S / 2][2 * (S % 2) + 1] = Self::single(v, y);
                    }
                    }};
                }
                add!(q, groups);
                if let Some(low) = low {
                    add!(low.q, lows);
                }
            });
            let sum = scale_groups::<BITS>(&groups, scales);
            if let Some(low) = low {
                vaddq_s32(sum, scale_groups::<BITS>(&lows, low.scales))
            } else {
                sum
            }
        }

        #[inline(always)]
        unsafe fn block<const BITS: usize, const MIN: bool>(data: *const u8, q: *const i8, b: usize) -> int32x4_t {
            // SAFETY: el bloque `b` está en `data`, y sus valores, en `q`.
            let (w, v) = small::<BITS, MIN>(data.add(b * small_bytes::<BITS, MIN>()));
            let (x, y) = (vld1q_s8(q.add(32 * b)), vld1q_s8(q.add(32 * b + 16)));
            if BITS == 8 || BITS == TABLE {
                Self::pair::<false>(w, x, v, y)
            } else {
                Self::pair::<true>(w, x, v, y)
            }
        }
    }
}
