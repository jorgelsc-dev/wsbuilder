//! Pesos de modelos: tipos de datos (dtypes) y su conversión a números,
//! incluidos los bloques cuantizados de ggml (`Q8_0`, `Q4_K`...).
//!
//! Los bloques se decuantizan asi: cada producto se calcula en
//! `f64` (exacto) y se redondea una vez a `f32`, lo mismo que el código C de
//! ggml con sus operaciones en `float`.

use std::fmt;

use crate::json::Json;

pub(crate) mod grids;

/// Error de formato o de conversión de pesos (`WeightsFormatError`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct WeightsError(pub String);

impl fmt::Display for WeightsError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for WeightsError {}

/// dtypes "planos": (nombre, bytes por elemento).
pub const PLAIN_DTYPES: &[(&str, usize)] = &[
    ("F64", 8),
    ("F32", 4),
    ("F16", 2),
    ("BF16", 2),
    ("I64", 8),
    ("I32", 4),
    ("I16", 2),
    ("I8", 1),
    ("U64", 8),
    ("U32", 4),
    ("U16", 2),
    ("U8", 1),
    ("BOOL", 1),
];

/// Tipos de ggml: (id, nombre, valores por bloque, bytes por bloque).
pub const GGML_TYPES: &[(u32, &str, usize, usize)] = &[
    (0, "F32", 1, 4),
    (1, "F16", 1, 2),
    (2, "Q4_0", 32, 18),
    (3, "Q4_1", 32, 20),
    (6, "Q5_0", 32, 22),
    (7, "Q5_1", 32, 24),
    (8, "Q8_0", 32, 34),
    (9, "Q8_1", 32, 36),
    (10, "Q2_K", 256, 84),
    (11, "Q3_K", 256, 110),
    (12, "Q4_K", 256, 144),
    (13, "Q5_K", 256, 176),
    (14, "Q6_K", 256, 210),
    (15, "Q8_K", 256, 292),
    (16, "IQ2_XXS", 256, 66),
    (17, "IQ2_XS", 256, 74),
    (18, "IQ3_XXS", 256, 98),
    (19, "IQ1_S", 256, 50),
    (20, "IQ4_NL", 32, 18),
    (21, "IQ3_S", 256, 110),
    (22, "IQ2_S", 256, 82),
    (23, "IQ4_XS", 256, 136),
    (24, "I8", 1, 1),
    (25, "I16", 1, 2),
    (26, "I32", 1, 4),
    (27, "I64", 1, 8),
    (28, "F64", 1, 8),
    (29, "IQ1_M", 256, 56),
    (30, "BF16", 1, 2),
    (34, "TQ1_0", 256, 54),
    (35, "TQ2_0", 256, 66),
    (39, "MXFP4", 32, 17),
];

/// Bloques de ggml que se decuantizan.
pub const DEQUANTIZED_TYPES: &[&str] = &[
    "Q4_0", "Q4_1", "Q5_0", "Q5_1", "Q8_0", "Q2_K", "Q3_K", "Q4_K", "Q5_K", "Q6_K", "Q8_K", "IQ1_S", "IQ1_M",
    "IQ2_XXS", "IQ2_XS", "IQ2_S", "IQ3_XXS", "IQ3_S", "IQ4_NL", "IQ4_XS",
];

/// Tipo de ggml por id.
pub fn ggml_type(id: u32) -> Option<(&'static str, usize, usize)> {
    GGML_TYPES.iter().find(|t| t.0 == id).map(|t| (t.1, t.2, t.3))
}

/// (valores, bytes) por bloque de un tipo de ggml por nombre.
pub fn ggml_block(name: &str) -> Option<(usize, usize)> {
    GGML_TYPES.iter().find(|t| t.1 == name).map(|t| (t.2, t.3))
}

/// (valores, bytes) por bloque de un tipo que [`convert`] decuantiza.
pub fn dequantized_block(name: &str) -> Option<(usize, usize)> {
    if DEQUANTIZED_TYPES.contains(&name) {
        ggml_block(name)
    } else {
        None
    }
}

/// Bytes por elemento de un dtype plano.
pub fn plain_size(dtype: &str) -> Option<usize> {
    PLAIN_DTYPES.iter().find(|t| t.0 == dtype).map(|t| t.1)
}

// ------------------------------------------------------------ medias precisiones

/// Bits de un `f16` a `f32` (exacto).
pub fn f16_to_f32(bits: u16) -> f32 {
    let sign = ((bits as u32) & 0x8000) << 16;
    let exponent = ((bits >> 10) & 0x1F) as u32;
    let mantissa = (bits & 0x3FF) as u32;
    let value = match exponent {
        0 => {
            // Subnormal (o cero): mantissa * 2^-24, exacto en f32.
            let magnitude = mantissa as f32 * f32::from_bits(0x3380_0000);
            return if sign != 0 { -magnitude } else { magnitude };
        }
        0x1F => 0x7F80_0000 | (mantissa << 13),
        _ => ((exponent + 112) << 23) | (mantissa << 13),
    };
    f32::from_bits(sign | value)
}

/// `f64` a bits de `f16`, redondeo al par más cercano desde el `f64` (como
/// `struct.pack("<e")`); `None` si se desborda.
pub fn f64_to_f16_bits(value: f64) -> Option<u16> {
    let bits = value.to_bits();
    let sign = ((bits >> 48) & 0x8000) as u16;
    if value.is_nan() {
        return Some(sign | 0x7E00);
    }
    if value.is_infinite() {
        return Some(sign | 0x7C00);
    }
    let magnitude = value.abs();
    if magnitude == 0.0 {
        return Some(sign);
    }
    // Escala a unidades del último bit de un f16 con el exponente adecuado.
    let exponent = ((bits >> 52) & 0x7FF) as i32 - 1023;
    let (scaled, biased) = if exponent < -14 {
        (magnitude * 2f64.powi(24), 0)
    } else {
        (magnitude * 2f64.powi(10 - exponent), exponent + 15)
    };
    // `scaled` es exacto (potencia de dos); redondeo al par.
    let floor = scaled.floor();
    let rest = scaled - floor;
    let mut units = floor as u32;
    if rest > 0.5 || (rest == 0.5 && units & 1 == 1) {
        units += 1;
    }
    let value_bits = if biased == 0 {
        // Subnormal: `units` puede llegar a 1024 y pasar a normal.
        units
    } else {
        // `units` en [1024, 2048]; 2048 sube de exponente.
        let mut biased = biased as u32;
        let mut units = units;
        if units == 2048 {
            units = 1024;
            biased += 1;
        }
        if biased >= 31 {
            return None;
        }
        (biased << 10) | (units - 1024)
    };
    Some(sign | value_bits as u16)
}

/// `f64` redondeado a `f32` como `struct.pack("<f")`; `None` si se desborda.
pub fn f64_to_f32_checked(value: f64) -> Option<f32> {
    let narrowed = value as f32;
    if narrowed.is_infinite() && value.is_finite() {
        None
    } else {
        Some(narrowed)
    }
}

/// Bits `bfloat16` de `value` (redondeo al par como PyTorch).
pub fn bf16_bits(value: f64) -> u16 {
    let rounded = round_float(value, FloatKind::F32);
    let bits = (rounded as f32).to_bits();
    if value.is_nan() {
        return ((bits >> 16) | 0x40) as u16;
    }
    (((bits as u64 + 0x7FFF + ((bits as u64 >> 16) & 1)) >> 16) & 0xFFFF) as u16
}

/// `bfloat16` a `f32` (exacto).
pub fn bf16_to_f32(bits: u16) -> f32 {
    f32::from_bits((bits as u32) << 16)
}

/// Precisión a la que se redondea un valor al guardarlo.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FloatKind {
    /// Sin redondeo.
    F64,
    /// `float32`.
    F32,
    /// `float16` (IEEE half).
    F16,
    /// `bfloat16`.
    BF16,
}

/// El valor que queda tras guardar `value` con esa precisión (los
/// desbordamientos dan `±inf`).
pub fn round_float(value: f64, kind: FloatKind) -> f64 {
    if kind == FloatKind::F64 || !value.is_finite() {
        return value;
    }
    match kind {
        FloatKind::F32 => f64_to_f32_checked(value)
            .map(f64::from)
            .unwrap_or(f64::INFINITY.copysign(value)),
        FloatKind::F16 => f64_to_f16_bits(value)
            .map(|b| f16_to_f32(b) as f64)
            .unwrap_or(f64::INFINITY.copysign(value)),
        FloatKind::BF16 => bf16_to_f32(bf16_bits(value)) as f64,
        FloatKind::F64 => value,
    }
}

// ------------------------------------------------------------ resultados

/// Valores de un tensor convertido.
#[derive(Clone, Debug, PartialEq)]
pub enum TensorArray {
    /// F32, F16, BF16 y bloques cuantizados.
    F32(Vec<f32>),
    /// F64.
    F64(Vec<f64>),
    /// Enteros con signo (y `BOOL`/sin signo que caben en i64).
    I64(Vec<i64>),
    /// `U64`.
    U64(Vec<u64>),
}

impl TensorArray {
    /// Número de valores.
    pub fn len(&self) -> usize {
        match self {
            TensorArray::F32(v) => v.len(),
            TensorArray::F64(v) => v.len(),
            TensorArray::I64(v) => v.len(),
            TensorArray::U64(v) => v.len(),
        }
    }

    /// `true` si no hay valores.
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Los valores como `f64`.
    pub fn to_f64(&self) -> Vec<f64> {
        match self {
            TensorArray::F32(v) => v.iter().map(|&x| x as f64).collect(),
            TensorArray::F64(v) => v.clone(),
            TensorArray::I64(v) => v.iter().map(|&x| x as f64).collect(),
            TensorArray::U64(v) => v.iter().map(|&x| x as f64).collect(),
        }
    }

    /// Los valores como `f32` (redondeando los `f64`).
    pub fn to_f32(&self) -> Vec<f32> {
        match self {
            TensorArray::F32(v) => v.clone(),
            other => other.to_f64().into_iter().map(|x| x as f32).collect(),
        }
    }

    /// Valor `index` como `f64`.
    pub fn get_f64(&self, index: usize) -> Option<f64> {
        match self {
            TensorArray::F32(v) => v.get(index).map(|&x| x as f64),
            TensorArray::F64(v) => v.get(index).copied(),
            TensorArray::I64(v) => v.get(index).map(|&x| x as f64),
            TensorArray::U64(v) => v.get(index).map(|&x| x as f64),
        }
    }

    /// Tramo `[start, end)`.
    pub fn slice(&self, start: usize, end: usize) -> TensorArray {
        match self {
            TensorArray::F32(v) => TensorArray::F32(v[start..end].to_vec()),
            TensorArray::F64(v) => TensorArray::F64(v[start..end].to_vec()),
            TensorArray::I64(v) => TensorArray::I64(v[start..end].to_vec()),
            TensorArray::U64(v) => TensorArray::U64(v[start..end].to_vec()),
        }
    }
}

// ------------------------------------------------------------ decuantización

fn half(data: &[u8], offset: usize) -> f64 {
    f16_to_f32(u16::from_le_bytes([data[offset], data[offset + 1]])) as f64
}

fn k4_scale_min(j: usize, q: &[u8]) -> (u8, u8) {
    if j < 4 {
        (q[j] & 63, q[j + 4] & 63)
    } else {
        (
            (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4),
            (q[j + 4] >> 4) | ((q[j] >> 6) << 4),
        )
    }
}

/// Los pesos de IQ4_NL e IQ4_XS, por sus cuatro bits: más juntos cerca del cero, donde
/// hay más.
pub(crate) const IQ4_VALUES: [i8; 16] = [-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113];

/// Añade a `out` los valores de un bloque de IQ1, IQ2 o IQ3. `wide`: cada escala vale para 32
/// pesos, no para 16.
fn grid_values<const FORMAT: usize>(b: &[u8], wide: bool, out: &mut Vec<f32>) {
    let d = f64::from(f16_to_f32(grids::scale::<FORMAT>(b))) * grids::factor(FORMAT);
    let scales = grids::scales::<FORMAT>(b);
    let scales = (scales[0] as u128 | (scales[1] as u128) << 64).to_le_bytes();
    for (s, signs) in grids::signs::<FORMAT>(b).into_iter().enumerate() {
        let eights = grids::sizes::<FORMAT>(b, s).into_iter().zip(signs.to_le_bytes());
        let weights = eights.flat_map(|(sizes, signs)| grids::with_signs::<FORMAT>(sizes, signs).to_le_bytes());
        for (k, weight) in weights.enumerate() {
            let scale = scales[if wide { s } else { 2 * s + k / 16 }];
            out.push((f64::from(weight as i8) * (d * f64::from(scale))) as f32);
        }
    }
}

fn dequantize(dtype: &str, data: &[u8], count: usize) -> Option<Vec<f32>> {
    let (block, _) = dequantized_block(dtype)?;
    let mut out = Vec::with_capacity(count);
    dequantize_into(dtype, data, count / block, &mut out).then_some(out)
}

/// Añade a `out` los valores de los `blocks` primeros bloques de `data`
/// (`false` si `dtype` no es un tipo de [`DEQUANTIZED_TYPES`]).
pub(crate) fn dequantize_into(dtype: &str, data: &[u8], blocks: usize, out: &mut Vec<f32>) -> bool {
    let Some((_, size)) = dequantized_block(dtype) else {
        return false;
    };
    for b in data.chunks_exact(size).take(blocks) {
        match dtype {
            "Q8_0" => {
                let d = half(b, 0);
                out.extend(b[2..34].iter().map(|&q| (q as i8 as f64 * d) as f32));
            }
            "Q4_0" => {
                let d = half(b, 0);
                let qs = &b[2..18];
                out.extend(qs.iter().map(|&q| (((q & 0xF) as f64 - 8.0) * d) as f32));
                out.extend(qs.iter().map(|&q| (((q >> 4) as f64 - 8.0) * d) as f32));
            }
            "Q4_1" => {
                let (d, m) = (half(b, 0), half(b, 2));
                let qs = &b[4..20];
                out.extend(qs.iter().map(|&q| ((q & 0xF) as f64 * d + m) as f32));
                out.extend(qs.iter().map(|&q| ((q >> 4) as f64 * d + m) as f32));
            }
            "Q5_0" | "Q5_1" => {
                let affine = dtype == "Q5_1";
                let d = half(b, 0);
                let m = if affine { half(b, 2) } else { 0.0 };
                let qh_at = if affine { 4 } else { 2 };
                let qh = u32::from_le_bytes(b[qh_at..qh_at + 4].try_into().unwrap());
                let qs = &b[qh_at + 4..qh_at + 20];
                for i in 0..32 {
                    let byte = qs[i % 16];
                    let nibble = if i >= 16 { byte >> 4 } else { byte & 0xF } as u32;
                    let q = nibble | (((qh >> i) & 1) << 4);
                    out.push(if affine {
                        (q as f64 * d + m) as f32
                    } else {
                        ((q as f64 - 16.0) * d) as f32
                    });
                }
            }
            "Q4_K" | "Q5_K" => {
                let five = dtype == "Q5_K";
                let (d, dmin) = (half(b, 0), half(b, 2));
                let scales = &b[4..16];
                let (qh, ql) = if five {
                    (&b[16..48], &b[48..176])
                } else {
                    (&b[0..0], &b[16..144])
                };
                for chunk in 0..4 {
                    for high in 0..2 {
                        let (sc, m) = k4_scale_min(2 * chunk + high, scales);
                        let factor = d * sc as f64;
                        let offset = dmin * m as f64;
                        for lane in 0..32 {
                            let byte = ql[32 * chunk + lane];
                            let mut q = if high == 1 { byte >> 4 } else { byte & 0xF } as u32;
                            if five {
                                q |= ((qh[lane] >> (2 * chunk + high)) as u32 & 1) << 4;
                            }
                            out.push((q as f64 * factor - offset) as f32);
                        }
                    }
                }
            }
            "Q6_K" => {
                let (ql, qh) = (&b[0..128], &b[128..192]);
                let scales = &b[192..208];
                let d = half(b, 208);
                for index in 0..256 {
                    let (h, rest) = (index / 128, index % 128);
                    let (part, lane) = (rest / 32, rest % 32);
                    let low_byte = ql[64 * h + 32 * (part % 2) + lane];
                    let low = if part >= 2 { low_byte >> 4 } else { low_byte & 0xF };
                    let high = (qh[32 * h + lane] >> (2 * part)) & 3;
                    let q = (low | (high << 4)) as i32 - 32;
                    let factor = d * scales[index / 16] as i8 as f64;
                    out.push((q as f64 * factor) as f32);
                }
            }
            "Q3_K" => {
                let (hmask, qs) = (&b[0..32], &b[32..96]);
                let packed = &b[96..108];
                let d = half(b, 108);
                let mut scales = [0i32; 16];
                for (index, scale) in scales.iter_mut().enumerate() {
                    let (part, k) = (index / 4, index % 4);
                    let byte = packed[(if part % 2 == 1 { 4 } else { 0 }) + k];
                    let low = if part >= 2 { byte >> 4 } else { byte & 0xF };
                    let high = (packed[8 + k] >> (2 * part)) & 3;
                    *scale = (low | (high << 4)) as i32 - 32;
                }
                for index in 0..256 {
                    let (h, rest) = (index / 128, index % 128);
                    let (shift, lane) = (rest / 32, rest % 32);
                    let low = (qs[32 * h + lane] >> (2 * shift)) & 3;
                    let bit = (hmask[lane] >> (4 * h + shift)) & 1;
                    let q = (low | (bit << 2)) as i32 - 4;
                    out.push((q as f64 * (d * scales[index / 16] as f64)) as f32);
                }
            }
            "Q2_K" => {
                let scales = &b[0..16];
                let qs = &b[16..80];
                let (d, dmin) = (half(b, 80), half(b, 82));
                for index in 0..256 {
                    let (h, rest) = (index / 128, index % 128);
                    let (shift, lane) = (rest / 32, rest % 32);
                    let q = (qs[32 * h + lane] >> (2 * shift)) & 3;
                    let sc = scales[index / 16];
                    let value = q as f64 * (d * (sc & 0xF) as f64) - dmin * (sc >> 4) as f64;
                    out.push(value as f32);
                }
            }
            "IQ1_S" => grid_values::<{ grids::IQ1_S }>(b, true, out),
            "IQ1_M" => grid_values::<{ grids::IQ1_M }>(b, false, out),
            "IQ2_XXS" => grid_values::<{ grids::IQ2_XXS }>(b, true, out),
            "IQ2_XS" => grid_values::<{ grids::IQ2_XS }>(b, false, out),
            "IQ2_S" => grid_values::<{ grids::IQ2_S }>(b, false, out),
            "IQ3_XXS" => grid_values::<{ grids::IQ3_XXS }>(b, true, out),
            "IQ3_S" => grid_values::<{ grids::IQ3_S }>(b, true, out),
            "IQ4_NL" | "IQ4_XS" => {
                let d = half(b, 0);
                // IQ4_XS lleva ocho escalas de seis bits, una por cada 32 pesos: los dos
                // altos de todas, y después los cuatro bajos.
                let (scales, qs) = if dtype == "IQ4_XS" {
                    let high = u16::from_le_bytes([b[2], b[3]]);
                    let scale = |s: usize| {
                        let low = (b[4 + s / 2] >> (4 * (s % 2))) & 0xF;
                        (low | ((high >> (2 * s)) as u8 & 3) << 4) as f64 - 32.0
                    };
                    ((0..8).map(scale).collect(), &b[8..136])
                } else {
                    (vec![1.0], &b[2..18])
                };
                for (qs, scale) in qs.chunks_exact(16).zip(scales) {
                    let value = |q: u8| (IQ4_VALUES[q as usize] as f64 * (d * scale)) as f32;
                    out.extend(qs.iter().map(|&q| value(q & 0xF)));
                    out.extend(qs.iter().map(|&q| value(q >> 4)));
                }
            }
            "Q8_K" => {
                let d = f32::from_le_bytes(b[0..4].try_into().unwrap()) as f64;
                out.extend(b[4..260].iter().map(|&q| (q as i8 as f64 * d) as f32));
            }
            _ => return false,
        }
    }
    true
}

/// Convierte los bytes little-endian de un tensor a números.
///
/// Los tipos sin conversión dan el error
/// ("converting X tensors is not supported yet; use raw() for the bytes").
pub fn convert(dtype: &str, data: &[u8], count: usize) -> Result<TensorArray, WeightsError> {
    let unsupported = || {
        WeightsError(format!(
            "converting {dtype} tensors is not supported yet; use raw() for the bytes"
        ))
    };
    if let Some((block, size)) = dequantized_block(dtype) {
        if count % block != 0 || data.len() < count / block * size {
            return Err(WeightsError(format!("{dtype} data is too short for {count} values")));
        }
        return dequantize(dtype, data, count)
            .map(TensorArray::F32)
            .ok_or_else(unsupported);
    }
    let size = plain_size(dtype).ok_or_else(unsupported)?;
    if data.len() < count * size {
        return Err(WeightsError(format!("{dtype} data is too short for {count} values")));
    }
    let items = data[..count * size].chunks_exact(size);
    Ok(match dtype {
        "F64" => TensorArray::F64(items.map(|c| f64::from_le_bytes(c.try_into().unwrap())).collect()),
        "F32" => TensorArray::F32(items.map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect()),
        "F16" => TensorArray::F32(items.map(|c| f16_to_f32(u16::from_le_bytes([c[0], c[1]]))).collect()),
        "BF16" => TensorArray::F32(items.map(|c| bf16_to_f32(u16::from_le_bytes([c[0], c[1]]))).collect()),
        "I64" => TensorArray::I64(items.map(|c| i64::from_le_bytes(c.try_into().unwrap())).collect()),
        "I32" => TensorArray::I64(
            items
                .map(|c| i32::from_le_bytes(c.try_into().unwrap()) as i64)
                .collect(),
        ),
        "I16" => TensorArray::I64(items.map(|c| i16::from_le_bytes([c[0], c[1]]) as i64).collect()),
        "I8" => TensorArray::I64(items.map(|c| c[0] as i8 as i64).collect()),
        "U64" => TensorArray::U64(items.map(|c| u64::from_le_bytes(c.try_into().unwrap())).collect()),
        "U32" => TensorArray::I64(
            items
                .map(|c| u32::from_le_bytes(c.try_into().unwrap()) as i64)
                .collect(),
        ),
        "U16" => TensorArray::I64(items.map(|c| u16::from_le_bytes([c[0], c[1]]) as i64).collect()),
        _ => TensorArray::I64(items.map(|c| c[0] as i64).collect()),
    })
}

// ------------------------------------------------------------ lectores

/// Tope de la cabecera safetensors y del índice.
pub const DEFAULT_MAX_HEADER_BYTES: u64 = 100 * 1024 * 1024;
/// Tope de tensores de un GGUF.
pub const DEFAULT_MAX_TENSORS: u64 = 1 << 20;
/// Tope de metadatos de un GGUF.
pub const DEFAULT_MAX_KV: u64 = 1 << 20;
/// Tope de bytes de una cadena GGUF.
pub const DEFAULT_MAX_STRING_BYTES: u64 = 16 * 1024 * 1024;
/// Primeros bytes de un GGUF.
pub const GGUF_MAGIC: &[u8; 4] = b"GGUF";
const GGUF_DEFAULT_ALIGNMENT: u64 = 32;
const MAX_DIMS: usize = 8;
const MAX_ARRAY_DEPTH: usize = 8;
const SUMMARY_LIST_ITEMS: usize = 16;
const SUMMARY_STRING_CHARS: usize = 8192;

/// dtypes de safetensors y sus bytes (`F8_*` solo en crudo).
pub fn safetensors_size(dtype: &str) -> Option<usize> {
    plain_size(dtype).or(match dtype {
        "F8_E4M3" | "F8_E5M2" => Some(1),
        _ => None,
    })
}

fn werr<T>(message: impl Into<String>) -> Result<T, WeightsError> {
    Err(WeightsError(message.into()))
}

fn repr(text: &str) -> String {
    crate::unicode::py_repr(text)
}

/// Un fichero proyectado en memoria de solo lectura (`mmap`), o leído entero
/// donde no hay `mmap`.
pub struct Mapping {
    #[cfg(unix)]
    ptr: *mut std::ffi::c_void,
    #[cfg(not(unix))]
    data: Vec<u8>,
    len: usize,
}

// SAFETY: la proyección es de solo lectura y vive hasta `Drop`.
unsafe impl Send for Mapping {}
// SAFETY: solo se leen los bytes.
unsafe impl Sync for Mapping {}

#[cfg(unix)]
mod sys {
    use std::ffi::{c_int, c_void};
    extern "C" {
        pub fn mmap(addr: *mut c_void, len: usize, prot: c_int, flags: c_int, fd: c_int, offset: i64) -> *mut c_void;
        pub fn munmap(addr: *mut c_void, len: usize) -> c_int;
    }
    pub const PROT_READ: c_int = 1;
    pub const MAP_PRIVATE: c_int = 2;
}

impl Mapping {
    /// Proyecta `path` entero; un fichero vacío es un error.
    pub fn open(path: &std::path::Path) -> Result<Mapping, WeightsError> {
        let file = std::fs::File::open(path).map_err(|e| WeightsError(e.to_string()))?;
        let len = file.metadata().map_err(|e| WeightsError(e.to_string()))?.len() as usize;
        if len == 0 {
            return werr("the file is empty");
        }
        #[cfg(unix)]
        {
            use std::os::unix::io::AsRawFd;
            // SAFETY: fd válido, longitud > 0; se comprueba MAP_FAILED.
            let ptr = unsafe {
                sys::mmap(
                    std::ptr::null_mut(),
                    len,
                    sys::PROT_READ,
                    sys::MAP_PRIVATE,
                    file.as_raw_fd(),
                    0,
                )
            };
            if ptr as isize == -1 {
                return Err(WeightsError(std::io::Error::last_os_error().to_string()));
            }
            Ok(Mapping { ptr, len })
        }
        #[cfg(not(unix))]
        {
            let data = std::fs::read(path).map_err(|e| WeightsError(e.to_string()))?;
            Ok(Mapping { len: data.len(), data })
        }
    }

    /// Los bytes del fichero.
    pub fn bytes(&self) -> &[u8] {
        #[cfg(unix)]
        {
            // SAFETY: `ptr` apunta a `len` bytes proyectados hasta `Drop`.
            unsafe { std::slice::from_raw_parts(self.ptr as *const u8, self.len) }
        }
        #[cfg(not(unix))]
        {
            &self.data
        }
    }

    /// Tamaño del fichero.
    pub fn len(&self) -> usize {
        self.len
    }

    /// Nunca vacío (los ficheros vacíos se rechazan).
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }
}

impl Drop for Mapping {
    fn drop(&mut self) {
        #[cfg(unix)]
        // SAFETY: misma dirección y longitud que devolvió `mmap`.
        unsafe {
            sys::munmap(self.ptr, self.len);
        }
    }
}

/// Un tensor de un fichero de pesos: metadatos ya, bytes y valores bajo demanda.
#[derive(Clone)]
pub struct WeightTensor {
    pub name: String,
    /// Dimensiones en orden de filas.
    pub shape: Vec<usize>,
    pub dtype: String,
    pub element_count: usize,
    pub nbytes: usize,
    mapping: std::sync::Arc<Mapping>,
    offset: usize,
}

impl fmt::Debug for WeightTensor {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "<WeightTensor {} {} {:?}>", self.name, self.dtype, self.shape)
    }
}

impl WeightTensor {
    /// Los bytes del tensor en el fichero proyectado (sin copia).
    pub fn raw(&self) -> &[u8] {
        &self.mapping.bytes()[self.offset..self.offset + self.nbytes]
    }

    /// La proyección que guarda los bytes y dónde empiezan: las matrices de
    /// [`crate::accel`] la comparten sin copiar el tensor.
    pub fn mapping(&self) -> (std::sync::Arc<Mapping>, usize) {
        (self.mapping.clone(), self.offset)
    }

    /// Los valores convertidos ([`convert`]).
    pub fn to_array(&self) -> Result<TensorArray, WeightsError> {
        convert(&self.dtype, self.raw(), self.element_count)
    }

    /// Los valores como `f64`.
    pub fn values(&self) -> Result<Vec<f64>, WeightsError> {
        Ok(self.to_array()?.to_f64())
    }

    /// Un tensor 2-D como filas.
    pub fn rows(&self) -> Result<Vec<Vec<f64>>, WeightsError> {
        if self.shape.len() != 2 {
            return werr(format!("{} has shape {:?}, not 2-D", repr(&self.name), self.shape));
        }
        let flat = self.values()?;
        let width = self.shape[1].max(1);
        Ok(flat.chunks(width).map(<[f64]>::to_vec).collect())
    }
}

fn count(dims: &[usize]) -> usize {
    dims.iter().product()
}

fn check_unique(value: &Json, what: &str) -> Result<(), WeightsError> {
    match value {
        Json::Object(fields) => {
            for (i, (key, item)) in fields.iter().enumerate() {
                if fields[..i].iter().any(|(k, _)| k == key) {
                    return werr(format!("{what} repeats the key {}", repr(key)));
                }
                check_unique(item, what)?;
            }
        }
        Json::Array(items) => {
            for item in items {
                check_unique(item, what)?;
            }
        }
        _ => {}
    }
    Ok(())
}

fn check_overlaps(spans: &mut [(usize, usize, String)]) -> Result<(), WeightsError> {
    spans.sort();
    let mut previous: Option<(usize, &str)> = None;
    for (begin, end, name) in spans.iter() {
        if begin == end {
            continue;
        }
        if let Some((previous_end, previous_name)) = previous {
            if *begin < previous_end {
                return werr(format!("tensors {} and {} overlap", repr(previous_name), repr(name)));
            }
        }
        previous = Some((*end, name));
    }
    Ok(())
}

fn summary_kind(value: &Json) -> &'static str {
    match value {
        Json::Bool(_) => "bool",
        Json::Int(_) => "int",
        Json::Float(_) => "float",
        Json::Str(_) => "string",
        _ => "array",
    }
}

/// Versión acotada de un metadato para `summary()`.
pub fn summary_value(value: &Json) -> Json {
    match value {
        Json::Float(f) if !f.is_finite() => Json::from(if f.is_nan() {
            "NaN"
        } else if *f > 0.0 {
            "Infinity"
        } else {
            "-Infinity"
        }),
        Json::Str(s) if s.chars().count() > SUMMARY_STRING_CHARS => {
            let mut out = Json::object();
            out.set("type", "string");
            out.set("length", s.chars().count() as i64);
            out
        }
        Json::Array(items) => {
            let long = |item: &Json| match item {
                Json::Array(a) => a.len() > 64,
                Json::Str(s) => s.chars().count() > 64,
                _ => false,
            };
            if items.len() > SUMMARY_LIST_ITEMS || items.iter().any(long) {
                let mut kinds: Vec<&str> = items.iter().map(summary_kind).collect();
                kinds.sort_unstable();
                kinds.dedup();
                let mut out = Json::object();
                out.set("type", "array");
                out.set(
                    "item_type",
                    if kinds.is_empty() {
                        Json::Null
                    } else {
                        Json::from(kinds.join("|"))
                    },
                );
                out.set("length", items.len() as i64);
                out
            } else {
                Json::Array(items.iter().map(summary_value).collect())
            }
        }
        Json::Object(fields) => Json::Object(fields.iter().map(|(k, v)| (k.clone(), summary_value(v))).collect()),
        other => other.clone(),
    }
}

/// Lo común a los lectores de pesos.
pub trait WeightsReader {
    /// `"safetensors"` o `"gguf"`.
    fn format(&self) -> &'static str;
    /// Ruta del fichero (o del índice).
    fn path(&self) -> &std::path::Path;
    /// Metadatos (objeto JSON).
    fn metadata(&self) -> &Json;
    /// Nombres de los tensores en orden del fichero.
    fn names(&self) -> Vec<String>;
    /// Tensor por nombre.
    fn tensor(&self, name: &str) -> Result<WeightTensor, WeightsError>;
    /// Tamaño en disco.
    fn file_size(&self) -> u64;
    /// Cierra el lector (idempotente).
    fn close(&self);
    /// `true` tras cerrar.
    fn closed(&self) -> bool;
    /// `general.architecture` (GGUF).
    fn architecture(&self) -> Option<String> {
        None
    }
    /// `general.name` (GGUF).
    fn name(&self) -> Option<String> {
        None
    }
    /// Campos extra de `summary()`.
    fn summary_extra(&self) -> Vec<(String, Json)> {
        Vec::new()
    }
    /// `true` si existe el tensor.
    fn contains(&self, name: &str) -> bool {
        self.names().iter().any(|n| n == name)
    }
    /// Todos los tensores en orden.
    fn tensors(&self) -> Result<Vec<WeightTensor>, WeightsError> {
        self.names().iter().map(|n| self.tensor(n)).collect()
    }
    /// Total de valores.
    fn parameter_count(&self) -> Result<usize, WeightsError> {
        Ok(self.tensors()?.iter().map(|t| t.element_count).sum())
    }
    /// Lo que quiere saber quien elige o carga los pesos (claves como
    /// `ModelReader::summary`).
    fn summary(&self) -> Result<Json, WeightsError> {
        let mut dtypes = Json::object();
        let mut parameters = 0usize;
        let tensors = self.tensors()?;
        for tensor in &tensors {
            let previous = dtypes.get(&tensor.dtype).and_then(Json::as_i64).unwrap_or(0);
            dtypes.set(&tensor.dtype, previous + tensor.element_count as i64);
            parameters += tensor.element_count;
        }
        let mut out = Json::object();
        out.set("format", self.format());
        out.set("name", self.name().map(Json::from).unwrap_or(Json::Null));
        out.set(
            "architecture",
            self.architecture().map(Json::from).unwrap_or(Json::Null),
        );
        out.set("parameters", parameters as i64);
        out.set("tensors", tensors.len() as i64);
        out.set("dtypes", dtypes);
        out.set("metadata", summary_value(self.metadata()));
        out.set("file_size", self.file_size() as i64);
        for (key, value) in self.summary_extra() {
            out.set(&key, value);
        }
        Ok(out)
    }
}

struct MappedTensors {
    mapping: std::sync::Mutex<Option<std::sync::Arc<Mapping>>>,
    order: Vec<String>,
    tensors: std::collections::HashMap<String, (Vec<usize>, String, usize, usize)>,
}

impl MappedTensors {
    fn get(&self, name: &str) -> Result<WeightTensor, WeightsError> {
        let mapping = self.mapping.lock().unwrap_or_else(|p| p.into_inner()).clone();
        let Some(mapping) = mapping else {
            return werr("the weights reader is closed");
        };
        let Some((shape, dtype, nbytes, offset)) = self.tensors.get(name) else {
            return werr(format!("no tensor {}", repr(name)));
        };
        Ok(WeightTensor {
            name: name.to_string(),
            shape: shape.clone(),
            dtype: dtype.clone(),
            element_count: count(shape),
            nbytes: *nbytes,
            mapping,
            offset: *offset,
        })
    }

    fn close(&self) {
        self.mapping.lock().unwrap_or_else(|p| p.into_inner()).take();
    }

    fn closed(&self) -> bool {
        self.mapping.lock().unwrap_or_else(|p| p.into_inner()).is_none()
    }
}

fn read_safetensors_header(data: &[u8], max_header_bytes: u64) -> Result<(usize, Json), WeightsError> {
    if data.len() < 8 {
        return werr("the file is too short for a safetensors header");
    }
    let length = u64::from_le_bytes(data[..8].try_into().unwrap());
    if length < 2 {
        return werr("the safetensors header is empty");
    }
    if length > max_header_bytes {
        return werr(format!(
            "the safetensors header ({length} bytes) is larger than max_header_bytes"
        ));
    }
    if length > data.len() as u64 - 8 {
        return werr("the safetensors header is truncated");
    }
    let raw = &data[8..8 + length as usize];
    if raw[0] != b'{' {
        return werr("the safetensors header is not a JSON object");
    }
    let text = std::str::from_utf8(raw).map_err(|_| WeightsError("the safetensors header is not valid JSON".into()))?;
    let header = Json::parse(text).map_err(|_| WeightsError("the safetensors header is not valid JSON".into()))?;
    check_unique(&header, "the header")?;
    if !matches!(header, Json::Object(_)) {
        return werr("the safetensors header is not a JSON object");
    }
    Ok((length as usize, header))
}

fn json_usize(value: &Json) -> Option<usize> {
    match value {
        Json::Int(n) if *n >= 0 => Some(*n as usize),
        _ => None,
    }
}

/// Lector de `.safetensors` sobre una proyección de solo lectura.
pub struct SafetensorsReader {
    path: std::path::PathBuf,
    /// `__metadata__` (cadenas).
    pub metadata: Json,
    /// 8 + longitud de la cabecera.
    pub header_size: usize,
    file_size: u64,
    inner: MappedTensors,
}

impl SafetensorsReader {
    /// Abre y valida cada entrada (dtype, forma, offsets, solapes).
    pub fn open(path: impl AsRef<std::path::Path>) -> Result<SafetensorsReader, WeightsError> {
        SafetensorsReader::open_with(path, DEFAULT_MAX_HEADER_BYTES)
    }

    /// Como [`open`](Self::open) con otro tope de cabecera.
    pub fn open_with(
        path: impl AsRef<std::path::Path>,
        max_header_bytes: u64,
    ) -> Result<SafetensorsReader, WeightsError> {
        let path = path.as_ref().to_path_buf();
        let mapping = Mapping::open(&path)?;
        let data = mapping.bytes();
        let (length, header) = read_safetensors_header(data, max_header_bytes)?;
        let header_size = 8 + length;
        let data_size = data.len() - header_size;
        let Json::Object(fields) = header else { unreachable!() };
        let mut metadata = Json::object();
        let mut order = Vec::new();
        let mut tensors = std::collections::HashMap::new();
        let mut spans = Vec::new();
        for (name, entry) in fields {
            if name == "__metadata__" {
                match &entry {
                    Json::Null => {}
                    Json::Object(items) if items.iter().all(|(_, v)| matches!(v, Json::Str(_))) => {
                        metadata = entry.clone()
                    }
                    _ => return werr("__metadata__ must map strings to strings"),
                }
                continue;
            }
            if name.is_empty() || !matches!(entry, Json::Object(_)) {
                return werr(format!("tensor {} has no valid entry", repr(&name)));
            }
            let dtype = match entry.get("dtype") {
                Some(Json::Str(d)) if safetensors_size(d).is_some() => d.clone(),
                other => {
                    let shown = match other {
                        Some(Json::Str(d)) => repr(d),
                        Some(v) => v.dump(),
                        None => "None".into(),
                    };
                    return werr(format!("tensor {} has an unknown dtype {shown}", repr(&name)));
                }
            };
            let bad_shape = || WeightsError(format!("tensor {} has a bad shape", repr(&name)));
            let shape: Vec<usize> = match entry.get("shape") {
                Some(Json::Array(dims)) if dims.len() <= MAX_DIMS => dims
                    .iter()
                    .map(|d| json_usize(d).ok_or_else(bad_shape))
                    .collect::<Result<_, _>>()?,
                _ => return Err(bad_shape()),
            };
            let bad_offsets = || WeightsError(format!("tensor {} has bad data_offsets", repr(&name)));
            let (begin, end) = match entry.get("data_offsets") {
                Some(Json::Array(items)) if items.len() == 2 => {
                    let begin = json_usize(&items[0]).ok_or_else(bad_offsets)?;
                    let end = json_usize(&items[1]).ok_or_else(bad_offsets)?;
                    if begin > end {
                        return Err(bad_offsets());
                    }
                    (begin, end)
                }
                _ => return Err(bad_offsets()),
            };
            if end > data_size {
                return werr(format!("tensor {} lies outside the data area", repr(&name)));
            }
            let nbytes = count(&shape) * safetensors_size(&dtype).unwrap_or(1);
            if end - begin != nbytes {
                return werr(format!(
                    "tensor {} has {} bytes but shape {:?} of {dtype} needs {nbytes}",
                    repr(&name),
                    end - begin,
                    shape
                ));
            }
            spans.push((begin, end, name.clone()));
            order.push(name.clone());
            tensors.insert(name, (shape, dtype, nbytes, header_size + begin));
        }
        check_overlaps(&mut spans)?;
        let file_size = mapping.len() as u64;
        Ok(SafetensorsReader {
            path,
            metadata,
            header_size,
            file_size,
            inner: MappedTensors {
                mapping: std::sync::Mutex::new(Some(std::sync::Arc::new(mapping))),
                order,
                tensors,
            },
        })
    }
}

impl WeightsReader for SafetensorsReader {
    fn format(&self) -> &'static str {
        "safetensors"
    }
    fn path(&self) -> &std::path::Path {
        &self.path
    }
    fn metadata(&self) -> &Json {
        &self.metadata
    }
    fn names(&self) -> Vec<String> {
        self.inner.order.clone()
    }
    fn contains(&self, name: &str) -> bool {
        self.inner.tensors.contains_key(name)
    }
    fn tensor(&self, name: &str) -> Result<WeightTensor, WeightsError> {
        self.inner.get(name)
    }
    fn file_size(&self) -> u64 {
        self.file_size
    }
    fn close(&self) {
        self.inner.close()
    }
    fn closed(&self) -> bool {
        self.inner.closed()
    }
    fn summary_extra(&self) -> Vec<(String, Json)> {
        vec![("header_size".into(), Json::Int(self.header_size as i64))]
    }
}

/// Un modelo partido en varios safetensors, leído por su
/// `model.safetensors.index.json`. Los shards se abren al usarlos.
pub struct ShardedSafetensors {
    path: std::path::PathBuf,
    max_header_bytes: u64,
    /// `metadata` del índice.
    pub metadata: Json,
    files: Vec<(String, std::path::PathBuf)>,
    shards: std::sync::Mutex<Option<std::collections::HashMap<std::path::PathBuf, std::sync::Arc<SafetensorsReader>>>>,
}

impl ShardedSafetensors {
    /// Abre el índice; rutas absolutas o con `..` se rechazan.
    pub fn open(index_path: impl AsRef<std::path::Path>) -> Result<ShardedSafetensors, WeightsError> {
        let path = index_path.as_ref().to_path_buf();
        let raw = std::fs::read(&path).map_err(|e| WeightsError(e.to_string()))?;
        if raw.len() as u64 > DEFAULT_MAX_HEADER_BYTES {
            return werr("the safetensors index is larger than max_index_bytes");
        }
        let invalid = || WeightsError("the safetensors index is not valid JSON".into());
        let index = Json::parse(std::str::from_utf8(&raw).map_err(|_| invalid())?).map_err(|_| invalid())?;
        check_unique(&index, "the header")?;
        let Some(Json::Object(map)) = index.get("weight_map") else {
            return werr("the safetensors index has no weight_map object");
        };
        let metadata = match index.get("metadata") {
            None | Some(Json::Null) => Json::object(),
            Some(m @ Json::Object(_)) => m.clone(),
            Some(_) => return werr("the safetensors index metadata must be an object"),
        };
        let absolute = if path.is_absolute() {
            path.clone()
        } else {
            std::env::current_dir()
                .map_err(|e| WeightsError(e.to_string()))?
                .join(&path)
        };
        let directory = absolute.parent().map(std::path::Path::to_path_buf).unwrap_or_default();
        let mut files = Vec::new();
        for (name, filename) in map {
            if name.is_empty() {
                return werr("the weight_map has an empty tensor name");
            }
            let Json::Str(filename) = filename else {
                return werr(format!("bad shard file name {}", filename.dump()));
            };
            if filename.is_empty() {
                return werr("bad shard file name ''");
            }
            let normalized = filename.replace('\\', "/");
            let parts: Vec<&str> = normalized.split('/').collect();
            let drive = filename.len() >= 2 && filename.as_bytes()[1] == b':';
            if filename.starts_with('/') || filename.starts_with('\\') || parts.contains(&"..") || drive {
                return werr(format!("the shard {} is outside the index directory", repr(filename)));
            }
            files.push((
                name.clone(),
                parts.iter().fold(directory.clone(), |p, part| p.join(part)),
            ));
        }
        for (_, shard) in &files {
            if !shard.is_file() {
                return werr(format!("the shard {} does not exist", repr(&shard.to_string_lossy())));
            }
        }
        Ok(ShardedSafetensors {
            path,
            max_header_bytes: DEFAULT_MAX_HEADER_BYTES,
            metadata,
            files,
            shards: std::sync::Mutex::new(Some(std::collections::HashMap::new())),
        })
    }

    /// Los shards en el orden en que aparecen en el índice.
    pub fn shard_paths(&self) -> Vec<std::path::PathBuf> {
        let mut out: Vec<std::path::PathBuf> = Vec::new();
        for (_, path) in &self.files {
            if !out.contains(path) {
                out.push(path.clone());
            }
        }
        out
    }
}

impl WeightsReader for ShardedSafetensors {
    fn format(&self) -> &'static str {
        "safetensors"
    }
    fn path(&self) -> &std::path::Path {
        &self.path
    }
    fn metadata(&self) -> &Json {
        &self.metadata
    }
    fn names(&self) -> Vec<String> {
        self.files.iter().map(|(n, _)| n.clone()).collect()
    }
    fn tensor(&self, name: &str) -> Result<WeightTensor, WeightsError> {
        let mut guard = self.shards.lock().unwrap_or_else(|p| p.into_inner());
        let Some(shards) = guard.as_mut() else {
            return werr("the weights reader is closed");
        };
        let Some((_, path)) = self.files.iter().find(|(n, _)| n == name) else {
            return werr(format!("no tensor {}", repr(name)));
        };
        let reader = match shards.get(path) {
            Some(reader) => std::sync::Arc::clone(reader),
            None => {
                let reader = std::sync::Arc::new(SafetensorsReader::open_with(path, self.max_header_bytes)?);
                shards.insert(path.clone(), std::sync::Arc::clone(&reader));
                reader
            }
        };
        drop(guard);
        if !reader.contains(name) {
            return werr(format!(
                "tensor {} is not in its shard {}",
                repr(name),
                repr(&path.to_string_lossy())
            ));
        }
        reader.tensor(name)
    }
    fn file_size(&self) -> u64 {
        self.shard_paths()
            .iter()
            .filter_map(|p| std::fs::metadata(p).ok())
            .map(|m| m.len())
            .sum()
    }
    fn close(&self) {
        if let Some(shards) = self.shards.lock().unwrap_or_else(|p| p.into_inner()).take() {
            for reader in shards.values() {
                reader.close();
            }
        }
    }
    fn closed(&self) -> bool {
        self.shards.lock().unwrap_or_else(|p| p.into_inner()).is_none()
    }
    fn summary_extra(&self) -> Vec<(String, Json)> {
        vec![("shards".into(), Json::Int(self.shard_paths().len() as i64))]
    }
}

struct Cursor<'a> {
    data: &'a [u8],
    position: usize,
    max_string_bytes: u64,
}

impl Cursor<'_> {
    fn remaining(&self) -> usize {
        self.data.len() - self.position
    }

    fn take(&mut self, width: usize) -> Result<&[u8], WeightsError> {
        if width > self.remaining() {
            return werr("the GGUF header is truncated");
        }
        let start = self.position;
        self.position += width;
        Ok(&self.data[start..start + width])
    }

    fn u32(&mut self) -> Result<u32, WeightsError> {
        Ok(u32::from_le_bytes(self.take(4)?.try_into().unwrap()))
    }

    fn u64(&mut self) -> Result<u64, WeightsError> {
        Ok(u64::from_le_bytes(self.take(8)?.try_into().unwrap()))
    }

    fn string_bytes(&mut self) -> Result<&[u8], WeightsError> {
        let length = self.u64()?;
        if length > self.max_string_bytes {
            return werr(format!("a GGUF string of {length} bytes exceeds max_string_bytes"));
        }
        if length > self.remaining() as u64 {
            return werr("a GGUF string runs past the end of the file");
        }
        self.take(length as usize)
    }

    fn text(&mut self, what: &str) -> Result<String, WeightsError> {
        let bytes = self.string_bytes()?;
        String::from_utf8(bytes.to_vec()).map_err(|_| WeightsError(format!("{what} is not valid UTF-8")))
    }
}

const GGUF_TYPE_NAMES: [&str; 13] = [
    "uint8", "int8", "uint16", "int16", "uint32", "int32", "float32", "bool", "string", "array", "uint64", "int64",
    "float64",
];
const GGUF_MIN_SIZE: [u64; 13] = [1, 1, 2, 2, 4, 4, 4, 1, 8, 12, 8, 8, 8];

fn gguf_value(cursor: &mut Cursor<'_>, value_type: u32, depth: usize) -> Result<Json, WeightsError> {
    let width = match value_type {
        0 | 1 | 7 => 1,
        2 | 3 => 2,
        4..=6 => 4,
        10..=12 => 8,
        8 => {
            let bytes = cursor.string_bytes()?;
            return Ok(Json::Str(String::from_utf8_lossy(bytes).into_owned()));
        }
        9 => {
            if depth >= MAX_ARRAY_DEPTH {
                return werr("GGUF arrays are nested too deeply");
            }
            let item_type = cursor.u32()?;
            let count = cursor.u64()?;
            if item_type as usize >= GGUF_MIN_SIZE.len() {
                return werr(format!("unknown GGUF value type {item_type}"));
            }
            if count.saturating_mul(GGUF_MIN_SIZE[item_type as usize]) > cursor.remaining() as u64 {
                return werr("a GGUF array runs past the end of the file");
            }
            let mut items = Vec::with_capacity(count as usize);
            for _ in 0..count {
                items.push(gguf_value(cursor, item_type, depth + 1)?);
            }
            return Ok(Json::Array(items));
        }
        other => return werr(format!("unknown GGUF value type {other}")),
    };
    let raw = cursor.take(width)?;
    Ok(match value_type {
        0 => Json::Int(raw[0] as i64),
        1 => Json::Int(raw[0] as i8 as i64),
        2 => Json::Int(u16::from_le_bytes([raw[0], raw[1]]) as i64),
        3 => Json::Int(i16::from_le_bytes([raw[0], raw[1]]) as i64),
        4 => Json::Int(u32::from_le_bytes(raw.try_into().unwrap()) as i64),
        5 => Json::Int(i32::from_le_bytes(raw.try_into().unwrap()) as i64),
        6 => Json::Float(f32::from_le_bytes(raw.try_into().unwrap()) as f64),
        7 => match raw[0] {
            0 => Json::Bool(false),
            1 => Json::Bool(true),
            other => return werr(format!("bad GGUF boolean {other}")),
        },
        10 => {
            let value = u64::from_le_bytes(raw.try_into().unwrap());
            i64::try_from(value).map(Json::Int).unwrap_or(Json::Float(value as f64))
        }
        11 => Json::Int(i64::from_le_bytes(raw.try_into().unwrap())),
        _ => Json::Float(f64::from_le_bytes(raw.try_into().unwrap())),
    })
}

/// Lector de GGUF (versiones 2 y 3, little-endian) sobre una proyección.
pub struct GGUFReader {
    path: std::path::PathBuf,
    /// Versión del fichero.
    pub version: u32,
    /// Cada par clave/valor (listas como arrays JSON).
    pub metadata: Json,
    /// Tipo GGUF de cada clave (`"uint32"`, `"array"`...).
    pub metadata_types: Vec<(String, &'static str)>,
    /// `general.alignment` (32 por defecto).
    pub alignment: u64,
    /// Inicio de los datos.
    pub data_offset: usize,
    file_size: u64,
    inner: MappedTensors,
}

impl GGUFReader {
    /// Abre con los topes por defecto.
    pub fn open(path: impl AsRef<std::path::Path>) -> Result<GGUFReader, WeightsError> {
        GGUFReader::open_with(path, DEFAULT_MAX_TENSORS, DEFAULT_MAX_KV, DEFAULT_MAX_STRING_BYTES)
    }

    /// Abre comprobando cuentas, cadenas, tipos, alineación y límites.
    pub fn open_with(
        path: impl AsRef<std::path::Path>,
        max_tensors: u64,
        max_kv: u64,
        max_string_bytes: u64,
    ) -> Result<GGUFReader, WeightsError> {
        let path = path.as_ref().to_path_buf();
        let mapping = Mapping::open(&path)?;
        let data = mapping.bytes();
        let file_size = data.len();
        if file_size < 4 || &data[..4] != GGUF_MAGIC {
            return werr("not a GGUF file (bad magic)");
        }
        let mut cursor = Cursor {
            data,
            position: 4,
            max_string_bytes,
        };
        let version = cursor.u32()?;
        if version != 2 && version != 3 {
            if version & 0xFFFF == 0 && matches!(version >> 24, 2 | 3) {
                return werr("big-endian GGUF files are not supported");
            }
            if version == 1 {
                return werr("GGUF version 1 is not supported (use version 2 or 3)");
            }
            return werr(format!("unsupported GGUF version {version}"));
        }
        let tensor_count = cursor.u64()?;
        let kv_count = cursor.u64()?;
        if tensor_count > max_tensors {
            return werr(format!("{tensor_count} tensors exceed max_tensors"));
        }
        if kv_count > max_kv {
            return werr(format!("{kv_count} metadata entries exceed max_kv"));
        }
        let mut fields: Vec<(String, Json)> = Vec::new();
        let mut types = Vec::new();
        let mut seen = std::collections::HashSet::new();
        for _ in 0..kv_count {
            let key = cursor.text("a GGUF metadata key")?;
            if !seen.insert(key.clone()) {
                return werr(format!("the GGUF metadata repeats the key {}", repr(&key)));
            }
            let value_type = cursor.u32()?;
            let value = gguf_value(&mut cursor, value_type, 0)?;
            types.push((key.clone(), GGUF_TYPE_NAMES[value_type as usize]));
            fields.push((key, value));
        }
        let metadata = Json::Object(fields);
        let alignment = match metadata.get("general.alignment") {
            None => GGUF_DEFAULT_ALIGNMENT,
            Some(Json::Int(a)) if *a > 0 && (*a & (*a - 1)) == 0 => *a as u64,
            Some(other) => {
                return werr(format!(
                    "general.alignment must be a power of two, not {}",
                    other.dump()
                ))
            }
        };
        let mut infos = Vec::new();
        for _ in 0..tensor_count {
            let name = cursor.text("a GGUF tensor name")?;
            if name.is_empty() {
                return werr("a GGUF tensor has an empty name");
            }
            let n_dims = cursor.u32()? as usize;
            if n_dims > MAX_DIMS {
                return werr(format!("tensor {} has {n_dims} dimensions", repr(&name)));
            }
            let mut dims = Vec::with_capacity(n_dims);
            for _ in 0..n_dims {
                let dim = cursor.u64()?;
                if dim > i64::MAX as u64 {
                    return werr(format!("tensor {} has a bad dimension", repr(&name)));
                }
                dims.push(dim as usize);
            }
            let type_id = cursor.u32()?;
            let offset = cursor.u64()? as usize;
            let Some((dtype, block, block_bytes)) = ggml_type(type_id) else {
                return werr(format!("tensor {} has an unknown ggml type {type_id}", repr(&name)));
            };
            if block > 1 && (dims.is_empty() || dims[0] % block != 0) {
                return werr(format!(
                    "tensor {}: the inner dimension is not a multiple of the {dtype} block",
                    repr(&name)
                ));
            }
            let total = dims
                .iter()
                .try_fold(1usize, |acc, &d| acc.checked_mul(d))
                .unwrap_or(usize::MAX);
            let nbytes = (total / block).saturating_mul(block_bytes);
            if nbytes > file_size {
                return werr(format!("tensor {} is larger than the file", repr(&name)));
            }
            dims.reverse();
            infos.push((name, dims, dtype.to_string(), nbytes, offset));
        }
        let data_offset = cursor.position.div_ceil(alignment as usize) * alignment as usize;
        let mut order = Vec::new();
        let mut tensors = std::collections::HashMap::new();
        let mut spans = Vec::new();
        for (name, shape, dtype, nbytes, offset) in infos {
            if tensors.contains_key(&name) {
                return werr(format!("tensor {} appears twice", repr(&name)));
            }
            if offset % alignment as usize != 0 {
                return werr(format!("tensor {} is not aligned to {alignment}", repr(&name)));
            }
            if data_offset.saturating_add(offset).saturating_add(nbytes) > file_size {
                return werr(format!("tensor {} lies outside the file", repr(&name)));
            }
            spans.push((offset, offset + nbytes, name.clone()));
            order.push(name.clone());
            tensors.insert(name, (shape, dtype, nbytes, data_offset + offset));
        }
        check_overlaps(&mut spans)?;
        Ok(GGUFReader {
            path,
            version,
            metadata,
            metadata_types: types,
            alignment,
            data_offset,
            file_size: file_size as u64,
            inner: MappedTensors {
                mapping: std::sync::Mutex::new(Some(std::sync::Arc::new(mapping))),
                order,
                tensors,
            },
        })
    }
}

impl WeightsReader for GGUFReader {
    fn format(&self) -> &'static str {
        "gguf"
    }
    fn path(&self) -> &std::path::Path {
        &self.path
    }
    fn metadata(&self) -> &Json {
        &self.metadata
    }
    fn names(&self) -> Vec<String> {
        self.inner.order.clone()
    }
    fn contains(&self, name: &str) -> bool {
        self.inner.tensors.contains_key(name)
    }
    fn tensor(&self, name: &str) -> Result<WeightTensor, WeightsError> {
        self.inner.get(name)
    }
    fn file_size(&self) -> u64 {
        self.file_size
    }
    fn close(&self) {
        self.inner.close()
    }
    fn closed(&self) -> bool {
        self.inner.closed()
    }
    fn architecture(&self) -> Option<String> {
        self.metadata
            .get("general.architecture")
            .and_then(Json::as_str)
            .map(str::to_string)
    }
    fn name(&self) -> Option<String> {
        self.metadata
            .get("general.name")
            .and_then(Json::as_str)
            .map(str::to_string)
    }
    fn summary_extra(&self) -> Vec<(String, Json)> {
        vec![
            ("version".into(), Json::Int(self.version as i64)),
            ("alignment".into(), Json::Int(self.alignment as i64)),
        ]
    }
}

/// `"gguf"`, `"safetensors"` o `None` según los primeros bytes del fichero.
pub fn detect_weights_format(path: impl AsRef<std::path::Path>) -> Option<&'static str> {
    use std::io::Read;
    let mut file = std::fs::File::open(path).ok()?;
    let size = file.metadata().ok()?.len();
    let mut prefix = [0u8; 8];
    let read = file.read(&mut prefix).ok()?;
    if read >= 4 && &prefix[..4] == GGUF_MAGIC {
        return Some("gguf");
    }
    if read < 8 {
        return None;
    }
    let length = u64::from_le_bytes(prefix);
    if length < 2 || length > DEFAULT_MAX_HEADER_BYTES.min(size.saturating_sub(8)) {
        return None;
    }
    let mut header = vec![0u8; length as usize];
    file.read_exact(&mut header).ok()?;
    if header[0] != b'{' {
        return None;
    }
    let mut data = prefix.to_vec();
    data.extend_from_slice(&header);
    read_safetensors_header(&data, DEFAULT_MAX_HEADER_BYTES)
        .ok()
        .map(|_| "safetensors")
}

/// Abre `path` con el lector adecuado: `*.index.json` como
/// [`ShardedSafetensors`], el resto según su contenido.
pub fn open_weights(path: impl AsRef<std::path::Path>) -> Result<Box<dyn WeightsReader + Send + Sync>, WeightsError> {
    let path = path.as_ref();
    if path.to_string_lossy().ends_with(".index.json") {
        return Ok(Box::new(ShardedSafetensors::open(path)?));
    }
    match detect_weights_format(path) {
        Some("gguf") => Ok(Box::new(GGUFReader::open(path)?)),
        Some(_) => Ok(Box::new(SafetensorsReader::open(path)?)),
        None if !path.is_file() => werr(format!(
            "[Errno 2] No such file or directory: {}",
            repr(&path.to_string_lossy())
        )),
        None => werr(format!(
            "{} is not a safetensors or GGUF file",
            repr(&path.to_string_lossy())
        )),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn half_precision_round_trips() {
        for bits in 0..=u16::MAX {
            let value = f16_to_f32(bits);
            if value.is_nan() {
                continue;
            }
            assert_eq!(f64_to_f16_bits(value as f64), Some(bits), "{bits:#x}");
        }
        assert_eq!(f64_to_f16_bits(65504.0), Some(0x7BFF));
        assert_eq!(f64_to_f16_bits(65519.99), Some(0x7BFF));
        assert_eq!(f64_to_f16_bits(65520.0), None);
        assert_eq!(f64_to_f16_bits(1.0 + 2f64.powi(-11)), Some(0x3C00));
        assert_eq!(f64_to_f16_bits(1.0 + 3.0 * 2f64.powi(-11)), Some(0x3C02));
        assert_eq!(f64_to_f16_bits(2f64.powi(-25)), Some(0));
        assert_eq!(f64_to_f16_bits(2f64.powi(-25) * 1.0001), Some(1));
        assert_eq!(round_float(0.1, FloatKind::F16), 0.0999755859375);
        assert_eq!(round_float(1e6, FloatKind::F16), f64::INFINITY);
        assert_eq!(round_float(0.1, FloatKind::BF16), 0.10009765625);
        assert_eq!(bf16_bits(f64::NAN), 0x7FC0);
        assert_eq!(round_float(1e39, FloatKind::F32), f64::INFINITY);
    }

    #[test]
    fn plain_and_block_conversion() {
        let data = [0x00, 0x3C, 0x00, 0xC0];
        assert_eq!(convert("F16", &data, 2).unwrap(), TensorArray::F32(vec![1.0, -2.0]));
        assert_eq!(convert("I16", &data, 2).unwrap(), TensorArray::I64(vec![15360, -16384]));
        // Q8_0: d = 0.5, quants 0..31 con signo.
        let mut block = vec![0x00, 0x38];
        block.extend((0..32).map(|i: i32| (i - 16) as i8 as u8));
        let TensorArray::F32(values) = convert("Q8_0", &block, 32).unwrap() else {
            panic!()
        };
        assert_eq!(values[0], -8.0);
        assert_eq!(values[31], 7.5);
        assert!(convert("TQ1_0", &[0; 54], 256)
            .unwrap_err()
            .0
            .contains("not supported yet"));
    }
}
