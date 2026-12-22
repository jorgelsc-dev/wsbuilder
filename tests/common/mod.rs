//! Utilidades compartidas por las pruebas con datos de referencia.

#![allow(dead_code)]

use wsbuilder::json::Json;

/// Un flotante en hexadecimal (`-0x1.8p+1`, `inf`, `nan`) como `f64`.
pub fn hex_float(text: &str) -> f64 {
    let (negative, rest) = match text.strip_prefix('-') {
        Some(rest) => (true, rest),
        None => (false, text),
    };
    let value = match rest {
        "inf" => f64::INFINITY,
        "nan" => f64::NAN,
        _ => {
            let rest = rest.strip_prefix("0x").expect("hex float");
            let (mantissa, exponent) = rest.split_once('p').expect("exponent");
            let exponent: i32 = exponent.parse().unwrap();
            let (whole, fraction) = mantissa.split_once('.').unwrap_or((mantissa, ""));
            let mut bits: u64 = u64::from_str_radix(whole, 16).unwrap();
            for digit in fraction.chars() {
                bits = (bits << 4) | digit.to_digit(16).unwrap() as u64;
            }
            let shift = exponent - 4 * fraction.len() as i32;
            // bits tiene a lo sumo 53 bits significativos: exacto en f64.
            (bits as f64) * 2f64.powi(shift.max(-1022)) * 2f64.powi((shift + 1022).min(0))
        }
    };
    if negative {
        -value
    } else {
        value
    }
}

/// Una lista JSON de `float.hex()`.
pub fn hexes(value: &Json) -> Vec<f64> {
    value
        .as_array()
        .expect("list")
        .iter()
        .map(|v| hex_float(v.as_str().expect("hex string")))
        .collect()
}

/// Compara dobles bit a bit (cualquier NaN vale por cualquier NaN).
pub fn same_doubles(actual: &[f64], expected: &[f64]) -> bool {
    actual.len() == expected.len()
        && actual
            .iter()
            .zip(expected)
            .all(|(a, b)| (a.is_nan() && b.is_nan()) || a.to_bits() == b.to_bits())
}
