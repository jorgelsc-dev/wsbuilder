//! Enteros de longitud variable (RFC 9000 seccion 16).
//!
//! Los dos bits altos del primer octeto dan la longitud: 1, 2, 4 u 8 octetos
//! para 6, 14, 30 o 62 bits. La codificacion no es canonica, asi que el
//! decodificador acepta formas mas largas de lo necesario.

use super::{QuicError, QuicResult};

/// Mayor valor que caben en los 62 bits.
pub const MAX_VARINT: u64 = (1 << 62) - 1;

/// Octetos de la codificacion mas corta de `value`.
pub fn varint_length(value: u64) -> usize {
    match value {
        0..=0x3f => 1,
        0x40..=0x3fff => 2,
        0x4000..=0x3fff_ffff => 4,
        _ => {
            assert!(value <= MAX_VARINT, "{value} exceeds the 62-bit varint range");
            8
        }
    }
}

/// Anade `value` a `out` con la forma mas corta.
pub fn encode_varint(value: u64, out: &mut Vec<u8>) {
    encode_varint_len(value, varint_length(value), out).expect("shortest form always fits");
}

/// Anade `value` con una anchura forzada (1, 2, 4 u 8), aun legal.
pub fn encode_varint_len(value: u64, length: usize, out: &mut Vec<u8>) -> QuicResult<()> {
    let prefix = match length {
        1 => 0u64,
        2 => 1,
        4 => 2,
        8 => 3,
        _ => return Err(QuicError::new("a varint is 1, 2, 4 or 8 octets")),
    };
    if value > MAX_VARINT || varint_length(value) > length {
        return Err(QuicError::new(format!("{value} does not fit in {length} octets")));
    }
    let tagged = value | (prefix << (length * 8 - 2));
    out.extend_from_slice(&tagged.to_be_bytes()[8 - length..]);
    Ok(())
}

/// `value` codificado como vector nuevo.
pub fn varint(value: u64) -> Vec<u8> {
    let mut out = Vec::with_capacity(8);
    encode_varint(value, &mut out);
    out
}

/// Decodifica un varint: `(valor, siguiente_offset)`.
pub fn decode_varint(data: &[u8], offset: usize) -> QuicResult<(u64, usize)> {
    let first = *data.get(offset).ok_or_else(|| QuicError::new("truncated varint"))?;
    let length = 1usize << (first >> 6);
    let end = offset + length;
    if end > data.len() {
        return Err(QuicError::new("varint runs past the end of the buffer"));
    }
    let mut value = (first & 0x3f) as u64;
    for b in &data[offset + 1..end] {
        value = (value << 8) | *b as u64;
    }
    Ok((value, end))
}

/// Bloque precedido de su longitud: `(contenido, siguiente_offset)`.
pub fn decode_varint_prefixed_bytes(data: &[u8], offset: usize) -> QuicResult<(&[u8], usize)> {
    let (length, offset) = decode_varint(data, offset)?;
    let end = offset
        .checked_add(usize::try_from(length).unwrap_or(usize::MAX))
        .filter(|e| *e <= data.len())
        .ok_or_else(|| QuicError::new("length-prefixed field runs past the end of the buffer"))?;
    Ok((&data[offset..end], end))
}

pub fn encode_varint_prefixed_bytes(payload: &[u8], out: &mut Vec<u8>) {
    encode_varint(payload.len() as u64, out);
    out.extend_from_slice(payload);
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::crypto::hex;

    #[test]
    fn rfc9000_examples() {
        // RFC 9000 A.1
        for (encoded, value) in [
            ("c2197c5eff14e88c", 151_288_809_941_952_652u64),
            ("9d7f3e7d", 494_878_333),
            ("7bbd", 15_293),
            ("25", 37),
            ("4025", 37),
        ] {
            let bytes: Vec<u8> = (0..encoded.len() / 2)
                .map(|i| u8::from_str_radix(&encoded[2 * i..2 * i + 2], 16).unwrap())
                .collect();
            assert_eq!(decode_varint(&bytes, 0).unwrap(), (value, bytes.len()));
            if encoded != "4025" {
                assert_eq!(hex(&varint(value)), encoded);
            }
        }
        let mut out = Vec::new();
        encode_varint_len(37, 2, &mut out).unwrap();
        assert_eq!(hex(&out), "4025");
        assert!(encode_varint_len(1 << 20, 2, &mut out).is_err());
        assert!(decode_varint(&[0x80, 1], 0).is_err());
        assert_eq!(varint_length(MAX_VARINT), 8);
    }
}
