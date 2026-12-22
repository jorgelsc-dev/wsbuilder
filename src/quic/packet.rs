//! Formatos de paquete QUIC (RFC 9000 seccion 17).
//!
//! Las cabeceras largas llevan version y ambos ids de conexion y se usan hasta
//! terminar el handshake; las cortas solo el id de destino. Varios paquetes
//! pueden compartir un datagrama UDP, asi que el parser dice cuanto consumio.

use super::varint::{decode_varint, encode_varint};
use super::{QuicError, QuicResult};

pub const PACKET_INITIAL: u8 = 0x00;
pub const PACKET_ZERO_RTT: u8 = 0x01;
pub const PACKET_HANDSHAKE: u8 = 0x02;
pub const PACKET_RETRY: u8 = 0x03;
pub const HEADER_FORM_LONG: u8 = 0x80;
pub const FIXED_BIT: u8 = 0x40;
pub const MAX_CONNECTION_ID_LENGTH: usize = 20;
pub const MIN_INITIAL_DATAGRAM: usize = 1200;

/// Id de conexion aleatorio.
pub fn new_connection_id(length: usize) -> Vec<u8> {
    assert!(
        length <= MAX_CONNECTION_ID_LENGTH,
        "connection ids are at most 20 octets"
    );
    let mut cid = vec![0u8; length];
    crate::crypto::random_bytes(&mut cid);
    cid
}

pub fn is_long_header(first_byte: u8) -> bool {
    first_byte & HEADER_FORM_LONG != 0
}

pub fn long_packet_name(packet_type: u8) -> &'static str {
    match packet_type {
        PACKET_INITIAL => "Initial",
        PACKET_ZERO_RTT => "0-RTT",
        PACKET_HANDSHAKE => "Handshake",
        PACKET_RETRY => "Retry",
        _ => "Unknown",
    }
}

/// Campos de un paquete de cabecera larga, aun protegido.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LongHeader {
    pub packet_type: u8,
    pub version: u32,
    pub destination_cid: Vec<u8>,
    pub source_cid: Vec<u8>,
    /// Token de un Initial; en un Retry, todo lo que sigue a los ids.
    pub token: Vec<u8>,
    /// Campo Length: numero de paquete mas carga protegida.
    pub length: usize,
    /// Offset (en el datagrama) donde empieza el numero de paquete.
    pub payload_offset: usize,
    /// Octetos del paquete completo.
    pub packet_length: usize,
    pub first_byte: u8,
}

impl LongHeader {
    pub fn name(&self) -> &'static str {
        long_packet_name(self.packet_type)
    }

    pub fn describe(&self) -> crate::json::Json {
        crate::obj! {
            "type" => self.name(),
            "version" => format!("0x{:08x}", self.version),
            "destination_cid" => crate::crypto::hex(&self.destination_cid),
            "source_cid" => crate::crypto::hex(&self.source_cid),
            "token_length" => self.token.len(),
            "length" => self.length,
        }
    }
}

fn read_connection_id(data: &[u8], offset: usize) -> QuicResult<(Vec<u8>, usize)> {
    let length = *data
        .get(offset)
        .ok_or_else(|| QuicError::new("truncated connection id length"))? as usize;
    if length > MAX_CONNECTION_ID_LENGTH {
        return Err(QuicError::new("connection id longer than 20 octets"));
    }
    let end = offset + 1 + length;
    if end > data.len() {
        return Err(QuicError::new("connection id runs past the datagram"));
    }
    Ok((data[offset + 1..end].to_vec(), end))
}

fn checked_end(offset: usize, length: u64, total: usize, what: &str) -> QuicResult<usize> {
    usize::try_from(length)
        .ok()
        .and_then(|l| offset.checked_add(l))
        .filter(|e| *e <= total)
        .ok_or_else(|| QuicError::new(format!("{what} runs past the datagram")))
}

/// Analiza un paquete de cabecera larga que empieza en `offset`.
pub fn parse_long_header(data: &[u8], offset: usize) -> QuicResult<LongHeader> {
    let start = offset;
    let first = *data.get(offset).ok_or_else(|| QuicError::new("empty packet"))?;
    if !is_long_header(first) {
        return Err(QuicError::new("not a long header"));
    }
    if first & FIXED_BIT == 0 {
        return Err(QuicError::new("fixed bit is not set"));
    }
    let mut offset = offset + 1;
    if offset + 4 > data.len() {
        return Err(QuicError::new("truncated version"));
    }
    let version = u32::from_be_bytes([data[offset], data[offset + 1], data[offset + 2], data[offset + 3]]);
    offset += 4;
    let (destination_cid, o) = read_connection_id(data, offset)?;
    let (source_cid, o) = read_connection_id(data, o)?;
    offset = o;
    let packet_type = (first & 0x30) >> 4;
    let mut token = Vec::new();
    if packet_type == PACKET_INITIAL {
        let (token_length, o) = decode_varint(data, offset)?;
        let end = checked_end(o, token_length, data.len(), "token")?;
        token = data[o..end].to_vec();
        offset = end;
    } else if packet_type == PACKET_RETRY {
        return Ok(LongHeader {
            packet_type,
            version,
            destination_cid,
            source_cid,
            token: data[offset..].to_vec(),
            length: data.len() - offset,
            payload_offset: offset,
            packet_length: data.len() - start,
            first_byte: first,
        });
    }
    let (length, o) = decode_varint(data, offset)?;
    let end = checked_end(o, length, data.len(), "packet length")?;
    Ok(LongHeader {
        packet_type,
        version,
        destination_cid,
        source_cid,
        token,
        length: length as usize,
        payload_offset: o,
        packet_length: end - start,
        first_byte: first,
    })
}

/// Cabecera larga sin proteger que termina con el numero de paquete.
#[allow(clippy::too_many_arguments)]
pub fn build_long_header(
    packet_type: u8,
    version: u32,
    destination_cid: &[u8],
    source_cid: &[u8],
    packet_number: u64,
    packet_number_length: usize,
    payload_length: usize,
    token: &[u8],
) -> Vec<u8> {
    assert!(
        (1..=4).contains(&packet_number_length),
        "a packet number is 1 to 4 octets"
    );
    let first = HEADER_FORM_LONG | FIXED_BIT | ((packet_type & 0x03) << 4) | (packet_number_length as u8 - 1);
    let mut header = vec![first];
    header.extend_from_slice(&version.to_be_bytes());
    header.push(destination_cid.len() as u8);
    header.extend_from_slice(destination_cid);
    header.push(source_cid.len() as u8);
    header.extend_from_slice(source_cid);
    if packet_type == PACKET_INITIAL {
        encode_varint(token.len() as u64, &mut header);
        header.extend_from_slice(token);
    }
    encode_varint((packet_number_length + payload_length) as u64, &mut header);
    header.extend_from_slice(&packet_number.to_be_bytes()[8 - packet_number_length..]);
    header
}

pub fn build_short_header(
    destination_cid: &[u8],
    packet_number: u64,
    packet_number_length: usize,
    key_phase: u8,
) -> Vec<u8> {
    assert!(
        (1..=4).contains(&packet_number_length),
        "a packet number is 1 to 4 octets"
    );
    let mut header = vec![FIXED_BIT | ((key_phase & 1) << 2) | (packet_number_length as u8 - 1)];
    header.extend_from_slice(destination_cid);
    header.extend_from_slice(&packet_number.to_be_bytes()[8 - packet_number_length..]);
    header
}

/// Paquete Retry: sin numero ni carga, solo un token nuevo y la etiqueta.
pub fn build_retry(version: u32, destination_cid: &[u8], source_cid: &[u8], token: &[u8], tag: &[u8]) -> Vec<u8> {
    let mut out = vec![HEADER_FORM_LONG | FIXED_BIT | (PACKET_RETRY << 4)];
    out.extend_from_slice(&version.to_be_bytes());
    out.push(destination_cid.len() as u8);
    out.extend_from_slice(destination_cid);
    out.push(source_cid.len() as u8);
    out.extend_from_slice(source_cid);
    out.extend_from_slice(token);
    out.extend_from_slice(tag);
    out
}

/// Las cabeceras cortas no dicen su longitud: hay que conocer la del id.
pub fn parse_short_header(data: &[u8], connection_id_length: usize) -> QuicResult<(&[u8], usize)> {
    let first = *data.first().ok_or_else(|| QuicError::new("empty packet"))?;
    if is_long_header(first) {
        return Err(QuicError::new("not a short header"));
    }
    if first & FIXED_BIT == 0 {
        return Err(QuicError::new("fixed bit is not set"));
    }
    let end = 1 + connection_id_length;
    if end > data.len() {
        return Err(QuicError::new("truncated connection id"));
    }
    Ok((&data[1..end], end))
}

/// Paquetes coalescidos en un datagrama (el corto, si hay, va al final).
pub fn split_packets(datagram: &[u8]) -> QuicResult<Vec<&[u8]>> {
    let mut out = Vec::new();
    let mut offset = 0;
    while offset < datagram.len() {
        if !is_long_header(datagram[offset]) {
            out.push(&datagram[offset..]);
            break;
        }
        let header = parse_long_header(datagram, offset)?;
        out.push(&datagram[offset..offset + header.packet_length]);
        offset += header.packet_length.max(1);
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn long_header_roundtrip() {
        let header = build_long_header(PACKET_INITIAL, 1, &[1, 2, 3], &[4; 8], 7, 4, 100, b"tok");
        let mut datagram = header.clone();
        datagram.extend(vec![0u8; 100]);
        let parsed = parse_long_header(&datagram, 0).unwrap();
        assert_eq!(parsed.packet_type, PACKET_INITIAL);
        assert_eq!(parsed.destination_cid, vec![1, 2, 3]);
        assert_eq!(parsed.token, b"tok");
        assert_eq!(parsed.length, 104);
        assert_eq!(parsed.payload_offset, header.len() - 4);
        assert_eq!(parsed.packet_length, datagram.len());
        assert!(parse_long_header(&datagram[..50], 0).is_err());
        let short = build_short_header(&[9; 8], 5, 4, 0);
        assert_eq!(parse_short_header(&short, 8).unwrap().0, &[9; 8]);
        let retry = build_retry(1, &[1], &[2, 2], b"token", &[0; 16]);
        let parsed = parse_long_header(&retry, 0).unwrap();
        assert_eq!(parsed.packet_type, PACKET_RETRY);
        assert_eq!(parsed.token.len(), 5 + 16);
    }
}
