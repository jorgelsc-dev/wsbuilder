//! Frames QUIC (RFC 9000 seccion 19).
//!
//! La carga de un paquete es una secuencia de frames sin separadores. Lo que
//! se retransmite son frames, no paquetes: los de un paquete perdido viajan en
//! otro nuevo con otro numero.

use super::varint::{decode_varint, encode_varint, varint_length};
use super::{QuicError, QuicResult};

pub const FRAME_PADDING: u64 = 0x00;
pub const FRAME_PING: u64 = 0x01;
pub const FRAME_ACK: u64 = 0x02;
pub const FRAME_ACK_ECN: u64 = 0x03;
pub const FRAME_RESET_STREAM: u64 = 0x04;
pub const FRAME_STOP_SENDING: u64 = 0x05;
pub const FRAME_CRYPTO: u64 = 0x06;
pub const FRAME_NEW_TOKEN: u64 = 0x07;
/// 0x08 a 0x0f: los bits bajos son banderas.
pub const FRAME_STREAM_BASE: u64 = 0x08;
pub const FRAME_MAX_DATA: u64 = 0x10;
pub const FRAME_MAX_STREAM_DATA: u64 = 0x11;
pub const FRAME_MAX_STREAMS_BIDI: u64 = 0x12;
pub const FRAME_MAX_STREAMS_UNI: u64 = 0x13;
pub const FRAME_DATA_BLOCKED: u64 = 0x14;
pub const FRAME_STREAM_DATA_BLOCKED: u64 = 0x15;
pub const FRAME_STREAMS_BLOCKED_BIDI: u64 = 0x16;
pub const FRAME_STREAMS_BLOCKED_UNI: u64 = 0x17;
pub const FRAME_NEW_CONNECTION_ID: u64 = 0x18;
pub const FRAME_RETIRE_CONNECTION_ID: u64 = 0x19;
pub const FRAME_PATH_CHALLENGE: u64 = 0x1a;
pub const FRAME_PATH_RESPONSE: u64 = 0x1b;
pub const FRAME_CONNECTION_CLOSE: u64 = 0x1c;
pub const FRAME_CONNECTION_CLOSE_APP: u64 = 0x1d;
pub const FRAME_HANDSHAKE_DONE: u64 = 0x1e;

pub const STREAM_FIN: u64 = 0x01;
pub const STREAM_LEN: u64 = 0x02;
pub const STREAM_OFF: u64 = 0x04;

// Codigos de error de transporte (RFC 9000 seccion 20.1).
pub const NO_ERROR: u64 = 0x00;
pub const INTERNAL_ERROR: u64 = 0x01;
pub const CONNECTION_REFUSED: u64 = 0x02;
pub const FLOW_CONTROL_ERROR: u64 = 0x03;
pub const STREAM_LIMIT_ERROR: u64 = 0x04;
pub const STREAM_STATE_ERROR: u64 = 0x05;
pub const FINAL_SIZE_ERROR: u64 = 0x06;
pub const FRAME_ENCODING_ERROR: u64 = 0x07;
pub const TRANSPORT_PARAMETER_ERROR: u64 = 0x08;
pub const PROTOCOL_VIOLATION: u64 = 0x0a;
pub const CRYPTO_BUFFER_EXCEEDED: u64 = 0x0d;

/// ACK: el mayor numero reconocido, el rango contiguo por debajo y pares
/// `(hueco, longitud)` como los pone en el cable la seccion 19.3.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct AckFrame {
    pub largest: u64,
    pub delay: u64,
    pub first_range: u64,
    pub ranges: Vec<(u64, u64)>,
    pub ecn: Option<(u64, u64, u64)>,
}

impl AckFrame {
    /// Describe numeros recibidos como lo hace un ACK.
    pub fn from_numbers(numbers: &[u64]) -> Option<AckFrame> {
        let mut ordered: Vec<u64> = numbers.to_vec();
        ordered.sort_unstable_by(|a, b| b.cmp(a));
        ordered.dedup();
        let largest = *ordered.first()?;
        let mut index = 0;
        let mut run = 0;
        while index + 1 < ordered.len() && ordered[index + 1] + 1 == ordered[index] {
            index += 1;
            run += 1;
        }
        let mut frame = AckFrame {
            largest,
            first_range: run,
            ..AckFrame::default()
        };
        while index + 1 < ordered.len() {
            let smallest = ordered[index];
            index += 1;
            let gap = smallest - ordered[index] - 2;
            let mut run = 0;
            while index + 1 < ordered.len() && ordered[index + 1] + 1 == ordered[index] {
                index += 1;
                run += 1;
            }
            frame.ranges.push((gap, run));
        }
        Some(frame)
    }

    /// Intervalos cerrados `[menor, mayor]` reconocidos, de mayor a menor.
    pub fn intervals(&self) -> Vec<(u64, u64)> {
        let mut out = Vec::new();
        let Some(mut smallest) = self.largest.checked_sub(self.first_range) else {
            return out;
        };
        out.push((smallest, self.largest));
        for (gap, length) in &self.ranges {
            let Some(largest) = smallest.checked_sub(gap.saturating_add(2)) else {
                break;
            };
            smallest = largest.saturating_sub(*length);
            out.push((smallest, largest));
        }
        out
    }
}

/// Un frame decodificado o por enviar.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Frame {
    Ping,
    HandshakeDone,
    Ack(AckFrame),
    Crypto {
        offset: u64,
        data: Vec<u8>,
    },
    Stream {
        stream_id: u64,
        offset: u64,
        data: Vec<u8>,
        fin: bool,
    },
    ConnectionClose {
        error_code: u64,
        frame_type: u64,
        reason: Vec<u8>,
        application: bool,
    },
    MaxData(u64),
    MaxStreamData {
        stream_id: u64,
        maximum: u64,
    },
    MaxStreams {
        maximum: u64,
        bidirectional: bool,
    },
    NewConnectionId {
        sequence_number: u64,
        retire_prior_to: u64,
        connection_id: Vec<u8>,
        stateless_reset_token: [u8; 16],
    },
    PathChallenge([u8; 8]),
    PathResponse([u8; 8]),
    ResetStream {
        stream_id: u64,
        error_code: u64,
        final_size: u64,
    },
    StopSending {
        stream_id: u64,
        error_code: u64,
    },
    DataBlocked(u64),
    StreamDataBlocked {
        stream_id: u64,
        maximum: u64,
    },
}

impl Frame {
    /// `CONNECTION_CLOSE` de transporte.
    pub fn close(error_code: u64, reason: &str) -> Frame {
        Frame::ConnectionClose {
            error_code,
            frame_type: 0,
            reason: reason.as_bytes().to_vec(),
            application: false,
        }
    }

    /// RFC 9000 13.2.1: ni ACK ni CONNECTION_CLOSE piden acuse.
    pub fn is_ack_eliciting(&self) -> bool {
        !matches!(self, Frame::Ack(_) | Frame::ConnectionClose { .. })
    }

    pub fn serialize(&self, out: &mut Vec<u8>) {
        match self {
            Frame::Ping => encode_varint(FRAME_PING, out),
            Frame::HandshakeDone => encode_varint(FRAME_HANDSHAKE_DONE, out),
            Frame::Ack(ack) => {
                encode_varint(if ack.ecn.is_some() { FRAME_ACK_ECN } else { FRAME_ACK }, out);
                encode_varint(ack.largest, out);
                encode_varint(ack.delay, out);
                encode_varint(ack.ranges.len() as u64, out);
                encode_varint(ack.first_range, out);
                for (gap, length) in &ack.ranges {
                    encode_varint(*gap, out);
                    encode_varint(*length, out);
                }
                if let Some((a, b, c)) = ack.ecn {
                    encode_varint(a, out);
                    encode_varint(b, out);
                    encode_varint(c, out);
                }
            }
            Frame::Crypto { offset, data } => {
                encode_varint(FRAME_CRYPTO, out);
                encode_varint(*offset, out);
                encode_varint(data.len() as u64, out);
                out.extend_from_slice(data);
            }
            Frame::Stream {
                stream_id,
                offset,
                data,
                fin,
            } => {
                let mut kind = FRAME_STREAM_BASE | STREAM_LEN;
                if *offset != 0 {
                    kind |= STREAM_OFF;
                }
                if *fin {
                    kind |= STREAM_FIN;
                }
                encode_varint(kind, out);
                encode_varint(*stream_id, out);
                if *offset != 0 {
                    encode_varint(*offset, out);
                }
                encode_varint(data.len() as u64, out);
                out.extend_from_slice(data);
            }
            Frame::ConnectionClose {
                error_code,
                frame_type,
                reason,
                application,
            } => {
                encode_varint(
                    if *application {
                        FRAME_CONNECTION_CLOSE_APP
                    } else {
                        FRAME_CONNECTION_CLOSE
                    },
                    out,
                );
                encode_varint(*error_code, out);
                if !application {
                    encode_varint(*frame_type, out);
                }
                encode_varint(reason.len() as u64, out);
                out.extend_from_slice(reason);
            }
            Frame::MaxData(m) => {
                encode_varint(FRAME_MAX_DATA, out);
                encode_varint(*m, out);
            }
            Frame::MaxStreamData { stream_id, maximum } => {
                encode_varint(FRAME_MAX_STREAM_DATA, out);
                encode_varint(*stream_id, out);
                encode_varint(*maximum, out);
            }
            Frame::MaxStreams { maximum, bidirectional } => {
                encode_varint(
                    if *bidirectional {
                        FRAME_MAX_STREAMS_BIDI
                    } else {
                        FRAME_MAX_STREAMS_UNI
                    },
                    out,
                );
                encode_varint(*maximum, out);
            }
            Frame::NewConnectionId {
                sequence_number,
                retire_prior_to,
                connection_id,
                stateless_reset_token,
            } => {
                encode_varint(FRAME_NEW_CONNECTION_ID, out);
                encode_varint(*sequence_number, out);
                encode_varint(*retire_prior_to, out);
                out.push(connection_id.len() as u8);
                out.extend_from_slice(connection_id);
                out.extend_from_slice(stateless_reset_token);
            }
            Frame::PathChallenge(d) => {
                encode_varint(FRAME_PATH_CHALLENGE, out);
                out.extend_from_slice(d);
            }
            Frame::PathResponse(d) => {
                encode_varint(FRAME_PATH_RESPONSE, out);
                out.extend_from_slice(d);
            }
            Frame::ResetStream {
                stream_id,
                error_code,
                final_size,
            } => {
                encode_varint(FRAME_RESET_STREAM, out);
                encode_varint(*stream_id, out);
                encode_varint(*error_code, out);
                encode_varint(*final_size, out);
            }
            Frame::StopSending { stream_id, error_code } => {
                encode_varint(FRAME_STOP_SENDING, out);
                encode_varint(*stream_id, out);
                encode_varint(*error_code, out);
            }
            Frame::DataBlocked(m) => {
                encode_varint(FRAME_DATA_BLOCKED, out);
                encode_varint(*m, out);
            }
            Frame::StreamDataBlocked { stream_id, maximum } => {
                encode_varint(FRAME_STREAM_DATA_BLOCKED, out);
                encode_varint(*stream_id, out);
                encode_varint(*maximum, out);
            }
        }
    }

    pub fn to_bytes(&self) -> Vec<u8> {
        let mut out = Vec::new();
        self.serialize(&mut out);
        out
    }

    /// Octetos que ocupa serializado.
    pub fn encoded_len(&self) -> usize {
        match self {
            Frame::Crypto { offset, data } => {
                1 + varint_length(*offset) + varint_length(data.len() as u64) + data.len()
            }
            Frame::Stream {
                stream_id,
                offset,
                data,
                ..
            } => {
                1 + varint_length(*stream_id)
                    + if *offset != 0 { varint_length(*offset) } else { 0 }
                    + varint_length(data.len() as u64)
                    + data.len()
            }
            other => other.to_bytes().len(),
        }
    }
}

pub fn serialize_frames(frames: &[Frame]) -> Vec<u8> {
    let mut out = Vec::new();
    for f in frames {
        f.serialize(&mut out);
    }
    out
}

fn take(data: &[u8], offset: usize, length: u64, what: &str) -> QuicResult<(Vec<u8>, usize)> {
    let end = usize::try_from(length)
        .ok()
        .and_then(|l| offset.checked_add(l))
        .filter(|e| *e <= data.len())
        .ok_or_else(|| QuicError::new(format!("{what} runs past the packet")))?;
    Ok((data[offset..end].to_vec(), end))
}

fn eight(data: &[u8], offset: usize) -> QuicResult<([u8; 8], usize)> {
    let slice = data
        .get(offset..offset + 8)
        .ok_or_else(|| QuicError::new("path frame runs past the packet"))?;
    let mut out = [0u8; 8];
    out.copy_from_slice(slice);
    Ok((out, offset + 8))
}

/// Decodifica todos los frames de una carga, en orden. PADDING se salta.
pub fn parse_frames(data: &[u8]) -> QuicResult<Vec<Frame>> {
    let mut offset = 0;
    let mut frames = Vec::new();
    let v = |o: usize| decode_varint(data, o);
    while offset < data.len() {
        let (kind, o) = v(offset)?;
        offset = o;
        match kind {
            FRAME_PADDING => {
                while offset < data.len() && data[offset] == 0 {
                    offset += 1;
                }
            }
            FRAME_PING => frames.push(Frame::Ping),
            FRAME_HANDSHAKE_DONE => frames.push(Frame::HandshakeDone),
            FRAME_ACK | FRAME_ACK_ECN => {
                let (largest, o) = v(offset)?;
                let (delay, o) = v(o)?;
                let (count, o) = v(o)?;
                let (first_range, mut o) = v(o)?;
                if count > (data.len() as u64) {
                    return Err(QuicError::new("ACK range count exceeds the packet"));
                }
                let mut ranges = Vec::with_capacity(count as usize);
                for _ in 0..count {
                    let (gap, o2) = v(o)?;
                    let (length, o3) = v(o2)?;
                    ranges.push((gap, length));
                    o = o3;
                }
                let mut ecn = None;
                if kind == FRAME_ACK_ECN {
                    let (a, o2) = v(o)?;
                    let (b, o3) = v(o2)?;
                    let (c, o4) = v(o3)?;
                    ecn = Some((a, b, c));
                    o = o4;
                }
                offset = o;
                frames.push(Frame::Ack(AckFrame {
                    largest,
                    delay,
                    first_range,
                    ranges,
                    ecn,
                }));
            }
            FRAME_CRYPTO => {
                let (crypto_offset, o) = v(offset)?;
                let (length, o) = v(o)?;
                let (payload, end) = take(data, o, length, "CRYPTO frame")?;
                frames.push(Frame::Crypto {
                    offset: crypto_offset,
                    data: payload,
                });
                offset = end;
            }
            0x08..=0x0f => {
                let (stream_id, mut o) = v(offset)?;
                let mut stream_offset = 0;
                if kind & STREAM_OFF != 0 {
                    (stream_offset, o) = v(o)?;
                }
                let (payload, end) = if kind & STREAM_LEN != 0 {
                    let (length, o2) = v(o)?;
                    take(data, o2, length, "STREAM frame")?
                } else {
                    (data[o..].to_vec(), data.len())
                };
                frames.push(Frame::Stream {
                    stream_id,
                    offset: stream_offset,
                    data: payload,
                    fin: kind & STREAM_FIN != 0,
                });
                offset = end;
            }
            FRAME_CONNECTION_CLOSE | FRAME_CONNECTION_CLOSE_APP => {
                let (error_code, mut o) = v(offset)?;
                let mut frame_type = 0;
                if kind == FRAME_CONNECTION_CLOSE {
                    (frame_type, o) = v(o)?;
                }
                let (length, o) = v(o)?;
                let (reason, end) = take(data, o, length, "CONNECTION_CLOSE reason")?;
                frames.push(Frame::ConnectionClose {
                    error_code,
                    frame_type,
                    reason,
                    application: kind == FRAME_CONNECTION_CLOSE_APP,
                });
                offset = end;
            }
            FRAME_MAX_DATA => {
                let (m, o) = v(offset)?;
                frames.push(Frame::MaxData(m));
                offset = o;
            }
            FRAME_MAX_STREAM_DATA => {
                let (stream_id, o) = v(offset)?;
                let (maximum, o) = v(o)?;
                frames.push(Frame::MaxStreamData { stream_id, maximum });
                offset = o;
            }
            FRAME_MAX_STREAMS_BIDI | FRAME_MAX_STREAMS_UNI => {
                let (maximum, o) = v(offset)?;
                frames.push(Frame::MaxStreams {
                    maximum,
                    bidirectional: kind == FRAME_MAX_STREAMS_BIDI,
                });
                offset = o;
            }
            FRAME_PATH_CHALLENGE => {
                let (d, o) = eight(data, offset)?;
                frames.push(Frame::PathChallenge(d));
                offset = o;
            }
            FRAME_PATH_RESPONSE => {
                let (d, o) = eight(data, offset)?;
                frames.push(Frame::PathResponse(d));
                offset = o;
            }
            FRAME_NEW_TOKEN => {
                let (length, o) = v(offset)?;
                offset = take(data, o, length, "NEW_TOKEN")?.1;
            }
            FRAME_NEW_CONNECTION_ID => {
                let (sequence_number, o) = v(offset)?;
                let (retire_prior_to, o) = v(o)?;
                let length = *data
                    .get(o)
                    .ok_or_else(|| QuicError::new("truncated NEW_CONNECTION_ID"))? as u64;
                let (connection_id, o) = take(data, o + 1, length, "NEW_CONNECTION_ID")?;
                let (token, o) = take(data, o, 16, "NEW_CONNECTION_ID")?;
                let mut stateless_reset_token = [0u8; 16];
                stateless_reset_token.copy_from_slice(&token);
                frames.push(Frame::NewConnectionId {
                    sequence_number,
                    retire_prior_to,
                    connection_id,
                    stateless_reset_token,
                });
                offset = o;
            }
            FRAME_RETIRE_CONNECTION_ID | FRAME_STREAMS_BLOCKED_BIDI | FRAME_STREAMS_BLOCKED_UNI => {
                offset = v(offset)?.1;
            }
            FRAME_RESET_STREAM => {
                let (stream_id, o) = v(offset)?;
                let (error_code, o) = v(o)?;
                let (final_size, o) = v(o)?;
                frames.push(Frame::ResetStream {
                    stream_id,
                    error_code,
                    final_size,
                });
                offset = o;
            }
            FRAME_STOP_SENDING => {
                let (stream_id, o) = v(offset)?;
                let (error_code, o) = v(o)?;
                frames.push(Frame::StopSending { stream_id, error_code });
                offset = o;
            }
            FRAME_DATA_BLOCKED => {
                let (m, o) = v(offset)?;
                frames.push(Frame::DataBlocked(m));
                offset = o;
            }
            FRAME_STREAM_DATA_BLOCKED => {
                let (stream_id, o) = v(offset)?;
                let (maximum, o) = v(o)?;
                frames.push(Frame::StreamDataBlocked { stream_id, maximum });
                offset = o;
            }
            other => return Err(QuicError::new(format!("unknown frame type 0x{other:x}"))),
        }
    }
    Ok(frames)
}

/// Rellena con PADDING hasta `size`.
pub fn pad_to(payload: &mut Vec<u8>, size: usize) {
    if payload.len() < size {
        payload.resize(size, 0);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn roundtrip_and_ack_ranges() {
        let frames = vec![
            Frame::Ping,
            Frame::Crypto {
                offset: 70000,
                data: b"hello".to_vec(),
            },
            Frame::Stream {
                stream_id: 4,
                offset: 0,
                data: b"abc".to_vec(),
                fin: true,
            },
            Frame::Stream {
                stream_id: 8,
                offset: 99,
                data: vec![],
                fin: false,
            },
            Frame::close(0x10a, "bye"),
            Frame::MaxData(1 << 20),
            Frame::MaxStreamData {
                stream_id: 0,
                maximum: 5,
            },
            Frame::MaxStreams {
                maximum: 100,
                bidirectional: false,
            },
            Frame::PathChallenge([7; 8]),
            Frame::ResetStream {
                stream_id: 4,
                error_code: 0x10c,
                final_size: 10,
            },
            Frame::StopSending {
                stream_id: 4,
                error_code: 1,
            },
            Frame::DataBlocked(9),
            Frame::StreamDataBlocked {
                stream_id: 4,
                maximum: 3,
            },
            Frame::HandshakeDone,
        ];
        let mut bytes = serialize_frames(&frames);
        for f in &frames {
            assert_eq!(f.encoded_len(), f.to_bytes().len());
        }
        let padded = bytes.len() + 20;
        pad_to(&mut bytes, padded);
        assert_eq!(parse_frames(&bytes).unwrap(), frames);

        let ack = AckFrame::from_numbers(&[9, 8, 7, 5, 4, 1]).unwrap();
        assert_eq!((ack.largest, ack.first_range), (9, 2));
        assert_eq!(ack.ranges, vec![(0, 1), (1, 0)]);
        assert_eq!(ack.intervals(), vec![(7, 9), (4, 5), (1, 1)]);
        let parsed = parse_frames(&Frame::Ack(ack.clone()).to_bytes()).unwrap();
        assert_eq!(parsed, vec![Frame::Ack(ack)]);
        assert!(parse_frames(&[0x1f]).is_err());
        assert!(parse_frames(&[0x06, 0x00, 0x10, 1]).is_err());
    }
}
