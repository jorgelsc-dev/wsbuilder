//! Decodificación WAV PCM acotada y rasgos numéricos de audio mono (sin modelo
//! de voz).

use std::path::Path;

use crate::ia::{py_max, IaError, IaResult};

/// Muestras mono en `[-1, 1]` y la frecuencia de muestreo en Hz.
#[derive(Clone, Debug, PartialEq)]
pub struct AudioData {
    pub samples: Vec<f64>,
    pub sample_rate: u32,
}

impl AudioData {
    /// Valida frecuencia positiva y muestras finitas en `[-1, 1]`.
    pub fn new(samples: Vec<f64>, sample_rate: u32) -> IaResult<AudioData> {
        if sample_rate == 0 {
            return Err(IaError::Value("sample_rate must be a positive integer".into()));
        }
        if samples.iter().any(|v| !v.is_finite() || !(-1.0..=1.0).contains(v)) {
            return Err(IaError::Value("samples must contain finite numbers in [-1, 1]".into()));
        }
        Ok(AudioData { samples, sample_rate })
    }

    /// Duración en segundos.
    pub fn duration(&self) -> f64 {
        self.samples.len() as f64 / self.sample_rate as f64
    }
}

fn wave_err<T>(message: &str) -> IaResult<T> {
    Err(IaError::Value(message.into()))
}

fn u16_at(data: &[u8], at: usize) -> u16 {
    u16::from_le_bytes([data[at], data[at + 1]])
}

fn u32_at(data: &[u8], at: usize) -> u32 {
    u32::from_le_bytes([data[at], data[at + 1], data[at + 2], data[at + 3]])
}

const PCM_GUID_TAIL: [u8; 14] = [
    0x00, 0x00, 0x00, 0x00, 0x10, 0x00, 0x80, 0x00, 0x00, 0xAA, 0x00, 0x38, 0x9B, 0x71,
];

/// Lee un WAV PCM entero (8/16/24/32 bits) promediando canales a mono.
pub fn load_wav(path: impl AsRef<Path>, max_frames: usize, max_channels: usize) -> IaResult<AudioData> {
    let data = std::fs::read(path).map_err(|e| IaError::Value(e.to_string()))?;
    decode_wav(&data, max_frames, max_channels)
}

/// Como [`load_wav`] desde los bytes del fichero.
pub fn decode_wav(data: &[u8], max_frames: usize, max_channels: usize) -> IaResult<AudioData> {
    if max_frames == 0 {
        return wave_err("max_frames must be a positive integer");
    }
    if max_channels == 0 {
        return wave_err("max_channels must be a positive integer");
    }
    if data.len() < 12 || &data[0..4] != b"RIFF" {
        return wave_err("file does not start with RIFF id");
    }
    if &data[8..12] != b"WAVE" {
        return wave_err("not a WAVE file");
    }
    let mut position = 12;
    let mut format: Option<(usize, u32, usize)> = None;
    let mut pcm: Option<&[u8]> = None;
    while position + 8 <= data.len() {
        let id = &data[position..position + 4];
        let size = u32_at(data, position + 4) as usize;
        let body_start = position + 8;
        let body = &data[body_start..data.len().min(body_start.saturating_add(size))];
        match id {
            b"fmt " => {
                if body.len() < 14 {
                    return wave_err("fmt chunk is too short");
                }
                let tag = u16_at(body, 0);
                let channels = u16_at(body, 2) as usize;
                let rate = u32_at(body, 4);
                if body.len() < 16 {
                    return wave_err("fmt chunk is too short");
                }
                let bits = u16_at(body, 14) as usize;
                match tag {
                    1 => {}
                    0xFFFE => {
                        if body.len() < 40 || body[26..40] != PCM_GUID_TAIL || u16_at(body, 24) != 1 {
                            return wave_err("unknown extended format");
                        }
                    }
                    other => return Err(IaError::Value(format!("unknown format: {other}"))),
                }
                let width = bits.div_ceil(8);
                if width == 0 {
                    return wave_err("bad sample width");
                }
                if channels == 0 {
                    return wave_err("bad # of channels");
                }
                format = Some((channels, rate, width));
            }
            b"data" => {
                if format.is_none() {
                    return wave_err("data chunk before fmt chunk");
                }
                pcm = Some(body);
                break;
            }
            _ => {}
        }
        position = body_start.saturating_add(size).saturating_add(size & 1);
    }
    let (Some((channels, rate, width)), Some(pcm)) = (format, pcm) else {
        return wave_err("fmt chunk and/or data chunk missing");
    };
    let declared = u32_at(data, data.windows(4).position(|w| w == b"data").unwrap_or(0) + 4) as usize;
    let frame_size = width * channels;
    let frames = declared / frame_size;
    if !(1..=max_channels).contains(&channels) {
        return wave_err("WAV channel count exceeds max_channels");
    }
    if frames > max_frames {
        return wave_err("WAV frame count exceeds max_frames");
    }
    if !(1..=4).contains(&width) {
        return wave_err("WAV must use 8/16/24/32-bit integer PCM");
    }
    if pcm.len() < frames * frame_size || pcm.len() > frames * frame_size {
        return wave_err("WAV contains truncated or incomplete PCM frames");
    }
    let scale = (1i64 << (width * 8 - 1)) as f64;
    let mut samples = Vec::with_capacity(frames);
    for frame in pcm.chunks_exact(frame_size) {
        let mut total: i64 = 0;
        for sample in frame.chunks_exact(width) {
            let mut raw = 0u32;
            for (i, byte) in sample.iter().enumerate() {
                raw |= (*byte as u32) << (8 * i);
            }
            total += if width == 1 {
                raw as i64 - 128
            } else {
                let shift = 32 - 8 * width as u32;
                ((raw << shift) as i32 >> shift) as i64
            };
        }
        samples.push(total as f64 / (scale * channels as f64));
    }
    AudioData::new(samples, rate)
}

/// `[duración, media, RMS, pico, fracción de cruces por cero]`; el audio
/// vacío da cinco ceros. Media y RMS usan la suma exacta de `math.fsum`.
pub fn audio_features(audio: &AudioData) -> Vec<f64> {
    let samples = &audio.samples;
    if samples.is_empty() {
        return vec![0.0; 5];
    }
    let crossings = samples.windows(2).filter(|w| (w[0] < 0.0) != (w[1] < 0.0)).count();
    let count = samples.len() as f64;
    let peaks: Vec<f64> = samples.iter().map(|v| v.abs()).collect();
    vec![
        audio.duration(),
        fsum(samples.iter().copied()) / count,
        (fsum(samples.iter().map(|v| v * v)) / count).sqrt(),
        py_max(&peaks),
        crossings as f64 / (samples.len() - 1).max(1) as f64,
    ]
}

/// `math.fsum`: suma con redondeo correcto (sumas parciales de Shewchuk).
pub fn fsum<I: IntoIterator<Item = f64>>(values: I) -> f64 {
    let mut partials: Vec<f64> = Vec::new();
    let mut special = 0.0;
    for value in values {
        let mut x = value;
        let mut kept = 0;
        for j in 0..partials.len() {
            let mut y = partials[j];
            if x.abs() < y.abs() {
                std::mem::swap(&mut x, &mut y);
            }
            let hi = x + y;
            let lo = y - (hi - x);
            if lo != 0.0 {
                partials[kept] = lo;
                kept += 1;
            }
            x = hi;
        }
        partials.truncate(kept);
        if x != 0.0 {
            if !x.is_finite() {
                special += value;
                partials.clear();
            } else {
                partials.push(x);
            }
        }
    }
    if special != 0.0 || special.is_nan() {
        return special;
    }
    let mut n = partials.len();
    let mut hi = 0.0;
    if n > 0 {
        n -= 1;
        hi = partials[n];
        let mut lo = 0.0;
        while n > 0 {
            let x = hi;
            n -= 1;
            let y = partials[n];
            hi = x + y;
            let yr = hi - x;
            lo = y - yr;
            if lo != 0.0 {
                break;
            }
        }
        if n > 0 && ((lo < 0.0 && partials[n - 1] < 0.0) || (lo > 0.0 && partials[n - 1] > 0.0)) {
            let y = lo * 2.0;
            let x = hi + y;
            if y == x - hi {
                hi = x;
            }
        }
    }
    hi
}

#[cfg(test)]
mod tests {
    use super::*;

    fn wav(channels: u16, bits: u16, pcm: &[u8]) -> Vec<u8> {
        let mut out = b"RIFF".to_vec();
        out.extend_from_slice(&(36 + pcm.len() as u32).to_le_bytes());
        out.extend_from_slice(b"WAVEfmt ");
        out.extend_from_slice(&16u32.to_le_bytes());
        out.extend_from_slice(&1u16.to_le_bytes());
        out.extend_from_slice(&channels.to_le_bytes());
        out.extend_from_slice(&8000u32.to_le_bytes());
        let block = channels * bits / 8;
        out.extend_from_slice(&(8000 * block as u32).to_le_bytes());
        out.extend_from_slice(&block.to_le_bytes());
        out.extend_from_slice(&bits.to_le_bytes());
        out.extend_from_slice(b"data");
        out.extend_from_slice(&(pcm.len() as u32).to_le_bytes());
        out.extend_from_slice(pcm);
        out
    }

    #[test]
    fn decodes_pcm_and_features() {
        let pcm: Vec<u8> = [0i16, 16384, -16384, -32768]
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect();
        let audio = decode_wav(&wav(1, 16, &pcm), 1000, 8).unwrap();
        assert_eq!(audio.samples, [0.0, 0.5, -0.5, -1.0]);
        assert_eq!(
            audio_features(&audio),
            [0.0005, -0.25, (1.5f64 / 4.0).sqrt(), 1.0, 1.0 / 3.0]
        );
        let stereo = decode_wav(&wav(2, 8, &[255, 1, 128, 128]), 1000, 8).unwrap();
        assert_eq!(stereo.samples, [0.0, 0.0]);
        assert!(decode_wav(&wav(1, 16, &pcm[..7]), 1000, 8).is_err());
        assert!(decode_wav(&wav(1, 16, &pcm), 3, 8).is_err());
        assert_eq!(fsum([1e100, 1.0, -1e100]), 1.0);
        assert_eq!(fsum([0.1; 10]), 1.0);
    }
}
