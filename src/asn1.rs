//! DER (X.690) minimo para X.509 y claves: lector con limites estrictos,
//! escritor y PEM (RFC 7468).
//!
//! El lector solo acepta longitudes definidas y en forma minima: lo que no es
//! DER canonico se rechaza en vez de interpretarse.

pub const TAG_BOOLEAN: u8 = 0x01;
pub const TAG_INTEGER: u8 = 0x02;
pub const TAG_BIT_STRING: u8 = 0x03;
pub const TAG_OCTET_STRING: u8 = 0x04;
pub const TAG_NULL: u8 = 0x05;
pub const TAG_OID: u8 = 0x06;
pub const TAG_UTF8_STRING: u8 = 0x0c;
pub const TAG_PRINTABLE_STRING: u8 = 0x13;
pub const TAG_IA5_STRING: u8 = 0x16;
pub const TAG_UTC_TIME: u8 = 0x17;
pub const TAG_GENERALIZED_TIME: u8 = 0x18;
pub const TAG_SEQUENCE: u8 = 0x30;
pub const TAG_SET: u8 = 0x31;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Asn1Error(pub String);

impl std::fmt::Display for Asn1Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "ASN.1: {}", self.0)
    }
}

impl std::error::Error for Asn1Error {}

pub type Asn1Result<T> = Result<T, Asn1Error>;

fn err<T>(msg: &str) -> Asn1Result<T> {
    Err(Asn1Error(msg.to_string()))
}

/// Un elemento TLV: etiqueta, contenido y el elemento completo (para firmas).
#[derive(Debug, Clone, Copy)]
pub struct Tlv<'a> {
    pub tag: u8,
    pub value: &'a [u8],
    pub raw: &'a [u8],
}

impl<'a> Tlv<'a> {
    pub fn reader(&self) -> Reader<'a> {
        Reader::new(self.value)
    }

    pub fn expect(self, tag: u8) -> Asn1Result<Tlv<'a>> {
        if self.tag != tag {
            return Err(Asn1Error(format!("expected tag {tag:#04x}, found {:#04x}", self.tag)));
        }
        Ok(self)
    }

    /// INTEGER sin signo (sin el 0x00 inicial de relleno).
    pub fn uint(&self) -> Asn1Result<&'a [u8]> {
        if self.tag != TAG_INTEGER || self.value.is_empty() {
            return err("expected INTEGER");
        }
        if self.value[0] & 0x80 != 0 {
            return err("negative INTEGER");
        }
        if self.value.len() > 1 && self.value[0] == 0 && self.value[1] & 0x80 == 0 {
            return err("non-minimal INTEGER");
        }
        let v = self.value;
        Ok(if v.len() > 1 && v[0] == 0 { &v[1..] } else { v })
    }

    pub fn small_uint(&self) -> Asn1Result<u64> {
        let v = self.uint()?;
        if v.len() > 8 {
            return err("INTEGER too large");
        }
        Ok(v.iter().fold(0u64, |acc, b| (acc << 8) | *b as u64))
    }

    /// BIT STRING sin bits sobrantes.
    pub fn bit_string(&self) -> Asn1Result<&'a [u8]> {
        if self.tag != TAG_BIT_STRING || self.value.is_empty() {
            return err("expected BIT STRING");
        }
        if self.value[0] != 0 {
            return err("BIT STRING with unused bits");
        }
        Ok(&self.value[1..])
    }

    /// BIT STRING de flags (KeyUsage): bits en orden de red.
    pub fn bit_flags(&self) -> Asn1Result<Vec<bool>> {
        if self.tag != TAG_BIT_STRING || self.value.is_empty() || self.value[0] > 7 {
            return err("expected BIT STRING");
        }
        let unused = self.value[0] as usize;
        let bytes = &self.value[1..];
        let total = bytes.len() * 8 - if bytes.is_empty() { 0 } else { unused };
        Ok((0..total).map(|i| bytes[i / 8] >> (7 - i % 8) & 1 == 1).collect())
    }

    pub fn oid(&self) -> Asn1Result<Oid> {
        if self.tag != TAG_OID || self.value.is_empty() {
            return err("expected OBJECT IDENTIFIER");
        }
        Ok(Oid(self.value.to_vec()))
    }

    pub fn boolean(&self) -> Asn1Result<bool> {
        if self.tag != TAG_BOOLEAN || self.value.len() != 1 {
            return err("expected BOOLEAN");
        }
        match self.value[0] {
            0 => Ok(false),
            0xff => Ok(true),
            _ => err("non-DER BOOLEAN"),
        }
    }

    /// Texto de un atributo de nombre (UTF8, Printable, IA5...).
    pub fn string(&self) -> Asn1Result<String> {
        match self.tag {
            TAG_UTF8_STRING | TAG_PRINTABLE_STRING | TAG_IA5_STRING | 0x14 | 0x1a => {
                String::from_utf8(self.value.to_vec()).map_err(|_| Asn1Error("invalid string".into()))
            }
            0x1e => {
                // BMPString (UTF-16BE)
                let units: Vec<u16> = self
                    .value
                    .chunks(2)
                    .map(|c| u16::from_be_bytes([c[0], *c.get(1).unwrap_or(&0)]))
                    .collect();
                String::from_utf16(&units).map_err(|_| Asn1Error("invalid BMPString".into()))
            }
            _ => err("unsupported string type"),
        }
    }

    /// UTCTime o GeneralizedTime -> segundos Unix.
    pub fn time(&self) -> Asn1Result<i64> {
        let s = std::str::from_utf8(self.value).map_err(|_| Asn1Error("invalid time".into()))?;
        let (year, rest) = match self.tag {
            TAG_UTC_TIME if s.len() == 13 => {
                let y: i64 = s[..2].parse().map_err(|_| Asn1Error("invalid time".into()))?;
                (if y >= 50 { 1900 + y } else { 2000 + y }, &s[2..])
            }
            TAG_GENERALIZED_TIME if s.len() == 15 => {
                (s[..4].parse().map_err(|_| Asn1Error("invalid time".into()))?, &s[4..])
            }
            _ => return err("unsupported time encoding"),
        };
        if !rest.ends_with('Z') {
            return err("time must be UTC");
        }
        let num =
            |a: usize| -> Asn1Result<i64> { rest[a..a + 2].parse().map_err(|_| Asn1Error("invalid time".into())) };
        let (mo, d, h, mi, se) = (num(0)?, num(2)?, num(4)?, num(6)?, num(8)?);
        if !(1..=12).contains(&mo) || !(1..=31).contains(&d) || h > 23 || mi > 59 || se > 60 {
            return err("invalid time");
        }
        Ok(days_from_civil(year, mo, d) * 86400 + h * 3600 + mi * 60 + se)
    }
}

/// Dias desde 1970-01-01 (algoritmo de Howard Hinnant).
pub fn days_from_civil(y: i64, m: i64, d: i64) -> i64 {
    let y = if m <= 2 { y - 1 } else { y };
    let era = if y >= 0 { y } else { y - 399 } / 400;
    let yoe = y - era * 400;
    let mp = (m + 9) % 12;
    let doy = (153 * mp + 2) / 5 + d - 1;
    let doe = yoe * 365 + yoe / 4 - yoe / 100 + doy;
    era * 146097 + doe - 719468
}

/// Inversa de [`days_from_civil`]: (anio, mes, dia).
pub fn civil_from_days(z: i64) -> (i64, i64, i64) {
    let z = z + 719468;
    let era = if z >= 0 { z } else { z - 146096 } / 146097;
    let doe = z - era * 146097;
    let yoe = (doe - doe / 1460 + doe / 36524 - doe / 146096) / 365;
    let y = yoe + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    (if m <= 2 { y + 1 } else { y }, m, d)
}

/// Lector secuencial de elementos DER.
#[derive(Debug, Clone)]
pub struct Reader<'a> {
    data: &'a [u8],
    pos: usize,
}

impl<'a> Reader<'a> {
    pub fn new(data: &'a [u8]) -> Reader<'a> {
        Reader { data, pos: 0 }
    }

    pub fn is_empty(&self) -> bool {
        self.pos >= self.data.len()
    }

    pub fn peek_tag(&self) -> Option<u8> {
        self.data.get(self.pos).copied()
    }

    pub fn read(&mut self) -> Asn1Result<Tlv<'a>> {
        let start = self.pos;
        let d = self.data;
        let tag = *d.get(self.pos).ok_or_else(|| Asn1Error("truncated".into()))?;
        if tag & 0x1f == 0x1f {
            return err("multi-byte tags are not supported");
        }
        let first = *d.get(self.pos + 1).ok_or_else(|| Asn1Error("truncated".into()))?;
        self.pos += 2;
        let len = if first < 0x80 {
            first as usize
        } else {
            let n = (first & 0x7f) as usize;
            if n == 0 || n > 4 {
                return err("unsupported length");
            }
            let bytes = d
                .get(self.pos..self.pos + n)
                .ok_or_else(|| Asn1Error("truncated".into()))?;
            self.pos += n;
            let len = bytes.iter().fold(0usize, |acc, b| (acc << 8) | *b as usize);
            if len < 0x80 || bytes[0] == 0 {
                return err("non-minimal length");
            }
            len
        };
        let end = self
            .pos
            .checked_add(len)
            .filter(|e| *e <= d.len())
            .ok_or_else(|| Asn1Error("truncated".into()))?;
        let value = &d[self.pos..end];
        self.pos = end;
        Ok(Tlv {
            tag,
            value,
            raw: &d[start..end],
        })
    }

    pub fn read_tag(&mut self, tag: u8) -> Asn1Result<Tlv<'a>> {
        self.read()?.expect(tag)
    }

    /// Lee el elemento si tiene esa etiqueta (campos OPTIONAL / `[n]`).
    pub fn read_optional(&mut self, tag: u8) -> Asn1Result<Option<Tlv<'a>>> {
        if self.peek_tag() == Some(tag) {
            Ok(Some(self.read()?))
        } else {
            Ok(None)
        }
    }

    pub fn finish(&self) -> Asn1Result<()> {
        if self.is_empty() {
            Ok(())
        } else {
            err("trailing data")
        }
    }
}

/// Parsea un unico elemento que ocupa todo `data`.
pub fn parse_single(data: &[u8]) -> Asn1Result<Tlv<'_>> {
    let mut r = Reader::new(data);
    let t = r.read()?;
    r.finish()?;
    Ok(t)
}

/// OBJECT IDENTIFIER en su codificacion DER.
#[derive(Clone, PartialEq, Eq, Hash)]
pub struct Oid(pub Vec<u8>);

impl Oid {
    /// Desde la notacion con puntos ("1.2.840.10045.2.1").
    pub fn parse(dotted: &str) -> Oid {
        let arcs: Vec<u64> = dotted.split('.').map(|a| a.parse().expect("invalid OID")).collect();
        let mut out = Vec::new();
        let mut push = |mut v: u64| {
            let mut tmp = vec![(v & 0x7f) as u8];
            v >>= 7;
            while v > 0 {
                tmp.push((v & 0x7f) as u8 | 0x80);
                v >>= 7;
            }
            tmp.reverse();
            out.extend(tmp);
        };
        push(arcs[0] * 40 + arcs[1]);
        for a in &arcs[2..] {
            push(*a);
        }
        Oid(out)
    }

    pub fn to_dotted(&self) -> String {
        let mut arcs = Vec::new();
        let mut v = 0u64;
        for b in &self.0 {
            v = (v << 7) | (b & 0x7f) as u64;
            if b & 0x80 == 0 {
                if arcs.is_empty() {
                    let first = (v / 40).min(2);
                    arcs.push(first);
                    arcs.push(v - first * 40);
                } else {
                    arcs.push(v);
                }
                v = 0;
            }
        }
        arcs.iter().map(|a| a.to_string()).collect::<Vec<_>>().join(".")
    }

    pub fn is(&self, dotted: &str) -> bool {
        *self == Oid::parse(dotted)
    }
}

impl std::fmt::Debug for Oid {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "Oid({})", self.to_dotted())
    }
}

// ---------------------------------------------------------------- escritura

pub fn encode_len(len: usize, out: &mut Vec<u8>) {
    if len < 0x80 {
        out.push(len as u8);
    } else {
        let bytes = len.to_be_bytes();
        let skip = bytes.iter().position(|b| *b != 0).unwrap_or(bytes.len() - 1);
        out.push(0x80 | (bytes.len() - skip) as u8);
        out.extend_from_slice(&bytes[skip..]);
    }
}

pub fn tlv(tag: u8, value: &[u8]) -> Vec<u8> {
    let mut out = vec![tag];
    encode_len(value.len(), &mut out);
    out.extend_from_slice(value);
    out
}

pub fn seq(parts: &[Vec<u8>]) -> Vec<u8> {
    tlv(TAG_SEQUENCE, &parts.concat())
}

pub fn set(parts: &[Vec<u8>]) -> Vec<u8> {
    tlv(TAG_SET, &parts.concat())
}

/// INTEGER sin signo desde big-endian.
pub fn uint(bytes: &[u8]) -> Vec<u8> {
    let first = bytes
        .iter()
        .position(|b| *b != 0)
        .unwrap_or(bytes.len().saturating_sub(1));
    let mut v = bytes[first.min(bytes.len())..].to_vec();
    if v.is_empty() {
        v.push(0);
    }
    if v[0] & 0x80 != 0 {
        v.insert(0, 0);
    }
    tlv(TAG_INTEGER, &v)
}

pub fn small_uint(v: u64) -> Vec<u8> {
    uint(&v.to_be_bytes())
}

pub fn oid(dotted: &str) -> Vec<u8> {
    tlv(TAG_OID, &Oid::parse(dotted).0)
}

pub fn null() -> Vec<u8> {
    vec![TAG_NULL, 0]
}

pub fn boolean(v: bool) -> Vec<u8> {
    tlv(TAG_BOOLEAN, &[if v { 0xff } else { 0 }])
}

pub fn bit_string(bytes: &[u8]) -> Vec<u8> {
    let mut v = vec![0u8];
    v.extend_from_slice(bytes);
    tlv(TAG_BIT_STRING, &v)
}

/// BIT STRING de flags con los ceros finales recortados (DER).
pub fn bit_flags(flags: &[bool]) -> Vec<u8> {
    let last = flags.iter().rposition(|b| *b).map(|i| i + 1).unwrap_or(0);
    let mut bytes = vec![0u8; last.div_ceil(8)];
    for (i, f) in flags.iter().take(last).enumerate() {
        if *f {
            bytes[i / 8] |= 0x80 >> (i % 8);
        }
    }
    let unused = if last == 0 { 0 } else { (8 - last % 8) % 8 };
    let mut v = vec![unused as u8];
    v.extend(bytes);
    tlv(TAG_BIT_STRING, &v)
}

pub fn octet_string(bytes: &[u8]) -> Vec<u8> {
    tlv(TAG_OCTET_STRING, bytes)
}

pub fn utf8(s: &str) -> Vec<u8> {
    tlv(TAG_UTF8_STRING, s.as_bytes())
}

pub fn printable(s: &str) -> Vec<u8> {
    tlv(TAG_PRINTABLE_STRING, s.as_bytes())
}

pub fn ia5(s: &str) -> Vec<u8> {
    tlv(TAG_IA5_STRING, s.as_bytes())
}

/// Etiqueta de contexto: constructed (`[n] EXPLICIT`) o primitiva (`[n] IMPLICIT`).
pub fn context(n: u8, constructed: bool, value: &[u8]) -> Vec<u8> {
    tlv(0x80 | if constructed { 0x20 } else { 0 } | n, value)
}

/// UTCTime hasta 2049 y GeneralizedTime despues (RFC 5280 4.1.2.5).
pub fn time(unix: i64) -> Vec<u8> {
    let days = unix.div_euclid(86400);
    let secs = unix.rem_euclid(86400);
    let (y, m, d) = civil_from_days(days);
    let (h, mi, s) = (secs / 3600, secs % 3600 / 60, secs % 60);
    if (1950..2050).contains(&y) {
        tlv(
            TAG_UTC_TIME,
            format!("{:02}{m:02}{d:02}{h:02}{mi:02}{s:02}Z", y % 100).as_bytes(),
        )
    } else {
        tlv(
            TAG_GENERALIZED_TIME,
            format!("{y:04}{m:02}{d:02}{h:02}{mi:02}{s:02}Z").as_bytes(),
        )
    }
}

// ---------------------------------------------------------------------- PEM

/// Bloques PEM `(etiqueta, DER)` en orden de aparicion.
pub fn pem_decode(text: &str) -> Vec<(String, Vec<u8>)> {
    let mut out = Vec::new();
    let mut label: Option<String> = None;
    let mut body = String::new();
    for line in text.lines() {
        let line = line.trim();
        if let Some(rest) = line.strip_prefix("-----BEGIN ").and_then(|r| r.strip_suffix("-----")) {
            label = Some(rest.to_string());
            body.clear();
        } else if let Some(rest) = line.strip_prefix("-----END ").and_then(|r| r.strip_suffix("-----")) {
            if label.as_deref() == Some(rest) {
                if let Some(der) = crate::crypto::base64_decode(&body) {
                    out.push((rest.to_string(), der));
                }
            }
            label = None;
        } else if label.is_some() && !line.contains(':') {
            body.push_str(line);
        }
    }
    out
}

pub fn pem_encode(label: &str, der: &[u8]) -> String {
    let b64 = crate::crypto::base64_encode(der);
    let mut out = format!("-----BEGIN {label}-----\n");
    for chunk in b64.as_bytes().chunks(64) {
        out.push_str(std::str::from_utf8(chunk).unwrap());
        out.push('\n');
    }
    out.push_str(&format!("-----END {label}-----\n"));
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn oid_time_and_roundtrip() {
        let o = Oid::parse("1.2.840.10045.2.1");
        assert_eq!(o.0, vec![0x2a, 0x86, 0x48, 0xce, 0x3d, 0x02, 0x01]);
        assert_eq!(o.to_dotted(), "1.2.840.10045.2.1");
        assert_eq!(Oid::parse("2.5.29.17").to_dotted(), "2.5.29.17");
        let t = 1_700_000_000;
        let enc = time(t);
        assert_eq!(parse_single(&enc).unwrap().time().unwrap(), t);
        let far = days_from_civil(2060, 2, 29) * 86400 + 3661;
        assert_eq!(parse_single(&time(far)).unwrap().time().unwrap(), far);
        assert_eq!(civil_from_days(days_from_civil(2024, 2, 29)), (2024, 2, 29));
        let s = seq(&[
            uint(&[0x80]),
            small_uint(0),
            oid("2.5.4.3"),
            boolean(true),
            bit_flags(&[true, false, true]),
        ]);
        let top = parse_single(&s).unwrap();
        let mut r = top.reader();
        assert_eq!(r.read().unwrap().uint().unwrap(), &[0x80]);
        assert_eq!(r.read().unwrap().small_uint().unwrap(), 0);
        assert!(r.read().unwrap().oid().unwrap().is("2.5.4.3"));
        assert!(r.read().unwrap().boolean().unwrap());
        assert_eq!(r.read().unwrap().bit_flags().unwrap(), vec![true, false, true]);
        r.finish().unwrap();
        // Longitud no minima rechazada.
        assert!(parse_single(&[0x04, 0x81, 0x01, 0x00]).is_err());
        let big = octet_string(&[7u8; 300]);
        assert_eq!(parse_single(&big).unwrap().value.len(), 300);
        let pem = pem_encode("TEST", &big);
        assert_eq!(pem_decode(&pem), vec![("TEST".to_string(), big)]);
    }
}
