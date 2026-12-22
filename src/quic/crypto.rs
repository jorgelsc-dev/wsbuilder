//! Proteccion de paquetes QUIC y el key schedule que toma de TLS 1.3 (RFC 9001).
//!
//! QUIC no envuelve registros TLS: aplica un AEAD sobre la carga de cada
//! paquete y una segunda capa que enmascara los campos de la cabecera que un
//! observador podria usar para seguir una conexion entre caminos.
//!
//! Los paquetes Initial usan claves derivadas de una sal fija y del id de
//! conexion que elige el cliente: protegen contra inyeccion fuera del camino,
//! no contra quien lee el paquete.

use super::{QuicError, QuicResult};
use crate::aead::{chacha20_block, Aead, AeadAlg, Aes};
use crate::hash::{hkdf_expand_label, hkdf_extract, HashAlg};

/// RFC 9001 seccion 5.2, QUIC version 1.
pub const INITIAL_SALT_V1: [u8; 20] = [
    0x38, 0x76, 0x2c, 0xf7, 0xf5, 0x59, 0x34, 0xb3, 0x4d, 0x17, 0x9a, 0xe6, 0xa4, 0xc8, 0x0c, 0xad, 0xcc, 0xbb, 0x7f,
    0x0a,
];
pub const VERSION_1: u32 = 0x0000_0001;
/// Clave y nonce de la etiqueta de integridad de Retry (RFC 9001 5.8).
pub const RETRY_INTEGRITY_KEY_V1: [u8; 16] = [
    0xbe, 0x0c, 0x69, 0x0b, 0x9f, 0x66, 0x57, 0x5a, 0x1d, 0x76, 0x6b, 0x54, 0xe3, 0x68, 0xc8, 0x4e,
];
pub const RETRY_INTEGRITY_NONCE_V1: [u8; 12] = [0x46, 0x15, 0x99, 0xd3, 0x5d, 0x63, 0x2b, 0xf2, 0x23, 0x98, 0x25, 0xbb];
pub const AEAD_TAG_SIZE: usize = 16;
pub const SAMPLE_SIZE: usize = 16;

/// Secretos Initial de cliente y servidor a partir del DCID del cliente.
pub fn initial_secrets(destination_cid: &[u8]) -> (Vec<u8>, Vec<u8>) {
    let initial = hkdf_extract(HashAlg::Sha256, &INITIAL_SALT_V1, destination_cid);
    (
        hkdf_expand_label(HashAlg::Sha256, &initial, b"client in", b"", 32),
        hkdf_expand_label(HashAlg::Sha256, &initial, b"server in", b"", 32),
    )
}

#[derive(Clone)]
enum HeaderCipher {
    Aes(Box<Aes>),
    ChaCha([u8; 32]),
}

/// Clave, iv y clave de proteccion de cabecera de un sentido.
#[derive(Clone)]
pub struct PacketKeys {
    pub alg: AeadAlg,
    pub key: Vec<u8>,
    pub iv: [u8; 12],
    pub hp: Vec<u8>,
    aead: Aead,
    header: HeaderCipher,
}

impl PacketKeys {
    /// Claves para la suite negociada (AEAD y hash).
    pub fn new(secret: &[u8], alg: AeadAlg, hash: HashAlg) -> PacketKeys {
        let size = alg.key_len();
        let key = hkdf_expand_label(hash, secret, b"quic key", b"", size);
        let mut iv = [0u8; 12];
        iv.copy_from_slice(&hkdf_expand_label(hash, secret, b"quic iv", b"", 12));
        let hp = hkdf_expand_label(hash, secret, b"quic hp", b"", size);
        let header = match alg {
            AeadAlg::ChaCha20Poly1305 => {
                let mut k = [0u8; 32];
                k.copy_from_slice(&hp);
                HeaderCipher::ChaCha(k)
            }
            _ => HeaderCipher::Aes(Box::new(Aes::new(&hp))),
        };
        PacketKeys {
            alg,
            aead: Aead::new(alg, &key),
            key,
            iv,
            hp,
            header,
        }
    }

    /// Claves de nivel Initial (AES-128-GCM con SHA-256).
    pub fn initial(secret: &[u8]) -> PacketKeys {
        PacketKeys::new(secret, AeadAlg::Aes128Gcm, HashAlg::Sha256)
    }

    /// Nonce por paquete: el iv con el numero de paquete XOR al final.
    pub fn nonce(&self, packet_number: u64) -> [u8; 12] {
        let mut nonce = self.iv;
        for (n, b) in nonce[4..].iter_mut().zip(packet_number.to_be_bytes()) {
            *n ^= b;
        }
        nonce
    }

    pub fn seal(&self, packet_number: u64, header: &[u8], payload: &[u8]) -> Vec<u8> {
        self.aead.seal(&self.nonce(packet_number), header, payload)
    }

    pub fn open(&self, packet_number: u64, header: &[u8], ciphertext: &[u8]) -> Option<Vec<u8>> {
        self.aead.open(&self.nonce(packet_number), header, ciphertext)
    }

    /// Cinco octetos de mascara derivados de una muestra de la carga cifrada.
    pub fn header_mask(&self, sample: &[u8; SAMPLE_SIZE]) -> [u8; 5] {
        let mut mask = [0u8; 5];
        match &self.header {
            HeaderCipher::ChaCha(key) => {
                // RFC 9001 5.4.4: contador = sample[0..4] (LE), nonce = sample[4..16].
                let counter = u32::from_le_bytes([sample[0], sample[1], sample[2], sample[3]]);
                let mut nonce = [0u8; 12];
                nonce.copy_from_slice(&sample[4..]);
                mask.copy_from_slice(&chacha20_block(key, counter, &nonce)[..5]);
            }
            HeaderCipher::Aes(aes) => {
                let mut block = *sample;
                aes.encrypt_block(&mut block);
                mask.copy_from_slice(&block[..5]);
            }
        }
        mask
    }
}

fn sample_of(packet: &[u8], pn_offset: usize) -> QuicResult<[u8; SAMPLE_SIZE]> {
    let start = pn_offset + 4;
    let slice = packet
        .get(start..start + SAMPLE_SIZE)
        .ok_or_else(|| QuicError::new("packet too short to carry a header protection sample"))?;
    let mut sample = [0u8; SAMPLE_SIZE];
    sample.copy_from_slice(slice);
    Ok(sample)
}

/// Enmascara los bits reservados, la longitud del numero y el numero mismo.
pub fn apply_header_protection(keys: &PacketKeys, packet: &mut [u8], pn_offset: usize, pn_length: usize) {
    let mask = keys.header_mask(&sample_of(packet, pn_offset).expect("sealed packet carries a sample"));
    // Las cabeceras largas exponen cuatro bits a la proteccion; las cortas, cinco.
    packet[0] ^= mask[0] & if packet[0] & 0x80 != 0 { 0x0f } else { 0x1f };
    for i in 0..pn_length {
        packet[pn_offset + i] ^= mask[1 + i];
    }
}

/// Quita la proteccion: devuelve `(numero_truncado, longitud)`.
pub fn remove_header_protection(keys: &PacketKeys, packet: &mut [u8], pn_offset: usize) -> QuicResult<(u64, usize)> {
    let mask = keys.header_mask(&sample_of(packet, pn_offset)?);
    packet[0] ^= mask[0] & if packet[0] & 0x80 != 0 { 0x0f } else { 0x1f };
    let pn_length = (packet[0] & 0x03) as usize + 1;
    let mut number = 0u64;
    for i in 0..pn_length {
        packet[pn_offset + i] ^= mask[1 + i];
        number = (number << 8) | packet[pn_offset + i] as u64;
    }
    Ok((number, pn_length))
}

/// Recupera el numero completo a partir del truncado (RFC 9000 A.3).
/// `largest` es el mayor recibido en ese espacio, o -1.
pub fn decode_packet_number(truncated: u64, pn_length: usize, largest: i64) -> u64 {
    let window = 1i128 << (pn_length * 8);
    let half = window / 2;
    let expected = largest as i128 + 1;
    let candidate = (expected & !(window - 1)) | truncated as i128;
    let result = if candidate <= expected - half && candidate < (1i128 << 62) - window {
        candidate + window
    } else if candidate > expected + half && candidate >= window {
        candidate - window
    } else {
        candidate
    };
    result as u64
}

/// Etiqueta que prueba que un Retry viene de alguien en el camino.
pub fn retry_integrity_tag(original_destination_cid: &[u8], retry_packet: &[u8]) -> [u8; 16] {
    let mut pseudo = Vec::with_capacity(1 + original_destination_cid.len() + retry_packet.len());
    pseudo.push(original_destination_cid.len() as u8);
    pseudo.extend_from_slice(original_destination_cid);
    pseudo.extend_from_slice(retry_packet);
    let aead = Aead::new(AeadAlg::Aes128Gcm, &RETRY_INTEGRITY_KEY_V1);
    let tag = aead.seal(&RETRY_INTEGRITY_NONCE_V1, &pseudo, b"");
    let mut out = [0u8; 16];
    out.copy_from_slice(&tag);
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::crypto::hex;

    fn unhex(s: &str) -> Vec<u8> {
        let s: String = s.split_whitespace().collect();
        (0..s.len() / 2)
            .map(|i| u8::from_str_radix(&s[2 * i..2 * i + 2], 16).unwrap())
            .collect()
    }

    #[test]
    fn rfc9001_initial_keys() {
        // RFC 9001 Appendix A.1
        let dcid = unhex("8394c8f03e515708");
        let (client, server) = initial_secrets(&dcid);
        assert_eq!(
            hex(&client),
            "c00cf151ca5be075ed0ebfb5c80323c42d6b7db67881289af4008f1f6c357aea"
        );
        assert_eq!(
            hex(&server),
            "3c199828fd139efd216c155ad844cc81fb82fa8d7446fa7d78be803acdda951b"
        );
        let c = PacketKeys::initial(&client);
        assert_eq!(hex(&c.key), "1f369613dd76d5467730efcbe3b1a22d");
        assert_eq!(hex(&c.iv), "fa044b2f42a3fd3b46fb255c");
        assert_eq!(hex(&c.hp), "9f50449e04a0e810283a1e9933adedd2");
        let s = PacketKeys::initial(&server);
        assert_eq!(hex(&s.key), "cf3a5331653c364c88f0f379b6067e37");
        assert_eq!(hex(&s.iv), "0ac1493ca1905853b0bba03e");
        assert_eq!(hex(&s.hp), "c206b8d9b9f0f37644430b490eeaa314");
    }

    #[test]
    fn rfc9001_server_initial_packet() {
        // RFC 9001 Appendix A.3
        let (_, server) = initial_secrets(&unhex("8394c8f03e515708"));
        let keys = PacketKeys::initial(&server);
        let header = unhex("c1000000010008f067a5502a4262b50040750001");
        let payload = unhex(
            "02000000000600405a020000560303eefce7f7b37ba1d1632e96677825ddf73988cfc79825df566dc5430b9a045a1200130100002e00330024001d00209d3c940d89690b84d08a60993c144eca684d1081287c834d5311bcf32bb9da1a002b00020304",
        );
        let sealed = keys.seal(1, &header, &payload);
        let mut packet = header.clone();
        packet.extend(sealed);
        apply_header_protection(&keys, &mut packet, header.len() - 2, 2);
        assert_eq!(
            hex(&packet),
            "cf000000010008f067a5502a4262b5004075c0d95a482cd0991cd25b0aac406a5816b6394100f37a1c69797554780bb38cc5a99f5ede4cf73c3ec2493a1839b3dbcba3f6ea46c5b7684df3548e7ddeb9c3bf9c73cc3f3bded74b562bfb19fb84022f8ef4cdd93795d77d06edbb7aaf2f58891850abbdca3d20398c276456cbc42158407dd074ee"
        );
        let (truncated, length) = remove_header_protection(&keys, &mut packet, header.len() - 2).unwrap();
        assert_eq!((truncated, length), (1, 2));
        assert_eq!(decode_packet_number(truncated, length, -1), 1);
        assert_eq!(
            keys.open(1, &packet[..header.len()], &packet[header.len()..]).unwrap(),
            payload
        );
    }

    #[test]
    fn rfc9001_chacha20_short_packet() {
        // RFC 9001 Appendix A.5
        let secret = unhex("9ac312a7f877468ebe69422748ad00a15443f18203a07d6060f688f30f21632b");
        let keys = PacketKeys::new(&secret, AeadAlg::ChaCha20Poly1305, HashAlg::Sha256);
        assert_eq!(
            hex(&keys.key),
            "c6d98ff3441c3fe1b2182094f69caa2ed4b716b65488960a7a984979fb23e1c8"
        );
        assert_eq!(
            hex(&keys.hp),
            "25a282b9e82f06f21f488917a4fc8f1b73573685608597d0efcb076b0ab7a7a4"
        );
        let pn = 654_360_564u64;
        let header = unhex("4200bff4");
        let mut packet = header.clone();
        packet.extend(keys.seal(pn, &header, &[0x01]));
        apply_header_protection(&keys, &mut packet, 1, 3);
        assert_eq!(hex(&packet), "4cfe4189655e5cd55c41f69080575d7999c25a5bfb");
        let (truncated, length) = remove_header_protection(&keys, &mut packet, 1).unwrap();
        assert_eq!(decode_packet_number(truncated, length, pn as i64 - 1), pn);
    }

    #[test]
    fn rfc9001_retry_tag_and_pn_decoding() {
        // RFC 9001 Appendix A.4
        let retry = unhex("ff000000010008f067a5502a4262b5746f6b656e");
        assert_eq!(
            hex(&retry_integrity_tag(&unhex("8394c8f03e515708"), &retry)),
            "04a265ba2eff4d829058fb3f0f2496ba"
        );
        // RFC 9000 A.3
        assert_eq!(decode_packet_number(0x9b32, 2, 0xa82f30ea), 0xa82f9b32);
    }
}
