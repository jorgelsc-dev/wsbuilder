//! Validacion de direccion y de camino (RFC 9000 secciones 8 y 9).
//!
//! *Validar la direccion* responde "este cliente esta de verdad donde dice?"
//! antes del handshake: el servidor no envia mas de tres veces lo recibido y
//! un token de Retry le deja saltarse ese tope. *Validar el camino* es la
//! misma pregunta con la conexion ya abierta, cuando los paquetes llegan de
//! otro sitio (migracion): un PATH_CHALLENGE impredecible lo demuestra.

use std::collections::{HashMap, HashSet};
use std::net::SocketAddr;

use crate::hash::{hmac, HashAlg};
use crate::json::Json;

pub const AMPLIFICATION_LIMIT: usize = 3;
pub const TOKEN_LIFETIME_SECONDS: f64 = 600.0;
pub const PATH_CHALLENGE_SIZE: usize = 8;

fn unix_now() -> f64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_secs_f64())
        .unwrap_or(0.0)
}

fn address_bytes(address: &SocketAddr) -> Vec<u8> {
    format!("{}|{}", address.ip(), address.port()).into_bytes()
}

/// Emite y comprueba los tokens de Retry: un MAC sobre lo que el servidor
/// quiere recordar, atado a la direccion.
pub struct AddressValidator {
    secret: Vec<u8>,
    pub lifetime: f64,
}

impl Default for AddressValidator {
    fn default() -> Self {
        let mut secret = vec![0u8; 32];
        crate::crypto::random_bytes(&mut secret);
        AddressValidator {
            secret,
            lifetime: TOKEN_LIFETIME_SECONDS,
        }
    }
}

impl AddressValidator {
    pub fn with_secret(secret: &[u8], lifetime: f64) -> AddressValidator {
        AddressValidator {
            secret: secret.to_vec(),
            lifetime,
        }
    }

    fn tag(&self, body: &[u8], address: &SocketAddr) -> Vec<u8> {
        let mut data = body.to_vec();
        data.extend(address_bytes(address));
        hmac(HashAlg::Sha256, &self.secret, &data)[..16].to_vec()
    }

    /// Token atado a esta direccion y al primer id del cliente.
    pub fn issue(&self, address: &SocketAddr, original_destination_cid: &[u8]) -> Vec<u8> {
        self.issue_at(address, original_destination_cid, unix_now())
    }

    pub fn issue_at(&self, address: &SocketAddr, original_destination_cid: &[u8], now: f64) -> Vec<u8> {
        let mut body = (now as u64).to_be_bytes().to_vec();
        body.push(original_destination_cid.len() as u8);
        body.extend_from_slice(original_destination_cid);
        let tag = self.tag(&body, address);
        body.extend(tag);
        body
    }

    /// El id original que lleva un token valido, o `None`.
    pub fn validate(&self, token: &[u8], address: &SocketAddr) -> Option<Vec<u8>> {
        self.validate_at(token, address, unix_now())
    }

    pub fn validate_at(&self, token: &[u8], address: &SocketAddr, now: f64) -> Option<Vec<u8>> {
        if token.len() < 8 + 1 + 16 {
            return None;
        }
        let issued = u64::from_be_bytes(token[..8].try_into().ok()?);
        let body_end = 9 + token[8] as usize;
        if token.len() != body_end + 16 {
            return None;
        }
        let expected = self.tag(&token[..body_end], address);
        if !crate::crypto::constant_time_eq(&token[body_end..], &expected) {
            return None;
        }
        if self.lifetime > 0.0 && now - issued as f64 > self.lifetime {
            return None;
        }
        Some(token[9..body_end].to_vec())
    }
}

/// Tope de envio a una direccion que no ha demostrado existir.
#[derive(Debug, Clone)]
pub struct AmplificationLimit {
    pub factor: usize,
    pub received: usize,
    pub sent: usize,
    pub validated: bool,
}

impl Default for AmplificationLimit {
    fn default() -> Self {
        AmplificationLimit {
            factor: AMPLIFICATION_LIMIT,
            received: 0,
            sent: 0,
            validated: false,
        }
    }
}

impl AmplificationLimit {
    pub fn on_received(&mut self, size: usize) {
        self.received += size;
    }

    pub fn on_sent(&mut self, size: usize) {
        self.sent += size;
    }

    /// `None`: sin tope (direccion validada).
    pub fn budget(&self) -> Option<usize> {
        if self.validated {
            return None;
        }
        Some((self.received * self.factor).saturating_sub(self.sent))
    }

    pub fn may_send(&self, size: usize) -> bool {
        self.budget().map_or(true, |b| size <= b)
    }

    pub fn validate(&mut self) {
        self.validated = true;
    }

    pub fn describe(&self) -> Json {
        crate::obj! {
            "validated" => self.validated,
            "received" => self.received,
            "sent" => self.sent,
            "budget" => self.budget().map(Json::from).unwrap_or(Json::Null),
        }
    }
}

/// El desafio pendiente en un camino al que se ha movido el par.
#[derive(Debug, Clone, Default)]
pub struct PathValidator {
    pub challenges: HashMap<[u8; 8], SocketAddr>,
    pub validated_paths: HashSet<SocketAddr>,
    pub migrations: u64,
}

impl PathValidator {
    /// Empieza a validar un camino; devuelve los datos a enviar.
    pub fn challenge(&mut self, address: SocketAddr) -> [u8; 8] {
        let mut data = [0u8; 8];
        crate::crypto::random_bytes(&mut data);
        if self.challenges.len() >= 64 {
            self.challenges.clear();
        }
        self.challenges.insert(data, address);
        data
    }

    /// Un PATH_RESPONSE solo cuenta desde la direccion a la que se envio.
    pub fn on_response(&mut self, data: &[u8; 8], address: SocketAddr) -> bool {
        match self.challenges.remove(data) {
            Some(expected) if expected == address => {
                self.validated_paths.insert(address);
                self.migrations += 1;
                true
            }
            _ => false,
        }
    }

    pub fn is_validated(&self, address: &SocketAddr) -> bool {
        self.validated_paths.contains(address)
    }

    pub fn describe(&self) -> Json {
        let mut paths: Vec<String> = self.validated_paths.iter().map(|a| a.to_string()).collect();
        paths.sort();
        crate::obj! {
            "pending_challenges" => self.challenges.len(),
            "validated_paths" => Json::Array(paths.into_iter().map(Json::from).collect()),
            "migrations" => self.migrations,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tokens_limits_and_paths() {
        let v = AddressValidator::with_secret(b"k", 600.0);
        let a: SocketAddr = "127.0.0.1:4433".parse().unwrap();
        let b: SocketAddr = "127.0.0.1:4434".parse().unwrap();
        let token = v.issue_at(&a, b"odcid", 1000.0);
        assert_eq!(v.validate_at(&token, &a, 1010.0), Some(b"odcid".to_vec()));
        assert_eq!(v.validate_at(&token, &b, 1010.0), None);
        assert_eq!(v.validate_at(&token, &a, 2000.0), None);
        let mut forged = token.clone();
        forged[3] ^= 1;
        assert_eq!(v.validate_at(&forged, &a, 1010.0), None);

        let mut limit = AmplificationLimit::default();
        limit.on_received(1200);
        assert!(limit.may_send(3600));
        limit.on_sent(3000);
        assert!(!limit.may_send(1000));
        limit.validate();
        assert!(limit.may_send(1 << 30));

        let mut paths = PathValidator::default();
        let data = paths.challenge(b);
        assert!(!paths.on_response(&data, a));
        let data = paths.challenge(b);
        assert!(paths.on_response(&data, b));
        assert!(paths.is_validated(&b));
    }
}
