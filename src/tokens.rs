//! Tokens firmados con ML-DSA para autenticar llamadas a la API.
//!
//! Funcionan como un JWT firmado, pero la firma es ML-DSA: nadie con un
//! ordenador cuantico puede falsificarlos.
//!
//! ```no_run
//! use wsbuilder::tokens::TokenOptions;
//! use wsbuilder::{obj, App, Request, Response};
//!
//! let mut app = App::new();
//! let tokens = app
//!     .enable_pq_tokens(TokenOptions { issuer: Some("auth.internal".into()), ..TokenOptions::default() })
//!     .unwrap();
//! let issuer = tokens.clone();
//! app.api_methods("/login", &["POST"], move |_r: &Request| {
//!     obj! { "token" => issuer.issue(&obj! { "sub" => "ada" }).unwrap() }
//! });
//! app.api("/me", tokens.protect(|_r: &Request, claims| Response::json(claims)));
//! ```
//!
//! Formato: `wspq1.<claims JSON en base64url>.<firma en base64url>`. La firma
//! cubre `wspq1.<claims>` con el contexto ML-DSA `wsbuilder-token-v1`, asi
//! que una firma hecha para otra cosa nunca verifica como token. Se
//! comprueban `exp`, `nbf`, `iat`, `iss`, `aud` y `kid` cuando estan.
//!
//! Quien solo verifica necesita la clave publica: los servicios que aceptan
//! tokens no guardan nada con lo que se puedan emitir.

use std::sync::Arc;

use crate::crypto::{base64_decode, base64_encode};
use crate::http::{IntoResponse, Request, Response};
use crate::json::Json;
use crate::pqc::{self, PrivateKey, PublicKey};

pub const PREFIX: &str = "wspq1";
pub const CONTEXT: &[u8] = b"wsbuilder-token-v1";
pub const DEFAULT_LEEWAY: f64 = 30.0;

/// Token mal formado, falsificado, caducado o que no es para nosotros.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TokenError(pub String);

impl std::fmt::Display for TokenError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for TokenError {}

impl From<pqc::PqError> for TokenError {
    fn from(e: pqc::PqError) -> Self {
        TokenError(e.0)
    }
}

pub type TokenResult<T> = Result<T, TokenError>;

fn fail<T>(msg: impl Into<String>) -> TokenResult<T> {
    Err(TokenError(msg.into()))
}

fn b64e(data: &[u8]) -> String {
    base64_encode(data)
        .trim_end_matches('=')
        .chars()
        .map(|c| match c {
            '+' => '-',
            '/' => '_',
            c => c,
        })
        .collect()
}

fn b64d(text: &str) -> TokenResult<Vec<u8>> {
    let mut s: String = text
        .chars()
        .map(|c| match c {
            '-' => '+',
            '_' => '/',
            c => c,
        })
        .collect();
    s.push_str(&"=".repeat((4 - s.len() % 4) % 4));
    base64_decode(&s).ok_or_else(|| TokenError("token is not valid base64url".into()))
}

/// JSON canonico, compacto (`,` y `:` sin espacios):
/// claves ordenadas por punto de codigo (en todos los niveles) y todo lo que
/// no es ASCII escapado como `\uXXXX` (pares sustitutos fuera del BMP).
pub fn canonical_json(value: &Json) -> String {
    fn sorted(value: &Json) -> Json {
        match value {
            Json::Object(fields) => {
                let mut fields: Vec<(String, Json)> = fields.iter().map(|(k, v)| (k.clone(), sorted(v))).collect();
                fields.sort_by(|a, b| a.0.cmp(&b.0));
                // Clave repetida: gana la ultima.
                let mut out: Vec<(String, Json)> = Vec::with_capacity(fields.len());
                for (k, v) in fields {
                    match out.last_mut() {
                        Some(last) if last.0 == k => last.1 = v,
                        _ => out.push((k, v)),
                    }
                }
                Json::Object(out)
            }
            Json::Array(items) => Json::Array(items.iter().map(sorted).collect()),
            other => other.clone(),
        }
    }
    let text = sorted(value).dump();
    let mut out = String::with_capacity(text.len());
    for c in text.chars() {
        if c.is_ascii() {
            out.push(c);
        } else {
            let mut units = [0u16; 2];
            for u in c.encode_utf16(&mut units) {
                out.push_str(&format!("\\u{u:04x}"));
            }
        }
    }
    out
}

fn set_default(claims: &mut Vec<(String, Json)>, key: &str, value: Json) {
    if !claims.iter().any(|(k, _)| k == key) {
        claims.push((key.to_string(), value));
    }
}

fn now_f64() -> f64 {
    crate::timeutil::now_unix()
}

/// Opciones de [`sign_token`].
#[derive(Debug, Clone, Default)]
pub struct SignOptions {
    /// Segundos de vida: fija `exp` (siempre).
    pub ttl: Option<i64>,
    pub issuer: Option<String>,
    /// Una cadena o una lista de cadenas.
    pub audience: Option<Json>,
    /// Instante de emision (Unix); por defecto, ahora.
    pub now: Option<f64>,
}

/// Token firmado con `claims` (un objeto JSON).
pub fn sign_token(private_key: &PrivateKey, claims: &Json, options: &SignOptions) -> TokenResult<String> {
    if !private_key.is_signature() {
        return fail("tokens are signed with an ML-DSA key");
    }
    let mut body = match claims {
        Json::Object(fields) => fields.clone(),
        Json::Null => Vec::new(),
        _ => return fail("token claims must be a JSON object"),
    };
    let moment = options.now.unwrap_or_else(now_f64).floor() as i64;
    set_default(&mut body, "iat", Json::Int(moment));
    if let Some(ttl) = options.ttl {
        body.retain(|(k, _)| k != "exp");
        body.push(("exp".into(), Json::Int(moment + ttl)));
    }
    if let Some(issuer) = &options.issuer {
        set_default(&mut body, "iss", Json::Str(issuer.clone()));
    }
    if let Some(audience) = &options.audience {
        set_default(&mut body, "aud", audience.clone());
    }
    let kid = private_key.public_key().fingerprint()[..16].to_string();
    set_default(&mut body, "kid", Json::Str(kid));
    let payload = b64e(canonical_json(&Json::Object(body)).as_bytes());
    let signed = format!("{PREFIX}.{payload}");
    let signature = private_key.sign(signed.as_bytes(), CONTEXT)?;
    Ok(format!("{signed}.{}", b64e(&signature)))
}

/// Opciones de [`verify_token`].
#[derive(Debug, Clone)]
pub struct VerifyOptions {
    pub issuer: Option<String>,
    pub audience: Option<String>,
    /// Margen en segundos para relojes desfasados.
    pub leeway: f64,
    pub now: Option<f64>,
}

impl Default for VerifyOptions {
    fn default() -> Self {
        VerifyOptions {
            issuer: None,
            audience: None,
            leeway: DEFAULT_LEEWAY,
            now: None,
        }
    }
}

fn number(claims: &Json, key: &str) -> TokenResult<Option<f64>> {
    match claims.get(key) {
        None => Ok(None),
        Some(Json::Int(n)) => Ok(Some(*n as f64)),
        Some(Json::Float(f)) => Ok(Some(*f)),
        Some(Json::Str(s)) => s
            .trim()
            .parse::<f64>()
            .map(Some)
            .map_err(|_| TokenError(format!("token claim '{key}' is not a number"))),
        Some(_) => fail(format!("token claim '{key}' is not a number")),
    }
}

/// Comprueba `token` y devuelve sus claims.
///
/// `public_keys` admite varias claves (rotacion): vale la que acepte el
/// token, probando primero la que nombra su `kid`.
pub fn verify_token(public_keys: &[PublicKey], token: &str, options: &VerifyOptions) -> TokenResult<Json> {
    let parts: Vec<&str> = token.trim().split('.').collect();
    if parts.len() != 3 || parts[0] != PREFIX {
        return fail("not a wsbuilder post-quantum token");
    }
    let signed = format!("{}.{}", parts[0], parts[1]);
    let signature = b64d(parts[2])?;
    let claims = b64d(parts[1])?;
    let claims = std::str::from_utf8(&claims)
        .ok()
        .and_then(|text| Json::parse(text).ok())
        .ok_or_else(|| TokenError("token claims are not JSON".into()))?;
    if !matches!(claims, Json::Object(_)) {
        return fail("token claims must be a JSON object");
    }
    let kid = claims.get("kid").and_then(Json::as_str).unwrap_or("");
    let mut keys: Vec<&PublicKey> = public_keys.iter().collect();
    keys.sort_by_key(|k| {
        if !kid.is_empty() && k.fingerprint().starts_with(kid) {
            0
        } else {
            1
        }
    });
    let valid = keys
        .iter()
        .any(|k| k.is_signature() && k.verify(signed.as_bytes(), &signature, CONTEXT).unwrap_or(false));
    if !valid {
        return fail("token signature does not verify");
    }
    let moment = options.now.unwrap_or_else(now_f64);
    if let Some(exp) = number(&claims, "exp")? {
        if moment > exp + options.leeway {
            return fail("token has expired");
        }
    }
    if let Some(nbf) = number(&claims, "nbf")? {
        if moment + options.leeway < nbf {
            return fail("token is not valid yet");
        }
    }
    if let Some(issuer) = &options.issuer {
        if claims.get("iss").and_then(Json::as_str) != Some(issuer.as_str()) {
            return fail("token issuer does not match");
        }
    }
    if let Some(audience) = &options.audience {
        let wanted = Json::Str(audience.clone());
        let accepted = match claims.get("aud") {
            Some(Json::Array(items)) => items.contains(&wanted),
            Some(aud) => *aud == wanted,
            None => false,
        };
        if !accepted {
            return fail("token audience does not match");
        }
    }
    Ok(claims)
}

// ------------------------------------------------------------- autoridad

/// Opciones de [`TokenAuthority::new`] (y de `App::enable_pq_tokens`).
#[derive(Debug, Clone)]
pub struct TokenOptions {
    /// Clave para emitir; sin ella ni `public_keys` se genera una nueva.
    pub private_key: Option<PrivateKey>,
    /// Claves aceptadas ademas de la propia (rotacion o solo verificar).
    pub public_keys: Vec<PublicKey>,
    /// Algoritmo de la clave generada (`"ML-DSA-65"`).
    pub algorithm: String,
    pub issuer: Option<String>,
    pub audience: Option<String>,
    /// Vida por defecto de los tokens emitidos; `None`, sin `exp`.
    pub default_ttl: Option<i64>,
    pub leeway: f64,
}

impl Default for TokenOptions {
    fn default() -> Self {
        TokenOptions {
            private_key: None,
            public_keys: Vec::new(),
            algorithm: "ML-DSA-65".into(),
            issuer: None,
            audience: None,
            default_ttl: Some(3600),
            leeway: DEFAULT_LEEWAY,
        }
    }
}

impl TokenOptions {
    /// Carga la clave privada desde su texto (p. ej. una variable de entorno).
    pub fn with_private_key_text(mut self, text: &str) -> TokenResult<TokenOptions> {
        self.private_key = Some(pqc::load_private_key(text)?);
        Ok(self)
    }
}

/// Emite y comprueba tokens para una aplicacion.
#[derive(Debug)]
pub struct TokenAuthority {
    pub private_key: Option<PrivateKey>,
    pub public_keys: Vec<PublicKey>,
    pub issuer: Option<String>,
    pub audience: Option<String>,
    pub default_ttl: Option<i64>,
    pub leeway: f64,
}

impl TokenAuthority {
    pub fn new(options: TokenOptions) -> TokenResult<TokenAuthority> {
        let private_key = match options.private_key {
            Some(k) => Some(k),
            None if options.public_keys.is_empty() => Some(pqc::generate_signing_key(&options.algorithm)?),
            None => None,
        };
        let mut keys = options.public_keys;
        if let Some(key) = &private_key {
            if !key.is_signature() {
                return fail("tokens are signed with an ML-DSA key");
            }
            let own = key.public_key();
            if !keys.contains(&own) {
                keys.insert(0, own);
            }
        }
        Ok(TokenAuthority {
            private_key,
            public_keys: keys,
            issuer: options.issuer,
            audience: options.audience,
            default_ttl: options.default_ttl,
            leeway: options.leeway,
        })
    }

    pub fn public_key(&self) -> &PublicKey {
        &self.public_keys[0]
    }

    /// Token con `claims` y la vida por defecto.
    pub fn issue(&self, claims: &Json) -> TokenResult<String> {
        self.issue_with(claims, self.default_ttl, None)
    }

    pub fn issue_with(&self, claims: &Json, ttl: Option<i64>, audience: Option<&str>) -> TokenResult<String> {
        let Some(key) = &self.private_key else {
            return fail("this authority only verifies tokens (no private key)");
        };
        sign_token(
            key,
            claims,
            &SignOptions {
                ttl,
                issuer: self.issuer.clone(),
                audience: audience.or(self.audience.as_deref()).map(Json::from),
                now: None,
            },
        )
    }

    pub fn verify(&self, token: &str) -> TokenResult<Json> {
        self.verify_audience(token, None)
    }

    pub fn verify_audience(&self, token: &str, audience: Option<&str>) -> TokenResult<Json> {
        verify_token(
            &self.public_keys,
            token,
            &VerifyOptions {
                issuer: self.issuer.clone(),
                audience: audience.map(str::to_string).or_else(|| self.audience.clone()),
                leeway: self.leeway,
                now: None,
            },
        )
    }

    /// El token de `Authorization: Bearer ...`, si lo hay.
    pub fn token_from_request<'a>(&self, request: &'a Request) -> Option<&'a str> {
        let value = request.header("Authorization")?;
        let (scheme, credential) = value.split_once(' ').unwrap_or((value, ""));
        let credential = credential.trim();
        (scheme.eq_ignore_ascii_case("bearer") && !credential.is_empty()).then_some(credential)
    }

    /// Claims del token de la peticion.
    pub fn authenticate(&self, request: &Request) -> TokenResult<Json> {
        let token = self
            .token_from_request(request)
            .ok_or_else(|| TokenError("missing bearer token".into()))?;
        self.verify(token)
    }

    /// Envuelve `handler`: responde 401 salvo que la peticion traiga un token
    /// valido, y le pasa sus claims.
    pub fn protect<F, R>(self: &Arc<Self>, handler: F) -> impl Fn(&Request) -> Response + Send + Sync + 'static
    where
        F: Fn(&Request, &Json) -> R + Send + Sync + 'static,
        R: IntoResponse,
    {
        self.protect_with(|_| true, handler)
    }

    /// Como [`TokenAuthority::protect`] con una comprobacion extra (roles,
    /// scopes): si `require` devuelve `false` la respuesta es 403.
    pub fn protect_with<Q, F, R>(
        self: &Arc<Self>,
        require: Q,
        handler: F,
    ) -> impl Fn(&Request) -> Response + Send + Sync + 'static
    where
        Q: Fn(&Json) -> bool + Send + Sync + 'static,
        F: Fn(&Request, &Json) -> R + Send + Sync + 'static,
        R: IntoResponse,
    {
        let authority = Arc::clone(self);
        move |request: &Request| match authority.authenticate(request) {
            Err(e) => Response::json(&crate::obj! { "error" => "unauthorized", "detail" => e.0 })
                .status(401)
                .header("WWW-Authenticate", "Bearer realm=\"wsbuilder\", alg=\"ML-DSA\""),
            Ok(claims) if !require(&claims) => Response::json(&crate::obj! { "error" => "forbidden" }).status(403),
            Ok(claims) => handler(request, &claims).into_response(),
        }
    }

    pub fn describe(&self) -> Json {
        crate::obj! {
            "algorithm" => self.public_key().algorithm_name(),
            "issuer" => self.issuer.clone(),
            "audience" => self.audience.clone(),
            "can_issue" => self.private_key.is_some(),
            "keys" => self.public_keys.iter().map(|k| k.fingerprint()[..16].to_string()).collect::<Vec<_>>(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::obj;

    fn authority(options: TokenOptions) -> Arc<TokenAuthority> {
        Arc::new(TokenAuthority::new(options).unwrap())
    }

    #[test]
    fn canonical_json_is_stable() {
        let value = obj! { "b" => 1, "a" => obj! { "z" => "ñ", "y" => vec![1.5, 2.0] }, "c" => "😀\n" };
        assert_eq!(
            canonical_json(&value),
            r#"{"a":{"y":[1.5,2.0],"z":"\u00f1"},"b":1,"c":"\ud83d\ude00\n"}"#
        );
        assert_eq!(b64d(&b64e(b"\xff\xfe?")).unwrap(), b"\xff\xfe?");
        assert!(b64d("a").is_err());
    }

    #[test]
    fn issue_verify_and_claims() {
        let tokens = authority(TokenOptions {
            algorithm: "ML-DSA-44".into(),
            issuer: Some("auth.internal".into()),
            audience: Some("api".into()),
            ..TokenOptions::default()
        });
        let token = tokens
            .issue(&obj! { "sub" => "ada", "roles" => vec!["admin"] })
            .unwrap();
        assert!(token.starts_with("wspq1."));
        let claims = tokens.verify(&token).unwrap();
        assert_eq!(claims.get("sub").and_then(Json::as_str), Some("ada"));
        assert_eq!(claims.get("iss").and_then(Json::as_str), Some("auth.internal"));
        assert_eq!(claims.get("aud").and_then(Json::as_str), Some("api"));
        let iat = claims.get("iat").and_then(Json::as_i64).unwrap();
        assert_eq!(claims.get("exp").and_then(Json::as_i64), Some(iat + 3600));
        assert_eq!(
            claims.get("kid").and_then(Json::as_str),
            Some(&tokens.public_key().fingerprint()[..16])
        );

        // Manipular claims o firma invalida el token.
        let parts: Vec<&str> = token.split('.').collect();
        let forged_claims = b64e(br#"{"sub":"eve"}"#);
        let forged = format!("{}.{}.{}", parts[0], forged_claims, parts[2]);
        assert_eq!(tokens.verify(&forged).unwrap_err().0, "token signature does not verify");
        assert_eq!(
            tokens.verify("abc").unwrap_err().0,
            "not a wsbuilder post-quantum token"
        );
        assert_eq!(
            tokens.verify(&format!("{}.!!.{}", parts[0], parts[2])).unwrap_err().0,
            "token is not valid base64url"
        );
        // Otra audiencia, otro emisor, caducado, aun no valido.
        assert_eq!(
            tokens.verify_audience(&token, Some("billing")).unwrap_err().0,
            "token audience does not match"
        );
        let key = tokens.private_key.clone().unwrap();
        let pk = vec![tokens.public_key().clone()];
        let past = sign_token(
            &key,
            &obj! {},
            &SignOptions {
                ttl: Some(10),
                now: Some(now_f64() - 100.0),
                ..SignOptions::default()
            },
        )
        .unwrap();
        assert_eq!(
            verify_token(&pk, &past, &VerifyOptions::default()).unwrap_err().0,
            "token has expired"
        );
        let lenient = VerifyOptions {
            leeway: 120.0,
            ..VerifyOptions::default()
        };
        assert!(verify_token(&pk, &past, &lenient).is_ok());
        let future = sign_token(&key, &obj! { "nbf" => now_f64() as i64 + 600 }, &SignOptions::default()).unwrap();
        assert_eq!(
            verify_token(&pk, &future, &VerifyOptions::default()).unwrap_err().0,
            "token is not valid yet"
        );
        let wrong_issuer = VerifyOptions {
            issuer: Some("other".into()),
            ..VerifyOptions::default()
        };
        assert_eq!(
            verify_token(&pk, &token, &wrong_issuer).unwrap_err().0,
            "token issuer does not match"
        );
        // Lista de audiencias.
        let multi = tokens
            .issue_with(&obj! { "aud" => vec!["a", "b"] }, None, None)
            .unwrap();
        assert!(tokens.verify_audience(&multi, Some("b")).is_ok());
        // Una firma ML-DSA normal (sin el contexto de token) no vale.
        let raw = key.sign(format!("{}.{}", parts[0], parts[1]).as_bytes(), b"").unwrap();
        let no_ctx = format!("{}.{}.{}", parts[0], parts[1], b64e(&raw));
        assert!(tokens.verify(&no_ctx).is_err());
    }

    #[test]
    fn rotation_and_verify_only() {
        let old = authority(TokenOptions {
            algorithm: "ML-DSA-44".into(),
            ..TokenOptions::default()
        });
        let new = authority(TokenOptions {
            private_key: Some(pqc::generate_signing_key("ML-DSA-44").unwrap()),
            public_keys: vec![old.public_key().clone()],
            ..TokenOptions::default()
        });
        assert_eq!(new.public_keys.len(), 2);
        let old_token = old.issue(&obj! { "sub" => "x" }).unwrap();
        assert!(new.verify(&old_token).is_ok());
        assert!(old.verify(&new.issue(&obj! {}).unwrap()).is_err());

        let verifier = authority(TokenOptions {
            public_keys: vec![new.public_key().clone(), old.public_key().clone()],
            ..TokenOptions::default()
        });
        assert!(verifier.verify(&old_token).is_ok());
        assert_eq!(
            verifier.issue(&obj! {}).unwrap_err().0,
            "this authority only verifies tokens (no private key)"
        );
        let d = verifier.describe();
        assert_eq!(d.get("can_issue"), Some(&Json::Bool(false)));
        assert_eq!(d.get("algorithm").and_then(Json::as_str), Some("ML-DSA-44"));
        let kem = pqc::generate_kem_key("ML-KEM-768").unwrap();
        assert!(TokenAuthority::new(TokenOptions {
            private_key: Some(kem),
            ..TokenOptions::default()
        })
        .is_err());
    }

    #[test]
    fn protect_answers_401_403_and_passes_claims() {
        let tokens = authority(TokenOptions {
            algorithm: "ML-DSA-44".into(),
            ..TokenOptions::default()
        });
        let me = tokens.protect(|_r: &Request, claims: &Json| Response::json(claims));
        let admin = tokens.protect_with(
            |claims| claims.get("role").and_then(Json::as_str) == Some("admin"),
            |_r: &Request, _c: &Json| "ok",
        );
        let response = me(&Request::new("GET", "/me"));
        assert_eq!(response.status, 401);
        assert_eq!(
            response.headers.get("WWW-Authenticate"),
            Some("Bearer realm=\"wsbuilder\", alg=\"ML-DSA\"")
        );
        let token = tokens.issue(&obj! { "sub" => "ada" }).unwrap();
        let request = Request::new("GET", "/me").with_header("Authorization", &format!("Bearer {token}"));
        assert_eq!(me(&request).status, 200);
        assert_eq!(admin(&request).status, 403);
        let admin_token = tokens.issue(&obj! { "role" => "admin" }).unwrap();
        let request = Request::new("GET", "/").with_header("Authorization", &format!("bearer {admin_token}"));
        assert_eq!(admin(&request).status, 200);
        let bad = Request::new("GET", "/").with_header("Authorization", "Basic abc");
        assert_eq!(me(&bad).status, 401);
    }
}
