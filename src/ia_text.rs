//! Tokens UTF-8 acotados y rasgos de texto deterministas.

use crate::blake2::Blake2b;
use crate::ia::{py_sum, IaError, IaResult};
use crate::unicode;

fn positive(value: usize, name: &str) -> IaResult<usize> {
    if value == 0 {
        return Err(IaError::Value(format!("{name} must be a positive integer")));
    }
    Ok(value)
}

/// Bytes UTF-8 reversibles (IDs 0..255), sin normalizar el texto.
///
/// Son tokens de bytes, no la contabilidad de tokens de un proveedor.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ByteTokenizer {
    /// Máximo de bytes (y de caracteres) aceptados.
    pub max_bytes: usize,
}

impl Default for ByteTokenizer {
    fn default() -> Self {
        ByteTokenizer { max_bytes: 1_000_000 }
    }
}

impl ByteTokenizer {
    /// Tamaño del vocabulario.
    pub const VOCAB_SIZE: usize = 256;

    /// Tokenizador con otro límite.
    pub fn new(max_bytes: usize) -> IaResult<ByteTokenizer> {
        Ok(ByteTokenizer {
            max_bytes: positive(max_bytes, "max_bytes")?,
        })
    }

    /// Los bytes UTF-8 del texto.
    pub fn encode(&self, text: &str) -> IaResult<Vec<u8>> {
        if text.chars().count() > self.max_bytes || text.len() > self.max_bytes {
            return Err(IaError::Value("text exceeds max_bytes".into()));
        }
        Ok(text.as_bytes().to_vec())
    }

    /// El texto de unos IDs de bytes (UTF-8 inválido se rechaza).
    pub fn decode(&self, tokens: &[i64]) -> IaResult<String> {
        let mut encoded = Vec::with_capacity(tokens.len().min(self.max_bytes));
        for &token in tokens {
            if encoded.len() >= self.max_bytes {
                return Err(IaError::Value("tokens exceed max_bytes".into()));
            }
            if !(0..256).contains(&token) {
                return Err(IaError::Value("tokens must be integer byte IDs in 0..255".into()));
            }
            encoded.push(token as u8);
        }
        String::from_utf8(encoded).map_err(|e| {
            let position = e.utf8_error().valid_up_to();
            IaError::Value(format!(
                "'utf-8' codec can't decode bytes in position {position}: invalid utf-8"
            ))
        })
    }
}

/// Conteos de n-gramas de caracteres en un vector de ancho fijo con hash
/// estable (BLAKE2b de 8 bytes, big-endian, módulo `n_features`).
///
/// La normalización NFC y el `casefold` opcional solo afectan a los rasgos.
/// `normalize` escala cada vector a norma euclídea 1; un texto vacío da ceros.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct HashingTextVectorizer {
    pub n_features: usize,
    pub ngram_range: (usize, usize),
    pub lowercase: bool,
    pub normalize: bool,
    pub max_chars: usize,
}

impl Default for HashingTextVectorizer {
    fn default() -> Self {
        HashingTextVectorizer {
            n_features: 256,
            ngram_range: (1, 3),
            lowercase: true,
            normalize: true,
            max_chars: 100_000,
        }
    }
}

impl HashingTextVectorizer {
    /// Valida la configuración.
    pub fn new(
        n_features: usize,
        ngram_range: (usize, usize),
        lowercase: bool,
        normalize: bool,
        max_chars: usize,
    ) -> IaResult<HashingTextVectorizer> {
        positive(n_features, "n_features")?;
        if n_features > 65_536 {
            return Err(IaError::Value("n_features must not exceed 65536".into()));
        }
        let (low, high) = ngram_range;
        if !(1 <= low && low <= high && high <= 8) {
            return Err(IaError::Value("ngram_range must satisfy 1 <= low <= high <= 8".into()));
        }
        Ok(HashingTextVectorizer {
            n_features,
            ngram_range,
            lowercase,
            normalize,
            max_chars: positive(max_chars, "max_chars")?,
        })
    }

    /// El vector de rasgos de un texto.
    pub fn transform(&self, text: &str) -> IaResult<Vec<f64>> {
        if text.chars().count() > self.max_chars {
            return Err(IaError::Value("text exceeds max_chars".into()));
        }
        let folded = if self.lowercase {
            unicode::casefold(text)
        } else {
            text.to_string()
        };
        let normalized = unicode::normalize_form(unicode::Form::Nfc, &folded);
        // Índice de byte de cada carácter (y el final) para cortar n-gramas.
        let bounds: Vec<usize> = normalized
            .char_indices()
            .map(|(i, _)| i)
            .chain(std::iter::once(normalized.len()))
            .collect();
        let length = bounds.len() - 1;
        if length > self.max_chars {
            return Err(IaError::Value("normalized text exceeds max_chars".into()));
        }
        let mut vector = vec![0.0; self.n_features];
        for width in self.ngram_range.0..=self.ngram_range.1 {
            if width > length {
                continue;
            }
            for offset in 0..=length - width {
                let gram = &normalized.as_bytes()[bounds[offset]..bounds[offset + width]];
                let digest = Blake2b::digest(gram, 8);
                let value = u64::from_be_bytes(digest[..8].try_into().expect("8-byte digest"));
                vector[(value % self.n_features as u64) as usize] += 1.0;
            }
        }
        if self.normalize {
            let norm = py_sum(vector.iter().map(|v| v * v)).sqrt();
            if norm != 0.0 {
                for value in &mut vector {
                    *value /= norm;
                }
            }
        }
        Ok(vector)
    }

    /// Transforma varios textos.
    pub fn transform_batch<S: AsRef<str>>(&self, texts: &[S]) -> IaResult<Vec<Vec<f64>>> {
        texts.iter().map(|t| self.transform(t.as_ref())).collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn byte_tokens_round_trip() {
        let tokenizer = ByteTokenizer::new(16).unwrap();
        let tokens = tokenizer.encode("año").unwrap();
        assert_eq!(tokens, [97, 195, 177, 111]);
        let ids: Vec<i64> = tokens.iter().map(|&b| b as i64).collect();
        assert_eq!(tokenizer.decode(&ids).unwrap(), "año");
        assert!(tokenizer.decode(&[300]).is_err());
        assert!(tokenizer.encode(&"x".repeat(17)).is_err());
    }

    #[test]
    fn hashing_vectors_are_normalized() {
        let vectorizer = HashingTextVectorizer::default();
        let vector = vectorizer.transform("Hola MUNDO").unwrap();
        let norm: f64 = vector.iter().map(|v| v * v).sum();
        assert!((norm - 1.0).abs() < 1e-12);
        assert_eq!(vector, vectorizer.transform("hola mundo").unwrap());
        assert!(vectorizer.transform("").unwrap().iter().all(|v| *v == 0.0));
        assert!(HashingTextVectorizer::new(10, (2, 1), true, true, 10).is_err());
    }
}
