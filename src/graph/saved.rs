//! La caché KV en un fichero: un prompt largo ya leído se recupera sin volver
//! a pasarlo por el modelo.
//!
//! Formato (little-endian): [`MAGIC`], la huella del modelo (32 bytes), el
//! tipo de los valores (`u32`, bytes por valor), las atenciones (`u32`), las
//! posiciones (`u64`), sus ids (`u32`), las cabezas KV y su tamaño en cada
//! atención (dos `u32`) y, por atención, las filas de claves y las de valores.

use std::fs::{File, OpenOptions};
use std::io::{BufReader, BufWriter, Read, Write};
use std::path::{Path, PathBuf};
use std::time::UNIX_EPOCH;

use super::{value_err, GraphCache, GraphError, GraphModel, GraphResult, SlotRows};
use crate::accel::Half;

const MAGIC: &[u8; 8] = b"WSBKV\0\0\x01";
/// Bytes de la cabecera: hasta los ids.
const HEADER: usize = 8 + 32 + 4 + 4 + 8;
/// Valores que se convierten de una vez.
const CHUNK: usize = 4096;

fn io(error: std::io::Error) -> GraphError {
    GraphError::Io(error.to_string())
}

/// Un valor de la caché como bytes.
trait Stored<const N: usize>: Copy {
    fn bytes(self) -> [u8; N];
    fn value(bytes: [u8; N]) -> Self;
}

impl Stored<8> for f64 {
    fn bytes(self) -> [u8; 8] {
        self.to_le_bytes()
    }
    fn value(bytes: [u8; 8]) -> f64 {
        f64::from_le_bytes(bytes)
    }
}

impl Stored<2> for Half {
    fn bytes(self) -> [u8; 2] {
        self.0.to_le_bytes()
    }
    fn value(bytes: [u8; 2]) -> Half {
        Half(u16::from_le_bytes(bytes))
    }
}

fn write_rows<T: Stored<N>, const N: usize>(out: &mut impl Write, rows: &[Vec<T>]) -> std::io::Result<()> {
    let mut bytes = Vec::with_capacity(CHUNK * N);
    for part in rows.iter().flat_map(|row| row.chunks(CHUNK)) {
        bytes.clear();
        part.iter().for_each(|v| bytes.extend_from_slice(&v.bytes()));
        out.write_all(&bytes)?;
    }
    Ok(())
}

fn read_rows<T: Stored<N>, const N: usize>(
    input: &mut impl Read,
    rows: &mut [Vec<T>],
    count: usize,
) -> std::io::Result<()> {
    let mut bytes = vec![0u8; CHUNK * N];
    for row in rows {
        row.reserve_exact(count);
        while row.len() < count {
            let part = &mut bytes[..CHUNK.min(count - row.len()) * N];
            input.read_exact(part)?;
            row.extend(part.chunks_exact(N).map(|v| T::value(v.try_into().expect("N bytes"))));
        }
    }
    Ok(())
}

fn read_u32(input: &mut impl Read) -> std::io::Result<u32> {
    let mut bytes = [0u8; 4];
    input.read_exact(&mut bytes)?;
    Ok(u32::from_le_bytes(bytes))
}

impl GraphModel {
    /// Qué modelo es: su grafo y el tamaño y la fecha de su fichero de pesos.
    fn fingerprint(&self) -> GraphResult<[u8; 32]> {
        let Some(path) = self.store.file_path() else {
            return value_err("a cache can only be saved for a model loaded from a file");
        };
        let info = std::fs::metadata(path).map_err(io)?;
        let modified = info.modified().map_err(io)?.duration_since(UNIX_EPOCH);
        let mut data = self.spec.dump().into_bytes();
        data.extend(info.len().to_le_bytes());
        data.extend(modified.map_or(0, |time| time.as_nanos()).to_le_bytes());
        Ok(crate::crypto::sha256(&data))
    }

    /// Guarda `cache` en `path`, de forma atómica. El fichero contiene los ids
    /// de la conversación: solo lo puede leer el usuario que lo crea.
    ///
    /// El modelo debe venir de un fichero. Con [`load_cache`](Self::load_cache),
    /// un prompt que empieza igual no se vuelve a leer:
    ///
    /// ```no_run
    /// # use wsbuilder::graph::{GraphModel, GraphModelOptions};
    /// # use wsbuilder::ia_lm::GenerateOptions;
    /// # fn main() -> Result<(), Box<dyn std::error::Error>> {
    /// let modelo = GraphModel::load("modelo.gguf", &GraphModelOptions::default())?;
    /// let mut cache = modelo.load_cache("charla.kv").unwrap_or_else(|_| modelo.new_cache());
    /// modelo.generate("Un prompt largo", Some(&mut cache), &GenerateOptions::default())?;
    /// modelo.save_cache(&cache, "charla.kv")?;
    /// # Ok(())
    /// # }
    /// ```
    pub fn save_cache(&self, cache: &GraphCache, path: impl AsRef<Path>) -> GraphResult<()> {
        self.check_cache(cache)?;
        let fingerprint = self.fingerprint()?;
        let path = path.as_ref();
        let mut random = [0u8; 16];
        crate::crypto::random_bytes(&mut random);
        let temporary = PathBuf::from(format!("{}.tmp-{}", path.display(), crate::crypto::hex(&random)));
        let result = self
            .write_cache(cache, &fingerprint, &temporary)
            .and_then(|()| std::fs::rename(&temporary, path));
        result.map_err(|error| {
            let _ = std::fs::remove_file(&temporary);
            io(error)
        })
    }

    fn write_cache(&self, cache: &GraphCache, fingerprint: &[u8; 32], path: &Path) -> std::io::Result<()> {
        let mut options = OpenOptions::new();
        options.write(true).create_new(true);
        #[cfg(unix)]
        std::os::unix::fs::OpenOptionsExt::mode(&mut options, 0o600);
        let mut out = BufWriter::new(options.open(path)?);
        out.write_all(MAGIC)?;
        out.write_all(fingerprint)?;
        out.write_all(&(cache.width() as u32).to_le_bytes())?;
        out.write_all(&(cache.slots.len() as u32).to_le_bytes())?;
        out.write_all(&(cache.length as u64).to_le_bytes())?;
        for token in &cache.tokens {
            out.write_all(&token.to_le_bytes())?;
        }
        for (heads, dim) in self.attention_heads.iter().zip(&self.attention_dims) {
            out.write_all(&(*heads as u32).to_le_bytes())?;
            out.write_all(&(*dim as u32).to_le_bytes())?;
        }
        for rows in &cache.slots {
            match rows {
                SlotRows::F64(keys, values) => {
                    write_rows(&mut out, keys)?;
                    write_rows(&mut out, values)?;
                }
                SlotRows::F16(keys, values) => {
                    write_rows(&mut out, keys)?;
                    write_rows(&mut out, values)?;
                }
            }
        }
        out.flush()
    }

    /// La caché que guardó [`save_cache`](Self::save_cache).
    ///
    /// Es un error si el fichero está cortado, si es de otro modelo (o los
    /// pesos han cambiado desde entonces) o si no cabe en `max_context`.
    pub fn load_cache(&self, path: impl AsRef<Path>) -> GraphResult<GraphCache> {
        let file = File::open(path).map_err(io)?;
        let size = file.metadata().map_err(io)?.len();
        let mut input = BufReader::new(file);
        let mut header = [0u8; HEADER];
        if input.read_exact(&mut header).is_err() || &header[..8] != MAGIC {
            return value_err("the file is not a saved cache");
        }
        if header[8..40] != self.fingerprint()? {
            return value_err("the saved cache belongs to another model");
        }
        let word = |at: usize| u32::from_le_bytes(header[at..at + 4].try_into().expect("4 bytes")) as usize;
        let (width, slots) = (word(40), word(44));
        let length = u64::from_le_bytes(header[48..56].try_into().expect("8 bytes"));
        if slots != self.attention_heads.len() || !(width == 2 || width == 8) {
            return value_err("the saved cache does not match this model's attention layers");
        }
        if length > self.max_context as u64 {
            return value_err(format!(
                "the saved cache has {length} tokens; max_context is {}",
                self.max_context
            ));
        }
        let length = length as usize;
        // El tamaño exacto se comprueba antes de reservar memoria.
        let layers = || self.attention_heads.iter().zip(&self.attention_dims);
        let values: usize = layers().map(|(heads, dim)| 2 * heads * dim * length).sum();
        if size != (HEADER + 4 * length + 8 * slots + values * width) as u64 {
            return value_err("the saved cache is incomplete");
        }
        let mut cache = self.cache_with(width == 2);
        for _ in 0..length {
            let token = read_u32(&mut input).map_err(io)?;
            self.check_token(token)?;
            cache.tokens.push(token);
        }
        for (heads, dim) in layers() {
            let saved = (read_u32(&mut input).map_err(io)?, read_u32(&mut input).map_err(io)?);
            if saved != (*heads as u32, *dim as u32) {
                return value_err("the saved cache does not match this model's attention layers");
            }
        }
        for (rows, dim) in cache.slots.iter_mut().zip(&self.attention_dims) {
            let count = length * dim;
            match rows {
                SlotRows::F64(keys, values) => {
                    read_rows(&mut input, keys, count).map_err(io)?;
                    read_rows(&mut input, values, count).map_err(io)?;
                }
                SlotRows::F16(keys, values) => {
                    read_rows(&mut input, keys, count).map_err(io)?;
                    read_rows(&mut input, values, count).map_err(io)?;
                }
            }
        }
        cache.length = length;
        Ok(cache)
    }
}

impl GraphCache {
    /// Bytes por valor: 2 (`f16`) u 8 (`f64`).
    fn width(&self) -> usize {
        match self.slots.first() {
            Some(SlotRows::F16(..)) => 2,
            _ => 8,
        }
    }
}
