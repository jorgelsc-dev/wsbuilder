//! Importar y guardar modelos de lenguaje.
//!
//! Un modelo son tres cosas: lo que calcula (`model.json`, el formato de
//! grafo de [`crate::graph`]), sus pesos (un NDJSON de
//! [`crate::ndjson_model`]) y su tokenizador. Este módulo los carga del
//! formato que se tenga y los guarda en el formato de wsbuilder:
//!
//! ```no_run
//! use wsbuilder::models;
//!
//! let model = models::import_gguf("/modelos/qwen3-8b-q4_k_m.gguf", None).unwrap();
//! model.save("/modelos/qwen3-8b").unwrap(); // qwen3-8b.json, .ndjson y .tokenizer.json
//! let again = models::import_model("/modelos/qwen3-8b.json", None).unwrap();
//! ```
//!
//! Nada se ejecuta hasta usar el modelo: importar y guardar leen los tensores
//! de uno en uno (un GGUF está proyectado en memoria), así que se puede
//! guardar un modelo mayor que la RAM. Los tensores cuantizados se guardan
//! byte a byte.

use std::fmt;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

use crate::graph::{
    read_graph_spec, real_parent, safe_path, spec_tokenizer, GraphChatOptions, GraphError, GraphModel,
    GraphModelOptions, GraphResult, GraphStream, GraphTokenizer, TensorStore,
};
use crate::graph_convert::{graph_tensors, open_gguf_named};
use crate::ia_lm::GenerateOptions;
use crate::json::Json;
use crate::ndjson_model::{ModelReader, ModelWriter};
use crate::unicode::py_repr;

/// Abre un fichero de pesos NDJSON.
pub fn import_weights(path: impl AsRef<Path>) -> GraphResult<ModelReader> {
    Ok(ModelReader::open(path)?)
}

/// Importa un `.gguf` (las arquitecturas de [`crate::graph_convert::ARCHITECTURES`]):
/// el grafo sale de los metadatos y los tensores quedan en el fichero
/// proyectado hasta que el modelo se ejecuta o se guarda.
pub fn import_gguf(path: impl AsRef<Path>, name: Option<&str>) -> GraphResult<Model> {
    let path = path.as_ref();
    let (spec, tokenizer, weights) = open_gguf_named(path, name)?;
    Ok(Model::new(
        spec,
        Arc::new(weights),
        Some(tokenizer),
        Some(path.to_path_buf()),
    ))
}

/// Los pesos de [`import_model`] y [`Model::import_weights`]: una ruta o un lector abierto.
pub enum Weights {
    Path(PathBuf),
    Reader(ModelReader),
}

impl Weights {
    fn open(self) -> GraphResult<(Arc<dyn TensorStore>, bool)> {
        Ok(match self {
            Weights::Path(path) => (Arc::new(import_weights(path)?), true),
            Weights::Reader(reader) => (Arc::new(reader), false),
        })
    }
}

/// Importa un `model.json` (o el directorio que lo tiene).
///
/// `weights` es el NDJSON de pesos; por defecto el que nombra el
/// `model.json` (su campo `"weights"`, relativo a él).
pub fn import_model(path: impl AsRef<Path>, weights: Option<Weights>) -> GraphResult<Model> {
    let mut path = path.as_ref().to_path_buf();
    if path.is_dir() {
        path = path.join("model.json");
    }
    let spec = read_graph_spec(&path)?;
    let base_dir = real_parent(&path);
    let tokenizer = spec_tokenizer(&spec, &base_dir)?;
    let weights = match weights {
        Some(weights) => weights,
        None => Weights::Path(safe_path(&base_dir, spec.get("weights"), "weights")?),
    };
    let (reader, opened) = weights.open()?;
    let model = Model::new(spec, reader.clone(), tokenizer, Some(path));
    if let Err(error) = model.check_weights() {
        if opened {
            reader.close();
        }
        return Err(error);
    }
    Ok(model)
}

/// `"dir/nombre"` de `"dir/nombre.json"`, `"dir/nombre.ndjson"` o `"dir/nombre"`.
fn stem(path: &Path) -> String {
    let text = path.to_string_lossy();
    for suffix in [".json", ".ndjson"] {
        if let Some(stem) = text.strip_suffix(suffix) {
            return stem.to_string();
        }
    }
    text.into_owned()
}

fn absolute(path: &Path) -> PathBuf {
    let joined = if path.is_absolute() {
        path.to_path_buf()
    } else {
        std::env::current_dir().unwrap_or_default().join(path)
    };
    // os.path.abspath: normaliza `.` y `..` sin resolver enlaces.
    let mut parts: Vec<std::ffi::OsString> = Vec::new();
    for component in joined.components() {
        match component {
            std::path::Component::ParentDir => {
                parts.pop();
            }
            std::path::Component::Normal(part) => parts.push(part.to_os_string()),
            _ => {}
        }
    }
    let mut out = PathBuf::from("/");
    out.extend(parts);
    out
}

/// Un modelo importado: `spec` (el `model.json`), sus tensores y su tokenizador.
///
/// [`save`](Self::save) lo escribe en el formato de wsbuilder; [`chat`](Self::chat),
/// [`generate`](Self::generate) y sus formas `stream_*` lo ejecutan (las
/// matrices se cargan en el primer uso; las opciones de la primera llamada a
/// [`graph`](Self::graph) eligen cómo).
pub struct Model {
    pub spec: Json,
    weights: Mutex<Arc<dyn TensorStore>>,
    pub tokenizer: Option<Arc<GraphTokenizer>>,
    /// El fichero importado.
    pub source: Option<PathBuf>,
    graph: Mutex<Option<Arc<GraphModel>>>,
}

impl fmt::Display for Model {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "<Model {} {} from {}>",
            self.name().map_or("None".to_string(), py_repr),
            self.architecture().unwrap_or("None"),
            self.source
                .as_ref()
                .map_or("None".to_string(), |p| py_repr(&p.to_string_lossy()))
        )
    }
}

impl fmt::Debug for Model {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{self}")
    }
}

impl Model {
    /// Un modelo de `spec`, sus tensores y su tokenizador.
    pub fn new(
        spec: Json,
        weights: Arc<dyn TensorStore>,
        tokenizer: Option<GraphTokenizer>,
        source: Option<PathBuf>,
    ) -> Model {
        Model {
            spec,
            weights: Mutex::new(weights),
            tokenizer: tokenizer.map(Arc::new),
            source,
            graph: Mutex::new(None),
        }
    }

    /// `name` del `model.json`.
    pub fn name(&self) -> Option<&str> {
        self.spec.get("name").and_then(Json::as_str)
    }

    /// `architecture` del `model.json`.
    pub fn architecture(&self) -> Option<&str> {
        self.spec.get("architecture").and_then(Json::as_str)
    }

    /// Los tensores actuales.
    pub fn weights(&self) -> Arc<dyn TensorStore> {
        self.weights.lock().unwrap_or_else(|e| e.into_inner()).clone()
    }

    fn check_store(&self, store: &dyn TensorStore) -> GraphResult<()> {
        let names: std::collections::HashSet<String> = store.names().into_iter().collect();
        let graph = self.spec.get("graph").cloned().unwrap_or(Json::Null);
        let used = graph_tensors(&graph, Some(4 * names.len() + 64)).map_err(|e| GraphError::Format(e.to_string()))?;
        if let Some(missing) = used.iter().find(|t| !names.contains(*t)) {
            return Err(GraphError::Format(format!(
                "the weights have no tensor {} used by the graph",
                py_repr(missing)
            )));
        }
        Ok(())
    }

    /// Cada tensor que usa el grafo debe estar en los pesos (`GraphFormatError`).
    pub fn check_weights(&self) -> GraphResult<()> {
        self.check_store(self.weights().as_ref())
    }

    /// Cambia los pesos por un NDJSON.
    pub fn import_weights(&self, weights: Weights) -> GraphResult<&Self> {
        let (reader, opened) = weights.open()?;
        if let Err(error) = self.check_store(reader.as_ref()) {
            if opened {
                reader.close();
            }
            return Err(error);
        }
        let old = std::mem::replace(&mut *self.weights.lock().unwrap_or_else(|e| e.into_inner()), reader);
        self.release_graph();
        old.close();
        Ok(self)
    }

    // -- guardar -------------------------------------------------------

    /// Guarda como `<path>.json`, `<path>.ndjson` y `<path>.tokenizer.json`.
    ///
    /// `path` puede acabar en `.json` o `.ndjson`. Los pesos conservan su tipo,
    /// bloques cuantizados incluidos; los ficheros se escriben de forma
    /// atómica. Devuelve la ruta del `.json`, que [`import_model`] (o
    /// [`GraphModel::load`]) vuelve a leer.
    pub fn save(&self, path: impl AsRef<Path>) -> GraphResult<PathBuf> {
        let stem = absolute(Path::new(&stem(path.as_ref())));
        if let Some(parent) = stem.parent() {
            std::fs::create_dir_all(parent).map_err(|e| GraphError::Io(e.to_string()))?;
        }
        let base = stem
            .file_name()
            .map(|n| n.to_string_lossy().into_owned())
            .unwrap_or_default();
        let spec_path = PathBuf::from(format!("{}.json", stem.display()));
        let weights_path = PathBuf::from(format!("{}.ndjson", stem.display()));
        let tokenizer_path = PathBuf::from(format!("{}.tokenizer.json", stem.display()));
        let weights = self.weights();
        if weights
            .file_path()
            .is_some_and(|reading| absolute(&reading) == weights_path)
        {
            return Err(GraphError::Value(format!(
                "{} holds the weights being read; save elsewhere",
                py_repr(&weights_path.to_string_lossy())
            )));
        }
        let mut writer = ModelWriter::new(self.architecture(), self.name());
        for name in weights.names() {
            let info = weights.info(&name)?;
            let store = weights.clone();
            let source = name.clone();
            writer.add_tensor_lazy(
                &name,
                Box::new(move || store.raw(&source).map_err(|e| e.to_string())),
                &info.shape,
                &info.dtype,
            )?;
        }
        writer.write(&weights_path)?;
        let mut spec = self.spec.clone();
        spec.set("weights", format!("{base}.ndjson"));
        if let Some(tokenizer) = &self.tokenizer {
            let mut entry = spec.get("tokenizer").cloned().unwrap_or_else(Json::object);
            entry.set("file", format!("{base}.tokenizer.json"));
            spec.set("tokenizer", entry);
            write_json_hidden(&tokenizer_path, &tokenizer.to_json()?)?;
        }
        write_json_hidden(&spec_path, &spec)?;
        Ok(spec_path)
    }

    // -- ejecutar ------------------------------------------------------

    /// El [`GraphModel`] que ejecuta este modelo (se construye una vez).
    pub fn graph(&self, options: &GraphModelOptions) -> GraphResult<Arc<GraphModel>> {
        let mut slot = self.graph.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(graph) = &*slot {
            return Ok(graph.clone());
        }
        let graph = Arc::new(GraphModel::shared(
            self.spec.clone(),
            self.weights(),
            self.tokenizer.clone(),
            self.source.clone(),
            options,
        )?);
        *slot = Some(graph.clone());
        Ok(graph)
    }

    fn default_graph(&self) -> GraphResult<Arc<GraphModel>> {
        self.graph(&GraphModelOptions::default())
    }

    /// El texto que continúa `prompt`.
    pub fn generate(&self, prompt: &str, options: &GenerateOptions) -> GraphResult<String> {
        self.default_graph()?.generate(prompt, None, options)
    }

    /// Trozos de texto que continúan `prompt`.
    pub fn stream(
        &self,
        prompt: &str,
        options: &GenerateOptions,
    ) -> GraphResult<GraphStream<'static, Arc<GraphModel>>> {
        let graph = self.default_graph()?;
        let ids = graph.encode(prompt)?;
        GraphModel::stream_ids(graph, ids, None, options)
    }

    /// La respuesta a `messages`.
    pub fn chat(&self, messages: &Json, chat: &GraphChatOptions, options: &GenerateOptions) -> GraphResult<String> {
        self.default_graph()?.chat(messages, chat, None, options)
    }

    /// La respuesta a `messages`, trozo a trozo.
    pub fn stream_chat(
        &self,
        messages: &Json,
        chat: &GraphChatOptions,
        options: &GenerateOptions,
    ) -> GraphResult<GraphStream<'static, Arc<GraphModel>>> {
        let graph = self.default_graph()?;
        let ids = graph.encode_chat(messages, chat.enable_thinking, chat.system.as_deref())?;
        GraphModel::stream_ids(graph, ids, None, options)
    }

    fn release_graph(&self) {
        if let Some(graph) = self.graph.lock().unwrap_or_else(|e| e.into_inner()).take() {
            // Un GraphModel compartido no cierra nuestros tensores.
            graph.close();
        }
    }

    /// Libera el grafo y cierra los pesos.
    pub fn close(&self) {
        self.release_graph();
        self.weights().close();
    }
}

/// Escritura atómica de un JSON: el temporal es `.<nombre>.tmp-<hex>` junto al destino.
fn write_json_hidden(path: &Path, data: &Json) -> GraphResult<()> {
    let mut text = data.dump_indent(1);
    text.push('\n');
    let name = path
        .file_name()
        .map(|n| n.to_string_lossy().into_owned())
        .unwrap_or_default();
    let mut bytes = [0u8; 16];
    crate::crypto::random_bytes(&mut bytes);
    let hex: String = bytes.iter().map(|b| format!("{b:02x}")).collect();
    let temporary = path.with_file_name(format!(".{name}.tmp-{hex}"));
    let result = std::fs::write(&temporary, text.as_bytes()).and_then(|()| std::fs::rename(&temporary, path));
    if let Err(error) = result {
        let _ = std::fs::remove_file(&temporary);
        return Err(GraphError::Io(error.to_string()));
    }
    Ok(())
}
