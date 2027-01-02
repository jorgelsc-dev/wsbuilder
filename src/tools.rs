//! Llamadas a herramientas: lo que un modelo de chat pide ejecutar.
//!
//! Las herramientas se describen como en la API de OpenAI,
//! `{"type": "function", "function": {"name", "description", "parameters"}}`, con los
//! parámetros en JSON Schema. El modelo nunca ejecuta nada: devuelve [`ToolCall`], y es
//! el programa quien decide si la atiende y le responde con un mensaje de rol `tool`.
//! Los argumentos los escribe el modelo, así que son datos sin comprobar.
//!
//! [`ToolCallParser`] separa el texto de las llamadas a medida que llega.
//!
//! ```no_run
//! use wsbuilder::ia_lm::GenerateOptions;
//! use wsbuilder::json::Json;
//! use wsbuilder::llm::{LanguageModel, LlmResult};
//! use wsbuilder::obj;
//!
//! fn preguntar(bot: &LanguageModel, herramientas: &[Json], pregunta: &str) -> LlmResult<String> {
//!     let opciones = GenerateOptions::default();
//!     let mut mensajes = vec![obj!("role" => "user", "content" => pregunta)];
//!     let respuesta = bot.chat_tools(&Json::Array(mensajes.clone()), herramientas, &opciones)?;
//!     mensajes.push(respuesta.message());
//!     for llamada in &respuesta.tool_calls {
//!         let resultado = ejecutar(&llamada.name, &llamada.arguments);
//!         mensajes.push(obj!("role" => "tool", "tool_call_id" => llamada.id.as_str(), "content" => resultado));
//!     }
//!     Ok(bot.chat_tools(&Json::Array(mensajes), herramientas, &opciones)?.text)
//! }
//!
//! /// Aquí se decide qué se ejecuta y se comprueban los argumentos.
//! fn ejecutar(nombre: &str, argumentos: &Json) -> String {
//!     match (nombre, argumentos.get("ciudad").and_then(Json::as_str)) {
//!         ("tiempo", Some(ciudad)) => format!("En {ciudad}, sol y 30 grados"),
//!         _ => "herramienta o argumentos desconocidos".to_string(),
//!     }
//! }
//! ```

use crate::json::Json;
use crate::unicode::py_strip;

/// Plantillas de chat cuyos modelos saben llamar a herramientas.
pub const TOOL_TEMPLATES: &[&str] = &["qwen3", "qwen3-coder", "seed-oss"];

pub(crate) const SEED_CALL: &str = "<seed:tool_call>";
pub(crate) const SEED_CALL_END: &str = "</seed:tool_call>";
pub(crate) const SEED_THINK: &str = "<seed:think>";
pub(crate) const SEED_THINK_END: &str = "</seed:think>";
pub(crate) const QWEN_CALL: &str = "<tool_call>";
pub(crate) const QWEN_CALL_END: &str = "</tool_call>";
pub(crate) const QWEN_THINK: &str = "<think>";
pub(crate) const QWEN_THINK_END: &str = "</think>";
/// Cómo le presenta la plantilla de Qwen3 las herramientas; detrás van en JSON, una por línea.
pub(crate) const QWEN_TOOLS: &str = "# Tools\n\nYou may call one or more functions to assist with the user query.\n\n\
     You are provided with function signatures within <tools></tools> XML tags:\n<tools>";
/// Lo que sigue a las herramientas, hasta las marcas de una llamada.
pub(crate) const QWEN_TOOLS_FORMAT: &str = "\n</tools>\n\nFor each function call, return a json object with function \
     name and arguments within ";
/// El ejemplo de llamada, entre sus marcas.
pub(crate) const QWEN_TOOLS_EXAMPLE: &str = "\n{\"name\": <function-name>, \"arguments\": <args-json-object>}\n";
/// El mensaje de sistema de Qwen3-Coder cuando hay herramientas y no se da otro.
pub(crate) const CODER_SYSTEM: &str =
    "You are Qwen, a helpful AI assistant that can interact with a computer to solve tasks.";
/// Lo que sigue a las herramientas de Qwen3-Coder, hasta el ejemplo de llamada.
pub(crate) const CODER_TOOLS_FORMAT: &str =
    "\n\nIf you choose to call a function ONLY reply in the following format with NO suffix:\n\n";
/// El ejemplo de llamada, entre sus marcas.
pub(crate) const CODER_TOOLS_EXAMPLE: &str = "\n<function=example_function_name>\n<parameter=example_parameter_1>\n\
     value_1\n</parameter>\n<parameter=example_parameter_2>\nThis is the value for the second parameter\nthat can \
     span\nmultiple lines\n</parameter>\n</function>\n";
/// Las normas, que nombran las dos marcas en medio.
pub(crate) const CODER_TOOLS_RULES: [&str; 2] = [
    "\n\n<IMPORTANT>\nReminder:\n- Function calls MUST follow the specified format: an inner \
     <function=...></function> block must be nested within ",
    " XML tags\n- Required parameters MUST be specified\n- You may provide optional reasoning for your function call \
     in natural language BEFORE the function call, but NOT after\n- If there is no function call available, answer the \
     question like normal with your current knowledge and do not tell the user about function calls\n</IMPORTANT>",
];
const FUNCTION: &str = "<function=";
const FUNCTION_END: &str = "</function>";
const PARAMETER: &str = "<parameter=";
const PARAMETER_END: &str = "</parameter>";
/// Listas y diccionarios dentro de otros, como mucho, al leer un argumento.
const MAX_LITERAL_DEPTH: usize = 64;

/// Una llamada que pide el modelo.
#[derive(Clone, Debug, PartialEq)]
pub struct ToolCall {
    /// Identifica la llamada en la respuesta (`tool_call_id`).
    pub id: String,
    pub name: String,
    /// Un objeto con los argumentos, del tipo que dice el esquema cuando el texto lo permite.
    pub arguments: Json,
}

impl ToolCall {
    /// Una llamada con un `id` nuevo.
    pub fn new(name: &str, arguments: Json) -> ToolCall {
        let mut bytes = [0u8; 12];
        crate::crypto::random_bytes(&mut bytes);
        ToolCall {
            id: format!("call_{}", crate::crypto::hex(&bytes)),
            name: name.to_string(),
            arguments,
        }
    }

    /// Como en la API de OpenAI: `arguments` es un texto JSON.
    pub fn to_json(&self) -> Json {
        crate::obj!(
            "id" => self.id.as_str(),
            "type" => "function",
            "function" => crate::obj!("name" => self.name.as_str(), "arguments" => self.arguments.dump()),
        )
    }

    /// Lo contrario de [`to_json`](Self::to_json). `None` si no nombra una función. Unos
    /// argumentos que no son JSON se dejan como texto.
    pub fn from_json(call: &Json) -> Option<ToolCall> {
        let function = call.get("function").unwrap_or(call);
        let name = function.get("name")?.as_str().filter(|name| !name.is_empty())?;
        let arguments = match function.get("arguments") {
            None | Some(Json::Null) => Json::object(),
            Some(Json::Str(text)) if text.trim().is_empty() => Json::object(),
            Some(Json::Str(text)) => Json::parse(text).unwrap_or_else(|_| text.as_str().into()),
            Some(other) => other.clone(),
        };
        let mut out = ToolCall::new(name, arguments);
        if let Some(id) = call.get("id").and_then(Json::as_str).filter(|id| !id.is_empty()) {
            out.id = id.to_string();
        }
        Some(out)
    }
}

/// Un trozo de una respuesta que puede llamar a herramientas.
#[derive(Clone, Debug, PartialEq)]
pub enum ChatPiece {
    Text(String),
    ToolCall(ToolCall),
}

/// Comprueba que `tools` son funciones con un nombre que se puede escribir en un prompt.
pub fn check_tools(tools: &[Json]) -> Result<(), String> {
    for tool in tools {
        let name = tool
            .get("function")
            .and_then(|f| f.get("name"))
            .and_then(Json::as_str)
            .unwrap_or("");
        if tool.get("type").and_then(Json::as_str) != Some("function") || name.is_empty() {
            return Err("each tool must be {\"type\": \"function\", \"function\": {\"name\", ...}}".into());
        }
        if !name
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || matches!(c, '_' | '-' | '.'))
        {
            return Err(format!(
                "the tool name {} may only have letters, digits, '_', '-' and '.'",
                Json::from(name).py_repr()
            ));
        }
    }
    Ok(())
}

fn properties<'a>(function: &'a Json, key: &str) -> &'a [(String, Json)] {
    match function.get(key).and_then(|schema| schema.get("properties")) {
        Some(Json::Object(fields)) => fields,
        _ => &[],
    }
}

/// Las herramientas como funciones de Python, que es como las conoce Seed-OSS. Los
/// espacios y los saltos de línea son los de su plantilla.
pub(crate) fn seed_tools(tools: &[Json]) -> String {
    let kind = |spec: &Json| match spec.get("type").and_then(Json::as_str) {
        Some("string") => "str",
        Some("number" | "integer") => "int",
        Some("boolean") => "bool",
        Some("array") => "list",
        _ => "Any",
    };
    let words = |spec: &Json| spec.get("description").and_then(Json::as_str).unwrap_or("").to_string();
    let mut out = String::new();
    for function in tools.iter().filter_map(|tool| tool.get("function")) {
        let (args, returns) = (properties(function, "parameters"), properties(function, "returns"));
        let required = function.get("parameters").and_then(|p| p.get("required"));
        let required = |name: &str| {
            let names = required.and_then(Json::as_array);
            names.is_some_and(|names| names.iter().any(|n| n.as_str() == Some(name)))
        };
        let name = function.get("name").and_then(Json::as_str).unwrap_or("");
        let signature: Vec<String> = args.iter().map(|(n, spec)| format!("{n}: {}", kind(spec))).collect();
        out += &format!(
            "\n\nFunction:\ndef {name}({}):\n    \"\"\"\n    {}\n\n",
            signature.join(","),
            words(function).trim()
        );
        if !args.is_empty() {
            out += "    Args:";
        }
        for (n, spec) in args {
            let need = if required(n) { "必填" } else { "选填" };
            out += &format!("\n    - {n} ({}) [{need}]: {}", kind(spec), words(spec));
        }
        out.push('\n');
        if !returns.is_empty() {
            out += "    Returns:";
        }
        for (n, spec) in returns {
            out += &format!("\n    - {n} ({}): {}", kind(spec), words(spec));
        }
        out += "\n    \"\"\"";
    }
    out
}

/// Un valor como lo escribe la plantilla de Qwen3-Coder: en JSON las listas y los objetos, y lo
/// demás como en Python.
fn coder_value(value: &Json) -> String {
    match value {
        Json::Str(text) => text.clone(),
        Json::Array(_) | Json::Object(_) => value.py_dumps(false),
        other => other.py_repr(),
    }
}

/// Las herramientas en las etiquetas que conoce Qwen3-Coder, con sus espacios.
pub(crate) fn coder_tools(tools: &[Json]) -> String {
    // Cada campo que no esté en `known`, en una etiqueta con su nombre.
    fn others(spec: &Json, known: &[&str], out: &mut String) {
        let Json::Object(fields) = spec else { return };
        for (key, value) in fields.iter().filter(|(key, _)| !known.contains(&key.as_str())) {
            *out += &format!("\n<{key}>{}</{key}>", coder_value(value));
        }
    }
    fn description(spec: &Json, out: &mut String) {
        if let Some(words) = spec.get("description") {
            let words = coder_value(words);
            *out += &format!("\n<description>{}</description>", py_strip(&words));
        }
    }
    let mut out = "<tools>".to_string();
    for function in tools.iter().filter_map(|tool| tool.get("function")) {
        let name = function.get("name").and_then(Json::as_str).unwrap_or("");
        out += &format!("\n<function>\n<name>{name}</name>");
        description(function, &mut out);
        out += "\n<parameters>";
        for (name, spec) in properties(function, "parameters") {
            out += &format!("\n<parameter>\n<name>{name}</name>");
            if let Some(kind) = spec.get("type") {
                out += &format!(
                    "\n<type>{}</type>",
                    kind.as_str().map_or_else(|| kind.py_repr(), String::from)
                );
            }
            description(spec, &mut out);
            others(spec, &["name", "type", "description"], &mut out);
            out += "\n</parameter>";
        }
        if let Some(parameters) = function.get("parameters") {
            others(parameters, &["type", "properties"], &mut out);
        }
        out += "\n</parameters>";
        others(function, &["type", "name", "description", "parameters"], &mut out);
        out += "\n</function>";
    }
    out + "\n</tools>"
}

/// Una llamada del historial, con sus argumentos en un objeto.
fn past_call(call: &Json) -> Result<ToolCall, String> {
    let call = ToolCall::from_json(call).ok_or("each tool call needs the name of its function")?;
    match call.arguments {
        Json::Object(_) => Ok(call),
        _ => Err(format!(
            "the arguments of the tool call {} must be a JSON object",
            Json::from(call.name.as_str()).py_repr()
        )),
    }
}

/// Lo que va entre [`QWEN_CALL`] y [`QWEN_CALL_END`] al repetir una llamada del historial.
pub(crate) fn qwen_call(call: &Json) -> Result<String, String> {
    let call = past_call(call)?;
    let arguments = call.arguments.py_dumps(false);
    Ok(format!(
        "\n{{\"name\": \"{}\", \"arguments\": {arguments}}}\n",
        call.name
    ))
}

/// Una llamada del historial en etiquetas, con cada argumento como lo escribe `value`.
fn tagged_call(call: &Json, value: impl Fn(&Json) -> String) -> Result<String, String> {
    let call = past_call(call)?;
    let mut out = format!("\n{FUNCTION}{}>\n", call.name);
    if let Json::Object(arguments) = &call.arguments {
        for (name, argument) in arguments {
            out += &format!("{PARAMETER}{name}>{}{PARAMETER_END}\n", value(argument));
        }
    }
    Ok(out + FUNCTION_END + "\n")
}

/// Lo que va entre [`SEED_CALL`] y [`SEED_CALL_END`] al repetir una llamada del historial.
pub(crate) fn seed_call(call: &Json) -> Result<String, String> {
    tagged_call(call, |value| {
        value.as_str().map_or_else(|| value.py_repr(), String::from)
    })
}

/// Como [`qwen_call`], para Qwen3-Coder: cada argumento va en sus propias líneas.
pub(crate) fn coder_call(call: &Json) -> Result<String, String> {
    tagged_call(call, |value| format!("\n{}\n", coder_value(value)))
}

/// Cómo marca un modelo sus llamadas y su razonamiento.
struct Marks {
    call: &'static str,
    call_end: &'static str,
    /// Ninguna si no razona.
    think: Option<[&'static str; 2]>,
    syntax: Syntax,
}

/// Cómo escribe un modelo una llamada.
#[derive(Clone, Copy, PartialEq)]
enum Syntax {
    Json,
    Tags,
    /// Etiquetas, con un salto de línea a cada lado de los argumentos que no es suyo. A estos
    /// modelos (Qwen3-Coder) se les olvida a veces la primera marca si antes escriben algo, y
    /// otras la dejan suelta al final.
    TagLines,
}

const SEED_MARKS: Marks = Marks {
    call: SEED_CALL,
    call_end: SEED_CALL_END,
    think: Some([SEED_THINK, SEED_THINK_END]),
    syntax: Syntax::Tags,
};
const QWEN_MARKS: Marks = Marks {
    call: QWEN_CALL,
    call_end: QWEN_CALL_END,
    think: Some([QWEN_THINK, QWEN_THINK_END]),
    syntax: Syntax::Json,
};
const CODER_MARKS: Marks = Marks {
    call: QWEN_CALL,
    call_end: QWEN_CALL_END,
    think: None,
    syntax: Syntax::TagLines,
};

#[derive(Clone, Copy, PartialEq)]
enum State {
    Text,
    Think,
    Call,
}

/// Separa el texto de un modelo de sus llamadas, trozo a trozo.
///
/// El texto sale en cuanto se sabe que no empieza una llamada, y cada llamada, cuando
/// termina. Las que aparecen dentro del razonamiento no cuentan, y una mal escrita o a
/// medias se queda como texto.
pub struct ToolCallParser {
    marks: &'static Marks,
    tools: Vec<Json>,
    buffer: String,
    /// Bytes de `buffer` en los que ya se buscó el final de la llamada.
    scanned: usize,
    state: State,
    calls: usize,
    /// Cómo empieza una llamada a la que le falta la primera marca, por cada herramienta.
    bare: Vec<String>,
    /// Si `buffer` empieza donde empieza una línea.
    line: bool,
}

impl ToolCallParser {
    /// Para un modelo con la plantilla de chat `template`; `None` si no llama a herramientas.
    pub fn new(template: &str, tools: &[Json]) -> Option<ToolCallParser> {
        let marks = match template {
            "qwen3" => &QWEN_MARKS,
            "qwen3-coder" => &CODER_MARKS,
            "seed-oss" => &SEED_MARKS,
            _ => return None,
        };
        let names = tools
            .iter()
            .filter_map(|tool| tool.get("function")?.get("name")?.as_str())
            .filter(|_| marks.syntax == Syntax::TagLines);
        Some(ToolCallParser {
            bare: names.map(|name| format!("{FUNCTION}{name}>")).collect(),
            line: true,
            marks,
            tools: tools.to_vec(),
            buffer: String::new(),
            scanned: 0,
            state: State::Text,
            calls: 0,
        })
    }

    /// Cuántas llamadas han salido.
    pub fn calls(&self) -> usize {
        self.calls
    }

    /// Lo que ya se sabe tras añadir `text`.
    pub fn push(&mut self, text: &str) -> Vec<ChatPiece> {
        self.buffer.push_str(text);
        self.advance(false)
    }

    /// Lo que quedaba pendiente al terminar el modelo.
    pub fn finish(&mut self) -> Vec<ChatPiece> {
        self.advance(true)
    }

    /// Saca los primeros `end` bytes y emite de ellos los `shown` primeros.
    fn emit(&mut self, shown: usize, end: usize, out: &mut Vec<ChatPiece>) {
        if shown > 0 {
            match out.last_mut() {
                Some(ChatPiece::Text(text)) => text.push_str(&self.buffer[..shown]),
                _ => out.push(ChatPiece::Text(self.buffer[..shown].to_string())),
            }
        }
        if end > 0 {
            self.line = shown == 0 || self.buffer[..shown].ends_with('\n');
        }
        self.buffer.drain(..end);
        self.scanned = 0;
    }

    /// Cierra la llamada escrita en `start..at` y saca los primeros `end` bytes.
    fn close(&mut self, start: usize, at: usize, end: usize, out: &mut Vec<ChatPiece>) {
        match self.block(&self.buffer[start..at]) {
            Some(calls) => {
                self.calls += calls.len();
                out.extend(calls.into_iter().map(ChatPiece::ToolCall));
                self.emit(0, end, out);
            }
            None => self.emit(end, end, out),
        }
    }

    /// Dónde empieza la primera llamada.
    fn opening(&self) -> Option<usize> {
        let starts_line = |at: &usize| {
            let before = self.buffer[..*at].trim_end_matches([' ', '\t']);
            before.ends_with('\n') || (before.is_empty() && self.line)
        };
        let bare = self.bare.iter().filter_map(|mark| {
            self.buffer
                .match_indices(mark.as_str())
                .map(|(at, _)| at)
                .find(starts_line)
        });
        bare.chain(self.buffer.find(self.marks.call)).min()
    }

    fn advance(&mut self, last: bool) -> Vec<ChatPiece> {
        let marks = self.marks;
        let [think_mark, think_end] = marks.think.unwrap_or_default();
        let mut out = Vec::new();
        loop {
            let size = self.buffer.len();
            match self.state {
                State::Text => {
                    let (call, think) = (self.opening(), marks.think.and_then(|[mark, _]| self.buffer.find(mark)));
                    match (call, think) {
                        (Some(at), think) if think.map_or(true, |think| at < think) => {
                            let text = self.buffer[..at].trim_end().len();
                            self.emit(text, text, &mut out);
                            self.state = State::Call;
                        }
                        (_, Some(at)) => {
                            let end = at + think_mark.len();
                            self.emit(end, end, &mut out);
                            self.state = State::Think;
                        }
                        _ => {
                            // Los espacios de antes de una llamada no son del texto: esperan.
                            let known = size
                                - self
                                    .bare
                                    .iter()
                                    .map(String::as_str)
                                    .chain([marks.call, think_mark])
                                    .map(|mark| held(&self.buffer, mark))
                                    .max()
                                    .unwrap_or(0);
                            let text = match last {
                                true if self.calls == 0 => size,
                                true => self.buffer.trim_end().len(),
                                false => self.buffer[..known].trim_end().len(),
                            };
                            self.emit(text, if last { size } else { text }, &mut out);
                            return out;
                        }
                    }
                }
                State::Think => match self.buffer.find(think_end) {
                    Some(at) => {
                        let end = at + think_end.len();
                        self.emit(end, end, &mut out);
                        self.state = State::Text;
                    }
                    None => {
                        let end = if last {
                            size
                        } else {
                            size - held(&self.buffer, think_end)
                        };
                        self.emit(end, end, &mut out);
                        return out;
                    }
                },
                State::Call => {
                    // El búfer empieza por los espacios de antes de la llamada.
                    let call = self.buffer.trim_start();
                    let mark = if call.starts_with(marks.call) {
                        marks.call.len()
                    } else {
                        0
                    };
                    let start = size - call.len() + mark;
                    self.scanned = self.scanned.max(start);
                    let Some(at) = self.buffer[self.scanned..].find(marks.call_end) else {
                        let alone = self.line || self.buffer[..start - mark].contains('\n');
                        if last && marks.syntax == Syntax::TagLines && alone && self.buffer[start..].trim().is_empty() {
                            // Qwen3-Coder deja a veces la marca sola al final de su respuesta.
                            self.emit(0, size, &mut out);
                        } else if last {
                            // Acabada, aunque falte la última marca.
                            self.close(start, size, size, &mut out);
                        } else {
                            self.scanned = size - held(&self.buffer, marks.call_end);
                        }
                        return out;
                    };
                    let (at, end) = (self.scanned + at, self.scanned + at + marks.call_end.len());
                    if !self.complete(&self.buffer[start..at]) {
                        // La marca es parte de un argumento.
                        self.scanned = end;
                        continue;
                    }
                    self.close(start, at, end, &mut out);
                    self.state = State::Text;
                }
            }
        }
    }

    /// Los parámetros de la función `name`.
    fn specs(&self, name: &str) -> &[(String, Json)] {
        let mut functions = self.tools.iter().filter_map(|tool| tool.get("function"));
        let function = functions.find(|f| f.get("name").and_then(Json::as_str) == Some(name));
        function.map_or(&[], |function| properties(function, "parameters"))
    }

    /// Si una llamada puede acabar detrás de `text`.
    fn complete(&self, text: &str) -> bool {
        if self.marks.syntax != Syntax::Json {
            return text.trim_end().ends_with(FUNCTION_END);
        }
        let (mut quoted, mut escaped) = (false, false);
        for byte in text.bytes() {
            match byte {
                _ if escaped => escaped = false,
                b'\\' => escaped = quoted,
                b'"' => quoted = !quoted,
                _ => {}
            }
        }
        !quoted
    }

    /// Las funciones de un bloque; `None` si no está bien escrito.
    fn block(&self, text: &str) -> Option<Vec<ToolCall>> {
        if self.marks.syntax == Syntax::Json {
            let mut call = ToolCall::from_json(&Json::parse(text.trim()).ok()?)?;
            let specs = self.specs(&call.name);
            let Json::Object(arguments) = &mut call.arguments else {
                return None;
            };
            for (name, value) in arguments {
                // Los modelos pequeños ponen entre comillas lo que no es texto.
                let spec = specs.iter().find(|(key, _)| key == name).map(|(_, spec)| spec);
                let quoted = spec.is_some_and(|spec| !kinds(spec).is_empty() && !kinds(spec).contains(&"string"));
                if let (Json::Str(text), true) = (&*value, quoted) {
                    *value = typed(text, spec);
                }
            }
            return Some(vec![call]);
        }
        let mut rest = text.trim();
        let mut calls = Vec::new();
        while !rest.is_empty() {
            let (name, after) = rest.strip_prefix(FUNCTION)?.split_once('>')?;
            let name = name.trim();
            let specs = self.specs(name);
            let mut arguments = Json::object();
            rest = after.trim_start();
            while let Some(after) = rest.strip_prefix(PARAMETER) {
                let (key, after) = after.split_once('>')?;
                let (mut value, after) = argument(after)?;
                if self.marks.syntax == Syntax::TagLines {
                    value = value.strip_prefix('\n').unwrap_or(value);
                    value = value.strip_suffix('\n').unwrap_or(value);
                }
                let spec = specs.iter().find(|(name, _)| name == key.trim());
                arguments.set(key.trim(), typed(value, spec.map(|(_, spec)| spec)));
                rest = after;
            }
            rest = rest.strip_prefix(FUNCTION_END)?.trim_start();
            if name.is_empty() {
                return None;
            }
            calls.push(ToolCall::new(name, arguments));
        }
        (!calls.is_empty()).then_some(calls)
    }
}

/// Bytes del final de `text` que pueden ser el principio de `mark`, que es ASCII.
fn held(text: &str, mark: &str) -> usize {
    let bytes = text.as_bytes();
    (1..mark.len())
        .rev()
        .find(|&n| bytes.ends_with(&mark.as_bytes()[..n]))
        .unwrap_or(0)
}

/// Un argumento y lo que lo sigue. Acaba en la marca detrás de la cual sigue la llamada:
/// el propio argumento puede llevar otras.
fn argument(text: &str) -> Option<(&str, &str)> {
    text.match_indices(PARAMETER_END).find_map(|(at, mark)| {
        let after = text[at + mark.len()..].trim_start();
        (after.starts_with(PARAMETER) || after.starts_with(FUNCTION_END)).then(|| (&text[..at], after))
    })
}

/// Los tipos que admite un esquema; ninguno si no lo dice.
fn kinds(spec: &Json) -> Vec<&str> {
    const KNOWN: [&str; 7] = ["string", "integer", "number", "boolean", "array", "object", "null"];
    let options = ["anyOf", "oneOf"].iter().filter_map(|key| spec.get(key)?.as_array());
    let names = options.flatten().chain([spec]).filter_map(|spec| spec.get("type"));
    let names = names.flat_map(|kind| kind.as_array().map_or(std::slice::from_ref(kind), |v| v));
    names
        .filter_map(Json::as_str)
        .filter(|kind| KNOWN.contains(kind))
        .collect()
}

/// El valor de un argumento según su esquema. Lo que no encaja se deja como texto.
fn typed(text: &str, spec: Option<&Json>) -> Json {
    let Some(spec) = spec else { return text.into() };
    let kinds = kinds(spec);
    let is = |kind: &str| kinds.is_empty() || kinds.contains(&kind);
    let value = Json::parse(text.trim()).ok().or_else(|| python_literal(text));
    match value {
        Some(Json::Null) if is("null") || !is("string") => Json::Null,
        _ if kinds.contains(&"string") => text.into(),
        Some(Json::Bool(v)) if is("boolean") => v.into(),
        Some(Json::Int(v)) if is("integer") || is("number") => v.into(),
        Some(Json::Float(v)) if is("number") => v.into(),
        Some(Json::Float(v)) if is("integer") && v.fract() == 0.0 && v.abs() < 9e15 => (v as i64).into(),
        Some(v @ Json::Array(_)) if is("array") => v,
        Some(v @ Json::Object(_)) if is("object") => v,
        _ => text.into(),
    }
}

/// Un valor escrito como en Python (`True`, `['a', 1]`, `{'k': None}`), que es como la
/// plantilla de Seed-OSS le enseña los argumentos.
fn python_literal(text: &str) -> Option<Json> {
    let mut rest = text.trim();
    let value = python_value(&mut rest, 0)?;
    rest.trim().is_empty().then_some(value)
}

fn python_value(rest: &mut &str, depth: usize) -> Option<Json> {
    *rest = rest.trim_start();
    let first = rest.chars().next().filter(|_| depth <= MAX_LITERAL_DEPTH)?;
    let close = match first {
        '[' => ']',
        '(' => ')',
        '{' => '}',
        '\'' | '"' => return python_string(rest, first).map(Json::Str),
        _ => {
            let end = rest.find(|c: char| !(c.is_ascii_alphanumeric() || "+-._".contains(c)));
            let (word, after) = rest.split_at(end.unwrap_or(rest.len()));
            *rest = after;
            return match word {
                "True" => Some(true.into()),
                "False" => Some(false.into()),
                "None" => Some(Json::Null),
                number => Json::parse(number)
                    .ok()
                    .filter(|v| matches!(v, Json::Int(_) | Json::Float(_))),
            };
        }
    };
    let (mut items, mut fields) = (Vec::new(), Json::object());
    *rest = &rest[1..];
    loop {
        *rest = rest.trim_start();
        if let Some(after) = rest.strip_prefix(close) {
            *rest = after;
            return Some(if first == '{' { fields } else { Json::Array(items) });
        }
        let value = python_value(rest, depth + 1)?;
        *rest = rest.trim_start();
        if first == '{' {
            *rest = rest.strip_prefix(':')?;
            fields.set(value.as_str()?, python_value(rest, depth + 1)?);
            *rest = rest.trim_start();
        } else {
            items.push(value);
        }
        match rest.strip_prefix(',') {
            Some(after) => *rest = after,
            None if rest.starts_with(close) => {}
            None => return None,
        }
    }
}

fn python_string(rest: &mut &str, quote: char) -> Option<String> {
    let mut out = String::new();
    let mut chars = rest[1..].char_indices();
    while let Some((at, c)) = chars.next() {
        if c == quote {
            *rest = &rest[1 + at + c.len_utf8()..];
            return Some(out);
        }
        if c != '\\' {
            out.push(c);
            continue;
        }
        let digits = match chars.next()?.1 {
            'n' => {
                out.push('\n');
                continue;
            }
            't' => {
                out.push('\t');
                continue;
            }
            'r' => {
                out.push('\r');
                continue;
            }
            'x' => 2,
            'u' => 4,
            'U' => 8,
            c @ ('\\' | '\'' | '"') => {
                out.push(c);
                continue;
            }
            other => {
                out.extend(['\\', other]);
                continue;
            }
        };
        let mut code = 0;
        for _ in 0..digits {
            code = code * 16 + chars.next()?.1.to_digit(16)?;
        }
        out.push(char::from_u32(code)?);
    }
    None
}
