//! Logs del framework: fichero NDJSON y consola de respaldo.
//!
//! Sin `enable_logs()` los mensajes van a
//! stderr; con el, cada registro es una linea JSON en el fichero y los de
//! nivel `console_level` o superior tambien salen por stderr.

use std::fs::{self, OpenOptions};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::Mutex;

use crate::json::Json;
use crate::obj;
use crate::timeutil::now_unix;

pub const DEFAULT_LOG_PATH: &str = "logs/wsbuilder.ndjson";

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum Level {
    Debug = 10,
    Info = 20,
    Warning = 30,
    Error = 40,
}

impl Level {
    pub fn as_str(&self) -> &'static str {
        match self {
            Level::Debug => "debug",
            Level::Info => "info",
            Level::Warning => "warning",
            Level::Error => "error",
        }
    }

    pub fn parse(text: &str) -> Option<Level> {
        match text.to_ascii_lowercase().as_str() {
            "debug" => Some(Level::Debug),
            "info" => Some(Level::Info),
            "warning" => Some(Level::Warning),
            "error" => Some(Level::Error),
            _ => None,
        }
    }
}

static CONSOLE_LOCK: Mutex<()> = Mutex::new(());

/// Registro: `ts`, `level`, `event`, `message`.
pub fn build_record(level: Level, event: &str, message: &str, fields: Option<Json>) -> Json {
    let mut record = obj! {
        "ts" => now_unix(),
        "level" => level.as_str(),
        "event" => event,
        "message" => message,
    };
    if let Some(Json::Object(extra)) = fields {
        for (k, v) in extra {
            record.set(&k, v);
        }
    }
    record
}

fn console_write(record: &Json, threshold: Level) {
    let level = record
        .get("level")
        .and_then(Json::as_str)
        .and_then(Level::parse)
        .unwrap_or(Level::Info);
    if level < threshold {
        return;
    }
    let event = record.get("event").and_then(Json::as_str).unwrap_or("");
    let message = record.get("message").and_then(Json::as_str).unwrap_or("");
    let _guard = CONSOLE_LOCK.lock();
    let mut err = std::io::stderr().lock();
    let _ = writeln!(err, "[{event}] {message}");
}

/// Destino de los logs de una app.
pub struct Logger {
    path: Option<PathBuf>,
    console_level: Option<Level>,
    file_lock: Mutex<()>,
    /// Nivel minimo cuando no hay fichero.
    pub console_threshold: Level,
}

impl Default for Logger {
    fn default() -> Self {
        Logger::console(Level::Info)
    }
}

impl Logger {
    /// Solo consola (stderr).
    pub fn console(level: Level) -> Logger {
        Logger {
            path: None,
            console_level: None,
            file_lock: Mutex::new(()),
            console_threshold: level,
        }
    }

    /// Fichero NDJSON; los registros de `console_level` o mas tambien a stderr.
    pub fn ndjson(path: impl AsRef<Path>, console_level: Option<Level>) -> Logger {
        Logger {
            path: Some(path.as_ref().to_path_buf()),
            console_level,
            file_lock: Mutex::new(()),
            console_threshold: Level::Info,
        }
    }

    pub fn path(&self) -> Option<&Path> {
        self.path.as_deref()
    }

    /// Anade una linea JSON al fichero (creando la carpeta si falta).
    pub fn append(&self, record: &Json) -> std::io::Result<()> {
        let Some(path) = &self.path else { return Ok(()) };
        let _guard = self.file_lock.lock().unwrap_or_else(|p| p.into_inner());
        if let Some(parent) = path.parent() {
            if !parent.as_os_str().is_empty() {
                fs::create_dir_all(parent)?;
            }
        }
        let mut f = OpenOptions::new().create(true).append(true).open(path)?;
        let mut line = record.dump();
        line.push('\n');
        f.write_all(line.as_bytes())
    }

    pub fn log(&self, level: Level, event: &str, message: &str, fields: Option<Json>) -> Json {
        let record = build_record(level, event, message, fields);
        match &self.path {
            Some(_) => {
                if let Err(e) = self.append(&record) {
                    console_write(
                        &build_record(Level::Error, "logs", &format!("write failed: {e}"), None),
                        Level::Debug,
                    );
                }
                if let Some(threshold) = self.console_level {
                    console_write(&record, threshold);
                }
            }
            None => console_write(&record, self.console_threshold),
        }
        record
    }

    pub fn debug(&self, event: &str, message: &str) {
        self.log(Level::Debug, event, message, None);
    }
    pub fn info(&self, event: &str, message: &str) {
        self.log(Level::Info, event, message, None);
    }
    pub fn warning(&self, event: &str, message: &str) {
        self.log(Level::Warning, event, message, None);
    }
    pub fn error(&self, event: &str, message: &str) {
        self.log(Level::Error, event, message, None);
    }

    pub fn describe(&self) -> Json {
        obj! {
            "path" => self.path.as_ref().map(|p| p.display().to_string()),
            "console_level" => self.console_level.map(|l| l.as_str()),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn writes_ndjson_lines() {
        let dir = std::env::temp_dir().join(format!("wsb-logs-{}", crate::crypto::uuid4()));
        let path = dir.join("app.ndjson");
        let log = Logger::ndjson(&path, None);
        log.info("http", "hola");
        log.log(Level::Error, "db", "fallo", Some(obj! { "code" => 7 }));
        let text = std::fs::read_to_string(&path).unwrap();
        let lines: Vec<Json> = text.lines().map(|l| Json::parse(l).unwrap()).collect();
        assert_eq!(lines.len(), 2);
        assert_eq!(lines[1].get("code").and_then(Json::as_i64), Some(7));
        let _ = std::fs::remove_dir_all(dir);
    }
}
