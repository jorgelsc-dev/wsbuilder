//! Enlace minimo con la `libsqlite3` del sistema, cargada con `dlopen`.
//!
//! Envuelve la biblioteca C de SQLite sin enlazarla al compilar: la biblioteca se
//! busca la primera vez que se abre una base (`libsqlite3.so.0`, o la ruta de
//! `WSBUILDER_SQLITE_LIB`), asi que el binario compila y arranca aunque el
//! sistema no la tenga; solo el ORM devuelve un error.
//!
//! [`Connection`] no es `Sync`: el ORM ([`crate::orm`]) la protege con un
//! cerrojo reentrante.

use std::collections::HashMap;
use std::ffi::{c_char, c_int, c_void, CStr, CString};
use std::fmt;
use std::sync::{Arc, OnceLock};
use std::time::Instant;

use crate::json::Json;

const SQLITE_OK: c_int = 0;
const SQLITE_INTERRUPT: c_int = 9;
const SQLITE_ROW: c_int = 100;
const SQLITE_DONE: c_int = 101;
const SQLITE_OPEN_READONLY: c_int = 0x0000_0001;
const SQLITE_OPEN_READWRITE: c_int = 0x0000_0002;
const SQLITE_OPEN_CREATE: c_int = 0x0000_0004;
const SQLITE_OPEN_URI: c_int = 0x0000_0040;
const SQLITE_OPEN_NOMUTEX: c_int = 0x0000_8000;
const SQLITE_OPEN_SHAREDCACHE: c_int = 0x0002_0000;
/// `SQLITE_TRANSIENT`: SQLite copia el buffer antes de volver.
const SQLITE_TRANSIENT: isize = -1;

/// Sentencias preparadas que guarda cada conexion.
const STATEMENT_CACHE: usize = 128;

// ------------------------------------------------------------- errores

/// Familia del error (la jerarquia de la DB-API: `IntegrityError`...).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ErrorKind {
    /// Restriccion violada (UNIQUE, NOT NULL, CHECK, FOREIGN KEY).
    Integrity,
    /// Error de ejecucion: tabla inexistente, base bloqueada, disco...
    Operational,
    /// Uso incorrecto: base cerrada, parametros que no cuadran.
    Programming,
    /// SQL o valores rechazados por la validacion del ORM.
    Value,
    /// `get()` sin filas o con varias.
    Lookup,
    /// La biblioteca no esta disponible.
    Unavailable,
}

/// Error de SQLite o del ORM.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DbError {
    pub kind: ErrorKind,
    /// Codigo extendido de SQLite (0 si el error es del ORM).
    pub code: i32,
    pub message: String,
}

impl DbError {
    pub fn new(kind: ErrorKind, message: impl Into<String>) -> DbError {
        DbError {
            kind,
            code: 0,
            message: message.into(),
        }
    }

    pub fn programming(message: impl Into<String>) -> DbError {
        DbError::new(ErrorKind::Programming, message)
    }

    pub fn value(message: impl Into<String>) -> DbError {
        DbError::new(ErrorKind::Value, message)
    }

    /// `true` si la consulta se corto por [`Connection::set_deadline`].
    pub fn is_interrupted(&self) -> bool {
        self.code & 0xff == SQLITE_INTERRUPT
    }

    pub fn is_integrity(&self) -> bool {
        self.kind == ErrorKind::Integrity
    }
}

impl fmt::Display for DbError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.message)
    }
}

impl std::error::Error for DbError {}

pub type DbResult<T> = Result<T, DbError>;

// --------------------------------------------------------------- valores

/// Un valor de SQLite.
#[derive(Debug, Clone, PartialEq, Default)]
pub enum Value {
    #[default]
    Null,
    Integer(i64),
    Real(f64),
    Text(String),
    Blob(Vec<u8>),
}

impl Value {
    pub fn is_null(&self) -> bool {
        matches!(self, Value::Null)
    }

    pub fn as_i64(&self) -> Option<i64> {
        match self {
            Value::Integer(i) => Some(*i),
            Value::Real(f) if f.fract() == 0.0 => Some(*f as i64),
            _ => None,
        }
    }

    pub fn as_f64(&self) -> Option<f64> {
        match self {
            Value::Integer(i) => Some(*i as f64),
            Value::Real(f) => Some(*f),
            _ => None,
        }
    }

    pub fn as_str(&self) -> Option<&str> {
        match self {
            Value::Text(s) => Some(s),
            _ => None,
        }
    }

    pub fn as_bytes(&self) -> Option<&[u8]> {
        match self {
            Value::Blob(b) => Some(b),
            Value::Text(s) => Some(s.as_bytes()),
            _ => None,
        }
    }

    /// JSON: los BLOB salen como base64.
    pub fn to_json(&self) -> Json {
        match self {
            Value::Null => Json::Null,
            Value::Integer(i) => Json::Int(*i),
            Value::Real(f) => Json::Float(*f),
            Value::Text(s) => Json::Str(s.clone()),
            Value::Blob(b) => Json::Str(crate::crypto::base64_encode(b)),
        }
    }
}

impl From<i64> for Value {
    fn from(v: i64) -> Value {
        Value::Integer(v)
    }
}
impl From<i32> for Value {
    fn from(v: i32) -> Value {
        Value::Integer(v.into())
    }
}
impl From<u32> for Value {
    fn from(v: u32) -> Value {
        Value::Integer(v.into())
    }
}
impl From<usize> for Value {
    fn from(v: usize) -> Value {
        Value::Integer(v as i64)
    }
}
impl From<f64> for Value {
    fn from(v: f64) -> Value {
        Value::Real(v)
    }
}
impl From<bool> for Value {
    fn from(v: bool) -> Value {
        Value::Integer(v.into())
    }
}
impl From<&str> for Value {
    fn from(v: &str) -> Value {
        Value::Text(v.to_string())
    }
}
impl From<String> for Value {
    fn from(v: String) -> Value {
        Value::Text(v)
    }
}
impl From<&String> for Value {
    fn from(v: &String) -> Value {
        Value::Text(v.clone())
    }
}
impl From<Vec<u8>> for Value {
    fn from(v: Vec<u8>) -> Value {
        Value::Blob(v)
    }
}
impl From<&[u8]> for Value {
    fn from(v: &[u8]) -> Value {
        Value::Blob(v.to_vec())
    }
}
impl<T: Into<Value>> From<Option<T>> for Value {
    fn from(v: Option<T>) -> Value {
        v.map_or(Value::Null, Into::into)
    }
}

/// Parametros posicionales: `params![1, "ada"]`.
#[macro_export]
macro_rules! params {
    () => { ::std::vec::Vec::<$crate::sqlite::Value>::new() };
    ($($v:expr),+ $(,)?) => { ::std::vec::Vec::from([$($crate::sqlite::Value::from($v)),+]) };
}

/// Una fila: valores por posicion o por nombre de columna.
#[derive(Debug, Clone, PartialEq)]
pub struct Row {
    columns: Arc<[String]>,
    values: Vec<Value>,
}

impl Row {
    pub fn new(columns: Arc<[String]>, values: Vec<Value>) -> Row {
        Row { columns, values }
    }

    pub fn columns(&self) -> &[String] {
        &self.columns
    }

    pub fn values(&self) -> &[Value] {
        &self.values
    }

    pub fn len(&self) -> usize {
        self.values.len()
    }

    pub fn is_empty(&self) -> bool {
        self.values.is_empty()
    }

    pub fn has(&self, name: &str) -> bool {
        self.columns.iter().any(|c| c == name)
    }

    /// Valor de la columna `name` (la primera si se repite).
    pub fn get(&self, name: &str) -> Option<&Value> {
        let i = self.columns.iter().position(|c| c == name)?;
        self.values.get(i)
    }

    pub fn at(&self, index: usize) -> Option<&Value> {
        self.values.get(index)
    }

    pub fn into_values(self) -> Vec<Value> {
        self.values
    }

    pub fn to_json(&self) -> Json {
        Json::Object(
            self.columns
                .iter()
                .zip(&self.values)
                .map(|(c, v)| (c.clone(), v.to_json()))
                .collect(),
        )
    }
}

/// Resultado de una sentencia: filas, filas tocadas y ultimo rowid.
#[derive(Debug, Clone, Default)]
pub struct Rows {
    pub rows: Vec<Row>,
    /// Filas cambiadas por INSERT/UPDATE/DELETE/REPLACE; -1 en el resto (como
    /// `cursor.rowcount`).
    pub rowcount: i64,
    pub lastrowid: Option<i64>,
}

impl Rows {
    pub fn first(&self) -> Option<&Row> {
        self.rows.first()
    }

    pub fn into_first(self) -> Option<Row> {
        self.rows.into_iter().next()
    }
}

// ------------------------------------------------------------ biblioteca

type Sqlite3 = c_void;
type Stmt = c_void;

type ProgressCallback = unsafe extern "C" fn(*mut c_void) -> c_int;

/// Instrucciones de SQLite entre dos miradas al reloj con un plazo puesto.
const DEADLINE_STEPS: c_int = 10_000;

/// Distinto de cero interrumpe la consulta (`SQLITE_INTERRUPT`).
unsafe extern "C" fn past_deadline(deadline: *mut c_void) -> c_int {
    // SAFETY: apunta al `Instant` que la conexion guarda mientras el aviso
    // esta registrado; solo se lee, y desde el hilo que ejecuta la consulta.
    let deadline = unsafe { *deadline.cast::<Instant>() };
    c_int::from(Instant::now() >= deadline)
}

#[allow(non_snake_case)]
struct Api {
    open_v2: unsafe extern "C" fn(*const c_char, *mut *mut Sqlite3, c_int, *const c_char) -> c_int,
    close_v2: unsafe extern "C" fn(*mut Sqlite3) -> c_int,
    errmsg: unsafe extern "C" fn(*mut Sqlite3) -> *const c_char,
    extended_errcode: unsafe extern "C" fn(*mut Sqlite3) -> c_int,
    extended_result_codes: unsafe extern "C" fn(*mut Sqlite3, c_int) -> c_int,
    busy_timeout: unsafe extern "C" fn(*mut Sqlite3, c_int) -> c_int,
    progress_handler: unsafe extern "C" fn(*mut Sqlite3, c_int, Option<ProgressCallback>, *mut c_void),
    prepare_v2: unsafe extern "C" fn(*mut Sqlite3, *const c_char, c_int, *mut *mut Stmt, *mut *const c_char) -> c_int,
    finalize: unsafe extern "C" fn(*mut Stmt) -> c_int,
    reset: unsafe extern "C" fn(*mut Stmt) -> c_int,
    clear_bindings: unsafe extern "C" fn(*mut Stmt) -> c_int,
    step: unsafe extern "C" fn(*mut Stmt) -> c_int,
    bind_parameter_count: unsafe extern "C" fn(*mut Stmt) -> c_int,
    bind_null: unsafe extern "C" fn(*mut Stmt, c_int) -> c_int,
    bind_int64: unsafe extern "C" fn(*mut Stmt, c_int, i64) -> c_int,
    bind_double: unsafe extern "C" fn(*mut Stmt, c_int, f64) -> c_int,
    bind_text: unsafe extern "C" fn(*mut Stmt, c_int, *const c_char, c_int, isize) -> c_int,
    bind_blob: unsafe extern "C" fn(*mut Stmt, c_int, *const c_void, c_int, isize) -> c_int,
    column_count: unsafe extern "C" fn(*mut Stmt) -> c_int,
    column_name: unsafe extern "C" fn(*mut Stmt, c_int) -> *const c_char,
    column_type: unsafe extern "C" fn(*mut Stmt, c_int) -> c_int,
    column_int64: unsafe extern "C" fn(*mut Stmt, c_int) -> i64,
    column_double: unsafe extern "C" fn(*mut Stmt, c_int) -> f64,
    column_text: unsafe extern "C" fn(*mut Stmt, c_int) -> *const u8,
    column_blob: unsafe extern "C" fn(*mut Stmt, c_int) -> *const c_void,
    column_bytes: unsafe extern "C" fn(*mut Stmt, c_int) -> c_int,
    changes: unsafe extern "C" fn(*mut Sqlite3) -> c_int,
    last_insert_rowid: unsafe extern "C" fn(*mut Sqlite3) -> i64,
    get_autocommit: unsafe extern "C" fn(*mut Sqlite3) -> c_int,
    libversion: unsafe extern "C" fn() -> *const c_char,
}

extern "C" {
    fn dlopen(filename: *const c_char, flag: c_int) -> *mut c_void;
    fn dlsym(handle: *mut c_void, symbol: *const c_char) -> *mut c_void;
}

const RTLD_NOW: c_int = 2;

#[allow(clippy::missing_transmute_annotations)]
fn load() -> Result<Api, String> {
    let mut candidates: Vec<String> = Vec::new();
    if let Ok(path) = std::env::var("WSBUILDER_SQLITE_LIB") {
        candidates.push(path);
    }
    candidates.extend(
        [
            "libsqlite3.so.0",
            "libsqlite3.so",
            "libsqlite3.dylib",
            "/usr/lib/libsqlite3.dylib",
        ]
        .map(String::from),
    );
    let mut handle = std::ptr::null_mut();
    for name in &candidates {
        let Ok(c) = CString::new(name.as_str()) else {
            continue;
        };
        // SAFETY: dlopen con una cadena C valida; un fallo devuelve NULL.
        handle = unsafe { dlopen(c.as_ptr(), RTLD_NOW) };
        if !handle.is_null() {
            break;
        }
    }
    if handle.is_null() {
        return Err(format!(
            "SQLite is not available: install libsqlite3 (tried {})",
            candidates.join(", ")
        ));
    }
    macro_rules! sym {
        ($name:literal) => {{
            let c = concat!($name, "\0");
            // SAFETY: nombre terminado en NUL y handle valido.
            let p = unsafe { dlsym(handle, c.as_ptr().cast()) };
            if p.is_null() {
                return Err(format!("libsqlite3 lacks {}", $name));
            }
            // SAFETY: el simbolo es la funcion C con esta firma (sqlite3.h).
            unsafe { std::mem::transmute::<*mut c_void, _>(p) }
        }};
    }
    Ok(Api {
        open_v2: sym!("sqlite3_open_v2"),
        close_v2: sym!("sqlite3_close_v2"),
        errmsg: sym!("sqlite3_errmsg"),
        extended_errcode: sym!("sqlite3_extended_errcode"),
        extended_result_codes: sym!("sqlite3_extended_result_codes"),
        busy_timeout: sym!("sqlite3_busy_timeout"),
        progress_handler: sym!("sqlite3_progress_handler"),
        prepare_v2: sym!("sqlite3_prepare_v2"),
        finalize: sym!("sqlite3_finalize"),
        reset: sym!("sqlite3_reset"),
        clear_bindings: sym!("sqlite3_clear_bindings"),
        step: sym!("sqlite3_step"),
        bind_parameter_count: sym!("sqlite3_bind_parameter_count"),
        bind_null: sym!("sqlite3_bind_null"),
        bind_int64: sym!("sqlite3_bind_int64"),
        bind_double: sym!("sqlite3_bind_double"),
        bind_text: sym!("sqlite3_bind_text"),
        bind_blob: sym!("sqlite3_bind_blob"),
        column_count: sym!("sqlite3_column_count"),
        column_name: sym!("sqlite3_column_name"),
        column_type: sym!("sqlite3_column_type"),
        column_int64: sym!("sqlite3_column_int64"),
        column_double: sym!("sqlite3_column_double"),
        column_text: sym!("sqlite3_column_text"),
        column_blob: sym!("sqlite3_column_blob"),
        column_bytes: sym!("sqlite3_column_bytes"),
        changes: sym!("sqlite3_changes"),
        last_insert_rowid: sym!("sqlite3_last_insert_rowid"),
        get_autocommit: sym!("sqlite3_get_autocommit"),
        libversion: sym!("sqlite3_libversion"),
    })
}

fn api() -> DbResult<&'static Api> {
    static API: OnceLock<Result<Api, String>> = OnceLock::new();
    API.get_or_init(load)
        .as_ref()
        .map_err(|e| DbError::new(ErrorKind::Unavailable, e.clone()))
}

/// `true` si la biblioteca se pudo cargar.
pub fn available() -> bool {
    api().is_ok()
}

/// Version de la biblioteca cargada (`"3.45.1"`).
pub fn version() -> Option<String> {
    let api = api().ok()?;
    // SAFETY: devuelve una cadena estatica de la biblioteca.
    let p = unsafe { (api.libversion)() };
    // SAFETY: no nula y terminada en NUL.
    Some(unsafe { CStr::from_ptr(p) }.to_string_lossy().into_owned())
}

fn kind_for(code: c_int) -> ErrorKind {
    match code & 0xff {
        19 => ErrorKind::Integrity,        // SQLITE_CONSTRAINT
        20 | 25 => ErrorKind::Programming, // MISMATCH, RANGE
        21 => ErrorKind::Programming,      // MISUSE
        _ => ErrorKind::Operational,
    }
}

// ------------------------------------------------------------- conexion

/// Como abrir la base.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct OpenFlags {
    pub read_only: bool,
    /// Interpreta los URI `file:...?mode=ro&cache=shared` de SQLite.
    pub uri: bool,
    pub shared_cache: bool,
}

struct Statement {
    raw: *mut Stmt,
    columns: Arc<[String]>,
}

/// Una conexion de SQLite. Se usa desde un hilo cada vez.
pub struct Connection {
    db: *mut Sqlite3,
    api: &'static Api,
    cache: HashMap<String, Statement>,
    /// Plazo de las consultas; en el heap porque SQLite guarda su direccion.
    deadline: Option<Box<Instant>>,
}

// SAFETY: la conexion se abre con NOMUTEX y nunca se usa desde dos hilos a la
// vez (el ORM la guarda tras un Mutex); SQLite permite mover una conexion
// entre hilos en ese modo.
unsafe impl Send for Connection {}

impl fmt::Debug for Connection {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Connection")
            .field("statements", &self.cache.len())
            .finish()
    }
}

impl Connection {
    /// Abre (o crea) la base en `path`; `":memory:"` es una base en RAM.
    pub fn open(path: &str, flags: OpenFlags) -> DbResult<Connection> {
        let api = api()?;
        let c_path = CString::new(path).map_err(|_| DbError::value("path contains a NUL byte"))?;
        let mut mode = if flags.read_only {
            SQLITE_OPEN_READONLY
        } else {
            SQLITE_OPEN_READWRITE | SQLITE_OPEN_CREATE
        };
        mode |= SQLITE_OPEN_NOMUTEX;
        if flags.uri {
            mode |= SQLITE_OPEN_URI;
        }
        if flags.shared_cache {
            mode |= SQLITE_OPEN_SHAREDCACHE;
        }
        let mut db = std::ptr::null_mut();
        // SAFETY: punteros validos; SQLite escribe el handle en `db`.
        let rc = unsafe { (api.open_v2)(c_path.as_ptr(), &mut db, mode, std::ptr::null()) };
        let conn = Connection {
            db,
            api,
            cache: HashMap::new(),
            deadline: None,
        };
        if rc != SQLITE_OK {
            let err = if db.is_null() {
                DbError {
                    kind: ErrorKind::Operational,
                    code: rc,
                    message: "unable to open database file".into(),
                }
            } else {
                conn.error(rc)
            };
            return Err(err);
        }
        // SAFETY: handle abierto.
        unsafe { (api.extended_result_codes)(db, 1) };
        Ok(conn)
    }

    fn error(&self, rc: c_int) -> DbError {
        // SAFETY: handle valido; errmsg devuelve una cadena de la conexion.
        let (code, message) = unsafe {
            let code = (self.api.extended_errcode)(self.db);
            let msg = CStr::from_ptr((self.api.errmsg)(self.db))
                .to_string_lossy()
                .into_owned();
            (code, msg)
        };
        let code = if code == 0 { rc } else { code };
        DbError {
            kind: kind_for(code),
            code,
            message,
        }
    }

    /// Espera hasta `ms` milisegundos cuando otra conexion tiene la base
    /// bloqueada.
    pub fn busy_timeout(&self, ms: i32) {
        // SAFETY: handle valido.
        unsafe { (self.api.busy_timeout)(self.db, ms) };
    }

    /// Interrumpe las sentencias que sigan en marcha en `deadline` (`None` lo
    /// quita). Fallan con un error que cumple [`DbError::is_interrupted`] y la
    /// conexion sigue sirviendo; una escritura interrumpida se deshace, y si
    /// iba en una transaccion SQLite puede deshacerla entera.
    pub fn set_deadline(&mut self, deadline: Option<Instant>) {
        let mut new = deadline.map(Box::new);
        let (callback, data) = match &mut new {
            Some(at) => {
                let at: *mut Instant = &mut **at;
                (Some(past_deadline as ProgressCallback), at.cast::<c_void>())
            }
            None => (None, std::ptr::null_mut()),
        };
        // SAFETY: handle valido; `new` pasa a la conexion y vive hasta el
        // siguiente registro o hasta cerrarla. El anterior se libera cuando
        // SQLite ya no lo usa.
        unsafe { (self.api.progress_handler)(self.db, DEADLINE_STEPS, callback, data) };
        self.deadline = new;
    }

    /// `true` dentro de una transaccion abierta (`BEGIN` sin `COMMIT`).
    pub fn in_transaction(&self) -> bool {
        // SAFETY: handle valido.
        unsafe { (self.api.get_autocommit)(self.db) == 0 }
    }

    pub fn last_insert_rowid(&self) -> i64 {
        // SAFETY: handle valido.
        unsafe { (self.api.last_insert_rowid)(self.db) }
    }

    fn prepare(&mut self, sql: &str) -> DbResult<Statement> {
        if let Some(stmt) = self.cache.remove(sql) {
            return Ok(stmt);
        }
        let len = c_int::try_from(sql.len()).map_err(|_| DbError::value("SQL statement too long"))?;
        let mut raw = std::ptr::null_mut();
        let mut tail: *const c_char = std::ptr::null();
        // SAFETY: `sql` vive durante la llamada; SQLite escribe stmt y tail.
        let rc = unsafe { (self.api.prepare_v2)(self.db, sql.as_ptr().cast(), len, &mut raw, &mut tail) };
        if rc != SQLITE_OK {
            return Err(self.error(rc));
        }
        if !tail.is_null() {
            // SAFETY: tail apunta dentro de `sql`.
            let used = unsafe { tail.offset_from(sql.as_ptr().cast()) } as usize;
            if !only_trivia(&sql[used.min(sql.len())..]) {
                // SAFETY: raw es NULL o una sentencia valida.
                unsafe { (self.api.finalize)(raw) };
                return Err(DbError::programming("You can only execute one statement at a time."));
            }
        }
        if raw.is_null() {
            // SQL vacio o solo comentarios.
            return Ok(Statement {
                raw,
                columns: Arc::from(Vec::new()),
            });
        }
        // SAFETY: sentencia valida.
        let count = unsafe { (self.api.column_count)(raw) };
        let columns: Vec<String> = (0..count)
            .map(|i| {
                // SAFETY: indice en rango; la cadena vive con la sentencia.
                let p = unsafe { (self.api.column_name)(raw, i) };
                if p.is_null() {
                    String::new()
                } else {
                    // SAFETY: cadena C valida.
                    unsafe { CStr::from_ptr(p) }.to_string_lossy().into_owned()
                }
            })
            .collect();
        Ok(Statement {
            raw,
            columns: columns.into(),
        })
    }

    fn release(&mut self, sql: &str, stmt: Statement) {
        if stmt.raw.is_null() {
            return;
        }
        // SAFETY: sentencia valida que deja de usarse.
        unsafe {
            (self.api.reset)(stmt.raw);
            (self.api.clear_bindings)(stmt.raw);
        }
        if self.cache.len() >= STATEMENT_CACHE {
            for (_, old) in self.cache.drain() {
                // SAFETY: sentencias de esta conexion, ya sin uso.
                unsafe { (self.api.finalize)(old.raw) };
            }
        }
        self.cache.insert(sql.to_string(), stmt);
    }

    fn bind(&self, stmt: &Statement, params: &[Value]) -> DbResult<()> {
        // SAFETY: sentencia valida.
        let expected = unsafe { (self.api.bind_parameter_count)(stmt.raw) } as usize;
        if expected != params.len() {
            return Err(DbError::programming(format!(
                "Incorrect number of bindings supplied. The current statement uses {expected}, and there are {} supplied.",
                params.len()
            )));
        }
        for (i, value) in params.iter().enumerate() {
            let idx = i as c_int + 1;
            // SAFETY: indice en rango; con SQLITE_TRANSIENT SQLite copia los bytes.
            let rc = unsafe {
                match value {
                    Value::Null => (self.api.bind_null)(stmt.raw, idx),
                    Value::Integer(v) => (self.api.bind_int64)(stmt.raw, idx, *v),
                    Value::Real(v) => (self.api.bind_double)(stmt.raw, idx, *v),
                    Value::Text(s) => {
                        let len = c_int::try_from(s.len()).map_err(|_| DbError::value("string too long"))?;
                        (self.api.bind_text)(stmt.raw, idx, s.as_ptr().cast(), len, SQLITE_TRANSIENT)
                    }
                    Value::Blob(b) => {
                        let len = c_int::try_from(b.len()).map_err(|_| DbError::value("BLOB too long"))?;
                        (self.api.bind_blob)(stmt.raw, idx, b.as_ptr().cast(), len, SQLITE_TRANSIENT)
                    }
                }
            };
            if rc != SQLITE_OK {
                return Err(self.error(rc));
            }
        }
        Ok(())
    }

    fn column(&self, raw: *mut Stmt, i: c_int) -> Value {
        // SAFETY: fila actual de una sentencia valida; los punteros valen
        // hasta el siguiente step, y se copian antes.
        unsafe {
            match (self.api.column_type)(raw, i) {
                1 => Value::Integer((self.api.column_int64)(raw, i)),
                2 => Value::Real((self.api.column_double)(raw, i)),
                3 => {
                    let p = (self.api.column_text)(raw, i);
                    let n = (self.api.column_bytes)(raw, i) as usize;
                    if p.is_null() {
                        Value::Text(String::new())
                    } else {
                        let bytes = std::slice::from_raw_parts(p, n);
                        Value::Text(String::from_utf8_lossy(bytes).into_owned())
                    }
                }
                4 => {
                    let p = (self.api.column_blob)(raw, i);
                    let n = (self.api.column_bytes)(raw, i) as usize;
                    if p.is_null() || n == 0 {
                        Value::Blob(Vec::new())
                    } else {
                        Value::Blob(std::slice::from_raw_parts(p.cast::<u8>(), n).to_vec())
                    }
                }
                _ => Value::Null,
            }
        }
    }

    /// Ejecuta una sentencia y devuelve todas sus filas.
    pub fn execute(&mut self, sql: &str, params: &[Value]) -> DbResult<Rows> {
        let stmt = self.prepare(sql)?;
        if stmt.raw.is_null() {
            return if params.is_empty() {
                Ok(Rows {
                    rows: Vec::new(),
                    rowcount: -1,
                    lastrowid: None,
                })
            } else {
                Err(DbError::programming(format!(
                    "Incorrect number of bindings supplied. The current statement uses 0, and there are {} supplied.",
                    params.len()
                )))
            };
        }
        let result = self.run(&stmt, params, is_dml(sql));
        self.release(sql, stmt);
        result
    }

    fn run(&self, stmt: &Statement, params: &[Value], dml: bool) -> DbResult<Rows> {
        self.bind(stmt, params)?;
        let ncols = stmt.columns.len() as c_int;
        let mut rows = Vec::new();
        loop {
            // SAFETY: sentencia valida y enlazada.
            let rc = unsafe { (self.api.step)(stmt.raw) };
            match rc {
                SQLITE_ROW => {
                    let values = (0..ncols).map(|i| self.column(stmt.raw, i)).collect();
                    rows.push(Row::new(Arc::clone(&stmt.columns), values));
                }
                SQLITE_DONE => break,
                _ => {
                    // SAFETY: reset devuelve el error definitivo de la sentencia.
                    let rc = unsafe { (self.api.reset)(stmt.raw) };
                    return Err(self.error(rc));
                }
            }
        }
        let rowcount = if dml {
            // SAFETY: handle valido.
            i64::from(unsafe { (self.api.changes)(self.db) })
        } else {
            -1
        };
        Ok(Rows {
            rows,
            rowcount,
            lastrowid: Some(self.last_insert_rowid()),
        })
    }

    /// Ejecuta varias sentencias separadas por `;` sin parametros.
    pub fn execute_script(&mut self, script: &str) -> DbResult<()> {
        let mut rest = script;
        while !only_trivia(rest) {
            let len = c_int::try_from(rest.len()).map_err(|_| DbError::value("script too long"))?;
            let mut raw = std::ptr::null_mut();
            let mut tail: *const c_char = std::ptr::null();
            // SAFETY: `rest` vive durante la llamada.
            let rc = unsafe { (self.api.prepare_v2)(self.db, rest.as_ptr().cast(), len, &mut raw, &mut tail) };
            if rc != SQLITE_OK {
                return Err(self.error(rc));
            }
            // SAFETY: tail apunta dentro de `rest`.
            let used = if tail.is_null() {
                rest.len()
            } else {
                unsafe { tail.offset_from(rest.as_ptr().cast()) as usize }
            };
            if !raw.is_null() {
                let stmt = Statement {
                    raw,
                    columns: Arc::from(Vec::new()),
                };
                let mut result = Ok(());
                loop {
                    // SAFETY: sentencia valida.
                    let rc = unsafe { (self.api.step)(raw) };
                    if rc == SQLITE_DONE {
                        break;
                    }
                    if rc != SQLITE_ROW {
                        // SAFETY: idem.
                        let rc = unsafe { (self.api.reset)(raw) };
                        result = Err(self.error(rc));
                        break;
                    }
                }
                // SAFETY: sentencia propia, no cacheada.
                unsafe { (self.api.finalize)(stmt.raw) };
                result?;
            }
            rest = &rest[used.min(rest.len())..];
        }
        Ok(())
    }
}

/// Primera palabra clave de `sql` en mayusculas, saltando comentarios.
pub fn first_keyword(sql: &str) -> String {
    let mut rest = sql.trim_start_matches(['\u{feff}', ' ', '\t', '\r', '\n']);
    loop {
        if let Some(after) = rest.strip_prefix("--") {
            match after.find('\n') {
                Some(i) => rest = after[i + 1..].trim_start_matches(['\u{feff}', ' ', '\t', '\r', '\n']),
                None => return String::new(),
            }
        } else if let Some(after) = rest.strip_prefix("/*") {
            match after.find("*/") {
                Some(i) => rest = after[i + 2..].trim_start_matches(['\u{feff}', ' ', '\t', '\r', '\n']),
                None => return String::new(),
            }
        } else {
            break;
        }
    }
    rest.split_whitespace().next().unwrap_or("").to_ascii_uppercase()
}

/// `rowcount` solo cuenta en INSERT/UPDATE/DELETE/REPLACE.
fn is_dml(sql: &str) -> bool {
    matches!(first_keyword(sql).as_str(), "INSERT" | "UPDATE" | "DELETE" | "REPLACE")
}

/// Solo espacios, `;` y comentarios.
fn only_trivia(text: &str) -> bool {
    let mut rest = text;
    loop {
        rest = rest.trim_start_matches(|c: char| c.is_whitespace() || c == ';');
        if let Some(after) = rest.strip_prefix("--") {
            match after.find('\n') {
                Some(i) => rest = &after[i + 1..],
                None => return true,
            }
        } else if let Some(after) = rest.strip_prefix("/*") {
            match after.find("*/") {
                Some(i) => rest = &after[i + 2..],
                None => return true,
            }
        } else {
            return rest.is_empty();
        }
    }
}

impl Drop for Connection {
    fn drop(&mut self) {
        for (_, stmt) in self.cache.drain() {
            // SAFETY: sentencias de esta conexion.
            unsafe { (self.api.finalize)(stmt.raw) };
        }
        if !self.db.is_null() {
            // SAFETY: handle propio; close_v2 libera aunque queden sentencias.
            unsafe { (self.api.close_v2)(self.db) };
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn roundtrip_values_and_errors() {
        if !available() {
            eprintln!("libsqlite3 no disponible; se omite");
            return;
        }
        let mut c = Connection::open(":memory:", OpenFlags::default()).unwrap();
        c.execute(
            "CREATE TABLE t (id INTEGER PRIMARY KEY, n TEXT UNIQUE, r REAL, b BLOB)",
            &[],
        )
        .unwrap();
        let r = c
            .execute(
                "INSERT INTO t (n, r, b) VALUES (?, ?, ?)",
                &params!["ñandú", 1.5, vec![0u8, 255]],
            )
            .unwrap();
        assert_eq!(r.rowcount, 1);
        assert_eq!(r.lastrowid, Some(1));
        let rows = c.execute("SELECT id, n, r, b, NULL AS z FROM t", &[]).unwrap();
        let row = rows.first().unwrap();
        assert_eq!(row.get("n"), Some(&Value::Text("ñandú".into())));
        assert_eq!(row.get("r"), Some(&Value::Real(1.5)));
        assert_eq!(row.get("b"), Some(&Value::Blob(vec![0, 255])));
        assert_eq!(row.get("z"), Some(&Value::Null));
        assert_eq!(rows.rowcount, -1);
        let dup = c
            .execute("INSERT INTO t (n) VALUES (?)", &params!["ñandú"])
            .unwrap_err();
        assert!(dup.is_integrity(), "{dup:?}");
        let multi = c.execute("SELECT 1; SELECT 2", &[]).unwrap_err();
        assert_eq!(multi.kind, ErrorKind::Programming);
        let wrong = c.execute("SELECT ?", &[]).unwrap_err();
        assert!(wrong.message.contains("Incorrect number of bindings"));
        assert_eq!(c.execute("SELECT 1 -- fin\n;", &[]).unwrap().rows.len(), 1);
        c.execute_script("CREATE TABLE u (x); INSERT INTO u VALUES (1); INSERT INTO u VALUES (2);")
            .unwrap();
        let n = c.execute("SELECT count(*) FROM u", &[]).unwrap();
        assert_eq!(n.first().unwrap().at(0), Some(&Value::Integer(2)));
        assert!(version().unwrap().starts_with('3'));
    }

    #[test]
    fn deadline_interrupts_and_connection_survives() {
        use std::time::Duration;
        if !available() {
            eprintln!("libsqlite3 no disponible; se omite");
            return;
        }
        let endless = "WITH RECURSIVE n(x) AS (SELECT 1 UNION ALL SELECT x + 1 FROM n) SELECT count(*) FROM n";
        let mut c = Connection::open(":memory:", OpenFlags::default()).unwrap();
        let start = Instant::now();
        c.set_deadline(Some(start + Duration::from_millis(50)));
        // Se puede mover: el plazo no cambia de direccion.
        let mut c = std::thread::spawn(move || {
            let error = c.execute(endless, &[]).unwrap_err();
            assert!(error.is_interrupted() && !error.is_integrity(), "{error:?}");
            c
        })
        .join()
        .unwrap();
        assert!(start.elapsed() >= Duration::from_millis(50));
        c.set_deadline(Some(Instant::now() + Duration::from_secs(60)));
        assert_eq!(c.execute("SELECT 1", &[]).unwrap().rows.len(), 1);
        c.set_deadline(None);
        assert_eq!(c.execute("SELECT 1", &[]).unwrap().rows.len(), 1);
        assert!(!c.execute("SELECT nada", &[]).unwrap_err().is_interrupted());
    }
}
