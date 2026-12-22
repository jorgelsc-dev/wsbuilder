//! ORM sobre SQLite, con replicas de solo lectura.
//!
//! [`Database`] envuelve una conexion de [`crate::sqlite`] con un cerrojo
//! reentrante, PRAGMAs de rendimiento (WAL, cache, mmap), transacciones
//! anidadas con SAVEPOINT y replicas de solo lectura opcionales. Los modelos
//! se declaran con [`model!`](crate::model) y se consultan con un
//! [`QuerySet`] componible, con operadores en el nombre del campo
//! (`name__icontains`, `age__gte`, `id__in`...).
//!
//! ```
//! use wsbuilder::model;
//! use wsbuilder::orm::{Database, Field, Model};
//!
//! model! {
//!     pub struct User("users") {
//!         id: Option<i64> = Field::integer().primary_key().auto_increment(),
//!         name: String = Field::text().not_null().index(),
//!         active: bool = Field::boolean().default(true),
//!     }
//! }
//!
//! # if !wsbuilder::sqlite::available() { return; }
//! let db = Database::memory().unwrap();
//! User::create_table(&db).unwrap();
//! let ada = User::create(&db, User { id: None, name: "Ada".into(), active: true }).unwrap();
//! assert_eq!(ada.id, Some(1));
//! let found = User::objects(&db).filter("name__istartswith", "ad").first().unwrap();
//! assert_eq!(found.unwrap().name, "Ada");
//! ```

use std::marker::PhantomData;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex, MutexGuard};
use std::thread::{self, ThreadId};
use std::time::Duration;

use crate::json::Json;
use crate::logs::{Level, Logger};
use crate::sqlite::{first_keyword, Connection, OpenFlags};
pub use crate::sqlite::{DbError, DbResult, ErrorKind, Row, Rows, Value};

const WRITE_PREFIXES: &[&str] = &[
    "INSERT", "UPDATE", "DELETE", "REPLACE", "CREATE", "DROP", "ALTER", "VACUUM", "REINDEX",
];

// ------------------------------------------------------------ utilidades

fn is_identifier(name: &str) -> bool {
    let mut chars = name.chars();
    matches!(chars.next(), Some(c) if c == '_' || c.is_ascii_alphabetic())
        && chars.all(|c| c == '_' || c.is_ascii_alphanumeric())
}

/// Comprueba que `name` es un identificador SQL seguro (`[A-Za-z_][A-Za-z0-9_]*`).
pub fn validate_identifier(name: &str) -> DbResult<&str> {
    if is_identifier(name) {
        Ok(name)
    } else {
        Err(DbError::value(format!("Unsafe SQL identifier: {name:?}")))
    }
}

/// `"name"` tras validarlo.
pub fn quote_identifier(name: &str) -> DbResult<String> {
    Ok(format!("\"{}\"", validate_identifier(name)?))
}

/// `true` si la sentencia escribe (INSERT, UPDATE, CREATE...).
pub fn is_write_statement(sql: &str) -> bool {
    WRITE_PREFIXES.contains(&first_keyword(sql).as_str())
}

/// `UserProfile` -> `user_profile`.
pub fn to_snake_case(name: &str) -> String {
    let chars: Vec<char> = name.chars().collect();
    let mut out = String::new();
    for (i, &c) in chars.iter().enumerate() {
        if c.is_uppercase() && i > 0 {
            let prev = chars[i - 1];
            let next_lower = chars.get(i + 1).is_some_and(|n| n.is_lowercase());
            if prev.is_lowercase() || prev.is_ascii_digit() || (next_lower && prev != '_') {
                out.push('_');
            }
        }
        out.extend(c.to_lowercase());
    }
    out
}

/// Valor de un PRAGMA: numero, booleano o palabra clave.
#[derive(Debug, Clone, PartialEq)]
pub enum PragmaValue {
    Int(i64),
    Float(f64),
    Bool(bool),
    Keyword(String),
}

impl From<i64> for PragmaValue {
    fn from(v: i64) -> Self {
        PragmaValue::Int(v)
    }
}
impl From<i32> for PragmaValue {
    fn from(v: i32) -> Self {
        PragmaValue::Int(v.into())
    }
}
impl From<f64> for PragmaValue {
    fn from(v: f64) -> Self {
        PragmaValue::Float(v)
    }
}
impl From<bool> for PragmaValue {
    fn from(v: bool) -> Self {
        PragmaValue::Bool(v)
    }
}
impl From<&str> for PragmaValue {
    fn from(v: &str) -> Self {
        PragmaValue::Keyword(v.to_string())
    }
}

/// El valor como SQL seguro: los PRAGMA no admiten parametros.
pub fn pragma_value_sql(value: &PragmaValue) -> DbResult<String> {
    let unsafe_value = || DbError::value(format!("Unsafe PRAGMA value: {value:?}"));
    match value {
        PragmaValue::Bool(b) => Ok(if *b { "1" } else { "0" }.into()),
        PragmaValue::Int(i) => Ok(i.to_string()),
        PragmaValue::Float(f) if f.is_finite() => Ok(float_literal(*f)),
        PragmaValue::Float(_) => Err(unsafe_value()),
        PragmaValue::Keyword(text) => {
            let text = text.trim();
            let number = {
                let t = text.strip_prefix(['+', '-']).unwrap_or(text);
                let (int, frac) = t.split_once('.').unwrap_or((t, "0"));
                !int.is_empty()
                    && int.bytes().all(|b| b.is_ascii_digit())
                    && !frac.is_empty()
                    && frac.bytes().all(|b| b.is_ascii_digit())
            };
            if is_identifier(text) || number {
                Ok(text.to_string())
            } else {
                Err(unsafe_value())
            }
        }
    }
}

/// `PRAGMA name=value` con las dos partes validadas.
pub fn pragma_assignment(name: &str, value: &PragmaValue) -> DbResult<String> {
    Ok(format!(
        "PRAGMA {}={}",
        validate_identifier(name)?,
        pragma_value_sql(value)?
    ))
}

fn float_literal(f: f64) -> String {
    if f.fract() == 0.0 && f.abs() < 1e16 {
        format!("{f:.1}")
    } else {
        format!("{f}")
    }
}

// --------------------------------------------------- conversiones de tipos

/// Un tipo de Rust que se guarda en una columna.
pub trait ToSql {
    fn to_sql(&self) -> Value;
}

/// Un tipo de Rust que se lee de una columna.
pub trait FromSql: Sized {
    fn from_sql(value: &Value) -> DbResult<Self>;
}

fn mismatch(expected: &str, value: &Value) -> DbError {
    DbError::value(format!("expected {expected}, found {value:?}"))
}

impl ToSql for Value {
    fn to_sql(&self) -> Value {
        self.clone()
    }
}
impl FromSql for Value {
    fn from_sql(value: &Value) -> DbResult<Self> {
        Ok(value.clone())
    }
}
impl ToSql for i64 {
    fn to_sql(&self) -> Value {
        Value::Integer(*self)
    }
}
impl FromSql for i64 {
    fn from_sql(value: &Value) -> DbResult<Self> {
        value.as_i64().ok_or_else(|| mismatch("an integer", value))
    }
}
impl ToSql for i32 {
    fn to_sql(&self) -> Value {
        Value::Integer((*self).into())
    }
}
impl FromSql for i32 {
    fn from_sql(value: &Value) -> DbResult<Self> {
        i64::from_sql(value)?
            .try_into()
            .map_err(|_| mismatch("a 32-bit integer", value))
    }
}
impl ToSql for f64 {
    fn to_sql(&self) -> Value {
        Value::Real(*self)
    }
}
impl FromSql for f64 {
    fn from_sql(value: &Value) -> DbResult<Self> {
        value.as_f64().ok_or_else(|| mismatch("a number", value))
    }
}
impl ToSql for bool {
    fn to_sql(&self) -> Value {
        Value::Integer((*self).into())
    }
}
impl FromSql for bool {
    fn from_sql(value: &Value) -> DbResult<Self> {
        match value {
            Value::Integer(i) => Ok(*i != 0),
            Value::Real(f) => Ok(*f != 0.0),
            _ => Err(mismatch("a boolean", value)),
        }
    }
}
impl ToSql for String {
    fn to_sql(&self) -> Value {
        Value::Text(self.clone())
    }
}
impl ToSql for &str {
    fn to_sql(&self) -> Value {
        Value::Text((*self).to_string())
    }
}
impl FromSql for String {
    fn from_sql(value: &Value) -> DbResult<Self> {
        match value {
            Value::Text(s) => Ok(s.clone()),
            Value::Integer(i) => Ok(i.to_string()),
            Value::Real(f) => Ok(f.to_string()),
            Value::Blob(b) => String::from_utf8(b.clone()).map_err(|_| mismatch("text", value)),
            Value::Null => Err(mismatch("text", value)),
        }
    }
}
impl ToSql for Vec<u8> {
    fn to_sql(&self) -> Value {
        Value::Blob(self.clone())
    }
}
impl FromSql for Vec<u8> {
    fn from_sql(value: &Value) -> DbResult<Self> {
        value
            .as_bytes()
            .map(<[u8]>::to_vec)
            .ok_or_else(|| mismatch("bytes", value))
    }
}
/// JSON en una columna TEXT (como `JSONField`).
impl ToSql for Json {
    fn to_sql(&self) -> Value {
        Value::Text(self.to_string())
    }
}
/// El texto se analiza como JSON; si no lo es, queda como cadena.
impl FromSql for Json {
    fn from_sql(value: &Value) -> DbResult<Self> {
        Ok(match value {
            Value::Text(s) => Json::parse(s).unwrap_or_else(|_| Json::Str(s.clone())),
            other => other.to_json(),
        })
    }
}
impl<T: ToSql> ToSql for Option<T> {
    fn to_sql(&self) -> Value {
        self.as_ref().map_or(Value::Null, ToSql::to_sql)
    }
}
impl<T: FromSql> FromSql for Option<T> {
    fn from_sql(value: &Value) -> DbResult<Self> {
        if value.is_null() {
            Ok(None)
        } else {
            T::from_sql(value).map(Some)
        }
    }
}
impl<T: ToSql + ?Sized> ToSql for &T {
    fn to_sql(&self) -> Value {
        (**self).to_sql()
    }
}

impl From<&Json> for Value {
    fn from(v: &Json) -> Value {
        v.to_sql()
    }
}
impl From<Json> for Value {
    fn from(v: Json) -> Value {
        v.to_sql()
    }
}

/// Lee la columna `name` de una fila (ausente cuenta como NULL).
pub fn column<T: FromSql>(row: &Row, name: &str) -> DbResult<T> {
    T::from_sql(row.get(name).unwrap_or(&Value::Null))
        .map_err(|e| DbError::value(format!("column {name}: {}", e.message)))
}

// ------------------------------------------------------------------ campos

/// Tipo de columna.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FieldKind {
    Integer,
    Real,
    Text,
    Blob,
    /// INTEGER 0/1.
    Boolean,
    /// TEXT ISO-8601.
    DateTime,
    /// TEXT con JSON.
    Json,
}

impl FieldKind {
    pub fn column_type(self) -> &'static str {
        match self {
            FieldKind::Integer | FieldKind::Boolean => "INTEGER",
            FieldKind::Real => "REAL",
            FieldKind::Text | FieldKind::DateTime | FieldKind::Json => "TEXT",
            FieldKind::Blob => "BLOB",
        }
    }
}

/// Valor por defecto en el DDL.
#[derive(Debug, Clone, PartialEq)]
pub enum DefaultValue {
    Value(Value),
    /// Expresion SQL cruda (`CURRENT_TIMESTAMP`), como `SQL(...)`.
    Sql(String),
}

/// Definicion de una columna.
#[derive(Debug, Clone, PartialEq)]
pub struct Field {
    pub name: String,
    pub kind: FieldKind,
    pub primary_key: bool,
    pub unique: bool,
    pub null: bool,
    pub default: Option<DefaultValue>,
    pub index: bool,
    pub check: Option<String>,
    pub auto_increment: bool,
}

impl Field {
    pub fn new(kind: FieldKind) -> Field {
        Field {
            name: String::new(),
            kind,
            primary_key: false,
            unique: false,
            null: true,
            default: None,
            index: false,
            check: None,
            auto_increment: false,
        }
    }

    pub fn integer() -> Field {
        Field::new(FieldKind::Integer)
    }
    pub fn real() -> Field {
        Field::new(FieldKind::Real)
    }
    pub fn text() -> Field {
        Field::new(FieldKind::Text)
    }
    pub fn blob() -> Field {
        Field::new(FieldKind::Blob)
    }
    pub fn boolean() -> Field {
        Field::new(FieldKind::Boolean)
    }
    pub fn datetime() -> Field {
        Field::new(FieldKind::DateTime)
    }
    pub fn json() -> Field {
        Field::new(FieldKind::Json)
    }

    pub fn named(mut self, name: &str) -> Field {
        self.name = name.to_string();
        self
    }
    pub fn primary_key(mut self) -> Field {
        self.primary_key = true;
        self
    }
    pub fn auto_increment(mut self) -> Field {
        self.auto_increment = true;
        self
    }
    pub fn unique(mut self) -> Field {
        self.unique = true;
        self
    }
    pub fn not_null(mut self) -> Field {
        self.null = false;
        self
    }
    pub fn index(mut self) -> Field {
        self.index = true;
        self
    }
    pub fn check(mut self, expression: &str) -> Field {
        self.check = Some(expression.to_string());
        self
    }
    pub fn default(mut self, value: impl ToSql) -> Field {
        self.default = Some(DefaultValue::Value(value.to_sql()));
        self
    }
    pub fn default_sql(mut self, expression: &str) -> Field {
        self.default = Some(DefaultValue::Sql(expression.to_string()));
        self
    }

    fn sql_literal(value: &DefaultValue) -> String {
        match value {
            DefaultValue::Sql(s) => s.clone(),
            DefaultValue::Value(v) => match v {
                Value::Null => "NULL".into(),
                Value::Integer(i) => i.to_string(),
                Value::Real(f) => float_literal(*f),
                Value::Text(s) => format!("'{}'", s.replace('\'', "''")),
                Value::Blob(b) => format!("X'{}'", crate::crypto::hex(b)),
            },
        }
    }

    /// Fragmento de `CREATE TABLE` de esta columna.
    pub fn ddl_fragment(&self) -> DbResult<String> {
        if self.name.is_empty() {
            return Err(DbError::programming("Field name not bound to model"));
        }
        let mut parts = vec![quote_identifier(&self.name)?, self.kind.column_type().to_string()];
        if self.primary_key {
            parts.push("PRIMARY KEY".into());
        }
        if self.unique && !self.primary_key {
            parts.push("UNIQUE".into());
        }
        if !self.null && !self.primary_key {
            parts.push("NOT NULL".into());
        }
        if let Some(check) = &self.check {
            parts.push(format!("CHECK ({check})"));
        }
        if let Some(default) = &self.default {
            if !self.primary_key {
                parts.push("DEFAULT".into());
                parts.push(Field::sql_literal(default));
            }
        }
        let mut sql = parts.join(" ");
        if self.primary_key && self.auto_increment && matches!(self.kind, FieldKind::Integer | FieldKind::Boolean) {
            sql.push_str(" AUTOINCREMENT");
        }
        Ok(sql)
    }

    /// El valor de la columna como JSON.
    pub fn to_json(&self, value: &Value) -> Json {
        match (self.kind, value) {
            (_, Value::Null) => Json::Null,
            (FieldKind::Boolean, v) => Json::Bool(bool::from_sql(v).unwrap_or(false)),
            (FieldKind::Json, v) => Json::from_sql(v).unwrap_or(Json::Null),
            (_, v) => v.to_json(),
        }
    }
}

/// Tabla de un modelo: nombre, columnas y clave primaria.
#[derive(Debug, Clone, PartialEq)]
pub struct Schema {
    /// Nombre del tipo de Rust (para los mensajes).
    pub model: String,
    pub table: String,
    pub fields: Vec<Field>,
    pub pk: Option<usize>,
}

impl Schema {
    pub fn new(model: &str, table: &str, fields: Vec<Field>) -> DbResult<Schema> {
        validate_identifier(table)?;
        for f in &fields {
            validate_identifier(&f.name)?;
        }
        let pks: Vec<usize> = (0..fields.len()).filter(|&i| fields[i].primary_key).collect();
        if pks.len() > 1 {
            let names: Vec<&str> = pks.iter().map(|&i| fields[i].name.as_str()).collect();
            return Err(DbError::programming(format!(
                "Model {model} has multiple primary keys: {names:?}"
            )));
        }
        Ok(Schema {
            model: model.to_string(),
            table: table.to_string(),
            fields,
            pk: pks.first().copied(),
        })
    }

    pub fn field(&self, name: &str) -> Option<&Field> {
        self.fields.iter().find(|f| f.name == name)
    }

    pub fn index_of(&self, name: &str) -> Option<usize> {
        self.fields.iter().position(|f| f.name == name)
    }

    pub fn pk_name(&self) -> Option<&str> {
        self.pk.map(|i| self.fields[i].name.as_str())
    }

    fn quoted_table(&self) -> String {
        format!("\"{}\"", self.table)
    }

    /// `CREATE TABLE` y sus `CREATE INDEX`.
    pub fn create_sql(&self, if_not_exists: bool) -> DbResult<Vec<String>> {
        if self.fields.is_empty() {
            return Err(DbError::programming(format!("Model {} has no fields", self.model)));
        }
        let columns = self
            .fields
            .iter()
            .map(Field::ddl_fragment)
            .collect::<DbResult<Vec<_>>>()?
            .join(", ");
        let ine = if if_not_exists { "IF NOT EXISTS " } else { "" };
        let mut out = vec![format!("CREATE TABLE {ine}{} ({columns})", self.quoted_table())];
        for f in &self.fields {
            if f.index && !f.primary_key {
                let unique = if f.unique { "UNIQUE " } else { "" };
                let idx = quote_identifier(&format!("idx_{}_{}", self.table, f.name))?;
                out.push(format!(
                    "CREATE {unique}INDEX IF NOT EXISTS {idx} ON {} (\"{}\")",
                    self.quoted_table(),
                    f.name
                ));
            }
        }
        Ok(out)
    }
}

// ------------------------------------------------------ cerrojo reentrante

struct ReLock {
    state: Mutex<(Option<ThreadId>, usize)>,
    cond: Condvar,
}

struct ReGuard<'a> {
    lock: &'a ReLock,
}

impl ReLock {
    fn new() -> ReLock {
        ReLock {
            state: Mutex::new((None, 0)),
            cond: Condvar::new(),
        }
    }

    fn lock(&self) -> ReGuard<'_> {
        let me = thread::current().id();
        let mut st = self.state.lock().unwrap_or_else(|p| p.into_inner());
        while st.0.is_some_and(|owner| owner != me) {
            st = self.cond.wait(st).unwrap_or_else(|p| p.into_inner());
        }
        st.0 = Some(me);
        st.1 += 1;
        ReGuard { lock: self }
    }
}

impl Drop for ReGuard<'_> {
    fn drop(&mut self) {
        let mut st = self.lock.state.lock().unwrap_or_else(|p| p.into_inner());
        st.1 -= 1;
        if st.1 == 0 {
            st.0 = None;
            drop(st);
            self.lock.cond.notify_one();
        }
    }
}

// ----------------------------------------------------------------- replicas

/// Optimizaciones de SQLite (como `SQLite3OptimizationConfig`).
#[derive(Debug, Clone, PartialEq)]
pub struct SQLite3OptimizationConfig {
    pub journal_mode: String,
    /// KiB para `PRAGMA cache_size` negativo.
    pub cache_size: i64,
    pub synchronous: String,
    pub temp_store: String,
    pub busy_timeout: f64,
    pub mmap_size: i64,
    pub optimize: bool,
    pub automatic_indexing: bool,
    pub query_only: bool,
    pub foreign_keys: bool,
    pub wal_autocheckpoint: i64,
}

impl Default for SQLite3OptimizationConfig {
    fn default() -> Self {
        SQLite3OptimizationConfig {
            journal_mode: "WAL".into(),
            cache_size: 10000,
            synchronous: "NORMAL".into(),
            temp_store: "MEMORY".into(),
            busy_timeout: 10.0,
            mmap_size: 30_000_000,
            optimize: true,
            automatic_indexing: true,
            query_only: false,
            foreign_keys: true,
            wal_autocheckpoint: 1000,
        }
    }
}

/// `file:` URI con los caracteres especiales escapados.
fn file_uri(path: &str, query: &str) -> String {
    let mut out = String::from("file:");
    for c in path.chars() {
        match c {
            '%' => out.push_str("%25"),
            '?' => out.push_str("%3f"),
            '#' => out.push_str("%23"),
            c => out.push(c),
        }
    }
    out.push('?');
    out.push_str(query);
    out
}

/// Una replica de solo lectura (otra conexion a la misma base, `mode=ro`).
pub struct DatabaseReplica {
    pub db_path: String,
    pub timeout: Duration,
    conn: Mutex<Option<Connection>>,
    closed: AtomicBool,
}

impl DatabaseReplica {
    pub fn new(db_path: &str, timeout: Duration) -> DatabaseReplica {
        DatabaseReplica {
            db_path: db_path.to_string(),
            timeout,
            conn: Mutex::new(None),
            closed: AtomicBool::new(false),
        }
    }

    fn connection(&self) -> DbResult<MutexGuard<'_, Option<Connection>>> {
        let mut guard = self.conn.lock().unwrap_or_else(|p| p.into_inner());
        if self.closed.load(Ordering::SeqCst) {
            return Err(DbError::programming("Cannot operate on a closed database."));
        }
        if guard.is_none() {
            let mut conn = Connection::open(
                &file_uri(&self.db_path, "mode=ro"),
                OpenFlags {
                    read_only: true,
                    uri: true,
                    shared_cache: false,
                },
            )?;
            conn.busy_timeout(self.timeout.as_millis().min(i32::MAX as u128) as i32);
            conn.execute("PRAGMA query_only = ON", &[])?;
            *guard = Some(conn);
        }
        Ok(guard)
    }

    pub fn execute(&self, sql: &str, params: &[Value]) -> DbResult<Rows> {
        let mut guard = self.connection()?;
        guard.as_mut().expect("opened").execute(sql, params)
    }

    pub fn fetchone(&self, sql: &str, params: &[Value]) -> DbResult<Option<Row>> {
        Ok(self.execute(sql, params)?.into_first())
    }

    pub fn fetchall(&self, sql: &str, params: &[Value]) -> DbResult<Vec<Row>> {
        Ok(self.execute(sql, params)?.rows)
    }

    pub fn scalar(&self, sql: &str, params: &[Value]) -> DbResult<Option<Value>> {
        Ok(self
            .fetchone(sql, params)?
            .and_then(|r| r.into_values().into_iter().next()))
    }

    pub fn close(&self) {
        let mut guard = self.conn.lock().unwrap_or_else(|p| p.into_inner());
        self.closed.store(true, Ordering::SeqCst);
        *guard = None;
    }
}

/// Replicas de solo lectura repartidas en turno rotatorio.
pub struct DatabaseReplicaPool {
    pub db_path: String,
    replicas: Vec<DatabaseReplica>,
    next: AtomicUsize,
    closed: AtomicBool,
}

impl DatabaseReplicaPool {
    pub fn new(db_path: &str, replica_count: usize, timeout: Duration) -> DbResult<DatabaseReplicaPool> {
        if replica_count == 0 {
            return Err(DbError::value("replica_count must be greater than zero"));
        }
        Ok(DatabaseReplicaPool {
            db_path: db_path.to_string(),
            replicas: (0..replica_count)
                .map(|_| DatabaseReplica::new(db_path, timeout))
                .collect(),
            next: AtomicUsize::new(0),
            closed: AtomicBool::new(false),
        })
    }

    pub fn replica_count(&self) -> usize {
        self.replicas.len()
    }

    pub fn get_replica(&self) -> DbResult<&DatabaseReplica> {
        if self.closed.load(Ordering::SeqCst) {
            return Err(DbError::programming("Cannot operate on a closed database."));
        }
        let i = self.next.fetch_add(1, Ordering::Relaxed) % self.replicas.len();
        Ok(&self.replicas[i])
    }

    pub fn execute(&self, sql: &str, params: &[Value]) -> DbResult<Rows> {
        self.get_replica()?.execute(sql, params)
    }

    pub fn close_all(&self) {
        if self.closed.swap(true, Ordering::SeqCst) {
            return;
        }
        for r in &self.replicas {
            r.close();
        }
    }
}

// ------------------------------------------------------------------- base

/// Opciones de [`Database::open_with`].
#[derive(Clone)]
pub struct DatabaseOptions {
    pub shared_cache: bool,
    pub timeout: Duration,
    /// PRAGMAs propios; sustituyen a los de serie con el mismo nombre.
    pub pragmas: Vec<(String, PragmaValue)>,
    /// Registra cada sentencia (en `logger`, o en la consola).
    pub debug: bool,
    pub logger: Option<Arc<Logger>>,
    pub enable_replicas: bool,
    pub replica_count: usize,
    pub enable_wal: bool,
    pub cache_size_mb: i64,
}

impl Default for DatabaseOptions {
    fn default() -> Self {
        DatabaseOptions {
            shared_cache: false,
            timeout: Duration::from_secs(10),
            pragmas: Vec::new(),
            debug: false,
            logger: None,
            enable_replicas: false,
            replica_count: 3,
            enable_wal: true,
            cache_size_mb: 10,
        }
    }
}

/// Opciones de [`Database::open_optimized`].
#[derive(Clone)]
pub struct OptimizedOptions {
    pub shared_cache: bool,
    pub timeout: Duration,
    pub pragmas: Vec<(String, PragmaValue)>,
    pub debug: bool,
    pub logger: Option<Arc<Logger>>,
    pub config: SQLite3OptimizationConfig,
    pub enable_replicas: bool,
    pub replica_count: usize,
}

impl Default for OptimizedOptions {
    fn default() -> Self {
        OptimizedOptions {
            shared_cache: false,
            timeout: Duration::from_secs(10),
            pragmas: Vec::new(),
            debug: false,
            logger: None,
            config: SQLite3OptimizationConfig::default(),
            enable_replicas: true,
            replica_count: 3,
        }
    }
}

fn merge_pragmas(base: &mut Vec<(String, PragmaValue)>, extra: &[(String, PragmaValue)]) {
    for (k, v) in extra {
        match base.iter_mut().find(|(name, _)| name == k) {
            Some(slot) => slot.1 = v.clone(),
            None => base.push((k.clone(), v.clone())),
        }
    }
}

struct Inner {
    path: String,
    lock: ReLock,
    conn: Mutex<Option<Connection>>,
    depth: AtomicUsize,
    savepoints: AtomicU64,
    replicas: Option<DatabaseReplicaPool>,
    logger: Option<Arc<Logger>>,
}

/// Base SQLite compartible entre hilos (clonar es barato).
#[derive(Clone)]
pub struct Database {
    inner: Arc<Inner>,
}

impl std::fmt::Debug for Database {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Database").field("path", &self.inner.path).finish()
    }
}

impl Database {
    /// Base en RAM, privada de esta conexion.
    pub fn memory() -> DbResult<Database> {
        Database::open(":memory:")
    }

    pub fn open(path: &str) -> DbResult<Database> {
        Database::open_with(path, DatabaseOptions::default())
    }

    pub fn open_with(path: &str, options: DatabaseOptions) -> DbResult<Database> {
        let mut pragmas: Vec<(String, PragmaValue)> = vec![
            ("foreign_keys".into(), PragmaValue::Int(1)),
            (
                "busy_timeout".into(),
                PragmaValue::Int(options.timeout.as_millis() as i64),
            ),
        ];
        if options.enable_wal {
            pragmas.push(("journal_mode".into(), "WAL".into()));
            pragmas.push(("wal_autocheckpoint".into(), PragmaValue::Int(1000)));
        }
        let mb = options.cache_size_mb.max(0);
        pragmas.push((
            "cache_size".into(),
            PragmaValue::Int(if mb == 0 { 0 } else { -(mb * 1024) }),
        ));
        pragmas.push(("synchronous".into(), "NORMAL".into()));
        pragmas.push(("temp_store".into(), "MEMORY".into()));
        pragmas.push(("mmap_size".into(), PragmaValue::Int(30_000_000)));
        pragmas.push(("automatic_index".into(), PragmaValue::Int(1)));
        merge_pragmas(&mut pragmas, &options.pragmas);
        let db = Database::connect(
            path,
            options.shared_cache,
            options.timeout,
            logger_for(options.debug, options.logger),
        )?;
        for (name, value) in &pragmas {
            db.set_pragma(name, value.clone())?;
        }
        db.attach_replicas(path, options.enable_replicas, options.replica_count, options.timeout)
    }

    /// Base con las optimizaciones de [`SQLite3OptimizationConfig`] y
    /// replicas activadas por defecto.
    pub fn open_optimized(path: &str, options: OptimizedOptions) -> DbResult<Database> {
        let c = &options.config;
        let mut pragmas: Vec<(String, PragmaValue)> = vec![
            ("journal_mode".into(), c.journal_mode.as_str().into()),
            (
                "cache_size".into(),
                PragmaValue::Int(if c.cache_size <= 0 { 0 } else { -c.cache_size }),
            ),
            ("synchronous".into(), c.synchronous.as_str().into()),
            ("temp_store".into(), c.temp_store.as_str().into()),
            (
                "busy_timeout".into(),
                PragmaValue::Int(options.timeout.as_millis() as i64),
            ),
            ("mmap_size".into(), PragmaValue::Int(c.mmap_size)),
            ("foreign_keys".into(), PragmaValue::Int(c.foreign_keys.into())),
            ("query_only".into(), PragmaValue::Int(c.query_only.into())),
            ("automatic_index".into(), PragmaValue::Int(c.automatic_indexing.into())),
        ];
        merge_pragmas(&mut pragmas, &options.pragmas);
        let db = Database::connect(
            path,
            options.shared_cache,
            options.timeout,
            logger_for(options.debug, options.logger),
        )?;
        for (name, value) in &pragmas {
            db.set_pragma(name, value.clone())?;
        }
        if c.journal_mode.eq_ignore_ascii_case("WAL") {
            db.set_pragma("wal_autocheckpoint", PragmaValue::Int(c.wal_autocheckpoint))?;
        }
        if c.optimize {
            db.optimize()?;
        }
        db.attach_replicas(path, options.enable_replicas, options.replica_count, options.timeout)
    }

    fn connect(path: &str, shared_cache: bool, timeout: Duration, logger: Option<Arc<Logger>>) -> DbResult<Database> {
        let (dsn, uri) = if shared_cache {
            if path == ":memory:" {
                ("file::memory:?cache=shared".to_string(), true)
            } else {
                (path.to_string(), true)
            }
        } else {
            (path.to_string(), false)
        };
        let conn = Connection::open(
            &dsn,
            OpenFlags {
                read_only: false,
                uri,
                shared_cache: false,
            },
        )?;
        conn.busy_timeout(timeout.as_millis().min(i32::MAX as u128) as i32);
        Ok(Database {
            inner: Arc::new(Inner {
                path: path.to_string(),
                lock: ReLock::new(),
                conn: Mutex::new(Some(conn)),
                depth: AtomicUsize::new(0),
                savepoints: AtomicU64::new(0),
                replicas: None,
                logger,
            }),
        })
    }

    fn attach_replicas(mut self, path: &str, enable: bool, count: usize, timeout: Duration) -> DbResult<Database> {
        if enable && path != ":memory:" {
            let pool = DatabaseReplicaPool::new(path, count, timeout)?;
            match Arc::get_mut(&mut self.inner) {
                Some(inner) => inner.replicas = Some(pool),
                None => return Err(DbError::programming("database already shared")),
            }
        }
        Ok(self)
    }

    pub fn path(&self) -> &str {
        &self.inner.path
    }

    pub fn has_replicas(&self) -> bool {
        self.inner.replicas.is_some()
    }

    fn log(&self, text: impl FnOnce() -> String) {
        if let Some(logger) = &self.inner.logger {
            logger.info("orm", &text());
        }
    }

    /// Ejecuta `f` con la conexion; el llamador ya tiene el cerrojo.
    fn with_conn<T>(&self, f: impl FnOnce(&mut Connection) -> DbResult<T>) -> DbResult<T> {
        let mut guard = self.inner.conn.lock().unwrap_or_else(|p| p.into_inner());
        match guard.as_mut() {
            Some(conn) => f(conn),
            None => Err(DbError::programming("Cannot operate on a closed database.")),
        }
    }

    /// Cierra la base y sus replicas.
    pub fn close(&self) {
        let _g = self.inner.lock.lock();
        self.inner.conn.lock().unwrap_or_else(|p| p.into_inner()).take();
        if let Some(r) = &self.inner.replicas {
            r.close_all();
        }
    }

    pub fn is_closed(&self) -> bool {
        self.inner.conn.lock().unwrap_or_else(|p| p.into_inner()).is_none()
    }

    pub fn set_pragma(&self, name: &str, value: impl Into<PragmaValue>) -> DbResult<()> {
        let sql = pragma_assignment(name, &value.into())?;
        let _g = self.inner.lock.lock();
        self.log(|| sql.clone());
        self.with_conn(|c| c.execute(&sql, &[])).map(|_| ())
    }

    pub fn get_pragma(&self, name: &str) -> DbResult<Option<Value>> {
        let sql = format!("PRAGMA {}", validate_identifier(name)?);
        let _g = self.inner.lock.lock();
        self.log(|| sql.clone());
        let rows = self.with_conn(|c| c.execute(&sql, &[]))?;
        Ok(rows.into_first().and_then(|r| r.into_values().into_iter().next()))
    }

    /// `PRAGMA wal_checkpoint(mode)`.
    pub fn checkpoint(&self, mode: &str) -> DbResult<()> {
        let sql = format!("PRAGMA wal_checkpoint({})", validate_identifier(mode)?);
        let _g = self.inner.lock.lock();
        self.log(|| sql.clone());
        self.with_conn(|c| c.execute(&sql, &[])).map(|_| ())
    }

    pub fn vacuum(&self) -> DbResult<()> {
        self.execute("VACUUM", &[]).map(|_| ())
    }

    pub fn optimize(&self) -> DbResult<()> {
        let _g = self.inner.lock.lock();
        self.log(|| "PRAGMA optimize".into());
        self.with_conn(|c| c.execute("PRAGMA optimize", &[])).map(|_| ())
    }

    /// `true` dentro de [`Database::transaction`] en este hilo.
    pub fn in_transaction(&self) -> bool {
        let st = self.inner.lock.state.lock().unwrap_or_else(|p| p.into_inner());
        st.0 == Some(thread::current().id()) && self.inner.depth.load(Ordering::SeqCst) > 0
    }

    /// Ejecuta una sentencia. Las escrituras fuera de una transaccion se
    /// confirman solas.
    pub fn execute(&self, sql: &str, params: &[Value]) -> DbResult<Rows> {
        let _g = self.inner.lock.lock();
        self.log(|| format!("SQL: {} params= {params:?}", sql.trim()));
        self.with_conn(|c| c.execute(sql, params))
    }

    /// La misma sentencia con cada juego de parametros, de forma atomica.
    /// Devuelve las filas cambiadas en total.
    pub fn executemany(&self, sql: &str, params: &[Vec<Value>]) -> DbResult<i64> {
        let _g = self.inner.lock.lock();
        self.log(|| format!("SQL many: {}", sql.trim()));
        let commit = is_write_statement(sql);
        let atomic = commit || self.inner.depth.load(Ordering::SeqCst) > 0;
        let savepoint = if atomic {
            let n = self.inner.savepoints.fetch_add(1, Ordering::SeqCst) + 1;
            let name = format!("wsb_many_{n}");
            self.with_conn(|c| c.execute(&format!("SAVEPOINT {name}"), &[]))?;
            Some(name)
        } else {
            None
        };
        let result = self.with_conn(|c| {
            let mut total = 0i64;
            let mut any = false;
            for p in params {
                let r = c.execute(sql, p)?;
                if r.rowcount >= 0 {
                    total += r.rowcount;
                    any = true;
                }
            }
            Ok(if any { total } else { -1 })
        });
        if let Some(name) = savepoint {
            let end = if result.is_ok() {
                format!("RELEASE SAVEPOINT {name}")
            } else {
                format!("ROLLBACK TO SAVEPOINT {name}")
            };
            self.with_conn(|c| {
                c.execute(&end, &[])?;
                if result.is_err() {
                    c.execute(&format!("RELEASE SAVEPOINT {name}"), &[])?;
                }
                Ok(())
            })?;
        }
        result
    }

    pub fn fetchone(&self, sql: &str, params: &[Value]) -> DbResult<Option<Row>> {
        Ok(self.execute(sql, params)?.into_first())
    }

    pub fn fetchall(&self, sql: &str, params: &[Value]) -> DbResult<Vec<Row>> {
        Ok(self.execute(sql, params)?.rows)
    }

    /// Primera columna de la primera fila.
    pub fn scalar(&self, sql: &str, params: &[Value]) -> DbResult<Option<Value>> {
        Ok(self
            .fetchone(sql, params)?
            .and_then(|r| r.into_values().into_iter().next()))
    }

    /// Varias sentencias separadas por `;`, sin parametros.
    pub fn execute_script(&self, script: &str) -> DbResult<()> {
        let _g = self.inner.lock.lock();
        self.log(|| format!("SQL script: {}", script.trim()));
        self.with_conn(|c| c.execute_script(script))
    }

    fn replica(&self) -> DbResult<Option<&DatabaseReplicaPool>> {
        if self.is_closed() {
            return Err(DbError::programming("Cannot operate on a closed database."));
        }
        Ok(self.inner.replicas.as_ref())
    }

    /// Consulta de lectura en una replica si las hay; si no, en la principal.
    pub fn read_replica_execute(&self, sql: &str, params: &[Value]) -> DbResult<Rows> {
        match self.replica()? {
            Some(pool) => pool.execute(sql, params),
            None => self.execute(sql, params),
        }
    }

    pub fn read_replica_fetchone(&self, sql: &str, params: &[Value]) -> DbResult<Option<Row>> {
        Ok(self.read_replica_execute(sql, params)?.into_first())
    }

    pub fn read_replica_fetchall(&self, sql: &str, params: &[Value]) -> DbResult<Vec<Row>> {
        Ok(self.read_replica_execute(sql, params)?.rows)
    }

    pub fn read_replica_scalar(&self, sql: &str, params: &[Value]) -> DbResult<Option<Value>> {
        Ok(self
            .read_replica_fetchone(sql, params)?
            .and_then(|r| r.into_values().into_iter().next()))
    }

    /// Abre una transaccion (o un SAVEPOINT si ya hay una en este hilo).
    /// Otros hilos esperan hasta que termine. Sin `commit()`, al soltarla
    /// se deshace.
    pub fn begin(&self) -> DbResult<Transaction<'_>> {
        let guard = self.inner.lock.lock();
        let depth = self.inner.depth.load(Ordering::SeqCst);
        let savepoint = if depth == 0 {
            self.log(|| "BEGIN".into());
            self.with_conn(|c| c.execute("BEGIN", &[]))?;
            None
        } else {
            let name = format!("sp_{depth}");
            self.log(|| format!("SAVEPOINT {name}"));
            self.with_conn(|c| c.execute(&format!("SAVEPOINT {name}"), &[]))?;
            Some(name)
        };
        self.inner.depth.store(depth + 1, Ordering::SeqCst);
        Ok(Transaction {
            db: self,
            savepoint,
            done: false,
            _guard: guard,
        })
    }

    /// Ejecuta `f` en una transaccion: confirma si devuelve `Ok`, deshace si
    /// devuelve `Err` o entra en panico. Se pueden anidar.
    pub fn transaction<T, E: From<DbError>>(&self, f: impl FnOnce(&Database) -> Result<T, E>) -> Result<T, E> {
        let tx = self.begin()?;
        let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| f(self)));
        match result {
            Ok(Ok(value)) => {
                tx.commit()?;
                Ok(value)
            }
            Ok(Err(e)) => {
                tx.rollback()?;
                Err(e)
            }
            Err(panic) => {
                let _ = tx.rollback();
                std::panic::resume_unwind(panic)
            }
        }
    }

    pub fn describe(&self) -> Json {
        crate::obj! {
            "path" => self.inner.path.as_str(),
            "closed" => self.is_closed(),
            "replicas" => self.inner.replicas.as_ref().map_or(0, DatabaseReplicaPool::replica_count),
            "sqlite_version" => crate::sqlite::version(),
        }
    }
}

fn logger_for(debug: bool, logger: Option<Arc<Logger>>) -> Option<Arc<Logger>> {
    if !debug {
        return None;
    }
    Some(logger.unwrap_or_else(|| Arc::new(Logger::console(Level::Info))))
}

/// Transaccion abierta con [`Database::begin`].
pub struct Transaction<'a> {
    db: &'a Database,
    savepoint: Option<String>,
    done: bool,
    _guard: ReGuard<'a>,
}

impl Transaction<'_> {
    fn finish(mut self, commit: bool) -> DbResult<()> {
        self.done = true;
        self.end(commit)
    }

    fn end(&mut self, commit: bool) -> DbResult<()> {
        let db = self.db;
        let depth = db.inner.depth.load(Ordering::SeqCst);
        let result = match (&self.savepoint, commit) {
            (None, true) => {
                db.log(|| "COMMIT".into());
                db.with_conn(|c| match c.execute("COMMIT", &[]) {
                    Ok(_) => Ok(()),
                    Err(e) => {
                        let _ = c.execute("ROLLBACK", &[]);
                        Err(e)
                    }
                })
            }
            (None, false) => {
                db.log(|| "ROLLBACK".into());
                db.with_conn(|c| {
                    if c.in_transaction() {
                        c.execute("ROLLBACK", &[])?;
                    }
                    Ok(())
                })
            }
            (Some(name), true) => {
                db.log(|| format!("RELEASE {name}"));
                db.with_conn(|c| c.execute(&format!("RELEASE SAVEPOINT {name}"), &[]).map(|_| ()))
            }
            (Some(name), false) => {
                db.log(|| format!("ROLLBACK TO {name}"));
                db.with_conn(|c| {
                    c.execute(&format!("ROLLBACK TO SAVEPOINT {name}"), &[])?;
                    c.execute(&format!("RELEASE SAVEPOINT {name}"), &[])?;
                    Ok(())
                })
            }
        };
        let next = if self.savepoint.is_none() {
            0
        } else {
            depth.saturating_sub(1)
        };
        db.inner.depth.store(next, Ordering::SeqCst);
        result
    }

    pub fn commit(self) -> DbResult<()> {
        self.finish(true)
    }

    pub fn rollback(self) -> DbResult<()> {
        self.finish(false)
    }
}

impl Drop for Transaction<'_> {
    fn drop(&mut self) {
        if !self.done {
            self.done = true;
            let _ = self.end(false);
        }
    }
}

// ----------------------------------------------------------------- modelos

/// Un tipo guardado en una tabla. Se implementa con [`model!`](crate::model).
pub trait Model: Sized {
    fn schema() -> Arc<Schema>;
    fn from_row(row: &Row) -> DbResult<Self>;
    /// Valores en el orden de `schema().fields`.
    fn values(&self) -> Vec<Value>;
    fn set_value(&mut self, field: &str, value: &Value) -> DbResult<()>;

    fn create_table(db: &Database) -> DbResult<()> {
        for sql in Self::schema().create_sql(true)? {
            db.execute(&sql, &[])?;
        }
        Ok(())
    }

    fn drop_table(db: &Database) -> DbResult<()> {
        db.execute(&format!("DROP TABLE IF EXISTS {}", Self::schema().quoted_table()), &[])
            .map(|_| ())
    }

    fn objects(db: &Database) -> QuerySet<Self> {
        QuerySet::new(db.clone())
    }

    fn filter(db: &Database, key: &str, value: impl ToSql) -> QuerySet<Self> {
        Self::objects(db).filter(key, value)
    }

    /// La unica fila con `key == value`.
    fn get(db: &Database, key: &str, value: impl ToSql) -> DbResult<Self> {
        Self::objects(db).filter(key, value).get()
    }

    /// Filas de una consulta propia convertidas en modelos.
    fn raw(db: &Database, sql: &str, params: &[Value]) -> DbResult<Vec<Self>> {
        db.fetchall(sql, params)?.iter().map(Self::from_row).collect()
    }

    fn create(db: &Database, mut item: Self) -> DbResult<Self> {
        item.save(db)?;
        Ok(item)
    }

    fn pk_value(&self) -> Option<Value> {
        let schema = Self::schema();
        schema.pk.map(|i| self.values().swap_remove(i))
    }

    /// INSERT, o UPDATE si la clave primaria ya existe. Una clave entera
    /// vacia recibe el rowid nuevo.
    fn save(&mut self, db: &Database) -> DbResult<i64> {
        let schema = Self::schema();
        let table = schema.quoted_table();
        let values = self.values();
        if let Some(pk) = schema.pk {
            if !values[pk].is_null() {
                let pk_name = &schema.fields[pk].name;
                let exists = db.scalar(
                    &format!("SELECT 1 FROM {table} WHERE \"{pk_name}\" = ? LIMIT 1"),
                    &[values[pk].clone()],
                )?;
                if exists.is_some() {
                    let mut sets = Vec::new();
                    let mut params = Vec::new();
                    for (i, f) in schema.fields.iter().enumerate() {
                        if i != pk {
                            sets.push(format!("\"{}\" = ?", f.name));
                            params.push(values[i].clone());
                        }
                    }
                    if sets.is_empty() {
                        return Ok(1);
                    }
                    params.push(values[pk].clone());
                    let sql = format!("UPDATE {table} SET {} WHERE \"{pk_name}\" = ?", sets.join(", "));
                    return Ok(db.execute(&sql, &params)?.rowcount);
                }
            }
        }
        let mut cols = Vec::new();
        let mut params = Vec::new();
        let mut fill_pk = false;
        for (i, f) in schema.fields.iter().enumerate() {
            if f.primary_key && f.kind == FieldKind::Integer && values[i].is_null() {
                fill_pk = true;
                continue;
            }
            cols.push(format!("\"{}\"", f.name));
            params.push(values[i].clone());
        }
        let sql = if cols.is_empty() {
            format!("INSERT INTO {table} DEFAULT VALUES")
        } else {
            let marks = vec!["?"; cols.len()].join(", ");
            format!("INSERT INTO {table} ({}) VALUES ({marks})", cols.join(", "))
        };
        let result = db.execute(&sql, &params)?;
        if fill_pk {
            if let (Some(pk), Some(id)) = (schema.pk_name(), result.lastrowid) {
                self.set_value(pk, &Value::Integer(id))?;
            }
        }
        Ok(1)
    }

    /// Borra la fila por su clave primaria.
    fn delete(&self, db: &Database) -> DbResult<i64> {
        let schema = Self::schema();
        let Some(pk_name) = schema.pk_name() else {
            return Err(DbError::programming("delete() requires a primary key"));
        };
        let pk = self.pk_value().unwrap_or(Value::Null);
        if pk.is_null() {
            return Ok(0);
        }
        let sql = format!("DELETE FROM {} WHERE \"{pk_name}\" = ?", schema.quoted_table());
        Ok(db.execute(&sql, &[pk])?.rowcount)
    }

    /// Los campos como objeto JSON (`to_dict()`).
    fn to_json(&self) -> Json {
        let schema = Self::schema();
        Json::Object(
            schema
                .fields
                .iter()
                .zip(self.values())
                .map(|(f, v)| (f.name.clone(), f.to_json(&v)))
                .collect(),
        )
    }
}

/// Crea las tablas de varios modelos: `create_tables!(db, User, Post)`.
#[macro_export]
macro_rules! create_tables {
    ($db:expr, $($model:ty),+ $(,)?) => {{
        let mut result: $crate::sqlite::DbResult<()> = Ok(());
        $( if result.is_ok() { result = <$model as $crate::orm::Model>::create_table($db); } )+
        result
    }};
}

/// Borra las tablas de varios modelos.
#[macro_export]
macro_rules! drop_tables {
    ($db:expr, $($model:ty),+ $(,)?) => {{
        let mut result: $crate::sqlite::DbResult<()> = Ok(());
        $( if result.is_ok() { result = <$model as $crate::orm::Model>::drop_table($db); } )+
        result
    }};
}

/// Declara un modelo: un `struct` con sus columnas y la implementacion de
/// [`Model`]. La tabla por defecto es el nombre en `snake_case`.
///
/// ```ignore
/// model! {
///     pub struct BlogPost {            // tabla "blog_post"
///         id: Option<i64> = Field::integer().primary_key(),
///         title: String = Field::text().not_null(),
///         tags: Json = Field::json().default_sql("'[]'"),
///     }
/// }
/// ```
#[macro_export]
macro_rules! model {
    (
        $(#[$meta:meta])*
        $vis:vis struct $name:ident $(($table:literal))? {
            $( $(#[$fmeta:meta])* $field:ident : $ty:ty = $def:expr ),* $(,)?
        }
    ) => {
        $(#[$meta])*
        #[derive(Debug, Clone, PartialEq)]
        $vis struct $name {
            $( $(#[$fmeta])* pub $field: $ty ),*
        }

        impl $crate::orm::Model for $name {
            fn schema() -> ::std::sync::Arc<$crate::orm::Schema> {
                static SCHEMA: ::std::sync::OnceLock<::std::sync::Arc<$crate::orm::Schema>> =
                    ::std::sync::OnceLock::new();
                ::std::sync::Arc::clone(SCHEMA.get_or_init(|| {
                    #[allow(unused_mut, unused_assignments)]
                    let mut table = $crate::orm::to_snake_case(stringify!($name));
                    $( table = $table.to_string(); )?
                    let fields: ::std::vec::Vec<$crate::orm::Field> = vec![
                        $( $crate::orm::Field::named($def, stringify!($field)) ),*
                    ];
                    ::std::sync::Arc::new(
                        $crate::orm::Schema::new(stringify!($name), &table, fields)
                            .unwrap_or_else(|e| panic!("invalid model {}: {}", stringify!($name), e)),
                    )
                }))
            }

            fn from_row(row: &$crate::sqlite::Row) -> $crate::sqlite::DbResult<Self> {
                Ok($name { $( $field: $crate::orm::column(row, stringify!($field))? ),* })
            }

            fn values(&self) -> ::std::vec::Vec<$crate::sqlite::Value> {
                vec![ $( $crate::orm::ToSql::to_sql(&self.$field) ),* ]
            }

            fn set_value(&mut self, field: &str, value: &$crate::sqlite::Value) -> $crate::sqlite::DbResult<()> {
                match field {
                    $( stringify!($field) => {
                        self.$field = $crate::orm::FromSql::from_sql(value)?;
                        Ok(())
                    } )*
                    _ => Err($crate::sqlite::DbError::value(format!("Unknown field for {}: {}", stringify!($name), field))),
                }
            }
        }
    };
}

// --------------------------------------------------------------- consultas

/// A que conexion van las lecturas de un [`QuerySet`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DbAlias {
    Default,
    Replica,
}

/// Consulta componible sobre un modelo. Los errores de construccion (campo u
/// operador desconocido) salen al ejecutarla.
pub struct QuerySet<M> {
    db: Database,
    schema: Arc<Schema>,
    where_clauses: Vec<String>,
    params: Vec<Value>,
    order_by: Vec<String>,
    limit: Option<i64>,
    offset: Option<i64>,
    alias: DbAlias,
    error: Option<DbError>,
    _model: PhantomData<fn() -> M>,
}

impl<M> Clone for QuerySet<M> {
    fn clone(&self) -> Self {
        QuerySet {
            db: self.db.clone(),
            schema: Arc::clone(&self.schema),
            where_clauses: self.where_clauses.clone(),
            params: self.params.clone(),
            order_by: self.order_by.clone(),
            limit: self.limit,
            offset: self.offset,
            alias: self.alias,
            error: self.error.clone(),
            _model: PhantomData,
        }
    }
}

enum LookupValue {
    One(Value),
    Many(Vec<Value>),
}

impl<M: Model> QuerySet<M> {
    pub fn new(db: Database) -> QuerySet<M> {
        QuerySet {
            db,
            schema: M::schema(),
            where_clauses: Vec::new(),
            params: Vec::new(),
            order_by: Vec::new(),
            limit: None,
            offset: None,
            alias: DbAlias::Default,
            error: None,
            _model: PhantomData,
        }
    }

    fn fail(mut self, error: DbError) -> Self {
        if self.error.is_none() {
            self.error = Some(error);
        }
        self
    }

    fn column(&self, name: &str) -> DbResult<String> {
        if self.schema.field(name).is_none() {
            return Err(DbError::value(format!(
                "Unknown field for {}: {name}",
                self.schema.model
            )));
        }
        Ok(format!("\"{name}\""))
    }

    fn text_lookup(column: &str, op: &str, text: String) -> (String, Vec<Value>) {
        if let Some(base) = op.strip_prefix('i') {
            let escaped = text.replace('\\', "\\\\").replace('%', "\\%").replace('_', "\\_");
            let pattern = match base {
                "contains" => format!("%{escaped}%"),
                "startswith" => format!("{escaped}%"),
                _ => format!("%{escaped}"),
            };
            return (
                format!("LOWER({column}) LIKE LOWER(?) ESCAPE '\\'"),
                vec![Value::Text(pattern)],
            );
        }
        match op {
            "contains" => (format!("instr({column}, ?) > 0"), vec![Value::Text(text)]),
            "startswith" => (
                format!("substr({column}, 1, length(?)) = ?"),
                vec![Value::Text(text.clone()), Value::Text(text)],
            ),
            _ => (
                format!("substr({column}, length({column}) - length(?) + 1) = ?"),
                vec![Value::Text(text.clone()), Value::Text(text)],
            ),
        }
    }

    fn lookup(&self, key: &str, value: LookupValue) -> DbResult<(String, Vec<Value>)> {
        let (name, op) = key.split_once("__").unwrap_or((key, "eq"));
        let column = self.column(name)?;
        let one = |value: LookupValue| -> DbResult<Value> {
            match value {
                LookupValue::One(v) => Ok(v),
                LookupValue::Many(_) => Err(DbError::value(format!("{op} takes a single value"))),
            }
        };
        let text_of = |v: &Value| match v {
            Value::Text(s) => s.clone(),
            Value::Integer(i) => i.to_string(),
            Value::Real(f) => f.to_string(),
            Value::Null => "None".into(),
            Value::Blob(b) => String::from_utf8_lossy(b).into_owned(),
        };
        Ok(match op {
            "eq" => {
                let v = one(value)?;
                if v.is_null() {
                    (format!("{column} IS NULL"), vec![])
                } else {
                    (format!("{column} = ?"), vec![v])
                }
            }
            "ne" => {
                let v = one(value)?;
                if v.is_null() {
                    (format!("{column} IS NOT NULL"), vec![])
                } else {
                    (format!("{column} != ?"), vec![v])
                }
            }
            "gt" => (format!("{column} > ?"), vec![one(value)?]),
            "gte" => (format!("{column} >= ?"), vec![one(value)?]),
            "lt" => (format!("{column} < ?"), vec![one(value)?]),
            "lte" => (format!("{column} <= ?"), vec![one(value)?]),
            "like" => (format!("{column} LIKE ?"), vec![one(value)?]),
            "ilike" => (format!("LOWER({column}) LIKE LOWER(?)"), vec![one(value)?]),
            "contains" | "icontains" | "startswith" | "istartswith" | "endswith" | "iendswith" => {
                Self::text_lookup(&column, op, text_of(&one(value)?))
            }
            "in" | "not_in" => {
                let values = match value {
                    LookupValue::Many(v) => v,
                    LookupValue::One(v) if v.is_null() => vec![],
                    LookupValue::One(v) => vec![v],
                };
                if values.is_empty() {
                    let always = if op == "in" { "1 = 0" } else { "1 = 1" };
                    (always.to_string(), vec![])
                } else {
                    let marks = vec!["?"; values.len()].join(",");
                    let keyword = if op == "in" { "IN" } else { "NOT IN" };
                    (format!("{column} {keyword} ({marks})"), values)
                }
            }
            "isnull" => {
                let truthy = match one(value)? {
                    Value::Null => false,
                    Value::Integer(i) => i != 0,
                    Value::Real(f) => f != 0.0,
                    Value::Text(s) => !s.is_empty(),
                    Value::Blob(b) => !b.is_empty(),
                };
                if truthy {
                    (format!("{column} IS NULL"), vec![])
                } else {
                    (format!("{column} IS NOT NULL"), vec![])
                }
            }
            other => return Err(DbError::value(format!("Unsupported filter operator: {other}"))),
        })
    }

    fn add_filter(mut self, key: &str, value: LookupValue) -> Self {
        match self.lookup(key, value) {
            Ok((clause, params)) => {
                self.where_clauses.push(clause);
                self.params.extend(params);
                self
            }
            Err(e) => self.fail(e),
        }
    }

    /// `filter("age__gte", 18)`; sin `__op` compara por igualdad.
    pub fn filter(self, key: &str, value: impl ToSql) -> Self {
        self.add_filter(key, LookupValue::One(value.to_sql()))
    }

    /// `filter_in("id__in", [1, 2])` o `"id__not_in"`.
    pub fn filter_in<T: ToSql>(self, key: &str, values: impl IntoIterator<Item = T>) -> Self {
        let key = if key.contains("__") {
            key.to_string()
        } else {
            format!("{key}__in")
        };
        self.add_filter(
            &key,
            LookupValue::Many(values.into_iter().map(|v| v.to_sql()).collect()),
        )
    }

    /// `NOT (a AND b ...)` con los pares dados.
    pub fn exclude(self, pairs: &[(&str, Value)]) -> Self {
        let mut clauses = Vec::new();
        let mut params = Vec::new();
        for (key, value) in pairs {
            match self.lookup(key, LookupValue::One(value.clone())) {
                Ok((c, p)) => {
                    clauses.push(c);
                    params.extend(p);
                }
                Err(e) => return self.fail(e),
            }
        }
        if clauses.is_empty() {
            return self;
        }
        self.where_raw(&format!("NOT ({})", clauses.join(" AND ")), params)
    }

    pub fn where_raw(mut self, clause: &str, params: Vec<Value>) -> Self {
        self.where_clauses.push(format!("({clause})"));
        self.params.extend(params);
        self
    }

    /// `"default"` o `"replica"` (solo lectura).
    pub fn using(self, alias: &str) -> Self {
        match alias.to_ascii_lowercase().as_str() {
            "default" => QuerySet {
                alias: DbAlias::Default,
                ..self
            },
            "replica" => QuerySet {
                alias: DbAlias::Replica,
                ..self
            },
            other => self.fail(DbError::value(format!("Unsupported database alias: {other}"))),
        }
    }

    /// `order_by(&["-created", "name"])`.
    pub fn order_by(mut self, fields: &[&str]) -> Self {
        for item in fields {
            let (name, dir) = if let Some(n) = item.strip_prefix('-') {
                (n, "DESC")
            } else {
                (item.strip_prefix('+').unwrap_or(item), "ASC")
            };
            match self.column(name) {
                Ok(c) => self.order_by.push(format!("{c} {dir}")),
                Err(e) => return self.fail(e),
            }
        }
        self
    }

    pub fn order_by_raw(mut self, clause: &str) -> Self {
        self.order_by.push(clause.to_string());
        self
    }

    pub fn limit(mut self, n: i64) -> Self {
        self.limit = Some(n);
        self
    }

    pub fn offset(mut self, n: i64) -> Self {
        self.offset = Some(n);
        self
    }

    pub fn paginate(self, page: i64, per_page: i64) -> Self {
        let page = page.max(1);
        let per_page = per_page.max(1);
        self.limit(per_page).offset((page - 1) * per_page)
    }

    fn check(&self) -> DbResult<()> {
        match &self.error {
            Some(e) => Err(e.clone()),
            None => Ok(()),
        }
    }

    fn build_select(&self, columns: Option<&str>) -> (String, Vec<Value>) {
        let all;
        let columns = match columns {
            Some(c) => c,
            None => {
                all = self
                    .schema
                    .fields
                    .iter()
                    .map(|f| format!("\"{}\"", f.name))
                    .collect::<Vec<_>>()
                    .join(", ");
                &all
            }
        };
        let mut sql = format!("SELECT {columns} FROM {}", self.schema.quoted_table());
        let mut params = self.params.clone();
        if !self.where_clauses.is_empty() {
            sql.push_str(" WHERE ");
            sql.push_str(&self.where_clauses.join(" AND "));
        }
        if !self.order_by.is_empty() {
            sql.push_str(" ORDER BY ");
            sql.push_str(&self.order_by.join(", "));
        }
        if let Some(l) = self.limit {
            sql.push_str(" LIMIT ?");
            params.push(Value::Integer(l));
        } else if self.offset.is_some() {
            sql.push_str(" LIMIT -1");
        }
        if let Some(o) = self.offset {
            sql.push_str(" OFFSET ?");
            params.push(Value::Integer(o));
        }
        (sql, params)
    }

    fn read(&self, sql: &str, params: &[Value]) -> DbResult<Rows> {
        match self.alias {
            DbAlias::Replica => self.db.read_replica_execute(sql, params),
            DbAlias::Default => self.db.execute(sql, params),
        }
    }

    /// El SQL y los parametros de la consulta (para depurar).
    pub fn sql(&self) -> DbResult<(String, Vec<Value>)> {
        self.check()?;
        Ok(self.build_select(None))
    }

    pub fn all(&self) -> DbResult<Vec<M>> {
        self.check()?;
        let (sql, params) = self.build_select(None);
        self.read(&sql, &params)?.rows.iter().map(M::from_row).collect()
    }

    pub fn first(&self) -> DbResult<Option<M>> {
        self.check()?;
        let (sql, params) = self.clone().limit(1).build_select(None);
        self.read(&sql, &params)?.rows.first().map(M::from_row).transpose()
    }

    /// La unica fila; error si no hay ninguna o hay varias.
    pub fn get(&self) -> DbResult<M> {
        let mut rows = self.clone().limit(2).all()?;
        match rows.len() {
            0 => Err(DbError::new(ErrorKind::Lookup, "No rows found")),
            1 => Ok(rows.remove(0)),
            _ => Err(DbError::new(ErrorKind::Lookup, "Multiple rows found for get()")),
        }
    }

    /// Solo algunas columnas (todas si `fields` esta vacio), como filas.
    pub fn values(&self, fields: &[&str]) -> DbResult<Vec<Row>> {
        self.check()?;
        let names: Vec<String> = if fields.is_empty() {
            self.schema.fields.iter().map(|f| f.name.clone()).collect()
        } else {
            fields.iter().map(|s| s.to_string()).collect()
        };
        let columns = names
            .iter()
            .map(|n| self.column(n))
            .collect::<DbResult<Vec<_>>>()?
            .join(", ");
        let (sql, params) = self.build_select(Some(&columns));
        Ok(self.read(&sql, &params)?.rows)
    }

    fn is_sliced(&self) -> bool {
        self.limit.is_some() || self.offset.is_some()
    }

    fn scalar_i64(&self, sql: &str, params: &[Value]) -> DbResult<i64> {
        Ok(self
            .read(sql, params)?
            .into_first()
            .and_then(|r| r.at(0).and_then(Value::as_i64))
            .unwrap_or(0))
    }

    pub fn count(&self) -> DbResult<i64> {
        self.check()?;
        if self.is_sliced() {
            let (sql, params) = self.build_select(Some("1"));
            return self.scalar_i64(&format!("SELECT COUNT(*) FROM ({sql})"), &params);
        }
        let mut sql = format!("SELECT COUNT(*) FROM {}", self.schema.quoted_table());
        if !self.where_clauses.is_empty() {
            sql.push_str(" WHERE ");
            sql.push_str(&self.where_clauses.join(" AND "));
        }
        self.scalar_i64(&sql, &self.params)
    }

    pub fn exists(&self) -> DbResult<bool> {
        self.check()?;
        let (mut sql, params) = self.build_select(Some("1"));
        if self.is_sliced() {
            sql = format!("SELECT 1 FROM ({sql}) LIMIT 1");
        } else {
            sql.push_str(" LIMIT 1");
        }
        Ok(!self.read(&sql, &params)?.rows.is_empty())
    }

    fn write_target(&self) -> (String, Vec<Value>) {
        if !self.is_sliced() {
            if self.where_clauses.is_empty() {
                return (String::new(), Vec::new());
            }
            return (
                format!(" WHERE {}", self.where_clauses.join(" AND ")),
                self.params.clone(),
            );
        }
        let key = self
            .schema
            .pk_name()
            .map_or_else(|| "rowid".to_string(), |n| format!("\"{n}\""));
        let (sql, params) = self.build_select(Some(&key));
        (format!(" WHERE {key} IN ({sql})"), params)
    }

    fn assert_writable(&self) -> DbResult<()> {
        self.check()?;
        if self.alias == DbAlias::Replica {
            return Err(DbError::programming("Replica querysets are read-only"));
        }
        Ok(())
    }

    /// `update(&[("active", false.into())])`; devuelve las filas cambiadas.
    pub fn update(&self, pairs: &[(&str, Value)]) -> DbResult<i64> {
        self.assert_writable()?;
        if pairs.is_empty() {
            return Ok(0);
        }
        let mut sets = Vec::new();
        let mut params = Vec::new();
        for (key, value) in pairs {
            if self.schema.field(key).is_none() {
                return Err(DbError::value(format!("Unknown field for update: {key}")));
            }
            sets.push(format!("\"{key}\" = ?"));
            params.push(value.clone());
        }
        let (target, target_params) = self.write_target();
        params.extend(target_params);
        let sql = format!("UPDATE {} SET {}{target}", self.schema.quoted_table(), sets.join(", "));
        Ok(self.db.execute(&sql, &params)?.rowcount)
    }

    pub fn delete(&self) -> DbResult<i64> {
        self.assert_writable()?;
        let (target, params) = self.write_target();
        let sql = format!("DELETE FROM {}{target}", self.schema.quoted_table());
        Ok(self.db.execute(&sql, &params)?.rowcount)
    }

    pub fn create(&self, item: M) -> DbResult<M> {
        self.assert_writable()?;
        M::create(&self.db, item)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    model! {
        pub struct UserProfile {
            id: Option<i64> = Field::integer().primary_key().auto_increment(),
            name: String = Field::text().not_null().index(),
            email: Option<String> = Field::text().unique(),
            age: i64 = Field::integer().default(0).check("age >= 0"),
            active: bool = Field::boolean().default(true),
            tags: Json = Field::json(),
            score: f64 = Field::real().default(1.5),
        }
    }

    model! {
        struct Setting("settings") {
            key: String = Field::text().primary_key(),
            value: Option<String> = Field::text(),
        }
    }

    fn user(name: &str, age: i64) -> UserProfile {
        UserProfile {
            id: None,
            name: name.into(),
            email: Some(format!("{}@x.io", name.to_lowercase())),
            age,
            active: true,
            tags: crate::arr!["a"],
            score: 2.0,
        }
    }

    #[test]
    fn helpers() {
        assert_eq!(to_snake_case("UserProfile"), "user_profile");
        assert_eq!(to_snake_case("HTTPServer"), "http_server");
        assert_eq!(to_snake_case("getHTTPResponse2Code"), "get_http_response2_code");
        assert!(validate_identifier("ok_1").is_ok());
        assert!(validate_identifier("1bad").is_err());
        assert!(validate_identifier("a;DROP").is_err());
        assert!(is_write_statement("  -- c\n/* x */ insert into t"));
        assert!(!is_write_statement("SELECT 1"));
        assert_eq!(
            pragma_assignment("cache_size", &(-1000).into()).unwrap(),
            "PRAGMA cache_size=-1000"
        );
        assert_eq!(
            pragma_assignment("journal_mode", &"WAL".into()).unwrap(),
            "PRAGMA journal_mode=WAL"
        );
        assert!(pragma_assignment("x", &"1; DROP".into()).is_err());
        assert!(pragma_assignment("x", &f64::NAN.into()).is_err());
        let ddl = UserProfile::schema().create_sql(true).unwrap();
        assert_eq!(
            ddl[0],
            "CREATE TABLE IF NOT EXISTS \"user_profile\" (\"id\" INTEGER PRIMARY KEY AUTOINCREMENT, \
             \"name\" TEXT NOT NULL, \"email\" TEXT UNIQUE, \"age\" INTEGER CHECK (age >= 0) DEFAULT 0, \
             \"active\" INTEGER DEFAULT 1, \"tags\" TEXT, \"score\" REAL DEFAULT 1.5)"
        );
        assert_eq!(
            ddl[1],
            "CREATE INDEX IF NOT EXISTS \"idx_user_profile_name\" ON \"user_profile\" (\"name\")"
        );
        assert_eq!(Setting::schema().table, "settings");
    }

    #[test]
    fn crud_queries_and_transactions() {
        if !crate::sqlite::available() {
            return;
        }
        let db = Database::memory().unwrap();
        crate::create_tables!(&db, UserProfile, Setting).unwrap();
        for (name, age) in [("Ada", 36), ("Grace", 45), ("Linus", 28), ("Alan_x", 41)] {
            UserProfile::create(&db, user(name, age)).unwrap();
        }
        let q = UserProfile::objects(&db);
        assert_eq!(q.count().unwrap(), 4);
        assert_eq!(q.clone().filter("age__gte", 40).count().unwrap(), 2);
        let names = |qs: QuerySet<UserProfile>| -> Vec<String> {
            qs.order_by(&["name"])
                .all()
                .unwrap()
                .into_iter()
                .map(|u| u.name)
                .collect()
        };
        assert_eq!(
            names(q.clone().filter("name__icontains", "A")),
            ["Ada", "Alan_x", "Grace"]
        );
        // `_` y `%` son literales, no comodines.
        assert_eq!(names(q.clone().filter("name__icontains", "_")), ["Alan_x"]);
        assert_eq!(names(q.clone().filter("name__contains", "A")), ["Ada", "Alan_x"]);
        assert_eq!(names(q.clone().filter("name__endswith", "us")), ["Linus"]);
        assert_eq!(names(q.clone().filter_in("id", [1, 3])), ["Ada", "Linus"]);
        assert_eq!(names(q.clone().filter_in("id__not_in", Vec::<i64>::new())).len(), 4);
        assert_eq!(names(q.clone().filter_in("id", Vec::<i64>::new())).len(), 0);
        assert_eq!(
            names(q.clone().exclude(&[("age__lt", 40.into()), ("name", "Ada".into())])),
            ["Alan_x", "Grace", "Linus"]
        );
        let page: Vec<i64> = q
            .clone()
            .order_by(&["-age"])
            .paginate(2, 2)
            .all()
            .unwrap()
            .iter()
            .map(|u| u.age)
            .collect();
        assert_eq!(page, [36, 28]);
        assert_eq!(q.clone().order_by(&["age"]).limit(3).offset(1).count().unwrap(), 3);
        assert!(q.clone().filter("email__isnull", true).count().unwrap() == 0);

        let mut ada = UserProfile::get(&db, "name", "Ada").unwrap();
        assert_eq!(ada.tags, crate::arr!["a"]);
        assert!(ada.active);
        ada.age = 37;
        ada.tags = crate::obj! { "role" => "admin" };
        assert_eq!(ada.save(&db).unwrap(), 1);
        let again = UserProfile::get(&db, "id", 1).unwrap();
        assert_eq!(again.age, 37);
        assert_eq!(
            again
                .to_json()
                .get("tags")
                .and_then(|t| t.get("role"))
                .and_then(|r| r.as_str()),
            Some("admin")
        );
        assert_eq!(again.to_json().get("active"), Some(&Json::Bool(true)));

        // update/delete limitados afectan solo a las filas seleccionadas.
        let changed = q
            .clone()
            .order_by(&["age"])
            .limit(1)
            .update(&[("active", false.into())])
            .unwrap();
        assert_eq!(changed, 1);
        assert_eq!(q.clone().filter("active", false).get().unwrap().name, "Linus");
        assert_eq!(q.clone().filter("name", "Linus").delete().unwrap(), 1);
        assert_eq!(again.delete(&db).unwrap(), 1);
        assert_eq!(q.count().unwrap(), 2);

        let missing = q.clone().filter("name", "nadie").get().unwrap_err();
        assert_eq!(missing.kind, ErrorKind::Lookup);
        let bad = q.clone().filter("nope", 1).all().unwrap_err();
        assert!(bad.message.contains("Unknown field"));
        let bad_op = q.clone().filter("age__between", 1).count().unwrap_err();
        assert!(bad_op.message.contains("Unsupported filter operator"));
        let dup = UserProfile::create(&db, user("Grace", 1)).unwrap_err();
        assert!(dup.is_integrity());
        let negative = UserProfile::create(&db, user("Neg", -1)).unwrap_err();
        assert!(negative.is_integrity());
        assert!(q.clone().using("replica").delete().is_err());
        assert!(q.clone().using("replica").count().is_ok());

        // Transacciones anidadas: el SAVEPOINT interno se deshace solo.
        let result: DbResult<()> = db.transaction(|db| {
            UserProfile::create(db, user("Tx1", 1))?;
            let inner: DbResult<()> = db.transaction(|db| {
                UserProfile::create(db, user("Tx2", 2))?;
                Err(DbError::value("abort inner"))
            });
            assert!(inner.is_err());
            assert!(db.in_transaction());
            Ok(())
        });
        result.unwrap();
        assert!(!db.in_transaction());
        assert_eq!(q.clone().filter("name__startswith", "Tx").count().unwrap(), 1);
        let rolled: DbResult<()> = db.transaction(|db| {
            UserProfile::create(db, user("Gone", 3))?;
            Err(DbError::value("abort"))
        });
        assert!(rolled.is_err());
        assert!(!q.clone().filter("name", "Gone").exists().unwrap());

        // Clave primaria de texto: save inserta y luego actualiza.
        let mut s = Setting {
            key: "theme".into(),
            value: Some("dark".into()),
        };
        s.save(&db).unwrap();
        s.value = None;
        s.save(&db).unwrap();
        assert_eq!(Setting::get(&db, "key", "theme").unwrap().value, None);

        let n = db
            .executemany(
                "INSERT INTO settings (key, value) VALUES (?, ?)",
                &[crate::params!["a", "1"], crate::params!["b", "2"]],
            )
            .unwrap();
        assert_eq!(n, 2);
        let failed = db.executemany(
            "INSERT INTO settings (key, value) VALUES (?, ?)",
            &[crate::params!["c", "3"], crate::params!["a", "dup"]],
        );
        assert!(failed.is_err());
        assert!(
            Setting::filter(&db, "key", "c").first().unwrap().is_none(),
            "executemany is atomic"
        );
        assert_eq!(db.get_pragma("foreign_keys").unwrap(), Some(Value::Integer(1)));
        db.close();
        assert!(db.execute("SELECT 1", &[]).is_err());
    }
}
