//! IA y analítica básicas desde cero: estadística descriptiva con
//! incertidumbre, conjuntos de datos, capas densas y una red secuencial
//! entrenada con backpropagation para regresión y clasificación.
//!
//! Los resultados son deterministas y reproducibles bit a bit: los pesos se
//! inicializan con un Mersenne Twister MT19937 ([`PyRandom`]), las sumas son
//! compensadas (Neumaier, [`py_sum`]) y `exp`/`log`/`tanh` vienen de la libm.
//! Una red entrenada con `seed=7` termina siempre con los mismos pesos.
//!
//! ```
//! use wsbuilder::ia::{FitOptions, NeuralNetwork};
//! let mut net = NeuralNetwork::new(Some(1), 0.5, "mse", "regression", 0.5).unwrap();
//! net.add_dense(4, Some(1), "tanh").unwrap();
//! net.add_dense(1, None, "linear").unwrap();
//! let x: Vec<Vec<f64>> = (0..8).map(|i| vec![i as f64 / 8.0]).collect();
//! let y: Vec<Vec<f64>> = x.iter().map(|r| vec![2.0 * r[0]]).collect();
//! let history = net.fit(&x, &y, &FitOptions { epochs: 200, ..FitOptions::default() }).unwrap();
//! assert!(history.loss.last().unwrap() < &history.loss[0]);
//! ```

use std::fmt;
use std::path::Path;

use crate::json::Json;
use crate::ndjson_model::{ModelReader, ModelWriter};
use crate::pyrandom::PyRandom;
use crate::tasks::{TaskContext, TaskHandle, TaskManager};
use crate::unicode::py_repr;

pub use crate::ia_audio::{audio_features, load_wav, AudioData};
pub use crate::ia_text::{ByteTokenizer, HashingTextVectorizer};

const EPSILON: f64 = 1e-12;
/// Confianza por defecto (95 %).
pub const DEFAULT_CONFIDENCE: f64 = 0.95;
/// `architecture` de las redes guardadas.
pub const MODEL_ARCHITECTURE: &str = "wsbuilder.dense";

const SUPPORTED_ACTIVATIONS: [&str; 6] = ["leaky_relu", "linear", "relu", "sigmoid", "softmax", "tanh"];
const SUPPORTED_LOSSES: [&str; 3] = ["binary_cross_entropy", "categorical_cross_entropy", "mse"];
const SUPPORTED_TASKS: [&str; 2] = ["classification", "regression"];

/// Error de la IA.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum IaError {
    /// `ValueError`.
    Value(String),
    /// `TypeError`.
    Type(String),
    /// `RuntimeError`.
    Runtime(String),
    /// La tarea se canceló (`TaskCancelledError("Training cancelled")`).
    Cancelled,
}

impl fmt::Display for IaError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            IaError::Value(m) | IaError::Type(m) | IaError::Runtime(m) => f.write_str(m),
            IaError::Cancelled => f.write_str("Training cancelled"),
        }
    }
}

impl std::error::Error for IaError {}

impl From<crate::ndjson_model::ModelFormatError> for IaError {
    fn from(err: crate::ndjson_model::ModelFormatError) -> Self {
        IaError::Value(err.0)
    }
}

/// Resultado de este módulo.
pub type IaResult<T> = Result<T, IaError>;

fn value_err<T>(message: impl Into<String>) -> IaResult<T> {
    Err(IaError::Value(message.into()))
}

fn sorted_list(items: &[&str]) -> String {
    format!("[{}]", items.iter().map(|s| py_repr(s)).collect::<Vec<_>>().join(", "))
}

fn normalize_name(value: &str) -> String {
    crate::unicode::lower(value.trim()).replace(['-', ' '], "_")
}

/// Nombre canónico de una activación (`identity`/`none` son `linear`).
pub fn resolve_activation(name: &str) -> IaResult<&'static str> {
    let normalized = normalize_name(name);
    let resolved = match normalized.as_str() {
        "identity" | "none" => "linear",
        other => other,
    };
    SUPPORTED_ACTIVATIONS
        .iter()
        .find(|a| **a == resolved)
        .copied()
        .ok_or_else(|| {
            IaError::Value(format!(
                "Unsupported activation {}. Supported: {}",
                py_repr(name),
                sorted_list(&SUPPORTED_ACTIVATIONS)
            ))
        })
}

/// Nombre canónico de una pérdida (`bce`, `cross_entropy`... son alias).
pub fn resolve_loss(name: &str) -> IaResult<&'static str> {
    let normalized = normalize_name(name);
    let resolved = match normalized.as_str() {
        "mean_squared_error" | "mse_loss" => "mse",
        "binary_crossentropy" | "bce" => "binary_cross_entropy",
        "categorical_crossentropy" | "cross_entropy" | "cce" => "categorical_cross_entropy",
        other => other,
    };
    SUPPORTED_LOSSES
        .iter()
        .find(|a| **a == resolved)
        .copied()
        .ok_or_else(|| {
            IaError::Value(format!(
                "Unsupported loss {}. Supported: {}",
                py_repr(name),
                sorted_list(&SUPPORTED_LOSSES)
            ))
        })
}

/// `regression` o `classification`.
pub fn resolve_task(name: &str) -> IaResult<&'static str> {
    let normalized = normalize_name(name);
    SUPPORTED_TASKS
        .iter()
        .find(|a| **a == normalized)
        .copied()
        .ok_or_else(|| {
            IaError::Value(format!(
                "Unsupported task {}. Supported: {}",
                py_repr(name),
                sorted_list(&SUPPORTED_TASKS)
            ))
        })
}

// ------------------------------------------------------------ números

/// Suma compensada de Neumaier: casi exacta e independiente de errores de
/// redondeo intermedios.
pub fn py_sum<I: IntoIterator<Item = f64>>(values: I) -> f64 {
    let mut result = 0.0f64;
    let mut compensation = 0.0f64;
    for x in values {
        let t = result + x;
        if result.abs() >= x.abs() {
            compensation += (result - t) + x;
        } else {
            compensation += (x - t) + result;
        }
        result = t;
    }
    if compensation != 0.0 && compensation.is_finite() {
        result += compensation;
    }
    result
}

/// Máximo: el primero de los mayores (compara con `>`).
pub fn py_max(values: &[f64]) -> f64 {
    values
        .iter()
        .skip(1)
        .fold(values[0], |best, &v| if v > best { v } else { best })
}

/// Mínimo: el primero de los menores.
pub fn py_min(values: &[f64]) -> f64 {
    values
        .iter()
        .skip(1)
        .fold(values[0], |best, &v| if v < best { v } else { best })
}

/// Redondeo a entero con mitades al par.
pub fn py_round(value: f64) -> f64 {
    let rounded = value.round();
    if (value - value.trunc()).abs() == 0.5 {
        2.0 * (value / 2.0).round()
    } else {
        rounded
    }
}

/// Inversa de la normal (algoritmo AS241 de Wichura, como
/// `statistics.NormalDist(mu, sigma).inv_cdf(p)`).
#[allow(clippy::excessive_precision, clippy::inconsistent_digit_grouping)]
pub fn normal_inv_cdf(p: f64, mu: f64, sigma: f64) -> IaResult<f64> {
    if p <= 0.0 || p >= 1.0 || p.is_nan() {
        return value_err("p must be in the range 0.0 < p < 1.0");
    }
    let q = p - 0.5;
    if q.abs() <= 0.425 {
        let r = 0.180625 - q * q;
        let num = (((((((2.50908_09287_30122_6727e+3 * r + 3.34305_75583_58812_8105e+4) * r
            + 6.72657_70927_00870_0853e+4)
            * r
            + 4.59219_53931_54987_1457e+4)
            * r
            + 1.37316_93765_50946_1125e+4)
            * r
            + 1.97159_09503_06551_4427e+3)
            * r
            + 1.33141_66789_17843_7745e+2)
            * r
            + 3.38713_28727_96366_6080e+0)
            * q;
        let den = ((((((5.22649_52788_52854_5610e+3 * r + 2.87290_85735_72194_2674e+4) * r
            + 3.93078_95800_09271_0610e+4)
            * r
            + 2.12137_94301_58659_5867e+4)
            * r
            + 5.39419_60214_24751_1077e+3)
            * r
            + 6.87187_00749_20579_0830e+2)
            * r
            + 4.23133_30701_60091_1252e+1)
            * r
            + 1.0;
        let x = num / den;
        return Ok(mu + (x * sigma));
    }
    let r = if q <= 0.0 { p } else { 1.0 - p };
    let mut r = (-r.ln()).sqrt();
    let (num, den);
    if r <= 5.0 {
        r -= 1.6;
        num = ((((((7.74545_01427_83414_07640e-4 * r + 2.27238_44989_26918_45833e-2) * r
            + 2.41780_72517_74506_11770e-1)
            * r
            + 1.27045_82524_52368_38258e+0)
            * r
            + 3.64784_83247_63204_60504e+0)
            * r
            + 5.76949_72214_60691_40550e+0)
            * r
            + 4.63033_78461_56545_29590e+0)
            * r
            + 1.42343_71107_49683_57734e+0;
        den = ((((((1.05075_00716_44416_84324e-9 * r + 5.47593_80849_95344_94600e-4) * r
            + 1.51986_66563_61645_71966e-2)
            * r
            + 1.48103_97642_74800_74590e-1)
            * r
            + 6.89767_33498_51000_04550e-1)
            * r
            + 1.67638_48301_83803_84940e+0)
            * r
            + 2.05319_16266_37758_82187e+0)
            * r
            + 1.0;
    } else {
        r -= 5.0;
        num = ((((((2.01033_43992_92288_13265e-7 * r + 2.71155_55687_43487_57815e-5) * r
            + 1.24266_09473_88078_43860e-3)
            * r
            + 2.65321_89526_57612_30930e-2)
            * r
            + 2.96560_57182_85048_91230e-1)
            * r
            + 1.78482_65399_17291_33580e+0)
            * r
            + 5.46378_49111_64114_36990e+0)
            * r
            + 6.65790_46435_01103_77720e+0;
        den = ((((((2.04426_31033_89939_78564e-15 * r + 1.42151_17583_16445_88870e-7) * r
            + 1.84631_83175_10054_68180e-5)
            * r
            + 7.86869_13114_56132_59100e-4)
            * r
            + 1.48753_61290_85061_48525e-2)
            * r
            + 1.36929_88092_27358_05310e-1)
            * r
            + 5.99832_20655_58879_37690e-1)
            * r
            + 1.0;
    }
    let mut x = num / den;
    if q < 0.0 {
        x = -x;
    }
    Ok(mu + (x * sigma))
}

/// Factor de cobertura `k` de una confianza (1.96 para 0.95).
pub fn coverage_factor(confidence: f64) -> IaResult<f64> {
    if !(0.0 < confidence && confidence < 1.0) {
        return value_err("confidence must be between 0 and 1");
    }
    normal_inv_cdf((1.0 + confidence) / 2.0, 0.0, 1.0)
}

fn mean(values: &[f64]) -> IaResult<f64> {
    if values.is_empty() {
        return value_err("values must not be empty");
    }
    Ok(py_sum(values.iter().copied()) / values.len() as f64)
}

fn variance(values: &[f64], sample: bool) -> IaResult<f64> {
    if values.is_empty() {
        return value_err("values must not be empty");
    }
    if values.len() == 1 {
        return Ok(0.0);
    }
    let mean_value = mean(values)?;
    let total = py_sum(values.iter().map(|v| (v - mean_value) * (v - mean_value)));
    let denominator = if sample { values.len() - 1 } else { values.len() };
    Ok(total / denominator as f64)
}

fn standard_error(values: &[f64]) -> IaResult<f64> {
    Ok(variance(values, true)?.sqrt() / (values.len() as f64).sqrt())
}

fn check_matrix(rows: &[Vec<f64>], label: &str) -> IaResult<()> {
    let Some(first) = rows.first() else {
        return value_err(format!("{label} must not be empty"));
    };
    if first.is_empty() {
        return value_err(format!("{label} rows must not be empty"));
    }
    if rows.iter().any(|row| row.len() != first.len()) {
        return value_err(format!("{label} rows must all have the same length"));
    }
    Ok(())
}

fn check_length(values: &[f64], label: &str, expected: usize) -> IaResult<()> {
    if values.len() != expected {
        return value_err(format!("{label} must have length {expected}, got {}", values.len()));
    }
    Ok(())
}

// ------------------------------------------------------------ resúmenes

/// Resumen estadístico de una lista de valores (`DataSummary`).
#[derive(Clone, Debug, PartialEq)]
pub struct DataSummary {
    pub count: usize,
    pub minimum: f64,
    pub maximum: f64,
    pub mean: f64,
    pub variance: f64,
    pub std_dev: f64,
    pub standard_uncertainty: f64,
    pub coverage_factor: f64,
    pub expanded_uncertainty: f64,
    pub maximum_deviation: f64,
    pub confidence: f64,
}

impl DataSummary {
    /// La incertidumbre expandida.
    pub fn uncertainty(&self) -> f64 {
        self.expanded_uncertainty
    }

    /// Los campos como objeto JSON (`dataclasses.asdict`).
    pub fn to_json(&self) -> Json {
        let mut out = Json::object();
        out.set("count", self.count as i64);
        out.set("minimum", self.minimum);
        out.set("maximum", self.maximum);
        out.set("mean", self.mean);
        out.set("variance", self.variance);
        out.set("std_dev", self.std_dev);
        out.set("standard_uncertainty", self.standard_uncertainty);
        out.set("coverage_factor", self.coverage_factor);
        out.set("expanded_uncertainty", self.expanded_uncertainty);
        out.set("maximum_deviation", self.maximum_deviation);
        out.set("confidence", self.confidence);
        out
    }
}

/// Errores entre valores reales y predichos (`ErrorSummary`).
#[derive(Clone, Debug, PartialEq)]
pub struct ErrorSummary {
    pub count: usize,
    pub mean_error: f64,
    pub mean_absolute_error: f64,
    pub mean_squared_error: f64,
    pub root_mean_squared_error: f64,
    pub variance: f64,
    pub std_dev: f64,
    pub standard_uncertainty: f64,
    pub coverage_factor: f64,
    pub expanded_uncertainty: f64,
    pub maximum_absolute_error: f64,
    pub maximum_permissible_error: f64,
    pub within_permissible_error: bool,
    pub confidence: f64,
}

impl ErrorSummary {
    /// La incertidumbre expandida.
    pub fn uncertainty(&self) -> f64 {
        self.expanded_uncertainty
    }

    /// Los campos como objeto JSON.
    pub fn to_json(&self) -> Json {
        let mut out = Json::object();
        out.set("count", self.count as i64);
        out.set("mean_error", self.mean_error);
        out.set("mean_absolute_error", self.mean_absolute_error);
        out.set("mean_squared_error", self.mean_squared_error);
        out.set("root_mean_squared_error", self.root_mean_squared_error);
        out.set("variance", self.variance);
        out.set("std_dev", self.std_dev);
        out.set("standard_uncertainty", self.standard_uncertainty);
        out.set("coverage_factor", self.coverage_factor);
        out.set("expanded_uncertainty", self.expanded_uncertainty);
        out.set("maximum_absolute_error", self.maximum_absolute_error);
        out.set("maximum_permissible_error", self.maximum_permissible_error);
        out.set("within_permissible_error", self.within_permissible_error);
        out.set("confidence", self.confidence);
        out
    }
}

/// Estadística descriptiva de una secuencia (`describe_data`).
pub fn describe_data(values: &[f64], confidence: f64) -> IaResult<DataSummary> {
    let mean_value = mean(values)?;
    let variance_value = variance(values, true)?;
    let standard_uncertainty = standard_error(values)?;
    let factor = coverage_factor(confidence)?;
    let deviations: Vec<f64> = values.iter().map(|v| (v - mean_value).abs()).collect();
    Ok(DataSummary {
        count: values.len(),
        minimum: py_min(values),
        maximum: py_max(values),
        mean: mean_value,
        variance: variance_value,
        std_dev: variance_value.sqrt(),
        standard_uncertainty,
        coverage_factor: factor,
        expanded_uncertainty: factor * standard_uncertainty,
        maximum_deviation: py_max(&deviations),
        confidence,
    })
}

/// Error medio, desviación, incertidumbre y error máximo permisible
/// (`evaluate_errors`); sin `permissible_error` se usa el error máximo.
pub fn evaluate_errors(
    actual: &[f64],
    predicted: &[f64],
    confidence: f64,
    permissible_error: Option<f64>,
) -> IaResult<ErrorSummary> {
    if actual.len() != predicted.len() {
        return value_err("actual and predicted must have the same length");
    }
    if actual.is_empty() {
        return value_err("actual and predicted must not be empty");
    }
    let errors: Vec<f64> = actual.iter().zip(predicted).map(|(a, p)| p - a).collect();
    let abs_errors: Vec<f64> = errors.iter().map(|e| e.abs()).collect();
    let squared: Vec<f64> = errors.iter().map(|e| e * e).collect();
    let mean_squared_error = mean(&squared)?;
    let variance_value = variance(&errors, true)?;
    let standard_uncertainty = standard_error(&errors)?;
    let factor = coverage_factor(confidence)?;
    let maximum_absolute_error = py_max(&abs_errors);
    let permissible = match permissible_error {
        None => maximum_absolute_error,
        Some(value) if value.is_finite() && value >= 0.0 => value,
        Some(_) => return value_err("permissible_error must be a finite non-negative number"),
    };
    Ok(ErrorSummary {
        count: errors.len(),
        mean_error: mean(&errors)?,
        mean_absolute_error: mean(&abs_errors)?,
        mean_squared_error,
        root_mean_squared_error: mean_squared_error.sqrt(),
        variance: variance_value,
        std_dev: variance_value.sqrt(),
        standard_uncertainty,
        coverage_factor: factor,
        expanded_uncertainty: factor * standard_uncertainty,
        maximum_absolute_error,
        maximum_permissible_error: permissible,
        within_permissible_error: maximum_absolute_error <= permissible,
        confidence,
    })
}

// ------------------------------------------------------------ DataSet

/// Contenedor de datos de entrenamiento y análisis (`DataSet`).
#[derive(Clone, Debug, PartialEq)]
pub struct DataSet {
    /// Entradas (una fila por muestra).
    pub x: Vec<Vec<f64>>,
    /// Salidas esperadas, si las hay.
    pub y: Option<Vec<Vec<f64>>>,
}

impl DataSet {
    /// Valida las matrices (no vacías, filas del mismo ancho, mismas muestras).
    pub fn new(x: Vec<Vec<f64>>, y: Option<Vec<Vec<f64>>>) -> IaResult<DataSet> {
        check_matrix(&x, "X")?;
        if let Some(y) = &y {
            check_matrix(y, "Y")?;
            if y.len() != x.len() {
                return value_err("X and Y must have the same number of samples");
            }
        }
        Ok(DataSet { x, y })
    }

    /// Número de muestras.
    pub fn len(&self) -> usize {
        self.x.len()
    }

    /// `true` si no hay muestras (nunca tras [`new`](Self::new)).
    pub fn is_empty(&self) -> bool {
        self.x.is_empty()
    }

    /// Número de muestras.
    pub fn sample_count(&self) -> usize {
        self.x.len()
    }

    /// Ancho de las entradas.
    pub fn feature_count(&self) -> usize {
        self.x.first().map(Vec::len).unwrap_or(0)
    }

    /// Ancho de las salidas (0 sin salidas).
    pub fn target_count(&self) -> usize {
        self.y.as_ref().and_then(|y| y.first()).map(Vec::len).unwrap_or(0)
    }

    fn pick(&self, indices: &[usize]) -> DataSet {
        DataSet {
            x: indices.iter().map(|&i| self.x[i].clone()).collect(),
            y: self.y.as_ref().map(|y| indices.iter().map(|&i| y[i].clone()).collect()),
        }
    }

    /// Copia barajada con `random.Random(seed)`.
    pub fn shuffle(&self, seed: Option<u64>) -> DataSet {
        let mut indices: Vec<usize> = (0..self.len()).collect();
        PyRandom::new(seed).shuffle(&mut indices);
        self.pick(&indices)
    }

    /// Divide en entrenamiento y prueba.
    pub fn split(&self, train_ratio: f64, shuffle: bool, seed: Option<u64>) -> IaResult<(DataSet, DataSet)> {
        if !(0.0 < train_ratio && train_ratio < 1.0) {
            return value_err("train_ratio must be between 0 and 1");
        }
        if self.len() < 2 {
            return value_err("split requires at least two samples");
        }
        let dataset = if shuffle { self.shuffle(seed) } else { self.clone() };
        let count = dataset.len();
        let split = (py_round(count as f64 * train_ratio) as usize).clamp(1, count - 1);
        let train: Vec<usize> = (0..split).collect();
        let test: Vec<usize> = (split..count).collect();
        Ok((dataset.pick(&train), dataset.pick(&test)))
    }

    /// Mini-lotes como nuevos `DataSet`.
    pub fn batches(&self, batch_size: usize, shuffle: bool, seed: Option<u64>) -> IaResult<Vec<DataSet>> {
        if batch_size == 0 {
            return value_err("batch_size must be a positive integer");
        }
        let mut indices: Vec<usize> = (0..self.len()).collect();
        if shuffle {
            PyRandom::new(seed).shuffle(&mut indices);
        }
        Ok(indices.chunks(batch_size).map(|chunk| self.pick(chunk)).collect())
    }

    fn describe_columns(rows: &[Vec<f64>], confidence: f64) -> IaResult<Vec<DataSummary>> {
        let width = rows.first().map(Vec::len).unwrap_or(0);
        (0..width)
            .map(|c| describe_data(&rows.iter().map(|r| r[c]).collect::<Vec<_>>(), confidence))
            .collect()
    }

    /// Estadística por columna de las entradas.
    pub fn describe_features(&self, confidence: f64) -> IaResult<Vec<DataSummary>> {
        DataSet::describe_columns(&self.x, confidence)
    }

    /// Estadística por columna de las salidas.
    pub fn describe_targets(&self, confidence: f64) -> IaResult<Vec<DataSummary>> {
        match &self.y {
            Some(y) => DataSet::describe_columns(y, confidence),
            None => value_err("This dataset does not contain targets"),
        }
    }

    /// Copia estandarizada (media 0, desviación 1) y las estadísticas usadas.
    pub fn standardize(&self, epsilon: f64) -> IaResult<(DataSet, Vec<DataSummary>)> {
        let stats = self.describe_features(DEFAULT_CONFIDENCE)?;
        let x = self
            .x
            .iter()
            .map(|row| {
                row.iter()
                    .enumerate()
                    .map(|(i, v)| {
                        let std = stats[i].std_dev;
                        (v - stats[i].mean) / if std > epsilon { std } else { 1.0 }
                    })
                    .collect()
            })
            .collect();
        Ok((DataSet { x, y: self.y.clone() }, stats))
    }

    /// Copia con cada columna escalada a `[low, high]`.
    pub fn normalize_min_max(&self, low: f64, high: f64) -> IaResult<(DataSet, Vec<DataSummary>)> {
        if high <= low {
            return value_err("high must be greater than low");
        }
        let stats = self.describe_features(DEFAULT_CONFIDENCE)?;
        let x = self
            .x
            .iter()
            .map(|row| {
                row.iter()
                    .enumerate()
                    .map(|(i, v)| {
                        let (min, max) = (stats[i].minimum, stats[i].maximum);
                        if max == min {
                            low
                        } else {
                            low + (v - min) * (high - low) / (max - min)
                        }
                    })
                    .collect()
            })
            .collect();
        Ok((DataSet { x, y: self.y.clone() }, stats))
    }
}

impl fmt::Display for DataSet {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "DataSet(samples={}, features={}, targets={})",
            self.sample_count(),
            self.feature_count(),
            self.target_count()
        )
    }
}

// ------------------------------------------------------------ activaciones

fn sigmoid(x: f64) -> f64 {
    if x >= 0.0 {
        1.0 / (1.0 + (-x).exp())
    } else {
        let e = x.exp();
        e / (1.0 + e)
    }
}

fn softmax(values: &[f64]) -> Vec<f64> {
    let peak = py_max(values);
    let exps: Vec<f64> = values.iter().map(|v| (v - peak).exp()).collect();
    let total = py_sum(exps.iter().copied());
    if total == 0.0 {
        return vec![1.0 / values.len() as f64; values.len()];
    }
    exps.iter().map(|v| v / total).collect()
}

fn activate(values: &[f64], activation: &str) -> Vec<f64> {
    match activation {
        "sigmoid" => values.iter().map(|&v| sigmoid(v)).collect(),
        "tanh" => values.iter().map(|v| v.tanh()).collect(),
        "relu" => values.iter().map(|&v| if v > 0.0 { v } else { 0.0 }).collect(),
        "leaky_relu" => values.iter().map(|&v| if v > 0.0 { v } else { 0.01 * v }).collect(),
        "softmax" => softmax(values),
        _ => values.to_vec(),
    }
}

fn activation_derivative(activation: &str, z: &[f64], output: &[f64]) -> IaResult<Vec<f64>> {
    Ok(match activation {
        "sigmoid" => output.iter().map(|o| o * (1.0 - o)).collect(),
        "tanh" => output.iter().map(|o| 1.0 - o * o).collect(),
        "relu" => z.iter().map(|&v| if v > 0.0 { 1.0 } else { 0.0 }).collect(),
        "leaky_relu" => z.iter().map(|&v| if v > 0.0 { 1.0 } else { 0.01 }).collect(),
        "softmax" => return value_err("softmax derivative is only supported with categorical_cross_entropy"),
        _ => vec![1.0; z.len()],
    })
}

fn activation_backward(activation: &str, z: &[f64], output: &[f64], grad: &[f64]) -> IaResult<Vec<f64>> {
    if activation == "softmax" {
        let weighted = py_sum(grad.iter().zip(output).map(|(g, o)| g * o));
        return Ok(output.iter().zip(grad).map(|(o, g)| o * (g - weighted)).collect());
    }
    let derivative = activation_derivative(activation, z, output)?;
    Ok(grad.iter().zip(&derivative).map(|(g, d)| g * d).collect())
}

fn clip(value: f64, low: f64, high: f64) -> f64 {
    if value < low {
        low
    } else if value > high {
        high
    } else {
        value
    }
}

fn loss_value(prediction: &[f64], target: &[f64], loss: &str) -> IaResult<f64> {
    if prediction.len() != target.len() {
        return value_err("prediction and target must have the same length");
    }
    let size = prediction.len().max(1) as f64;
    Ok(match loss {
        "mse" => py_sum(prediction.iter().zip(target).map(|(p, r)| (p - r) * (p - r))) / size,
        "binary_cross_entropy" => {
            let mut total = 0.0;
            for (p, r) in prediction.iter().zip(target) {
                let c = clip(*p, EPSILON, 1.0 - EPSILON);
                total += -(r * c.ln() + (1.0 - r) * (1.0 - c).ln());
            }
            total / size
        }
        _ => {
            let mut total = 0.0;
            for (p, r) in prediction.iter().zip(target) {
                if *r != 0.0 {
                    total += -(r * clip(*p, EPSILON, 1.0).ln());
                }
            }
            total
        }
    })
}

// ------------------------------------------------------------ capas

/// Capa densa totalmente conectada (`DenseLayer`).
#[derive(Clone, Debug)]
pub struct DenseLayer {
    pub input_size: usize,
    pub output_size: usize,
    pub activation: String,
    /// `output_size` filas de `input_size` pesos.
    pub weights: Vec<Vec<f64>>,
    pub biases: Vec<f64>,
    cache_input: Vec<f64>,
    cache_z: Vec<f64>,
    cache_output: Vec<f64>,
}

impl DenseLayer {
    /// Inicializa los pesos con `rng.uniform(-l, l)` fila a fila: `l =
    /// sqrt(2/in)` para ReLU y `sqrt(6/(in+out))` para el resto; sesgos a 0.
    pub fn new(input_size: usize, output_size: usize, activation: &str, rng: &mut PyRandom) -> IaResult<DenseLayer> {
        if input_size == 0 || output_size == 0 {
            return value_err("input_size and output_size must be positive integers");
        }
        let activation = resolve_activation(activation)?.to_string();
        let limit = if activation == "relu" || activation == "leaky_relu" {
            (2.0 / input_size as f64).sqrt()
        } else {
            (6.0 / (input_size + output_size) as f64).sqrt()
        };
        let weights = (0..output_size)
            .map(|_| (0..input_size).map(|_| rng.uniform(-limit, limit)).collect())
            .collect();
        Ok(DenseLayer {
            input_size,
            output_size,
            activation,
            weights,
            biases: vec![0.0; output_size],
            cache_input: Vec::new(),
            cache_z: Vec::new(),
            cache_output: Vec::new(),
        })
    }

    /// Propaga una entrada (y la guarda para el entrenamiento).
    pub fn forward(&mut self, inputs: &[f64]) -> IaResult<Vec<f64>> {
        check_length(inputs, "inputs", self.input_size)?;
        self.cache_input = inputs.to_vec();
        self.cache_z = self
            .weights
            .iter()
            .zip(&self.biases)
            .map(|(row, bias)| py_sum(row.iter().zip(inputs).map(|(w, x)| w * x)) + bias)
            .collect();
        self.cache_output = activate(&self.cache_z, &self.activation);
        Ok(self.cache_output.clone())
    }

    /// `W^T @ grad`.
    fn grad_input(&self, grad: &[f64]) -> Vec<f64> {
        (0..self.input_size)
            .map(|c| py_sum(self.weights.iter().zip(grad).map(|(row, g)| row[c] * g)))
            .collect()
    }

    fn accumulate(&self, grad_z: &[f64], weights: &mut [Vec<f64>], biases: &mut [f64]) {
        for (row_index, &grad) in grad_z.iter().enumerate() {
            biases[row_index] += grad;
            for (total, value) in weights[row_index].iter_mut().zip(&self.cache_input) {
                *total += grad * value;
            }
        }
    }

    /// Gradientes de una salida: `(entrada, pesos, sesgos)`.
    #[allow(clippy::type_complexity)]
    pub fn gradients(&self, grad_z: &[f64]) -> IaResult<(Vec<f64>, Vec<Vec<f64>>, Vec<f64>)> {
        if self.cache_z.is_empty() {
            return Err(IaError::Runtime("forward() must be called before gradients()".into()));
        }
        check_length(grad_z, "grad_z", self.output_size)?;
        let grad_weights = grad_z
            .iter()
            .map(|g| self.cache_input.iter().map(|x| g * x).collect())
            .collect();
        Ok((self.grad_input(grad_z), grad_weights, grad_z.to_vec()))
    }

    /// `w -= scale * g` y `b -= scale * gb`.
    pub fn apply_gradients(&mut self, grad_weights: &[Vec<f64>], grad_biases: &[f64], scale: f64) -> IaResult<()> {
        if grad_weights.len() != self.output_size || grad_biases.len() != self.output_size {
            return value_err("gradient shapes do not match the layer shape");
        }
        for (row, (grad_row, grad_bias)) in grad_weights.iter().zip(grad_biases).enumerate() {
            for (w, g) in self.weights[row].iter_mut().zip(grad_row) {
                *w -= scale * g;
            }
            self.biases[row] -= scale * grad_bias;
        }
        Ok(())
    }
}

impl fmt::Display for DenseLayer {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "DenseLayer(input_size={}, output_size={}, activation={})",
            self.input_size,
            self.output_size,
            py_repr(&self.activation)
        )
    }
}

// ------------------------------------------------------------ red

/// Opciones de [`NeuralNetwork::fit`].
#[derive(Clone)]
pub struct FitOptions<'a> {
    /// Épocas (por defecto 1000).
    pub epochs: usize,
    /// Tasa de aprendizaje; `None` usa la de la red.
    pub learning_rate: Option<f64>,
    /// Tamaño del lote; `None` usa todas las muestras.
    pub batch_size: Option<usize>,
    /// Baraja las muestras en cada época con el generador de la red.
    pub shuffle: bool,
    /// Tarea en segundo plano cuya cancelación detiene el entrenamiento.
    pub task: Option<&'a TaskContext>,
}

impl Default for FitOptions<'_> {
    fn default() -> Self {
        FitOptions {
            epochs: 1000,
            learning_rate: None,
            batch_size: None,
            shuffle: true,
            task: None,
        }
    }
}

/// Historial de entrenamiento: pérdida media por época.
#[derive(Clone, Debug, PartialEq)]
pub struct History {
    pub loss: Vec<f64>,
}

impl History {
    /// `{"loss": [...]}`.
    pub fn to_json(&self) -> Json {
        let mut out = Json::object();
        out.set("loss", Json::Array(self.loss.iter().map(|&v| Json::Float(v)).collect()));
        out
    }
}

/// Red secuencial de capas densas (`NeuralNetwork`).
#[derive(Clone, Debug)]
pub struct NeuralNetwork {
    rng: PyRandom,
    pub learning_rate: f64,
    pub loss: String,
    pub task: String,
    pub classification_threshold: f64,
    pub layers: Vec<DenseLayer>,
    class_labels: Option<Vec<Json>>,
    calibration: Option<Vec<ErrorSummary>>,
}

pub(crate) fn check_cancelled(task: Option<&TaskContext>) -> IaResult<()> {
    match task {
        Some(ctx) if ctx.cancelled() => Err(IaError::Cancelled),
        _ => Ok(()),
    }
}

impl NeuralNetwork {
    /// Red vacía; `seed` fija los pesos iniciales y el barajado.
    pub fn new(
        seed: Option<u64>,
        learning_rate: f64,
        loss: &str,
        task: &str,
        classification_threshold: f64,
    ) -> IaResult<NeuralNetwork> {
        Ok(NeuralNetwork {
            rng: PyRandom::new(seed),
            learning_rate,
            loss: resolve_loss(loss)?.to_string(),
            task: resolve_task(task)?.to_string(),
            classification_threshold,
            layers: Vec::new(),
            class_labels: None,
            calibration: None,
        })
    }

    /// Red con los valores por defecto (lr 0.1, mse, regresión).
    pub fn with_seed(seed: Option<u64>) -> NeuralNetwork {
        NeuralNetwork::new(seed, 0.1, "mse", "regression", 0.5).expect("default network")
    }

    /// Entradas de la primera capa.
    pub fn input_size(&self) -> Option<usize> {
        self.layers.first().map(|l| l.input_size)
    }

    /// Salidas de la última capa.
    pub fn output_size(&self) -> Option<usize> {
        self.layers.last().map(|l| l.output_size)
    }

    /// Etiquetas de clase de la clasificación.
    pub fn class_labels(&self) -> Option<&[Json]> {
        self.class_labels.as_deref()
    }

    /// Resumen de texto de la red.
    pub fn summary(&self) -> String {
        let mut lines = vec![
            format!(
                "NeuralNetwork(loss={}, task={}, learning_rate={})",
                py_repr(&self.loss),
                py_repr(&self.task),
                crate::json::py_float_repr(self.learning_rate)
            ),
            format!("layers={}", self.layers.len()),
        ];
        for (index, layer) in self.layers.iter().enumerate() {
            lines.push(format!(
                "  {index}: Dense({} -> {}, activation={})",
                layer.input_size, layer.output_size, layer.activation
            ));
        }
        lines.join("\n")
    }

    /// Añade una capa densa; `input_size` es obligatorio en la primera.
    pub fn add_dense(
        &mut self,
        units: usize,
        input_size: Option<usize>,
        activation: &str,
    ) -> IaResult<&mut DenseLayer> {
        if units == 0 {
            return value_err("units must be a positive integer");
        }
        let input = match (self.layers.last(), input_size) {
            (None, None) => return value_err("input_size is required for the first layer"),
            (None, Some(size)) => size,
            (Some(last), None) => last.output_size,
            (Some(last), Some(size)) if size != last.output_size => {
                return value_err(format!("input_size must be {} for this layer", last.output_size));
            }
            (Some(_), Some(size)) => size,
        };
        let layer = DenseLayer::new(input, units, activation, &mut self.rng)?;
        self.layers.push(layer);
        Ok(self.layers.last_mut().expect("layer just added"))
    }

    /// El modelo NDJSON de la red: `blk.N.weight` (`[salidas, entradas]`) y
    /// `blk.N.bias`; `dtype` es `F64` (exacto), `F32` o `F16`.
    pub fn to_model(&self, dtype: &str, name: Option<&str>) -> IaResult<ModelWriter> {
        if self.layers.is_empty() {
            return value_err("the network has no layers to save");
        }
        let mut writer = ModelWriter::new(Some(MODEL_ARCHITECTURE), name);
        writer.add_metadata("loss", self.loss.as_str())?;
        writer.add_metadata("task", self.task.as_str())?;
        writer.add_metadata("learning_rate", self.learning_rate)?;
        writer.add_metadata("classification_threshold", self.classification_threshold)?;
        writer.add_metadata("layer_count", self.layers.len() as i64)?;
        writer.add_metadata(
            "activations",
            Json::Array(self.layers.iter().map(|l| Json::from(l.activation.as_str())).collect()),
        )?;
        if let Some(labels) = &self.class_labels {
            writer.add_metadata("class_labels", Json::Array(labels.clone()))?;
        }
        for (index, layer) in self.layers.iter().enumerate() {
            let flat: Vec<f64> = layer.weights.iter().flatten().copied().collect();
            writer.add_tensor(
                &format!("blk.{index}.weight"),
                &flat,
                Some(&[layer.output_size, layer.input_size]),
                dtype,
                "json",
            )?;
            writer.add_tensor(
                &format!("blk.{index}.bias"),
                &layer.biases,
                Some(&[layer.output_size]),
                dtype,
                "json",
            )?;
        }
        Ok(writer)
    }

    /// Escribe la red en un fichero NDJSON de forma atómica.
    pub fn save(&self, path: impl AsRef<Path>, dtype: &str, name: Option<&str>) -> IaResult<()> {
        self.to_model(dtype, name)?.write(path)?;
        Ok(())
    }

    /// Lee una red escrita por [`save`](Self::save).
    pub fn load(path: impl AsRef<Path>, seed: Option<u64>) -> IaResult<NeuralNetwork> {
        let reader = ModelReader::open(path)?;
        if reader.architecture() != Some(MODEL_ARCHITECTURE) {
            let shown = reader.architecture().map(py_repr).unwrap_or_else(|| "None".into());
            return value_err(format!("not a wsbuilder network (architecture {shown})"));
        }
        let meta = &reader.metadata;
        let number = |key: &str, default: f64| meta.get(key).and_then(Json::as_f64).unwrap_or(default);
        let text = |key: &str, default: &str| meta.get(key).and_then(Json::as_str).unwrap_or(default).to_string();
        let mut network = NeuralNetwork::new(
            seed,
            number("learning_rate", 0.1),
            &text("loss", "mse"),
            &text("task", "regression"),
            number("classification_threshold", 0.5),
        )?;
        let activations: Vec<String> = meta
            .get("activations")
            .and_then(Json::as_array)
            .map(|items| items.iter().map(|a| a.as_str().unwrap_or("").to_string()).collect())
            .unwrap_or_default();
        let count = meta
            .get("layer_count")
            .and_then(Json::as_i64)
            .map(|c| c as usize)
            .unwrap_or(activations.len());
        if activations.len() != count {
            return value_err("layer_count does not match the activations");
        }
        for (index, activation) in activations.iter().enumerate() {
            let weight = reader.tensor(&format!("blk.{index}.weight"))?;
            let bias = reader.tensor(&format!("blk.{index}.bias"))?;
            if weight.shape.len() != 2 || bias.shape != [weight.shape[0]] {
                return value_err(format!("layer {index} has inconsistent shapes"));
            }
            let (outputs, inputs) = (weight.shape[0], weight.shape[1]);
            let rows = weight.rows()?;
            let biases = bias.values()?;
            let layer = network.add_dense(outputs, Some(inputs), activation)?;
            layer.weights = rows;
            layer.biases = biases;
        }
        if let Some(Json::Array(labels)) = meta.get("class_labels") {
            network.class_labels = Some(labels.clone());
        }
        Ok(network)
    }

    /// Salida de la red para una entrada.
    pub fn forward(&mut self, inputs: &[f64]) -> IaResult<Vec<f64>> {
        let Some(first) = self.layers.first() else {
            return Err(IaError::Runtime("The network has no layers".into()));
        };
        check_length(inputs, "inputs", first.input_size)?;
        let mut vector = inputs.to_vec();
        for layer in &mut self.layers {
            vector = layer.forward(&vector)?;
        }
        Ok(vector)
    }

    /// Igual que [`forward`](Self::forward).
    pub fn predict(&mut self, inputs: &[f64]) -> IaResult<Vec<f64>> {
        self.forward(inputs)
    }

    /// Probabilidades (la salida de la red).
    pub fn predict_proba(&mut self, inputs: &[f64]) -> IaResult<Vec<f64>> {
        self.forward(inputs)
    }

    /// Índice de la clase predicha (umbral con una salida, máximo con varias).
    pub fn predict_class_index(&mut self, inputs: &[f64], threshold: Option<f64>) -> IaResult<usize> {
        let probabilities = self.predict_proba(inputs)?;
        if probabilities.is_empty() {
            return Err(IaError::Runtime("The network produced no outputs".into()));
        }
        let threshold = threshold.unwrap_or(self.classification_threshold);
        if probabilities.len() == 1 {
            return Ok(usize::from(probabilities[0] >= threshold));
        }
        let mut best = 0;
        for (index, value) in probabilities.iter().enumerate().skip(1) {
            if *value > probabilities[best] {
                best = index;
            }
        }
        Ok(best)
    }

    /// Clase predicha: su etiqueta si se entrenó con etiquetas, si no su índice.
    pub fn predict_class(&mut self, inputs: &[f64], threshold: Option<f64>) -> IaResult<Json> {
        let index = self.predict_class_index(inputs, threshold)?;
        Ok(match &self.class_labels {
            Some(labels) if labels.len() > index => labels[index].clone(),
            _ => Json::Int(index as i64),
        })
    }

    /// Predicción de varias muestras.
    pub fn predict_batch(&mut self, samples: &[Vec<f64>]) -> IaResult<Vec<Vec<f64>>> {
        samples.iter().map(|s| self.predict(s)).collect()
    }

    fn validate_training_setup(&self, x: &[Vec<f64>], y: &[Vec<f64>]) -> IaResult<()> {
        let (Some(first), Some(last)) = (self.layers.first(), self.layers.last()) else {
            return Err(IaError::Runtime("The network has no layers".into()));
        };
        check_matrix(x, "X")?;
        check_matrix(y, "Y")?;
        if x.len() != y.len() {
            return value_err("X and Y must have the same number of samples");
        }
        if x[0].len() != first.input_size {
            return value_err(format!("X samples must have length {}", first.input_size));
        }
        if y[0].len() != last.output_size {
            return value_err(format!("Y samples must have length {}", last.output_size));
        }
        if self.layers[..self.layers.len() - 1]
            .iter()
            .any(|l| l.activation == "softmax")
        {
            return value_err("softmax is only supported on the output layer");
        }
        if self.loss == "binary_cross_entropy" && last.activation != "sigmoid" {
            return value_err("binary_cross_entropy requires a sigmoid output layer");
        }
        if self.loss == "categorical_cross_entropy" && last.activation != "softmax" {
            return value_err("categorical_cross_entropy requires a softmax output layer");
        }
        Ok(())
    }

    fn output_gradient(&self, prediction: &[f64], target: &[f64]) -> Vec<f64> {
        let size = prediction.len().max(1) as f64;
        prediction
            .iter()
            .zip(target)
            .map(|(p, r)| match self.loss.as_str() {
                "mse" => 2.0 * (p - r) / size,
                "binary_cross_entropy" => (p - r) / size,
                _ => p - r,
            })
            .collect()
    }

    /// Pérdida media sobre un conjunto.
    pub fn evaluate(&mut self, x: &[Vec<f64>], y: &[Vec<f64>]) -> IaResult<f64> {
        self.validate_training_setup(x, y)?;
        let mut total = 0.0;
        for (inputs, target) in x.iter().zip(y) {
            let prediction = self.predict(inputs)?;
            total += loss_value(&prediction, target, &self.loss)?;
        }
        Ok(total / x.len() as f64)
    }

    /// Entrena con descenso de gradiente por lotes y devuelve la pérdida por
    /// época; al terminar calcula la calibración (errores e incertidumbre).
    pub fn fit(&mut self, x: &[Vec<f64>], y: &[Vec<f64>], options: &FitOptions<'_>) -> IaResult<History> {
        if options.epochs == 0 {
            return value_err("epochs must be a positive integer");
        }
        let learning_rate = options.learning_rate.unwrap_or(self.learning_rate);
        if learning_rate.is_nan() || learning_rate <= 0.0 {
            return value_err("learning_rate must be positive");
        }
        self.validate_training_setup(x, y)?;
        let sample_count = x.len();
        let batch_size = options.batch_size.unwrap_or(sample_count);
        if batch_size == 0 {
            return value_err("batch_size must be a positive integer");
        }
        let batch_size = batch_size.min(sample_count);
        let mut history = History {
            loss: Vec::with_capacity(options.epochs),
        };
        let mut indices: Vec<usize> = (0..sample_count).collect();
        let layer_count = self.layers.len();
        for _ in 0..options.epochs {
            check_cancelled(options.task)?;
            if options.shuffle && sample_count > 1 {
                self.rng.shuffle(&mut indices);
            }
            let mut epoch_loss = 0.0;
            for batch in indices.chunks(batch_size) {
                check_cancelled(options.task)?;
                let mut batch_weights: Vec<Vec<Vec<f64>>> = self
                    .layers
                    .iter()
                    .map(|l| vec![vec![0.0; l.input_size]; l.output_size])
                    .collect();
                let mut batch_biases: Vec<Vec<f64>> = self.layers.iter().map(|l| vec![0.0; l.output_size]).collect();
                for &sample in batch {
                    let prediction = self.forward(&x[sample])?;
                    let target = &y[sample];
                    epoch_loss += loss_value(&prediction, target, &self.loss)?;
                    let mut grad = self.output_gradient(&prediction, target);
                    if self.loss == "mse" {
                        let output = &self.layers[layer_count - 1];
                        grad = activation_backward(&output.activation, &output.cache_z, &output.cache_output, &grad)?;
                    }
                    for index in (0..layer_count).rev() {
                        let layer = &self.layers[index];
                        layer.accumulate(&grad, &mut batch_weights[index], &mut batch_biases[index]);
                        if index > 0 {
                            let grad_input = layer.grad_input(&grad);
                            let previous = &self.layers[index - 1];
                            let derivative =
                                activation_derivative(&previous.activation, &previous.cache_z, &previous.cache_output)?;
                            grad = grad_input.iter().zip(&derivative).map(|(g, d)| g * d).collect();
                        }
                    }
                }
                let scale = learning_rate / batch.len() as f64;
                for (index, layer) in self.layers.iter_mut().enumerate() {
                    layer.apply_gradients(&batch_weights[index], &batch_biases[index], scale)?;
                }
                check_cancelled(options.task)?;
            }
            history.loss.push(epoch_loss / sample_count as f64);
        }
        self.update_calibration(x, y)?;
        Ok(history)
    }

    /// [`fit`](Self::fit) con un `DataSet` que tiene salidas.
    pub fn fit_dataset(&mut self, data: &DataSet, options: &FitOptions<'_>) -> IaResult<History> {
        match &data.y {
            Some(y) => self.fit(&data.x, y, options),
            None => value_err("The dataset does not contain targets"),
        }
    }

    /// Entrena para clasificación binaria (una salida sigmoide) o multiclase
    /// (una salida por clase). `classes` fija el orden; por defecto, el de
    /// aparición en `labels`.
    pub fn fit_classification(
        &mut self,
        x: &[Vec<f64>],
        labels: &[Json],
        classes: Option<&[Json]>,
        options: &FitOptions<'_>,
    ) -> IaResult<History> {
        check_matrix(x, "X")?;
        if x.len() != labels.len() {
            return value_err("X and labels must have the same number of samples");
        }
        let classes: Vec<Json> = match classes {
            Some(c) => c.to_vec(),
            None => {
                let mut found: Vec<Json> = Vec::new();
                for label in labels {
                    if !found.contains(label) {
                        found.push(label.clone());
                    }
                }
                found
            }
        };
        if classes.len() < 2 {
            return value_err("classification requires at least two classes");
        }
        if classes.iter().enumerate().any(|(i, c)| classes[..i].contains(c)) {
            return value_err("classes must be unique");
        }
        for label in labels {
            if !classes.contains(label) {
                return value_err(format!("Unknown classification label: {}", json_repr(label)));
            }
        }
        self.task = "classification".into();
        self.class_labels = Some(classes.clone());
        let index_of = |label: &Json| classes.iter().position(|c| c == label).unwrap_or(0);
        let y: Vec<Vec<f64>> = if self.output_size() == Some(1) {
            if classes.len() != 2 {
                return value_err("binary classification with one output requires exactly two classes");
            }
            labels
                .iter()
                .map(|l| vec![if *l == classes[1] { 1.0 } else { 0.0 }])
                .collect()
        } else {
            if self.output_size() != Some(classes.len()) {
                return value_err("output layer size must match the number of classes");
            }
            labels
                .iter()
                .map(|l| {
                    let mut row = vec![0.0; classes.len()];
                    row[index_of(l)] = 1.0;
                    row
                })
                .collect()
        };
        self.fit(x, &y, options)
    }

    fn update_calibration(&mut self, x: &[Vec<f64>], y: &[Vec<f64>]) -> IaResult<()> {
        let predictions = self.predict_batch(x)?;
        let outputs = self.output_size().unwrap_or(0);
        let mut calibration = Vec::with_capacity(outputs);
        for output in 0..outputs {
            let actual: Vec<f64> = y.iter().map(|r| r[output]).collect();
            let predicted: Vec<f64> = predictions.iter().map(|p| p[output]).collect();
            calibration.push(evaluate_errors(&actual, &predicted, DEFAULT_CONFIDENCE, None)?);
        }
        self.calibration = Some(calibration);
        Ok(())
    }

    /// Errores e incertidumbre calculados tras el entrenamiento.
    pub fn calibration(&self) -> IaResult<Vec<ErrorSummary>> {
        self.calibration
            .clone()
            .ok_or_else(|| IaError::Runtime("The network has not been calibrated yet".into()))
    }

    /// Predicción con desviación, incertidumbre y error máximo permisible:
    /// `{"prediction": [...], "metrics": {...}}` (una lista de métricas si
    /// hay varias salidas).
    pub fn predict_with_metrics(
        &mut self,
        inputs: &[f64],
        expected: Option<&[f64]>,
        permissible_error: Option<f64>,
        confidence: f64,
    ) -> IaResult<Json> {
        let prediction = self.predict(inputs)?;
        let factor = coverage_factor(confidence)?;
        if let Some(value) = permissible_error {
            if !value.is_finite() || value < 0.0 {
                return value_err("permissible_error must be a finite non-negative number");
            }
        }
        let calibration = self.calibration.clone().unwrap_or_else(|| {
            prediction
                .iter()
                .map(|_| ErrorSummary {
                    count: 0,
                    mean_error: 0.0,
                    mean_absolute_error: 0.0,
                    mean_squared_error: 0.0,
                    root_mean_squared_error: 0.0,
                    variance: 0.0,
                    std_dev: 0.0,
                    standard_uncertainty: 0.0,
                    coverage_factor: factor,
                    expanded_uncertainty: 0.0,
                    maximum_absolute_error: 0.0,
                    maximum_permissible_error: permissible_error.unwrap_or(0.0),
                    within_permissible_error: true,
                    confidence,
                })
                .collect()
        });
        if let Some(expected) = expected {
            check_length(expected, "expected", prediction.len())?;
        }
        let mut metrics = Vec::with_capacity(prediction.len());
        for (index, &value) in prediction.iter().enumerate() {
            let row = &calibration[index.min(calibration.len() - 1)];
            let maximum = permissible_error.unwrap_or(row.maximum_permissible_error);
            let mut item = Json::object();
            item.set("prediction", value);
            item.set("deviation", row.std_dev);
            item.set("uncertainty", factor * row.standard_uncertainty);
            item.set("standard_uncertainty", row.standard_uncertainty);
            item.set("coverage_factor", factor);
            item.set("confidence", confidence);
            item.set("maximum_permissible_error", maximum);
            if let Some(expected) = expected {
                let actual_error = value - expected[index];
                item.set("actual_error", actual_error);
                item.set("within_permissible_error", actual_error.abs() <= maximum);
            }
            metrics.push(item);
        }
        let mut out = Json::object();
        out.set(
            "prediction",
            Json::Array(prediction.iter().map(|&v| Json::Float(v)).collect()),
        );
        out.set(
            "metrics",
            if metrics.len() == 1 {
                metrics.remove(0)
            } else {
                Json::Array(metrics)
            },
        );
        Ok(out)
    }

    /// Exactitud de clasificación.
    pub fn accuracy(&mut self, x: &[Vec<f64>], labels: &[Json]) -> IaResult<f64> {
        if self.task != "classification" {
            return Err(IaError::Runtime(
                "accuracy is only available for classification tasks".into(),
            ));
        }
        check_matrix(x, "X")?;
        if x.len() != labels.len() {
            return value_err("X and labels must have the same number of samples");
        }
        let mut correct = 0;
        for (inputs, label) in x.iter().zip(labels) {
            if self.predict_class(inputs, None)? == *label {
                correct += 1;
            }
        }
        Ok(correct as f64 / labels.len() as f64)
    }

    /// `{"total", "correct", "accuracy", "predictions"}`.
    pub fn classification_metrics(&mut self, x: &[Vec<f64>], labels: &[Json]) -> IaResult<Json> {
        check_matrix(x, "X")?;
        if x.len() != labels.len() {
            return value_err("X and labels must have the same number of samples");
        }
        let predictions = x
            .iter()
            .map(|row| self.predict_class(row, None))
            .collect::<IaResult<Vec<_>>>()?;
        let correct = predictions.iter().zip(labels).filter(|(p, l)| p == l).count();
        let mut out = Json::object();
        out.set("total", labels.len() as i64);
        out.set("correct", correct as i64);
        out.set("accuracy", correct as f64 / labels.len() as f64);
        out.set("predictions", Json::Array(predictions));
        Ok(out)
    }
}

impl fmt::Display for NeuralNetwork {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "NeuralNetwork(layers={}, loss={}, task={}, learning_rate={})",
            self.layers.len(),
            py_repr(&self.loss),
            py_repr(&self.task),
            crate::json::py_float_repr(self.learning_rate)
        )
    }
}

fn json_repr(value: &Json) -> String {
    value.py_repr()
}

/// Datos de [`submit_training_task`].
#[derive(Clone, Debug)]
pub enum TrainingData {
    /// Regresión: entradas y salidas.
    Regression { x: Vec<Vec<f64>>, y: Vec<Vec<f64>> },
    /// Clasificación: entradas, etiquetas y, opcionalmente, el orden de las clases.
    Classification {
        x: Vec<Vec<f64>>,
        labels: Vec<Json>,
        classes: Option<Vec<Json>>,
    },
}

/// Opciones de entrenamiento sin la tarea (se pasan a la tarea en segundo plano).
#[derive(Clone, Debug)]
pub struct TrainingOptions {
    pub epochs: usize,
    pub learning_rate: Option<f64>,
    pub batch_size: Option<usize>,
    pub shuffle: bool,
}

impl Default for TrainingOptions {
    fn default() -> Self {
        TrainingOptions {
            epochs: 1000,
            learning_rate: None,
            batch_size: None,
            shuffle: true,
        }
    }
}

/// Entrena `network` en segundo plano con un [`TaskManager`]. El resultado
/// de la tarea es `{"loss": [...]}`; cancelarla detiene el entrenamiento
/// ("Training cancelled"). La red entrenada queda en el `Mutex`.
pub fn submit_training_task(
    manager: &TaskManager,
    network: std::sync::Arc<std::sync::Mutex<NeuralNetwork>>,
    data: TrainingData,
    options: TrainingOptions,
    name: &str,
    group: &str,
) -> Result<TaskHandle, String> {
    manager.spawn(name, group, move |ctx| {
        let mut network = network.lock().unwrap_or_else(|p| p.into_inner());
        let fit = FitOptions {
            epochs: options.epochs,
            learning_rate: options.learning_rate,
            batch_size: options.batch_size,
            shuffle: options.shuffle,
            task: Some(&ctx),
        };
        let history = match &data {
            TrainingData::Regression { x, y } => network.fit(x, y, &fit),
            TrainingData::Classification { x, labels, classes } => {
                network.fit_classification(x, labels, classes.as_deref(), &fit)
            }
        };
        history.map(|h| h.to_json()).map_err(|e| e.to_string())
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn statistics_match_reference_values() {
        assert_eq!(coverage_factor(0.95).unwrap(), 1.9599639845400536);
        assert_eq!(normal_inv_cdf(0.001, 0.0, 1.0).unwrap(), -3.090232306167813);
        assert_eq!(normal_inv_cdf(1e-300, 0.0, 1.0).unwrap(), -37.0470962993612);
        assert!(coverage_factor(1.0).is_err());
        let summary = describe_data(&[1.0, 2.0, 3.0, 4.0, 10.0], 0.95).unwrap();
        assert_eq!(summary.mean, 4.0);
        assert_eq!(summary.variance, 12.5);
        assert_eq!(summary.maximum_deviation, 6.0);
        assert_eq!(py_sum([0.1; 10]), 1.0);
        assert_eq!(py_round(2.5), 2.0);
        assert_eq!(py_round(3.5), 4.0);
        let errors = evaluate_errors(&[1.0, 2.0], &[1.5, 1.0], 0.95, Some(0.75)).unwrap();
        assert_eq!(errors.maximum_absolute_error, 1.0);
        assert!(!errors.within_permissible_error);
    }

    #[test]
    fn names_and_errors() {
        assert_eq!(resolve_activation(" Identity ").unwrap(), "linear");
        assert_eq!(resolve_loss("cross-entropy").unwrap(), "categorical_cross_entropy");
        assert_eq!(
            resolve_activation("gelu").unwrap_err().to_string(),
            "Unsupported activation 'gelu'. Supported: ['leaky_relu', 'linear', 'relu', 'sigmoid', 'softmax', 'tanh']"
        );
        let data = DataSet::new(vec![vec![1.0], vec![2.0, 3.0]], None);
        assert_eq!(data.unwrap_err().to_string(), "X rows must all have the same length");
    }

    #[test]
    fn learns_xor_classification() {
        let x = vec![vec![0.0, 0.0], vec![0.0, 1.0], vec![1.0, 0.0], vec![1.0, 1.0]];
        let labels: Vec<Json> = ["no", "yes", "yes", "no"].iter().map(|s| Json::from(*s)).collect();
        let mut net = NeuralNetwork::new(Some(3), 0.5, "bce", "classification", 0.5).unwrap();
        net.add_dense(8, Some(2), "tanh").unwrap();
        net.add_dense(1, None, "sigmoid").unwrap();
        net.fit_classification(
            &x,
            &labels,
            None,
            &FitOptions {
                epochs: 3000,
                ..FitOptions::default()
            },
        )
        .unwrap();
        assert_eq!(net.accuracy(&x, &labels).unwrap(), 1.0);
        let path = std::env::temp_dir().join(format!("wsb-ia-{}.ndjson", std::process::id()));
        net.save(&path, "F64", Some("xor")).unwrap();
        let mut loaded = NeuralNetwork::load(&path, None).unwrap();
        std::fs::remove_file(&path).unwrap();
        assert_eq!(loaded.predict(&x[1]).unwrap(), net.predict(&x[1]).unwrap());
        assert_eq!(loaded.predict_class(&x[1], None).unwrap(), Json::from("yes"));
    }
}
