//! Predicción estadística básica: un modelo
//! lineal de varias entradas y salidas ajustado por mínimos cuadrados (QR con
//! pivoteo que revela el rango) y predicciones con desviación y límites ±2σ.
//!
//! ```
//! use wsbuilder::predicts::Predictor;
//! let mut model = Predictor::new();
//! model.fit(&[vec![1.0, 2.0], vec![2.0, 3.0], vec![3.0, 5.0]], &[vec![2.0], vec![3.0], vec![4.0]]).unwrap();
//! let p = model.predict(&[4.0, 5.0]).unwrap();
//! assert!((p.prediction[0] - 5.0).abs() < 1e-9);
//! ```

use crate::ia::{py_sum, IaError, IaResult};

const RANK_TOLERANCE: f64 = 1e-12;

fn value_err<T>(message: impl Into<String>) -> IaResult<T> {
    Err(IaError::Value(message.into()))
}

fn check_vector(values: &[f64], label: &str, expected: Option<usize>) -> IaResult<()> {
    if let Some(index) = values.iter().position(|v| !v.is_finite()) {
        return value_err(format!("{label}[{index}] must be finite"));
    }
    if let Some(expected) = expected {
        if values.len() != expected {
            return value_err(format!("{label} must have length {expected}, got {}", values.len()));
        }
    }
    Ok(())
}

fn check_matrix(rows: &[Vec<f64>], label: &str) -> IaResult<()> {
    let Some(first) = rows.first() else {
        return value_err(format!("{label} must not be empty"));
    };
    for (index, row) in rows.iter().enumerate() {
        check_vector(row, &format!("{label}[{index}]"), None)?;
    }
    if first.is_empty() {
        return value_err(format!("{label} rows must not be empty"));
    }
    if rows.iter().any(|r| r.len() != first.len()) {
        return value_err(format!("{label} rows must all have the same length"));
    }
    Ok(())
}

/// Producto escalar con suma compensada.
pub fn dot(a: &[f64], b: &[f64]) -> IaResult<f64> {
    if a.len() != b.len() {
        return value_err("vectors must have the same length");
    }
    Ok(py_sum(a.iter().zip(b).map(|(x, y)| x * y)))
}

fn dot_unchecked(a: &[f64], b: &[f64]) -> f64 {
    py_sum(a.iter().zip(b).map(|(x, y)| x * y))
}

/// Índice del primer máximo de `key` en `range` (como `max(range, key=...)`).
fn argmax(range: std::ops::Range<usize>, key: impl Fn(usize) -> f64) -> usize {
    let mut best = range.start;
    for index in range.skip(1) {
        if key(index) > key(best) {
            best = index;
        }
    }
    best
}

/// Mínimos cuadrados con QR pivoteado: `(solución, rango)`.
pub fn least_squares(matrix: &[Vec<f64>], values: &[f64]) -> IaResult<(Vec<f64>, usize)> {
    let rows = matrix.len();
    let cols = matrix[0].len();
    let mut columns: Vec<Vec<f64>> = (0..cols).map(|c| matrix.iter().map(|r| r[c]).collect()).collect();
    let mut permutation: Vec<usize> = (0..cols).collect();
    let mut norms: Vec<f64> = columns.iter().map(|c| dot_unchecked(c, c)).collect();
    // `max(norms, default=0.0)`: el primero de los mayores.
    let largest = norms
        .iter()
        .skip(1)
        .fold(norms.first().copied().unwrap_or(0.0), |b, &v| if v > b { v } else { b });
    let largest = largest.sqrt();
    let tolerance = RANK_TOLERANCE * rows.max(cols) as f64 * largest.max(1.0);
    let mut q_columns: Vec<Vec<f64>> = Vec::new();
    let mut upper = vec![vec![0.0; cols]; cols];
    let mut rank = 0;
    for step in 0..rows.min(cols) {
        let pivot = argmax(step..cols, |i| norms[i]);
        if pivot != step {
            columns.swap(step, pivot);
            norms.swap(step, pivot);
            permutation.swap(step, pivot);
            for row in upper.iter_mut().take(step) {
                row.swap(step, pivot);
            }
        }
        let diagonal = norms[step].max(0.0).sqrt();
        if diagonal <= tolerance {
            break;
        }
        let q: Vec<f64> = columns[step].iter().map(|v| v / diagonal).collect();
        upper[step][step] = diagonal;
        rank += 1;
        for column in step + 1..cols {
            let projection = dot_unchecked(&q, &columns[column]);
            upper[step][column] = projection;
            columns[column] = columns[column]
                .iter()
                .zip(&q)
                .map(|(v, qv)| v - projection * qv)
                .collect();
            norms[column] = dot_unchecked(&columns[column], &columns[column]);
        }
        q_columns.push(q);
    }
    if rank == 0 {
        return value_err("design matrix has no independent columns");
    }
    let projected: Vec<f64> = q_columns.iter().map(|q| dot_unchecked(q, values)).collect();
    let mut pivoted = vec![0.0; cols];
    for row in (0..rank).rev() {
        let remainder = py_sum((row + 1..rank).map(|c| upper[row][c] * pivoted[c]));
        pivoted[row] = (projected[row] - remainder) / upper[row][row];
    }
    let mut solution = vec![0.0; cols];
    for (pivoted_index, &original) in permutation.iter().enumerate() {
        solution[original] = pivoted[pivoted_index];
    }
    Ok((solution, rank))
}

/// Resultado de [`Predictor::predict`].
#[derive(Clone, Debug, PartialEq)]
pub struct Prediction {
    pub prediction: Vec<f64>,
    pub deviation: Vec<f64>,
    pub lower: Vec<f64>,
    pub upper: Vec<f64>,
}

/// Modelo lineal de varias salidas (`Predictor`).
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Predictor {
    pub n_in: usize,
    pub n_out: usize,
    pub x: Vec<Vec<f64>>,
    pub y: Vec<Vec<f64>>,
    pub coefs: Vec<Vec<f64>>,
    pub bias: Vec<f64>,
    pub std: Vec<f64>,
    pub rank: usize,
}

impl Predictor {
    /// Modelo sin ajustar.
    pub fn new() -> Predictor {
        Predictor::default()
    }

    /// Ajusta una regresión lineal por cada salida.
    pub fn fit(&mut self, x: &[Vec<f64>], y: &[Vec<f64>]) -> IaResult<()> {
        check_matrix(x, "X")?;
        check_matrix(y, "Y")?;
        if x.len() != y.len() {
            return value_err("X and Y must have the same number of samples");
        }
        self.n_in = x[0].len();
        self.n_out = y[0].len();
        self.x = x.to_vec();
        self.y = y.to_vec();
        self.coefs.clear();
        self.bias.clear();
        self.std.clear();
        let design: Vec<Vec<f64>> = x.iter().map(|r| r.iter().copied().chain([1.0]).collect()).collect();
        for output_index in 0..self.n_out {
            let output: Vec<f64> = y.iter().map(|r| r[output_index]).collect();
            let (coefficients, rank) = least_squares(&design, &output)?;
            let (weights, bias) = coefficients.split_at(coefficients.len() - 1);
            let residuals: Vec<f64> = x
                .iter()
                .zip(&output)
                .map(|(row, expected)| expected - (dot_unchecked(weights, row) + bias[0]))
                .collect();
            let freedom = x.len().saturating_sub(rank).max(1);
            self.std
                .push((py_sum(residuals.iter().map(|r| r * r)) / freedom as f64).sqrt());
            self.coefs.push(weights.to_vec());
            self.bias.push(bias[0]);
            self.rank = rank;
        }
        Ok(())
    }

    /// Predicción, desviación residual y límites ±2σ.
    pub fn predict(&self, x: &[f64]) -> IaResult<Prediction> {
        if self.coefs.is_empty() {
            return Err(IaError::Runtime("fit() must be called before predict()".into()));
        }
        check_vector(x, "x", Some(self.n_in))?;
        let mut out = Prediction {
            prediction: vec![],
            deviation: vec![],
            lower: vec![],
            upper: vec![],
        };
        for index in 0..self.n_out {
            let value = dot_unchecked(&self.coefs[index], x) + self.bias[index];
            let std = self.std[index];
            out.prediction.push(value);
            out.deviation.push(std);
            out.lower.push(value - 2.0 * std);
            out.upper.push(value + 2.0 * std);
        }
        Ok(out)
    }
}

/// Matriz traspuesta.
pub fn transpose(matrix: &[Vec<f64>]) -> IaResult<Vec<Vec<f64>>> {
    check_matrix(matrix, "matrix")?;
    Ok((0..matrix[0].len())
        .map(|c| matrix.iter().map(|r| r[c]).collect())
        .collect())
}

/// Producto de matrices.
pub fn matmul(a: &[Vec<f64>], b: &[Vec<f64>]) -> IaResult<Vec<Vec<f64>>> {
    check_matrix(a, "A")?;
    check_matrix(b, "B")?;
    if a[0].len() != b.len() {
        return value_err("A columns must match B rows");
    }
    let columns = transpose(b)?;
    Ok(a.iter()
        .map(|row| columns.iter().map(|c| dot_unchecked(row, c)).collect())
        .collect())
}

/// Matriz por vector.
pub fn matvec(matrix: &[Vec<f64>], vector: &[f64]) -> IaResult<Vec<f64>> {
    check_matrix(matrix, "matrix")?;
    check_vector(vector, "vector", Some(matrix[0].len()))?;
    Ok(matrix.iter().map(|row| dot_unchecked(row, vector)).collect())
}

/// Inversa por Gauss-Jordan con pivoteo parcial.
pub fn matinv(matrix: &[Vec<f64>]) -> IaResult<Vec<Vec<f64>>> {
    check_matrix(matrix, "matrix")?;
    let size = matrix.len();
    if matrix[0].len() != size {
        return value_err("matrix must be square");
    }
    let mut augmented: Vec<Vec<f64>> = matrix
        .iter()
        .enumerate()
        .map(|(i, row)| {
            row.iter()
                .copied()
                .chain((0..size).map(|c| if c == i { 1.0 } else { 0.0 }))
                .collect()
        })
        .collect();
    let scale = matrix.iter().flatten().fold(
        f64::NAN,
        |best, v| if best.is_nan() || v.abs() > best { v.abs() } else { best },
    );
    let tolerance = RANK_TOLERANCE * scale.max(1.0) * size as f64;
    for diagonal in 0..size {
        let pivot = argmax(diagonal..size, |r| augmented[r][diagonal].abs());
        if augmented[pivot][diagonal].abs() <= tolerance {
            return value_err("matrix is singular");
        }
        augmented.swap(diagonal, pivot);
        let pivot_value = augmented[diagonal][diagonal];
        augmented[diagonal] = augmented[diagonal].iter().map(|v| v / pivot_value).collect();
        let pivot_row = augmented[diagonal].clone();
        for (row_index, row) in augmented.iter_mut().enumerate() {
            if row_index == diagonal {
                continue;
            }
            let factor = row[diagonal];
            *row = row.iter().zip(&pivot_row).map(|(v, p)| v - factor * p).collect();
        }
    }
    Ok(augmented.into_iter().map(|row| row[size..].to_vec()).collect())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fits_and_inverts() {
        let mut model = Predictor::new();
        let x = vec![vec![1.0, 2.0], vec![2.0, 3.0], vec![3.0, 4.0]];
        model.fit(&x, &[vec![2.0], vec![3.0], vec![4.0]]).unwrap();
        assert_eq!(model.rank, 2);
        let p = model.predict(&[4.0, 5.0]).unwrap();
        assert!((p.prediction[0] - 5.0).abs() < 1e-9);
        assert!(model.predict(&[1.0]).is_err());
        let inverse = matinv(&[vec![4.0, 7.0], vec![2.0, 6.0]]).unwrap();
        assert!((inverse[0][0] - 0.6).abs() < 1e-12 && (inverse[1][0] + 0.2).abs() < 1e-12);
        assert_eq!(
            matinv(&[vec![1.0, 2.0], vec![2.0, 4.0]]).unwrap_err().to_string(),
            "matrix is singular"
        );
        assert_eq!(matmul(&[vec![1.0, 2.0]], &[vec![3.0], vec![4.0]]).unwrap(), [[11.0]]);
        assert_eq!(transpose(&[vec![1.0, 2.0]]).unwrap(), [[1.0], [2.0]]);
    }
}
