use numpy::ndarray::ArrayView1;
use numpy::{IntoPyArray, PyArray1, PyReadonlyArray1, PyReadonlyArray2, PyReadwriteArray1};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

pub(crate) fn checked_indices(idx: ArrayView1<i64>, len: usize) -> PyResult<Vec<usize>> {
    idx.iter().map(|&i| checked_index(i, len)).collect()
}

pub(crate) fn checked_index(idx: i64, len: usize) -> PyResult<usize> {
    usize::try_from(idx)
        .ok()
        .filter(|&i| i < len)
        .ok_or_else(|| {
            PyValueError::new_err(format!("index {idx} is out of range for length {len}"))
        })
}

fn dot(w: ArrayView1<f64>, idx: ArrayView1<i64>, scale: f64) -> PyResult<f64> {
    let mut total = 0.0;
    for &i in idx {
        total += w[checked_index(i, w.len())?];
    }
    Ok(total * scale)
}

#[pyfunction]
pub fn sparse_dot(
    w: PyReadonlyArray1<'_, f64>,
    idx: PyReadonlyArray1<'_, i64>,
    scale: f64,
) -> PyResult<f64> {
    dot(w.as_array(), idx.as_array(), scale)
}

#[pyfunction]
pub fn sparse_dot_batch<'py>(
    py: Python<'py>,
    w: PyReadonlyArray1<'py, f64>,
    idx: PyReadonlyArray2<'py, i64>,
    scale: f64,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    let w = w.as_array();
    let rows = idx
        .as_array()
        .rows()
        .into_iter()
        .map(|row| dot(w, row, scale))
        .collect::<PyResult<Vec<f64>>>()?;
    Ok(rows.into_pyarray(py))
}

#[pyfunction]
pub fn sparse_add(
    mut w: PyReadwriteArray1<'_, f64>,
    idx: PyReadonlyArray1<'_, i64>,
    delta: f64,
    scale: f64,
) -> PyResult<()> {
    let mut w = w.as_array_mut();
    let indices = checked_indices(idx.as_array(), w.len())?;
    let step = delta * scale;
    for i in indices {
        w[i] += step;
    }
    Ok(())
}

#[pyfunction]
pub fn sparse_add_batch(
    mut w: PyReadwriteArray1<'_, f64>,
    idx: PyReadonlyArray2<'_, i64>,
    delta: PyReadonlyArray1<'_, f64>,
    scale: f64,
) -> PyResult<()> {
    let idx = idx.as_array();
    let delta = delta.as_array();
    if delta.len() != idx.nrows() {
        return Err(PyValueError::new_err(format!(
            "delta has {} entries but idx has {} rows",
            delta.len(),
            idx.nrows()
        )));
    }
    let mut w = w.as_array_mut();
    let rows = idx
        .rows()
        .into_iter()
        .map(|row| checked_indices(row, w.len()))
        .collect::<PyResult<Vec<Vec<usize>>>>()?;
    for (row, &d) in rows.iter().zip(&delta) {
        let step = d * scale;
        for &i in row {
            w[i] += step;
        }
    }
    Ok(())
}
