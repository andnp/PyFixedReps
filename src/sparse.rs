use numpy::ndarray::ArrayView1;
use numpy::{IntoPyArray, PyArray1, PyReadonlyArray1, PyReadonlyArray2};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

fn checked_index(idx: i64, len: usize) -> PyResult<usize> {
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
