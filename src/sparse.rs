use numpy::ndarray::{Array1, Array2, ArrayView1, ArrayView2, ArrayViewMut1, Dimension};
use numpy::{
    IntoPyArray, PyArray1, PyArray2, PyReadonlyArray1, PyReadonlyArray2, PyReadwriteArray1,
};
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

pub(crate) fn check_values_shape<D: Dimension>(idx: &D, values: &D) -> PyResult<()> {
    if idx.slice() == values.slice() {
        return Ok(());
    }
    Err(PyValueError::new_err(format!(
        "values has shape {:?} but idx has shape {:?}",
        values.slice(),
        idx.slice()
    )))
}

fn dot(w: ArrayView1<f64>, idx: ArrayView1<i64>, values: Option<ArrayView1<f64>>) -> PyResult<f64> {
    let mut total = 0.0;
    match values {
        None => {
            for &i in idx {
                total += w[checked_index(i, w.len())?];
            }
        }
        Some(values) => {
            for (&i, &value) in idx.iter().zip(values) {
                total += w[checked_index(i, w.len())?] * value;
            }
        }
    }
    Ok(total)
}

#[pyfunction]
pub fn sparse_dot(
    w: PyReadonlyArray1<'_, f64>,
    idx: PyReadonlyArray1<'_, i64>,
    values: Option<PyReadonlyArray1<'_, f64>>,
) -> PyResult<f64> {
    let idx = idx.as_array();
    let values = values.as_ref().map(|v| v.as_array());
    if let Some(v) = &values {
        check_values_shape(&idx.raw_dim(), &v.raw_dim())?;
    }
    dot(w.as_array(), idx, values)
}

#[pyfunction]
pub fn sparse_dot_batch<'py>(
    py: Python<'py>,
    w: PyReadonlyArray1<'py, f64>,
    idx: PyReadonlyArray2<'py, i64>,
    values: Option<PyReadonlyArray2<'py, f64>>,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    let w = w.as_array();
    let idx = idx.as_array();
    let values = values.as_ref().map(|v| v.as_array());
    if let Some(v) = &values {
        check_values_shape(&idx.raw_dim(), &v.raw_dim())?;
    }
    let rows = match &values {
        None => idx
            .rows()
            .into_iter()
            .map(|row| dot(w, row, None))
            .collect::<PyResult<Vec<f64>>>()?,
        Some(v) => idx
            .rows()
            .into_iter()
            .zip(v.rows())
            .map(|(row, value_row)| dot(w, row, Some(value_row)))
            .collect::<PyResult<Vec<f64>>>()?,
    };
    Ok(rows.into_pyarray(py))
}

#[pyfunction]
pub fn sparse_add(
    mut w: PyReadwriteArray1<'_, f64>,
    idx: PyReadonlyArray1<'_, i64>,
    delta: f64,
    values: Option<PyReadonlyArray1<'_, f64>>,
) -> PyResult<()> {
    let idx = idx.as_array();
    let values = values.as_ref().map(|v| v.as_array());
    if let Some(v) = &values {
        check_values_shape(&idx.raw_dim(), &v.raw_dim())?;
    }
    let mut w = w.as_array_mut();
    let indices = checked_indices(idx, w.len())?;
    match values {
        None => {
            for i in indices {
                w[i] += delta;
            }
        }
        Some(values) => {
            for (i, &value) in indices.into_iter().zip(values) {
                w[i] += delta * value;
            }
        }
    }
    Ok(())
}

#[pyfunction]
pub fn sparse_add_batch(
    mut w: PyReadwriteArray1<'_, f64>,
    idx: PyReadonlyArray2<'_, i64>,
    delta: PyReadonlyArray1<'_, f64>,
    values: Option<PyReadonlyArray2<'_, f64>>,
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
    let values = values.as_ref().map(|v| v.as_array());
    if let Some(v) = &values {
        check_values_shape(&idx.raw_dim(), &v.raw_dim())?;
    }
    let mut w = w.as_array_mut();
    let rows = idx
        .rows()
        .into_iter()
        .map(|row| checked_indices(row, w.len()))
        .collect::<PyResult<Vec<Vec<usize>>>>()?;
    for (r, (row, &d)) in rows.iter().zip(&delta).enumerate() {
        match &values {
            None => {
                for &i in row {
                    w[i] += d;
                }
            }
            Some(v) => {
                for (&i, &value) in row.iter().zip(v.row(r)) {
                    w[i] += d * value;
                }
            }
        }
    }
    Ok(())
}

fn add_rows(
    w: ArrayView2<f64>,
    idx: ArrayView1<i64>,
    values: Option<ArrayView1<f64>>,
    mut out: ArrayViewMut1<f64>,
) -> PyResult<()> {
    match values {
        None => {
            for &i in idx {
                let row = checked_index(i, w.nrows())?;
                for (o, &x) in out.iter_mut().zip(w.row(row)) {
                    *o += x;
                }
            }
        }
        Some(values) => {
            for (&i, &value) in idx.iter().zip(values) {
                let row = checked_index(i, w.nrows())?;
                for (o, &x) in out.iter_mut().zip(w.row(row)) {
                    *o += x * value;
                }
            }
        }
    }
    Ok(())
}

#[pyfunction]
pub fn sparse_dot_actions<'py>(
    py: Python<'py>,
    w: PyReadonlyArray2<'py, f64>,
    idx: PyReadonlyArray1<'py, i64>,
    values: Option<PyReadonlyArray1<'py, f64>>,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    let w = w.as_array();
    let idx = idx.as_array();
    let values = values.as_ref().map(|v| v.as_array());
    if let Some(v) = &values {
        check_values_shape(&idx.raw_dim(), &v.raw_dim())?;
    }
    let mut out = Array1::zeros(w.ncols());
    add_rows(w, idx, values, out.view_mut())?;
    Ok(out.into_pyarray(py))
}

#[pyfunction]
pub fn sparse_dot_actions_batch<'py>(
    py: Python<'py>,
    w: PyReadonlyArray2<'py, f64>,
    idx: PyReadonlyArray2<'py, i64>,
    values: Option<PyReadonlyArray2<'py, f64>>,
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    let w = w.as_array();
    let idx = idx.as_array();
    let values = values.as_ref().map(|v| v.as_array());
    if let Some(v) = &values {
        check_values_shape(&idx.raw_dim(), &v.raw_dim())?;
    }
    let mut out = Array2::zeros((idx.nrows(), w.ncols()));
    for (r, out_row) in out.rows_mut().into_iter().enumerate() {
        add_rows(w, idx.row(r), values.as_ref().map(|v| v.row(r)), out_row)?;
    }
    Ok(out.into_pyarray(py))
}
