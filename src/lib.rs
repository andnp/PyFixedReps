use numpy::ndarray::{Array2, ArrayView1};
use numpy::{IntoPyArray, PyArray1, PyArray2, PyReadonlyArray1, PyReadonlyArray2};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use rayon::prelude::*;

mod adaptive;
mod atc;
mod ifdd;
mod ifdd_py;
mod plan;
mod rbf;
mod sparse;
mod tile_coder;
mod traces;

const PARALLEL_MIN_ROWS: usize = 1024;

type SparseRow<'py> = (Bound<'py, PyArray1<i64>>, Bound<'py, PyArray1<f64>>);
type SparseBatch<'py> = (Bound<'py, PyArray2<i64>>, Bound<'py, PyArray2<f64>>);

#[pyfunction]
fn rbf_features<'py>(
    py: Python<'py>,
    x: PyReadonlyArray1<'py, f64>,
    centers: PyReadonlyArray2<'py, f64>,
    widths: PyReadonlyArray1<'py, f64>,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    let x = x.as_array();
    let centers = centers.as_array();
    if x.len() != centers.ncols() {
        return Err(PyValueError::new_err(
            "x must have the same length as the center dimension",
        ));
    }
    Ok(rbf::gaussian(x, centers, widths.as_array()).into_pyarray(py))
}

#[pyfunction]
fn rbf_features_batch<'py>(
    py: Python<'py>,
    x: PyReadonlyArray2<'py, f64>,
    centers: PyReadonlyArray2<'py, f64>,
    widths: PyReadonlyArray1<'py, f64>,
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    let x = x.as_array();
    let centers = centers.as_array();
    let widths = widths.as_array();
    let (n, dims) = x.dim();
    if dims != centers.ncols() {
        return Err(PyValueError::new_err(
            "x must have the same number of columns as the center dimension",
        ));
    }
    let k = centers.nrows();
    let standard = x.as_standard_layout();
    let flat = standard
        .as_slice()
        .expect("as_standard_layout yields contiguous data");

    let mut out = vec![0.0; n * k];
    py.detach(|| {
        let encode = |(row_out, row): (&mut [f64], &[f64])| {
            rbf::gaussian_into(ArrayView1::from(row), centers, widths, row_out);
        };
        if n >= PARALLEL_MIN_ROWS {
            out.par_chunks_mut(k)
                .zip(flat.par_chunks(dims))
                .for_each(encode);
        } else {
            out.chunks_mut(k).zip(flat.chunks(dims)).for_each(encode);
        }
    });

    let out =
        Array2::from_shape_vec((n, k), out).map_err(|e| PyValueError::new_err(e.to_string()))?;
    Ok(out.into_pyarray(py))
}

#[pyfunction]
fn rbf_sparse<'py>(
    py: Python<'py>,
    x: PyReadonlyArray1<'py, f64>,
    centers: PyReadonlyArray2<'py, f64>,
    widths: PyReadonlyArray1<'py, f64>,
    k: usize,
) -> PyResult<SparseRow<'py>> {
    let x = x.as_array();
    let centers = centers.as_array();
    if x.len() != centers.ncols() {
        return Err(PyValueError::new_err(
            "x must have the same length as the center dimension",
        ));
    }
    let mut indices = vec![0i64; k];
    let mut values = vec![0.0; k];
    rbf::sparse_into(x, centers, widths.as_array(), k, &mut indices, &mut values);
    Ok((indices.into_pyarray(py), values.into_pyarray(py)))
}

#[pyfunction]
fn rbf_sparse_batch<'py>(
    py: Python<'py>,
    x: PyReadonlyArray2<'py, f64>,
    centers: PyReadonlyArray2<'py, f64>,
    widths: PyReadonlyArray1<'py, f64>,
    k: usize,
) -> PyResult<SparseBatch<'py>> {
    let x = x.as_array();
    let centers = centers.as_array();
    let widths = widths.as_array();
    let (n, dims) = x.dim();
    if dims != centers.ncols() {
        return Err(PyValueError::new_err(
            "x must have the same number of columns as the center dimension",
        ));
    }
    let standard = x.as_standard_layout();
    let flat = standard
        .as_slice()
        .expect("as_standard_layout yields contiguous data");

    let mut indices = vec![0i64; n * k];
    let mut values = vec![0.0; n * k];
    py.detach(|| {
        let encode = |((row_i, row_v), row): ((&mut [i64], &mut [f64]), &[f64])| {
            rbf::sparse_into(ArrayView1::from(row), centers, widths, k, row_i, row_v);
        };
        if n >= PARALLEL_MIN_ROWS {
            indices
                .par_chunks_mut(k)
                .zip(values.par_chunks_mut(k))
                .zip(flat.par_chunks(dims))
                .for_each(encode);
        } else {
            indices
                .chunks_mut(k)
                .zip(values.chunks_mut(k))
                .zip(flat.chunks(dims))
                .for_each(encode);
        }
    });

    let indices = Array2::from_shape_vec((n, k), indices)
        .map_err(|e| PyValueError::new_err(e.to_string()))?;
    let values =
        Array2::from_shape_vec((n, k), values).map_err(|e| PyValueError::new_err(e.to_string()))?;
    Ok((indices.into_pyarray(py), values.into_pyarray(py)))
}

/// A Python module implemented in Rust.
#[pymodule]
fn _rust(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(rbf_features, m)?)?;
    m.add_function(wrap_pyfunction!(rbf_features_batch, m)?)?;
    m.add_function(wrap_pyfunction!(rbf_sparse, m)?)?;
    m.add_function(wrap_pyfunction!(rbf_sparse_batch, m)?)?;
    m.add_function(wrap_pyfunction!(sparse::sparse_dot, m)?)?;
    m.add_function(wrap_pyfunction!(sparse::sparse_dot_batch, m)?)?;
    m.add_function(wrap_pyfunction!(sparse::sparse_add, m)?)?;
    m.add_function(wrap_pyfunction!(sparse::sparse_add_batch, m)?)?;
    m.add_class::<tile_coder::TileCoderCore>()?;
    m.add_class::<traces::SparseTraces>()?;
    m.add_class::<adaptive::AdaptiveTileCoderCore>()?;
    m.add_class::<ifdd_py::IfddCore>()?;
    Ok(())
}
