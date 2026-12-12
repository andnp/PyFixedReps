use numpy::ndarray::{Array2, ArrayView1};
use numpy::{IntoPyArray, PyArray1, PyArray2, PyReadonlyArray1, PyReadonlyArray2};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use rayon::prelude::*;

mod plan;
mod rbf;
mod tile_coder;

const PARALLEL_MIN_ROWS: usize = 1024;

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

/// A Python module implemented in Rust.
#[pymodule]
fn _rust(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(rbf_features, m)?)?;
    m.add_function(wrap_pyfunction!(rbf_features_batch, m)?)?;
    m.add_class::<tile_coder::TileCoderCore>()?;
    Ok(())
}
