use numpy::{IntoPyArray, PyArray1, PyReadonlyArray1, PyReadonlyArray2};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

mod plan;
mod rbf;
mod tile_coder;

#[pyfunction]
fn rbf_features<'py>(
    py: Python<'py>,
    x: PyReadonlyArray1<'py, f64>,
    centers: PyReadonlyArray2<'py, f64>,
    width: f64,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    let x = x.as_array();
    let centers = centers.as_array();
    if x.len() != centers.ncols() {
        return Err(PyValueError::new_err(
            "x must have the same length as the center dimension",
        ));
    }
    Ok(rbf::gaussian(x, centers, width).into_pyarray(py))
}

/// A Python module implemented in Rust.
#[pymodule]
fn _rust(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(rbf_features, m)?)?;
    m.add_class::<tile_coder::TileCoderCore>()?;
    Ok(())
}
