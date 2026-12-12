use std::str::FromStr;

use numpy::ndarray::{Array1, ArrayView1, ArrayView2, Zip};
use numpy::{IntoPyArray, PyArray1, PyReadonlyArray1, PyReadonlyArray2};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

mod plan;
mod rbf;
mod tc;
mod tile_coder;

pub enum BoundStrat {
    Clip,
    Wrap,
}

impl FromStr for BoundStrat {
    type Err = ();

    fn from_str(input: &str) -> Result<BoundStrat, Self::Err> {
        match input {
            "clip" => Ok(BoundStrat::Clip),
            "wrap" => Ok(BoundStrat::Wrap),
            _ => Err(()),
        }
    }
}

fn minmax_scale(pos: f64, bound: ArrayView1<f64>) -> f64 {
    (pos - bound[0]) / (bound[1] - bound[0])
}

fn apply_bounds(pos: ArrayView1<f64>, bounds: ArrayView2<f64>) -> Array1<f64> {
    let mut out: Array1<f64> = Array1::zeros(pos.raw_dim());

    Zip::from(&mut out)
        .and(&pos)
        .and(bounds.rows())
        .for_each(|o, &p, b| {
            *o = minmax_scale(p, b);
        });

    out
}

#[pyfunction]
#[allow(clippy::too_many_arguments)]
fn get_tc_indices<'py>(
    py: Python<'py>,
    dims: u32,
    tiles: PyReadonlyArray1<'py, u32>,
    tilings: u32,
    bounds: PyReadonlyArray2<'py, f64>,
    offsets: PyReadonlyArray2<'py, f64>,
    bound_strats: Vec<String>,
    pos: PyReadonlyArray1<'py, f64>,
) -> Bound<'py, PyArray1<u32>> {
    let offsets = offsets.as_array();
    let pos = pos.as_array();
    let bounds = bounds.as_array();
    let tiles = tiles.as_array();
    let bound_strats: Vec<BoundStrat> = bound_strats
        .iter()
        .map(|v| BoundStrat::from_str(v).expect("Unknown bounding strategy!"))
        .collect();

    let pos = apply_bounds(pos, bounds);
    let res =
        py.detach(|| tc::get_tc_indices(dims, &tiles, tilings, &offsets, &bound_strats, &pos));
    res.into_pyarray(py)
}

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
    m.add_function(wrap_pyfunction!(get_tc_indices, m)?)?;
    m.add_function(wrap_pyfunction!(rbf_features, m)?)?;
    m.add_class::<tile_coder::TileCoderCore>()?;
    Ok(())
}
