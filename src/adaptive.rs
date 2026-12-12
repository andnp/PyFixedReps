use std::borrow::Cow;

use numpy::ndarray::Array3;
use numpy::{IntoPyArray, PyArray1, PyArray3, PyReadonlyArray1, PyReadonlyArray2};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use rayon::prelude::*;

use crate::atc::{AdaptiveTree, AtcError, AtcState, Criterion, LeafState, NodeState};

const PARALLEL_MIN_ROWS: usize = 1024;

fn row<'a>(x: &'a PyReadonlyArray1<'_, f64>) -> Cow<'a, [f64]> {
    match x.as_slice() {
        Ok(slice) => Cow::Borrowed(slice),
        Err(_) => Cow::Owned(x.as_array().to_vec()),
    }
}

fn map_rows<T: Send>(
    py: Python<'_>,
    tree: &AdaptiveTree,
    x: &PyReadonlyArray2<'_, f64>,
    per_row: impl Fn(&AdaptiveTree, &[f64]) -> Result<T, AtcError> + Sync,
) -> PyResult<Vec<T>> {
    let view = x.as_array();
    let (n, cols) = view.dim();
    if cols != tree.dims() {
        return Err(PyValueError::new_err(format!(
            "expected {} columns, got {cols}",
            tree.dims()
        )));
    }
    let standard = view.as_standard_layout();
    let flat = standard
        .as_slice()
        .expect("as_standard_layout yields contiguous data");

    let results: Result<Vec<T>, AtcError> = py.detach(|| {
        let apply = |chunk: &[f64]| per_row(tree, chunk);
        if n >= PARALLEL_MIN_ROWS {
            flat.par_chunks(cols).map(apply).collect()
        } else {
            flat.chunks(cols).map(apply).collect()
        }
    });
    results.map_err(|e| PyValueError::new_err(e.to_string()))
}

type State = (
    Vec<f64>,
    Vec<f64>,
    Vec<u32>,
    Vec<usize>,
    Vec<NodeState>,
    Vec<LeafState>,
    u64,
    u64,
    String,
    Option<usize>,
);

type NewArgs = (
    Vec<f64>,
    Vec<f64>,
    Vec<u32>,
    u64,
    &'static str,
    Option<usize>,
);

#[pyclass(module = "PyFixedReps._rust")]
pub struct AdaptiveTileCoderCore {
    tree: AdaptiveTree,
}

#[pymethods]
impl AdaptiveTileCoderCore {
    #[new]
    #[pyo3(signature = (lo, hi, initial_tiles, patience, criterion, max_tiles=None))]
    fn new(
        lo: Vec<f64>,
        hi: Vec<f64>,
        initial_tiles: Vec<u32>,
        patience: u64,
        criterion: &str,
        max_tiles: Option<usize>,
    ) -> PyResult<Self> {
        let criterion =
            Criterion::parse(criterion).map_err(|e| PyValueError::new_err(e.to_string()))?;
        let tree = AdaptiveTree::new(lo, hi, initial_tiles, patience, criterion, max_tiles)
            .map_err(|e| PyValueError::new_err(e.to_string()))?;
        Ok(Self { tree })
    }

    fn encode(&self, x: PyReadonlyArray1<'_, f64>) -> PyResult<usize> {
        self.tree
            .leaf(&row(&x))
            .map_err(|e| PyValueError::new_err(e.to_string()))
    }

    fn encode_batch<'py>(
        &self,
        py: Python<'py>,
        x: PyReadonlyArray2<'py, f64>,
    ) -> PyResult<Bound<'py, PyArray1<i64>>> {
        let leaves = map_rows(py, &self.tree, &x, |tree, r| {
            tree.leaf(r).map(|id| id as i64)
        })?;
        Ok(leaves.into_pyarray(py))
    }

    fn value(&self, x: PyReadonlyArray1<'_, f64>) -> PyResult<f64> {
        self.tree
            .value(&row(&x))
            .map_err(|e| PyValueError::new_err(e.to_string()))
    }

    fn value_batch<'py>(
        &self,
        py: Python<'py>,
        x: PyReadonlyArray2<'py, f64>,
    ) -> PyResult<Bound<'py, PyArray1<f64>>> {
        let values = map_rows(py, &self.tree, &x, |tree, r| tree.value(r))?;
        Ok(values.into_pyarray(py))
    }

    fn update(&mut self, x: PyReadonlyArray1<'_, f64>, target: f64, alpha: f64) -> PyResult<bool> {
        self.tree
            .update(&row(&x), target, alpha)
            .map_err(|e| PyValueError::new_err(e.to_string()))
    }

    fn observe_policy(
        &mut self,
        successors: PyReadonlyArray2<'_, f64>,
        rewards: PyReadonlyArray1<'_, f64>,
        gamma: f64,
    ) -> PyResult<()> {
        let view = successors.as_array();
        let dims = self.tree.dims();
        if view.ncols() != dims {
            return Err(PyValueError::new_err(format!(
                "expected {dims} columns, got {}",
                view.ncols()
            )));
        }
        let flat: Vec<f64> = view.iter().copied().collect();
        self.tree
            .observe_policy(&flat, &row(&rewards), gamma)
            .map_err(|e| PyValueError::new_err(e.to_string()))
    }

    fn tiles(&self) -> usize {
        self.tree.tiles()
    }

    // __setstate__ replaces the whole tree, so the constructor only has to be valid.
    fn __getnewargs__(&self) -> NewArgs {
        (vec![0.0], vec![1.0], vec![1], 0, "value", None)
    }

    fn __getstate__(&self) -> State {
        let s = self.tree.to_state();
        (
            s.lo,
            s.inv_span,
            s.grid,
            s.roots,
            s.nodes,
            s.leaves,
            s.patience,
            s.plateau,
            s.criterion.name().to_string(),
            s.max_tiles,
        )
    }

    fn __setstate__(&mut self, state: State) -> PyResult<()> {
        let (lo, inv_span, grid, roots, nodes, leaves, patience, plateau, criterion, max_tiles) =
            state;
        let criterion =
            Criterion::parse(&criterion).map_err(|e| PyValueError::new_err(e.to_string()))?;
        self.tree = AdaptiveTree::from_state(AtcState {
            lo,
            inv_span,
            grid,
            roots,
            nodes,
            leaves,
            patience,
            plateau,
            criterion,
            max_tiles,
        })
        .map_err(|e| PyValueError::new_err(e.to_string()))?;
        Ok(())
    }

    fn bounds<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray3<f64>>> {
        let dims = self.tree.dims();
        let bounds = self.tree.bounds();
        let flat: Vec<f64> = bounds
            .iter()
            .flat_map(|(lo, hi)| lo.iter().zip(hi).flat_map(|(&l, &h)| [l, h]))
            .collect();
        let shaped = Array3::from_shape_vec((bounds.len(), dims, 2), flat)
            .map_err(|e| PyValueError::new_err(e.to_string()))?;
        Ok(shaped.into_pyarray(py))
    }
}
