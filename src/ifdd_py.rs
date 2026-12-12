use numpy::ndarray::Array2;
use numpy::{IntoPyArray, PyArray1, PyArray2, PyReadonlyArray1};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

use crate::ifdd::{FeatureStore, FeatureStoreState};

type NewArgs = (usize, f64, Option<usize>);
type State = (
    usize,
    f64,
    Option<usize>,
    Vec<Vec<usize>>,
    Vec<(Vec<usize>, f64)>,
);

fn indices(x: &PyReadonlyArray1<'_, i64>) -> PyResult<Vec<usize>> {
    x.as_array()
        .iter()
        .map(|&i| {
            usize::try_from(i)
                .map_err(|_| PyValueError::new_err(format!("feature index {i} is negative")))
        })
        .collect()
}

#[pyclass(module = "PyFixedReps._rust")]
pub struct IfddCore {
    store: FeatureStore,
}

#[pymethods]
impl IfddCore {
    #[new]
    #[pyo3(signature = (base, threshold, max_features=None))]
    fn new(base: usize, threshold: f64, max_features: Option<usize>) -> PyResult<Self> {
        let store = FeatureStore::new(base, threshold, max_features)
            .map_err(|e| PyValueError::new_err(e.to_string()))?;
        Ok(Self { store })
    }

    fn features(&self) -> usize {
        self.store.features()
    }

    fn encode<'py>(
        &self,
        py: Python<'py>,
        active: PyReadonlyArray1<'py, i64>,
    ) -> PyResult<Bound<'py, PyArray1<i64>>> {
        let ids = self
            .store
            .encode(&indices(&active)?)
            .map_err(|e| PyValueError::new_err(e.to_string()))?;
        let ids: Vec<i64> = ids.into_iter().map(|id| id as i64).collect();
        Ok(ids.into_pyarray(py))
    }

    fn discover<'py>(
        &mut self,
        py: Python<'py>,
        summary: PyReadonlyArray1<'py, i64>,
        td_error: f64,
    ) -> PyResult<Bound<'py, PyArray2<i64>>> {
        let added = self
            .store
            .discover(&indices(&summary)?, td_error)
            .map_err(|e| PyValueError::new_err(e.to_string()))?;
        let flat: Vec<i64> = added
            .iter()
            .flat_map(|&(id, g, h)| [id as i64, g as i64, h as i64])
            .collect();
        let rows = Array2::from_shape_vec((added.len(), 3), flat)
            .map_err(|e| PyValueError::new_err(e.to_string()))?;
        Ok(rows.into_pyarray(py))
    }

    // __setstate__ replaces the whole store, so the constructor only has to be valid.
    fn __getnewargs__(&self) -> NewArgs {
        (1, 0.0, None)
    }

    fn __getstate__(&self) -> State {
        let s = self.store.to_state();
        (
            s.base,
            s.threshold,
            s.max_features,
            s.conjunctions,
            s.relevance,
        )
    }

    fn __setstate__(&mut self, state: State) -> PyResult<()> {
        let (base, threshold, max_features, conjunctions, relevance) = state;
        self.store = FeatureStore::from_state(FeatureStoreState {
            base,
            threshold,
            max_features,
            conjunctions,
            relevance,
        })
        .map_err(|e| PyValueError::new_err(e.to_string()))?;
        Ok(())
    }
}
