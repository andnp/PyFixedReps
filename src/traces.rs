use std::collections::HashMap;

use numpy::{IntoPyArray, PyArray1, PyReadonlyArray1, PyReadwriteArray1};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

use crate::sparse::{check_values_shape, checked_index, checked_indices};

#[derive(Clone, Copy)]
enum Kind {
    Replacing,
    Accumulating,
}

impl Kind {
    fn parse(kind: &str) -> PyResult<Self> {
        match kind {
            "replacing" => Ok(Self::Replacing),
            "accumulating" => Ok(Self::Accumulating),
            _ => Err(PyValueError::new_err(format!(
                "kind must be 'replacing' or 'accumulating', got '{kind}'"
            ))),
        }
    }

    fn name(self) -> &'static str {
        match self {
            Self::Replacing => "replacing",
            Self::Accumulating => "accumulating",
        }
    }
}

type State = (usize, String, f64, Vec<i64>, Vec<f64>);

#[pyclass(module = "PyFixedReps._rust")]
pub struct SparseTraces {
    features: usize,
    kind: Kind,
    threshold: f64,
    traces: HashMap<usize, f64>,
}

impl SparseTraces {
    fn build(features: usize, kind: &str, threshold: f64) -> PyResult<Self> {
        if features == 0 {
            return Err(PyValueError::new_err("features must be at least 1"));
        }
        if threshold.is_nan() || threshold < 0.0 {
            return Err(PyValueError::new_err(format!(
                "threshold must be non-negative, got {threshold}"
            )));
        }
        Ok(Self {
            features,
            kind: Kind::parse(kind)?,
            threshold,
            traces: HashMap::new(),
        })
    }
}

#[pymethods]
impl SparseTraces {
    #[new]
    #[pyo3(signature = (features, *, kind="accumulating", threshold=1e-8))]
    fn new(features: usize, kind: &str, threshold: f64) -> PyResult<Self> {
        Self::build(features, kind, threshold)
    }

    fn decay(&mut self, factor: f64) {
        let threshold = self.threshold;
        self.traces.retain(|_, e| {
            *e *= factor;
            e.abs() >= threshold
        });
    }

    #[pyo3(signature = (idx, values=None))]
    fn add(
        &mut self,
        idx: PyReadonlyArray1<'_, i64>,
        values: Option<PyReadonlyArray1<'_, f64>>,
    ) -> PyResult<()> {
        let idx = idx.as_array();
        let values = values.as_ref().map(|v| v.as_array());
        if let Some(v) = &values {
            check_values_shape(&idx.raw_dim(), &v.raw_dim())?;
        }
        let indices = checked_indices(idx, self.features)?;
        for (k, i) in indices.into_iter().enumerate() {
            let value = values.as_ref().map_or(1.0, |v| v[k]);
            match self.kind {
                Kind::Accumulating => *self.traces.entry(i).or_insert(0.0) += value,
                Kind::Replacing => {
                    self.traces.insert(i, value);
                }
            }
        }
        Ok(())
    }

    fn apply(&self, mut w: PyReadwriteArray1<'_, f64>, step: f64) -> PyResult<()> {
        let mut w = w.as_array_mut();
        if w.len() != self.features {
            return Err(PyValueError::new_err(format!(
                "w has length {} but traces track {} features",
                w.len(),
                self.features
            )));
        }
        for (&i, &e) in &self.traces {
            w[i] += step * e;
        }
        Ok(())
    }

    fn clear(&mut self) {
        self.traces.clear();
    }

    fn __len__(&self) -> usize {
        self.traces.len()
    }

    fn to_dense<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        let mut dense = vec![0.0; self.features];
        for (&i, &e) in &self.traces {
            dense[i] = e;
        }
        dense.into_pyarray(py)
    }

    fn __getnewargs__(&self) -> (usize,) {
        (self.features,)
    }

    fn __getstate__(&self) -> State {
        let mut entries: Vec<(usize, f64)> = self.traces.iter().map(|(&i, &e)| (i, e)).collect();
        entries.sort_unstable_by_key(|&(i, _)| i);
        let (indices, values) = entries.into_iter().map(|(i, e)| (i as i64, e)).unzip();
        (
            self.features,
            self.kind.name().to_string(),
            self.threshold,
            indices,
            values,
        )
    }

    fn __setstate__(&mut self, state: State) -> PyResult<()> {
        let (features, kind, threshold, indices, values) = state;
        let mut restored = Self::build(features, &kind, threshold)?;
        restored.traces = indices
            .into_iter()
            .zip(values)
            .map(|(i, e)| Ok((checked_index(i, features)?, e)))
            .collect::<PyResult<HashMap<usize, f64>>>()?;
        *self = restored;
        Ok(())
    }
}
