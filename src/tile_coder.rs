use numpy::{IntoPyArray, PyArray1, PyReadonlyArray1};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

use crate::plan::{self, Axis, GroupSpec, Plan};

#[derive(FromPyObject)]
#[pyo3(from_item_all)]
struct GroupArgs {
    inputs: Vec<usize>,
    tiles: Vec<u32>,
    wrap: Vec<bool>,
    tilings: u32,
    offsets: Vec<f64>,
}

#[pyclass(frozen)]
pub struct TileCoderCore {
    plan: Plan,
}

#[pymethods]
impl TileCoderCore {
    #[new]
    fn new(lo: Vec<f64>, hi: Vec<f64>, groups: Vec<GroupArgs>) -> PyResult<Self> {
        let specs = groups
            .into_iter()
            .enumerate()
            .map(|(g, args)| -> PyResult<GroupSpec> {
                if args.tiles.len() != args.inputs.len() || args.wrap.len() != args.inputs.len() {
                    return Err(PyValueError::new_err(format!(
                        "group {g}: inputs, tiles and wrap must have the same length"
                    )));
                }
                let axes = args
                    .inputs
                    .iter()
                    .zip(&args.tiles)
                    .zip(&args.wrap)
                    .map(|((&input, &tiles), &wrap)| Axis::Continuous {
                        input,
                        tiles,
                        bound: if wrap {
                            plan::Bound::Wrap
                        } else {
                            plan::Bound::Clip
                        },
                    })
                    .collect();
                Ok(GroupSpec {
                    axes,
                    tilings: args.tilings,
                    offsets: args.offsets,
                })
            })
            .collect::<PyResult<Vec<_>>>()?;

        let plan = Plan::new(lo, hi, specs).map_err(|e| PyValueError::new_err(e.to_string()))?;
        Ok(Self { plan })
    }

    fn features(&self) -> u64 {
        self.plan.features()
    }

    fn active(&self) -> usize {
        self.plan.active()
    }

    fn encode<'py>(
        &self,
        py: Python<'py>,
        x: PyReadonlyArray1<'py, f64>,
    ) -> PyResult<Bound<'py, PyArray1<i64>>> {
        let owned: Vec<f64>;
        let input: &[f64] = match x.as_slice() {
            Ok(slice) => slice,
            Err(_) => {
                owned = x.as_array().to_vec();
                &owned
            }
        };

        let mut out = vec![0i64; self.plan.active()];
        self.plan
            .encode_into(input, &mut out)
            .map_err(|e| PyValueError::new_err(e.to_string()))?;
        Ok(out.into_pyarray(py))
    }
}
