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
    discrete: Vec<bool>,
    tilings: u32,
    offsets: Vec<f64>,
    hash_size: Option<u64>,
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
                let n = args.inputs.len();
                if args.tiles.len() != n || args.wrap.len() != n || args.discrete.len() != n {
                    return Err(PyValueError::new_err(format!(
                        "group {g}: inputs, tiles, wrap and discrete must have the same length"
                    )));
                }
                let axes = args
                    .inputs
                    .iter()
                    .zip(&args.tiles)
                    .zip(&args.wrap)
                    .zip(&args.discrete)
                    .map(|(((&input, &tiles), &wrap), &discrete)| {
                        if discrete {
                            Axis::Discrete {
                                input,
                                cardinality: tiles,
                            }
                        } else {
                            Axis::Continuous {
                                input,
                                tiles,
                                bound: if wrap {
                                    plan::Bound::Wrap
                                } else {
                                    plan::Bound::Clip
                                },
                            }
                        }
                    })
                    .collect();
                Ok(GroupSpec {
                    axes,
                    tilings: args.tilings,
                    offsets: args.offsets,
                    hash_size: args.hash_size,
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
