use numpy::ndarray::Array2;
use numpy::{IntoPyArray, PyArray1, PyArray2, PyReadonlyArray1, PyReadonlyArray2};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyType;
use rayon::prelude::*;

use crate::plan::{self, Axis, EncodeError, GroupSpec, Plan};

const PARALLEL_MIN_ROWS: usize = 1024;

fn encode_row(
    plan: &Plan,
    (row, (out, input)): (usize, (&mut [i64], &[f64])),
) -> Result<(), (usize, EncodeError)> {
    plan.encode_into(input, out).map_err(|e| (row, e))
}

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

type Reduced<'py> = (Bound<'py, PyType>, (Vec<f64>, Vec<f64>, Py<PyAny>));

#[pyclass(frozen, module = "PyFixedReps._rust")]
pub struct TileCoderCore {
    plan: Plan,
    lo: Vec<f64>,
    hi: Vec<f64>,
    groups: Py<PyAny>,
}

#[pymethods]
impl TileCoderCore {
    #[new]
    fn new(lo: Vec<f64>, hi: Vec<f64>, groups: Bound<'_, PyAny>) -> PyResult<Self> {
        let group_args: Vec<GroupArgs> = groups.extract()?;
        let specs = group_args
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

        let plan = Plan::new(lo.clone(), hi.clone(), specs)
            .map_err(|e| PyValueError::new_err(e.to_string()))?;
        Ok(Self {
            plan,
            lo,
            hi,
            groups: groups.unbind(),
        })
    }

    fn __reduce__<'py>(slf: &Bound<'py, Self>) -> PyResult<Reduced<'py>> {
        let this = slf.get();
        let groups = this.groups.clone_ref(slf.py());
        Ok((slf.get_type(), (this.lo.clone(), this.hi.clone(), groups)))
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

    fn encode_batch<'py>(
        &self,
        py: Python<'py>,
        x: PyReadonlyArray2<'py, f64>,
    ) -> PyResult<Bound<'py, PyArray2<i64>>> {
        let view = x.as_array();
        let (n, cols) = view.dim();
        let dims = self.plan.dims();
        if cols != dims {
            return Err(PyValueError::new_err(format!(
                "expected {dims} columns, got {cols}"
            )));
        }
        let standard = view.as_standard_layout();
        let flat = standard
            .as_slice()
            .expect("as_standard_layout yields contiguous data");

        let active = self.plan.active();
        let mut out = vec![0i64; n * active];
        let plan = &self.plan;
        let first_error = py.detach(|| {
            if n >= PARALLEL_MIN_ROWS {
                out.par_chunks_mut(active)
                    .zip(flat.par_chunks(dims))
                    .enumerate()
                    .map(|item| encode_row(plan, item))
                    .find_first(Result::is_err)
            } else {
                out.chunks_mut(active)
                    .zip(flat.chunks(dims))
                    .enumerate()
                    .map(|item| encode_row(plan, item))
                    .find(Result::is_err)
            }
        });
        if let Some(Err((row, e))) = first_error {
            return Err(PyValueError::new_err(format!("row {row}: {e}")));
        }

        let out = Array2::from_shape_vec((n, active), out)
            .map_err(|e| PyValueError::new_err(e.to_string()))?;
        Ok(out.into_pyarray(py))
    }
}
