use std::fmt;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Bound {
    Clip,
    Wrap,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Axis {
    Continuous {
        input: usize,
        tiles: u32,
        bound: Bound,
    },
}

#[derive(Debug, Clone)]
pub struct GroupSpec {
    pub axes: Vec<Axis>,
    pub tilings: u32,
    pub offsets: Vec<f64>,
}

struct Group {
    axes: Vec<Axis>,
    tilings: u32,
    n_cont: usize,
    offsets: Vec<f64>,
    cells: u64,
    base: u64,
}

pub struct Plan {
    lo: Vec<f64>,
    inv_span: Vec<f64>,
    groups: Vec<Group>,
    active: usize,
    features: u64,
}

#[derive(Debug, Clone, PartialEq)]
pub enum PlanError {
    BoundsLengthMismatch {
        lo: usize,
        hi: usize,
    },
    NoDims,
    NonFiniteBound {
        dim: usize,
    },
    EmptyRange {
        dim: usize,
    },
    NoGroups,
    NoAxes {
        group: usize,
    },
    InputOutOfRange {
        group: usize,
        input: usize,
        dims: usize,
    },
    DuplicateInput {
        group: usize,
        input: usize,
    },
    ZeroTiles {
        group: usize,
    },
    ZeroTilings {
        group: usize,
    },
    OffsetsLength {
        group: usize,
        expected: usize,
        got: usize,
    },
    NonFiniteOffset {
        group: usize,
    },
    Overflow {
        group: usize,
    },
    TooManyFeatures {
        features: u64,
    },
}

#[derive(Debug, Clone, PartialEq)]
pub enum EncodeError {
    DimMismatch { expected: usize, got: usize },
    NonFinite { dim: usize, value: f64 },
}

fn input_of(axis: &Axis) -> usize {
    match *axis {
        Axis::Continuous { input, .. } => input,
    }
}

impl Plan {
    pub fn new(lo: Vec<f64>, hi: Vec<f64>, specs: Vec<GroupSpec>) -> Result<Self, PlanError> {
        if lo.len() != hi.len() {
            return Err(PlanError::BoundsLengthMismatch {
                lo: lo.len(),
                hi: hi.len(),
            });
        }
        if lo.is_empty() {
            return Err(PlanError::NoDims);
        }
        let dims = lo.len();

        let mut inv_span = Vec::with_capacity(dims);
        for (dim, (&l, &h)) in lo.iter().zip(&hi).enumerate() {
            let span = h - l;
            if !l.is_finite() || !h.is_finite() || !span.is_finite() {
                return Err(PlanError::NonFiniteBound { dim });
            }
            if l >= h {
                return Err(PlanError::EmptyRange { dim });
            }
            inv_span.push(1.0 / span);
        }

        if specs.is_empty() {
            return Err(PlanError::NoGroups);
        }

        let mut groups = Vec::with_capacity(specs.len());
        let mut base: u64 = 0;
        let mut active: usize = 0;

        for (g, spec) in specs.into_iter().enumerate() {
            if spec.axes.is_empty() {
                return Err(PlanError::NoAxes { group: g });
            }

            let mut cells: u64 = 1;
            for (j, axis) in spec.axes.iter().enumerate() {
                let input = input_of(axis);
                let Axis::Continuous { tiles, .. } = *axis;

                if input >= dims {
                    return Err(PlanError::InputOutOfRange {
                        group: g,
                        input,
                        dims,
                    });
                }
                if spec.axes[..j].iter().any(|prev| input_of(prev) == input) {
                    return Err(PlanError::DuplicateInput { group: g, input });
                }
                if tiles == 0 {
                    return Err(PlanError::ZeroTiles { group: g });
                }
                cells = cells
                    .checked_mul(u64::from(tiles))
                    .ok_or(PlanError::Overflow { group: g })?;
            }

            if spec.tilings == 0 {
                return Err(PlanError::ZeroTilings { group: g });
            }

            let n_cont = spec.axes.len();
            let expected = (spec.tilings as usize)
                .checked_mul(n_cont)
                .ok_or(PlanError::Overflow { group: g })?;
            if spec.offsets.len() != expected {
                return Err(PlanError::OffsetsLength {
                    group: g,
                    expected,
                    got: spec.offsets.len(),
                });
            }
            if spec.offsets.iter().any(|o| !o.is_finite()) {
                return Err(PlanError::NonFiniteOffset { group: g });
            }

            let size = u64::from(spec.tilings)
                .checked_mul(cells)
                .ok_or(PlanError::Overflow { group: g })?;
            let group_base = base;
            base = base
                .checked_add(size)
                .ok_or(PlanError::Overflow { group: g })?;
            active = active
                .checked_add(spec.tilings as usize)
                .ok_or(PlanError::Overflow { group: g })?;

            groups.push(Group {
                axes: spec.axes,
                tilings: spec.tilings,
                n_cont,
                offsets: spec.offsets,
                cells,
                base: group_base,
            });
        }

        if base > i64::MAX as u64 {
            return Err(PlanError::TooManyFeatures { features: base });
        }

        Ok(Self {
            lo,
            inv_span,
            groups,
            active,
            features: base,
        })
    }

    pub fn features(&self) -> u64 {
        self.features
    }

    pub fn active(&self) -> usize {
        self.active
    }

    pub fn encode_into(&self, x: &[f64], out: &mut [i64]) -> Result<(), EncodeError> {
        let dims = self.lo.len();
        if x.len() != dims {
            return Err(EncodeError::DimMismatch {
                expected: dims,
                got: x.len(),
            });
        }
        if let Some((dim, &value)) = x.iter().enumerate().find(|(_, v)| !v.is_finite()) {
            return Err(EncodeError::NonFinite { dim, value });
        }
        debug_assert_eq!(out.len(), self.active);

        let mut k = 0;
        for group in &self.groups {
            for i in 0..group.tilings as usize {
                let row = &group.offsets[i * group.n_cont..(i + 1) * group.n_cont];

                let mut idx: u64 = 0;
                let mut mult: u64 = 1;
                for (j, axis) in group.axes.iter().enumerate() {
                    let Axis::Continuous {
                        input,
                        tiles,
                        bound,
                    } = *axis;
                    let u = (x[input] - self.lo[input]) * self.inv_span[input];
                    let t = i64::from(tiles);
                    let c = ((u + row[j]) * f64::from(tiles)).floor() as i64;
                    let c = match bound {
                        Bound::Clip => c.clamp(0, t - 1),
                        Bound::Wrap => c.rem_euclid(t),
                    };
                    idx += c as u64 * mult;
                    mult *= u64::from(tiles);
                }

                out[k] = (group.base + i as u64 * group.cells + idx) as i64;
                k += 1;
            }
        }
        Ok(())
    }
}

impl fmt::Display for PlanError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::BoundsLengthMismatch { lo, hi } => {
                write!(f, "lo has {lo} entries but hi has {hi}")
            }
            Self::NoDims => write!(f, "at least one input dimension is required"),
            Self::NonFiniteBound { dim } => {
                write!(f, "bounds for dim {dim} must be finite with a finite span")
            }
            Self::EmptyRange { dim } => write!(f, "lo must be less than hi for dim {dim}"),
            Self::NoGroups => write!(f, "at least one group is required"),
            Self::NoAxes { group } => write!(f, "group {group} has no axes"),
            Self::InputOutOfRange { group, input, dims } => write!(
                f,
                "group {group} uses input {input}, but there are only {dims} dims"
            ),
            Self::DuplicateInput { group, input } => {
                write!(f, "group {group} lists input {input} more than once")
            }
            Self::ZeroTiles { group } => write!(f, "group {group} has an axis with 0 tiles"),
            Self::ZeroTilings { group } => write!(f, "group {group} has 0 tilings"),
            Self::OffsetsLength {
                group,
                expected,
                got,
            } => write!(
                f,
                "group {group} needs {expected} offsets (tilings * continuous axes), got {got}"
            ),
            Self::NonFiniteOffset { group } => {
                write!(f, "group {group} has a non-finite offset")
            }
            Self::Overflow { group } => {
                write!(f, "group {group} exceeds the u64 index space")
            }
            Self::TooManyFeatures { features } => {
                write!(f, "{features} features exceeds i64::MAX")
            }
        }
    }
}

impl std::error::Error for PlanError {}

impl fmt::Display for EncodeError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::DimMismatch { expected, got } => {
                write!(f, "expected {expected} input values, got {got}")
            }
            Self::NonFinite { dim, value } => {
                write!(f, "input dim {dim} is not finite ({value})")
            }
        }
    }
}

impl std::error::Error for EncodeError {}
