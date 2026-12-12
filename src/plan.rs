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
    Discrete {
        input: usize,
        cardinality: u32,
    },
}

#[derive(Debug, Clone)]
pub struct GroupSpec {
    pub axes: Vec<Axis>,
    pub tilings: u32,
    pub offsets: Vec<f64>,
    pub hash_size: Option<u64>,
}

struct Group {
    axes: Vec<Axis>,
    tilings: u32,
    n_cont: usize,
    offsets: Vec<f64>,
    cells: u64,
    base: u64,
    hash_size: Option<u64>,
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
    ZeroCardinality {
        group: usize,
    },
    ZeroHashSize {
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
    DiscreteOutOfRange { dim: usize, value: f64 },
}

fn splitmix64(v: u64) -> u64 {
    let mut z = v.wrapping_add(0x9E37_79B9_7F4A_7C15);
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

fn input_of(axis: &Axis) -> usize {
    match *axis {
        Axis::Continuous { input, .. } | Axis::Discrete { input, .. } => input,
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

            let mut cells: Option<u64> = Some(1);
            for (j, axis) in spec.axes.iter().enumerate() {
                let input = input_of(axis);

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
                let values = match *axis {
                    Axis::Continuous { tiles, .. } => {
                        if tiles == 0 {
                            return Err(PlanError::ZeroTiles { group: g });
                        }
                        tiles
                    }
                    Axis::Discrete { cardinality, .. } => {
                        if cardinality == 0 {
                            return Err(PlanError::ZeroCardinality { group: g });
                        }
                        cardinality
                    }
                };
                cells = cells.and_then(|c| c.checked_mul(u64::from(values)));
            }

            if spec.tilings == 0 {
                return Err(PlanError::ZeroTilings { group: g });
            }

            let n_cont = spec
                .axes
                .iter()
                .filter(|axis| matches!(axis, Axis::Continuous { .. }))
                .count();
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

            let (size, cells) = match spec.hash_size {
                Some(0) => return Err(PlanError::ZeroHashSize { group: g }),
                Some(hash_size) => (hash_size, 0),
                None => {
                    let cells = cells.ok_or(PlanError::Overflow { group: g })?;
                    let size = u64::from(spec.tilings)
                        .checked_mul(cells)
                        .ok_or(PlanError::Overflow { group: g })?;
                    (size, cells)
                }
            };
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
                hash_size: spec.hash_size,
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

    pub fn dims(&self) -> usize {
        self.lo.len()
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
        for (g, group) in self.groups.iter().enumerate() {
            for i in 0..group.tilings as usize {
                let row = &group.offsets[i * group.n_cont..(i + 1) * group.n_cont];

                let mut idx: u64 = 0;
                let mut mult: u64 = 1;
                let mut h = match group.hash_size {
                    Some(_) => splitmix64(splitmix64(g as u64) ^ i as u64),
                    None => 0,
                };
                let mut cont = 0;
                for axis in &group.axes {
                    let (c, values) = match *axis {
                        Axis::Continuous {
                            input,
                            tiles,
                            bound,
                        } => {
                            let u = (x[input] - self.lo[input]) * self.inv_span[input];
                            let c = ((u + row[cont]) * f64::from(tiles)).floor() as i64;
                            cont += 1;
                            let t = i64::from(tiles);
                            let c = match bound {
                                Bound::Clip => c.clamp(0, t - 1),
                                Bound::Wrap => c.rem_euclid(t),
                            };
                            (c, tiles)
                        }
                        Axis::Discrete { input, cardinality } => {
                            let v = x[input];
                            if v.fract() != 0.0 || v < 0.0 || v >= f64::from(cardinality) {
                                return Err(EncodeError::DiscreteOutOfRange {
                                    dim: input,
                                    value: v,
                                });
                            }
                            (v as i64, cardinality)
                        }
                    };
                    match group.hash_size {
                        Some(_) => h = splitmix64(h ^ c as u64),
                        None => {
                            idx += c as u64 * mult;
                            mult *= u64::from(values);
                        }
                    }
                }

                let index = match group.hash_size {
                    Some(hash_size) => group.base + h % hash_size,
                    None => group.base + i as u64 * group.cells + idx,
                };
                out[k] = index as i64;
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
            Self::ZeroCardinality { group } => {
                write!(f, "group {group} has a discrete axis with cardinality 0")
            }
            Self::ZeroHashSize { group } => write!(f, "group {group} has hash_size 0"),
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
            Self::DiscreteOutOfRange { dim, value } => {
                write!(f, "discrete input dim {dim} is not a valid value ({value})")
            }
        }
    }
}

impl std::error::Error for EncodeError {}

#[cfg(test)]
mod tests {
    use super::*;

    fn axis(input: usize, tiles: u32, bound: Bound) -> Axis {
        Axis::Continuous {
            input,
            tiles,
            bound,
        }
    }

    fn group(axes: Vec<Axis>, tilings: u32, offsets: Vec<f64>) -> GroupSpec {
        GroupSpec {
            axes,
            tilings,
            offsets,
            hash_size: None,
        }
    }

    fn unit_plan(dims: usize, groups: Vec<GroupSpec>) -> Plan {
        Plan::new(vec![0.0; dims], vec![1.0; dims], groups).unwrap()
    }

    fn encode(plan: &Plan, x: &[f64]) -> Vec<i64> {
        let mut out = vec![0; plan.active()];
        plan.encode_into(x, &mut out).unwrap();
        out
    }

    fn plan_error(lo: Vec<f64>, hi: Vec<f64>, groups: Vec<GroupSpec>) -> PlanError {
        match Plan::new(lo, hi, groups) {
            Ok(_) => panic!("expected a PlanError"),
            Err(e) => e,
        }
    }

    fn valid_groups() -> Vec<GroupSpec> {
        vec![group(vec![axis(0, 2, Bound::Clip)], 1, vec![0.0])]
    }

    mod encoding {
        use super::*;

        #[test]
        fn one_dim_clip_bounds_the_edges() {
            let plan = unit_plan(1, vec![group(vec![axis(0, 2, Bound::Clip)], 1, vec![0.0])]);

            assert_eq!(encode(&plan, &[0.0]), [0]);
            assert_eq!(encode(&plan, &[0.49]), [0]);
            assert_eq!(encode(&plan, &[0.5]), [1]);
            assert_eq!(encode(&plan, &[1.0]), [1]);
            assert_eq!(encode(&plan, &[-5.0]), [0]);
            assert_eq!(encode(&plan, &[99.0]), [1]);
        }

        #[test]
        fn offset_past_last_tile_wraps_or_clips() {
            let plan_for =
                |bound| unit_plan(1, vec![group(vec![axis(0, 4, bound)], 1, vec![0.25])]);

            // u = 0.9 with offset 0.25 lands in cell (0.9 + 0.25) * 4 = 4.6 -> 4
            assert_eq!(encode(&plan_for(Bound::Wrap), &[0.9]), [0]);
            assert_eq!(encode(&plan_for(Bound::Clip), &[0.9]), [3]);
        }

        #[test]
        fn single_tile_is_always_zero() {
            for bound in [Bound::Clip, Bound::Wrap] {
                let plan = unit_plan(1, vec![group(vec![axis(0, 1, bound)], 1, vec![0.0])]);

                for x in [-3.0, 0.0, 0.7, 42.0] {
                    assert_eq!(encode(&plan, &[x]), [0]);
                }
            }
        }

        #[test]
        fn two_dims_use_mixed_radix_with_first_axis_least_significant() {
            let plan = unit_plan(
                2,
                vec![group(
                    vec![axis(0, 3, Bound::Clip), axis(1, 2, Bound::Clip)],
                    1,
                    vec![0.0, 0.0],
                )],
            );

            assert_eq!(encode(&plan, &[0.9, 0.6]), [5]);
            assert_eq!(encode(&plan, &[0.0, 0.9]), [3]);
        }

        #[test]
        fn second_tiling_is_offset_by_cells() {
            let plan = unit_plan(
                1,
                vec![group(vec![axis(0, 2, Bound::Clip)], 2, vec![0.0, 0.5])],
            );

            // tiling 0 -> cell 0; tiling 1 -> cell 1 at offset 2 (cells)
            assert_eq!(encode(&plan, &[0.3]), [0, 3]);
        }

        #[test]
        fn second_group_starts_after_first_group_size() {
            let plan = unit_plan(
                1,
                vec![
                    group(vec![axis(0, 2, Bound::Clip)], 1, vec![0.0]),
                    group(vec![axis(0, 3, Bound::Clip)], 2, vec![0.0, 0.0]),
                ],
            );

            assert_eq!(plan.features(), 8);
            assert_eq!(plan.active(), 3);
            // group 0: base 0, cell 1 -> 1; group 1: base 2, cell 2 -> 4 and 2 + 3 + 2 = 7
            assert_eq!(encode(&plan, &[0.9]), [1, 4, 7]);
        }

        #[test]
        fn inputs_are_scaled_by_their_own_range() {
            let plan = Plan::new(
                vec![-1.0, 10.0],
                vec![1.0, 20.0],
                vec![group(
                    vec![axis(0, 2, Bound::Clip), axis(1, 2, Bound::Clip)],
                    1,
                    vec![0.0, 0.0],
                )],
            )
            .unwrap();

            assert_eq!(encode(&plan, &[-0.1, 14.9]), [0]);
            assert_eq!(encode(&plan, &[0.0, 15.5]), [3]);
        }

        #[test]
        fn non_finite_input_reports_its_dim() {
            let plan = unit_plan(2, valid_groups());
            let mut out = [0];

            assert!(matches!(
                plan.encode_into(&[0.1, f64::NAN], &mut out),
                Err(EncodeError::NonFinite { dim: 1, .. })
            ));
            assert!(matches!(
                plan.encode_into(&[f64::INFINITY, 0.0], &mut out),
                Err(EncodeError::NonFinite { dim: 0, .. })
            ));
        }

        #[test]
        fn wrong_input_length_is_rejected() {
            let plan = unit_plan(2, valid_groups());

            assert_eq!(
                plan.encode_into(&[0.1], &mut [0]),
                Err(EncodeError::DimMismatch {
                    expected: 2,
                    got: 1
                })
            );
        }
    }

    mod validation {
        use super::*;

        #[test]
        fn rejects_bounds_of_different_lengths() {
            let e = plan_error(vec![0.0, 0.0], vec![1.0], valid_groups());

            assert_eq!(e, PlanError::BoundsLengthMismatch { lo: 2, hi: 1 });
        }

        #[test]
        fn rejects_empty_bounds() {
            let e = plan_error(vec![], vec![], valid_groups());

            assert_eq!(e, PlanError::NoDims);
        }

        #[test]
        fn rejects_non_finite_bound() {
            let e = plan_error(vec![f64::NAN], vec![1.0], valid_groups());

            assert_eq!(e, PlanError::NonFiniteBound { dim: 0 });
        }

        #[test]
        fn rejects_lo_not_below_hi() {
            let e = plan_error(vec![1.0], vec![1.0], valid_groups());

            assert_eq!(e, PlanError::EmptyRange { dim: 0 });
        }

        #[test]
        fn rejects_empty_group_list() {
            let e = plan_error(vec![0.0], vec![1.0], vec![]);

            assert_eq!(e, PlanError::NoGroups);
        }

        #[test]
        fn rejects_group_without_axes() {
            let e = plan_error(vec![0.0], vec![1.0], vec![group(vec![], 1, vec![])]);

            assert_eq!(e, PlanError::NoAxes { group: 0 });
        }

        #[test]
        fn rejects_input_beyond_dims() {
            let e = plan_error(
                vec![0.0],
                vec![1.0],
                vec![group(vec![axis(1, 2, Bound::Clip)], 1, vec![0.0])],
            );

            assert_eq!(
                e,
                PlanError::InputOutOfRange {
                    group: 0,
                    input: 1,
                    dims: 1
                }
            );
        }

        #[test]
        fn rejects_duplicate_input_in_group() {
            let e = plan_error(
                vec![0.0],
                vec![1.0],
                vec![group(
                    vec![axis(0, 2, Bound::Clip), axis(0, 3, Bound::Clip)],
                    1,
                    vec![0.0, 0.0],
                )],
            );

            assert_eq!(e, PlanError::DuplicateInput { group: 0, input: 0 });
        }

        #[test]
        fn rejects_zero_tiles() {
            let e = plan_error(
                vec![0.0],
                vec![1.0],
                vec![group(vec![axis(0, 0, Bound::Clip)], 1, vec![0.0])],
            );

            assert_eq!(e, PlanError::ZeroTiles { group: 0 });
        }

        #[test]
        fn rejects_zero_tilings() {
            let e = plan_error(
                vec![0.0],
                vec![1.0],
                vec![group(vec![axis(0, 2, Bound::Clip)], 0, vec![])],
            );

            assert_eq!(e, PlanError::ZeroTilings { group: 0 });
        }

        #[test]
        fn rejects_offsets_of_wrong_length() {
            let e = plan_error(
                vec![0.0],
                vec![1.0],
                vec![group(vec![axis(0, 2, Bound::Clip)], 2, vec![0.0])],
            );

            assert_eq!(
                e,
                PlanError::OffsetsLength {
                    group: 0,
                    expected: 2,
                    got: 1
                }
            );
        }

        #[test]
        fn rejects_non_finite_offset() {
            let e = plan_error(
                vec![0.0],
                vec![1.0],
                vec![group(vec![axis(0, 2, Bound::Clip)], 1, vec![f64::INFINITY])],
            );

            assert_eq!(e, PlanError::NonFiniteOffset { group: 0 });
        }

        #[test]
        fn rejects_cross_product_overflow() {
            let dims = 64;
            let axes = (0..dims).map(|d| axis(d, 1 << 31, Bound::Clip)).collect();
            let e = plan_error(
                vec![0.0; dims],
                vec![1.0; dims],
                vec![group(axes, 1, vec![0.0; dims])],
            );

            assert_eq!(e, PlanError::Overflow { group: 0 });
        }

        #[test]
        fn rejects_feature_count_above_i64_max() {
            let max = u32::MAX;
            let axes = vec![axis(0, max, Bound::Clip), axis(1, max, Bound::Clip)];
            let e = plan_error(
                vec![0.0; 2],
                vec![1.0; 2],
                vec![group(axes, 1, vec![0.0; 2])],
            );

            assert_eq!(
                e,
                PlanError::TooManyFeatures {
                    features: u64::from(max).pow(2)
                }
            );
        }
    }

    mod discrete {
        use super::*;

        fn discrete(input: usize, cardinality: u32) -> Axis {
            Axis::Discrete { input, cardinality }
        }

        #[test]
        fn continuous_and_discrete_axes_use_mixed_radix() {
            let plan = unit_plan(
                2,
                vec![group(
                    vec![axis(0, 4, Bound::Clip), discrete(1, 3)],
                    1,
                    vec![0.0],
                )],
            );

            assert_eq!(plan.features(), 12);
            // continuous cell 2 (0.6 * 4 = 2.4), discrete value 2 -> 2 + 2 * 4
            assert_eq!(encode(&plan, &[0.6, 2.0]), [10]);
        }

        #[test]
        fn integral_discrete_values_within_cardinality_are_accepted() {
            let plan = unit_plan(1, vec![group(vec![discrete(0, 3)], 1, vec![])]);

            assert_eq!(encode(&plan, &[0.0]), [0]);
            assert_eq!(encode(&plan, &[2.0]), [2]);
        }

        #[test]
        fn non_integral_or_out_of_range_discrete_values_are_rejected() {
            let plan = unit_plan(1, vec![group(vec![discrete(0, 3)], 1, vec![])]);
            let mut out = [0];

            for value in [2.5, 3.0, -1.0] {
                assert_eq!(
                    plan.encode_into(&[value], &mut out),
                    Err(EncodeError::DiscreteOutOfRange { dim: 0, value })
                );
            }
        }

        #[test]
        fn rejects_zero_cardinality() {
            let e = plan_error(
                vec![0.0],
                vec![1.0],
                vec![group(vec![discrete(0, 0)], 1, vec![])],
            );

            assert_eq!(e, PlanError::ZeroCardinality { group: 0 });
        }

        #[test]
        fn offsets_count_only_continuous_axes() {
            let axes = vec![axis(0, 4, Bound::Clip), discrete(1, 3)];
            let ok = Plan::new(
                vec![0.0, 0.0],
                vec![1.0, 1.0],
                vec![group(axes.clone(), 2, vec![0.0, 0.5])],
            );
            assert!(ok.is_ok());

            let e = plan_error(
                vec![0.0, 0.0],
                vec![1.0, 1.0],
                vec![group(axes, 2, vec![0.0; 4])],
            );
            assert_eq!(
                e,
                PlanError::OffsetsLength {
                    group: 0,
                    expected: 2,
                    got: 4
                }
            );
        }
    }

    mod hashed {
        use super::*;

        fn hashed_group(
            axes: Vec<Axis>,
            tilings: u32,
            offsets: Vec<f64>,
            hash_size: u64,
        ) -> GroupSpec {
            GroupSpec {
                axes,
                tilings,
                offsets,
                hash_size: Some(hash_size),
            }
        }

        fn thousand_tile_axes(dims: usize) -> Vec<Axis> {
            (0..dims).map(|d| axis(d, 1000, Bound::Clip)).collect()
        }

        #[test]
        fn indices_stay_within_the_hash_slots() {
            let plan = unit_plan(
                2,
                vec![hashed_group(
                    vec![axis(0, 4, Bound::Clip), axis(1, 4, Bound::Clip)],
                    3,
                    vec![0.0; 6],
                    7,
                )],
            );
            assert_eq!(plan.features(), 7);

            for k in 0..50 {
                let x = [k as f64 / 50.0, (k * 7 % 50) as f64 / 50.0];
                for index in encode(&plan, &x) {
                    assert!((0..7).contains(&index));
                }
            }
        }

        #[test]
        fn same_input_gives_same_indices_across_plans() {
            let groups = || {
                vec![hashed_group(
                    vec![axis(0, 8, Bound::Clip)],
                    4,
                    vec![0.0; 4],
                    13,
                )]
            };
            let first = unit_plan(1, groups());
            let second = unit_plan(1, groups());

            assert_eq!(encode(&first, &[0.42]), encode(&second, &[0.42]));
            assert_eq!(encode(&first, &[0.42]), encode(&first, &[0.42]));
        }

        #[test]
        fn rejects_zero_hash_size() {
            let e = plan_error(
                vec![0.0],
                vec![1.0],
                vec![hashed_group(vec![axis(0, 2, Bound::Clip)], 1, vec![0.0], 0)],
            );

            assert_eq!(e, PlanError::ZeroHashSize { group: 0 });
        }

        #[test]
        fn hashed_group_after_exact_group_starts_at_its_base() {
            let plan = unit_plan(
                1,
                vec![
                    group(vec![axis(0, 4, Bound::Clip)], 1, vec![0.0]),
                    hashed_group(vec![axis(0, 2, Bound::Clip)], 2, vec![0.0, 0.0], 5),
                ],
            );
            assert_eq!(plan.features(), 9);

            for k in 0..20 {
                let out = encode(&plan, &[k as f64 / 20.0]);
                assert!((0..4).contains(&out[0]));
                assert!((4..9).contains(&out[1]));
                assert!((4..9).contains(&out[2]));
            }
        }

        #[test]
        fn huge_cross_product_is_accepted_only_when_hashed() {
            let dims = 30;
            let hashed = Plan::new(
                vec![0.0; dims],
                vec![1.0; dims],
                vec![hashed_group(
                    thousand_tile_axes(dims),
                    1,
                    vec![0.0; dims],
                    4096,
                )],
            )
            .unwrap();
            assert_eq!(hashed.features(), 4096);
            assert!((0..4096).contains(&encode(&hashed, &[0.5; 30])[0]));

            let e = plan_error(
                vec![0.0; dims],
                vec![1.0; dims],
                vec![group(thousand_tile_axes(dims), 1, vec![0.0; dims])],
            );
            assert_eq!(e, PlanError::Overflow { group: 0 });
        }
    }
}
