use std::fmt;

#[derive(Debug, Clone, PartialEq)]
pub enum AtcError {
    NoDims,
    DimMismatch { expected: usize, got: usize },
    NonFinite { what: &'static str },
    EmptyRange { dim: usize },
    ZeroTiles { dim: usize },
    TooManyTiles,
    MaxTilesBelowInitial { max: usize, initial: usize },
    NoActions,
    SuccessorsLength { expected: usize, got: usize },
    UnknownCriterion { name: String },
    InvalidState(&'static str),
}

impl fmt::Display for AtcError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::NoDims => write!(f, "at least one dim is required"),
            Self::DimMismatch { expected, got } => {
                write!(f, "expected {expected} dims, got {got}")
            }
            Self::NonFinite { what } => write!(f, "{what} must be finite"),
            Self::EmptyRange { dim } => write!(f, "dim {dim}: lo must be below hi"),
            Self::ZeroTiles { dim } => write!(f, "dim {dim}: initial_tiles must be at least 1"),
            Self::TooManyTiles => write!(f, "initial tile grid is too large"),
            Self::MaxTilesBelowInitial { max, initial } => {
                write!(f, "max_tiles {max} is below the {initial} initial tiles")
            }
            Self::NoActions => write!(f, "rewards must have at least one action"),
            Self::SuccessorsLength { expected, got } => {
                write!(f, "successors must have {expected} values, got {got}")
            }
            Self::UnknownCriterion { name } => {
                write!(
                    f,
                    "unknown criterion '{name}'; expected 'value' or 'policy'"
                )
            }
            Self::InvalidState(reason) => write!(f, "invalid adaptive tile state: {reason}"),
        }
    }
}

impl std::error::Error for AtcError {}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Criterion {
    Value,
    Policy,
}

impl Criterion {
    pub fn name(self) -> &'static str {
        match self {
            Self::Value => "value",
            Self::Policy => "policy",
        }
    }

    pub fn parse(name: &str) -> Result<Self, AtcError> {
        match name {
            "value" => Ok(Self::Value),
            "policy" => Ok(Self::Policy),
            _ => Err(AtcError::UnknownCriterion {
                name: name.to_string(),
            }),
        }
    }
}

#[derive(Clone, Copy)]
enum Node {
    Leaf(usize),
    Split {
        dim: usize,
        mid: f64,
        lower: usize,
        upper: usize,
    },
}

struct Leaf {
    node: usize,
    weight: f64,
    sub: Vec<[f64; 2]>,
    counts: Vec<u64>,
    lowest: f64,
    lo: Vec<f64>,
    hi: Vec<f64>,
}

impl Leaf {
    fn new(node: usize, weight: f64, lo: Vec<f64>, hi: Vec<f64>) -> Self {
        Self {
            node,
            weight,
            sub: vec![[0.0; 2]; lo.len()],
            counts: vec![0; lo.len()],
            lowest: f64::INFINITY,
            lo,
            hi,
        }
    }
}

pub type NodeState = (u8, usize, usize, usize, f64);
pub type LeafState = (usize, f64, Vec<[f64; 2]>, Vec<u64>, f64, Vec<f64>, Vec<f64>);

pub struct AtcState {
    pub lo: Vec<f64>,
    pub inv_span: Vec<f64>,
    pub grid: Vec<u32>,
    pub roots: Vec<usize>,
    pub nodes: Vec<NodeState>,
    pub leaves: Vec<LeafState>,
    pub patience: u64,
    pub plateau: u64,
    pub criterion: Criterion,
    pub max_tiles: Option<usize>,
}

pub struct AdaptiveTree {
    lo: Vec<f64>,
    inv_span: Vec<f64>,
    grid: Vec<u32>,
    roots: Vec<usize>,
    nodes: Vec<Node>,
    leaves: Vec<Leaf>,
    patience: u64,
    plateau: u64,
    criterion: Criterion,
    max_tiles: Option<usize>,
}

fn check_finite(value: f64, what: &'static str) -> Result<(), AtcError> {
    if value.is_finite() {
        Ok(())
    } else {
        Err(AtcError::NonFinite { what })
    }
}

fn argmax(values: impl IntoIterator<Item = f64>) -> usize {
    let mut best = (0, f64::NEG_INFINITY);
    for (i, v) in values.into_iter().enumerate() {
        if v > best.1 {
            best = (i, v);
        }
    }
    best.0
}

fn cell_coords(mut cell: usize, tiles: &[u32]) -> Vec<usize> {
    tiles
        .iter()
        .map(|&t| {
            let t = t as usize;
            let c = cell % t;
            cell /= t;
            c
        })
        .collect()
}

fn cell_index(coords: &[usize], tiles: &[u32]) -> usize {
    coords
        .iter()
        .zip(tiles)
        .rev()
        .fold(0, |acc, (&c, &t)| acc * t as usize + c)
}

impl AdaptiveTree {
    pub fn new(
        lo: Vec<f64>,
        hi: Vec<f64>,
        initial_tiles: Vec<u32>,
        patience: u64,
        criterion: Criterion,
        max_tiles: Option<usize>,
    ) -> Result<Self, AtcError> {
        let dims = lo.len();
        if dims == 0 {
            return Err(AtcError::NoDims);
        }
        if hi.len() != dims {
            return Err(AtcError::DimMismatch {
                expected: dims,
                got: hi.len(),
            });
        }
        if initial_tiles.len() != dims {
            return Err(AtcError::DimMismatch {
                expected: dims,
                got: initial_tiles.len(),
            });
        }
        for (dim, (&l, &h)) in lo.iter().zip(&hi).enumerate() {
            check_finite(l, "lo")?;
            check_finite(h, "hi")?;
            if l >= h {
                return Err(AtcError::EmptyRange { dim });
            }
            if initial_tiles[dim] == 0 {
                return Err(AtcError::ZeroTiles { dim });
            }
        }

        let cells = initial_tiles
            .iter()
            .try_fold(1usize, |acc, &t| acc.checked_mul(t as usize))
            .ok_or(AtcError::TooManyTiles)?;
        if let Some(max) = max_tiles
            && max < cells
        {
            return Err(AtcError::MaxTilesBelowInitial {
                max,
                initial: cells,
            });
        }

        let inv_span = lo.iter().zip(&hi).map(|(&l, &h)| 1.0 / (h - l)).collect();
        let mut nodes = Vec::with_capacity(cells);
        let mut leaves = Vec::with_capacity(cells);
        for cell in 0..cells {
            let coords = cell_coords(cell, &initial_tiles);
            let box_lo = coords
                .iter()
                .zip(&initial_tiles)
                .map(|(&c, &t)| c as f64 / t as f64)
                .collect();
            let box_hi = coords
                .iter()
                .zip(&initial_tiles)
                .map(|(&c, &t)| (c + 1) as f64 / t as f64)
                .collect();
            nodes.push(Node::Leaf(cell));
            leaves.push(Leaf::new(cell, 0.0, box_lo, box_hi));
        }

        Ok(Self {
            lo,
            inv_span,
            grid: initial_tiles,
            roots: (0..cells).collect(),
            nodes,
            leaves,
            patience,
            plateau: 0,
            criterion,
            max_tiles,
        })
    }

    pub fn dims(&self) -> usize {
        self.lo.len()
    }

    pub fn to_state(&self) -> AtcState {
        let nodes = self
            .nodes
            .iter()
            .map(|node| match *node {
                Node::Leaf(id) => (0, id, 0, 0, 0.0),
                Node::Split {
                    dim,
                    mid,
                    lower,
                    upper,
                } => (1, dim, lower, upper, mid),
            })
            .collect();
        let leaves = self
            .leaves
            .iter()
            .map(|leaf| {
                (
                    leaf.node,
                    leaf.weight,
                    leaf.sub.clone(),
                    leaf.counts.clone(),
                    leaf.lowest,
                    leaf.lo.clone(),
                    leaf.hi.clone(),
                )
            })
            .collect();
        AtcState {
            lo: self.lo.clone(),
            inv_span: self.inv_span.clone(),
            grid: self.grid.clone(),
            roots: self.roots.clone(),
            nodes,
            leaves,
            patience: self.patience,
            plateau: self.plateau,
            criterion: self.criterion,
            max_tiles: self.max_tiles,
        }
    }

    pub fn from_state(state: AtcState) -> Result<Self, AtcError> {
        let dims = state.lo.len();
        if dims == 0 {
            return Err(AtcError::NoDims);
        }
        for got in [state.inv_span.len(), state.grid.len()] {
            if got != dims {
                return Err(AtcError::DimMismatch {
                    expected: dims,
                    got,
                });
            }
        }
        if let Some(dim) = state.grid.iter().position(|&t| t == 0) {
            return Err(AtcError::ZeroTiles { dim });
        }
        let cells = state
            .grid
            .iter()
            .try_fold(1usize, |acc, &t| acc.checked_mul(t as usize))
            .ok_or(AtcError::TooManyTiles)?;
        let node_count = state.nodes.len();
        let leaf_count = state.leaves.len();
        if state.roots.len() != cells || state.roots.iter().any(|&r| r >= node_count) {
            return Err(AtcError::InvalidState("roots do not match the grid"));
        }

        let nodes = state
            .nodes
            .iter()
            .enumerate()
            .map(|(index, &(kind, a, b, c, mid))| match kind {
                0 if a < leaf_count => Ok(Node::Leaf(a)),
                1 if a < dims && b > index && c > index && b < node_count && c < node_count => {
                    Ok(Node::Split {
                        dim: a,
                        mid,
                        lower: b,
                        upper: c,
                    })
                }
                _ => Err(AtcError::InvalidState("node is out of range")),
            })
            .collect::<Result<Vec<_>, _>>()?;

        let leaves = state
            .leaves
            .into_iter()
            .enumerate()
            .map(|(id, (node, weight, sub, counts, lowest, lo, hi))| {
                let fits = [sub.len(), counts.len(), lo.len(), hi.len()]
                    .iter()
                    .all(|&len| len == dims);
                if !fits || !matches!(nodes.get(node), Some(Node::Leaf(n)) if *n == id) {
                    return Err(AtcError::InvalidState("leaf does not match its node"));
                }
                Ok(Leaf {
                    node,
                    weight,
                    sub,
                    counts,
                    lowest,
                    lo,
                    hi,
                })
            })
            .collect::<Result<Vec<_>, _>>()?;

        Ok(Self {
            lo: state.lo,
            inv_span: state.inv_span,
            grid: state.grid,
            roots: state.roots,
            nodes,
            leaves,
            patience: state.patience,
            plateau: state.plateau,
            criterion: state.criterion,
            max_tiles: state.max_tiles,
        })
    }

    pub fn tiles(&self) -> usize {
        self.leaves.len()
    }

    pub fn leaf(&self, x: &[f64]) -> Result<usize, AtcError> {
        Ok(self.leaf_of_unit(&self.unit(x)?))
    }

    pub fn value(&self, x: &[f64]) -> Result<f64, AtcError> {
        Ok(self.leaves[self.leaf(x)?].weight)
    }

    pub fn bounds(&self) -> Vec<(Vec<f64>, Vec<f64>)> {
        self.leaves
            .iter()
            .map(|leaf| {
                let to_input = |unit: &[f64]| {
                    unit.iter()
                        .zip(&self.lo)
                        .zip(&self.inv_span)
                        .map(|((&u, &l), &inv)| l + u / inv)
                        .collect()
                };
                (to_input(&leaf.lo), to_input(&leaf.hi))
            })
            .collect()
    }

    pub fn update(&mut self, x: &[f64], target: f64, alpha: f64) -> Result<bool, AtcError> {
        check_finite(target, "target")?;
        check_finite(alpha, "alpha")?;
        let u = self.unit(x)?;
        let id = self.leaf_of_unit(&u);

        let halves: Vec<usize> = (0..self.dims())
            .map(|d| self.half(&self.leaves[id], &u, d))
            .collect();
        let leaf = &mut self.leaves[id];
        let delta = target - leaf.weight;
        leaf.weight += alpha * delta;
        for (sub, half) in leaf.sub.iter_mut().zip(halves) {
            sub[half] += alpha * (target - sub[half]);
        }

        let size = delta.abs();
        if size < leaf.lowest {
            leaf.lowest = size;
            self.plateau = 0;
        } else {
            self.plateau += 1;
        }

        if self.plateau > self.patience {
            self.plateau = 0;
            return Ok(self.split());
        }
        Ok(false)
    }

    fn unit(&self, x: &[f64]) -> Result<Vec<f64>, AtcError> {
        if x.len() != self.dims() {
            return Err(AtcError::DimMismatch {
                expected: self.dims(),
                got: x.len(),
            });
        }
        x.iter()
            .enumerate()
            .map(|(d, &v)| {
                check_finite(v, "input")?;
                Ok(((v - self.lo[d]) * self.inv_span[d]).clamp(0.0, 1.0))
            })
            .collect()
    }

    fn leaf_of_unit(&self, u: &[f64]) -> usize {
        let coords: Vec<usize> = u
            .iter()
            .zip(&self.grid)
            .map(|(&ud, &t)| ((ud * t as f64).floor() as usize).min(t as usize - 1))
            .collect();
        let mut node = self.roots[cell_index(&coords, &self.grid)];
        loop {
            match self.nodes[node] {
                Node::Leaf(id) => return id,
                Node::Split {
                    dim,
                    mid,
                    lower,
                    upper,
                } => node = if u[dim] < mid { lower } else { upper },
            }
        }
    }

    fn half(&self, leaf: &Leaf, u: &[f64], dim: usize) -> usize {
        let mid = (leaf.lo[dim] + leaf.hi[dim]) / 2.0;
        usize::from(u[dim] >= mid)
    }

    pub fn observe_policy(
        &mut self,
        successors: &[f64],
        rewards: &[f64],
        gamma: f64,
    ) -> Result<(), AtcError> {
        let actions = rewards.len();
        let dims = self.dims();
        if actions == 0 {
            return Err(AtcError::NoActions);
        }
        if successors.len() != actions * dims {
            return Err(AtcError::SuccessorsLength {
                expected: actions * dims,
                got: successors.len(),
            });
        }
        check_finite(gamma, "gamma")?;
        for &reward in rewards {
            check_finite(reward, "reward")?;
        }

        let units: Vec<Vec<f64>> = successors
            .chunks(dims)
            .map(|s| self.unit(s))
            .collect::<Result<_, _>>()?;
        let leaves: Vec<usize> = units.iter().map(|u| self.leaf_of_unit(u)).collect();
        let q: Vec<f64> = rewards
            .iter()
            .zip(&leaves)
            .map(|(&r, &id)| r + gamma * self.leaves[id].weight)
            .collect();
        let best = argmax(q.iter().copied());

        let mut bumps = Vec::new();
        for (a, ((unit, &id), &reward)) in units.iter().zip(&leaves).zip(rewards).enumerate() {
            let leaf = &self.leaves[id];
            for (dim, sub) in leaf.sub.iter().enumerate() {
                let half = self.half(leaf, unit, dim);
                let alternative = q.iter().enumerate().map(|(i, &v)| {
                    if i == a {
                        reward + gamma * sub[half]
                    } else {
                        v
                    }
                });
                if argmax(alternative) != best {
                    bumps.push((id, dim));
                }
            }
        }
        for (id, dim) in bumps {
            self.leaves[id].counts[dim] += 1;
        }
        Ok(())
    }

    fn split(&mut self) -> bool {
        if self.max_tiles.is_some_and(|max| self.leaves.len() >= max) {
            return false;
        }

        let mut best = None;
        let mut best_score = 0.0;
        for (id, leaf) in self.leaves.iter().enumerate() {
            for (dim, sub) in leaf.sub.iter().enumerate() {
                let score = match self.criterion {
                    Criterion::Value => (sub[1] - sub[0]).abs(),
                    Criterion::Policy => leaf.counts[dim] as f64,
                };
                if score > best_score {
                    best_score = score;
                    best = Some((id, dim));
                }
            }
        }
        let Some((id, dim)) = best else {
            return false;
        };

        let new_id = self.leaves.len();
        let lower_node = self.nodes.len();
        let upper_node = lower_node + 1;
        let parent = &self.leaves[id];
        let mid = (parent.lo[dim] + parent.hi[dim]) / 2.0;
        let mut lower_hi = parent.hi.clone();
        lower_hi[dim] = mid;
        let mut upper_lo = parent.lo.clone();
        upper_lo[dim] = mid;
        let lower = Leaf::new(lower_node, parent.sub[dim][0], parent.lo.clone(), lower_hi);
        let upper = Leaf::new(upper_node, parent.sub[dim][1], upper_lo, parent.hi.clone());

        let parent_node = parent.node;
        self.nodes.push(Node::Leaf(id));
        self.nodes.push(Node::Leaf(new_id));
        self.nodes[parent_node] = Node::Split {
            dim,
            mid,
            lower: lower_node,
            upper: upper_node,
        };
        self.leaves[id] = lower;
        self.leaves.push(upper);
        true
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tree(
        lo: Vec<f64>,
        hi: Vec<f64>,
        tiles: Vec<u32>,
        patience: u64,
        max_tiles: Option<usize>,
    ) -> AdaptiveTree {
        AdaptiveTree::new(lo, hi, tiles, patience, Criterion::Value, max_tiles).expect("valid tree")
    }

    fn unit_line(tiles: u32, patience: u64) -> AdaptiveTree {
        tree(vec![0.0], vec![1.0], vec![tiles], patience, None)
    }

    fn unit_square(tiles: [u32; 2], patience: u64) -> AdaptiveTree {
        tree(
            vec![0.0, 0.0],
            vec![1.0, 1.0],
            tiles.to_vec(),
            patience,
            None,
        )
    }

    fn update(tree: &mut AdaptiveTree, x: &[f64], target: f64, alpha: f64) -> bool {
        tree.update(x, target, alpha).expect("finite update")
    }

    fn value(tree: &AdaptiveTree, x: &[f64]) -> f64 {
        tree.value(x).expect("valid input")
    }

    fn splits_within(tree: &mut AdaptiveTree, x: &[f64], calls: usize) -> bool {
        (0..calls).any(|_| update(tree, x, 0.0, 0.0))
    }

    mod locating {
        use super::*;

        #[test]
        fn first_dim_varies_fastest_across_the_grid() {
            let t = unit_square([2, 3], 10);

            assert_eq!(t.tiles(), 6);
            assert_eq!(t.leaf(&[0.1, 0.1]), Ok(0));
            assert_eq!(t.leaf(&[0.9, 0.1]), Ok(1));
            assert_eq!(t.leaf(&[0.1, 0.9]), Ok(4));
            assert_eq!(t.leaf(&[0.9, 0.9]), Ok(5));
        }

        #[test]
        fn a_point_on_an_interior_edge_belongs_to_the_upper_cell() {
            let t = tree(vec![10.0], vec![20.0], vec![2], 10, None);

            assert_eq!(t.leaf(&[10.0]), Ok(0));
            assert_eq!(t.leaf(&[15.0]), Ok(1));
        }

        #[test]
        fn inputs_outside_the_range_use_the_boundary_tiles() {
            let t = unit_square([2, 3], 10);

            assert_eq!(t.leaf(&[-5.0, -5.0]), Ok(0));
            assert_eq!(t.leaf(&[7.0, 7.0]), Ok(5));
        }

        #[test]
        fn rejects_non_finite_input() {
            let t = unit_line(2, 10);

            assert_eq!(
                t.leaf(&[f64::NAN]),
                Err(AtcError::NonFinite { what: "input" })
            );
            assert_eq!(
                t.leaf(&[f64::INFINITY]),
                Err(AtcError::NonFinite { what: "input" })
            );
        }

        #[test]
        fn rejects_input_with_the_wrong_length() {
            let t = unit_line(2, 10);

            assert_eq!(
                t.leaf(&[0.5, 0.5]),
                Err(AtcError::DimMismatch {
                    expected: 1,
                    got: 2
                })
            );
        }
    }

    mod updates {
        use super::*;

        #[test]
        fn weight_moves_by_alpha_times_the_error() {
            let mut t = unit_line(1, 100);

            update(&mut t, &[0.25], 1.0, 0.5);
            assert_eq!(value(&t, &[0.25]), 0.5);

            update(&mut t, &[0.25], 1.0, 0.5);
            assert_eq!(value(&t, &[0.25]), 0.75);
        }

        #[test]
        fn only_the_sub_tile_on_the_input_side_is_updated() {
            let mut lower = unit_line(1, 0);
            update(&mut lower, &[0.25], 1.0, 1.0);
            assert!(!update(&mut lower, &[0.25], 1.0, 0.0));
            assert!(update(&mut lower, &[0.25], 1.0, 0.0));
            assert_eq!(value(&lower, &[0.25]), 1.0);
            assert_eq!(value(&lower, &[0.75]), 0.0);

            let mut upper = unit_line(1, 0);
            update(&mut upper, &[0.75], 1.0, 1.0);
            assert!(!update(&mut upper, &[0.75], 1.0, 0.0));
            assert!(update(&mut upper, &[0.75], 1.0, 0.0));
            assert_eq!(value(&upper, &[0.25]), 0.0);
            assert_eq!(value(&upper, &[0.75]), 1.0);
        }
    }

    mod plateau {
        use super::*;

        #[test]
        fn split_waits_for_more_than_patience_non_improving_updates() {
            let mut t = unit_line(1, 3);
            update(&mut t, &[0.25], 1.0, 1.0);

            let results: Vec<bool> = (0..5).map(|_| update(&mut t, &[0.25], 1.0, 0.0)).collect();

            assert_eq!(results, [false, false, false, false, true]);
        }

        #[test]
        fn a_new_lowest_error_resets_the_plateau_count() {
            let mut t = unit_line(1, 2);
            update(&mut t, &[0.25], 1.0, 1.0);

            let targets = [1.5, 1.75, 1.9, 1.4, 1.45, 1.5, 1.5];
            let results: Vec<bool> = targets
                .iter()
                .map(|&target| update(&mut t, &[0.25], target, 0.0))
                .collect();

            assert_eq!(results, [false, false, false, false, false, false, true]);
        }
    }

    mod splitting {
        use super::*;

        // Sub-tile gaps are 0.5 along dim 0 and 1.0 along dim 1, so dim 1 must win.
        fn square_with_gaps() -> AdaptiveTree {
            let mut t = unit_square([1, 1], 10);
            update(&mut t, &[0.25, 0.25], 0.5, 1.0);
            update(&mut t, &[0.75, 0.75], 1.0, 1.0);
            update(&mut t, &[0.75, 0.25], 0.0, 1.0);
            t
        }

        #[test]
        fn split_halves_the_chosen_dim_and_keeps_the_lower_id() {
            let mut t = square_with_gaps();

            assert!(splits_within(&mut t, &[0.25, 0.25], 50));

            assert_eq!(t.tiles(), 2);
            assert_eq!(t.leaf(&[0.25, 0.25]), Ok(0));
            assert_eq!(t.leaf(&[0.25, 0.75]), Ok(1));
            assert_eq!(
                t.bounds(),
                [
                    (vec![0.0, 0.0], vec![1.0, 0.5]),
                    (vec![0.0, 0.5], vec![1.0, 1.0]),
                ]
            );
        }

        #[test]
        fn children_take_the_sub_tile_weights_of_the_chosen_dim() {
            let mut t = square_with_gaps();

            assert!(splits_within(&mut t, &[0.25, 0.25], 50));

            assert_eq!(value(&t, &[0.25, 0.25]), 0.0);
            assert_eq!(value(&t, &[0.25, 0.75]), 1.0);
        }

        #[test]
        fn no_split_when_every_sub_tile_gap_is_zero() {
            let mut t = unit_line(1, 0);

            assert!(!update(&mut t, &[0.25], 1.0, 0.0));
            assert!(!update(&mut t, &[0.25], 1.0, 0.0));
            assert!(!update(&mut t, &[0.25], 1.0, 0.0));

            assert_eq!(t.tiles(), 1);
        }

        #[test]
        fn max_tiles_caps_the_leaf_count() {
            let mut t = tree(vec![0.0], vec![1.0], vec![1], 0, Some(2));
            update(&mut t, &[0.25], 1.0, 1.0);

            assert!(splits_within(&mut t, &[0.25], 50));
            assert!(!splits_within(&mut t, &[0.25], 50));
            assert_eq!(t.tiles(), 2);
        }
    }

    mod policy {
        use super::*;

        fn policy_square(tiles: [u32; 2], patience: u64) -> AdaptiveTree {
            AdaptiveTree::new(
                vec![0.0, 0.0],
                vec![1.0, 1.0],
                tiles.to_vec(),
                patience,
                Criterion::Policy,
                None,
            )
            .expect("valid tree")
        }

        // Leaf weight 1 with lower sub-tiles at 1 and upper sub-tiles at 0 in both dims.
        fn seeded() -> AdaptiveTree {
            let mut t = policy_square([1, 1], 0);
            update(&mut t, &[0.25, 0.25], 1.0, 1.0);
            t
        }

        fn observe(t: &mut AdaptiveTree, successors: &[f64], rewards: &[f64], gamma: f64) {
            t.observe_policy(successors, rewards, gamma)
                .expect("valid observation");
        }

        #[test]
        fn a_sub_tile_that_flips_the_greedy_action_counts_for_that_dim() {
            let mut t = seeded();

            observe(&mut t, &[0.75, 0.25, 0.25, 0.25], &[0.0, 0.0], 1.0);

            assert!(splits_within(&mut t, &[0.25, 0.25], 50));
            assert_eq!(t.bounds()[0], (vec![0.0, 0.0], vec![0.5, 1.0]));
        }

        #[test]
        fn a_sub_tile_that_keeps_the_greedy_action_does_not_count() {
            let mut t = seeded();

            observe(&mut t, &[0.25, 0.25, 0.25, 0.25], &[0.0, 0.0], 1.0);

            assert!(!splits_within(&mut t, &[0.25, 0.25], 50));
            assert_eq!(t.tiles(), 1);
        }

        #[test]
        fn split_picks_the_largest_counter() {
            let mut t = seeded();

            observe(&mut t, &[0.75, 0.25, 0.25, 0.25], &[0.0, 0.0], 1.0);
            observe(&mut t, &[0.25, 0.75, 0.75, 0.25], &[0.0, 0.0], 1.0);
            observe(&mut t, &[0.25, 0.75, 0.75, 0.25], &[0.0, 0.0], 1.0);

            assert!(splits_within(&mut t, &[0.25, 0.25], 50));
            assert_eq!(t.bounds()[0], (vec![0.0, 0.0], vec![1.0, 0.5]));
        }

        #[test]
        fn gamma_zero_makes_successor_values_irrelevant() {
            let mut t = seeded();

            observe(&mut t, &[0.75, 0.25, 0.25, 0.25], &[0.0, 0.0], 0.0);

            assert!(!splits_within(&mut t, &[0.25, 0.25], 50));
        }

        #[test]
        fn rejects_empty_rewards() {
            let mut t = seeded();

            assert_eq!(
                t.observe_policy(&[], &[], 1.0).err(),
                Some(AtcError::NoActions)
            );
        }

        #[test]
        fn rejects_successors_that_do_not_match_the_actions() {
            let mut t = seeded();

            assert_eq!(
                t.observe_policy(&[0.5, 0.5, 0.5], &[0.0, 0.0], 1.0).err(),
                Some(AtcError::SuccessorsLength {
                    expected: 4,
                    got: 3
                })
            );
        }

        #[test]
        fn rejects_non_finite_gamma_and_rewards() {
            let mut t = seeded();

            assert_eq!(
                t.observe_policy(&[0.5, 0.5], &[0.0], f64::NAN).err(),
                Some(AtcError::NonFinite { what: "gamma" })
            );
            assert_eq!(
                t.observe_policy(&[0.5, 0.5], &[f64::INFINITY], 1.0).err(),
                Some(AtcError::NonFinite { what: "reward" })
            );
        }

        #[test]
        fn parses_only_known_criterion_names() {
            assert_eq!(Criterion::parse("policy"), Ok(Criterion::Policy));
            assert_eq!(
                Criterion::parse("Value"),
                Err(AtcError::UnknownCriterion {
                    name: "Value".to_string()
                })
            );
        }
    }

    mod pickling {
        use super::*;

        fn grown() -> AdaptiveTree {
            let mut t = unit_line(2, 5);
            for i in 0..3000 {
                let x = (i as f64 * 0.37).fract();
                let target = if x < 0.3 { 0.0 } else { 1.0 };
                update(&mut t, &[x], target, 0.1);
            }
            t
        }

        #[test]
        fn restored_tree_matches_the_original_and_keeps_learning_identically() {
            let mut original = grown();
            assert!(original.tiles() > 2);
            let mut restored = AdaptiveTree::from_state(original.to_state()).expect("valid state");

            assert_eq!(restored.tiles(), original.tiles());
            assert_eq!(restored.bounds(), original.bounds());
            for i in 0..50 {
                let x = [i as f64 / 49.0];
                assert_eq!(restored.leaf(&x), original.leaf(&x));
                assert_eq!(value(&restored, &x), value(&original, &x));
            }

            for i in 0..300 {
                let x = [(i as f64 * 0.61).fract()];
                let target = if x[0] < 0.6 { 0.2 } else { 0.9 };
                assert_eq!(
                    update(&mut restored, &x, target, 0.1),
                    update(&mut original, &x, target, 0.1)
                );
            }
            assert_eq!(restored.bounds(), original.bounds());
        }

        #[test]
        fn rejects_a_child_index_outside_the_node_arena() {
            let mut state = grown().to_state();
            let split = state
                .nodes
                .iter()
                .position(|node| node.0 == 1)
                .expect("the grown tree has a split");
            state.nodes[split].2 = state.nodes.len();

            assert_eq!(
                AdaptiveTree::from_state(state).err(),
                Some(AtcError::InvalidState("node is out of range"))
            );
        }
    }

    mod validation {
        use super::*;

        #[test]
        fn rejects_zero_dims() {
            let e = AdaptiveTree::new(vec![], vec![], vec![], 1, Criterion::Value, None).err();

            assert_eq!(e, Some(AtcError::NoDims));
        }

        #[test]
        fn rejects_bounds_or_tiles_of_the_wrong_length() {
            let hi_short = AdaptiveTree::new(
                vec![0.0, 0.0],
                vec![1.0],
                vec![1, 1],
                1,
                Criterion::Value,
                None,
            )
            .err();
            let tiles_short = AdaptiveTree::new(
                vec![0.0, 0.0],
                vec![1.0, 1.0],
                vec![1],
                1,
                Criterion::Value,
                None,
            )
            .err();

            assert_eq!(
                hi_short,
                Some(AtcError::DimMismatch {
                    expected: 2,
                    got: 1
                })
            );
            assert_eq!(
                tiles_short,
                Some(AtcError::DimMismatch {
                    expected: 2,
                    got: 1
                })
            );
        }

        #[test]
        fn rejects_empty_or_non_finite_ranges() {
            let empty = AdaptiveTree::new(
                vec![0.0, 1.0],
                vec![1.0, 1.0],
                vec![1, 1],
                1,
                Criterion::Value,
                None,
            )
            .err();
            let nan = AdaptiveTree::new(
                vec![f64::NAN],
                vec![1.0],
                vec![1],
                1,
                Criterion::Value,
                None,
            )
            .err();

            assert_eq!(empty, Some(AtcError::EmptyRange { dim: 1 }));
            assert_eq!(nan, Some(AtcError::NonFinite { what: "lo" }));
        }

        #[test]
        fn rejects_zero_initial_tiles() {
            let e = AdaptiveTree::new(
                vec![0.0, 0.0],
                vec![1.0, 1.0],
                vec![1, 0],
                1,
                Criterion::Value,
                None,
            )
            .err();

            assert_eq!(e, Some(AtcError::ZeroTiles { dim: 1 }));
        }

        #[test]
        fn rejects_a_grid_too_large_to_index() {
            let e = AdaptiveTree::new(
                vec![0.0; 3],
                vec![1.0; 3],
                vec![u32::MAX; 3],
                1,
                Criterion::Value,
                None,
            )
            .err();

            assert_eq!(e, Some(AtcError::TooManyTiles));
        }

        #[test]
        fn rejects_max_tiles_below_the_initial_grid() {
            let e = AdaptiveTree::new(
                vec![0.0, 0.0],
                vec![1.0, 1.0],
                vec![2, 2],
                1,
                Criterion::Value,
                Some(3),
            )
            .err();

            assert_eq!(
                e,
                Some(AtcError::MaxTilesBelowInitial { max: 3, initial: 4 })
            );
        }

        #[test]
        fn rejects_non_finite_target_and_alpha() {
            let mut t = unit_line(1, 10);

            assert_eq!(
                t.update(&[0.5], f64::NAN, 0.1),
                Err(AtcError::NonFinite { what: "target" })
            );
            assert_eq!(
                t.update(&[0.5], 1.0, f64::INFINITY),
                Err(AtcError::NonFinite { what: "alpha" })
            );
        }
    }
}
