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
        }
    }
}

impl std::error::Error for AtcError {}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Criterion {
    Value,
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
            lowest: f64::INFINITY,
            lo,
            hi,
        }
    }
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
