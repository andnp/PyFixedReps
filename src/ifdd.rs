use std::borrow::Cow;
use std::collections::{HashMap, HashSet};
use std::fmt;

#[derive(Debug, Clone, Copy, PartialEq)]
pub enum IfddError {
    NoBase,
    InvalidThreshold,
    MaxBelowBase { max: usize, base: usize },
    BaseOutOfRange { index: usize, base: usize },
    NonFiniteTdError,
    FeatureOutOfRange { id: usize, features: usize },
}

impl fmt::Display for IfddError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::NoBase => write!(f, "base must have at least one feature"),
            Self::InvalidThreshold => write!(f, "threshold must be finite and non-negative"),
            Self::MaxBelowBase { max, base } => {
                write!(f, "max_features {max} is below the {base} base features")
            }
            Self::BaseOutOfRange { index, base } => {
                write!(
                    f,
                    "base index {index} is out of range for {base} base features"
                )
            }
            Self::NonFiniteTdError => write!(f, "td_error must be finite"),
            Self::FeatureOutOfRange { id, features } => {
                write!(f, "feature id {id} is out of range for {features} features")
            }
        }
    }
}

pub struct FeatureStore {
    base: usize,
    conjunctions: Vec<Vec<usize>>,
    lookup: HashMap<Vec<usize>, usize>,
    by_member: Vec<Vec<usize>>,
    relevance: HashMap<Vec<usize>, f64>,
    threshold: f64,
    max_features: Option<usize>,
}

impl FeatureStore {
    pub fn new(
        base: usize,
        threshold: f64,
        max_features: Option<usize>,
    ) -> Result<Self, IfddError> {
        if base == 0 {
            return Err(IfddError::NoBase);
        }
        if !threshold.is_finite() || threshold < 0.0 {
            return Err(IfddError::InvalidThreshold);
        }
        if let Some(max) = max_features.filter(|&max| max < base) {
            return Err(IfddError::MaxBelowBase { max, base });
        }
        Ok(Self {
            base,
            conjunctions: Vec::new(),
            lookup: HashMap::new(),
            by_member: vec![Vec::new(); base],
            relevance: HashMap::new(),
            threshold,
            max_features,
        })
    }

    pub fn features(&self) -> usize {
        self.base + self.conjunctions.len()
    }

    pub fn encode(&self, active: &[usize]) -> Result<Vec<usize>, IfddError> {
        let mut a = active.to_vec();
        a.sort_unstable();
        a.dedup();
        if let Some(&index) = a.last().filter(|&&m| m >= self.base) {
            return Err(IfddError::BaseOutOfRange {
                index,
                base: self.base,
            });
        }

        let mut candidates: Vec<usize> = a
            .iter()
            .flat_map(|&i| self.by_member[i].iter().copied())
            .collect();
        candidates.sort_unstable();
        candidates.dedup();
        candidates.retain(|&k| {
            self.conjunctions[k]
                .iter()
                .all(|m| a.binary_search(m).is_ok())
        });
        candidates.sort_by_key(|&k| (std::cmp::Reverse(self.conjunctions[k].len()), k));

        let mut covered = HashSet::new();
        let mut out = Vec::new();
        for k in candidates {
            let members = &self.conjunctions[k];
            if members.iter().any(|m| !covered.contains(m)) {
                covered.extend(members.iter().copied());
                out.push(self.base + k);
            }
        }
        out.extend(a.iter().copied().filter(|i| !covered.contains(i)));
        out.sort_unstable();
        Ok(out)
    }

    pub fn discover(
        &mut self,
        summary: &[usize],
        td_error: f64,
    ) -> Result<Vec<(usize, usize, usize)>, IfddError> {
        if !td_error.is_finite() {
            return Err(IfddError::NonFiniteTdError);
        }
        let features = self.features();
        if let Some(&id) = summary.iter().find(|&&id| id >= features) {
            return Err(IfddError::FeatureOutOfRange { id, features });
        }

        let magnitude = td_error.abs();
        let mut added = Vec::new();
        for (pos, &g) in summary.iter().enumerate() {
            for &h in &summary[pos + 1..] {
                let mut f: Vec<usize> = self
                    .members(g)
                    .iter()
                    .chain(self.members(h).iter())
                    .copied()
                    .collect();
                f.sort_unstable();
                f.dedup();
                if self.lookup.contains_key(&f) {
                    continue;
                }

                if self.max_features.is_some_and(|max| self.features() >= max) {
                    continue;
                }
                let relevance = self.relevance.entry(f.clone()).or_insert(0.0);
                *relevance += magnitude;
                if *relevance <= self.threshold {
                    continue;
                }

                self.relevance.remove(&f);
                let k = self.conjunctions.len();
                let id = self.base + k;
                for &m in &f {
                    self.by_member[m].push(k);
                }
                self.lookup.insert(f.clone(), id);
                self.conjunctions.push(f);
                added.push((id, g, h));
            }
        }
        Ok(added)
    }

    fn members(&self, id: usize) -> Cow<'_, [usize]> {
        if id < self.base {
            Cow::Owned(vec![id])
        } else {
            Cow::Borrowed(&self.conjunctions[id - self.base])
        }
    }
}
