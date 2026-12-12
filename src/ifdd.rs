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
    InvalidState(&'static str),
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
            Self::InvalidState(reason) => write!(f, "invalid iFDD state: {reason}"),
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct FeatureStoreState {
    pub base: usize,
    pub threshold: f64,
    pub max_features: Option<usize>,
    pub conjunctions: Vec<Vec<usize>>,
    pub relevance: Vec<(Vec<usize>, f64)>,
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

    pub fn to_state(&self) -> FeatureStoreState {
        let mut relevance: Vec<(Vec<usize>, f64)> = self
            .relevance
            .iter()
            .map(|(set, &value)| (set.clone(), value))
            .collect();
        relevance.sort_by(|a, b| a.0.cmp(&b.0));
        FeatureStoreState {
            base: self.base,
            threshold: self.threshold,
            max_features: self.max_features,
            conjunctions: self.conjunctions.clone(),
            relevance,
        }
    }

    pub fn from_state(state: FeatureStoreState) -> Result<Self, IfddError> {
        let mut store = Self::new(state.base, state.threshold, state.max_features)?;
        for set in state.conjunctions {
            store.check_set(&set)?;
            if store.lookup.contains_key(&set) {
                return Err(IfddError::InvalidState("duplicate conjunction"));
            }
            let k = store.conjunctions.len();
            for &m in &set {
                store.by_member[m].push(k);
            }
            store.lookup.insert(set.clone(), store.base + k);
            store.conjunctions.push(set);
        }
        for (set, value) in state.relevance {
            store.check_set(&set)?;
            if store.lookup.contains_key(&set) {
                return Err(IfddError::InvalidState(
                    "relevance recorded for a conjunction",
                ));
            }
            store.relevance.insert(set, value);
        }
        Ok(store)
    }

    fn check_set(&self, set: &[usize]) -> Result<(), IfddError> {
        if set.len() < 2 || !set.windows(2).all(|w| w[0] < w[1]) {
            return Err(IfddError::InvalidState(
                "a conjunction needs at least two sorted, unique members",
            ));
        }
        match set.last() {
            Some(&index) if index >= self.base => Err(IfddError::BaseOutOfRange {
                index,
                base: self.base,
            }),
            _ => Ok(()),
        }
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

#[cfg(test)]
mod tests {
    use super::*;

    fn store(base: usize, threshold: f64, max_features: Option<usize>) -> FeatureStore {
        FeatureStore::new(base, threshold, max_features).expect("valid store")
    }

    fn encode(s: &FeatureStore, active: &[usize]) -> Vec<usize> {
        s.encode(active).expect("valid active set")
    }

    mod encoding {
        use super::*;

        #[test]
        fn without_conjunctions_returns_the_sorted_unique_active_set() {
            let s = store(5, 1.0, None);

            assert_eq!(encode(&s, &[3, 1, 3]), vec![1, 3]);
            assert_eq!(encode(&s, &[]), Vec::<usize>::new());
        }

        #[test]
        fn a_discovered_pair_replaces_its_members_only_when_both_are_active() {
            let mut s = store(3, 0.0, None);
            s.discover(&[0, 1], 1.0).expect("valid discovery");

            assert_eq!(encode(&s, &[0, 1]), vec![3]);
            assert_eq!(encode(&s, &[0]), vec![0]);
        }

        #[test]
        fn overlapping_conjunctions_both_activate_and_cover_every_member() {
            let mut s = store(3, 0.0, None);
            s.discover(&[0, 1], 1.0).expect("valid discovery");
            s.discover(&[1, 2], 1.0).expect("valid discovery");

            assert_eq!(encode(&s, &[0, 1, 2]), vec![3, 4]);
        }

        #[test]
        fn a_larger_conjunction_wins_over_a_smaller_one_it_contains() {
            let mut s = store(3, 0.0, None);
            s.discover(&[0, 1], 1.0).expect("valid discovery");
            let summary = encode(&s, &[0, 1, 2]);
            assert_eq!(summary, vec![2, 3]);

            s.discover(&summary, 1.0).expect("valid discovery");

            assert_eq!(encode(&s, &[0, 1, 2]), vec![4]);
        }

        #[test]
        fn base_index_out_of_range_is_rejected() {
            let s = store(3, 1.0, None);

            assert_eq!(
                s.encode(&[0, 3]),
                Err(IfddError::BaseOutOfRange { index: 3, base: 3 })
            );
        }
    }

    mod discovery {
        use super::*;

        #[test]
        fn adds_only_once_relevance_strictly_exceeds_the_threshold() {
            let mut s = store(3, 1.0, None);

            assert_eq!(s.discover(&[0, 1], 1.0), Ok(vec![]));
            assert_eq!(s.features(), 3);

            assert_eq!(s.discover(&[0, 1], 0.5), Ok(vec![(3, 0, 1)]));
            assert_eq!(s.features(), 4);
        }

        #[test]
        fn relevance_accumulates_the_absolute_td_error_across_calls() {
            let mut s = store(2, 1.0, None);

            assert_eq!(s.discover(&[0, 1], -0.6), Ok(vec![]));
            assert_eq!(s.discover(&[0, 1], -0.6), Ok(vec![(2, 0, 1)]));
        }

        #[test]
        fn returns_each_added_pair_with_its_parents_in_summary_order() {
            let mut s = store(3, 0.0, None);

            assert_eq!(
                s.discover(&[0, 1, 2], 1.0),
                Ok(vec![(3, 0, 1), (4, 0, 2), (5, 1, 2)])
            );
        }

        #[test]
        fn nested_conjunctions_are_flat_unions_regardless_of_grouping() {
            let mut left_first = store(3, 0.0, None);
            left_first.discover(&[0, 1], 1.0).expect("valid discovery");
            left_first.discover(&[2, 3], 1.0).expect("valid discovery");

            let mut right_first = store(3, 0.0, None);
            right_first.discover(&[1, 2], 1.0).expect("valid discovery");
            right_first.discover(&[0, 3], 1.0).expect("valid discovery");

            assert_eq!(encode(&left_first, &[0, 1, 2]), vec![4]);
            assert_eq!(encode(&right_first, &[0, 1, 2]), vec![4]);
        }

        #[test]
        fn never_adds_an_existing_conjunction_twice() {
            let mut s = store(3, 0.0, None);
            s.discover(&[0, 1], 1.0).expect("valid discovery");
            s.discover(&[2, 3], 1.0).expect("valid discovery");
            let features = s.features();

            assert_eq!(s.discover(&[2, 3], 1.0), Ok(vec![]));
            assert_eq!(s.features(), features);
        }

        #[test]
        fn stops_adding_at_max_features() {
            let mut s = store(3, 0.0, Some(4));

            assert_eq!(s.discover(&[0, 1, 2], 1.0), Ok(vec![(3, 0, 1)]));
            assert_eq!(s.features(), 4);
        }

        #[test]
        fn max_features_equal_to_base_disables_discovery() {
            let mut s = store(2, 0.0, Some(2));

            assert_eq!(s.discover(&[0, 1], 1.0), Ok(vec![]));
            assert_eq!(s.features(), 2);
        }
    }

    mod validation {
        use super::*;

        #[test]
        fn rejects_an_empty_base() {
            assert!(matches!(
                FeatureStore::new(0, 1.0, None),
                Err(IfddError::NoBase)
            ));
        }

        #[test]
        fn rejects_a_threshold_that_is_negative_or_not_finite() {
            for threshold in [-0.1, f64::NAN, f64::INFINITY] {
                assert!(matches!(
                    FeatureStore::new(2, threshold, None),
                    Err(IfddError::InvalidThreshold)
                ));
            }
        }

        #[test]
        fn rejects_max_features_below_the_base() {
            assert!(matches!(
                FeatureStore::new(3, 1.0, Some(2)),
                Err(IfddError::MaxBelowBase { max: 2, base: 3 })
            ));
        }

        #[test]
        fn rejects_a_non_finite_td_error() {
            let mut s = store(2, 1.0, None);

            assert!(matches!(
                s.discover(&[0, 1], f64::NAN),
                Err(IfddError::NonFiniteTdError)
            ));
        }

        #[test]
        fn rejects_a_summary_id_beyond_the_feature_count() {
            let mut s = store(3, 1.0, None);

            assert_eq!(
                s.discover(&[0, 3], 1.0),
                Err(IfddError::FeatureOutOfRange { id: 3, features: 3 })
            );
        }
    }

    mod pickling {
        use super::*;

        fn state(
            conjunctions: Vec<Vec<usize>>,
            relevance: Vec<(Vec<usize>, f64)>,
        ) -> FeatureStoreState {
            FeatureStoreState {
                base: 3,
                threshold: 1.0,
                max_features: None,
                conjunctions,
                relevance,
            }
        }

        #[test]
        fn restored_store_keeps_features_and_pending_relevance() {
            let mut original = store(3, 1.0, None);
            original.discover(&[0, 1], 0.5).expect("valid discovery");
            original.discover(&[1, 2], 2.0).expect("valid discovery");
            let saved = original.to_state();

            let mut restored = FeatureStore::from_state(saved.clone()).expect("valid state");

            assert_eq!(restored.to_state(), saved);
            assert_eq!(restored.features(), original.features());
            assert_eq!(encode(&restored, &[0, 1, 2]), encode(&original, &[0, 1, 2]));
            assert_eq!(
                restored.discover(&[0, 1], 0.6),
                original.discover(&[0, 1], 0.6)
            );
        }

        #[test]
        fn rejects_an_unsorted_conjunction() {
            assert!(matches!(
                FeatureStore::from_state(state(vec![vec![1, 0]], vec![])),
                Err(IfddError::InvalidState(_))
            ));
        }

        #[test]
        fn rejects_a_conjunction_member_beyond_the_base() {
            assert_eq!(
                FeatureStore::from_state(state(vec![vec![0, 3]], vec![])).err(),
                Some(IfddError::BaseOutOfRange { index: 3, base: 3 })
            );
        }

        #[test]
        fn rejects_a_duplicate_conjunction() {
            assert!(matches!(
                FeatureStore::from_state(state(vec![vec![0, 1], vec![0, 1]], vec![])),
                Err(IfddError::InvalidState(_))
            ));
        }

        #[test]
        fn rejects_relevance_recorded_for_an_existing_conjunction() {
            assert!(matches!(
                FeatureStore::from_state(state(vec![vec![0, 1]], vec![(vec![0, 1], 0.5)])),
                Err(IfddError::InvalidState(_))
            ));
        }
    }
}
