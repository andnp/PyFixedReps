import pickle

import numpy as np
import pytest

from PyFixedReps import IFDD, TileCoder, singletons, sparse_add, sparse_dot


def base_coder() -> TileCoder:
    return TileCoder(2, singletons(range(2), tiles=2, tilings=1), input_ranges=[(0, 1), (0, 1)])


def base_ifdd() -> IFDD:
    return IFDD(base_coder(), threshold=0.0)


def ifdd_with_features(count: int) -> IFDD:
    """Discovers conjunctions from fixed-seed states until the representation has count features."""
    ifdd = base_ifdd()
    rng = np.random.default_rng(0)
    while ifdd.features() < count:
        ifdd.discover(rng.random(2), 1.0)
    return ifdd


def xor_target(x: np.ndarray) -> float:
    return 1.0 if (x[0] >= 0.5) != (x[1] >= 0.5) else 0.0


def train_xor(steps: int, seed: int, threshold: float = 0.5) -> tuple[IFDD, np.ndarray]:
    ifdd = IFDD(base_coder(), threshold=threshold)
    w = np.zeros(ifdd.features())
    rng = np.random.default_rng(seed)
    for _ in range(steps):
        x = rng.random(2)
        idx = ifdd.encode(x)
        delta = float(xor_target(x) - sparse_dot(w, idx))
        sparse_add(w, idx, 0.1 * delta)
        added = ifdd.discover(x, delta)
        if len(added):
            w = ifdd.grow(w, added)
    return ifdd, w


class TestXor:
    def test_discovers_the_conjunction_a_non_separable_target_needs(self):
        """Four base features cannot separate XOR, so iFDD must add at least one conjunction and then fit all four cells."""
        ifdd, w = train_xor(steps=3000, seed=0)

        assert ifdd.features() > 4
        for x0, x1 in [(0.25, 0.25), (0.25, 0.75), (0.75, 0.25), (0.75, 0.75)]:
            x = np.array([x0, x1])
            assert abs(sparse_dot(w, ifdd.encode(x)) - xor_target(x)) < 0.1


class TestGrow:
    def test_a_state_keeps_its_value_when_the_feature_that_discovery_added_is_grown(self):
        """A new feature starts at the sum of its parents, so the value at the state that triggered it does not change."""
        ifdd = base_ifdd()
        w = np.array([0.3, -0.7, 1.1, 0.4])
        x = np.array([0.1, 0.9])
        before = sparse_dot(w, ifdd.encode(x))

        added = ifdd.discover(x, 1.0)
        w = ifdd.grow(w, added)
        after = sparse_dot(w, ifdd.encode(x))

        assert len(added) == 1
        assert np.isclose(before, after)

    def test_new_rows_are_the_sum_of_their_parents_for_2d_weights(self):
        """Each action column gets its own parent sum, so the grown rows match the per-action parent values."""
        w = np.array([[1.0, 10.0], [2.0, 20.0], [3.0, 30.0], [4.0, 40.0]])

        grown = ifdd_with_features(5).grow(w, [[4, 0, 2]])

        assert grown.shape == (5, 2)
        assert np.array_equal(grown[4], [4.0, 40.0])
        assert np.array_equal(grown[:4], w)

    def test_a_parent_added_earlier_in_the_same_call_is_usable(self):
        """Rows are appended in order, so a later row may name an earlier new feature as a parent."""
        w = np.array([1.0, 2.0, 3.0, 4.0])

        grown = ifdd_with_features(6).grow(w, [[4, 0, 2], [5, 4, 1]])

        assert np.array_equal(grown, [1.0, 2.0, 3.0, 4.0, 4.0, 6.0])

    def test_empty_added_returns_the_weights_unchanged(self):
        """No discoveries means no new rows, for both empty list and empty array inputs."""
        w = np.array([1.0, 2.0, 3.0, 4.0])
        ifdd = base_ifdd()

        assert np.array_equal(ifdd.grow(w, []), w)
        assert np.array_equal(ifdd.grow(w, np.empty((0, 3), dtype=np.int64)), w)

    def test_rejects_a_new_index_that_is_not_the_next_feature(self):
        """Each new feature id must equal the current weight count, so rows cannot skip or overwrite indices."""
        with pytest.raises(ValueError):
            base_ifdd().grow(np.array([1.0, 2.0, 3.0, 4.0]), [[5, 0, 1]])

    def test_rejects_a_parent_that_does_not_exist_yet(self):
        """Parents must already be weights, so a row cannot name the feature it is creating."""
        with pytest.raises(ValueError):
            base_ifdd().grow(np.array([1.0, 2.0, 3.0, 4.0]), [[4, 0, 4]])

    def test_rejects_growth_that_does_not_match_the_feature_count(self):
        """Grown weights must have one entry per feature the IFDD reports, so a row it never discovered is rejected."""
        with pytest.raises(ValueError):
            base_ifdd().grow(np.array([1.0, 2.0, 3.0, 4.0]), [[4, 0, 1]])

    def test_rejects_added_rows_that_are_not_triples(self):
        """Each row is [new, parent_g, parent_h]."""
        with pytest.raises(ValueError):
            base_ifdd().grow(np.array([1.0, 2.0, 3.0, 4.0]), [[4, 0]])

    def test_rejects_weights_that_are_not_1d_or_2d(self):
        """Only per-feature or per-feature-per-action weights can grow."""
        with pytest.raises(ValueError):
            base_ifdd().grow(np.zeros((4, 2, 2)), [[4, 0, 1]])


class TestBatchEncode:
    def test_batch_returns_one_array_per_state_equal_to_single_encodes(self):
        """A batch is a list of per-state arrays, and each entry equals the encoding of that state alone."""
        ifdd, _ = train_xor(steps=500, seed=1)
        states = np.random.default_rng(2).random((20, 2))

        batch = ifdd.encode(states)

        assert isinstance(batch, list)
        assert len(batch) == len(states)
        for row, encoded in zip(states, batch):
            assert np.array_equal(encoded, ifdd.encode(row))


class TestPickling:
    def test_restored_representation_keeps_features_and_encodings(self):
        """A checkpoint restores discovered features and encodings, and discovery continues as it would have."""
        ifdd, _ = train_xor(steps=500, seed=3)
        restored = pickle.loads(pickle.dumps(ifdd))
        states = np.random.default_rng(4).random((10, 2))

        assert restored.features() == ifdd.features()
        for x in states:
            assert np.array_equal(restored.encode(x), ifdd.encode(x))
            assert np.array_equal(restored.discover(x, 0.4), ifdd.discover(x, 0.4))


class TestValidation:
    def test_rejects_a_negative_threshold(self):
        """A negative threshold cannot be reached by accumulated magnitudes and is rejected up front."""
        with pytest.raises(ValueError):
            IFDD(base_coder(), threshold=-1.0)

    def test_rejects_max_features_below_the_base(self):
        """max_features counts base features too, so a cap below them is meaningless."""
        with pytest.raises(ValueError):
            IFDD(base_coder(), threshold=1.0, max_features=3)

    def test_rejects_input_with_more_than_two_dimensions(self):
        """Encode takes a state or a batch of states, not a higher-dimensional array."""
        ifdd = IFDD(base_coder(), threshold=1.0)

        with pytest.raises(ValueError):
            ifdd.encode(np.zeros((2, 2, 2)))

    def test_discover_takes_a_single_state(self):
        """Discovery needs one TD error per state, so a batch is rejected."""
        ifdd = IFDD(base_coder(), threshold=1.0)

        with pytest.raises(ValueError):
            ifdd.discover(np.zeros((2, 2)), 1.0)

    def test_rejects_a_non_finite_td_error(self):
        """A NaN TD error would poison the relevance accumulators, so discovery refuses it."""
        ifdd = IFDD(base_coder(), threshold=1.0)

        with pytest.raises(ValueError):
            ifdd.discover(np.array([0.1, 0.9]), float('nan'))
