import pickle
from typing import Literal, cast

import numpy as np
import pytest

from PyFixedReps import Kanerva

# From the origin, L2 keeps prototypes 1 and 2 (squared 6.25, 4.84 beat 8.0),
# while L-infinity keeps 0 and 2 (2.0 and 2.2 beat 2.5).
SPREAD = [[2.0, 2.0], [2.5, 0.0], [0.0, 2.2]]
ORIGIN = [0.0, 0.0]


def active(rep: Kanerva, s) -> list[int]:
    return sorted(int(i) for i in rep.encode(s))


class TestNearestSelection:
    def test_l2_activates_the_k_closest_prototypes(self):
        """Euclidean distance ranks prototypes; the two closest to the origin are 1 and 2."""
        rep = Kanerva(2, SPREAD, k_nearest=2, metric='l2')

        assert active(rep, ORIGIN) == [1, 2]

    def test_linf_activates_the_k_closest_by_largest_coordinate_gap(self):
        """Chebyshev distance ranks by the worst coordinate; the two closest are 0 and 2."""
        rep = Kanerva(2, SPREAD, k_nearest=2, metric='linf')

        assert active(rep, ORIGIN) == [0, 2]

    def test_l2_is_the_default_metric(self):
        """Omitting metric gives the same active set as metric='l2'."""
        default = Kanerva(2, SPREAD, k_nearest=2)
        explicit = Kanerva(2, SPREAD, k_nearest=2, metric='l2')

        assert np.array_equal(default.encode(ORIGIN), explicit.encode(ORIGIN))

    def test_ties_at_the_cut_go_to_the_lower_index(self):
        """Four prototypes are all at distance 1; k=2 keeps the two lowest indices."""
        rep = Kanerva(2, [[1.0, 0.0], [0.0, 1.0], [-1.0, 0.0], [0.0, -1.0]], k_nearest=2)

        assert active(rep, ORIGIN) == [0, 1]

    def test_k_equal_to_prototype_count_activates_every_prototype(self):
        """With k equal to the prototype count, every prototype is active regardless of metric."""
        rep = Kanerva(2, SPREAD, k_nearest=3, metric='linf')

        assert active(rep, [0.3, 0.9]) == [0, 1, 2]

    def test_active_indices_are_sorted_ascending(self):
        """The nearest prototype can have the highest index; output is still ascending."""
        rep = Kanerva(2, [[9.0, 9.0], [8.0, 8.0], [0.5, 0.5]], k_nearest=2)

        indices = rep.encode(ORIGIN)

        assert np.array_equal(indices, [1, 2])


class TestInputUnits:
    def test_prototypes_in_input_units_are_matched_against_states_in_input_units(self):
        """Ranges (0, 100) and (0, 1) make raw and unit distances disagree; the unit one wins.

        Unit coordinates: prototypes (0.5, 0) and (0, 0.5), state (0.4, 0.5).
        Raw coordinates would pick prototype 0 instead.
        """
        rep = Kanerva(
            2,
            [[50.0, 0.0], [0.0, 0.5]],
            k_nearest=1,
            input_ranges=[(0.0, 100.0), (0.0, 1.0)],
        )

        assert active(rep, [40.0, 0.5]) == [1]

    def test_state_at_a_range_corner_is_matched_in_unit_space(self):
        """A state at the upper corner of the ranges maps to unit (1, 1), nearest to the prototype at (1, 1)."""
        rep = Kanerva(
            2,
            [[0.0, 0.0], [10.0, 5.0]],
            k_nearest=1,
            input_ranges=[(0.0, 10.0), (0.0, 5.0)],
        )

        assert active(rep, [10.0, 5.0]) == [1]


class TestSampledPrototypes:
    def test_same_seed_samples_the_same_prototypes(self):
        """A fixed seed gives identical encodings across instances."""
        states = np.random.default_rng(0).random((20, 3))
        first = Kanerva(3, 64, k_nearest=4, seed=7).encode(states)
        second = Kanerva(3, 64, k_nearest=4, seed=7).encode(states)

        assert np.array_equal(first, second)

    def test_different_seeds_sample_different_prototypes(self):
        """Distinct seeds produce distinct encodings for a batch of states."""
        states = np.random.default_rng(0).random((50, 3))
        first = Kanerva(3, 64, k_nearest=4, seed=1).encode(states)
        second = Kanerva(3, 64, k_nearest=4, seed=2).encode(states)

        assert not np.array_equal(first, second)

    def test_integer_prototypes_report_that_many_features(self):
        """An int prototype count sets features() and the output index range."""
        rep = Kanerva(3, 64, k_nearest=4, seed=0)

        assert rep.features() == 64
        assert rep.encode([0.1, 0.2, 0.3]).max() < 64


class TestInterface:
    def test_features_active_and_value(self):
        """features is the prototype count, active is k, and value is 1/k so each row sums to one."""
        rep = Kanerva(2, SPREAD, k_nearest=2)

        assert rep.features() == 3
        assert rep.active() == 2
        assert rep.value() == pytest.approx(0.5)

    def test_encode_dense_puts_value_at_the_active_indices(self):
        """A single state gives a (P,) vector with value at the active indices and zero elsewhere."""
        rep = Kanerva(2, SPREAD, k_nearest=2)

        dense = rep.encode_dense(ORIGIN)

        assert np.allclose(dense, [0.0, 0.5, 0.5])

    def test_encode_dense_matches_encode_for_a_batch(self):
        """A batch gives an (N, P) matrix whose rows match single-state dense encodings."""
        rep = Kanerva(2, SPREAD, k_nearest=2)
        states = np.array([ORIGIN, [0.3, 0.9]])

        dense = rep.encode_dense(states)

        assert dense.shape == (2, 3)
        for row, s in zip(dense, states):
            assert np.allclose(row, rep.encode_dense(s))


class TestBatch:
    def test_batch_shape_is_states_by_k(self):
        """A batch of N states encodes to an (N, k) index array."""
        rep = Kanerva(3, 64, k_nearest=4, seed=0)

        assert rep.encode(np.zeros((5, 3))).shape == (5, 4)

    def test_batch_equals_stacked_singles(self):
        """Encoding a batch matches encoding each state alone."""
        rep = Kanerva(3, 64, k_nearest=4, seed=0)
        states = np.random.default_rng(1).random((50, 3))

        batch = rep.encode(states)
        singles = np.stack([rep.encode(s) for s in states])

        assert np.array_equal(batch, singles)

    def test_large_batch_crossing_the_parallel_threshold_equals_stacked_singles(self):
        """Above the row threshold the batch runs in parallel and must still match singles."""
        rep = Kanerva(3, 64, k_nearest=4, seed=0, metric='linf')
        states = np.random.default_rng(2).random((1100, 3))

        batch = rep.encode(states)
        singles = np.stack([rep.encode(s) for s in states])

        assert np.array_equal(batch, singles)


class TestPickle:
    def test_round_trip_preserves_encoding(self):
        """A pickled and restored representation encodes states the same way."""
        rep = Kanerva(3, 64, k_nearest=4, seed=0, input_ranges=[(0, 1), (-1, 1), None])
        states = np.random.default_rng(3).random((10, 3))

        restored = pickle.loads(pickle.dumps(rep))

        assert np.array_equal(restored.encode(states), rep.encode(states))


class TestValidation:
    @pytest.mark.parametrize('dims', [0, -1])
    def test_dims_must_be_positive(self, dims: int):
        """Zero or negative dimensions are rejected."""
        with pytest.raises(ValueError):
            Kanerva(dims, 8, k_nearest=2)

    @pytest.mark.parametrize('prototypes', [0, -3])
    def test_integer_prototype_count_must_be_positive(self, prototypes: int):
        """A non-positive prototype count is rejected."""
        with pytest.raises(ValueError):
            Kanerva(2, prototypes, k_nearest=1)

    @pytest.mark.parametrize('k_nearest', [0, 4])
    def test_k_nearest_must_be_between_one_and_the_prototype_count(self, k_nearest: int):
        """k must be in [1, P]; both 0 and above P are rejected."""
        with pytest.raises(ValueError):
            Kanerva(2, SPREAD, k_nearest=k_nearest)

    @pytest.mark.parametrize('metric', ['cosine', 'L2', ''])
    def test_unknown_metric_names_are_rejected(self, metric: str):
        """Only 'l2' and 'linf' are accepted."""
        with pytest.raises(ValueError):
            Kanerva(2, SPREAD, k_nearest=2, metric=cast(Literal['l2', 'linf'], metric))

    @pytest.mark.parametrize('prototypes', [[0.0, 1.0], [[0.0, 1.0, 2.0]], np.zeros((2, 2, 2))])
    def test_prototypes_must_be_a_2d_array_with_dims_columns(self, prototypes):
        """Prototypes must be (P, dims) with P at least one."""
        with pytest.raises(ValueError):
            Kanerva(2, prototypes, k_nearest=1)

    def test_empty_prototypes_are_rejected(self):
        """A (0, dims) prototype array is rejected."""
        with pytest.raises(ValueError):
            Kanerva(2, np.zeros((0, 2)), k_nearest=1)

    def test_non_finite_prototypes_are_rejected(self):
        """NaN or infinite prototype coordinates are rejected."""
        with pytest.raises(ValueError):
            Kanerva(2, [[0.0, np.nan], [1.0, 1.0]], k_nearest=1)

    def test_input_ranges_must_match_dims(self):
        """input_ranges with the wrong number of entries is rejected."""
        with pytest.raises(ValueError):
            Kanerva(2, SPREAD, k_nearest=2, input_ranges=[(0.0, 1.0)])

    def test_state_with_wrong_dims_is_rejected(self):
        """A single state of the wrong length is rejected by the kernel."""
        rep = Kanerva(2, SPREAD, k_nearest=2)

        with pytest.raises(ValueError):
            rep.encode([0.0, 0.0, 0.0])

    def test_batch_with_wrong_dims_is_rejected(self):
        """A batch whose rows have the wrong length is rejected."""
        rep = Kanerva(2, SPREAD, k_nearest=2)

        with pytest.raises(ValueError):
            rep.encode(np.zeros((4, 3)))

    def test_three_dimensional_input_is_rejected(self):
        """Only a single state or a batch of states is accepted."""
        rep = Kanerva(2, SPREAD, k_nearest=2)

        with pytest.raises(ValueError):
            rep.encode(np.zeros((2, 2, 2)))

    def test_non_finite_state_is_rejected(self):
        """NaN or infinite states are rejected rather than silently encoded."""
        rep = Kanerva(2, SPREAD, k_nearest=2)

        with pytest.raises(ValueError):
            rep.encode([np.inf, 0.0])
