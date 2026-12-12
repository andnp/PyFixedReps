import pickle
from typing import cast

import numpy as np
import pytest

from PyFixedReps import AdaptiveTileCoder
from PyFixedReps.AdaptiveTileCoder import Criterion


def step(x: np.ndarray) -> float:
    return 0.0 if x[0] < 0.3 else 1.0


def train_on_step(coder: AdaptiveTileCoder, updates: int, seed: int) -> AdaptiveTileCoder:
    rng = np.random.default_rng(seed)
    for _ in range(updates):
        x = rng.random(1)
        coder.update(x, step(x), 0.1)
    return coder


class TestStepDiscontinuity:
    def test_learns_a_leaf_edge_next_to_the_step(self):
        """A fixed grid cannot place a discontinuity exactly, so splitting must put a leaf edge within 1/32 of the step at 0.3."""
        coder = train_on_step(AdaptiveTileCoder(1, input_ranges=[(0, 1)], patience=50), 20_000, seed=0)

        edges = coder.bounds()[:, 0, :].ravel()

        assert np.min(np.abs(edges - 0.3)) <= 1 / 32

    def test_values_match_each_side_of_the_step(self):
        """Once the partition follows the step, each side of it predicts its own target value."""
        coder = train_on_step(AdaptiveTileCoder(1, input_ranges=[(0, 1)], patience=50), 20_000, seed=0)

        assert abs(coder.value([0.1]) - 0.0) < 0.1
        assert abs(coder.value([0.9]) - 1.0) < 0.1


class TestBatch:
    def test_batch_encode_and_value_match_single_states(self):
        """Batch calls return the same leaves and values as calling each state on its own."""
        coder = train_on_step(AdaptiveTileCoder(1, input_ranges=[(0, 1)], patience=50), 2_000, seed=1)
        xs = np.random.default_rng(2).random((64, 1))

        leaves = np.asarray(coder.encode(xs))
        values = np.asarray(coder.value(xs))

        assert leaves.shape == (64,)
        assert values.shape == (64,)
        for x, leaf, value in zip(xs, leaves, values):
            assert coder.encode(x) == leaf
            assert np.isclose(coder.value(x), value)


class TestPickling:
    def test_round_trip_keeps_partition_and_values(self):
        """A checkpoint restores the learned partition and every value, so a resumed run sees the same predictions."""
        coder = train_on_step(AdaptiveTileCoder(1, input_ranges=[(0, 1)], patience=50), 5_000, seed=3)
        restored = pickle.loads(pickle.dumps(coder))
        xs = np.linspace(0, 1, 101)[:, None]

        assert restored.features() == coder.features()
        assert np.array_equal(restored.bounds(), coder.bounds())
        assert np.allclose(restored.value(xs), coder.value(xs))


class TestPolicyCriterion:
    def test_observed_flips_split_the_partition(self):
        """With successor states that flip the greedy action, the policy criterion splits a tile the value criterion would leave alone."""
        coder = AdaptiveTileCoder(1, input_ranges=[(0, 1)], patience=50, criterion='policy')
        train_on_step(coder, 5_000, seed=4)
        before = coder.features()
        rng = np.random.default_rng(5)

        for _ in range(5_000):
            coder.observe_policy(rng.random((2, 1)), np.zeros(2), 1.0)
            x = rng.random(1)
            coder.update(x, step(x), 0.1)

        assert coder.features() > before

    def test_no_observed_flips_means_no_split(self):
        """Without successor observations there are no counters to split on, so the partition stays put."""
        coder = train_on_step(AdaptiveTileCoder(1, input_ranges=[(0, 1)], patience=50, criterion='policy'), 5_000, seed=6)

        assert coder.features() == 2


class TestValidation:
    def test_initial_tiles_must_match_the_dims(self):
        """A per-dim initial_tiles sequence with the wrong length is rejected before reaching Rust."""
        with pytest.raises(ValueError, match='initial_tiles'):
            AdaptiveTileCoder(2, initial_tiles=[2, 2, 2])

    def test_unknown_criterion_is_rejected(self):
        """Only 'value' and 'policy' name a split criterion."""
        with pytest.raises(ValueError, match='unknown criterion'):
            AdaptiveTileCoder(1, criterion=cast(Criterion, 'bogus'))

    def test_max_tiles_below_the_initial_grid_is_rejected(self):
        """A cap smaller than the starting grid could never be respected."""
        with pytest.raises(ValueError, match='max_tiles'):
            AdaptiveTileCoder(2, initial_tiles=2, max_tiles=3)

    def test_non_finite_input_is_rejected(self):
        """Non-finite states fail loudly rather than landing in an arbitrary leaf."""
        coder = AdaptiveTileCoder(1, input_ranges=[(0, 1)])

        with pytest.raises(ValueError, match='finite'):
            coder.encode([np.nan])

    def test_update_rejects_non_finite_target(self):
        """A NaN target would corrupt every weight it touches."""
        coder = AdaptiveTileCoder(1, input_ranges=[(0, 1)])

        with pytest.raises(ValueError, match='target'):
            coder.update([0.5], np.nan, 0.1)

    def test_update_rejects_a_batch(self):
        """Update takes one state; a batch is a shape error, not silently ignored rows."""
        coder = AdaptiveTileCoder(1, input_ranges=[(0, 1)])

        with pytest.raises(ValueError, match='shape'):
            coder.update(np.zeros((2, 1)), 1.0, 0.1)

    def test_observe_policy_rejects_flat_successors(self):
        """Successors are one row per action; a flat array has no action axis."""
        coder = AdaptiveTileCoder(1, input_ranges=[(0, 1)], criterion='policy')

        with pytest.raises(ValueError, match='shape'):
            coder.observe_policy(np.zeros(2), np.zeros(2), 1.0)
