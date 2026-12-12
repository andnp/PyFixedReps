import pickle

import numpy as np
import pytest

from PyFixedReps import SparseTraces, TileCoder, Tiling, sparse_dot


class TestKinds:
    def test_accumulating_sums_repeated_indices(self):
        """Accumulating traces add value once per occurrence of an index."""
        traces = SparseTraces(4)

        traces.add(np.array([1, 1, 2]), np.full(3, 0.5))

        assert np.array_equal(traces.to_dense(), [0.0, 1.0, 0.5, 0.0])

    def test_replacing_keeps_the_latest_value(self):
        """Replacing traces set the index to value, so a repeat does not accumulate."""
        traces = SparseTraces(4, kind='replacing')

        traces.add(np.array([1, 1]), np.full(2, 2.0))
        traces.add(np.array([1]), np.array([3.0]))

        assert np.array_equal(traces.to_dense(), [0.0, 3.0, 0.0, 0.0])

    def test_add_defaults_to_value_one(self):
        """With no value, add records a unit trace."""
        traces = SparseTraces(3)

        traces.add(np.array([2]))

        assert np.array_equal(traces.to_dense(), [0.0, 0.0, 1.0])


class TestValues:
    def test_accumulating_weights_each_index_by_its_value(self):
        """Accumulating traces add each index's own value, so repeats sum their values."""
        traces = SparseTraces(4)

        traces.add(np.array([1, 1, 2]), np.array([0.5, 0.25, 1.0]))

        assert np.array_equal(traces.to_dense(), [0.0, 0.75, 1.0, 0.0])

    def test_replacing_stores_the_last_value_per_index(self):
        """Replacing traces keep the value of the last occurrence of a repeated index."""
        traces = SparseTraces(3, kind='replacing')

        traces.add(np.array([0, 0]), np.array([2.0, 0.5]))

        assert np.array_equal(traces.to_dense(), [0.5, 0.0, 0.0])

    def test_length_mismatch_raises_and_keeps_traces(self):
        """Values must have one entry per index, and a mismatch leaves the traces unchanged."""
        traces = SparseTraces(4)
        traces.add(np.array([0]), np.array([1.0]))

        with pytest.raises(ValueError):
            traces.add(np.array([1, 2]), np.array([1.0]))

        assert np.array_equal(traces.to_dense(), [1.0, 0.0, 0.0, 0.0])


class TestDecay:
    def test_decay_multiplies_every_trace(self):
        """Decay scales each stored trace by the factor."""
        traces = SparseTraces(4)
        traces.add(np.array([0, 3]), np.ones(2))

        traces.decay(0.5)

        assert np.array_equal(traces.to_dense(), [0.5, 0.0, 0.0, 0.5])

    def test_decay_prunes_traces_below_threshold(self):
        """A trace that falls below the threshold is removed and len shrinks."""
        traces = SparseTraces(4, threshold=0.1)
        traces.add(np.array([0, 1]), np.full(2, 0.2))

        traces.decay(0.25)

        assert len(traces) == 0
        assert np.array_equal(traces.to_dense(), np.zeros(4))

    def test_trace_exactly_at_threshold_is_kept(self):
        """Pruning removes only traces strictly below the threshold."""
        traces = SparseTraces(2, threshold=0.5)
        traces.add(np.array([0]), np.array([0.5]))

        traces.decay(1.0)

        assert len(traces) == 1


class TestApply:
    @pytest.mark.parametrize('seed', [0, 1, 2])
    def test_apply_equals_dense_weight_update(self, seed: int):
        """apply adds step times each trace to the weights, matching a dense numpy update."""
        rng = np.random.default_rng(seed)
        traces = SparseTraces(24, threshold=0.0)
        dense = np.zeros(24)
        for _ in range(10):
            traces.decay(0.9)
            dense *= 0.9
            idx = rng.integers(0, 24, size=4)
            traces.add(idx, np.ones(idx.shape))
            np.add.at(dense, idx, 1.0)
        w = rng.normal(size=24)
        expected = w + 0.3 * dense

        traces.apply(w, 0.3)

        assert np.allclose(w, expected)

    def test_apply_length_mismatch_raises_value_error(self):
        """The weight vector must match the number of features the traces track."""
        traces = SparseTraces(4)

        with pytest.raises(ValueError):
            traces.apply(np.zeros(5), 1.0)


class TestClear:
    def test_clear_removes_every_trace(self):
        """After clear, no traces remain and the dense view is zero."""
        traces = SparseTraces(4)
        traces.add(np.array([0, 2]), np.ones(2))

        traces.clear()

        assert len(traces) == 0
        assert np.array_equal(traces.to_dense(), np.zeros(4))


class TestPickle:
    def test_round_trip_preserves_traces(self):
        """A pickled and restored trace store holds the same dense values and length."""
        traces = SparseTraces(6)
        traces.add(np.array([1, 4, 4]), np.full(3, 0.25))

        restored = pickle.loads(pickle.dumps(traces))

        assert len(restored) == len(traces)
        assert np.array_equal(restored.to_dense(), traces.to_dense())

    def test_round_trip_preserves_kind_and_threshold(self):
        """Two 0.4 updates stay replaced at 0.4, below the 0.5 threshold, so decay prunes them."""
        traces = SparseTraces(4, kind='replacing', threshold=0.5)

        restored = pickle.loads(pickle.dumps(traces))
        restored.add(np.array([2]), np.array([0.4]))
        restored.add(np.array([2]), np.array([0.4]))
        restored.decay(1.0)

        assert len(restored) == 0


class TestInvalidConstruction:
    @pytest.mark.parametrize('kind', ['Replacing', 'sum', ''])
    def test_unknown_kind_raises_value_error(self, kind: str):
        """Only 'replacing' and 'accumulating' are accepted."""
        with pytest.raises(ValueError):
            SparseTraces(4, kind=kind)

    def test_zero_features_raises_value_error(self):
        """A trace store needs at least one feature."""
        with pytest.raises(ValueError):
            SparseTraces(0)

    @pytest.mark.parametrize('threshold', [-1e-3, float('nan')])
    def test_negative_or_nan_threshold_raises_value_error(self, threshold: float):
        """The pruning threshold must be a non-negative number."""
        with pytest.raises(ValueError):
            SparseTraces(4, threshold=threshold)


class TestInvalidUpdates:
    def test_out_of_range_index_raises_and_keeps_traces(self):
        """A bad index fails before any trace is written."""
        traces = SparseTraces(4)
        traces.add(np.array([0]), np.ones(1))

        with pytest.raises(ValueError):
            traces.add(np.array([1, 4]), np.ones(2))

        assert np.array_equal(traces.to_dense(), [1.0, 0.0, 0.0, 0.0])

    def test_negative_index_raises_value_error(self):
        """Negative indices are rejected."""
        with pytest.raises(ValueError):
            SparseTraces(4).add(np.array([-1]), np.ones(1))


class TestTDLambdaEpisode:
    def test_sparse_td_lambda_matches_dense_reference(self):
        """A seeded tile-coded TD(lambda) episode with exact traces matches a dense numpy reference within 1e-12.

        Pruning is disabled (threshold 0) so the sparse and dense traces are the same numbers.
        """
        gamma, lam, alpha = 0.9, 0.8, 0.1
        tc = TileCoder(2, [Tiling(dims=range(2), tiles=4, tilings=3)])
        features = tc.features()
        scale = tc.value()
        rng = np.random.default_rng(0)
        states = rng.random((50, 2))
        rewards = rng.normal(size=49)

        w = np.zeros(features)
        traces = SparseTraces(features, threshold=0.0)
        w_ref = np.zeros(features)
        z_ref = np.zeros(features)

        for t in range(49):
            idx = tc.encode(states[t])
            next_idx = tc.encode(states[t + 1])
            phi = np.zeros(features)
            np.add.at(phi, idx, scale)
            next_phi = np.zeros(features)
            np.add.at(next_phi, next_idx, scale)

            delta = rewards[t] + gamma * sparse_dot(w, next_idx, np.full(next_idx.shape, scale)) - sparse_dot(w, idx, np.full(idx.shape, scale))
            traces.decay(gamma * lam)
            traces.add(idx, np.full(idx.shape, scale))
            traces.apply(w, alpha * delta)

            delta_ref = rewards[t] + gamma * (w_ref @ next_phi) - w_ref @ phi
            z_ref = gamma * lam * z_ref + phi
            w_ref += alpha * delta_ref * z_ref

        assert np.any(w_ref != 0)
        assert np.allclose(w, w_ref, atol=1e-12, rtol=0)
        assert np.allclose(traces.to_dense(), z_ref, atol=1e-12, rtol=0)
