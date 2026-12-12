import numpy as np
import pytest

from PyFixedReps.RBF import RBF

CENTERS = [[0, 0], [1, 0], [0, 1], [1, 1]]


class TestEncode:
    def test_single_state_is_gaussian_kernel_of_distance(self):
        """Each feature is exp(-|x - c|^2 / width^2) for its center c."""
        rep = RBF(CENTERS, width=2).encode([0, 0.2])
        expected = [0.9900498337491681, 0.7710515858035663, 0.8521437889662113, 0.6636502501363194]

        assert rep.shape == (4,)
        assert np.allclose(rep, expected)

    def test_features_is_number_of_centers(self):
        """features() reports one feature per center, and encode returns that many values."""
        rbf = RBF(CENTERS, width=1)

        assert rbf.features() == 4
        assert rbf.encode([0.3, 0.3]).shape == (4,)

    def test_state_on_center_activates_it_fully(self):
        """A state exactly on a center gives that center activation 1 and the others less."""
        rep = RBF(CENTERS, width=0.5).encode([1, 0])

        assert rep[1] == 1.0
        assert np.all(rep[[0, 2, 3]] < 1.0)


class TestWidths:
    def test_per_dimension_widths_scale_each_difference(self):
        """Each dim's difference is divided by its own width: exp(-(1/1)^2 - (1/2)^2) = exp(-1.25)."""
        rep = RBF([[0.0, 0.0]], width=[1.0, 2.0]).encode([1.0, 1.0])

        assert np.allclose(rep, [0.28650479686019])

    def test_scalar_width_equals_constant_width_array(self):
        """A scalar width is the same as one identical width per dim."""
        states = np.random.default_rng(2).random((20, 2))

        scalar = RBF(CENTERS, width=0.7).encode(states)
        per_dim = RBF(CENTERS, width=[0.7, 0.7]).encode(states)

        assert np.allclose(scalar, per_dim)


class TestBatch:
    def test_batch_shape_is_states_by_features(self):
        """A batch of N states gives an (N, K) array."""
        rep = RBF(CENTERS, width=1).encode(np.zeros((5, 2)))

        assert rep.shape == (5, 4)

    def test_batch_equals_stacked_singles(self):
        """Each batch row equals encoding that state alone."""
        rbf = RBF(CENTERS, width=0.7)
        states = np.random.default_rng(0).random((50, 2))

        batch = rbf.encode(states)
        singles = np.stack([rbf.encode(s) for s in states])

        assert np.allclose(batch, singles)

    def test_large_batch_equals_stacked_singles(self):
        """Batches at or above the parallel threshold give the same rows as single encodes."""
        rbf = RBF(CENTERS, width=0.7)
        states = np.random.default_rng(1).random((1500, 2))

        batch = rbf.encode(states)
        singles = np.stack([rbf.encode(s) for s in states])

        assert np.allclose(batch, singles)


class TestKNearest:
    def test_keeps_the_k_strongest_activations(self):
        """With centers 0, 1, 2 and state 0.9, the two strongest are centers 0 and 1."""
        rbf = RBF([[0.0], [1.0], [2.0]], width=1.0, k_nearest=2)

        indices, values = rbf.encode_sparse([0.9])

        assert list(indices) == [0, 1]
        assert np.allclose(values, [np.exp(-0.81), np.exp(-0.01)])

    def test_indices_are_ascending_even_when_strongest_first_is_descending(self):
        """Chosen indices come back sorted by index, not by activation."""
        rbf = RBF([[0.0], [1.0], [2.0], [3.0]], width=1.0, k_nearest=2)

        indices, _ = rbf.encode_sparse([2.9])

        assert list(indices) == [2, 3]

    def test_values_equal_dense_activations_at_indices(self):
        """Sparse values are the dense activations at the chosen indices."""
        rbf = RBF(CENTERS, width=0.6, k_nearest=2)
        state = [0.3, 0.8]

        indices, values = rbf.encode_sparse(state)
        dense = RBF(CENTERS, width=0.6).encode(state)

        assert np.allclose(values, dense[indices])

    def test_ties_at_the_cut_go_to_the_lower_index(self):
        """Centers 1 and 2 are equally far from the state, so only the lower index fills the last slot."""
        rbf = RBF([[0.0], [2.0], [2.0], [4.0]], width=1.0, k_nearest=2)

        indices, values = rbf.encode_sparse([0.0])

        assert list(indices) == [0, 1]
        assert np.allclose(values, [1.0, np.exp(-4.0)])

    def test_k_equal_to_features_returns_every_activation(self):
        """With k equal to the center count, the sparse output is the full dense encoding."""
        rbf = RBF(CENTERS, width=0.5, k_nearest=4)
        state = [0.2, 0.9]

        indices, values = rbf.encode_sparse(state)

        assert list(indices) == [0, 1, 2, 3]
        assert np.allclose(values, rbf.encode(state))

    def test_dense_encode_ignores_k_nearest(self):
        """encode still returns every activation when k_nearest is set."""
        sparse_ready = RBF(CENTERS, width=0.5, k_nearest=1)
        dense_only = RBF(CENTERS, width=0.5)

        assert np.allclose(sparse_ready.encode([0.2, 0.9]), dense_only.encode([0.2, 0.9]))

    def test_batch_shapes_are_states_by_k(self):
        """A batch of N states gives (N, k) indices and values."""
        rbf = RBF(CENTERS, width=1, k_nearest=3)

        indices, values = rbf.encode_sparse(np.zeros((5, 2)))

        assert indices.shape == (5, 3)
        assert values.shape == (5, 3)

    def test_batch_equals_stacked_singles(self):
        """Each batch row matches the single-state sparse encoding, including above the parallel threshold."""
        rbf = RBF(CENTERS, width=0.7, k_nearest=2)
        states = np.random.default_rng(3).random((1500, 2))

        batch_idx, batch_val = rbf.encode_sparse(states)
        singles = [rbf.encode_sparse(s) for s in states]

        assert np.array_equal(batch_idx, np.stack([i for i, _ in singles]))
        assert np.allclose(batch_val, np.stack([v for _, v in singles]))


class TestKNearestValidation:
    @pytest.mark.parametrize('k', [0, -1, 5])
    def test_k_must_be_between_one_and_the_center_count(self, k):
        """k_nearest outside 1..K is rejected at construction."""
        with pytest.raises(ValueError):
            RBF(CENTERS, width=1, k_nearest=k)

    def test_encode_sparse_needs_k_nearest(self):
        """encode_sparse without k_nearest raises instead of guessing a k."""
        with pytest.raises(ValueError):
            RBF(CENTERS, width=1).encode_sparse([0.0, 0.0])

    def test_encode_sparse_with_wrong_dims_raises(self):
        """A sparse encode of a state with the wrong length is rejected."""
        with pytest.raises(ValueError):
            RBF(CENTERS, width=1, k_nearest=2).encode_sparse([0.0, 0.0, 0.0])


class TestValidation:
    @pytest.mark.parametrize('centers', [[0.0, 1.0], [[]], np.zeros((0, 2)), np.zeros((3, 0))])
    def test_centers_must_be_non_empty_2d(self, centers):
        """Centers need two dimensions, at least one center and at least one input dim."""
        with pytest.raises(ValueError):
            RBF(centers, width=1)

    @pytest.mark.parametrize('width', [0, -1.0, float('nan')])
    def test_width_must_be_positive(self, width):
        """A zero, negative or NaN width is rejected."""
        with pytest.raises(ValueError):
            RBF(CENTERS, width=width)

    @pytest.mark.parametrize('width', [[1.0, 2.0, 3.0], [1.0]])
    def test_widths_must_match_the_dims(self, width):
        """A width array needs exactly one entry per center dim."""
        with pytest.raises(ValueError):
            RBF(CENTERS, width=width)

    @pytest.mark.parametrize('width', [[1.0, 0.0], [1.0, -2.0], [1.0, float('nan')]])
    def test_each_width_must_be_positive(self, width):
        """Every per-dim width must be positive, so one bad entry is enough to reject."""
        with pytest.raises(ValueError):
            RBF(CENTERS, width=width)

    def test_single_state_with_wrong_dims_raises(self):
        """A state whose length differs from the center dimension is rejected."""
        with pytest.raises(ValueError):
            RBF(CENTERS, width=1).encode([0.1, 0.2, 0.3])

    def test_batch_with_wrong_dims_raises(self):
        """A batch whose column count differs from the center dimension is rejected."""
        with pytest.raises(ValueError):
            RBF(CENTERS, width=1).encode(np.zeros((3, 3)))

    def test_three_dimensional_input_raises(self):
        """Only a single state or a batch is accepted."""
        with pytest.raises(ValueError):
            RBF(CENTERS, width=1).encode(np.zeros((2, 2, 2)))
