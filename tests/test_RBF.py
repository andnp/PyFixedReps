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
