import numpy as np
import pytest

from PyFixedReps import Fourier


class TestFeatureCount:
    def test_full_coupling_counts_every_coefficient(self):
        """Full coupling gives (order + 1)^dims features: 3^3 = 27 for dims 3, order 2."""
        assert Fourier(3, 2).features() == 27

    def test_coupling_limit_keeps_zero_and_single_dim_terms(self):
        """max_coupling 1 keeps the constant plus each dim at orders 1 and 2: 1 + 3 * 2 = 7."""
        assert Fourier(3, 2, max_coupling=1).features() == 7

    def test_encode_width_matches_features(self):
        """Each state encodes to one value per feature."""
        f = Fourier(3, 2, max_coupling=2)

        assert f.encode([0.1, 0.2, 0.3]).shape == (f.features(),)


class TestEncode:
    def test_first_feature_is_constant_one(self):
        """The zero coefficient vector comes first and its cosine is always 1."""
        assert Fourier(3, 2).encode([0.3, 0.7, 0.1])[0] == 1.0

    def test_single_dim_matches_hand_computed_cosines(self):
        """At u = 0.25 with coefficients 0, 1, 2 the features are cos(0), cos(pi/4), cos(pi/2)."""
        rep = Fourier(1, 2).encode([0.25])

        assert np.allclose(rep, [1.0, np.sqrt(2) / 2, 0.0])

    def test_batch_shape_is_states_by_features(self):
        """A batch of N states gives an (N, K) array."""
        f = Fourier(2, 3)

        assert f.encode(np.zeros((7, 2))).shape == (7, f.features())

    def test_batch_equals_stacked_singles(self):
        """Each batch row equals encoding that state alone."""
        f = Fourier(3, 2, max_coupling=2)
        states = np.random.default_rng(0).random((20, 3))

        batch = f.encode(states)
        singles = np.stack([f.encode(s) for s in states])

        assert np.allclose(batch, singles)

    def test_input_ranges_rescale_before_the_basis(self):
        """A raw value of 2.5 in range (0, 10) is the unit value 0.25."""
        scaled = Fourier(1, 2, input_ranges=[(0.0, 10.0)]).encode([2.5])

        assert np.allclose(scaled, Fourier(1, 2).encode([0.25]))


class TestLearningRateScale:
    def test_scale_is_inverse_coefficient_norm(self):
        """Full coupling on 2 dims, order 1: zero vector and single-dim terms get 1, the (1, 1) term gets 1/sqrt(2)."""
        scale = Fourier(2, 1).learning_rate_scale()

        assert np.allclose(scale, [1.0, 1.0, 1.0, 1 / np.sqrt(2)])

    def test_zero_vector_scale_is_one(self):
        """The zero vector has no norm to divide by, so its scale is 1."""
        assert Fourier(3, 2, max_coupling=1).learning_rate_scale()[0] == 1.0

    def test_scale_is_one_over_norm_for_single_dim(self):
        """With one dim and order 2 the scales are 1, 1 and 1/2."""
        assert np.allclose(Fourier(1, 2).learning_rate_scale(), [1.0, 1.0, 0.5])


class TestValidation:
    def test_negative_order_raises(self):
        """Order must be non-negative."""
        with pytest.raises(ValueError):
            Fourier(2, -1)

    @pytest.mark.parametrize('max_coupling', [0, 3])
    def test_max_coupling_must_be_between_one_and_dims(self, max_coupling):
        """max_coupling outside 1..dims is rejected."""
        with pytest.raises(ValueError):
            Fourier(2, 1, max_coupling=max_coupling)

    def test_single_state_with_wrong_dims_raises(self):
        """A state whose length differs from dims is rejected."""
        with pytest.raises(ValueError):
            Fourier(2, 1).encode([0.1])

    def test_batch_with_wrong_dims_raises(self):
        """A batch whose column count differs from dims is rejected."""
        with pytest.raises(ValueError):
            Fourier(2, 1).encode(np.zeros((3, 3)))

    def test_three_dimensional_input_raises(self):
        """Only a single state or a batch is accepted."""
        with pytest.raises(ValueError):
            Fourier(2, 1).encode(np.zeros((2, 2, 2)))
