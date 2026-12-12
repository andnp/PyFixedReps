import numpy as np
import pytest

from PyFixedReps import RandomFourier


class TestShapeAndSeed:
    def test_single_state_gives_one_value_per_feature(self):
        """A single state encodes to a (features,) vector."""
        rf = RandomFourier(3, 16, width=1.0, seed=0)

        assert rf.features() == 16
        assert rf.encode([0.1, 0.2, 0.3]).shape == (16,)

    def test_batch_shape_is_states_by_features(self):
        """A batch of N states gives an (N, features) array."""
        rep = RandomFourier(2, 8, width=1.0, seed=0).encode(np.zeros((5, 2)))

        assert rep.shape == (5, 8)

    def test_same_seed_reproduces_the_features(self):
        """Two instances with the same seed produce identical encodings."""
        state = [0.4, 0.6]

        a = RandomFourier(2, 32, width=0.5, seed=7).encode(state)
        b = RandomFourier(2, 32, width=0.5, seed=7).encode(state)

        assert np.array_equal(a, b)

    def test_different_seeds_give_different_features(self):
        """Changing the seed changes the random projections."""
        state = [0.4, 0.6]

        a = RandomFourier(2, 32, width=0.5, seed=1).encode(state)
        b = RandomFourier(2, 32, width=0.5, seed=2).encode(state)

        assert not np.allclose(a, b)


class TestKernelApproximation:
    def test_inner_product_approximates_gaussian_kernel(self):
        """With 20000 features and a fixed seed, phi(x) . phi(y) is within 0.02 of exp(-|x - y|^2 / (2 width^2)) = exp(-0.2)."""
        rf = RandomFourier(2, 20_000, width=0.5, seed=0)
        x = [0.2, 0.4]
        y = [0.3, 0.1]

        approx = rf.encode(x) @ rf.encode(y)

        assert np.isclose(approx, np.exp(-0.2), atol=0.02)

    def test_identical_states_have_unit_kernel(self):
        """The inner product of a state with itself is close to 1, since cos^2 averages to one half."""
        rf = RandomFourier(2, 20_000, width=0.5, seed=0)
        x = [0.2, 0.4]

        assert np.isclose(rf.encode(x) @ rf.encode(x), 1.0, atol=0.02)


class TestBatchAndInputRanges:
    def test_batch_equals_stacked_singles(self):
        """Each batch row equals encoding that state alone."""
        rf = RandomFourier(3, 24, width=0.8, seed=3)
        states = np.random.default_rng(4).random((20, 3))

        batch = rf.encode(states)
        singles = np.stack([rf.encode(s) for s in states])

        assert np.allclose(batch, singles)

    def test_input_ranges_rescale_before_projection(self):
        """A raw value of 5 in range (0, 10) is the unit value 0.5."""
        scaled = RandomFourier(1, 10, width=1.0, input_ranges=[(0.0, 10.0)], seed=0).encode([5.0])

        assert np.allclose(scaled, RandomFourier(1, 10, width=1.0, seed=0).encode([0.5]))


class TestValidation:
    def test_features_must_be_at_least_one(self):
        """A zero feature count is rejected."""
        with pytest.raises(ValueError):
            RandomFourier(2, 0, width=1.0)

    @pytest.mark.parametrize('width', [0.0, -1.0, float('nan')])
    def test_width_must_be_positive(self, width):
        """A zero, negative or NaN width is rejected."""
        with pytest.raises(ValueError):
            RandomFourier(2, 8, width=width)

    def test_single_state_with_wrong_dims_raises(self):
        """A state whose length differs from dims is rejected."""
        with pytest.raises(ValueError):
            RandomFourier(2, 8, width=1.0).encode([0.1])

    def test_batch_with_wrong_dims_raises(self):
        """A batch whose column count differs from dims is rejected."""
        with pytest.raises(ValueError):
            RandomFourier(2, 8, width=1.0).encode(np.zeros((3, 3)))

    def test_three_dimensional_input_raises(self):
        """Only a single state or a batch is accepted."""
        with pytest.raises(ValueError):
            RandomFourier(2, 8, width=1.0).encode(np.zeros((2, 2, 2)))
