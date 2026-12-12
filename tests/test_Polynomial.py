import numpy as np
import pytest

from PyFixedReps import Polynomial


class TestFeatureCount:
    def test_full_coupling_counts_every_monomial(self):
        """Full coupling gives (order + 1)^dims features: 3^3 = 27 for dims 3, order 2."""
        assert Polynomial(3, 2).features() == 27

    def test_coupling_limit_reduces_the_count(self):
        """max_coupling 1 keeps the constant plus each dim at orders 1 and 2: 1 + 3 * 2 = 7."""
        assert Polynomial(3, 2, max_coupling=1).features() == 7


class TestEncode:
    def test_first_feature_is_constant_one(self):
        """The zero exponent vector comes first and gives 1 for every state."""
        assert Polynomial(3, 2).encode([0.3, 0.7, 0.1])[0] == 1.0

    def test_single_dim_is_powers_of_the_unit_value(self):
        """At u = 0.5 with order 2 the features are 1, u and u^2."""
        assert np.allclose(Polynomial(1, 2).encode([0.5]), [1.0, 0.5, 0.25])

    def test_two_dims_match_hand_computed_monomials(self):
        """At u = (0.5, 2) the features are the products u1^c1 * u2^c2 in itertools order over exponents 0..2."""
        rep = Polynomial(2, 2).encode([0.5, 2.0])

        assert np.allclose(rep, [1.0, 2.0, 4.0, 0.5, 1.0, 2.0, 0.25, 0.5, 1.0])

    def test_batch_shape_is_states_by_features(self):
        """A batch of N states gives an (N, K) array."""
        p = Polynomial(2, 3)

        assert p.encode(np.zeros((6, 2))).shape == (6, p.features())

    def test_batch_equals_stacked_singles(self):
        """Each batch row equals encoding that state alone."""
        p = Polynomial(3, 2, max_coupling=2)
        states = np.random.default_rng(0).random((20, 3))

        batch = p.encode(states)
        singles = np.stack([p.encode(s) for s in states])

        assert np.allclose(batch, singles)

    def test_input_ranges_rescale_before_the_monomials(self):
        """A raw value of 2.0 in range (0, 4) is the unit value 0.5."""
        scaled = Polynomial(1, 2, input_ranges=[(0.0, 4.0)]).encode([2.0])

        assert np.allclose(scaled, Polynomial(1, 2).encode([0.5]))


class TestValidation:
    def test_negative_order_raises(self):
        """Order must be non-negative."""
        with pytest.raises(ValueError):
            Polynomial(2, -1)

    @pytest.mark.parametrize('max_coupling', [0, 3])
    def test_max_coupling_must_be_between_one_and_dims(self, max_coupling):
        """max_coupling outside 1..dims is rejected."""
        with pytest.raises(ValueError):
            Polynomial(2, 1, max_coupling=max_coupling)

    def test_single_state_with_wrong_dims_raises(self):
        """A state whose length differs from dims is rejected."""
        with pytest.raises(ValueError):
            Polynomial(2, 1).encode([0.1])

    def test_batch_with_wrong_dims_raises(self):
        """A batch whose column count differs from dims is rejected."""
        with pytest.raises(ValueError):
            Polynomial(2, 1).encode(np.zeros((3, 3)))

    def test_three_dimensional_input_raises(self):
        """Only a single state or a batch is accepted."""
        with pytest.raises(ValueError):
            Polynomial(2, 1).encode(np.zeros((2, 2, 2)))
