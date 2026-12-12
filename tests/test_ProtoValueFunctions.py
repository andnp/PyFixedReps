import pickle

import numpy as np
import pytest

from PyFixedReps import ProtoValueFunctions

CHAIN = np.linspace(0.0, 1.0, 50)[:, None]


def chain_fit(features: int = 4) -> ProtoValueFunctions:
    return ProtoValueFunctions.fit(CHAIN, features=features, neighbors=2)


def random_samples(count: int = 30, dims: int = 2, seed: int = 0) -> np.ndarray:
    return np.random.default_rng(seed).random((count, dims))


class TestGraphSpectrum:
    def test_eigenvectors_are_orthonormal(self):
        """The kept eigenvectors of the normalised Laplacian form an orthonormal set."""
        rep = ProtoValueFunctions.fit(random_samples(), features=8, neighbors=5)
        vectors = rep._eigenvectors

        assert np.allclose(vectors.T @ vectors, np.eye(8))

    def test_eigenvalues_ascend_within_zero_and_two_with_a_zero_mode(self):
        """A connected graph has a zero eigenvalue, and the normalised Laplacian spectrum lies in [0, 2]."""
        eigenvalues = chain_fit(features=10).eigenvalues()

        assert np.all(np.diff(eigenvalues) >= 0)
        assert eigenvalues[0] == pytest.approx(0.0, abs=1e-10)
        assert np.all((eigenvalues >= -1e-10) & (eigenvalues <= 2 + 1e-10))

    def test_first_eigenvector_is_proportional_to_sqrt_degrees(self):
        """The zero mode of the normalised Laplacian is sqrt(degree), up to sign and scale."""
        rep = chain_fit()
        root_degrees = np.sqrt(rep._degrees)
        first = rep._eigenvectors[:, 0]

        assert np.allclose(np.abs(first), root_degrees / np.linalg.norm(root_degrees))

    def test_second_eigenvector_is_monotone_along_an_evenly_spaced_chain(self):
        """The Fiedler vector of a path graph is monotone in position, up to sign.

        The two samples at each end have their kNN neighbourhoods merged into a clique, so the
        vector bends there; the monotone claim is checked over the interior.
        """
        second = chain_fit()._eigenvectors[2:-2, 1]
        steps = np.diff(second)

        assert np.all(steps >= -1e-10) or np.all(steps <= 1e-10)


class TestNystromEncoding:
    def test_second_component_is_monotone_across_a_sweep_of_query_points(self):
        """Encoding 20 points across the chain gives finite vectors whose second component is monotone."""
        rep = chain_fit()
        sweep = np.linspace(0.0, 1.0, 20)[:, None]

        encoded = rep.encode(sweep)
        steps = np.diff(encoded[:, 1])

        assert np.all(np.isfinite(encoded))
        assert np.all(steps >= -1e-10) or np.all(steps <= 1e-10)

    def test_one_dimensional_state_encodes_to_a_feature_vector(self):
        """A single state gives a (features,) vector; a batch gives (N, features)."""
        rep = chain_fit(features=4)

        assert rep.encode([0.3]).shape == (4,)
        assert rep.encode(np.zeros((5, 1))).shape == (5, 4)

    def test_batch_equals_stacked_singles(self):
        """Encoding a batch matches encoding each state alone."""
        rep = chain_fit()
        states = np.random.default_rng(1).random((6, 1))

        batch = rep.encode(states)

        for row, s in zip(batch, states):
            assert np.allclose(row, rep.encode(s))


class TestInputRanges:
    def test_ranges_match_fitting_on_unit_samples(self):
        """Samples in [0, 10] with range (0, 10) give the same spectrum as samples/10 with the default range."""
        raw = np.linspace(0.0, 10.0, 40)[:, None]

        scaled = ProtoValueFunctions.fit(raw, features=5, neighbors=3, input_ranges=[(0.0, 10.0)])
        unit = ProtoValueFunctions.fit(raw / 10.0, features=5, neighbors=3)

        assert np.allclose(scaled.eigenvalues(), unit.eigenvalues())


class TestInterface:
    def test_features_and_eigenvalues_report_the_kept_count(self):
        """features() is the kept eigenvector count and eigenvalues has one entry per feature."""
        rep = chain_fit(features=6)

        assert rep.features() == 6
        assert rep.eigenvalues().shape == (6,)

    def test_eigenvalues_returns_a_copy(self):
        """Mutating the array returned by eigenvalues() does not change the representation."""
        rep = chain_fit()
        before = rep.eigenvalues().copy()

        rep.eigenvalues()[:] = 99.0

        assert np.allclose(rep.eigenvalues(), before)

    def test_pickle_round_trip_preserves_encoding(self):
        """An unpickled representation encodes states exactly as the original does."""
        rep = chain_fit()
        states = np.random.default_rng(2).random((8, 1))

        restored = pickle.loads(pickle.dumps(rep))

        assert np.array_equal(restored.encode(states), rep.encode(states))


class TestValidation:
    def test_fewer_than_two_samples_is_rejected(self):
        """A single sample has no graph to build a Laplacian from."""
        with pytest.raises(ValueError, match='M >= 2'):
            ProtoValueFunctions.fit([[0.5]], features=1, neighbors=1)

    @pytest.mark.parametrize('neighbors', [0, 50])
    def test_neighbors_outside_one_to_m_minus_one_is_rejected(self, neighbors: int):
        """Neighbors must be between 1 and M - 1 for the 50-sample chain."""
        with pytest.raises(ValueError, match='neighbors must be between 1 and 49'):
            ProtoValueFunctions.fit(CHAIN, features=2, neighbors=neighbors)

    @pytest.mark.parametrize('features', [0, 51])
    def test_features_outside_one_to_m_is_rejected(self, features: int):
        """Features must be between 1 and M for the 50-sample chain."""
        with pytest.raises(ValueError, match='features must be between 1 and 50'):
            ProtoValueFunctions.fit(CHAIN, features=features, neighbors=2)

    def test_non_finite_samples_are_rejected(self):
        """NaN in the fitting samples is an error rather than a silent graph."""
        samples = CHAIN.copy()
        samples[3, 0] = np.nan

        with pytest.raises(ValueError, match='samples must be finite'):
            ProtoValueFunctions.fit(samples, features=2, neighbors=2)

    def test_non_finite_states_are_rejected(self):
        """An infinite state is an error when encoding."""
        rep = chain_fit()

        with pytest.raises(ValueError, match='states must be finite'):
            rep.encode([np.inf])

    def test_three_dimensional_states_are_rejected(self):
        """Only a single state or a batch can be encoded."""
        rep = chain_fit()

        with pytest.raises(ValueError, match='expected a state or a batch'):
            rep.encode(np.zeros((2, 2, 1)))
