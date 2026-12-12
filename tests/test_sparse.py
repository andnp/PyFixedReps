import numpy as np
import pytest

from PyFixedReps import sparse_dot


def dense_features(features: int, idx: np.ndarray) -> np.ndarray:
    x = np.zeros(features)
    np.add.at(x, idx, 1.0)
    return x


class TestSparseDot:
    @pytest.mark.parametrize('seed', [0, 1, 2, 3])
    def test_1d_equals_dense_dot_product(self, seed: int):
        """For random active indices, sparse_dot equals the dot product with the dense indicator vector."""
        rng = np.random.default_rng(seed)
        w = rng.normal(size=64)
        idx = rng.integers(0, 64, size=12)

        expected = dense_features(64, idx) @ w

        assert np.allclose(sparse_dot(w, idx), expected)

    @pytest.mark.parametrize('seed', [0, 1, 2])
    def test_batch_equals_dense_dot_product_per_row(self, seed: int):
        """A batch of index rows gives one dense dot product per row, in row order."""
        rng = np.random.default_rng(seed)
        w = rng.normal(size=64)
        idx = rng.integers(0, 64, size=(10, 6))

        expected = np.array([dense_features(64, row) @ w for row in idx])
        result = sparse_dot(w, idx)

        assert isinstance(result, np.ndarray)
        assert result.shape == (10,)
        assert np.allclose(result, expected)

    def test_scale_multiplies_the_result(self):
        """The scale argument multiplies the sum of the selected weights."""
        w = np.array([1.0, 2.0, 3.0])

        assert np.isclose(sparse_dot(w, [0, 2], 0.5), 2.0)

    def test_default_scale_is_one(self):
        """Omitting scale is the same as passing 1.0."""
        w = np.array([1.0, 2.0, 3.0])

        assert sparse_dot(w, [0, 2]) == sparse_dot(w, [0, 2], 1.0)

    def test_duplicate_indices_count_twice(self):
        """Repeating an index adds its weight once per occurrence."""
        w = np.array([1.0, 2.0, 3.0])

        assert sparse_dot(w, [1, 1]) == 4.0

    def test_empty_index_gives_zero(self):
        """No active features contribute nothing."""
        w = np.array([1.0, 2.0, 3.0])

        assert sparse_dot(w, np.array([], dtype=np.int64)) == 0.0


class TestActionColumn:
    def test_action_selects_the_weight_column(self):
        """With 2-D weights, action picks the column that the dot product reads."""
        rng = np.random.default_rng(0)
        w = rng.normal(size=(32, 3))
        idx = rng.integers(0, 32, size=5)

        for action in range(3):
            expected = dense_features(32, idx) @ w[:, action]
            assert np.allclose(sparse_dot(w, idx, action=action), expected)

    def test_batch_with_action_selects_the_weight_column(self):
        """The batch form also reads only the chosen action column."""
        rng = np.random.default_rng(1)
        w = rng.normal(size=(32, 2))
        idx = rng.integers(0, 32, size=(4, 5))

        expected = np.array([dense_features(32, row) @ w[:, 1] for row in idx])

        assert np.allclose(sparse_dot(w, idx, action=1), expected)

    def test_strided_column_matches_contiguous_copy(self):
        """A non-contiguous column view gives the same result as a contiguous copy."""
        rng = np.random.default_rng(2)
        w = rng.normal(size=(16, 4))
        idx = rng.integers(0, 16, size=7)

        column = w[:, 2]
        assert not column.flags.c_contiguous

        assert sparse_dot(w, idx, action=2) == sparse_dot(np.ascontiguousarray(column), idx)


class TestInvalidInput:
    def test_out_of_range_index_raises_value_error(self):
        """An index equal to the length is outside the weight vector."""
        with pytest.raises(ValueError, match='6'):
            sparse_dot(np.zeros(6), [1, 6])

    def test_negative_index_raises_value_error(self):
        """Negative indices are rejected rather than wrapping around."""
        with pytest.raises(ValueError, match='-1'):
            sparse_dot(np.zeros(6), [-1])

    def test_out_of_range_index_in_batch_raises_value_error(self):
        """A bad index in any row of a batch fails the whole call."""
        with pytest.raises(ValueError):
            sparse_dot(np.zeros(6), [[0, 1], [2, 9]])

    def test_2d_weights_without_action_raise_value_error(self):
        """Two-dimensional weights need an action to pick a column."""
        with pytest.raises(ValueError):
            sparse_dot(np.zeros((6, 2)), [0, 1])

    def test_action_with_1d_weights_raises_value_error(self):
        """An action only makes sense for two-dimensional weights."""
        with pytest.raises(ValueError):
            sparse_dot(np.zeros(6), [0, 1], action=0)

    def test_three_dimensional_indices_raise_value_error(self):
        """Indices must be one- or two-dimensional."""
        with pytest.raises(ValueError):
            sparse_dot(np.zeros(6), np.zeros((2, 2, 2), dtype=np.int64))
