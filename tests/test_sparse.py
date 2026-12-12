import numpy as np
import pytest

from PyFixedReps import RBF, sparse_add, sparse_dot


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

    def test_values_weight_each_selected_feature(self):
        """Each selected weight is multiplied by its own value before summing."""
        w = np.array([1.0, 2.0, 3.0])

        assert np.isclose(sparse_dot(w, [0, 2], [0.5, 2.0]), 6.5)

    def test_none_values_is_the_same_as_all_ones(self):
        """Omitting values is the same as passing one for every active feature."""
        w = np.array([1.0, 2.0, 3.0])

        assert sparse_dot(w, [0, 2]) == sparse_dot(w, [0, 2], np.ones(2))

    @pytest.mark.parametrize('seed', [0, 1])
    def test_batch_values_equal_row_weighted_sums(self, seed: int):
        """With values, each batch row is the weighted sum of its selected weights."""
        rng = np.random.default_rng(seed)
        w = rng.normal(size=32)
        idx = rng.integers(0, 32, size=(6, 4))
        values = rng.normal(size=(6, 4))

        expected = (w[idx] * values).sum(axis=1)

        assert np.allclose(sparse_dot(w, idx, values), expected)

    def test_rbf_sparse_output_equals_the_dense_dot_product(self):
        """RBF encode_sparse indices and values give the same dot product as its dense activations kept at those indices."""
        rng = np.random.default_rng(3)
        centers = rng.random((16, 3))
        rbf = RBF(centers, width=0.4, k_nearest=4)
        w = rng.normal(size=16)
        state = rng.random(3)
        idx, values = rbf.encode_sparse(state)

        kept = np.zeros(16)
        np.add.at(kept, idx, values)

        assert np.allclose(sparse_dot(w, idx, values), kept @ w)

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


class TestAllActions:
    @pytest.mark.parametrize('seed', [0, 1])
    def test_1d_idx_returns_each_action_value(self, seed: int):
        """With 2-D weights and no action, a 1-D idx gives one value per action, the sum of each weight row."""
        rng = np.random.default_rng(seed)
        w = rng.normal(size=(32, 3))
        idx = rng.integers(0, 32, size=5)

        result = np.asarray(sparse_dot(w, idx))

        assert result.shape == (3,)
        assert np.allclose(result, w[idx].sum(axis=0))

    def test_each_entry_equals_the_single_action_call(self):
        """Every entry of the all-action result matches the action= call for that column."""
        rng = np.random.default_rng(2)
        w = rng.normal(size=(16, 4))
        idx = rng.integers(0, 16, size=6)

        result = np.asarray(sparse_dot(w, idx))

        for action in range(4):
            assert np.isclose(result[action], sparse_dot(w, idx, action=action))

    @pytest.mark.parametrize('seed', [0, 1])
    def test_batch_returns_one_row_of_action_values_per_state(self, seed: int):
        """A 2-D idx gives an (N, actions) result whose rows are the per-state sums of weight rows."""
        rng = np.random.default_rng(seed)
        w = rng.normal(size=(32, 3))
        idx = rng.integers(0, 32, size=(4, 5))

        result = np.asarray(sparse_dot(w, idx))

        assert result.shape == (4, 3)
        assert np.allclose(result, w[idx].sum(axis=1))

    @pytest.mark.parametrize('seed', [0, 1])
    def test_values_weight_each_selected_row(self, seed: int):
        """With values, each selected weight row is scaled by its own value before summing."""
        rng = np.random.default_rng(seed)
        w = rng.normal(size=(32, 3))
        idx = rng.integers(0, 32, size=5)
        values = rng.normal(size=5)

        assert np.allclose(sparse_dot(w, idx, values), (w[idx] * values[:, None]).sum(axis=0))

    def test_batch_values_weight_each_selected_row(self):
        """The batch form applies each row's values to that row's weight rows."""
        rng = np.random.default_rng(3)
        w = rng.normal(size=(32, 2))
        idx = rng.integers(0, 32, size=(4, 5))
        values = rng.normal(size=(4, 5))

        expected = (w[idx] * values[:, :, None]).sum(axis=1)

        assert np.allclose(sparse_dot(w, idx, values), expected)

    def test_duplicate_indices_count_twice(self):
        """A repeated index adds its weight row once per occurrence."""
        w = np.array([[1.0, 10.0], [2.0, 20.0], [3.0, 30.0]])

        assert np.array_equal(sparse_dot(w, [1, 1]), [4.0, 40.0])

    def test_empty_index_gives_zeros_for_every_action(self):
        """No active features contribute nothing to any action."""
        w = np.ones((3, 2))

        assert np.array_equal(sparse_dot(w, np.array([], dtype=np.int64)), [0.0, 0.0])

    def test_non_contiguous_weights_match_a_contiguous_copy(self):
        """A strided view of the weights gives the same result as a contiguous copy."""
        rng = np.random.default_rng(4)
        wide = rng.normal(size=(16, 6))
        w = wide[:, ::2]
        idx = rng.integers(0, 16, size=(3, 4))

        assert np.allclose(sparse_dot(w, idx), sparse_dot(np.ascontiguousarray(w), idx))

    def test_out_of_range_index_raises_value_error(self):
        """An index outside the feature rows fails the all-action call."""
        with pytest.raises(ValueError):
            sparse_dot(np.zeros((6, 2)), [1, 6])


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

    def test_action_with_1d_weights_raises_value_error(self):
        """An action only makes sense for two-dimensional weights."""
        with pytest.raises(ValueError):
            sparse_dot(np.zeros(6), [0, 1], action=0)

    def test_three_dimensional_indices_raise_value_error(self):
        """Indices must be one- or two-dimensional."""
        with pytest.raises(ValueError):
            sparse_dot(np.zeros(6), np.zeros((2, 2, 2), dtype=np.int64))


class TestSparseAdd:
    def test_2d_weights_without_action_raise_value_error(self):
        """Updates need to know which action column to change, so sparse_add still requires action."""
        with pytest.raises(ValueError):
            sparse_add(np.zeros((6, 2)), [0, 1], 1.0)

    def test_duplicate_indices_accumulate(self):
        """REGRESSION: repeated indices add the delta once per occurrence, so w[1] becomes 1.0."""
        w = np.zeros(3)

        sparse_add(w, [1, 1], 0.5)

        assert np.array_equal(w, [0.0, 1.0, 0.0])

    def test_numpy_fancy_assignment_drops_duplicates(self):
        """Documents why sparse_add exists: numpy w[idx] += d applies the update once, so w[1] is only 0.5."""
        w = np.zeros(3)

        w[np.array([1, 1])] += 0.5

        assert np.array_equal(w, [0.0, 0.5, 0.0])

    def test_values_multiply_the_delta_per_index(self):
        """The update to each index is delta times that index's value."""
        w = np.zeros(3)

        sparse_add(w, [0, 2], 2.0, [0.25, 1.0])

        assert np.array_equal(w, [0.5, 0.0, 2.0])

    def test_duplicate_indices_accumulate_their_own_values(self):
        """Each occurrence of a repeated index adds delta times its own value."""
        w = np.zeros(3)

        sparse_add(w, [1, 1], 2.0, [0.5, 0.25])

        assert np.array_equal(w, [0.0, 1.5, 0.0])

    def test_rbf_sparse_output_updates_the_dense_weights(self):
        """RBF encode_sparse indices and values drive sparse_add to the same update as the dense kept activations."""
        rng = np.random.default_rng(4)
        centers = rng.random((16, 3))
        rbf = RBF(centers, width=0.4, k_nearest=4)
        w = rng.normal(size=16)
        expected = w.copy()
        idx, values = rbf.encode_sparse(rng.random(3))

        kept = np.zeros(16)
        np.add.at(kept, idx, values)
        expected += 0.5 * kept
        sparse_add(w, idx, 0.5, values)

        assert np.allclose(w, expected)


class TestValuesShape:
    def test_dot_values_must_match_the_index_length(self):
        """A 1-D values array must have one entry per index."""
        with pytest.raises(ValueError):
            sparse_dot(np.zeros(6), [0, 1, 2], [1.0, 1.0])

    def test_batch_dot_values_must_match_the_index_shape(self):
        """Batch values must have the same (N, k) shape as idx."""
        with pytest.raises(ValueError):
            sparse_dot(np.zeros(6), [[0, 1], [2, 3]], np.ones((2, 3)))

    def test_one_dimensional_values_do_not_match_batch_idx(self):
        """A 1-D values array does not match a 2-D idx."""
        with pytest.raises(ValueError):
            sparse_dot(np.zeros(6), [[0, 1], [2, 3]], np.ones(4))

    def test_add_values_must_match_the_index_length(self):
        """Mismatched values fail before any weight is written."""
        w = np.arange(4.0)
        before = w.copy()

        with pytest.raises(ValueError):
            sparse_add(w, [0, 1], 1.0, [1.0])

        assert np.array_equal(w, before)

    def test_batch_add_values_must_match_the_index_shape(self):
        """Batch values must have the same (N, k) shape as idx."""
        w = np.zeros(6)

        with pytest.raises(ValueError):
            sparse_add(w, [[0, 1], [2, 3]], 1.0, np.ones((1, 2)))

        assert np.array_equal(w, np.zeros(6))


class TestSparseAddBatch:
    @pytest.mark.parametrize('seed', [0, 1, 2])
    def test_per_row_deltas_equal_sequential_single_adds(self, seed: int):
        """A batch with one delta per row gives the same weights as adding each row in turn."""
        rng = np.random.default_rng(seed)
        idx = rng.integers(0, 32, size=(8, 5))
        deltas = rng.normal(size=8)
        batched = np.zeros(32)
        sequential = np.zeros(32)

        sparse_add(batched, idx, deltas)
        for row, delta in zip(idx, deltas):
            sparse_add(sequential, row, delta)

        assert np.allclose(batched, sequential)

    def test_scalar_delta_broadcasts_to_every_row(self):
        """A scalar delta applies the same update to every row of the batch."""
        idx = np.array([[0, 1], [1, 2], [2, 0]])
        batched = np.zeros(3)
        sequential = np.zeros(3)

        sparse_add(batched, idx, 2.0)
        for row in idx:
            sparse_add(sequential, row, 2.0)

        assert np.array_equal(batched, sequential)
        assert np.array_equal(batched, [4.0, 4.0, 4.0])


class TestAddActionColumn:
    def test_action_column_is_updated(self):
        """With action, only the chosen column receives the update."""
        w = np.zeros((4, 3))

        sparse_add(w, [0, 3, 3], 1.0, action=1)

        assert np.array_equal(w[:, 1], [1.0, 0.0, 0.0, 2.0])

    def test_other_columns_are_untouched(self):
        """Columns other than the chosen action keep their original values."""
        rng = np.random.default_rng(0)
        w = rng.normal(size=(4, 3))
        before = w.copy()

        sparse_add(w, [0, 1, 2], 5.0, action=2)

        assert np.array_equal(w[:, 0], before[:, 0])
        assert np.array_equal(w[:, 1], before[:, 1])


class TestInvalidUpdates:
    def test_out_of_range_index_raises_and_leaves_weights_unchanged(self):
        """A bad index anywhere in idx fails before any weight is written."""
        w = np.arange(4.0)
        before = w.copy()

        with pytest.raises(ValueError):
            sparse_add(w, [0, 1, 4], 1.0)

        assert np.array_equal(w, before)

    def test_out_of_range_index_in_batch_leaves_weights_unchanged(self):
        """A bad index in a later row fails the batch without applying the earlier rows."""
        w = np.arange(4.0)
        before = w.copy()

        with pytest.raises(ValueError):
            sparse_add(w, [[0, 1], [2, -1]], np.array([1.0, 1.0]))

        assert np.array_equal(w, before)

    def test_batch_delta_length_mismatch_raises_and_leaves_weights_unchanged(self):
        """The delta vector must have one entry per row."""
        w = np.zeros(4)

        with pytest.raises(ValueError):
            sparse_add(w, [[0], [1]], np.array([1.0, 1.0, 1.0]))

        assert np.array_equal(w, np.zeros(4))

    def test_array_delta_with_1d_idx_raises_value_error(self):
        """A 1-D idx takes one scalar delta."""
        with pytest.raises(ValueError):
            sparse_add(np.zeros(4), [0, 1], np.array([1.0, 2.0]))

    def test_read_only_weights_raise(self):
        """Weights that are not writeable cannot be updated."""
        w = np.zeros(4)
        w.flags.writeable = False

        with pytest.raises(TypeError):
            sparse_add(w, [0], 1.0)
