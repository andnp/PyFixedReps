import numpy as np
import numpy.typing as npt

from PyFixedReps._rust import SparseTraces
from PyFixedReps._rust import sparse_add as _sparse_add
from PyFixedReps._rust import sparse_add_batch as _sparse_add_batch
from PyFixedReps._rust import sparse_dot as _sparse_dot
from PyFixedReps._rust import sparse_dot_actions as _sparse_dot_actions
from PyFixedReps._rust import sparse_dot_actions_batch as _sparse_dot_actions_batch
from PyFixedReps._rust import sparse_dot_batch as _sparse_dot_batch

__all__ = ['SparseTraces', 'sparse_add', 'sparse_dot']


def _weights(w: np.ndarray, action: int | None):
    if w.ndim == 1:
        if action is not None:
            raise ValueError('action requires 2-D weights of shape (features, actions)')
        return w
    if w.ndim == 2:
        if action is None:
            raise ValueError('2-D weights of shape (features, actions) require an action')
        return w[:, action]
    raise ValueError(f'weights must be 1-D or 2-D, got {w.ndim}-D')


def _values(indices: np.ndarray, values: npt.ArrayLike | None) -> np.ndarray | None:
    if values is None:
        return None
    arr = np.asarray(values, dtype=np.float64)
    if arr.shape != indices.shape:
        raise ValueError(f'values must have the same shape as idx {indices.shape}, got {arr.shape}')
    return arr


def sparse_dot(
    w: np.ndarray,
    idx: npt.ArrayLike,
    values: npt.ArrayLike | None = None,
    *,
    action: int | None = None,
):
    indices = np.asarray(idx, dtype=np.int64)
    if indices.ndim not in (1, 2):
        raise ValueError(f'idx must be 1-D or 2-D, got {indices.ndim}-D')
    weights = _values(indices, values)
    if w.ndim == 2 and action is None:
        all_actions = _sparse_dot_actions if indices.ndim == 1 else _sparse_dot_actions_batch
        return all_actions(w, indices, weights)
    column = _weights(w, action)
    dot = _sparse_dot if indices.ndim == 1 else _sparse_dot_batch
    return dot(column, indices, weights)


def sparse_add(
    w: np.ndarray,
    idx: npt.ArrayLike,
    delta: float | npt.ArrayLike,
    values: npt.ArrayLike | None = None,
    *,
    action: int | None = None,
):
    target = _weights(w, action)
    indices = np.asarray(idx, dtype=np.int64)
    weights = _values(indices, values)
    delta_array = np.asarray(delta, dtype=np.float64)
    if indices.ndim == 1:
        if delta_array.ndim != 0:
            raise ValueError('a 1-D idx takes a scalar delta')
        _sparse_add(target, indices, float(delta_array), weights)
        return
    if indices.ndim == 2:
        deltas = np.full(indices.shape[0], float(delta_array)) if delta_array.ndim == 0 else delta_array
        _sparse_add_batch(target, indices, deltas, weights)
        return
    raise ValueError(f'idx must be 1-D or 2-D, got {indices.ndim}-D')
