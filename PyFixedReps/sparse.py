import numpy as np
import numpy.typing as npt

from PyFixedReps._rust import sparse_dot as _sparse_dot
from PyFixedReps._rust import sparse_dot_batch as _sparse_dot_batch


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


def sparse_dot(
    w: np.ndarray,
    idx: npt.ArrayLike,
    scale: float = 1.0,
    *,
    action: int | None = None,
):
    column = _weights(w, action)
    indices = np.asarray(idx, dtype=np.int64)
    if indices.ndim == 1:
        return _sparse_dot(column, indices, scale)
    if indices.ndim == 2:
        return _sparse_dot_batch(column, indices, scale)
    raise ValueError(f'idx must be 1-D or 2-D, got {indices.ndim}-D')
