import itertools

import numpy as np


def coefficients(dims: int, order: int, max_coupling: int | None) -> np.ndarray:
    if order < 0:
        raise ValueError(f'order must be non-negative, got {order}')

    limit = dims if max_coupling is None else max_coupling
    if not 1 <= limit <= dims:
        raise ValueError(f'max_coupling must be between 1 and {dims}, got {max_coupling}')

    rows = [c for c in itertools.product(range(order + 1), repeat=dims) if sum(v != 0 for v in c) <= limit]
    return np.array(rows, dtype=np.int64).reshape(len(rows), dims)
