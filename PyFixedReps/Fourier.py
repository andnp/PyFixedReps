from collections.abc import Sequence

import numpy as np
import numpy.typing as npt

from PyFixedReps._coefficients import coefficients
from PyFixedReps._ranges import parse_ranges, to_unit
from PyFixedReps.BaseRepresentation import BaseRepresentation


class Fourier(BaseRepresentation):
    def __init__(
        self,
        dims: int,
        order: int,
        *,
        input_ranges: Sequence[tuple[float, float] | None] | None = None,
        max_coupling: int | None = None,
    ):
        self._dims = dims
        self._lo, self._hi = parse_ranges(dims, input_ranges)
        self._coefficients = coefficients(dims, order, max_coupling).astype(np.float64)

    def features(self):
        return len(self._coefficients)

    def encode(self, s: npt.ArrayLike):
        arr = np.asarray(s, dtype=np.float64)
        if arr.ndim not in (1, 2) or arr.shape[-1] != self._dims:
            raise ValueError(f'expected a state or a batch of {self._dims}-dim states, got shape {arr.shape}')

        u = to_unit(arr, self._lo, self._hi)
        return np.cos(np.pi * (u @ self._coefficients.T))

    def learning_rate_scale(self):
        norms = np.linalg.norm(self._coefficients, axis=1)
        return np.divide(1.0, norms, out=np.ones_like(norms), where=norms > 0)
