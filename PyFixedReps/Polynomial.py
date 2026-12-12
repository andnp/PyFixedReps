from collections.abc import Sequence

import numpy as np
import numpy.typing as npt

from PyFixedReps._coefficients import coefficients
from PyFixedReps._ranges import parse_ranges, to_unit
from PyFixedReps.BaseRepresentation import BaseRepresentation


class Polynomial(BaseRepresentation):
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
        self._coefficients = coefficients(dims, order, max_coupling)

    def features(self):
        return len(self._coefficients)

    def encode(self, s: npt.ArrayLike):
        arr = np.asarray(s, dtype=np.float64)
        if arr.ndim not in (1, 2) or arr.shape[-1] != self._dims:
            raise ValueError(f'expected a state or a batch of {self._dims}-dim states, got shape {arr.shape}')

        u = to_unit(arr, self._lo, self._hi)
        out = np.ones((*u.shape[:-1], self.features()))
        for d in range(self._dims):
            out *= u[..., d, None] ** self._coefficients[:, d]
        return out
