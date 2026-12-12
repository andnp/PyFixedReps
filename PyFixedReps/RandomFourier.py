from collections.abc import Sequence

import numpy as np
import numpy.typing as npt

from PyFixedReps._ranges import parse_ranges, to_unit
from PyFixedReps.BaseRepresentation import BaseRepresentation


class RandomFourier(BaseRepresentation):
    def __init__(
        self,
        dims: int,
        features: int,
        width: float,
        *,
        input_ranges: Sequence[tuple[float, float] | None] | None = None,
        seed: int | None = None,
    ):
        if features < 1:
            raise ValueError(f'features must be at least 1, got {features}')
        if not width > 0:
            raise ValueError(f'width must be positive, got {width}')

        self._dims = dims
        self._lo, self._hi = parse_ranges(dims, input_ranges)

        rng = np.random.default_rng(seed)
        self._weights = rng.normal(0.0, 1.0 / width, size=(features, dims))
        self._offsets = rng.uniform(0.0, 2.0 * np.pi, size=features)
        self._scale = np.sqrt(2.0 / features)

    def features(self):
        return len(self._offsets)

    def encode(self, s: npt.ArrayLike):
        arr = np.asarray(s, dtype=np.float64)
        if arr.ndim not in (1, 2) or arr.shape[-1] != self._dims:
            raise ValueError(f'expected a state or a batch of {self._dims}-dim states, got shape {arr.shape}')

        u = to_unit(arr, self._lo, self._hi)
        return self._scale * np.cos(u @ self._weights.T + self._offsets)
