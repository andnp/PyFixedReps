from collections.abc import Sequence
from typing import Literal

import numpy as np
import numpy.typing as npt

from PyFixedReps._ranges import parse_ranges, to_unit
from PyFixedReps._rust import kanerva_nearest, kanerva_nearest_batch
from PyFixedReps.BaseRepresentation import BaseRepresentation


class Kanerva(BaseRepresentation):
    def __init__(
        self,
        dims: int,
        prototypes: int | npt.ArrayLike,
        *,
        k_nearest: int,
        input_ranges: Sequence[tuple[float, float] | None] | None = None,
        seed: int | None = None,
        metric: Literal['l2', 'linf'] = 'l2',
    ):
        if dims < 1:
            raise ValueError(f'dims must be at least 1, got {dims}')
        if metric not in ('l2', 'linf'):
            raise ValueError(f"metric must be 'l2' or 'linf', got {metric!r}")

        lo, hi = parse_ranges(dims, input_ranges)

        if isinstance(prototypes, int):
            if prototypes < 1:
                raise ValueError(f'prototypes must be at least 1, got {prototypes}')
            unit = np.random.default_rng(seed).random((prototypes, dims))
        else:
            raw = np.asarray(prototypes, dtype=np.float64)
            if raw.ndim != 2 or raw.shape[0] < 1 or raw.shape[1] != dims:
                raise ValueError(f'prototypes must be an int or a (P, {dims}) array, got shape {raw.shape}')
            if not np.all(np.isfinite(raw)):
                raise ValueError('prototypes must be finite')
            unit = to_unit(raw, lo, hi)

        count = unit.shape[0]
        if not 1 <= k_nearest <= count:
            raise ValueError(f'k_nearest must be between 1 and {count}, got {k_nearest}')

        self._lo = lo
        self._hi = hi
        self._prototypes = unit
        self._k = k_nearest
        self._metric = metric

    def features(self):
        return int(self._prototypes.shape[0])

    def active(self):
        return self._k

    def value(self):
        return 1.0 / self._k

    def encode(self, s: npt.ArrayLike):
        arr = np.asarray(s, dtype=np.float64)
        if not np.all(np.isfinite(arr)):
            raise ValueError('states must be finite')

        unit = to_unit(arr, self._lo, self._hi)
        match unit.ndim:
            case 1:
                return kanerva_nearest(unit, self._prototypes, self._metric, self._k)
            case 2:
                return kanerva_nearest_batch(unit, self._prototypes, self._metric, self._k)
            case _:
                raise ValueError(f'expected a state or a batch of states, got shape {arr.shape}')

    def encode_dense(self, s: npt.ArrayLike):
        indices = self.encode(s)
        dense = np.zeros((*indices.shape[:-1], self.features()))
        np.put_along_axis(dense, indices, self.value(), axis=-1)
        return dense
