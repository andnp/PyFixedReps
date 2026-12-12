from collections.abc import Sequence
from typing import Literal

import numpy as np
import numpy.typing as npt

from PyFixedReps._ranges import parse_ranges
from PyFixedReps._rust import AdaptiveTileCoderCore
from PyFixedReps.BaseRepresentation import BaseRepresentation

Criterion = Literal['value', 'policy']


class AdaptiveTileCoder(BaseRepresentation):
    def __init__(
        self,
        dims: int,
        *,
        input_ranges: Sequence[tuple[float, float] | None] | None = None,
        initial_tiles: int | Sequence[int] = 2,
        patience: int = 50,
        criterion: Criterion = 'value',
        max_tiles: int | None = None,
    ):
        lo, hi = parse_ranges(dims, input_ranges)
        tiles = [initial_tiles] * dims if isinstance(initial_tiles, int) else list(initial_tiles)
        if len(tiles) != dims:
            raise ValueError(f'initial_tiles has {len(tiles)} entries for {dims} dims')

        self._core = AdaptiveTileCoderCore(lo.tolist(), hi.tolist(), tiles, patience, criterion, max_tiles)

    def features(self):
        return self._core.tiles()

    def encode(self, s: npt.ArrayLike):
        arr = _as_float(s)
        match arr.ndim:
            case 1:
                return self._core.encode(arr)
            case 2:
                return self._core.encode_batch(arr)
            case _:
                raise ValueError(f'expected a state or a batch of states, got shape {arr.shape}')

    def value(self, s: npt.ArrayLike):
        arr = _as_float(s)
        match arr.ndim:
            case 1:
                return self._core.value(arr)
            case 2:
                return self._core.value_batch(arr)
            case _:
                raise ValueError(f'expected a state or a batch of states, got shape {arr.shape}')

    def update(self, s: npt.ArrayLike, target: float, alpha: float) -> bool:
        return self._core.update(_state(s), float(target), float(alpha))

    def observe_policy(self, successors: npt.ArrayLike, rewards: npt.ArrayLike, gamma: float) -> None:
        self._core.observe_policy(_batch(successors), _rewards(rewards), float(gamma))

    def bounds(self) -> np.ndarray:
        return self._core.bounds()


def _as_float(s: npt.ArrayLike) -> np.ndarray:
    return np.asarray(s, dtype=np.float64)


def _state(s: npt.ArrayLike) -> np.ndarray:
    arr = _as_float(s)
    if arr.ndim != 1:
        raise ValueError(f'expected a state of shape (dims,), got shape {arr.shape}')
    return arr


def _batch(s: npt.ArrayLike) -> np.ndarray:
    arr = _as_float(s)
    if arr.ndim != 2:
        raise ValueError(f'expected a batch of shape (actions, dims), got shape {arr.shape}')
    return arr


def _rewards(r: npt.ArrayLike) -> np.ndarray:
    arr = np.asarray(r, dtype=np.float64)
    if arr.ndim != 1:
        raise ValueError(f'expected rewards of shape (actions,), got shape {arr.shape}')
    return arr
