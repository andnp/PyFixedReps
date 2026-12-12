import itertools
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Literal, TypedDict, Unpack

import numpy as np
import numpy.typing as npt

from PyFixedReps._rust import TileCoderCore
from PyFixedReps.BaseRepresentation import BaseRepresentation

Bound = Literal['clip', 'wrap']
Offset = Literal['asymmetric', 'cascade', 'even', 'random']


@dataclass(frozen=True)
class Tiling:
    dims: Sequence[int]
    tiles: int | Sequence[int]
    tilings: int = 1
    offset: Offset = 'asymmetric'
    bound: Bound | Sequence[Bound] = 'clip'
    hash_size: int | None = None


class _TilingOptions(TypedDict, total=False):
    offset: Offset
    bound: Bound | Sequence[Bound]
    hash_size: int | None


def singletons(
    dims: Iterable[int],
    tiles: int,
    tilings: int,
    *,
    include: Sequence[int] = (),
    **options: Unpack[_TilingOptions],
):
    return [_over((d,), include, tiles, tilings, options) for d in dims]


def pairs(
    dims: Iterable[int],
    tiles: int,
    tilings: int,
    *,
    include: Sequence[int] = (),
    **options: Unpack[_TilingOptions],
):
    return [_over(pair, include, tiles, tilings, options) for pair in itertools.combinations(dims, 2)]


def full(
    dims: Iterable[int],
    tiles: int,
    tilings: int,
    *,
    include: Sequence[int] = (),
    **options: Unpack[_TilingOptions],
):
    return [_over(tuple(dims), include, tiles, tilings, options)]


class TileCoder(BaseRepresentation):
    def __init__(
        self,
        dims: int,
        tilings: Sequence[Tiling],
        *,
        input_ranges: Sequence[tuple[float, float] | None] | None = None,
        discrete: Mapping[int, int] | None = None,
        seed: int | None = None,
        scale_output: bool = True,
    ):
        if len(tilings) == 0:
            raise ValueError('TileCoder needs at least one Tiling')

        discrete = dict(discrete or {})
        for dim, cardinality in discrete.items():
            if not 0 <= dim < dims:
                raise ValueError(f'discrete dim {dim} is outside the {dims} input dims')
            if cardinality < 1:
                raise ValueError(f'discrete dim {dim} needs a cardinality of at least 1')

        rng = np.random.default_rng(seed)
        lo, hi = _ranges(dims, input_ranges)
        groups = [_group(tiling, rng, discrete) for tiling in tilings]

        self._core = TileCoderCore(lo, hi, groups)
        self._scale_output = scale_output

    def features(self):
        return self._core.features()

    def active(self):
        return self._core.active()

    def value(self):
        if self._scale_output:
            return 1.0 / self.active()

        return 1.0

    def encode(self, s: npt.ArrayLike):
        arr = np.asarray(s, dtype=np.float64)
        match arr.ndim:
            case 1:
                return self._core.encode(arr)
            case 2:
                return self._core.encode_batch(arr)
            case _:
                raise ValueError(f'expected a state or a batch of states, got shape {arr.shape}')

    def encode_dense(self, s: npt.ArrayLike):
        indices = self.encode(s)
        dense = np.zeros((*indices.shape[:-1], self.features()))

        # hashed tilings can collide within a state; each colliding tiling still contributes
        rows = dense.reshape(-1, self.features())
        cols = indices.reshape(rows.shape[0], indices.shape[-1])
        np.add.at(rows, (np.arange(rows.shape[0])[:, None], cols), self.value())

        return dense


def _ranges(dims: int, input_ranges: Sequence[tuple[float, float] | None] | None):
    if input_ranges is None:
        return [0.0] * dims, [1.0] * dims

    if len(input_ranges) != dims:
        raise ValueError(f'input_ranges has {len(input_ranges)} entries for {dims} dims')

    ranges = [(0.0, 1.0) if r is None else r for r in input_ranges]
    return [lo for lo, _ in ranges], [hi for _, hi in ranges]


def _group(tiling: Tiling, rng: np.random.Generator, discrete: Mapping[int, int]):
    dims = list(tiling.dims)
    n = len(dims)
    if n == 0:
        raise ValueError('Tiling.dims must not be empty')

    is_discrete = [d in discrete for d in dims]
    tiles = [tiling.tiles] * n if isinstance(tiling.tiles, int) else list(tiling.tiles)
    if len(tiles) != n:
        raise ValueError(f'Tiling.tiles has {len(tiles)} entries for {n} dims')

    bounds = [tiling.bound] * n if isinstance(tiling.bound, str) else list(tiling.bound)
    if len(bounds) != n:
        raise ValueError(f'Tiling.bound has {len(bounds)} entries for {n} dims')
    for b in bounds:
        if b not in ('clip', 'wrap'):
            raise ValueError(f"unknown bound {b!r}; expected 'clip' or 'wrap'")

    continuous_tiles = [t for t, disc in zip(tiles, is_discrete) if not disc]
    if any(t < 1 for t in continuous_tiles):
        raise ValueError('Tiling.tiles must be at least 1')

    widths = 1.0 / np.asarray(continuous_tiles, dtype=np.float64)
    offsets = _offsets(tiling, widths, rng)

    return {
        'inputs': dims,
        'tiles': [discrete[d] if disc else t for d, t, disc in zip(dims, tiles, is_discrete)],
        'wrap': [not disc and b == 'wrap' for b, disc in zip(bounds, is_discrete)],
        'discrete': is_discrete,
        'tilings': tiling.tilings,
        'offsets': offsets,
        'hash_size': tiling.hash_size,
    }


def _offsets(tiling: Tiling, widths: np.ndarray, rng: np.random.Generator):
    count = tiling.tilings
    i = np.arange(count)[:, None]
    j = np.arange(widths.size)[None, :]

    match tiling.offset:
        case 'asymmetric':
            shift = ((i * (2 * j + 1)) % count) / count
        case 'cascade':
            shift = i / count
        case 'even':
            shift = (i - count / 2) / count
        case 'random':
            shift = rng.random((count, widths.size))
        case _:
            raise ValueError(f'unknown offset {tiling.offset!r}')

    return (shift * widths).ravel().tolist()


def _over(
    dims: Sequence[int],
    include: Sequence[int],
    tiles: int,
    tilings: int,
    options: _TilingOptions,
):
    return Tiling(
        dims=(*dims, *include),
        tiles=[tiles] * len(dims) + [1] * len(include),
        tilings=tilings,
        **options,
    )
