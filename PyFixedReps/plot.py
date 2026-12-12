from typing import Protocol

import matplotlib.pyplot as plt
import numpy as np
import numpy.typing as npt
from matplotlib.axes import Axes
from matplotlib.cm import ScalarMappable
from matplotlib.colors import Normalize
from matplotlib.patches import Rectangle

from PyFixedReps.AdaptiveTileCoder import AdaptiveTileCoder
from PyFixedReps.TileCoder import TileCoder

Extent = tuple[tuple[float, float], tuple[float, float]]


class _Featurized(Protocol):
    def encode(self, s: npt.ArrayLike) -> npt.ArrayLike: ...

    def features(self) -> int: ...


def plot_tilings(
    tc: TileCoder,
    *,
    dims: tuple[int, int] = (0, 1),
    extent: Extent = ((0.0, 1.0), (0.0, 1.0)),
    at: npt.ArrayLike | None = None,
    resolution: int = 256,
    ax: Axes | None = None,
):
    ax = _axes(ax)
    states = _grid(dims, extent, at, resolution)
    indices = np.asarray(tc.encode(states)).reshape(resolution, resolution, -1)
    cmap = plt.get_cmap('tab10')

    for tiling in range(indices.shape[-1]):
        cells = indices[:, :, tiling]
        edges = np.zeros((resolution, resolution), dtype=bool)
        edges[:, :-1] |= cells[:, 1:] != cells[:, :-1]
        edges[:-1, :] |= cells[1:, :] != cells[:-1, :]

        rgba = np.zeros((resolution, resolution, 4))
        rgba[edges] = cmap(tiling % cmap.N)
        ax.imshow(rgba, origin='lower', extent=_flat(extent), interpolation='nearest', aspect='auto')

    _label(ax, dims, extent)
    return ax


def plot_partition(
    atc: AdaptiveTileCoder,
    *,
    dims: tuple[int, int] = (0, 1),
    ax: Axes | None = None,
    cmap: str = 'viridis',
):
    ax = _axes(ax)
    bounds = atc.bounds()
    if bounds.shape[1] != 2:
        raise ValueError(f'plot_partition needs a 2-D AdaptiveTileCoder, got {bounds.shape[1]} dims')

    lo = bounds[:, :, 0]
    hi = bounds[:, :, 1]
    values = np.asarray(atc.value((lo + hi) / 2))

    colormap = plt.get_cmap(cmap)
    norm = Normalize(vmin=float(values.min()), vmax=float(values.max()))
    for (x0, y0), (x1, y1), value in zip(lo[:, list(dims)], hi[:, list(dims)], values):
        ax.add_patch(
            Rectangle(
                (x0, y0),
                x1 - x0,
                y1 - y0,
                facecolor=colormap(norm(value)),
                edgecolor='black',
                linewidth=0.5,
            )
        )

    mappable = ScalarMappable(norm=norm, cmap=colormap)
    mappable.set_array(values)
    ax.figure.colorbar(mappable, ax=ax, label='value')

    ax.set_xlim(lo[:, dims[0]].min(), hi[:, dims[0]].max())
    ax.set_ylim(lo[:, dims[1]].min(), hi[:, dims[1]].max())
    _label(ax, dims, None)
    return ax


def plot_features(
    rep: _Featurized,
    *,
    feature: int,
    dims: tuple[int, int] = (0, 1),
    extent: Extent = ((0.0, 1.0), (0.0, 1.0)),
    at: npt.ArrayLike | None = None,
    resolution: int = 256,
    ax: Axes | None = None,
    cmap: str = 'viridis',
):
    ax = _axes(ax)
    count = rep.features()
    if not 0 <= feature < count:
        raise ValueError(f'feature {feature} is outside the {count} features')

    out = rep.encode(_grid(dims, extent, at, resolution))
    activation = _activation(rep, out, feature)
    image = activation.reshape(resolution, resolution)

    shown = ax.imshow(image, origin='lower', extent=_flat(extent), aspect='auto', cmap=cmap)
    ax.figure.colorbar(shown, ax=ax, label=f'feature {feature}')
    _label(ax, dims, None)
    return ax


def _axes(ax: Axes | None):
    return plt.gca() if ax is None else ax


def _grid(dims: tuple[int, int], extent: Extent, at: npt.ArrayLike | None, resolution: int):
    base = np.zeros(max(dims) + 1) if at is None else np.asarray(at, dtype=np.float64)
    (x0, x1), (y0, y1) = extent
    xs, ys = np.meshgrid(np.linspace(x0, x1, resolution), np.linspace(y0, y1, resolution))

    states = np.tile(base, (resolution * resolution, 1))
    states[:, dims[0]] = xs.ravel()
    states[:, dims[1]] = ys.ravel()
    return states


def _activation(rep: _Featurized, out: npt.ArrayLike, feature: int):
    arr = np.asarray(out)
    if arr.ndim == 2 and np.issubdtype(arr.dtype, np.floating):
        return arr[:, feature]
    if arr.ndim == 2 and np.issubdtype(arr.dtype, np.integer):
        return (arr == feature).any(axis=1).astype(np.float64)
    raise TypeError(
        f'{type(rep).__name__}.encode returned shape {arr.shape} and dtype {arr.dtype}; '
        'expected dense float features or integer feature indices'
    )


def _flat(extent: Extent):
    (x0, x1), (y0, y1) = extent
    return (x0, x1, y0, y1)


def _label(ax: Axes, dims: tuple[int, int], extent: Extent | None):
    ax.set_xlabel(f'x{dims[0]}')
    ax.set_ylabel(f'x{dims[1]}')
    if extent is not None:
        (x0, x1), (y0, y1) = extent
        ax.set_xlim(x0, x1)
        ax.set_ylim(y0, y1)
