from collections.abc import Sequence

import numpy as np
import numpy.typing as npt

from PyFixedReps._ranges import parse_ranges, to_unit
from PyFixedReps._rust import kanerva_nearest_batch
from PyFixedReps.BaseRepresentation import BaseRepresentation


# Fitting takes a dense O(M^3) eigendecomposition, so it is meant for up to a few thousand samples.
class ProtoValueFunctions(BaseRepresentation):
    def __init__(
        self,
        samples_unit: np.ndarray,
        eigenvectors: np.ndarray,
        eigenvalues: np.ndarray,
        degrees: np.ndarray,
        neighbors: int,
        lo: np.ndarray,
        hi: np.ndarray,
    ):
        self._samples = samples_unit
        self._eigenvectors = eigenvectors
        self._eigenvalues = eigenvalues
        self._degrees = degrees
        self._neighbors = neighbors
        self._lo = lo
        self._hi = hi

    @classmethod
    def fit(
        cls,
        samples: npt.ArrayLike,
        *,
        features: int,
        neighbors: int = 10,
        input_ranges: Sequence[tuple[float, float] | None] | None = None,
    ):
        arr = np.asarray(samples, dtype=np.float64)
        if arr.ndim != 2 or arr.shape[0] < 2:
            raise ValueError(f'samples must be a (M, dims) array with M >= 2, got shape {arr.shape}')
        if not np.all(np.isfinite(arr)):
            raise ValueError('samples must be finite')

        count, dims = arr.shape
        if not 1 <= neighbors <= count - 1:
            raise ValueError(f'neighbors must be between 1 and {count - 1}, got {neighbors}')
        if not 1 <= features <= count:
            raise ValueError(f'features must be between 1 and {count}, got {features}')

        lo, hi = parse_ranges(dims, input_ranges)
        unit = to_unit(arr, lo, hi)

        nearest = kanerva_nearest_batch(unit, unit, 'l2', neighbors + 1)
        drop = nearest == np.arange(count)[:, None]
        drop[~drop.any(axis=1), -1] = True
        knn = nearest[~drop].reshape(count, neighbors)

        adjacency = np.zeros((count, count))
        np.put_along_axis(adjacency, knn, 1.0, axis=1)
        weights = np.maximum(adjacency, adjacency.T)
        degrees = weights.sum(axis=1)

        scale = 1.0 / np.sqrt(degrees)
        laplacian = np.eye(count) - scale[:, None] * weights * scale[None, :]
        eigenvalues, eigenvectors = np.linalg.eigh(laplacian)
        eigenvalues = eigenvalues[:features]
        if np.any(np.abs(1.0 - eigenvalues) < 1e-8):
            raise ValueError(
                'a kept eigenvalue is 1, where the Nystrom extension is undefined; use fewer features'
            )

        return cls(unit, eigenvectors[:, :features], eigenvalues, degrees, neighbors, lo, hi)

    def features(self):
        return int(self._eigenvectors.shape[1])

    @property
    def eigenvalues(self):
        return self._eigenvalues.copy()

    def encode(self, s: npt.ArrayLike):
        arr = np.asarray(s, dtype=np.float64)
        if not np.all(np.isfinite(arr)):
            raise ValueError('states must be finite')
        if arr.ndim not in (1, 2):
            raise ValueError(f'expected a state or a batch of states, got shape {arr.shape}')

        unit = to_unit(np.atleast_2d(arr), self._lo, self._hi)
        nearest = kanerva_nearest_batch(unit, self._samples, 'l2', self._neighbors)
        weights = 1.0 / np.sqrt(self._neighbors * self._degrees[nearest])
        phi = np.einsum('nk,nkf->nf', weights, self._eigenvectors[nearest]) / (1.0 - self._eigenvalues)

        return phi[0] if arr.ndim == 1 else phi
