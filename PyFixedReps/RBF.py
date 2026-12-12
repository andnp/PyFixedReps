import numpy as np
import numpy.typing as npt

from PyFixedReps._rust import (
    rbf_features,
    rbf_features_batch,
    rbf_sparse,
    rbf_sparse_batch,
)
from PyFixedReps.BaseRepresentation import BaseRepresentation


class RBF(BaseRepresentation):
    def __init__(
        self,
        centers: npt.ArrayLike,
        width: float | npt.ArrayLike,
        *,
        k_nearest: int | None = None,
    ):
        centers = np.asarray(centers, dtype=np.float64)
        if centers.ndim != 2 or 0 in centers.shape:
            raise ValueError(f'centers must be a non-empty 2-D array, got shape {centers.shape}')

        dims = centers.shape[1]
        widths = np.array(width, dtype=np.float64)
        if widths.ndim == 0:
            widths = np.full(dims, float(widths))
        if widths.shape != (dims,):
            raise ValueError(f'width must be a scalar or have {dims} entries, got shape {widths.shape}')
        if not np.all(widths > 0):
            raise ValueError(f'width must be positive, got {width}')

        if k_nearest is not None and not 1 <= k_nearest <= centers.shape[0]:
            raise ValueError(f'k_nearest must be between 1 and {centers.shape[0]}, got {k_nearest}')

        self._centers = centers
        self._widths = widths
        self._k_nearest = k_nearest

    def features(self):
        return int(self._centers.shape[0])

    def encode(self, s: npt.ArrayLike):
        arr = np.asarray(s, dtype=np.float64)
        match arr.ndim:
            case 1:
                return rbf_features(arr, self._centers, self._widths)
            case 2:
                return rbf_features_batch(arr, self._centers, self._widths)
            case _:
                raise ValueError(f'expected a state or a batch of states, got shape {arr.shape}')

    def encode_sparse(self, s: npt.ArrayLike):
        k = self._k_nearest
        if k is None:
            raise ValueError('encode_sparse needs k_nearest to be set')

        arr = np.asarray(s, dtype=np.float64)
        match arr.ndim:
            case 1:
                return rbf_sparse(arr, self._centers, self._widths, k)
            case 2:
                return rbf_sparse_batch(arr, self._centers, self._widths, k)
            case _:
                raise ValueError(f'expected a state or a batch of states, got shape {arr.shape}')
