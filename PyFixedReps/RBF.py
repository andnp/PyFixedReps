import numpy as np
import numpy.typing as npt

from PyFixedReps._rust import rbf_features, rbf_features_batch
from PyFixedReps.BaseRepresentation import BaseRepresentation


class RBF(BaseRepresentation):
    def __init__(self, centers: npt.ArrayLike, width: float | npt.ArrayLike):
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

        self.centers = centers
        self.widths = widths

    def features(self):
        return int(self.centers.shape[0])

    def encode(self, s: npt.ArrayLike):
        arr = np.asarray(s, dtype=np.float64)
        match arr.ndim:
            case 1:
                return rbf_features(arr, self.centers, self.widths)
            case 2:
                return rbf_features_batch(arr, self.centers, self.widths)
            case _:
                raise ValueError(f'expected a state or a batch of states, got shape {arr.shape}')
