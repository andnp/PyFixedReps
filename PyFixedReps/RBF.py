import numpy as np
import numpy.typing as npt

from PyFixedReps._rust import rbf_features
from PyFixedReps.BaseRepresentation import BaseRepresentation


class RBF(BaseRepresentation):
    def __init__(self, params):
        self.centers = np.asarray(params['centers'], dtype=np.float64)
        self.width = float(params['width'])

    def features(self):
        return len(self.centers)

    def encode(self, s: npt.ArrayLike, a: int | None = None):
        s = np.asarray(s, dtype=np.float64)
        return rbf_features(s, self.centers, self.width)
