import numpy as np
import numpy.typing as npt

from PyFixedReps._rust import IfddCore
from PyFixedReps.BaseRepresentation import BaseRepresentation
from PyFixedReps.TileCoder import TileCoder


class IFDD(BaseRepresentation):
    def __init__(self, base: TileCoder, *, threshold: float, max_features: int | None = None):
        self._base = base
        self._core = IfddCore(base.features(), float(threshold), max_features)

    def features(self):
        return self._core.features()

    def encode(self, s: npt.ArrayLike):
        arr = np.asarray(s, dtype=np.float64)
        match arr.ndim:
            case 1:
                return self._core.encode(self._base.encode(arr))
            case 2:
                return [self._core.encode(active) for active in self._base.encode(arr)]
            case _:
                raise ValueError(f'expected a state or a batch of states, got shape {arr.shape}')

    def discover(self, s: npt.ArrayLike, td_error: float):
        arr = np.asarray(s, dtype=np.float64)
        if arr.ndim != 1:
            raise ValueError(f'discover takes a single state of shape (dims,), got shape {arr.shape}')
        return self._core.discover(self._core.encode(self._base.encode(arr)), float(td_error))

    def grow(self, w: np.ndarray, added: npt.ArrayLike) -> np.ndarray:
        rows = np.asarray(added, dtype=np.int64)
        if rows.size == 0:
            rows = rows.reshape(0, 3)
        if rows.ndim != 2 or rows.shape[1] != 3:
            raise ValueError(f'added must have shape (n, 3), got shape {rows.shape}')

        out = np.asarray(w, dtype=np.float64)
        if out.ndim not in (1, 2):
            raise ValueError(f'weights must be 1-D or 2-D, got {out.ndim}-D')

        for new, g, h in rows:
            count = out.shape[0]
            if new != count:
                raise ValueError(f'new feature {new} must be appended at index {count}')
            if not (0 <= g < count and 0 <= h < count):
                raise ValueError(f'parents {g} and {h} must be existing features below {count}')
            theta = out[g] + out[h]
            out = np.concatenate([out, theta.reshape(1, *out.shape[1:])])

        if out.shape[0] != self.features():
            raise ValueError(f'grown weights have {out.shape[0]} features but IFDD has {self.features()}')
        return out
