from collections.abc import Sequence

import numpy as np

def get_tc_indices(
    dims: int,
    tiles: np.ndarray,
    tilings: int,
    bound: np.ndarray,
    offsets: np.ndarray,
    bound_strats: Sequence[str],
    pos: np.ndarray,
) -> np.ndarray: ...

def rbf_features(x: np.ndarray, centers: np.ndarray, width: float) -> np.ndarray: ...
