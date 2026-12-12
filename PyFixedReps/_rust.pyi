from collections.abc import Mapping, Sequence
from typing import Any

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

class TileCoderCore:
    def __init__(
        self,
        lo: Sequence[float],
        hi: Sequence[float],
        groups: Sequence[Mapping[str, Any]],
    ) -> None: ...
    def features(self) -> int: ...
    def active(self) -> int: ...
    def encode(self, x: np.ndarray) -> np.ndarray: ...
    def encode_batch(self, x: np.ndarray) -> np.ndarray: ...
