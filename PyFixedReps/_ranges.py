from collections.abc import Sequence

import numpy as np
import numpy.typing as npt


def parse_ranges(
    dims: int,
    input_ranges: Sequence[tuple[float, float] | None] | None,
) -> tuple[np.ndarray, np.ndarray]:
    if input_ranges is None:
        return np.zeros(dims, dtype=np.float64), np.ones(dims, dtype=np.float64)

    if len(input_ranges) != dims:
        raise ValueError(f'input_ranges has {len(input_ranges)} entries for {dims} dims')

    ranges = [(0.0, 1.0) if r is None else r for r in input_ranges]
    lo = np.array([lo for lo, _ in ranges], dtype=np.float64)
    hi = np.array([hi for _, hi in ranges], dtype=np.float64)
    return lo, hi


def to_unit(x: npt.ArrayLike, lo: np.ndarray, hi: np.ndarray) -> np.ndarray:
    return (np.asarray(x, dtype=np.float64) - lo) / (hi - lo)
