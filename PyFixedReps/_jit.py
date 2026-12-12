import logging
from collections.abc import Callable
from typing import Any

_has_warned = False

def try2jit[T: Callable[..., Any]](f: T) -> T:
    try:
        from numba import njit
        return njit(f, cache=True, nogil=True, fastmath=True)
    except Exception:
        global _has_warned
        if not _has_warned:
            _has_warned = True
            logging.getLogger('PyFixedReps').warning('Could not jit compile --- expect slow performance')

        return f
