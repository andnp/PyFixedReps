import logging
from collections.abc import Callable
from typing import Any

_has_warned = False

def try2jit[T: Callable[..., Any]](f: T) -> T:
    try:
        from numba import njit
        return njit(f, cache=True, nogil=True, fastmath=True)
    # numba can raise non-ImportError errors at decoration time (e.g. no cache locator); any failure must fall back
    except Exception:  # noqa: BLE001
        global _has_warned
        if not _has_warned:
            _has_warned = True
            logging.getLogger('PyFixedReps').warning('Could not jit compile --- expect slow performance')

        return f
