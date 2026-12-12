import sys
import sysconfig

import pytest

import PyFixedReps  # noqa: F401


@pytest.mark.skipif(not sysconfig.get_config_var('Py_GIL_DISABLED'), reason='needs a free-threaded build')
def test_import_keeps_the_gil_disabled():
    """
    Importing the extension must not re-enable the GIL on free-threaded builds,
    which CPython does for any module that does not declare free-threading support.
    """
    assert not sys._is_gil_enabled()
