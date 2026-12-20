"""The package identity: the distribution is origam, not pygam.

The fork renames the importable package; upstream's name is not kept
as an alias (a clean break at 1.0.0).
"""

import importlib.util


def test_imports_as_origam():
    import origam

    assert origam.__version__


def test_pygam_import_name_is_released():
    assert importlib.util.find_spec("pygam") is None
