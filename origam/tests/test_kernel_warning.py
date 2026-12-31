"""An import without the C kernels says so.

The C kernels are built on Linux only: elsewhere, origam runs the NumPy
kernels, which are slower. Silently slow is what this project fights, so
the import warns - unless the fallback was chosen (ORIGAM_DISABLE_NATIVE).
"""

import importlib.util
import os
import subprocess
import sys

import pytest

NATIVE_AVAILABLE = importlib.util.find_spec("origam._kernels") is not None


def _import(env=None):
    """Import origam in a fresh interpreter, with warnings shown."""
    environment = dict(os.environ)
    environment.pop("ORIGAM_DISABLE_NATIVE", None)
    environment.update(env or {})
    return subprocess.run(  # noqa: S603 - fixed argv, no input
        [sys.executable, "-W", "always", "-c", "import origam"],
        capture_output=True,
        text=True,
        env=environment,
        check=False,
    )


def test_import_warns_when_the_native_kernels_are_missing():
    if NATIVE_AVAILABLE:
        pytest.skip("the C kernels are available here")
    out = _import()
    assert out.returncode == 0
    assert "C kernels" in out.stderr
    assert "NumPy kernels" in out.stderr


def test_a_deliberate_disable_does_not_warn():
    """ORIGAM_DISABLE_NATIVE=1 is a choice, not a degradation to report."""
    out = _import({"ORIGAM_DISABLE_NATIVE": "1"})
    assert out.returncode == 0
    assert "C kernels" not in out.stderr


def test_an_import_with_the_native_kernels_does_not_warn():
    if not NATIVE_AVAILABLE:
        pytest.skip("no C kernels here")
    out = _import()
    assert out.returncode == 0
    assert "C kernels" not in out.stderr
