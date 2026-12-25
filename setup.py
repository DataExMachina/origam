"""Build the optional C kernels; every other setting lives in pyproject.toml."""

import os
import sys
import sysconfig

from setuptools import Extension, setup

# The free-threaded builds have no stable ABI: they get a version-specific wheel.
FREE_THREADED = bool(sysconfig.get_config_var("Py_GIL_DISABLED"))
MSVC = sys.platform == "win32"
# the release also ships one wheel without the kernels, for the platforms that
# have no binary wheel (see .github/workflows/pypi.yml)
PURE = os.environ.get("ORIGAM_PURE_PYTHON") == "1"

kernels = Extension(
    "origam._kernels",
    sources=["origam/_kernels.c"],
    define_macros=[] if FREE_THREADED else [("Py_LIMITED_API", "0x030B0000")],
    py_limited_api=not FREE_THREADED,
    extra_compile_args=["/O2", "/std:c11"] if MSVC else ["-std=c11", "-O3"],
    # a missing compiler must not break `pip install git+...`: the NumPy
    # fallback in origam/_design.py takes over
    optional=True,
)

ABI3 = {"bdist_wheel": {"py_limited_api": "cp311"}}

setup(
    ext_modules=[] if PURE else [kernels],
    options={} if PURE or FREE_THREADED else ABI3,
)
