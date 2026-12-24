"""The model matrix kept as short runs of non-zeros instead of a sparse matrix.

A row of a cubic spline has 4 consecutive non-zeros. The sum-to-zero
transform destroys that structure (it doubles the density of the design), so
the raw basis B is kept and the transform T is applied to the small products:

    X = B T        X'WX = T' (B'WB) T        X beta = B (T beta)

The heavy loops live in origam/_kernels.c; origam/_kernels_py.py is the
drop-in NumPy version.
"""

import os

import numpy as np
import scipy as sp

from origam import _kernels_py

try:
    if os.environ.get("ORIGAM_DISABLE_NATIVE"):
        raise ImportError("native kernels disabled by ORIGAM_DISABLE_NATIVE")
    from origam import _kernels
except ImportError:
    _kernels = None

KERNELS = _kernels if _kernels is not None else _kernels_py

ROWS = 16_384  # rows evaluated at once


def spline_runs(x, edge_knots, n_splines, order, periodic):
    """(start, val) of one spline run; raw columns: see raw_columns()."""
    lo, hi = np.sort(np.asarray(edge_knots, dtype=float))[[0, -1]]
    x = np.ascontiguousarray(x, dtype=float)
    start = np.empty(len(x), dtype=np.int32)
    val = np.empty(len(x) * (order + 1))
    cells = n_splines if periodic else n_splines - order
    kernels = KERNELS if order <= KERNELS.MAX_ORDER else _kernels_py
    kernels.basis(x, lo, hi, cells, order, int(periodic), 0, start, val)
    return start, val.reshape(len(x), order + 1)


def raw_columns(n_splines, order, periodic):
    """Raw width of a spline: a periodic basis is stored unwrapped."""
    return n_splines + order * periodic


def fold(n_splines, order, periodic):
    """Maps the unwrapped periodic columns back onto n_splines columns."""
    if not (periodic and order):
        return sp.sparse.eye_array(n_splines, format="csc")
    raw = np.arange(n_splines + order, dtype=np.int32)
    return sp.sparse.csc_array(
        (np.ones(len(raw)), (raw, raw % n_splines)), shape=(len(raw), n_splines)
    )


def column_sums(x, edge_knots, n_splines, order, periodic):
    """B' 1 for one spline, evaluated by blocks: O(n), no matrix."""
    total = np.zeros(raw_columns(n_splines, order, periodic))
    length = np.array([order + 1], dtype=np.int32)
    kernels = KERNELS if order <= KERNELS.MAX_ORDER else _kernels_py
    for lo in range(0, len(x), ROWS):
        start, val = spline_runs(
            x[lo : lo + ROWS], edge_knots, n_splines, order, periodic
        )
        n = len(start)
        kernels.rmatvec(start[None], val, length, n, 0, n, np.ones(n), total)
    return fold(n_splines, order, periodic).T @ total


def sum_to_zero(c):
    """Sparse basis of the null space of c' (pivot absorption, #530).

    Column j is e_j - (c_j / c_p) e_p. The pivot is the first entry within
    1e-9 of max|c|: on symmetric data several entries tie up to rounding, and
    a bare argmax would let the kernel or the CPU choose the parametrization.
    """
    c = np.asarray(c, dtype=float).ravel()
    norm = np.linalg.norm(c)
    if not np.isfinite(norm) or norm == 0.0:
        raise ValueError(
            "degenerate sum-to-zero constraint direction: the basis columns sum to zero"
        )
    c = c / norm
    size = np.abs(c)
    p = int(np.argmax(size >= size.max() * (1 - 1e-9)))
    # int32 on purpose: int64 indices here would spread to the whole model matrix
    keep = np.delete(np.arange(len(c), dtype=np.int32), p)
    j = np.arange(len(c) - 1, dtype=np.int32)
    Z = sp.sparse.csc_array(
        (
            np.r_[np.ones(len(j)), -c[keep] / c[p]],
            (np.r_[keep, np.full(len(j), p, dtype=np.int32)], np.r_[j, j]),
        ),
        shape=(len(c), len(j)),
    )
    Z.eliminate_zeros()  # empty basis columns: keep Z' P Z sparse (#294)
    return Z
