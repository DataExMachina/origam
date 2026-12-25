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
from origam.utils import dense_col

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


class Design:
    """X = B T with B evaluated as runs, ``rows`` rows at a time.

    Parameters
    ----------
    terms : iterable of compiled terms
    X : validated input data, dense or scipy.sparse CSC
    rows : rows evaluated at once
    """

    def __init__(self, terms, X, rows=ROWS):
        self.groups = _group_factor_by(list(terms))
        # row slices of a CSC matrix cost O(nnz) each
        self.X = X.tocsr() if sp.sparse.issparse(X) else X
        self.n = X.shape[0]
        self.rows = int(rows)
        if self.rows < 1:
            raise ValueError(f"rows must be positive, got {rows}")
        widths, lens, transforms = [], [], []
        for group in self.groups:
            head = group[0]
            widths.append(head._raw_width() * len(group))
            lens += head._run_lengths()
            transforms += [t._run_transform() for t in group]
        self.offsets = np.r_[0, np.cumsum(widths)].astype(int)
        self.M = int(self.offsets[-1])
        self.lens = np.asarray(lens, dtype=np.int32)
        self.T = sp.sparse.block_diag(transforms, format="csc")
        self.m = self.T.shape[1]
        self.shape = (self.n, self.m)

    @property
    def kernels(self):
        """The C kernels, or their twins when a spline order is beyond them.

        A property: a module kept as an attribute cannot be pickled.
        """
        return KERNELS if self.lens.max() <= KERNELS.MAX_ORDER + 1 else _kernels_py

    # -- evaluation ---------------------------------------------------------

    def _evaluate(self, a, b):
        """Runs of the rows a..b: start (R, b - a), list of (b - a, len) values."""
        X = self.X[a:b]
        starts, vals = [], []
        for group, offset in zip(self.groups, self.offsets):
            s, v = _group_runs(group, X)
            starts += [row + np.int32(offset) for row in s]
            vals += v
        start = np.stack(starts).astype(np.int32, copy=False)
        # the only guard of the C kernels against an out-of-bounds access;
        # the upper bound adds in int64: start + len near 2**31 would wrap
        # int32 and slip past the check (CWE-190)
        if b > a and (
            start.min() < 0
            or (start.max(axis=1).astype(np.int64) + self.lens.astype(np.int64)).max()
            > self.M
        ):
            raise IndexError("a row refers to a column outside of the basis")
        return start, vals

    def _pieces(self):
        """Yield (kernel arguments, slice of the length-n vectors)."""
        for lo in range(0, self.n, self.rows):
            hi = min(lo + self.rows, self.n)
            start, vals = self._evaluate(lo, hi)
            val = np.concatenate([v.ravel() for v in vals])
            yield (start, val, self.lens, hi - lo, 0, hi - lo), slice(lo, hi)

    # -- products -----------------------------------------------------------

    def dot(self, coef):
        """X @ coef."""
        beta = np.ascontiguousarray(self.T @ np.asarray(coef, dtype=float).ravel())
        out = np.empty(self.n)
        for args, rows in self._pieces():
            self.kernels.matvec(*args, beta, out[rows])
        return out

    def quadform(self, cov):
        """diag(X cov X').

        The conjugated covariance C = T cov T' is dense (M, M): memory
        scales with the square of the raw basis width (the kernel
        contract; fine for spline models, a follow-up chunks tensors).
        """
        C = np.ascontiguousarray(self.T @ (self.T @ cov).T)
        out = np.empty(self.n)
        for args, rows in self._pieces():
            self.kernels.quadform(*args, C, self.M, out[rows])
        return out


def _group_factor_by(terms):
    """Expanded factor-by levels share one basis: one group per by-term."""
    groups = []
    for term in terms:
        key = _by_key(term)
        if key is not None and groups and _by_key(groups[-1][0]) == key:
            groups[-1].append(term)
        else:
            groups.append([term])
    return groups


def _by_key(term):
    if getattr(term, "by_level", None) is None:
        return None
    return (
        term.feature,
        term.by,
        term.n_splines,
        term.spline_order,
        term.basis,
        tuple(np.ravel(term.edge_knots_)),
        tuple(term.by_levels),
    )


def _group_runs(group, X):
    head = group[0]
    if getattr(head, "by_level", None) is None:
        return head._runs(X)
    # one run for the whole factor: the row's level selects the column block
    codes = dense_col(X[:, head.by])
    if not np.all(np.isin(codes, head.by_levels)):
        unknown = np.setdiff1d(np.unique(codes), head.by_levels)
        raise ValueError(
            "factor by-variable contains level codes unseen at "
            f"fit time: {unknown.tolist()}"
        )
    start, val = head._basis_runs(X)
    first = min(head.by_levels)  # codes are contiguous, not small
    position = np.full(max(head.by_levels) - first + 1, -1)
    position[[t.by_level - first for t in group]] = np.arange(len(group))
    level = position[codes.astype(int) - first]
    if (level < 0).any():  # a single level of the factor (partial dependence)
        val = val * (level >= 0)[:, None]
        level = np.maximum(level, 0)
    return [start + (level * head._raw_width()).astype(np.int32)], [val]
