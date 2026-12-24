"""NumPy twins of origam/_kernels.c: same names, same arguments, same results.

Used when the extension is missing (no compiler, PyPy, ORIGAM_DISABLE_NATIVE=1)
and as the oracle of the C kernels in the test suite.

The kernels trust their index buffers: 0 <= start and start + len <= M is
enforced once by the caller (the planned Design._evaluate), never here. Output
buffers must be C-contiguous float64/int32 arrays - the C twin enforces it
through the buffer protocol, and scatter raises rather than silently writing
into a reshape copy.
"""

import numpy as np
import scipy as sp

MAX_ORDER = 1_000_000  # no limit here; the C twin stops at 15
_ROWS = 4096  # dense rows per BLAS call: 4096 x 160 doubles fit in L2/L3


def _runs(val, lens, n):
    """Yield (run, val block of shape (n, len))."""
    offset = 0
    for p, length in enumerate(lens):
        yield p, val[offset : offset + n * length].reshape(n, length)
        offset += n * length


def basis(x, lo, hi, cells, order, periodic, col0, start, val):
    """The order + 1 non-zero uniform B-splines of every row (local de Boor)."""
    scale = hi - lo if hi > lo else 1.0
    s = (x - lo) / scale
    if periodic:
        s = s % (1 + 1e-9)
    t = s * cells
    # nan counts as left of the domain: it must never reach the int cast
    k = np.where(s >= 0, np.clip(np.floor(t), 0, cells - 1), 0.0)
    outside = ~((s >= 0) & (s <= 1))
    any_outside = bool(outside.any())
    N = val.reshape(len(x), order + 1)
    if order == 0:
        # indicator basis: same bins as the knot comparisons it replaces
        step = 1.0 / cells
        k -= (k > 0) & (s < k * step)
        k += (k + 1 < cells) & (s >= (k + 1) * step)
        N[:, 0] = (s >= 0) & (s < 1 + 1e-9)
    else:
        u = np.where(outside, (s > 1).astype(float), t - k) if any_outside else t - k
        N[:, 0] = 1.0
        lower = None
        for j in range(1, order + 1):
            if j == order and any_outside:
                lower = N[outside, :order].copy()
            saved = 0.0
            for r in range(j):
                tmp = N[:, r] / j
                N[:, r] = saved + (r + 1 - u) * tmp
                saved = (u + (j - r - 1)) * tmp
            N[:, j] = saved
        if any_outside:  # linear extrapolation past the edge knots
            d = (t - k - u)[outside, None]
            slope = np.zeros((len(d), order + 1))
            slope[:, :order] -= lower
            slope[:, 1:] += lower
            N[outside] += d * slope
    start[:] = k.astype(np.int32) + col0


def scatter(start, val, lens, n, a, b, sw, M, D):
    """Dense rows a..b of diag(sw) B. Runs never share a column: plain writes."""
    if D.dtype != np.float64 or not D.flags.c_contiguous:
        raise ValueError("D: expected a C-contiguous float64 array")
    D[:] = 0.0
    flat, row = D.reshape(-1), np.arange(b - a) * M
    for p, v in _runs(val, lens, n):
        at = row + start[p, a:b]
        for e in range(lens[p]):
            flat[at + e] = sw[a:b] * v[a:b, e]


def gram(start, val, lens, n, a, b, w2, wz, N, r):
    """N += B' diag(w2) B and r += B' wz over the rows a..b."""
    M = len(r)
    rmatvec(start, val, lens, n, a, b, wz, r)
    k = int(np.sum(lens))
    if 60 * k**2 < M**2 / 2:
        # very sparse rows (large factors): the sparse product wins
        cols = np.concatenate(
            [start[p, a:b, None] + np.arange(lens[p]) for p in range(len(lens))], axis=1
        )
        data = np.concatenate([v[a:b] for _, v in _runs(val, lens, n)], axis=1)
        indptr = np.arange(0, (b - a) * k + 1, k)
        B = sp.sparse.csr_array((data.ravel(), cols.ravel(), indptr), shape=(b - a, M))
        N += (B.T @ (sp.sparse.diags(w2[a:b]) @ B)).toarray()
        return
    sw = np.sqrt(w2)
    D = np.empty((min(_ROWS, b - a), M))
    for lo in range(a, b, _ROWS):
        hi = min(lo + _ROWS, b)
        block = D[: hi - lo]
        scatter(start, val, lens, n, lo, hi, sw, M, block)
        N += block.T @ block


def matvec(start, val, lens, n, a, b, beta, out):
    """out[a:b] = (B beta)[a:b]."""
    out[a:b] = 0.0
    for p, v in _runs(val, lens, n):
        for e in range(lens[p]):
            out[a:b] += beta[start[p, a:b] + e] * v[a:b, e]


def rmatvec(start, val, lens, n, a, b, x, r):
    """r += B[a:b]' x[a:b]."""
    for p, v in _runs(val, lens, n):
        for e in range(lens[p]):
            r += np.bincount(
                start[p, a:b] + e, weights=x[a:b] * v[a:b, e], minlength=len(r)
            )


def quadform(start, val, lens, n, a, b, C, M, out):
    """out[a:b] = diag(B C B')[a:b]."""
    D = np.empty((min(_ROWS, b - a), M))
    ones = np.ones(n)
    for lo in range(a, b, _ROWS):
        hi = min(lo + _ROWS, b)
        block = D[: hi - lo]
        scatter(start, val, lens, n, lo, hi, ones, M, block)
        out[lo:hi] = np.einsum("ij,ij->i", block @ C, block)
