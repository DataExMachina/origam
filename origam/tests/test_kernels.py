"""The NumPy kernels and their C twins: same contract, same numbers."""

import os

import numpy as np
import pytest
from scipy.interpolate import BSpline

from origam import _kernels_py

TWINS = [_kernels_py]
try:
    from origam import _kernels
except ImportError:
    pass
else:
    TWINS.append(_kernels)
both = pytest.mark.parametrize("kernels", TWINS, ids=lambda k: k.__name__)


def runs(rng, n, lengths, widths):
    """Random runs: one block of columns per run."""
    offsets = np.r_[0, np.cumsum(widths)]
    start = np.stack(
        [rng.integers(o, o + w - k + 1, n) for o, w, k in zip(offsets, widths, lengths)]
    ).astype(np.int32)
    val = rng.normal(size=n * sum(lengths))
    return start, val, np.array(lengths, dtype=np.int32), int(offsets[-1])


def dense(start, val, lengths, M):
    n = start.shape[1]
    B, offset = np.zeros((n, M)), 0
    for p, k in enumerate(lengths):
        for i in range(n):
            j = start[p, i]
            B[i, j : j + k] += val[offset + i * k : offset + (i + 1) * k]
        offset += n * k
    return B


@both
@pytest.mark.parametrize("order", [1, 2, 3, 4, 5])
def test_basis_matches_scipy(kernels, order):
    rng = np.random.default_rng(order)
    cells, n = 7, 500
    x = np.r_[0.0, 1.0, np.arange(1, cells) / cells, rng.uniform(0, 1, n)]
    start = np.empty(len(x), dtype=np.int32)
    val = np.empty(len(x) * (order + 1))
    kernels.basis(x, 0.0, 1.0, cells, order, 0, 0, start, val)
    knots = np.arange(-order, cells + order + 1) / cells
    expected = BSpline.design_matrix(x, knots, order).toarray()
    got = dense(start[None], val, [order + 1], cells + order)
    np.testing.assert_allclose(got, expected, atol=1e-14)


@both
@pytest.mark.parametrize("order", [1, 3])
def test_basis_extrapolates_linearly(kernels, order):
    """Past the edge knots the basis continues along its tangent."""
    cells = 5

    def value(x):
        start = np.empty(len(x), dtype=np.int32)
        val = np.empty(len(x) * (order + 1))
        kernels.basis(x, 0.0, 1.0, cells, order, 0, 0, start, val)
        return dense(start[None], val, [order + 1], cells + order)

    for edge, side in ((0.0, -1.0), (1.0, 1.0)):
        x = np.array([edge, edge - side * 1e-7, edge + side * 0.5])
        at, inside, far = value(x)
        slope = (at - inside) / 1e-7
        assert np.abs(slope).max() > 1
        np.testing.assert_allclose(far, at + 0.5 * slope, atol=1e-4)


@both
@pytest.mark.parametrize("cells", [10, 49, 98, 103])
def test_order_zero_bins_start_at_the_knots(kernels, cells):
    """floor(x * cells) puts some knots, like 1 / 49, in the bin before."""
    x = np.arange(cells) * (1.0 / cells)
    start, val = np.empty(cells, dtype=np.int32), np.empty(cells)
    kernels.basis(x, 0.0, 1.0, cells, 0, 0, 0, start, val)
    assert np.array_equal(start, np.arange(cells))
    assert (val == 1.0).all()


@both
def test_basis_is_defined_everywhere(kernels):
    """NaN and huge inputs never leave the columns of the term."""
    x = np.array([np.nan, np.inf, -np.inf, 1e300, -1e300, 0.5])
    for order in (0, 3):
        for periodic in (0, 1):
            start = np.empty(len(x), dtype=np.int32)
            val = np.empty(len(x) * (order + 1))
            with np.errstate(all="ignore"):
                kernels.basis(x, 0.0, 1.0, 6, order, periodic, 2, start, val)
            assert start.min() >= 2
            assert start.max() <= 2 + 5
            # the values are part of the twin contract too: pinning them here
            # is what tells the C author what degenerate rows must produce
            row = lambda i: val[i * (order + 1) : (i + 1) * (order + 1)]
            if order == 0:
                assert np.isfinite(val).all()
                assert row(0)[0] == 0.0 and row(5)[0] == 1.0
            else:
                assert np.isnan(row(0)).all()
                if periodic:
                    assert np.isnan(row(1)).all() and np.isnan(row(2)).all()
                else:
                    assert (~np.isfinite(row(1))).any() or np.abs(row(1)).max() > 1e300
                    assert (~np.isfinite(row(2))).any() or np.abs(row(2)).max() > 1e300
                assert np.isfinite(row(5)).all()


@both
@pytest.mark.parametrize("lengths", [(4, 4, 1), (4, 1, 3, 6), (1, 1)])
def test_products_match_dense_algebra(kernels, lengths):
    rng = np.random.default_rng(0)
    n, a, b = 700, 13, 655  # a..b crosses the internal blocks
    start, val, lens, M = runs(rng, n, lengths, [k + 5 for k in lengths])
    B, args = dense(start, val, lens, M), (start, val, lens, n, a, b)
    w, z, beta = rng.uniform(0, 2, n), rng.normal(size=n), rng.normal(size=M)

    N, r = np.zeros((M, M)), np.zeros(M)
    kernels.gram(*args, w, z, N, r)
    expected = B[a:b].T @ (w[a:b, None] * B[a:b])
    np.testing.assert_allclose(np.triu(N), np.triu(expected), atol=1e-10)
    np.testing.assert_allclose(r, B[a:b].T @ z[a:b], atol=1e-10)

    out = np.full(n, 7.0)
    kernels.matvec(*args, beta, out)
    np.testing.assert_allclose(out[a:b], B[a:b] @ beta, atol=1e-12)
    assert (out[:a] == 7.0).all()
    assert (out[b:] == 7.0).all()

    r = np.zeros(M)
    kernels.rmatvec(*args, z, r)
    np.testing.assert_allclose(r, B[a:b].T @ z[a:b], atol=1e-10)

    C = rng.normal(size=(M, M))
    C = C @ C.T
    kernels.quadform(*args, C, M, out)
    np.testing.assert_allclose(out[a:b], np.sum(B[a:b] @ C * B[a:b], axis=1))

    D = np.full((b - a, M), 7.0)
    kernels.scatter(*args, w, M, D)
    np.testing.assert_allclose(D, w[a:b, None] * B[a:b])


@both
def test_gram_takes_the_sparse_path_for_very_sparse_rows(kernels):
    """60 K^2 < M^2/2: a large factor's rows are so sparse that the CSR
    product beats the dense blocks - exercised here, never by the fitted
    shapes of the other tests."""
    rng = np.random.default_rng(0)
    n = 700
    start, val, lens, M = runs(rng, n, (2, 1), (300, 300))
    B = dense(start, val, lens, M)
    w, z = rng.uniform(0, 2, n), rng.normal(size=n)
    N, r = np.zeros((M, M)), np.zeros(M)
    kernels.gram(start, val, lens, n, 0, n, w, z, N, r)
    np.testing.assert_allclose(np.triu(N), np.triu(B.T @ (w[:, None] * B)), atol=1e-10)
    np.testing.assert_allclose(r, B.T @ z, atol=1e-10)


@pytest.mark.skipif(len(TWINS) == 1, reason="no compiled kernels")
def test_bad_buffers_raise_instead_of_crashing():
    kernels = TWINS[1]
    rng = np.random.default_rng(0)
    n = 50
    start, val, lens, M = runs(rng, n, (4, 1), (8, 3))
    out, beta = np.empty(n), np.zeros(M)
    with pytest.raises(TypeError, match="float64"):
        kernels.matvec(start, val.astype("f"), lens, n, 0, n, beta, out)
    with pytest.raises(TypeError, match="int32"):
        kernels.matvec(start.astype(np.int64), val, lens, n, 0, n, beta, out)
    with pytest.raises((BufferError, ValueError), match="contiguous"):
        kernels.matvec(start, val, lens, n, 0, n, beta, np.empty(2 * n)[::2])
    with pytest.raises(ValueError, match="inconsistent"):
        kernels.matvec(start, val[:-1], lens, n, 0, n, beta, out)
    with pytest.raises(ValueError, match="inconsistent"):
        kernels.matvec(start, val, lens, n, 0, n + 1, beta, out)
    with pytest.raises(ValueError, match="wrong size"):
        kernels.gram(start, val, lens, n, 0, n, out, out, np.zeros((M, M - 1)), beta)
    with pytest.raises(ValueError, match="unsupported"):
        kernels.basis(out, 0.0, 1.0, 5, 16, 0, 0, start[0], val)
    with pytest.raises(ValueError, match="wrong size"):
        # M = 2**32: M*M overflowed ptrdiff_t, the size check passed with an
        # empty C buffer and the kernel read wild memory (CWE-190, review)
        kernels.quadform(start, val, lens, 50, 0, 50, np.empty(0), 2**32, out)


def test_compiled_kernels_are_there_when_expected():
    """A failed build is silent (optional=True): CI sets this variable."""
    if os.environ.get("ORIGAM_REQUIRE_NATIVE"):
        assert len(TWINS) == 2


@both
def test_a_non_contiguous_output_buffer_is_rejected(kernels):
    """The C twin rejects it through the buffer protocol; the NumPy twin must
    raise too - a reshape copy would turn scatter into silent zeros."""
    rng = np.random.default_rng(0)
    start, val, lens, M = runs(rng, 50, (4, 1), (8, 3))
    strided = np.zeros((50, 2 * M))[:, ::2]
    with pytest.raises((BufferError, ValueError), match="contiguous"):
        kernels.scatter(start, val, lens, 50, 0, 50, np.ones(50), M, strided)
