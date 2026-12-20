"""Sparse X input tests (#279).

The library must accept scipy.sparse input matrices for X: the user's
X is never densified n×m (that is the point of #279) — feature columns
are densified on the fly (O(n) each) to feed the existing basis
evaluation, and the sparse model-matrix assembly is unchanged.
"""

import tracemalloc

import numpy as np
import pytest
import scipy.sparse as sp

from origam import LinearGAM, s, f, te
from origam.utils import check_X


def _fixture(n=400, seed=0):
    rng = np.random.default_rng(seed)
    X = np.column_stack(
        [
            rng.uniform(0, 1, n),
            rng.uniform(0, 1, n),
            rng.integers(0, 3, n).astype(float),
        ]
    )
    y = (
        np.sin(2 * np.pi * X[:, 0])
        + X[:, 1]
        + 0.5 * X[:, 2]
        + rng.normal(0, 0.1, n)
    )
    return X, y


def _all_sparsities(X, y):
    gam = LinearGAM(s(0) + s(1) + f(2)).fit(X, y)
    out = {"dense": gam}
    for name, sx in [
        ("csr", sp.csr_matrix(X)),
        ("csc", sp.csc_matrix(X)),
        ("coo", sp.coo_matrix(X)),
    ]:
        out[name] = LinearGAM(s(0) + s(1) + f(2)).fit(sx, y)
    return out


def test_sparse_X_fit_matches_dense():
    X, y = _fixture()
    fits = _all_sparsities(X, y)
    ref = fits["dense"]
    for name in ("csr", "csc", "coo"):
        # same floats in, same basis evaluation out: bit-identical fit
        assert np.array_equal(fits[name].coef_, ref.coef_), name
        assert np.array_equal(
            fits[name].statistics_["edof_per_coef"],
            ref.statistics_["edof_per_coef"],
        ), name


@pytest.mark.parametrize("dtype", [np.float64, np.int64, np.float32])
def test_sparse_X_fit_matches_dense_per_dtype(dtype):
    """The bit-identical dense/sparse equivalence holds for int64 and
    float32 inputs too (measured: all three dtypes bit-identical;
    float32 X stays float32 through check_array and the basis)."""
    X, y = _fixture()
    if dtype == np.int64:
        X = X.astype(np.int64)
        y = y.astype(np.int64)
    else:
        X = X.astype(dtype)
        y = y.astype(dtype)
    dense = LinearGAM(s(0) + s(1) + f(2)).fit(X, y)
    sparse = LinearGAM(s(0) + s(1) + f(2)).fit(sp.csr_matrix(X), y)
    assert np.array_equal(dense.coef_, sparse.coef_)


def test_sparse_X_predict_matches_dense():
    X, y = _fixture()
    fits = _all_sparsities(X, y)
    ref = fits["dense"].predict(X)
    for name in ("csr", "csc", "coo"):
        assert np.array_equal(fits[name].predict(X), ref), name
    # sparse predict matrices on a dense-fitted model, one per format
    for name, sx in [
        ("csr", sp.csr_matrix(X)),
        ("csc", sp.csc_matrix(X)),
        ("coo", sp.coo_matrix(X)),
    ]:
        assert np.array_equal(fits["dense"].predict(sx), ref), name


def test_sparse_X_tensor_term_matches_dense():
    X, y = _fixture()
    dense = LinearGAM(te(0, 1) + f(2)).fit(X, y)
    for sx in (sp.csr_matrix(X), sp.csc_matrix(X)):
        sparse = LinearGAM(te(0, 1) + f(2)).fit(sx, y)
        assert np.array_equal(sparse.coef_, dense.coef_)


def test_sparse_X_rejects_nonfinite():
    X, y = _fixture()
    sx = sp.csr_matrix(X)
    sx[0, 0] = np.nan
    with pytest.raises(ValueError, match="must not contain Inf nor NaN"):
        LinearGAM(s(0) + s(1) + f(2)).fit(sx, y)


def test_sparse_X_categorical_domain_error():
    """The categorical domain check must work on sparse X: fit in-domain,
    then feed out-of-domain values at predict time (where the check
    compares against the training knots)."""
    X, y = _fixture()
    gam = LinearGAM(s(0) + s(1) + f(2)).fit(X, y)
    X_bad = X.copy()
    X_bad[:, 2] = 7.0  # outside the training domain [-0.5, 2.5]
    sx = sp.csc_matrix(X_bad)
    with pytest.raises(ValueError, match="out of domain"):
        gam.predict(sx)


def test_sparse_X_1d_expanded():
    """A true 1-d sparse input (csr_array has ndim == 1) is expanded
    to 2d like a 1-d dense vector."""
    X, y = _fixture()
    x1d = sp.csr_array(X[:, 0])  # ndim == 1 (scipy >= 1.14)
    assert x1d.ndim == 1
    gam_dense = LinearGAM(s(0)).fit(X[:, [0]], y)
    gam = LinearGAM(s(0)).fit(x1d, y)
    assert np.array_equal(gam.coef_, gam_dense.coef_)


def test_check_X_keeps_sparse_input_unexpanded():
    """check_X must return the sparse matrix as csc without densifying
    it n×m (the #279 memory point)."""
    n, m = 20_000, 50
    sx = sp.random(n, m, density=0.02, format="csr", random_state=1)
    tracemalloc.start()
    out = check_X(sx, n_feats=m)
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    assert sp.issparse(out)
    assert out.shape == (n, m)
    # dense would be n*m*8 = 8 MB; csc conversion is nnz-scale
    assert peak < 1_000_000


def test_sparse_X_with_exposure_predict():
    """PoissonGAM.predict with sparse X and explicit exposure: the
    length check must not choke on the sparse matrix (review round 1:
    check_lengths used len())."""
    from origam import PoissonGAM

    rng = np.random.default_rng(3)
    X = rng.uniform(0, 1, (300, 2))
    exposure = rng.uniform(0.5, 2.0, 300)
    y = rng.poisson(exposure * np.exp(0.5 + X[:, 0])).astype(float)
    gam = PoissonGAM(s(0) + s(1)).fit(X, y, exposure=exposure)
    sx = sp.csc_matrix(X)
    assert np.allclose(
        gam.predict(sx, exposure=exposure), gam.predict(X, exposure=exposure)
    )
