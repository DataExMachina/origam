"""The structured design X = B T against the sparse model matrix it replaces."""

import tracemalloc

import numpy as np
import pytest

from origam import LinearGAM, f, l, s, te, ti
from origam._design import Design, sum_to_zero

MODELS = {
    "splines": s(0) + s(1, n_splines=7),
    "orders": s(0, spline_order=0, n_splines=6)
    + s(1, spline_order=1)
    + s(2, spline_order=4),
    "periodic": s(0, basis="cp") + s(1, basis="cp", n_splines=5),
    "linear and factor": l(0) + f(3) + s(1),
    "by numeric": s(0, by=1) + s(2),
    "by factor": s(0, by=3, by_dtype="factor") + l(1),
    "tensor": te(0, 1, n_splines=6) + s(2),
    "tensor of three": te(0, 1, 2, n_splines=[5, 4, 6]),
    "tensor periodic": te(s(0, basis="cp", n_splines=6), l(1)),
    "tensor by": te(0, 1, by=2, n_splines=5),
    "interaction": s(0) + s(1) + ti(0, 1, n_splines=6),
    "constraints": s(0, constraints="monotonic_inc") + s(1, constraints="convex"),
}
models = pytest.mark.parametrize("terms", MODELS.values(), ids=MODELS)


def data(n=900):
    rng = np.random.default_rng(0)
    X = rng.uniform(0, 1, (n, 4))
    X[:, 3] = rng.integers(0, 5, n)
    return rng, X, np.sin(6 * X[:, 0]) + X[:, 1] + rng.normal(0, 0.1, n)


@models
def test_design_matches_the_model_matrix(terms):
    rng, X, y = data()
    gam = LinearGAM(terms).fit(X, y)
    X[:, :3] = rng.uniform(-0.2, 1.3, (len(X), 3))  # extrapolation included
    mm = gam._modelmat(X).toarray()
    design = Design(gam.terms, X, rows=200)
    m = mm.shape[1]
    beta, cov = rng.normal(size=m), np.eye(m) + 0.1
    assert design.shape == mm.shape
    np.testing.assert_allclose(design.dot(beta), mm @ beta, atol=1e-10)
    expected = np.sum(mm @ cov * mm, axis=1)
    np.testing.assert_allclose(design.quadform(cov), expected, rtol=1e-10)


@models
def test_one_term_at_a_time(terms):
    """Partial dependence: one term, even a single level of a factor."""
    _, X, y = data()
    gam = LinearGAM(terms).fit(X, y)
    for i, term in enumerate(gam.terms):
        if not term.isintercept:
            own = gam.coef_[gam.terms.get_coef_indices(i)]
            np.testing.assert_allclose(
                gam.partial_dependence(i, X=X),
                gam._modelmat(X, term=i) @ own,
                atol=1e-10,
            )


def test_factor_codes_may_start_anywhere():
    """Codes are contiguous, not small: the days of a month are 20240101, ..."""
    _, X, y = data()
    terms = s(0, by=3, by_dtype="factor", n_splines=6) + l(1)
    low = LinearGAM(terms).fit(X, y).predict(X)
    X[:, 3] += 20240101
    gam = LinearGAM(terms).fit(X, y)
    tracemalloc.start()
    high = gam.predict(X)
    peak = tracemalloc.get_traced_memory()[1]
    tracemalloc.stop()
    np.testing.assert_allclose(high, low, rtol=1e-9)
    assert peak < 5e6  # a table indexed by the code itself takes 160 MB


def test_intervals_do_not_build_a_dense_design():
    """The dense n x m product took 8 n m bytes (300 MB for 1e5 x 153)."""
    rng = np.random.default_rng(0)
    X = rng.uniform(0, 1, (50_000, 4))
    gam = LinearGAM(s(0) + s(1) + s(2) + s(3)).fit(X[:2000], X[:2000, 0])
    tracemalloc.start()
    gam.confidence_intervals(X)
    peak = tracemalloc.get_traced_memory()[1]
    tracemalloc.stop()
    assert peak < 8 * len(X) * len(gam.coef_) / 2


def test_rows_outside_of_the_basis_never_reach_the_kernels(monkeypatch):
    """The C kernels do not check columns: a faulty term must raise here."""
    _, X, y = data()
    gam = LinearGAM(l(0) + s(1)).fit(X, y)
    beyond = np.full(len(X), 1000, dtype=np.int32)
    monkeypatch.setattr(
        type(gam.terms[0]), "_runs", lambda self, X: ([beyond], [X[:, :1]])
    )
    with pytest.raises(IndexError):
        gam.predict(X)


def test_high_orders_use_the_numpy_kernels():
    """Spline orders beyond the C kernels must still work."""
    X = np.random.default_rng(0).uniform(0, 1, (300, 1))
    gam = LinearGAM(s(0, spline_order=17, n_splines=25)).fit(X, X[:, 0] ** 2)
    np.testing.assert_allclose(gam.predict(X), X[:, 0] ** 2, atol=0.05)


def test_sum_to_zero_is_compact():
    """int32 indices (int64 would spread to the model matrix) and no
    explicit zeros (they make Z'PZ dense)."""
    c = np.array([1.0, 0.0, 3.0, 0.0, 2.0])
    Z = sum_to_zero(c)
    assert Z.indices.dtype == np.int32
    assert Z.indptr.dtype == np.int32
    assert Z.nnz == 4 + 2
    np.testing.assert_allclose(c @ Z.toarray(), 0.0, atol=1e-15)


def test_sum_to_zero_pivot_ignores_rounding():
    """Symmetric data tie several columns: the choice of the pivot, hence the
    meaning of every coefficient, must not hang on the last bit."""
    c = np.array([1.0, 2.0, 2.0, 1.0])
    noisy = c * (1 + np.array([0, 0, 4, 0]) * np.finfo(float).eps)
    assert np.array_equal(
        sum_to_zero(c).toarray() != 0, sum_to_zero(noisy).toarray() != 0
    )
