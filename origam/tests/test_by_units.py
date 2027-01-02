"""``by=`` multiplies a smooth, and its unit must not change the fit.

The penalty, the constraints and the ridge act on the coefficients, which are
in the inverse unit of the ``by`` variable: the same variable divided by 100
flattened the curve, and multiplied by 1,000 it broke a monotonic constraint.
"""

import numpy as np
import pytest

from origam import LinearGAM, LogisticGAM, l, s, te

N = 1000
TERMS = {
    "spline": lambda: s(0, by=2) + s(1),
    "constrained spline": lambda: s(0, by=2, constraints="monotonic_dec") + s(1),
    "tensor": lambda: te(0, 1, by=2, n_splines=5),
    "linear marginal": lambda: te(s(0, n_splines=8), l(2)) + s(1),
}


def _data():
    rng = np.random.default_rng(0)
    X = np.column_stack([rng.uniform(size=(N, 2)), rng.uniform(0.5, 1.5, N)])
    eta = np.sin(6 * X[:, 0]) * X[:, 2] + X[:, 1]
    return X, eta, rng


@pytest.mark.parametrize("unit", [1e-6, 1e3, 1e9])
@pytest.mark.parametrize("family", [LinearGAM, LogisticGAM])
@pytest.mark.parametrize("terms", TERMS.values(), ids=TERMS)
def test_the_unit_of_by_changes_nothing(terms, family, unit):
    X, eta, rng = _data()
    if family is LogisticGAM:
        y = (rng.uniform(size=N) < 1 / (1 + np.exp(-eta))).astype(int)
    else:
        y = eta + rng.normal(scale=0.3, size=N)

    def fit(X):
        # tol: the stopping rule still looks at the raw coefficients
        gam = family(terms(), tol=1e-6).fit(X, y)
        return gam.statistics_["edof"], gam.predict_mu(X), gam.confidence_intervals(X)

    edof, mu, ci = fit(X)
    scaled_edof, scaled_mu, scaled_ci = fit(X * [1, 1, unit])
    np.testing.assert_allclose(scaled_mu, mu, atol=1e-5)
    np.testing.assert_allclose(scaled_ci, ci, atol=1e-5)
    np.testing.assert_allclose(scaled_edof, edof, rtol=1e-5)


def test_lam_means_the_same_as_without_by():
    """Times a constant, a smooth is the same smooth."""
    X, eta, rng = _data()
    y = eta + rng.normal(scale=0.3, size=N)
    X[:, 2] = 7.0
    plain, by = LinearGAM(s(0)).fit(X, y), LinearGAM(s(0, by=2)).fit(X, y)
    np.testing.assert_allclose(by.predict(X), plain.predict(X), atol=1e-5)
    np.testing.assert_allclose(
        by.statistics_["edof"], plain.statistics_["edof"], rtol=1e-5
    )


def test_what_a_unit_of_by_is():
    """1 for an indicator, however rare: its rows are as smooth as in s(x). Far
    from zero, no more than 100 variances: beyond, an interaction is flat."""
    rng = np.random.default_rng(0)
    rare = (rng.uniform(size=N) < 0.01).astype(float)
    price = rng.normal(100, 3, N)
    for by, squared_unit in [
        (rare, 1.0),
        (100 * rare, 1e4),
        (np.zeros(N), 1.0),
        (np.full(N, 7.0), 49.0),
        (price, 100 * price.var()),
    ]:
        term = s(0, by=1)
        term.compile(np.column_stack([rng.uniform(size=N), by]))
        assert term.variance_ == pytest.approx(squared_unit)
