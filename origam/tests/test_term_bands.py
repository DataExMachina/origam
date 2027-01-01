"""The interval of a term does not come from a numerical load.

Two loads keep the normal equations regular: a ridge of 1.5e-8, and 1e-3 on
the coefficients of a term whose constraint is active. Some directions have
nothing else to hold them: the level of a constrained spline against the
intercept, the straight line that s(0) and te(0, 1) can both draw. Read as a
prior, the load gave them a variance of 1 / load, and the intervals of
`partial_dependence` were a hundred to several thousand times too wide.
"""

import numpy as np
import pytest
from scipy import stats

from origam import LinearGAM, LogisticGAM, PoissonGAM, s, te


def _data(family, n=1000):
    rng = np.random.default_rng(0)
    X = rng.uniform(size=(n, 2))
    eta = 2 * np.sqrt(X[:, 0]) + np.sin(5 * X[:, 1])
    if family is LinearGAM:
        return X, eta + rng.normal(scale=0.3, size=n)
    if family is PoissonGAM:
        return X, rng.poisson(np.exp(eta))
    return X, (rng.uniform(size=n) < 1 / (1 + np.exp(-eta))).astype(float)


def _width(gam, term=0):
    """Median width of the 95% interval of one term."""
    grid = gam.generate_X_grid(term=term, n=50)
    _, band = gam.partial_dependence(term=term, X=grid, width=0.95)
    return np.median(np.diff(band))


def _posterior_se(gam, X):
    """Of the prediction: x'(X'X + P + C + S)^-1 x scale^2, from scratch."""
    B = gam.lpmatrix(X).toarray()
    A = B.T @ B + (gam._P() + gam._C()).toarray()
    A += np.diag(gam._ridge()) * np.sqrt(np.finfo(float).eps)
    variance = np.einsum("ij,ji->i", B, np.linalg.solve(A, B.T))
    return np.sqrt(variance) * gam.statistics_["scale"]


@pytest.mark.parametrize("constraint", ["monotonic_inc", "concave"])
@pytest.mark.parametrize("family", [LinearGAM, PoissonGAM, LogisticGAM])
def test_a_constraint_does_not_widen_the_interval(family, constraint):
    """The data already rise and bend that way: the constraint adds little."""
    X, y = _data(family)
    free = family(s(0) + s(1)).fit(X, y)
    held = family(s(0, constraints=constraint) + s(1)).fit(X, y)
    assert 0.3 < _width(held) / _width(free) < 2


def test_the_load_of_a_constraint_does_not_matter():
    """It is there for the solver: a hundred times less moves nothing."""
    X, y = _data(LinearGAM)
    widths = []
    for load in (1e-3, 1e-5):
        gam = LinearGAM(s(0, constraints="monotonic_inc") + s(1))
        gam._constraint_l2 = load
        widths.append(_width(gam.fit(X, y)))
    assert widths[1] == pytest.approx(widths[0], rel=1e-2)


@pytest.mark.parametrize("term", [0, 1])
def test_nested_terms_keep_usable_intervals(term):
    """The data cannot split a main effect between s(0) and te(0, 1). The
    interval says so: wider than without te(), but on the scale of the curve."""
    X, y = _data(LinearGAM)
    alone = _width(LinearGAM(s(0) + s(1)).fit(X, y))
    assert _width(LinearGAM(s(0) + te(0, 1)).fit(X, y), term) < 10 * alone


@pytest.mark.parametrize(
    "terms",
    [s(0, constraints="monotonic_inc") + s(1), s(0) + te(0, 1), s(0) + s(1)],
    ids=["constrained", "nested", "plain"],
)
def test_the_interval_of_the_prediction_is_the_posterior(terms):
    """What the loads hold cancels out in a prediction: nothing is lost."""
    X, y = _data(LinearGAM)
    gam = LinearGAM(terms, tol=1e-10).fit(X, y)
    width = np.diff(gam.confidence_intervals(X, width=0.95))[:, 0]
    q = stats.t.ppf(0.975, df=len(y) - gam.statistics_["edof"])
    np.testing.assert_allclose(width, 2 * q * _posterior_se(gam, X), rtol=1e-5)


def test_a_gap_in_the_data_still_widens_the_interval():
    """Inside a gap the penalty alone holds the curve. That is a belief: the
    interval widens there, as in mgcv."""
    X, y = _data(LinearGAM)
    gap = (X[:, 0] > 0.35) & (X[:, 0] < 0.65)
    gam = LinearGAM(s(0) + s(1)).fit(X[~gap], y[~gap])
    grid = np.array([[0.2, 0.5], [0.5, 0.5]])
    beside, inside = np.diff(gam.confidence_intervals(grid))[:, 0]
    assert inside > 5 * beside
