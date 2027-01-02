"""A linear feature may come in any unit: bytes, euros, a rate, a timestamp.

The solver zeroes the directions it takes for singular. It used to judge them
on the raw columns: next to a feature in bytes, the intercept looked singular
and was dropped without a word (an R2 of -15 instead of 0.79 below).
"""

import warnings

import numpy as np
import pytest
from scipy import stats

from origam import GammaGAM, LinearGAM, LogisticGAM, PoissonGAM, f, l, s

N = 1500


def respond(family, rng, eta):
    if family is LogisticGAM:
        return (rng.uniform(size=N) < 1 / (1 + np.exp(3 - 2 * eta))).astype(int)
    if family is PoissonGAM:
        return rng.poisson(np.exp(eta / 1.5))
    if family is GammaGAM:
        return np.exp(eta / 2) * rng.gamma(5, 0.2, N)
    return eta + rng.normal(scale=0.3, size=N)


@pytest.mark.parametrize("unit", [1e-9, 1e-3, 1e9, 1e18])
@pytest.mark.parametrize("family", [LinearGAM, LogisticGAM, PoissonGAM, GammaGAM])
def test_the_unit_of_a_linear_feature_changes_nothing(family, unit):
    rng = np.random.default_rng(4)
    x, u, k = rng.uniform(1, 3, N), rng.uniform(size=N), rng.integers(0, 3, N)
    y = respond(family, rng, 0.6 * x + np.sin(6 * u) + 0.2 * k)

    def fit(x):
        terms = l(0) + s(1, n_splines=8) + f(2)
        X = np.column_stack([x, u, k])
        # tol: the stopping rule still looks at the raw coefficients
        gam = family(terms, tol=1e-8).fit(X, y)
        return gam, gam.predict_mu(X), gam.confidence_intervals(X)

    gam, mu, ci = fit(x)
    scaled, scaled_mu, scaled_ci = fit(x * unit)
    np.testing.assert_allclose(scaled_mu, mu, rtol=1e-5)
    np.testing.assert_allclose(scaled_ci, ci, rtol=1e-5)
    np.testing.assert_allclose(
        scaled.statistics_["edof"], gam.statistics_["edof"], rtol=1e-6
    )
    np.testing.assert_allclose(
        scaled.statistics_["p_values"], gam.statistics_["p_values"], atol=1e-6
    )
    if family is LinearGAM:
        np.testing.assert_allclose(
            scaled.statistics_["REML"], gam.statistics_["REML"], rtol=1e-6
        )


@pytest.mark.parametrize("lam", [0, 0.6, 150])
@pytest.mark.parametrize(
    "low, width",
    [
        (0, 1e9),
        (1e8, 1e8),
        (1.7e9, 3.15e7),
        (1.7e18, 3.15e16),
        (1.7e9, 86400),
        (0, 0.01),
        (0, 1e-6),
        (46.2, 1e-3),
    ],
    ids=[
        "bytes",
        "revenue",
        "unix seconds",
        "unix nanoseconds",
        "a day of unix seconds",
        "a rate",
        "a millionth",
        "a latitude",
    ],
)
def test_linear_term_is_the_least_squares_line(low, width, lam):
    """lam is a ridge on the slope per standard deviation: whatever the unit
    and the origin, it shrinks the slope of least squares by N / (N + lam)."""
    rng = np.random.default_rng(1)
    z = rng.uniform(size=N)
    y = 5 + 2 * z + rng.normal(scale=0.3, size=N)
    line = np.polynomial.Polynomial.fit(z, y, 1)(z)
    expected = y.mean() + N / (N + lam) * (line - y.mean())
    X = (low + width * z)[:, None]
    gam = LinearGAM(l(0, lam=lam)).fit(X, y)
    np.testing.assert_allclose(gam.predict(X), expected, atol=1e-4)


@pytest.mark.parametrize(
    "low, width", [(0, 1), (0, 1e-6), (2000, 19), (1.7e9, 86400), (1.7e9, 21600)]
)
def test_p_value_of_a_slope_is_the_exact_t_test(low, width):
    """Next to the intercept, 1e-11 of six hours of unix seconds is left. An
    exact confound leaves less than 1e-14: the slope is still testable."""
    rng = np.random.default_rng(1)
    z = rng.uniform(size=N)
    y = 0.2 * z + rng.normal(size=N)
    gam = LinearGAM(l(0, lam=0)).fit((low + width * z)[:, None], y)
    exact = stats.linregress(z, y).pvalue
    # double precision leaves two or three digits of the p-value on six hours
    np.testing.assert_allclose(gam.statistics_["p_values"][0], exact, rtol=0.02)


def test_a_feature_that_hardly_varies_warns():
    """Ten minutes of unix seconds: double precision cannot tell the slope
    from the intercept. A constant feature has no slope to lose."""
    rng = np.random.default_rng(1)
    z = rng.uniform(size=N)
    y = 2 * z + rng.normal(scale=0.3, size=N)
    with pytest.warns(UserWarning, match="Subtract the mean"):
        LinearGAM(l(0)).fit((1.7e9 + 600 * z)[:, None], y)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        LinearGAM(l(0) + s(1)).fit(np.column_stack([np.full(N, 1.7e9), z]), y)


def test_glm_starts_with_two_equal_timestamps():
    """created_at == updated_at: the starting point raised LinAlgError."""
    rng = np.random.default_rng(0)
    u, stamp = rng.uniform(size=N), 1.7e9 + rng.uniform(0, 3e7, N)
    y = respond(LogisticGAM, rng, 1.5 + np.sin(6 * u))
    X = np.column_stack([u, stamp, stamp])
    gam = LogisticGAM(s(0, by=1, n_splines=8) + s(0, by=2, n_splines=8)).fit(X, y)
    assert gam.score(X, y) > 0.7


@pytest.mark.parametrize("low, width", [(0, 1), (2000, 20), (2e4, 6e4)])
def test_sample_spreads_like_the_standard_error(low, width):
    """A jitter of 1.5e-8 on every variance gave a year draws 13 times too wide."""
    rng = np.random.default_rng(4)
    z, u = rng.uniform(size=N), rng.uniform(size=N)
    y = 2 * z + np.sin(6 * u) + rng.normal(scale=0.3, size=N)
    X = np.column_stack([low + width * z, u])
    gam = LinearGAM(l(0) + s(1, n_splines=8)).fit(X, y)
    draws = gam.sample(
        X,
        y,
        quantity="mu",
        sample_at_X=X[:40],
        n_draws=2000,
        n_bootstraps=1,
        random_state=0,
    )
    low_ci, high_ci = gam.confidence_intervals(X[:40], width=0.95).T
    ratio = draws.std(axis=0) / ((high_ci - low_ci) / (2 * 1.96))
    np.testing.assert_allclose(ratio, 1.0, atol=0.1)
