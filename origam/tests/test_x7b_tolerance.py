"""X7b track tests: tolerance intervals for LinearGAM (#139).

Contract (X7 brief, X7b section): LinearGAM.tolerance_intervals(X,
proportion, confidence) returns mu_hat(x) +- k * sigma_hat with k the
exact normal-theory tolerance factor

    k = z_{(1 + proportion) / 2} * sqrt(nu / chi2_{1 - confidence, nu})

with nu = n - edof residual degrees of freedom: across repeated fits,
the interval contains at least `proportion` of the observation
distribution with `confidence` probability. The smooth's own
estimation error is not inflated into k (documented scope).
"""

import numpy as np
import pytest
from scipy import stats as st

from origam import LinearGAM, PoissonGAM, s


def _gauss_fixture(n=200, seed=13, sigma=0.5):
    rng = np.random.default_rng(seed)
    x = rng.uniform(0, 1, n)
    mu = np.sin(2 * np.pi * x)
    y = mu + rng.normal(0, sigma, n)
    return np.column_stack([x]), y, sigma


def test_tolerance_intervals_factor_exact():
    """RED-1: the band is mu_hat +- k * sigma_hat with k the exact
    chi-square tolerance factor; the width is constant."""
    X, y, sigma = _gauss_fixture()
    gam = LinearGAM(s(0, n_splines=10, lam=1.0)).fit(X, y)
    iv = gam.tolerance_intervals(X, proportion=0.9, confidence=0.95)
    assert iv.shape == (len(y), 2)
    assert np.all(np.isfinite(iv))
    assert np.all(iv[:, 0] <= iv[:, 1])
    nu = len(y) - gam.statistics_["edof"]
    k_expected = st.norm.ppf(0.95) * np.sqrt(nu / st.chi2.ppf(0.05, nu))
    widths = iv[:, 1] - iv[:, 0]
    assert np.allclose(widths, 2 * k_expected * sigma, rtol=0.15)


def test_tolerance_intervals_monotone():
    """RED-2: higher confidence or higher content widens the band."""
    X, y, _ = _gauss_fixture()
    gam = LinearGAM(s(0, n_splines=10, lam=1.0)).fit(X, y)
    w90 = (
        gam.tolerance_intervals(X, proportion=0.9, confidence=0.9)[:, 1]
        - gam.tolerance_intervals(X, proportion=0.9, confidence=0.9)[:, 0]
    )
    w99 = (
        gam.tolerance_intervals(X, proportion=0.9, confidence=0.99)[:, 1]
        - gam.tolerance_intervals(X, proportion=0.9, confidence=0.99)[:, 0]
    )
    wp95 = (
        gam.tolerance_intervals(X, proportion=0.95, confidence=0.95)[:, 1]
        - gam.tolerance_intervals(X, proportion=0.95, confidence=0.95)[:, 0]
    )
    assert np.all(w99 > w90)
    assert np.all(wp95 > w90)


def test_tolerance_intervals_coverage_of_coverage():
    """RED-3 (Monte Carlo over replications): across repeated fits, the
    fraction of replications whose interval truly covers at least
    `proportion` of the observation distribution is ~`confidence`."""
    proportion, confidence = 0.9, 0.95
    reps = 200
    grid = np.linspace(0, 1, 50)[:, None]
    covered = 0
    for r in range(reps):
        X, y, sigma = _gauss_fixture(n=200, seed=100 + r)
        gam = LinearGAM(s(0, n_splines=10, lam=1.0)).fit(X, y)
        iv = gam.tolerance_intervals(
            grid, proportion=proportion, confidence=confidence
        )
        mu_grid = np.sin(2 * np.pi * grid[:, 0])
        true_cov = st.norm.cdf(
            (iv[:, 1] - mu_grid) / sigma
        ) - st.norm.cdf((iv[:, 0] - mu_grid) / sigma)
        # the band's semantics: AVERAGE coverage across the covariate
        # distribution (the chi-square factor does not inflate for the
        # smooth's own estimation error, whose boundary effects average
        # out; a simultaneous min-over-x band would need a larger k)
        covered += bool(np.mean(true_cov) >= proportion)
    frac = covered / reps
    # confidence = 0.95 nominal; MC SE ~ 0.015 at 200 reps plus the
    # mu_hat estimation effect
    assert frac >= 0.88, frac


def test_tolerance_intervals_scope():
    """RED-4: Gaussian-only semantics - LinearGAM has the method,
    non-Gaussian families do not; unfitted raises."""
    assert hasattr(LinearGAM, "tolerance_intervals")
    assert not hasattr(PoissonGAM, "tolerance_intervals")
    X, y, _ = _gauss_fixture(n=50)
    gam = LinearGAM(s(0, n_splines=8, lam=1.0))
    with pytest.raises(AttributeError):
        gam.tolerance_intervals(X)
    gam_fitted = LinearGAM(s(0, n_splines=8, lam=1.0)).fit(X, y)
    with pytest.raises(ValueError):
        gam_fitted.tolerance_intervals(X, proportion=1.0)
    with pytest.raises(ValueError):
        gam_fitted.tolerance_intervals(X, confidence=0.0)
