"""X9 track tests: the t distribution for robust GAMs (#137).

Contract (docs/2026-12-17-x9-tdist-design-brief.md): the location-scale
t with user-specified df, fitted by robust IRLS (Lange, Little & Taylor
1989): working weights w_i = (df + 1)/(df + d_i^2) with
d_i = (y_i - mu_i)/sigma, delivered through the optional
Distribution.irls_weights hook; the robust scale update
sigma^2 = sum w_i (y_i - mu_i)^2 / n alternating with the mean fit.
The motivating property: outliers are downweighted, so the t fit
tracks the uncontaminated truth where the Gaussian fit is pulled.
"""

import warnings

import numpy as np
from scipy import stats as st

from origam import TGAM, LinearGAM, TDist, s


def _contaminated_fixture(n=300, seed=9, n_outliers=15):
    rng = np.random.default_rng(seed)
    x = rng.uniform(0, 1, n)
    mu = np.sin(2 * np.pi * x)
    y = mu + rng.normal(0, 0.3, n)
    outliers = rng.choice(n, n_outliers, replace=False)
    y[outliers] += 10.0
    return np.column_stack([x]), y, mu, outliers


def test_tdist_units():
    """RED-1: log_pdf matches scipy's t logpdf, V == 1, and seeded
    draws carry the location-scale t moments."""
    dist = TDist(df=4.0)
    dist.scale = 2.0
    rng = np.random.default_rng(0)
    y = rng.normal(0, 3, 12)
    mu = np.linspace(-2, 2, 12)
    assert np.allclose(dist.log_pdf(y, mu), st.t.logpdf(y, df=4.0, loc=mu, scale=2.0))
    assert np.allclose(dist.V(mu), 1.0)

    draws = dist.sample(np.full(40000, 1.0))
    assert abs(draws.mean() - 1.0) < 0.1
    # the t(4) variance is df/(df-2) * scale^2 = 2 * 4 = 8
    assert abs(draws.var() - 8.0) < 1.0


def test_tdist_robust_to_contamination():
    """RED-2 (the motivating property): with 5% of the observations
    shifted by +10 units (~33 sigma of the 0.3 noise), the t fit tracks
    the uncontaminated truth while the Gaussian fit is materially
    pulled."""
    X, y, mu, outliers = _contaminated_fixture()
    t_gam = TGAM(s(0, n_splines=15, lam=1.0), df=4.0).fit(X, y)
    g_gam = LinearGAM(s(0, n_splines=15, lam=1.0)).fit(X, y)
    clean = np.setdiff1d(np.arange(len(y)), outliers)
    dev_t = np.max(np.abs(t_gam.predict(X[clean]) - mu[clean]))
    dev_g = np.max(np.abs(g_gam.predict(X[clean]) - mu[clean]))
    # 0.5: the t fit's deviation must be at least halved versus the
    # Gaussian's (measured ~0.1 on this seed: the ratio is ~0.1)
    assert dev_t < 0.5 * dev_g, (dev_t, dev_g)


def test_tdist_degenerate_constant_y():
    """RED-6: constant targets (exactly zero residuals) keep the robust
    weights finite instead of NaN-ing the statistics."""
    rng = np.random.default_rng(3)
    X = rng.uniform(0, 1, (60, 1))
    gam = TGAM(s(0, n_splines=8, lam=1.0)).fit(X, np.full(60, 2.0))
    assert np.isfinite(gam.statistics_["scale"])
    assert np.all(np.isfinite(gam.predict(X)))


def test_tdist_scale_does_not_depend_on_the_unit_of_y():
    """The scale is iterated until it settles, relative to itself: with y
    around 1e-6, the loop stopped at once and the scale was 7% too large."""
    X, y, _, _ = _contaminated_fixture()
    gam, scaled = TGAM(s(0)).fit(X, y), TGAM(s(0)).fit(X, y * 1e-9)
    np.testing.assert_allclose(
        scaled.statistics_["scale"] / 1e-9, gam.statistics_["scale"], rtol=1e-6
    )


def test_tgam_scale_alternation_converges():
    """10 passes left the scale wobbling: the warning fired on almost every
    fit, for an error that stays. At 50 the alternation settles and the
    warning only fires on a real non-convergence."""
    X, y, _, _ = _contaminated_fixture()
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        TGAM(s(0)).fit(X, y)


def test_tdist_gaussian_limit():
    """RED-3: with df = 1e5 the robust weights -> 1 and the fit matches
    LinearGAM's."""
    rng = np.random.default_rng(5)
    x = rng.uniform(0, 1, 250)
    y = np.sin(2 * np.pi * x) + rng.normal(0, 0.3, 250)
    X = x[:, None]
    t_gam = TGAM(s(0, n_splines=12, lam=1.0), df=1e5).fit(X, y)
    g_gam = LinearGAM(s(0, n_splines=12, lam=1.0)).fit(X, y)
    assert np.allclose(t_gam.coef_, g_gam.coef_, rtol=1e-3, atol=1e-6)


def test_tdist_persistence_df():
    """RED-4: save/load preserves a non-default df and predictions."""
    X, y, _, _ = _contaminated_fixture(n=150)
    gam = TGAM(s(0, n_splines=10, lam=1.0), df=3.0).fit(X, y)
    import os
    import tempfile

    fd, path = tempfile.mkstemp(suffix=".pickle")
    os.close(fd)
    try:
        gam.save(path)
        loaded = TGAM.load(path)
        assert loaded.distribution.df == 3.0
        assert np.allclose(loaded.predict(X), gam.predict(X))
    finally:
        os.remove(path)


def test_tdist_hook_default_inert():
    """RED-5 (contract safety): the hook returns None for every
    pre-existing family, so their PIRLS weights are unchanged."""
    from origam.distributions import (
        BinomialDist,
        GammaDist,
        InvGaussDist,
        NegativeBinomialDist,
        NormalDist,
        PoissonDist,
    )

    y = np.array([1.0, 2.0, 3.0])
    mu = np.array([1.5, 2.5, 3.5])
    w = np.ones(3)
    for dist in (
        NormalDist(),
        BinomialDist(),
        PoissonDist(),
        GammaDist(scale=1.0),
        InvGaussDist(scale=1.0),
        NegativeBinomialDist(),
    ):
        assert dist.irls_weights(y, mu, w) is None
