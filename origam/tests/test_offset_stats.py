"""Offset-aware fit statistics.

The X16 offset enters the linear predictor on the fit paths, but the
fit statistics were computed against the offset-free linear predictor:
GCV/UBRE (the model-selection score) scored the offset-free mu, and the
pseudo-R^2 null model ignored the offset entirely, so the offset's
explanatory power was credited to the smooths. The contract:

- GCV/UBRE use the offset-inclusive linear predictor
  (mu = link^-1(modelmat @ coef + offset));
- the pseudo-R^2 null model includes the offset: the intercept-only GLM
  with the offset in its linear predictor (Gaussian-identity:
  null_mu = mean(y - o) + o; Poisson-log, from the closed-form score
  equation sum(y - mu) = 0: null_mu = mean(y) / mean(exp(o)) * exp(o));
- without an offset the null stays exactly y.mean() for every family
  (the pre-existing behavior, including the non-mean-MLE families);
- a constant offset leaves every statistic unchanged (the model space
  is unchanged: the constant is absorbed), and offset=0 is a no-op;
- McFadden's pseudo-R^2 is 1 - full_ll / null_ll.
"""

import numpy as np

from origam import LinearGAM, PoissonGAM, QuantileGAM, s


def _gaussian_fixture(n=400, seed=42, informative=True):
    rng = np.random.default_rng(seed)
    x = rng.uniform(0, 1, n)
    offset = 2.0 * x if informative else np.full(n, 3.0)
    y = np.sin(2 * np.pi * x) + offset + rng.normal(0, 0.15, n)
    return x[:, None], y, offset


def _poisson_fixture(n=500, seed=7):
    rng = np.random.default_rng(seed)
    x = rng.uniform(0, 1, n)
    offset = 0.5 * x
    mu = np.exp(0.8 * np.sin(2 * np.pi * x) + offset)
    y = rng.poisson(mu).astype(float)
    return x[:, None], y, offset


def test_gcv_offset_inclusive():
    """GCV must score the offset-inclusive linear predictor."""
    X, y, offset = _gaussian_fixture()
    gam = LinearGAM(s(0, n_splines=10)).fit(X, y, offset=offset)
    n = len(y)
    mu = gam.predict_mu(X, offset=offset)
    dev = gam.distribution.deviance(y=y, mu=mu, scaled=False).sum()
    expected = n * dev / (n - 1.4 * gam.statistics_["edof"]) ** 2
    assert np.isclose(gam.statistics_["GCV"], expected, rtol=1e-8, atol=0)


def test_ubre_poisson_offset_inclusive():
    """UBRE must score the offset-inclusive linear predictor."""
    X, y, offset = _poisson_fixture()
    gam = PoissonGAM(s(0, n_splines=10)).fit(X, y, offset=offset)
    n = len(y)
    mu = gam.predict_mu(X, offset=offset)
    dev = gam.distribution.deviance(y=y, mu=mu, scaled=False).sum()
    expected = (
        dev / n + 2.0 * 1.4 / n * gam.statistics_["edof"] * gam.distribution.scale
    )
    assert np.isclose(gam.statistics_["UBRE"], expected, rtol=1e-8, atol=0)


def test_explained_deviance_gaussian_null_includes_offset():
    """The null model carries the offset: Gaussian-identity null is
    mu = mean(y - o) + o, not y.mean()."""
    X, y, offset = _gaussian_fixture()
    gam = LinearGAM(s(0, n_splines=10)).fit(X, y, offset=offset)
    mu = gam.predict_mu(X, offset=offset)
    null_mu = (y - offset).mean() + offset
    full_d = gam.distribution.deviance(y=y, mu=mu).sum()
    null_d = gam.distribution.deviance(y=y, mu=null_mu).sum()
    expected = 1.0 - full_d / null_d
    assert np.isclose(
        gam.statistics_["pseudo_r2"]["explained_deviance"], expected, rtol=1e-6, atol=0
    )


def test_explained_deviance_poisson_null_includes_offset():
    """The null model carries the offset: Poisson-log null from the
    closed-form score equation sum(y - mu) = 0."""
    X, y, offset = _poisson_fixture()
    gam = PoissonGAM(s(0, n_splines=10)).fit(X, y, offset=offset)
    mu = gam.predict_mu(X, offset=offset)
    null_mu = (y.mean() / np.mean(np.exp(offset))) * np.exp(offset)
    full_d = gam.distribution.deviance(y=y, mu=mu).sum()
    null_d = gam.distribution.deviance(y=y, mu=null_mu).sum()
    expected = 1.0 - full_d / null_d
    assert np.isclose(
        gam.statistics_["pseudo_r2"]["explained_deviance"], expected, rtol=1e-6, atol=0
    )


def test_mcfadden_definition():
    """McFadden's pseudo-R^2 is 1 - full_ll / null_ll."""
    X, y, offset = _poisson_fixture()
    gam = PoissonGAM(s(0, n_splines=10)).fit(X, y, offset=offset)
    mu = gam.predict_mu(X, offset=offset)
    null_mu = (y.mean() / np.mean(np.exp(offset))) * np.exp(offset)
    full_ll = gam.distribution.log_pdf(y, mu).sum()
    null_ll = gam.distribution.log_pdf(y, null_mu).sum()
    expected = 1.0 - full_ll / null_ll
    assert np.isclose(
        gam.statistics_["pseudo_r2"]["McFadden"], expected, rtol=1e-6, atol=0
    )


def test_weighted_null_solve_analytic():
    """The offset-inclusive null respects the sample weights: the
    Gaussian weighted MLE is a = sum(w (y - o)) / sum(w)."""
    X, y, offset = _gaussian_fixture()
    weights = 1.0 + X[:, 0]
    gam = LinearGAM(s(0, n_splines=10)).fit(X, y, weights=weights, offset=offset)
    mu = gam.predict_mu(X, offset=offset)
    a = np.sum(weights * (y - offset)) / np.sum(weights)
    null_mu = a + offset
    full_d = gam.distribution.deviance(y=y, mu=mu, weights=weights).sum()
    null_d = gam.distribution.deviance(y=y, mu=null_mu, weights=weights).sum()
    expected = 1.0 - full_d / null_d
    assert np.isclose(
        gam.statistics_["pseudo_r2"]["explained_deviance"], expected, rtol=1e-6, atol=0
    )


def test_no_offset_null_is_sample_mean_for_non_mean_families():
    """Without an offset the null stays exactly y.mean() for every
    family — including the ones whose true MLE null is not the mean
    (the quantile check-loss null is the tau-quantile, not the mean)."""
    X, y, _ = _gaussian_fixture()
    gam = QuantileGAM(s(0, n_splines=10), quantile=0.2).fit(X, y)
    mu = gam.predict_mu(X)
    null_mu = y.mean() * np.ones_like(y)
    full_d = gam.distribution.deviance(y=y, mu=mu).sum()
    null_d = gam.distribution.deviance(y=y, mu=null_mu).sum()
    expected = 1.0 - full_d / null_d
    assert np.isclose(
        gam.statistics_["pseudo_r2"]["explained_deviance"], expected, rtol=1e-6, atol=0
    )


def test_constant_offset_statistics_invariant():
    """A constant offset is absorbed by the model space: every statistic
    matches the offset-free fit."""
    X, y, _ = _gaussian_fixture(informative=False)
    gam0 = LinearGAM(s(0, n_splines=10)).fit(X, y)
    gamC = LinearGAM(s(0, n_splines=10)).fit(X, y, offset=np.full(len(y), 3.0))
    assert np.isclose(
        gam0.statistics_["GCV"], gamC.statistics_["GCV"], rtol=1e-5, atol=0
    )
    assert np.isclose(
        gam0.statistics_["deviance"], gamC.statistics_["deviance"], rtol=1e-5, atol=0
    )
    assert np.isclose(
        gam0.statistics_["edof"], gamC.statistics_["edof"], rtol=1e-5, atol=0
    )
    assert np.isclose(
        gam0.statistics_["AIC"], gamC.statistics_["AIC"], rtol=1e-5, atol=0
    )
    assert np.isclose(
        gam0.statistics_["loglikelihood"],
        gamC.statistics_["loglikelihood"],
        rtol=1e-5,
        atol=0,
    )
    assert np.isclose(
        gam0.statistics_["pseudo_r2"]["explained_deviance"],
        gamC.statistics_["pseudo_r2"]["explained_deviance"],
        rtol=1e-5,
        atol=0,
    )


def test_offset_zero_is_noop():
    """offset=0 must leave every statistic identical to the offset-free
    fit (the regression net for the no-op path)."""
    X, y, _ = _gaussian_fixture()
    gam0 = LinearGAM(s(0, n_splines=10)).fit(X, y)
    gamZ = LinearGAM(s(0, n_splines=10)).fit(X, y, offset=np.zeros(len(y)))
    assert np.isclose(
        gam0.statistics_["GCV"], gamZ.statistics_["GCV"], rtol=1e-8, atol=0
    )
    assert np.isclose(
        gam0.statistics_["deviance"], gamZ.statistics_["deviance"], rtol=1e-8, atol=0
    )
    assert np.isclose(
        gam0.statistics_["pseudo_r2"]["explained_deviance"],
        gamZ.statistics_["pseudo_r2"]["explained_deviance"],
        rtol=1e-8,
        atol=0,
    )
