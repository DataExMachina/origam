"""X10 track tests: the Tweedie distribution (#314).

Contract (docs/2026-12-17-x10-tweedie-design-brief.md): the compound
Poisson-Gamma ED family for 1 < p < 2 (var = phi * mu^p), power
user-specified, log link. The density is the series of Dunn and Smyth
(2005, Statistics and Computing 15:267-280); the strongest test is
self-contained: the implemented density must carry exactly the
compound-Poisson mass structure - the continuous part integrates to
1 - exp(-lambda) (the atom at zero) - and the sampled moments must
match mu and phi * mu^p.
"""

import os
import tempfile

import numpy as np
import pytest
from scipy import integrate
from scipy.stats import poisson

from origam import GammaGAM, TweedieGAM, s
from origam.distributions import TweedieDist


def _lam(mu, phi, p):
    """The compound-Poisson intensity: P(Y = 0) = exp(-lambda)."""
    return mu ** (2 - p) / (phi * (2 - p))


def test_tweedie_density_integrates_to_one():
    """RED-1 (the series oracle): the density's continuous part
    integrates to 1 - exp(-lambda) for several (power, mu, phi)
    triples - this validates the Dunn & Smyth series normalization,
    including the point mass at zero."""
    for power, mu_val, phi in ((1.2, 2.0, 0.5), (1.5, 3.0, 1.0), (1.8, 1.0, 2.0)):
        dist = TweedieDist(power=power)
        dist.scale = np.sqrt(phi)  # the house stores the std-style scale
        expected = 1.0 - np.exp(-_lam(mu_val, phi, power))
        total, _ = integrate.quad(
            lambda yy: float(
                np.exp(dist.log_pdf(np.array([yy]), np.array([mu_val]))[0])
            ),
            1e-12,
            40.0,
            limit=200,
        )
        assert abs(total - expected) < 0.02, (power, mu_val, phi, total, expected)


def test_tweedie_closed_forms():
    """RED-1b: V(mu) = mu^p, and the deviance matches the closed-form
    Tweedie unit deviance (unscaled), divided by phi when scaled."""
    dist = TweedieDist(power=1.5)
    dist.scale = np.sqrt(2.0)  # the house stores the std-style scale
    mu = np.array([1.0, 4.0, 9.0])
    assert np.allclose(dist.V(mu), mu**1.5)
    # independent oracle: the unit deviance is the integral definition
    # d(y, mu) = 2 * integral_mu^y (y - t) / t^p dt
    for yy, mm in ((0.0, 3.0), (2.0, 3.0), (12.0, 3.0), (7.0, 1.0)):
        expected, _ = integrate.quad(lambda t: 2 * (yy - t) / t**1.5, mm, yy)
        assert np.isclose(
            dist.deviance(np.array([yy]), np.array([mm]), scaled=False),
            expected,
        ), (yy, mm)
    assert np.allclose(dist.deviance(mu, mu, scaled=False), 0.0)
    # scaled=True divides by the dispersion phi = scale**2 = 2
    y = np.array([0.0, 2.0, 12.0])
    assert np.allclose(
        dist.deviance(y, mu, scaled=True),
        dist.deviance(y, mu, scaled=False) / 2.0,
    )


def test_tweedie_sample_moments():
    """RED-2: compound-Poisson-Gamma draws have mean ~ mu and variance
    ~ phi*mu^p, and the zero fraction matches exp(-lambda)."""
    dist = TweedieDist(power=1.5)
    dist.scale = np.sqrt(2.0)  # scale**2 = phi
    draws = dist.sample(np.full(30000, 3.0))
    assert abs(draws.mean() - 3.0) < 0.15
    assert abs(draws.var() - 2.0 * 3.0**1.5) < 1.5
    zero_frac = (draws == 0).mean()
    assert abs(zero_frac - float(poisson.pmf(0, _lam(3.0, 2.0, 1.5)))) < 0.02

    sparse = TweedieDist(power=1.5)
    sparse.scale = np.sqrt(20.0)  # scale**2 = phi
    sparse_draws = sparse.sample(np.full(30000, 3.0))
    # lambda = 0.17: mostly zeros (the zero-inflation property)
    assert (sparse_draws == 0).mean() > 0.5


def test_tweedie_fit_recovery():
    """RED-3: the fitted mu tracks the known truth on simulated
    Tweedie data."""
    dist = TweedieDist(power=1.5)
    dist.scale = 1.0
    rng = np.random.default_rng(15)
    x = rng.uniform(0, 1, 1200)
    mu = np.exp(0.2 + 0.6 * np.sin(2 * np.pi * x))
    y = dist.sample(mu)
    X = x[:, None]
    gam = TweedieGAM(s(0, n_splines=15, lam=1.0), power=1.5).fit(X, y)
    # the fitted mu recovers the shape of the truth
    corr = np.corrcoef(gam.predict_mu(X), mu)[0, 1]
    assert corr > 0.9, corr
    # the fitted dispersion: scale**2 equals the Pearson phi-hat
    mu_hat = gam.predict_mu(X)
    pearson = np.sum((y - mu_hat) ** 2 / mu_hat**1.5) / (
        len(y) - gam.statistics_["edof"]
    )
    assert np.isclose(gam.distribution.scale**2, pearson, rtol=1e-6)


def test_tweedie_gamma_boundary_limit():
    """RED-4: near the gamma boundary (power -> 2-) the Tweedie fit
    tracks a gamma fit on the same data (rtol 0.15 on the interior
    points, away from the boundary wiggle)."""
    dist = TweedieDist(power=1.99)
    dist.scale = np.sqrt(0.5)  # scale**2 = phi
    rng = np.random.default_rng(17)
    x = rng.uniform(0, 1, 300)
    mu = np.exp(0.2 + 0.5 * np.sin(2 * np.pi * x))
    y = dist.sample(mu)
    X = x[:, None]
    t_gam = TweedieGAM(s(0, n_splines=12, lam=1.0), power=1.99).fit(X, y)
    g_gam = GammaGAM(s(0, n_splines=12, lam=1.0)).fit(X, y)
    interior = (x > 0.1) & (x < 0.9)
    assert np.allclose(
        t_gam.predict_mu(X[interior]),
        g_gam.predict_mu(X[interior]),
        rtol=0.15,
    )


def test_tweedie_weights_and_support():
    """RED-6: the exposure-weights path (the Poisson jump count scales,
    lambda -> lambda * w), the point mass at zero, and the
    out-of-support branch."""
    dist = TweedieDist(power=1.5)
    dist.scale = 1.0  # phi = 1
    y = np.array([-1.0, 0.0, 1.0, 2.0])
    mu = np.full(4, 2.0)
    out = dist.log_pdf(y, mu)
    assert out[0] == -np.inf  # y < 0: out of support
    lam = _lam(2.0, 1.0, 1.5)
    assert out[1] == -lam  # the atom at zero
    # exposure: the weighted atom is -lam * w
    assert dist.log_pdf(y, mu, weights=np.full(4, 2.0))[1] == -2.0 * lam
    # None == ones, and a scalar weight broadcasts like the full array
    assert np.allclose(dist.log_pdf(y, mu), dist.log_pdf(y, mu, weights=np.ones(4)))
    assert np.allclose(
        dist.log_pdf(y, mu, weights=3.0),
        dist.log_pdf(y, mu, weights=np.full(4, 3.0)),
    )


def test_tweedie_series_guards():
    """RED-7: mu <= 0 / NaN mu fail closed in the series branch, and
    the 8192-term cap warns when significant terms remain (large mu at
    power near 1)."""
    dist = TweedieDist(power=1.5)
    dist.scale = 1.0
    with pytest.raises(ValueError):
        dist.log_pdf(np.array([1.0]), np.array([-1.0]))
    with pytest.raises(ValueError):
        dist.log_pdf(np.array([1.0]), np.array([np.nan]))
    far = TweedieDist(power=1.2)
    far.scale = 1.0
    # y in the bulk of a huge-mu distribution: the series mode
    # (~12500) exceeds the 8192-term cap, so the window truncates
    # with significant terms remaining and the warning fires
    with pytest.warns(RuntimeWarning):
        far.log_pdf(np.array([1e5]), np.array([1e5]))


def test_tweedie_persistence_power():
    """RED-5: save/load preserves a non-default power."""
    dist = TweedieDist(power=1.5)
    dist.scale = np.sqrt(2.0)  # scale**2 = phi
    rng = np.random.default_rng(16)
    x = rng.uniform(0, 1, 150)
    y = dist.sample(np.exp(0.3 + 0.4 * np.sin(2 * np.pi * x)))
    gam = TweedieGAM(s(0, n_splines=10, lam=1.0), power=1.7).fit(x[:, None], y)
    fd, path = tempfile.mkstemp(suffix=".pickle")
    os.close(fd)
    try:
        gam.save(path)
        loaded = TweedieGAM.load(path)
        assert loaded.distribution.power == 1.7
        assert np.allclose(loaded.predict_mu(x[:, None]), gam.predict_mu(x[:, None]))
    finally:
        os.remove(path)
