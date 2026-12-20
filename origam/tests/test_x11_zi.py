"""X11 track tests: the zero-inflated Poisson GAM (#264).

Contract (docs/2026-12-17-x11-zi-design-brief.md): a latent Poisson
GAM with a constant structural-zero probability pi, fitted by the EM
alternation of Lambert (1992, Technometrics 34(1):1-14): E-step
responsibilities r_i = pi / (pi + (1 - pi) exp(-mu_i)) on the exact
zeros, M-step pi <- mean(r) and a latent Poisson re-fit weighted by
(1 - r_i). pi is None (estimated) or user-fixed; the fitted value is
exposed as ``pi_``; predict_mu reports the latent intensity and
E[Y] = (1 - pi_) * predict_mu(X).
"""

import os
import tempfile
import warnings

import numpy as np
import pytest
from scipy import stats as st

from origam import PoissonGAM, ZeroInflatedPoissonGAM, s


def _zip_sample(mu, pi, rng):
    """Draw from the ZIP mixture: with probability pi a structural
    zero, else Poisson(mu)."""
    counts = rng.poisson(mu)
    structural = rng.random(len(mu)) < pi
    counts[structural] = 0
    return counts


def _zip_fixture(n, pi, seed, amp=0.5):
    rng = np.random.default_rng(seed)
    x = rng.uniform(0, 1, n)
    mu = np.exp(0.3 + amp * np.sin(2 * np.pi * x))
    return x[:, None], _zip_sample(mu, pi, rng), mu


def test_zip_loglikelihood_units():
    """RED-1: the ZIP log-likelihood matches the value recomputed from
    the mixture definition (the atom log(pi + (1-pi) e^-mu) at the
    zeros, log(1-pi) + Poisson logpmf at the counts)."""
    X, y, _ = _zip_fixture(80, 0.3, 21)
    gam = ZeroInflatedPoissonGAM(s(0, n_splines=10, lam=1.0)).fit(X, y)
    mu_hat = gam.predict_mu(X)
    zero = y == 0
    expected = np.sum(
        np.log(gam.pi_ + (1 - gam.pi_) * np.exp(-mu_hat[zero]))
    ) + np.sum(
        np.log(1 - gam.pi_) + st.poisson.logpmf(y[~zero], mu_hat[~zero])
    )
    assert np.isclose(gam.loglikelihood(X, y), expected)


def test_zip_recovery():
    """RED-2 (the motivating property): the fitted mu tracks the known
    latent intensity (corr > 0.95) and pi_ is estimated to within
    0.05 of the truth on simulated ZIP data."""
    X, y, mu = _zip_fixture(3000, 0.3, 22, amp=0.6)
    gam = ZeroInflatedPoissonGAM(s(0, n_splines=15, lam=1.0)).fit(X, y)
    assert abs(gam.pi_ - 0.3) < 0.05
    corr = np.corrcoef(gam.predict_mu(X), mu)[0, 1]
    assert corr > 0.95, corr


def test_zip_poisson_limit():
    """RED-3 (does no harm): on plain Poisson data no EM warning
    fires, the estimated pi stays negligible, the fit matches
    PoissonGAM's (rtol=0.05: the estimated pi and the (1 - r)
    weighting perturb the latent fit), and the ZIP AIC does not beat
    the Poisson AIC (pi is one extra parameter)."""
    rng = np.random.default_rng(23)
    x = rng.uniform(0, 1, 800)
    y = rng.poisson(np.exp(0.3 + 0.4 * np.sin(2 * np.pi * x)))
    X = x[:, None]
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        zi = ZeroInflatedPoissonGAM(s(0, n_splines=12, lam=1.0)).fit(X, y)
    po = PoissonGAM(s(0, n_splines=12, lam=1.0)).fit(X, y)
    assert zi.pi_ < 0.05
    assert np.allclose(
        zi.predict_mu(X), po.predict_mu(X), rtol=0.05
    )
    assert zi.statistics_["AIC"] > po.statistics_["AIC"]


def test_zip_em_mechanics():
    """RED-4: the EM converges without the exhaustion warning on
    well-separated ZIP data; pi_ is a valid probability; a user-fixed
    pi is honoured exactly."""
    X, y, _ = _zip_fixture(2000, 0.25, 24, amp=0.3)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        gam = ZeroInflatedPoissonGAM(s(0, n_splines=10, lam=1.0)).fit(X, y)
    assert 0.0 <= gam.pi_ < 1.0
    assert abs(gam.pi_ - 0.25) < 0.06

    fixed = ZeroInflatedPoissonGAM(s(0, n_splines=10, lam=1.0), pi=0.3)
    assert fixed.pi_ == 0.3  # the fitted view before fitting
    fixed.fit(X, y)
    assert fixed.pi_ == 0.3  # a user-fixed pi is not re-estimated

    # set_params bypasses __init__: the validation must still hold
    tampered = ZeroInflatedPoissonGAM(s(0, n_splines=10, lam=1.0))
    tampered.set_params(pi=float("nan"))
    with pytest.raises(ValueError):
        tampered.fit(X, y)


def test_zip_exposure_statistics_and_gridsearch():
    """RED-6: exposure raises (the ZIP likelihood assumes integer
    counts); the fitted statistics' log-likelihood equals the
    unit-weight ZIP log-likelihood of the data (not the EM-weighted
    one); gridsearch fits the model (the fit override must accept the
    gridsearch plumbing)."""
    X, y, _ = _zip_fixture(400, 0.3, 26)
    gam = ZeroInflatedPoissonGAM(s(0, n_splines=10, lam=1.0))
    with pytest.raises(ValueError):
        gam.fit(X, y, exposure=np.ones(400))
    gam.fit(X, y)
    assert np.isclose(
        gam.statistics_["loglikelihood"], gam.loglikelihood(X, y)
    )
    with pytest.raises(ValueError):
        gam.loglikelihood(X, y, exposure=np.ones(400))
    with pytest.raises(ValueError):
        gam.predict(X, exposure=np.ones(400))
    with pytest.raises(ValueError):
        ZeroInflatedPoissonGAM(s(0, n_splines=10, lam=1.0)).gridsearch(
            X, y, exposure=np.ones(400)
        )
    gs = ZeroInflatedPoissonGAM(s(0, n_splines=10, lam=1.0)).gridsearch(
        X, y, progress=False
    )
    assert gs._is_fitted


def test_zip_persistence():
    """RED-5: save/load preserves the fitted pi and predictions."""
    X, y, _ = _zip_fixture(600, 0.3, 25)
    gam = ZeroInflatedPoissonGAM(s(0, n_splines=10, lam=1.0)).fit(X, y)
    fd, path = tempfile.mkstemp(suffix=".npz")
    os.close(fd)
    try:
        gam.save(path)
        loaded = ZeroInflatedPoissonGAM.load(path)
        assert loaded.pi_ == gam.pi_
        assert np.allclose(loaded.predict_mu(X), gam.predict_mu(X))
    finally:
        os.remove(path)
