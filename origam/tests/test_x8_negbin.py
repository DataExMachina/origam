"""X8 track tests: the negative binomial distribution (#110).

Contract (docs/2026-12-17-x8-negbin-design-brief.md): NB2 with
V(mu) = mu + mu^2 / alpha, user-specified alpha, log link. In scipy's
nbinom(n, p) parameterization the match to NB2 is n = alpha and
p = 1 / (1 + mu / alpha) (mean n(1-p)/p = mu; var n(1-p)/p^2 =
mu + mu^2/alpha).
"""

import numpy as np
import pytest
from scipy import stats as st

from origam import NegativeBinomialGAM, PoissonGAM, s
from origam.distributions import NegativeBinomialDist


def _nb_fixture(n=400, seed=21, alpha=2.0):
    rng = np.random.default_rng(seed)
    x = rng.uniform(0, 1, n)
    mu = np.exp(0.3 + 0.8 * np.sin(2 * np.pi * x))
    y = rng.negative_binomial(alpha, 1.0 / (1.0 + mu / alpha))
    return np.column_stack([x]), y, mu


def test_negbin_distribution_units():
    """RED-1: log_pdf matches scipy's nbinom logpmf, V matches the NB2
    variance function, and seeded draws carry the NB moments."""
    dist = NegativeBinomialDist(alpha=2.0)
    rng = np.random.default_rng(0)
    mu = np.linspace(0.5, 20, 12)
    y = rng.integers(0, 40, 12)
    size, prob = 2.0, 1.0 / (1.0 + mu / 2.0)
    assert np.allclose(
        dist.log_pdf(y, mu), st.nbinom.logpmf(y, n=size, p=prob)
    )
    assert np.allclose(dist.V(mu), mu + mu**2 / 2.0)

    draws = dist.sample(np.full(20000, 4.0))
    assert abs(draws.mean() - 4.0) < 0.15
    assert abs(draws.var() - (4.0 + 4.0**2 / 2.0)) < 1.0


def test_negbin_fit_recovery():
    """RED-2: on overdispersed NB data (alpha=2), the fitted mu tracks
    the known smooth truth."""
    X, y, mu = _nb_fixture()
    gam = NegativeBinomialGAM(s(0, n_splines=15, lam=1.0), alpha=2.0).fit(X, y)
    fitted = gam.predict_mu(X)
    corr = np.corrcoef(fitted, mu)[0, 1]
    assert corr > 0.95, corr


def test_negbin_poisson_limit():
    """RED-3: with alpha = 1e6 the NB2 variance function -> mu and the
    fit matches a PoissonGAM on the same data."""
    X, y, _ = _nb_fixture(seed=33)
    nb = NegativeBinomialGAM(s(0, n_splines=12, lam=1.0), alpha=1e6).fit(X, y)
    pois = PoissonGAM(s(0, n_splines=12, lam=1.0)).fit(X, y)
    assert np.allclose(nb.coef_, pois.coef_, rtol=1e-3, atol=1e-6)


def test_negbin_dispersion_capture():
    """RED-4: on overdispersed data the NB deviance per observation is
    materially smaller than the Poisson's (the NB2 variance function
    fits the overdispersion the Poisson cannot)."""
    X, y, _ = _nb_fixture(alpha=2.0, seed=44)
    nb = NegativeBinomialGAM(s(0, n_splines=12, lam=1.0), alpha=2.0).fit(X, y)
    pois = PoissonGAM(s(0, n_splines=12, lam=1.0)).fit(X, y)
    # a correctly specified GLM has deviance / dof ~ 1; the Poisson's
    # inflated value is the uncaptured overdispersion
    nb_dev = nb.statistics_["deviance"] / len(y)
    pois_dev = pois.statistics_["deviance"] / len(y)
    assert abs(nb_dev - 1.0) < 0.25, nb_dev
    assert pois_dev > 1.3 * nb_dev, (nb_dev, pois_dev)


def test_negbin_loglikelihood_and_exposure():
    """The public loglikelihood works (regression: the copied body once
    called a Poisson-only helper) and exposure follows the Poisson
    convention."""
    X, y, _ = _nb_fixture(n=100)
    gam = NegativeBinomialGAM(s(0, n_splines=10, lam=1.0), alpha=2.0).fit(X, y)
    ll = gam.loglikelihood(X, y)
    mu = gam.predict_mu(X)
    expected = gam.distribution.log_pdf(y=y, mu=mu, weights=np.ones_like(y)).sum()
    assert np.isclose(ll, expected)
    ll_exp = gam.loglikelihood(X, y, exposure=np.full(len(y), 2.0))
    assert np.isfinite(ll_exp)


def test_negbin_old_archive_loads():
    """Archives saved before the distribution-params persistence (no
    params key) load unchanged with the default alpha."""
    X, y, _ = _nb_fixture(n=80)
    gam = NegativeBinomialGAM(s(0, n_splines=10, lam=1.0), alpha=3.0).fit(X, y)
    import json
    import os
    import tempfile

    fd, path = tempfile.mkstemp(suffix=".pickle")
    os.close(fd)
    try:
        gam.save(path)
        with np.load(path, allow_pickle=False) as data:
            meta = json.loads(str(data["meta"]))
        del meta["distribution"]["params"]
        with np.load(path, allow_pickle=False) as data:
            payloads = {k: data[k] for k in data.files if k != "meta"}
        payloads["meta"] = np.array(json.dumps(meta))
        with open(path, "wb") as fh:
            np.savez(fh, **payloads)
        loaded = NegativeBinomialGAM.load(path)
        assert loaded.distribution.alpha == 1.0  # the default
    finally:
        os.remove(path)


def test_negbin_alpha_validation():
    """alpha must be > 0: None/0/negative/NaN fail loudly."""
    for bad in (None, 0.0, -1.0, float("nan")):
        with pytest.raises(ValueError):
            NegativeBinomialDist(alpha=bad)


def test_negbin_persistence_alpha():
    """RED-5: save/load preserves a non-default alpha and predictions."""
    X, y, _ = _nb_fixture(seed=55)
    gam = NegativeBinomialGAM(s(0, n_splines=10, lam=1.0), alpha=3.0).fit(X, y)
    import os
    import tempfile

    fd, path = tempfile.mkstemp(suffix=".pickle")
    os.close(fd)
    try:
        gam.save(path)
        loaded = NegativeBinomialGAM.load(path)
        assert loaded.distribution.alpha == 3.0
        assert np.allclose(loaded.predict_mu(X), gam.predict_mu(X))
    finally:
        os.remove(path)
