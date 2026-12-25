"""X14 track tests: quantile regression via the asymmetric Laplace
(#154).

Contract (docs/2026-12-17-x14-quantile-design-brief.md): the
asymmetric Laplace distribution's likelihood maximization in mu is
exactly the tau-th quantile regression estimator (Yu & Moyeed 2001);
the fit is IRLS on the check loss with the residual-dependent working
weights w_i = tau/|r_i| (positive residuals) and (1-tau)/|r_i|
(negative), floored, delivered through the X9 irls_weights hook
(sqrt-weight contract); V = 1, identity link, fixed unit scale. The
defining property: the fitted curve's residual empirical quantile is
tau - the reference-curve use case of #154.
"""

import numpy as np
import pytest

from origam import LinearGAM, QuantileGAM, s
from origam.distributions import AsymmetricLaplaceDist


def _fixture(n=1500, seed=51, sigma=1.0):
    rng = np.random.default_rng(seed)
    x = rng.uniform(0, 1, n)
    y = np.sin(2 * np.pi * x) + rng.normal(0, sigma, n)
    return x[:, None], y


def test_ald_units():
    """RED-1 (units): the ALD log_pdf matches the hand computation on
    both residual branches; V = 1; the check-loss weights follow the
    sqrt-weight hook contract with the degenerate-residual floor; the
    draws' empirical tau-quantile is mu (F(mu) = tau)."""
    dist = AsymmetricLaplaceDist(quantile=0.9)
    y = np.array([-2.0, -0.5, 0.5, 2.0])
    mu = np.zeros(4)
    tau = 0.9
    rho = np.where(y - mu > 0, (y - mu) * tau, (y - mu) * (tau - 1.0))
    expected = np.log(tau * (1 - tau)) - rho
    assert np.allclose(dist.log_pdf(y, mu), expected)
    assert np.allclose(dist.V(mu), 1.0)

    # the check-loss weights: tau/|r| above mu, (1-tau)/|r| below,
    # floored, delivered as sqrt weights (the hook contract)
    r = np.array([2.0, -1.0, 0.0, 0.5])
    w = dist.irls_weights(y=r, mu=np.zeros(4), weights=None)
    floor = 1e-3
    r_safe = np.maximum(np.abs(r), floor)
    expected_w = np.where(r > 0, tau / r_safe, (1.0 - tau) / r_safe)
    assert np.allclose(w, np.sqrt(expected_w))
    assert np.all(np.isfinite(w))  # the floor keeps r=0 finite

    # the defining distributional property: F(mu) = tau
    draws = dist.sample(np.full(200_000, 1.0))
    assert abs(np.quantile(draws, tau) - 1.0) < 0.02


def test_quantile_recovery():
    """RED-2 (the motivating property): the tau-th empirical quantile
    of the residuals is ~0 - a tau share of residuals lie below the
    fit (the quantile regression definition)."""
    X, y = _fixture()
    gam = QuantileGAM(s(0, n_splines=15, lam=1.0), quantile=0.9).fit(X, y)
    resid = y - gam.predict_mu(X)
    q90 = np.quantile(resid, 0.9)
    assert abs(q90) < 0.15, q90  # the noise sd is 1.0


def test_quantile_ordering():
    """RED-3 (the reference-curve property): the tau=0.1 curve sits
    below tau=0.5 below tau=0.9 pointwise on a grid."""
    X, y = _fixture(n=2000)
    grid = np.linspace(0, 1, 200)[:, None]
    curves = {}
    for tau in (0.1, 0.5, 0.9):
        curves[tau] = (
            QuantileGAM(s(0, n_splines=15, lam=1.0), quantile=tau)
            .fit(X, y)
            .predict_mu(grid)
        )
    assert np.all(curves[0.1] < curves[0.5])
    assert np.all(curves[0.5] < curves[0.9])


def test_quantile_median_limit():
    """RED-4 (the median limit): at tau=0.5 the check loss is
    symmetric, and the fit tracks the least-squares LinearGAM on
    symmetric noise."""
    X, y = _fixture(n=800, seed=52)
    med = QuantileGAM(s(0, n_splines=12, lam=1.0), quantile=0.5).fit(X, y)
    ls = LinearGAM(s(0, n_splines=12, lam=1.0)).fit(X, y)
    corr = np.corrcoef(med.predict_mu(X), ls.predict_mu(X))[0, 1]
    assert corr > 0.99, corr


def test_quantile_contract():
    """RED-5 (contract): the quantile is validated (the constructor
    and the set_params routing), persists through save/load, and the
    hook stays inert for NormalDist (the X9 gate covers the
    pre-existing families)."""
    from origam.distributions import NormalDist

    with pytest.raises(ValueError):
        AsymmetricLaplaceDist(quantile=1.0)
    with pytest.raises(ValueError):
        AsymmetricLaplaceDist(quantile=0.0)

    # the set_params routing bypasses __init__: validated at fit time
    X, y = _fixture(n=500, seed=53)
    tampered = QuantileGAM(s(0, n_splines=8, lam=1.0))
    tampered.set_params(distribution__quantile=0.0)
    with pytest.raises(ValueError):
        tampered.fit(X, y)

    gam = QuantileGAM(s(0, n_splines=10, lam=1.0), quantile=0.75).fit(X, y)
    import os
    import tempfile

    fd, path = tempfile.mkstemp(suffix=".npz")
    os.close(fd)
    try:
        gam.save(path)
        loaded = QuantileGAM.load(path)
        assert loaded.distribution.quantile == 0.75
        assert np.allclose(loaded.predict_mu(X), gam.predict_mu(X))
    finally:
        os.remove(path)

    assert NormalDist().irls_weights(y, np.ones(len(y)), None) is None
