"""X5 track tests: the public linear-prediction matrix (#313).

Contract (docs/2026-12-16-x5-lpmatrix-design-brief.md): lpmatrix(X)
returns the (n, n_coefs) model matrix built from the compiled fitted
state - the same matrix PIRLS consumed - such that the linear
predictor is lpmatrix(X) @ coef_ and predict_mu applies the link to
that product (mgcv predict(type="lpmatrix") parity).
"""

import os
import tempfile

import numpy as np
import pytest

from origam import LinearGAM, PoissonGAM, f, s, te


def _mixed_fixture(n=300, seed=11):
    rng = np.random.default_rng(seed)
    x = rng.uniform(0, 1, n)
    fac = rng.integers(0, 2, n)
    y = (
        np.sin(2 * np.pi * x)
        + np.where(fac == 0, 0.0, 1.0)
        + np.where(fac == 0, 0.5 * np.sin(2 * np.pi * x), 1.5 * np.sin(4 * np.pi * x))
        + rng.normal(0, 0.2, n)
    )
    return np.column_stack([x, fac]), y


def test_lpmatrix_contract_mixed_terms():
    """RED-1: lpmatrix(X) @ coef_ equals the linear predictor of
    predict_mu, with shape (n, n_coefs), on a mixed-term model - for
    the identity link directly, and through the log link for Poisson."""
    X, y = _mixed_fixture()
    gam = LinearGAM(
        s(0, n_splines=10, lam=1.0)
        + f(1)
        + s(0, n_splines=8, lam=1.0, by=1, by_dtype="factor")
        + te(s(0, n_splines=6, lam=1.0), f(1))
    ).fit(X, y)
    L = gam.lpmatrix(X)
    assert L.shape == (len(y), gam.terms.n_coefs)
    lp = np.asarray(L @ gam.coef_).ravel()
    assert np.allclose(lp, gam.predict_mu(X))  # identity link: mu == lp

    counts = np.random.default_rng(3).poisson(
        np.clip(np.sin(2 * np.pi * X[:, 0]) + 2, 0.1, None)
    )
    pgam = PoissonGAM(s(0, n_splines=10, lam=1.0) + f(1)).fit(X, counts)
    lp_p = np.asarray(pgam.lpmatrix(X) @ pgam.coef_).ravel()
    assert np.allclose(pgam.link.mu(lp_p, pgam.distribution), pgam.predict_mu(X))


def test_lpmatrix_unfitted_raises():
    """RED-2: the fitted-state guard matches predict's."""
    X, y = _mixed_fixture()
    gam = LinearGAM(s(0, lam=1.0))
    with pytest.raises(AttributeError):
        gam.lpmatrix(X)


def test_lpmatrix_unknown_level_raises():
    """RED-3: the X4 factor-by unknown-level guard flows through."""
    X, y = _mixed_fixture()
    gam = LinearGAM(s(0, n_splines=8, lam=1.0, by=1, by_dtype="factor")).fit(X, y)
    X_bad = X[:5].copy()
    X_bad[:, 1] = 7
    with pytest.raises(ValueError, match="unseen"):
        gam.lpmatrix(X_bad)


def test_lpmatrix_persistence_roundtrip():
    """RED-4: the loaded model's lpmatrix matches the original's."""
    X, y = _mixed_fixture()
    gam = LinearGAM(s(0, n_splines=8, lam=1.0, by=1, by_dtype="factor")).fit(X, y)
    fd, path = tempfile.mkstemp(suffix=".pickle")
    os.close(fd)
    try:
        gam.save(path)
        loaded = LinearGAM.load(path)
        assert np.allclose(
            np.asarray(loaded.lpmatrix(X).todense()),
            np.asarray(gam.lpmatrix(X).todense()),
        )
    finally:
        os.remove(path)
