"""Regression test for issue #600: gridsearch applies exposure twice."""

import numpy as np

from origam import PoissonGAM, s


def test_gridsearch_exposure_applied_once():
    rng = np.random.default_rng(0)
    n = 5000
    x = rng.uniform(0, 1, n)
    exposure = rng.uniform(0.1, 1.0, n)
    y = rng.poisson(exposure * np.exp(-2.0 + np.sin(2 * np.pi * x))).astype(float)
    X = x[:, None]

    gs = PoissonGAM(s(0)).gridsearch(
        X, y, exposure=exposure, lam=[1.0, 1.0], progress=False
    )
    ref = PoissonGAM(s(0), lam=1.0).fit(X, y, exposure=exposure)

    # gridsearch chains warm starts across candidates; a direct fit is
    # cold. Both stop at PIRLS tol=1e-4, so endpoints agree only within
    # that convergence tolerance. The #600 double-exposure regression
    # this pin guards moves coefs by O(0.1), far above that floor.
    assert np.allclose(gs.coef_, ref.coef_, rtol=1e-4, atol=1e-4)
    # the buggy search fits y / exposure**2 and predicts ~2x the observed total
    assert np.isclose(gs.predict(X, exposure=exposure).sum(), y.sum(), rtol=0.05)
