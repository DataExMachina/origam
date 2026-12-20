"""Regression pins for issue #257: LogisticGAM.sample shape mismatch.

The reported crash predates current numpy broadcast semantics; on main the
sample shapes are consistent. These tests pin the correct behavior.
"""

import numpy as np

from origam import LogisticGAM, s


def _fitted_gam(terms):
    rng = np.random.default_rng(0)
    n = 204
    x = rng.uniform(0, 1, n)
    y = (rng.uniform(0, 1, n) < 1 / (1 + np.exp(-(3 * x - 1.5)))).astype(float)
    gam = LogisticGAM(terms).fit(x[:, None], y)
    return gam, x[:, None], y


def test_sample_coef_shape_matches_coefficients():
    gam, X, y = _fitted_gam(s(0, n_splines=50))
    draws = gam.sample(
        X, y, quantity="coef", n_draws=30, n_bootstraps=5, objective="auto"
    )
    assert draws.shape == (30, len(gam.coef_))


def test_sample_mu_shape_matches_rows():
    gam, X, y = _fitted_gam(s(0, n_splines=25) + s(0, n_splines=25))
    draws = gam.sample(
        X, y, quantity="mu", n_draws=30, n_bootstraps=5, objective="auto"
    )
    assert draws.shape == (30, X.shape[0])
