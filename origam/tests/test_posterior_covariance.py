"""The coefficient covariance is the Bayesian posterior variance.

The intervals and the standard errors come from ``statistics_["cov"]``.
mgcv builds it as the posterior variance of the coefficients (Wood 2006
§4.8): ``(X'WX + P)^{-1} scale``. The frequentist sandwich on top of it
undercovers at nominal 95% whenever the penalty bites (93.0% / 88.7%
on the maintainer's simulations). At ``lam=0`` the two forms coincide,
which is why the exact-OLS p-value tests hold either way.
"""

import numpy as np

from origam import LinearGAM, s

N = 400


def _data(seed=0):
    rng = np.random.default_rng(seed)
    X = rng.uniform(size=(N, 2))
    y = np.sin(6 * X[:, 0]) * X[:, 1] + rng.normal(scale=0.3, size=N)
    return X, y


def _posterior_covariance(gam, X):
    """(X'WX + P)^-1 * scale^2, computed from scratch: X'X (the identity
    link has unit weights) plus every term's fitted penalty placed at its
    coefficient indices (the penalties are per-term blocks)."""
    B = gam.lpmatrix(X)
    P = np.zeros((gam.terms.n_coefs, gam.terms.n_coefs))
    for i, term in enumerate(gam.terms):
        idxs = gam.terms.get_coef_indices(i)
        p = term.build_penalties()
        p = p.toarray() if hasattr(p, "toarray") else np.asarray(p)
        P[np.ix_(idxs, idxs)] += p
    return np.linalg.inv(B.T @ B + P) * gam.statistics_["scale"] ** 2


def test_covariance_is_the_bayesian_posterior():
    X, y = _data()
    gam = LinearGAM(s(0) + s(1)).fit(X, y)
    np.testing.assert_allclose(
        gam.statistics_["cov"],
        _posterior_covariance(gam, X),
        rtol=1e-5,
        atol=1e-7,
    )


def test_at_lam_zero_both_forms_coincide():
    """The exact-OLS p-value tests rely on this: at lam=0 the sandwich
    equals the plain inverse."""
    X, y = _data(1)
    gam = LinearGAM(s(0) + s(1), lam=0).fit(X, y)
    np.testing.assert_allclose(
        gam.statistics_["cov"],
        _posterior_covariance(gam, X),
        rtol=1e-5,
        atol=1e-7,
    )
