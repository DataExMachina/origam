"""X16 track tests: the small-API batch (#351, #368, #330, #493, #323,
#426, #290).

Contract (docs/2026-12-17-x16-batch-design-brief.md): the GLM offset
on fit/predict (#351); the value-sign constraints positive_only /
negative_only in the constraint-as-penalty idiom (#368); the exposure
threading through partial_dependence (#493, #323); the
probability-unit option on the logistic partial dependence (#426);
and the terms='auto' value-comparison regression gate (#290 - the
fork's terms handling was rewritten, the bug is gone; the gate pins
it). The threshold-parameterized derivative constraints (#330) are
deferred: they need an affine penalty (a linear-in-beta term) the
P-only constraint assembly cannot express - only the boundary-at-zero
value constraints are exact in the house idiom.
The ti() tensor interaction (#307) is cut per the brief's cut line.
"""

import numpy as np
from scipy.special import expit

from origam import LinearGAM, LogisticGAM, PoissonGAM, s


def _gaussian_fixture(n=600, seed=71):
    """The offset lives in an excluded second feature (a linear
    function of x2): the spline on x1 cannot absorb it."""
    rng = np.random.default_rng(seed)
    x1 = rng.uniform(0, 1, n)
    x2 = rng.uniform(0, 1, n)
    offset = 0.7 * x2
    y = np.sin(2 * np.pi * x1) + offset + rng.normal(0, 0.2, n)
    return np.column_stack([x1, x2]), y, offset


def test_offset_gaussian():
    """RED-1 (#351, Gaussian): fit(X, y, offset=o) recovers the trend
    with the offset out of the residual; offset=0 matches the plain
    fit; the chunked path matches the direct one; predict honors a
    new offset."""
    X, y, offset = _gaussian_fixture()
    plain = LinearGAM(s(0, n_splines=12, lam=1.0)).fit(X[:, :1], y)
    with_off = LinearGAM(s(0, n_splines=12, lam=1.0)).fit(X[:, :1], y, offset=offset)
    chunked = LinearGAM(s(0, n_splines=12, lam=1.0)).fit(
        X[:, :1], y, offset=offset, chunk_size=200
    )
    # the offset must change the fit (the discriminating gate: an
    # offset-free pseudo-data bug leaves the coefficients bit-identical)
    assert not np.allclose(with_off.coef_, plain.coef_)
    # the offset is absorbed: the with-offset fit's residuals are
    # noise-only, while the plain fit's residuals carry the excluded
    # x2 effect
    resid_off = y - with_off.predict_mu(X[:, :1]) - offset
    resid_plain = y - plain.predict_mu(X[:, :1])
    assert np.std(resid_off) < np.std(resid_plain)
    # the level check: predicting with the fitted offset gives
    # noise-only residuals
    resid_level = y - with_off.predict_mu(X[:, :1], offset=offset)
    assert np.std(resid_level) < 0.25  # the noise sd is 0.2
    assert np.allclose(
        chunked.predict_mu(X[:, :1]), with_off.predict_mu(X[:, :1]), atol=1e-6
    )
    # predict with a new offset: mu(new offset) - mu(0) == the offset
    # difference (the identity link)
    new_off = np.full(len(X), 0.5)
    delta = with_off.predict(X[:, :1], offset=new_off) - with_off.predict(X[:, :1])
    assert np.allclose(delta, 0.5)
    # offset=0 is the plain fit
    zero = LinearGAM(s(0, n_splines=12, lam=1.0)).fit(
        X[:, :1], y, offset=np.zeros(len(y))
    )
    assert np.allclose(zero.predict_mu(X[:, :1]), plain.predict_mu(X[:, :1]), atol=1e-8)


def test_offset_poisson():
    """RED-2 (#351, non-Gaussian): the canonical log-exposure case -
    y ~ Poisson(exp(1 + 2*x2)) with offset = 2*x2, fit on x1 alone -
    converges with the offset-free level ~ 1 (a broken offset
    diverges with f-levels an order of magnitude off)."""
    rng = np.random.default_rng(75)
    n = 1500
    x1 = rng.uniform(0, 1, n)
    x2 = rng.uniform(0, 1, n)
    offset = 2.0 * x2
    y = rng.poisson(np.exp(1.0 + offset))
    gam = PoissonGAM(s(0, n_splines=10, lam=1.0)).fit(x1[:, None], y, offset=offset)
    level = float(np.mean(gam.predict_mu(x1[:, None]) / np.exp(offset)))
    assert 0.7 < level < 1.4, level


def test_value_constraints():
    """RED-3 (#368): the positive_only constraint keeps the partial
    dependence non-negative on a grid; negative_only mirrors it; the
    default names are unchanged."""
    rng = np.random.default_rng(73)
    x = rng.uniform(0, 1, 500)
    y = np.abs(np.sin(4 * np.pi * x)) * np.cos(2 * np.pi * x) + rng.normal(
        0, 0.1, 500
    )  # a wiggly signed signal: the unconstrained fit dips negative
    X = x[:, None]
    grid = np.linspace(0, 1, 100)[:, None]
    # the premise: the unconstrained fit actually dips negative
    unconstrained = LinearGAM(s(0, n_splines=20, lam=0.1)).fit(X, y)
    assert np.min(unconstrained.partial_dependence(0, X=grid)) < 0

    gam = LinearGAM(s(0, n_splines=20, lam=0.1, constraints=["positive_only"])).fit(
        X, y
    )
    pd = gam.partial_dependence(0, X=grid)
    assert np.min(pd) > -1e-8, np.min(pd)

    gam_neg = LinearGAM(s(0, n_splines=20, lam=0.1, constraints=["negative_only"])).fit(
        X, -y
    )
    pd_neg = gam_neg.partial_dependence(0, X=grid)
    assert np.max(pd_neg) < 1e-8, np.max(pd_neg)

    # the default names unchanged: the monotonic fit is monotone
    y_inc = 2.0 * x + rng.normal(0, 0.1, 500)
    gam_mon = LinearGAM(s(0, n_splines=15, lam=0.1, constraints=["monotonic_inc"])).fit(
        X, y_inc
    )
    pd_mon = gam_mon.partial_dependence(0, X=grid)
    assert np.all(np.diff(pd_mon.ravel()) >= -1e-8)


def test_partial_dependence_units():
    """RED-4 (#493, #323, #426): the exposure scales the
    response-scale partial dependence; the probability option returns
    the inverse-link units aligned with predict_proba."""
    rng = np.random.default_rng(74)
    x = rng.uniform(0, 1, 800)
    exposure = rng.uniform(0.5, 2.0, 800)
    mu = np.exp(0.3 + 0.6 * np.sin(2 * np.pi * x)) * exposure
    y = rng.poisson(mu)
    X = x[:, None]
    gam = PoissonGAM(s(0, n_splines=12, lam=1.0)).fit(X, y)
    grid = np.linspace(0, 1, 50)[:, None]
    e_grid = np.full(50, 1.5)

    pd_link = gam.partial_dependence(0, X=grid)
    pd_exposure = gam.partial_dependence(0, X=grid, exposure=e_grid)
    # the response-scale contribution scaled by the exposure:
    # link.mu(pd_link) * exposure
    expected = np.exp(pd_link) * 1.5
    assert np.allclose(pd_exposure, expected, rtol=1e-6)

    # the logistic probability units
    y_bin = (np.sin(4 * np.pi * x) + rng.normal(0, 0.5, 800)) > 0
    lgam = LogisticGAM(s(0, n_splines=12, lam=1.0)).fit(X, y_bin)
    pd_l = lgam.partial_dependence(0, X=grid)
    pd_p = lgam.partial_dependence(0, X=grid, probability=True)
    assert np.allclose(pd_p, expit(pd_l), rtol=1e-6)
    assert np.all(pd_p > 0) and np.all(pd_p < 1)


def test_terms_auto_value_comparison():
    """RED-5 (#290): a non-interned 'auto' terms string works (the
    identity-comparison regression gate)."""
    X, y, _ = _gaussian_fixture(n=200)
    gam = LinearGAM("".join(["aut", "o"])).fit(X, y)
    assert gam._is_fitted
    ref = LinearGAM().fit(X, y)
    assert np.allclose(gam.predict_mu(X), ref.predict_mu(X), atol=1e-8)
