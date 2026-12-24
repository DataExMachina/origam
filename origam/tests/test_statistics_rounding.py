"""Statistics that must not hang on the last bit, nor be computed twice."""

import numpy as np
import pytest

from origam import LinearGAM, PoissonGAM, l, s, te
from origam.origam import GAM


def data(seed, n=300):
    rng = np.random.default_rng(seed)
    X = rng.uniform(0, 1, (n, 2))
    return rng, X, np.sin(6 * X[:, 1]) + rng.normal(0, 0.3, n)


def test_standard_errors_are_never_nan():
    """An exactly confounded coefficient has a zero variance, up to a
    rounding error of either sign."""
    for seed in range(40):
        rng, X, y = data(seed)
        lam = float(10 ** rng.uniform(-2, 3))
        gam = LinearGAM(s(0, lam=lam) + l(0, lam=lam)).fit(X, y)
        assert np.isfinite(gam.statistics_["se"]).all(), f"seed {seed}"


def test_reml_does_not_depend_on_the_order_of_the_rows():
    """The determinant of a singular matrix is noise: inf, or a number, but
    the same one whatever the rounding."""
    for seed in range(8):
        rng, X, y = data(seed)
        order = rng.permutation(len(y))
        terms = s(1) + te(0, 1, n_splines=6) + l(1)
        one = LinearGAM(terms).fit(X, y).statistics_["REML"]
        other = LinearGAM(terms).fit(X[order], y[order]).statistics_["REML"]
        assert one == pytest.approx(other, rel=1e-8), f"seed {seed}"


def test_the_likelihood_of_the_model_is_computed_once(monkeypatch):
    """AIC, AICc, pseudo R2 and loglikelihood share one evaluation; the
    second one is the null model of the pseudo R2."""
    rng, X, y = data(0)
    calls = []
    original = GAM._loglikelihood
    monkeypatch.setattr(
        GAM,
        "_loglikelihood",
        lambda self, *args, **kw: calls.append(1) or original(self, *args, **kw),
    )
    LinearGAM(s(0)).fit(X, y)
    assert len(calls) == 2


def test_the_statistics_of_a_glm_are_unchanged():
    """The shared evaluation must be the one of the model, not of the null."""
    rng, X, y = data(0)
    counts = rng.poisson(np.exp(y))
    gam = PoissonGAM(s(0) + s(1)).fit(X, counts)
    loglik = gam.loglikelihood(X, counts)
    edof = gam.statistics_["edof"]
    assert gam.statistics_["loglikelihood"] == pytest.approx(loglik)
    assert gam.statistics_["AIC"] == pytest.approx(-2 * loglik + 2 * edof)
    null = PoissonGAM(l(0, lam=1e12)).fit(X, counts)
    mcfadden = 1 - loglik / null.statistics_["loglikelihood"]
    assert gam.statistics_["pseudo_r2"]["McFadden"] == pytest.approx(mcfadden, rel=1e-3)
