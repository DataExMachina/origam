"""X7 track tests: prediction intervals for non-Gaussian GAMs (#229).

Contract (docs/2026-12-17-x7-prediction-intervals-design-brief.md):
GAM.prediction_intervals(X, y, ...) returns percentiles of
posterior-predictive draws (bootstrap the fit - lambda re-selected per
refit - then draw y from the conditional distribution) per #229's
maintainer directive; LinearGAM keeps the Gaussian closed form (X-only
override); a random_state makes the intervals reproducible.
"""

import numpy as np
import pytest

from origam import GAM, LinearGAM, PoissonGAM, s


def _poisson_fixture(n=300, seed=5):
    rng = np.random.default_rng(seed)
    x = rng.uniform(0, 1, n)
    mu = np.exp(0.5 + 0.8 * np.sin(2 * np.pi * x))
    y = rng.poisson(mu)
    return np.column_stack([x]), y, mu


def test_poisson_prediction_intervals_basics():
    """RED-1: the method exists for non-Gaussian families, returns
    finite (n, 2) intervals with lower <= upper."""
    X, y, _ = _poisson_fixture()
    gam = PoissonGAM(s(0, n_splines=15, lam=1.0)).fit(X, y)
    iv = gam.prediction_intervals(X, y, random_state=3)
    assert iv.shape == (len(y), 2)
    assert np.all(np.isfinite(iv))
    assert np.all(iv[:, 0] <= iv[:, 1])


def test_poisson_prediction_intervals_deterministic():
    """RED-2: the same random_state reproduces the intervals exactly."""
    X, y, _ = _poisson_fixture()
    gam = PoissonGAM(s(0, n_splines=15, lam=1.0)).fit(X, y)
    iv1 = gam.prediction_intervals(X, y, random_state=3)
    iv2 = gam.prediction_intervals(X, y, random_state=3)
    assert np.array_equal(iv1, iv2)


def test_poisson_prediction_intervals_coverage():
    """RED-3 (Monte Carlo): nominal-95% intervals on fresh draws from a
    known truth cover ~95% (seeded; tolerance is the MC band)."""
    X, y, _ = _poisson_fixture()
    gam = PoissonGAM(s(0, n_splines=15, lam=1.0)).fit(X, y)
    rng = np.random.default_rng(99)
    x_test = rng.uniform(0, 1, 400)
    X_test = x_test[:, None]
    mu_test = np.exp(0.5 + 0.8 * np.sin(2 * np.pi * x_test))
    y_test = rng.poisson(mu_test)
    iv = gam.prediction_intervals(
        X, y, sample_at_X=X_test, width=0.95, random_state=11
    )
    coverage = float(np.mean((y_test >= iv[:, 0]) & (y_test <= iv[:, 1])))
    # tolerance ~ +-0.04 is ~3.7 MC standard errors at 400 points and
    # also absorbs the fit's smoothing error at n=300
    assert 0.91 <= coverage <= 0.99, coverage


def test_linear_gam_closed_form_unchanged():
    """RED-4: LinearGAM keeps its closed-form X-only override; the GAM
    method requires y."""
    X, y, _ = _poisson_fixture()
    assert LinearGAM.prediction_intervals is not GAM.prediction_intervals
    gam = LinearGAM(s(0, n_splines=15, lam=1.0)).fit(X, y)
    iv = gam.prediction_intervals(X)
    assert iv.shape == (len(y), 2)
    with pytest.raises(TypeError):
        PoissonGAM(s(0, lam=1.0)).prediction_intervals(X)
