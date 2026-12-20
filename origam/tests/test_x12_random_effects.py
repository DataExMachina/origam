"""X12 track tests: random effects (#329).

Contract (docs/2026-12-17-x12-random-effects-design-brief.md): mgcv's
``s(subject, bs='re')`` is a ridge-penalized one-hot factor basis with
sum-to-zero identifiability and REML-estimated lambda. pyGAM's
``f(feature)`` is the same estimator by construction: FactorTerm
hardcodes dtype='categorical' (terms.py), whose 'auto' penalty is
L2/ridge, and the term carries the sum-to-zero constraint - so a
numeric subject ID takes the identical machinery (by construction,
terms.py:1363). These gates exercise the behavior end-to-end: trend
plus level-shift recovery, BLUP pooling, fit_fs lambda selection on
the factor term, the lambda limits, the unseen-level contract, and
persistence. (The REML-gridsearch half of the lambda machinery is
covered by the X3a suite.)
"""

import os
import tempfile

import numpy as np
import pytest

from origam import LinearGAM, f, s
from origam.terms import FactorTerm


def _re_fixture(n_subjects=25, n_per=4, sigma_b=1.0, sigma=2.0, seed=31):
    """Simulated repeated-measures data: a smooth trend plus random
    subject intercepts. Returns (X, y, true_b) with X = [x, subject]."""
    rng = np.random.default_rng(seed)
    subject = rng.integers(0, n_subjects, n_subjects * n_per)
    x = rng.uniform(0, 1, len(subject))
    true_b = rng.normal(0, sigma_b, n_subjects)
    y = (
        np.sin(2 * np.pi * x)
        + true_b[subject]
        + rng.normal(0, sigma, len(subject))
    )
    return np.column_stack([x, subject.astype(float)]), y, true_b


def _level_effects(gam, n_subjects, n_features=2, x_ref=0.5):
    """The fitted per-level effects, extracted through prediction (the
    model at a fixed x across the levels, centered) - independent of
    the coefficient layout."""
    probe = np.zeros((n_subjects, n_features))
    probe[:, -1] = np.arange(n_subjects, dtype=float)
    if n_features > 1:
        probe[:, 0] = x_ref
    effects = gam.predict_mu(probe)
    return effects - effects.mean()


def test_random_effect_absorbs_level_shifts():
    """RED-1 (the motivating model): s(x) + f(subject) on repeated-
    measures data tracks the trend plus the level shifts, and the
    extracted level effects track the true random intercepts."""
    X, y, true_b = _re_fixture(n_subjects=25, n_per=10, sigma_b=1.0, sigma=1.0)
    gam = LinearGAM(s(0, n_splines=12, lam=1.0) + f(1, lam=1.0)).fit(X, y)
    rng = np.random.default_rng(32)
    x_new = rng.uniform(0, 1, 500)
    subj = rng.integers(0, 25, 500)
    true_mu = np.sin(2 * np.pi * x_new) + true_b[subj]
    pred = gam.predict_mu(np.column_stack([x_new, subj.astype(float)]))
    assert np.corrcoef(pred, true_mu)[0, 1] > 0.9
    effects = _level_effects(gam, 25)
    assert np.corrcoef(effects, true_b - true_b.mean())[0, 1] > 0.8


def test_random_effect_shrinkage():
    """RED-2 (BLUP shrinkage): the fitted level effects track the true
    ones and are pooled toward the grand mean - their spread is
    materially below the no-pooling spread."""
    X, y, true_b = _re_fixture(n_subjects=25, n_per=4, sigma_b=2.0, sigma=2.0)
    gam = LinearGAM(s(0, n_splines=12, lam=1.0) + f(1, lam=1.0)).fit(X, y)
    effects = _level_effects(gam, 25)
    assert np.corrcoef(effects, true_b - true_b.mean())[0, 1] > 0.7
    raw = np.array([y[X[:, 1] == j].mean() for j in range(25)])
    assert np.var(effects) < 0.7 * np.var(raw)


def test_random_effect_lambda_estimated():
    """RED-3: fit_fs selects a positive lambda for the random-effect
    term and the estimated level-effect spread is in a loose band
    around the true sigma_b."""
    X, y, _ = _re_fixture(n_subjects=25, n_per=4, sigma_b=1.0, sigma=0.5)
    gam = LinearGAM(s(0, n_splines=12) + f(1)).fit_fs(X, y)
    f_term = next(t for t in gam.terms if isinstance(t, FactorTerm))
    # the machinery engaged: the estimated lambda moved off the
    # constructor default (0.6); a skipped factor penalty would leave
    # it untouched and this gate would fail
    assert abs(float(np.max(f_term.lam)) - 0.6) > 0.1
    effects = _level_effects(gam, 25)
    assert 0.3 < np.std(effects) < 3.0


def test_random_effect_lambda_limits():
    """RED-4: lambda -> infinity collapses the level effects to zero;
    lambda -> 0 reproduces the no-pooling level means."""
    rng = np.random.default_rng(33)
    subject = rng.integers(0, 20, 100)
    true_b = rng.normal(0, 1.5, 20)
    y = true_b[subject] + rng.normal(0, 0.8, 100)
    X = subject[:, None].astype(float)
    big = LinearGAM(f(0, lam=1e12)).fit(X, y)
    assert np.std(_level_effects(big, 20, n_features=1)) < 0.05
    small = LinearGAM(f(0, lam=1e-12)).fit(X, y)
    effects = _level_effects(small, 20, n_features=1)
    raw = np.array([y[subject == j].mean() for j in range(20)])
    raw_centered = raw - raw.mean()
    assert np.corrcoef(effects, raw_centered)[0, 1] > 0.99
    # the 5% band: at lam=1e-12 the ridge is numerically inert, so the
    # fit reproduces the no-pooling means up to the solver tolerance
    assert 0.95 < np.std(effects) / np.std(raw_centered) < 1.05


def test_random_effect_contract():
    """RED-5: an unseen level at predict raises ValueError; the model
    persists and round-trips predictions."""
    X, y, _ = _re_fixture(n_subjects=10, n_per=10)
    gam = LinearGAM(s(0, n_splines=8, lam=1.0) + f(1, lam=1.0)).fit(X, y)
    with pytest.raises(ValueError):
        gam.predict_mu(np.array([[0.5, 99.0]]))
    fd, path = tempfile.mkstemp(suffix=".npz")
    os.close(fd)
    try:
        gam.save(path)
        loaded = LinearGAM.load(path)
        assert np.allclose(loaded.predict_mu(X), gam.predict_mu(X))
    finally:
        os.remove(path)
