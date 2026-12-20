"""sklearn clone contract tests (#478, #340)."""

import numpy as np
import pytest
from sklearn.base import clone
from sklearn.compose import TransformedTargetRegressor

from origam import LinearGAM, LogisticGAM, s


def test_clone_preserves_terms():
    gam = LinearGAM(s(0) + s(1, n_splines=7))
    c = clone(gam)
    assert isinstance(c, LinearGAM)
    assert len(c.terms) == len(gam.terms)
    assert repr(c.terms) == repr(gam.terms)
    assert not c._is_fitted


def test_clone_of_fitted_refits():
    rng = np.random.default_rng(0)
    X = rng.uniform(0, 1, 60)[:, None]
    y = np.sin(2 * np.pi * X[:, 0]) + rng.normal(0, 0.1, 60)
    gam = LinearGAM(s(0)).fit(X, y)

    c = clone(gam)
    assert not c._is_fitted
    c.fit(X, y)
    assert np.allclose(c.coef_, gam.coef_)


def test_clone_fitted_logistic_preserves_classes():
    rng = np.random.default_rng(0)
    X = rng.uniform(0, 1, 80)[:, None]
    y = np.where(X[:, 0] > 0.5, "yes", "no")
    gam = LogisticGAM(s(0)).fit(X, y)

    c = clone(gam)
    c.fit(X, y)
    assert list(c.classes_) == list(gam.classes_)
    assert set(np.unique(c.predict(X))) <= {"no", "yes"}


def test_clone_then_fit_on_different_data():
    """A clone is an unfitted estimator: it must train on new data cleanly."""
    rng = np.random.default_rng(0)
    X = rng.uniform(0, 1, 60)[:, None]
    y = np.sin(2 * np.pi * X[:, 0]) + rng.normal(0, 0.1, 60)
    gam = LinearGAM(s(0)).fit(X, y)

    X2 = rng.uniform(0, 1, 200)[:, None]
    y2 = np.cos(4 * np.pi * X2[:, 0]) + rng.normal(0, 0.1, 200)
    clone(gam).fit(X2, y2)  # must not raise


def test_clone_preserves_constructor_plurals():
    """get_params must round-trip the full constructor config, plurals
    included (#478)."""
    gam = LinearGAM(s(0), lam=5.0)
    c = clone(gam)
    assert [t.lam for t in c.terms if not t.isintercept] == [[5.0]]


def test_ttr_respects_constructor_lam():
    """Two differently-smoothed base estimators must fit differently
    through sklearn wrappers."""
    rng = np.random.default_rng(0)
    X = rng.uniform(0, 1, 80)[:, None]
    y = np.sin(2 * np.pi * X[:, 0]) + rng.normal(0, 0.5, 80)

    stiff = TransformedTargetRegressor(
        regressor=LinearGAM(s(0), lam=1e4), inverse_func=None
    ).fit(X, y)
    loose = TransformedTargetRegressor(
        regressor=LinearGAM(s(0), lam=1e-4), inverse_func=None
    ).fit(X, y)
    assert not np.allclose(stiff.predict(X), loose.predict(X))
