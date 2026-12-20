"""Review round-1 regression tests for the #578 label-encoding fix."""

import numpy as np
import pytest

from origam import LogisticGAM, s


def _X_ystrings():
    rng = np.random.default_rng(0)
    X = rng.uniform(0, 1, 100)[:, None]
    p = 1 / (1 + np.exp(-(4 * X[:, 0] - 2)))
    y = np.where(rng.uniform(0, 1, 100) < p, "yes", "no")
    return X, y


def test_fit_rejects_nan_labels():
    """NaN counted as a class by np.unique must not be silently trained on."""
    rng = np.random.default_rng(0)
    X = rng.uniform(0, 1, 100)[:, None]
    y = rng.uniform(0, 1, 100)
    y[7] = np.nan
    with pytest.raises(ValueError, match="NaN"):
        LogisticGAM(s(0)).fit(X, y)


def test_gridsearch_accepts_string_labels():
    """gridsearch validates y itself, so it needs the same encoding as fit."""
    X, y = _X_ystrings()
    gam = LogisticGAM(s(0)).gridsearch(X, y, lam=[0.6, 1.0], progress=False)
    assert list(gam.classes_) == ["no", "yes"]
    assert set(np.unique(gam.predict(X))) <= {"no", "yes"}


def test_gridsearch_keep_best_false_leaves_model_untouched():
    """Scoring a grid without keep_best must not relabel the fitted model."""
    X, y = _X_ystrings()
    gam = LogisticGAM(s(0)).fit(X, y)
    coef_before = gam.coef_.copy()
    classes_before = list(gam.classes_)

    gam.gridsearch(
        X,
        np.where(y == "yes", "cat", "dog"),
        lam=[0.6, 1.0],
        keep_best=False,
        progress=False,
    )
    assert list(gam.classes_) == classes_before
    assert np.allclose(gam.coef_, coef_before)


def test_gridsearch_warm_start_win_keeps_labels():
    """A fitted model that wins its own search must not be relabeled (#578)."""
    X, y = _X_ystrings()
    gam = LogisticGAM(s(0)).fit(X, y)
    coef_before = gam.coef_.copy()
    classes_before = list(gam.classes_)

    # negative lam fails validation, so every candidate is skipped and
    # self is the best model
    gam.gridsearch(
        X,
        np.where(y == "yes", "cat", "dog"),
        lam=[-1.0, -2.0],
        keep_best=True,
        progress=False,
    )
    assert list(gam.classes_) == classes_before
    assert np.allclose(gam.coef_, coef_before)
    # the model's own training labels still score
    assert 0.0 <= gam.accuracy(X, y) <= 1.0
