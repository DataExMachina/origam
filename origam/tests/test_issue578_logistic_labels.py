"""Regression tests for issue #578: LogisticGAM string labels and classes_."""

import numpy as np

from origam import LogisticGAM, s


def _X_y():
    rng = np.random.default_rng(0)
    X = rng.uniform(0, 1, 100)[:, None]
    p = 1 / (1 + np.exp(-(4 * X[:, 0] - 2)))
    y01 = (rng.uniform(0, 1, 100) < p).astype(int)
    return X, y01


def test_string_labels():
    X, y01 = _X_y()
    y = np.where(y01 == 1, "yes", "no")
    gam = LogisticGAM(s(0)).fit(X, y)
    assert list(gam.classes_) == ["no", "yes"]
    preds = gam.predict(X)
    assert set(np.unique(preds)) <= {"no", "yes"}
    assert (preds == y).mean() > 0.5


def test_nonzero_integer_labels():
    X, y01 = _X_y()
    y = np.where(y01 == 1, 7, 2)
    gam = LogisticGAM(s(0)).fit(X, y)
    assert list(gam.classes_) == [2, 7]
    assert set(np.unique(gam.predict(X))) <= {2, 7}


def test_binary_float_labels_unchanged():
    X, y = _X_y()
    gam = LogisticGAM(s(0)).fit(X, y.astype(float))
    assert list(gam.classes_) == [0.0, 1.0]
