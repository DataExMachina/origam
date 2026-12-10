"""Review round-1 regression tests for the #578 label-encoding fix."""

import numpy as np
import pytest

from pygam import LogisticGAM, s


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
