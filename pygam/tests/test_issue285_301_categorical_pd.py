"""Regression pins for issues #285/#301: categorical partial dependence.

Both crash reports predate the current code; on main the behaviors are correct.
These tests pin the fixed behavior so it cannot regress (issues close as
"cannot reproduce on main" once these are in).
"""

import numpy as np

from pygam import GAM, f, s


def _X_y(coding):
    rng = np.random.default_rng(0)
    n = 200
    x1 = rng.uniform(0, 1, n)
    x2 = rng.choice([1.0, 2.0], n)  # no 0 label
    y = 3 * x1 + x2 + rng.normal(0, 0.1, n)
    return np.c_[x1, x2], y


def test_partial_dependence_categories_without_zero_one_hot():
    X, y = _X_y("one-hot")
    gam = GAM(s(0) + f(1, coding="one-hot")).fit(X, y)
    pdep = gam.partial_dependence(term=1)
    assert pdep.shape == (100,)
    assert np.isfinite(pdep).all()


def test_partial_dependence_categories_without_zero_dummy():
    X, y = _X_y("dummy")
    gam = GAM(s(0) + f(1, coding="dummy")).fit(X, y)
    pdep = gam.partial_dependence(term=1)
    assert pdep.shape == (100,)
    assert np.isfinite(pdep).all()
