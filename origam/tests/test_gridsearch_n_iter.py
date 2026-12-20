"""Random grid sampling tests (M3-08, #130)."""

import numpy as np
import pytest

from origam import LinearGAM, s


def _data(n=500):
    rng = np.random.default_rng(0)
    X = rng.uniform(0, 1, (n, 2))
    y = np.sin(2 * np.pi * X).sum(axis=1) + rng.normal(0, 0.1, n)
    return X, y


def test_n_iter_samples_subset_of_grid():
    X, y = _data()
    lam = list(np.logspace(-3, 3, 11))
    scores = LinearGAM(s(0)).gridsearch(
        X, y, lam=lam, progress=False, n_iter=5, return_scores=True, random_state=0
    )
    assert len(scores) == 5
    grid_values = [float(v) for v in lam]
    for model in scores:
        assert float(np.asarray(model.lam).ravel()[0]) in grid_values


def test_n_iter_is_deterministic_with_random_state():
    X, y = _data()
    lam = list(np.logspace(-3, 3, 11))
    first = LinearGAM(s(0)).gridsearch(
        X, y, lam=lam, progress=False, n_iter=5, return_scores=True, random_state=0
    )
    second = LinearGAM(s(0)).gridsearch(
        X, y, lam=lam, progress=False, n_iter=5, return_scores=True, random_state=0
    )
    lams_first = [float(np.asarray(m.lam).ravel()[0]) for m in first]
    lams_second = [float(np.asarray(m.lam).ravel()[0]) for m in second]
    assert lams_first == lams_second
    assert np.allclose(
        [float(v) for v in first.values()], [float(v) for v in second.values()]
    )


def test_n_iter_larger_than_grid_fits_everything():
    X, y = _data()
    lam = [0.1, 1.0, 10.0]
    scores = LinearGAM(s(0)).gridsearch(
        X, y, lam=lam, progress=False, n_iter=50, return_scores=True
    )
    assert len(scores) == 3


def test_n_iter_below_one_raises():
    X, y = _data()
    with pytest.raises(ValueError, match="n_iter"):
        LinearGAM(s(0)).gridsearch(X, y, progress=False, n_iter=0)
