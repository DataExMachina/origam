"""Parallel gridsearch tests (M3-04, #406, #124).

Timing speedups are recorded in docs/benchmarks-baseline.md, not
asserted here; tests pin deterministic equivalence with the sequential
path.
"""

import sys

import numpy as np
import pytest

from origam import LinearGAM, LogisticGAM, s


def _data(n=600, classification=False):
    rng = np.random.default_rng(0)
    X = rng.uniform(0, 1, (n, 2))
    if classification:
        p = 1 / (1 + np.exp(-(4 * X[:, 0] - 2)))
        y = (rng.uniform(0, 1, n) < p).astype(int)
    else:
        y = np.sin(2 * np.pi * X).sum(axis=1) + rng.normal(0, 0.1, n)
    return X, y


def test_parallel_gridsearch_matches_sequential():
    X, y = _data()
    grid = [0.01, 0.1, 1.0, 10.0, 100.0]

    seq_scores_map = LinearGAM(s(0) + s(1)).gridsearch(
        X, y, lam=grid, progress=False, n_jobs=1, return_scores=True
    )
    par_scores_map = LinearGAM(s(0) + s(1)).gridsearch(
        X, y, lam=grid, progress=False, n_jobs=2, return_scores=True
    )

    assert [list(np.atleast_1d(m.lam)) for m in seq_scores_map] == [
        list(np.atleast_1d(m.lam)) for m in par_scores_map
    ]  # same candidate order
    seq_scores = np.array([float(v) for v in seq_scores_map.values()])
    par_scores = np.array([float(v) for v in par_scores_map.values()])
    assert np.allclose(seq_scores, par_scores)

    seq_best = LinearGAM(s(0) + s(1)).gridsearch(
        X, y, lam=grid, progress=False, n_jobs=1
    )
    par_best = LinearGAM(s(0) + s(1)).gridsearch(
        X, y, lam=grid, progress=False, n_jobs=2
    )
    assert np.allclose(seq_best.lam, par_best.lam)
    assert np.allclose(seq_best.coef_, par_best.coef_)


def test_parallel_gridsearch_more_jobs_than_candidates():
    X, y = _data()
    gam = LinearGAM(s(0) + s(1)).gridsearch(
        X, y, lam=[0.1, 1.0, 10.0], progress=False, n_jobs=8
    )
    assert np.isfinite(gam.coef_).all()


def test_parallel_gridsearch_logistic_matches_sequential():
    X, y = _data(classification=True)
    grid = [0.1, 1.0, 10.0]

    seq_gam = LogisticGAM(s(0) + s(1)).gridsearch(
        X, y, lam=grid, progress=False, n_jobs=1
    )
    par_gam = LogisticGAM(s(0) + s(1)).gridsearch(
        X, y, lam=grid, progress=False, n_jobs=2
    )
    assert np.array_equal(seq_gam.classes_, par_gam.classes_)
    # sequential candidates chain warm starts from the best model so
    # far; parallel candidates seed cold (no execution order - see the
    # gridsearch candidate dispatch). Both stop at PIRLS tol=1e-4, so
    # the endpoints agree only within that convergence tolerance; the
    # selected lam and the fitted coefs at its scale are the contract
    assert np.allclose(seq_gam.lam, par_gam.lam)
    assert np.allclose(seq_gam.coef_, par_gam.coef_, rtol=1e-4, atol=1e-4)


def test_gridsearch_n_jobs_requires_joblib(monkeypatch):
    """Without joblib, n_jobs != 1 must fail with an actionable message."""
    monkeypatch.setitem(sys.modules, "joblib", None)
    X, y = _data()
    with pytest.raises(ImportError, match=r"origam\[perf\]"):
        LinearGAM(s(0) + s(1)).gridsearch(X, y, lam=[0.1, 1.0], n_jobs=2)
