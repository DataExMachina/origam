"""Gridsearch candidate-retention memory tests (M3-05, #242, #187)."""

import tracemalloc

import numpy as np

from origam import LinearGAM, s


def _gridsearch_peak(n_candidates, n=3_000, n_splines=100, return_scores=False):
    rng = np.random.default_rng(0)
    X = rng.uniform(0, 1, (n, 4))
    y = np.sin(2 * np.pi * X).sum(axis=1) + rng.normal(0, 0.1, n)
    terms = (
        s(0, n_splines=n_splines)
        + s(1, n_splines=n_splines)
        + s(2, n_splines=n_splines)
        + s(3, n_splines=n_splines)
    )
    lam = list(np.logspace(-3, 3, n_candidates))
    tracemalloc.start()
    LinearGAM(terms).gridsearch(
        X, y, lam=lam, progress=False, return_scores=return_scores
    )
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    return peak


def test_gridsearch_memory_flat_in_candidates():
    """With return_scores=False, gridsearch must retain only the running
    best candidate: peak memory must not scale with grid size (#242).

    Calibrated: each retained candidate costs ~1.3 MB (m=401 cov alone),
    so the old retain-all path grows ~100 MB across 80 extra candidates.
    """
    p_small = _gridsearch_peak(5)
    p_large = _gridsearch_peak(85)
    growth = (p_large - p_small) / 1e6
    assert growth < 10, f"gridsearch memory grew {growth:.1f} MB with grid size"


def test_gridsearch_return_scores_still_returns_all_models():
    """Opt-in return_scores=True keeps the historical all-models contract."""
    rng = np.random.default_rng(0)
    X = rng.uniform(0, 1, (500, 2))
    y = np.sin(2 * np.pi * X).sum(axis=1) + rng.normal(0, 0.1, 500)
    scores = LinearGAM(s(0) + s(1)).gridsearch(
        X, y, lam=[0.1, 1.0, 10.0], progress=False, return_scores=True
    )
    assert len(scores) == 3  # one entry per candidate
