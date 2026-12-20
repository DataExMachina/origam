"""Gridsearch model-matrix reuse and warm-start control (M3-03, #90, #107)."""

import numpy as np

from origam import LinearGAM, LogisticGAM, s
from origam.origam import GAM


def _data(n=400, classification=False):
    rng = np.random.default_rng(0)
    X = rng.uniform(0, 1, (n, 2))
    if classification:
        p = 1 / (1 + np.exp(-(4 * X[:, 0] - 2)))
        y = (rng.uniform(0, 1, n) < p).astype(int)
    else:
        y = np.sin(2 * np.pi * X).sum(axis=1) + rng.normal(0, 0.1, n)
    return X, y


def test_gridsearch_reuses_model_matrix(monkeypatch):
    """A lam-only grid changes no basis parameter: the model matrix must
    be built once, not once per candidate (#90, #107)."""
    X, y = _data()
    calls = []
    original = GAM._modelmat

    def spy(self, X, *args, **kwargs):
        calls.append(1)
        return original(self, X, *args, **kwargs)

    monkeypatch.setattr(GAM, "_modelmat", spy)

    LinearGAM(s(0) + s(1)).gridsearch(X, y, lam=[0.1, 1.0, 10.0], progress=False)
    assert len(calls) == 1, f"model matrix built {len(calls)} times"


def test_gridsearch_rebuilds_model_matrix_when_basis_changes(monkeypatch):
    """A grid over n_splines must NOT reuse the model matrix."""
    X, y = _data()
    calls = []
    original = GAM._modelmat

    def spy(self, X, *args, **kwargs):
        calls.append(1)
        return original(self, X, *args, **kwargs)

    monkeypatch.setattr(GAM, "_modelmat", spy)

    LinearGAM(s(0) + s(1)).gridsearch(
        X, y, n_splines=[5, 10, 20], progress=False
    )
    assert len(calls) == 3


def test_gridsearch_warm_start_param_controls_initialization(monkeypatch):
    """warm_start=True (default, historical behavior) initializes only the
    first candidate; warm_start=False initializes every candidate."""
    X, y = _data()
    calls = []
    original = GAM._initial_estimate

    def spy(self, y, modelmat):
        calls.append(1)
        return original(self, y, modelmat)

    monkeypatch.setattr(GAM, "_initial_estimate", spy)

    LinearGAM(s(0) + s(1)).gridsearch(X, y, lam=[0.1, 1.0, 10.0], progress=False)
    assert len(calls) == 1

    calls.clear()
    LinearGAM(s(0) + s(1)).gridsearch(
        X, y, lam=[0.1, 1.0, 10.0], progress=False, warm_start=False
    )
    assert len(calls) == 3


def test_gridsearch_same_selection_warm_and_cold():
    """Warm start must not change which lambda is selected."""
    X, y = _data(600)
    warm = LinearGAM(s(0) + s(1)).gridsearch(
        X, y, lam=[0.01, 1.0, 100.0], progress=False
    )
    cold = LinearGAM(s(0) + s(1)).gridsearch(
        X, y, lam=[0.01, 1.0, 100.0], progress=False, warm_start=False
    )
    assert np.allclose(warm.lam, cold.lam)
    assert np.allclose(warm.coef_, cold.coef_, atol=1e-6)


def test_logistic_gridsearch_reuses_model_matrix(monkeypatch):
    """The model-matrix pass-through must thread through subclass fits."""
    X, y = _data(classification=True)
    calls = []
    original = GAM._modelmat

    def spy(self, X, *args, **kwargs):
        calls.append(1)
        return original(self, X, *args, **kwargs)

    monkeypatch.setattr(GAM, "_modelmat", spy)

    LogisticGAM(s(0) + s(1)).gridsearch(X, y, lam=[0.1, 1.0, 10.0], progress=False)
    assert len(calls) == 1, f"model matrix built {len(calls)} times"
