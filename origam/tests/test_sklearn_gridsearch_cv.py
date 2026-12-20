"""sklearn GridSearchCV end-to-end contract tests (#482, #247, #273)."""

import numpy as np
import pytest
from sklearn.model_selection import GridSearchCV

from origam import LinearGAM, LogisticGAM, s


def _data(classification=False):
    rng = np.random.default_rng(0)
    X = rng.uniform(0, 1, 80)[:, None]
    if classification:
        p = 1 / (1 + np.exp(-(4 * X[:, 0] - 2)))
        y = (rng.uniform(0, 1, 80) < p).astype(int)
    else:
        y = np.sin(2 * np.pi * X[:, 0]) + rng.normal(0, 0.1, 80)
    return X, y


def test_gridsearchcv_linear_gam():
    X, y = _data()
    gs = GridSearchCV(LinearGAM(s(0)), {"lam": [0.1, 1.0, 10.0]})
    gs.fit(X, y)
    assert gs.best_params_["lam"] in [0.1, 1.0, 10.0]
    assert "mean_test_score" in gs.cv_results_
    assert gs.predict(X).shape == (len(X),)


def test_gridsearchcv_logistic_gam():
    X, y = _data(classification=True)
    gs = GridSearchCV(LogisticGAM(s(0)), {"lam": [0.6, 1.0]})
    gs.fit(X, y)
    assert gs.best_params_["lam"] in [0.6, 1.0]
    assert set(np.unique(gs.predict(X))) <= {0, 1}


def test_gridsearchcv_nested_terms_routing():
    X, y = _data()
    gs = GridSearchCV(LinearGAM(s(0)), {"terms__n_splines": [10, 20]})
    gs.fit(X, y)
    best = gs.best_params_["terms__n_splines"]
    assert [t.n_splines for t in gs.best_estimator_.terms if not t.isintercept] == [
        best
    ]
