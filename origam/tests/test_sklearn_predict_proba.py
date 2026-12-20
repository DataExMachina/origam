"""sklearn contract tests for LogisticGAM.predict_proba (#477, #283)."""

import numpy as np
import pytest

from origam import LogisticGAM, s


@pytest.fixture
def gam():
    rng = np.random.default_rng(0)
    X = rng.uniform(0, 1, 100)[:, None]
    p = 1 / (1 + np.exp(-(4 * X[:, 0] - 2)))
    y01 = (rng.uniform(0, 1, 100) < p).astype(int)
    return LogisticGAM(s(0)).fit(X, y01), X


def test_predict_proba_shape_is_n_by_2(gam):
    model, X = gam
    proba = model.predict_proba(X)
    assert proba.shape == (len(X), 2)


def test_predict_proba_rows_sum_to_one(gam):
    model, X = gam
    proba = model.predict_proba(X)
    assert np.allclose(proba.sum(axis=1), 1.0)


def test_predict_proba_columns_are_class_probabilities(gam):
    model, X = gam
    proba = model.predict_proba(X)
    # column 1 is P(classes_[1]) and must match predict_mu
    assert np.allclose(proba[:, 1], model.predict_mu(X))
    assert np.allclose(proba[:, 0], 1 - model.predict_mu(X))
    # argmax agrees with predict
    assert np.array_equal(
        model.classes_[(proba > 0.5).astype(int)[:, 1]], model.predict(X)
    )
