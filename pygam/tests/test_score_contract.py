"""score() contract pin (#280)."""

import numpy as np

from pygam import LinearGAM, LogisticGAM, s


def test_linear_gam_score_is_explained_deviance():
    rng = np.random.default_rng(0)
    X = rng.uniform(0, 1, 80)[:, None]
    y = np.sin(2 * np.pi * X[:, 0]) + rng.normal(0, 0.1, 80)
    gam = LinearGAM(s(0)).fit(X, y)

    assert hasattr(gam, "score")
    score = gam.score(X, y)
    assert np.isscalar(score) or np.ndim(score) == 0
    assert -0.1 <= score <= 1.0


def test_logistic_gam_score_is_accuracy():
    rng = np.random.default_rng(0)
    X = rng.uniform(0, 1, 80)[:, None]
    y = (X[:, 0] > 0.5).astype(int)
    gam = LogisticGAM(s(0)).fit(X, y)

    score = gam.score(X, y)
    assert 0.0 <= score <= 1.0
    assert score == gam.accuracy(X, y)
