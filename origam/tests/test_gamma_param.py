"""gamma parameter plumbed through fits, statistics and gridsearch (M3-09, #76)."""

import numpy as np
import pytest

from origam import LinearGAM, PoissonGAM, s


def _data(n=500):
    rng = np.random.default_rng(0)
    X = rng.uniform(0, 1, (n, 2))
    y = np.sin(2 * np.pi * X).sum(axis=1) + rng.normal(0, 0.1, n)
    return X, y


def test_gamma_is_a_model_parameter():
    X, y = _data()
    gam = LinearGAM(s(0), gamma=1.6).fit(X, y)
    assert gam.get_params()["gamma"] == 1.6


def test_gamma_changes_gcv_score():
    X, y = _data()
    a = LinearGAM(s(0), gamma=1.0, lam=1.0).fit(X, y)
    b = LinearGAM(s(0), gamma=1.6, lam=1.0).fit(X, y)
    assert not np.isclose(a.statistics_["GCV"], b.statistics_["GCV"])


def test_gamma_changes_ubre_score():
    rng = np.random.default_rng(0)
    X = rng.uniform(0, 1, (300, 1))
    y = rng.poisson(np.exp(0.5 + X[:, 0]))
    a = PoissonGAM(s(0), gamma=1.0, lam=1.0).fit(X, y)
    b = PoissonGAM(s(0), gamma=1.6, lam=1.0).fit(X, y)
    assert not np.isclose(a.statistics_["UBRE"], b.statistics_["UBRE"])


def test_gamma_griddable_in_gridsearch():
    X, y = _data()
    scores = LinearGAM(s(0)).gridsearch(
        X, y, lam=[1.0, 2.0], gamma=[1.0, 1.6], progress=False, return_scores=True
    )
    assert len(scores) == 4  # cartesian product: 2 lam x 2 gamma


def test_gamma_survives_clone():
    from sklearn.base import clone

    gam = LinearGAM(s(0), gamma=1.6)
    assert clone(gam).get_params()["gamma"] == 1.6
