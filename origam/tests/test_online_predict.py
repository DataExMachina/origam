"""Predictions of a few rows: an API calls predict once per request.

Only the basis values depend on X. The rest of the design took 0.6 ms of the
0.8 ms of a one-row predict, and was built again at every call.
"""

import pickle
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest

from origam import LinearGAM, f, l, s, te
from origam._design import Design

N = 600


@pytest.fixture
def data():
    rng = np.random.default_rng(0)
    X = np.column_stack([rng.uniform(size=(N, 3)), rng.integers(0, 4, N)])
    y = np.sin(6 * X[:, 0]) + X[:, 1] ** 2 - 0.3 * X[:, 3] + rng.normal(size=N) / 5
    return X, y


def model():
    terms = s(0, n_splines=8) + s(1, n_splines=8) + l(2) + f(3)
    return LinearGAM(terms + te(0, 1, n_splines=4))


def assert_fresh(gam, X):
    """predict agrees with the model matrix, which is always built anew."""
    np.testing.assert_allclose(gam.predict(X), gam.lpmatrix(X) @ gam.coef_, rtol=1e-9)


def test_predictions_build_the_design_once(data, monkeypatch):
    X, y = data
    gam = model().fit(X, y)
    built = []
    init = Design.__init__

    def counted(self, *args, **kwargs):
        built.append(self)
        init(self, *args, **kwargs)

    monkeypatch.setattr(Design, "__init__", counted)
    for i in range(5):
        gam.predict(X[i : i + 1])
        gam.confidence_intervals(X[i : i + 3])
    assert len(built) == 1
    gam.partial_dependence(1, X[:3])
    gam.partial_dependence(1, X[:5])
    assert len(built) == 2


def test_rows_are_predicted_alike_alone_and_together(data):
    X, y = data
    gam = model().fit(X, y)
    alone = np.concatenate([gam.predict(X[i : i + 1]) for i in range(50)])
    np.testing.assert_array_equal(alone, gam.predict(X)[:50])


def test_a_new_fit_replaces_the_design(data):
    X, y = data
    gam = LinearGAM(s(0, n_splines=8) + s(1, n_splines=8)).fit(X[:200], y[:200])
    for refit in (
        lambda: gam.fit(3 * X, y),
        lambda: gam.gridsearch(X, y, lam=[0.1, 10], progress=False),
        lambda: gam.set_params(n_splines=12).fit(X, y),
        lambda: gam.fit_fs(X, y),
    ):
        gam.predict(X[:2])
        gam.partial_dependence(0, X[:2])
        refit()
        assert_fresh(gam, X)


def test_parameters_set_after_the_fit_wait_for_the_next_one(data):
    """The new spline order was read with the old coefficients."""
    X, y = data
    gam = LinearGAM(s(0) + s(1)).fit(X, y)
    before = gam.predict(X)
    gam.set_params(spline_order=2)
    np.testing.assert_array_equal(gam.predict(X), before)


def test_the_design_is_not_pickled(data):
    X, y = data
    gam = model().fit(X, y)
    size = len(pickle.dumps(gam))
    expected = gam.predict(X)
    assert len(pickle.dumps(gam)) == size
    np.testing.assert_array_equal(pickle.loads(pickle.dumps(gam)).predict(X), expected)


def test_threads_share_a_fitted_model(data):
    X, y = data
    gam = model().fit(X, y)
    expected = pickle.loads(pickle.dumps(gam)).predict(X)
    with ThreadPoolExecutor(8) as pool:
        rows = list(pool.map(lambda i: gam.predict(X[i : i + 1])[0], range(N)))
    np.testing.assert_array_equal(rows, expected)
