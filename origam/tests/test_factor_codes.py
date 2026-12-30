"""Category codes are names: they need not follow each other.

The range of the codes used to be cut into as many equal bins as there are
levels. With the codes 0, 1, 2 and 10, the first three shared a bin, hence one
effect: 16.9 for true means of 10, 15 and 25, without a warning.
"""

import json
import pickle

import numpy as np
import pytest

from origam import LinearGAM, f, s, te

MEANS = np.array([10.0, 15.0, 25.0, 5.0])


def data(codes, n=800):
    """The same four groups, whatever they are called."""
    rng = np.random.default_rng(0)
    group = rng.integers(0, 4, n)
    X = np.column_stack([rng.uniform(size=n), np.asarray(codes, dtype=float)[group]])
    return X, MEANS[group] + rng.normal(size=n)


GAPS = [
    [0, 1, 2, 10],
    [1, 2, 3, 100],
    [38, 69, 74, 75],
    [-1, 0, 7, 8],
    [0.5, 1, 1.5, 9],
]


@pytest.mark.parametrize("codes", GAPS, ids=str)
def test_the_codes_play_no_part_in_the_fit(codes):
    X, y = data([0, 1, 2, 3])
    expected = LinearGAM(f(1) + s(0, n_splines=6)).fit(X, y).predict(X)
    X, y = data(codes)
    gam = LinearGAM(f(1) + s(0, n_splines=6)).fit(X, y)
    np.testing.assert_allclose(gam.predict(X), expected)
    np.testing.assert_allclose(gam.lpmatrix(X) @ gam.coef_, expected)
    groups = [gam.predict(X)[X[:, 1] == code].mean() for code in codes]
    np.testing.assert_allclose(groups, MEANS, atol=0.3)


def test_the_codes_play_no_part_in_a_tensor():
    terms = te(s(0, n_splines=5), f(1))
    X, y = data([0, 1, 2, 3])
    expected = LinearGAM(terms).fit(X, y).predict(X)
    X, y = data([2, 3, 5, 20])
    np.testing.assert_allclose(LinearGAM(terms).fit(X, y).predict(X), expected)


@pytest.mark.parametrize("code", [2, 1.4, 5])
@pytest.mark.parametrize("terms", [f(1), te(s(0, n_splines=5), f(1))], ids=str)
def test_an_unseen_category_is_refused(terms, code):
    """2 was read as 1, the category that shared its bin."""
    X, y = data([0, 1, 3, 10])
    gam = LinearGAM(terms).fit(X, y)
    new = np.array([[0.5, code]])
    for method in (gam.predict, gam.confidence_intervals, gam.lpmatrix):
        with pytest.raises(ValueError, match=rf"unseen at fit time: \[{float(code)}\]"):
            method(new)


def test_a_plot_may_fall_between_two_categories():
    X, y = data([0, 1, 3, 10])
    gam = LinearGAM(f(1)).fit(X, y)
    curve = gam.partial_dependence(0, gam.generate_X_grid(0, n=400))
    levels = gam.partial_dependence(0, np.array([[0, c] for c in (0, 1, 3, 10)]))
    np.testing.assert_allclose(np.unique(curve.round(9)), np.unique(levels.round(9)))


def test_the_levels_are_saved(tmp_path):
    X, y = data([1, 2, 3, 100])
    gam = LinearGAM(f(1)).fit(X, y)
    gam.save(tmp_path / "model.npz")
    for copy in (
        LinearGAM.load(tmp_path / "model.npz"),
        pickle.loads(pickle.dumps(gam)),
    ):
        np.testing.assert_array_equal(copy.predict(X), gam.predict(X))
        with pytest.raises(ValueError, match="unseen"):
            copy.predict([[0.5, 50]])


def test_an_archive_without_levels_still_loads(tmp_path):
    """Saved before the levels were kept: read with the bins of its fit."""
    X, y = data([0, 1, 2, 3])
    gam = LinearGAM(f(1)).fit(X, y)
    gam.save(tmp_path / "new.npz")
    with np.load(tmp_path / "new.npz") as archive:
        arrays = dict(archive)
    meta = json.loads(str(arrays["meta"]))
    assert meta["term_knots"][0].pop("levels") == [0, 1, 2, 3]
    np.savez(tmp_path / "old.npz", **{**arrays, "meta": np.array(json.dumps(meta))})
    old = LinearGAM.load(tmp_path / "old.npz")
    np.testing.assert_allclose(old.predict(X), gam.predict(X))
