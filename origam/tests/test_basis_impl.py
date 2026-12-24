"""_basis_impl flag: the three evaluations of the basis agree (M3-06, #408).

"deboor" is the historical implementation and the reference here. The
"scipy" path uses scipy.interpolate.BSpline.design_matrix (C) for in-range
points and the de Boor core for extrapolated points. The default "runs"
path only computes the order + 1 non-zeros of every row.
"""

import numpy as np
import pytest

from origam import LinearGAM, s, utils
from origam.utils import b_spline_basis


def _check_equivalence(monkeypatch, x, edge_knots, **kwargs):
    monkeypatch.setattr(utils, "_basis_impl", "deboor")
    expected = b_spline_basis(x, edge_knots, **kwargs)
    monkeypatch.setattr(utils, "_basis_impl", "scipy")
    got = b_spline_basis(x, edge_knots, **kwargs)
    return np.asarray(expected.todense()), np.asarray(got.todense())


def test_scipy_path_matches_deboor_on_interpolation_region(monkeypatch):
    rng = np.random.default_rng(0)
    x = rng.uniform(0, 1, 500)
    expected, got = _check_equivalence(
        monkeypatch, x, np.array([0.0, 1.0]), n_splines=10
    )
    assert np.allclose(expected, got, rtol=1e-12, atol=1e-14)


def test_scipy_path_matches_deboor_with_extrapolation(monkeypatch):
    rng = np.random.default_rng(0)
    x = np.r_[
        rng.uniform(-0.4, 0.0, 60), rng.uniform(0, 1, 300), rng.uniform(1.0, 1.4, 60)
    ]
    expected, got = _check_equivalence(
        monkeypatch, x, np.array([0.0, 1.0]), n_splines=10, periodic=False
    )
    assert np.allclose(expected, got, rtol=1e-12, atol=1e-14)


def test_scipy_path_row_placement_mixed_range_unsorted(monkeypatch):
    """Exterior points before interior points must not scramble rows
    (review round 1: interior COO rows were never remapped)."""
    x = np.array([2.0, 0.5, -0.5, 0.25, 1.5])
    expected, got = _check_equivalence(
        monkeypatch, x, np.array([0.0, 1.0]), n_splines=10, periodic=False
    )
    assert np.allclose(expected, got, rtol=1e-12, atol=1e-14)


def test_scipy_path_row_placement_periodic_sliver(monkeypatch):
    """A wrapped point just past 1 is exterior even for periodic bases."""
    x = np.array([1.0 + 5e-10, 0.5, 0.25])
    expected, got = _check_equivalence(
        monkeypatch, x, np.array([0.0, 1.0]), n_splines=10, periodic=True
    )
    assert expected.shape == got.shape
    assert np.allclose(expected, got, rtol=1e-12, atol=1e-14)


def test_scipy_path_matches_deboor_periodic(monkeypatch):
    rng = np.random.default_rng(0)
    x = rng.uniform(0, 1, 400)
    expected, got = _check_equivalence(
        monkeypatch, x, np.array([0.0, 1.0]), n_splines=10, periodic=True
    )
    assert np.allclose(expected, got, rtol=1e-12, atol=1e-14)


def test_scipy_path_lower_order(monkeypatch):
    rng = np.random.default_rng(0)
    x = rng.uniform(0, 1, 200)
    expected, got = _check_equivalence(
        monkeypatch, x, np.array([0.0, 1.0]), n_splines=8, spline_order=2
    )
    assert np.allclose(expected, got, rtol=1e-12, atol=1e-14)


def test_scipy_path_fit_equivalence(monkeypatch):
    """A fit on the scipy basis must match the de Boor fit. Fits use a
    tight tol so both solvers fully converge: the remaining difference
    is basis-evaluation precision amplified by the solve conditioning."""
    rng = np.random.default_rng(0)
    X = rng.uniform(0, 1, (600, 2))
    y = np.sin(2 * np.pi * X).sum(axis=1) + rng.normal(0, 0.1, 600)

    monkeypatch.setattr(utils, "_basis_impl", "deboor")
    a = LinearGAM(s(0) + s(1), lam=5.0, tol=1e-12).fit(X, y)
    monkeypatch.setattr(utils, "_basis_impl", "scipy")
    b = LinearGAM(s(0) + s(1), lam=5.0, tol=1e-12).fit(X, y)

    # the two bases agree to ~1e-12 (global relative); the solve amplifies
    # that by the problem conditioning, so the converged coefficients and
    # predictions agree to ~1e-8 global-relative - asserted here rather
    # than elementwise, where near-zero components would dominate
    coef_scale = max(float(np.max(np.abs(a.coef_))), 1e-300)
    assert np.max(np.abs(a.coef_ - b.coef_)) / coef_scale < 1e-6
    pred_a, pred_b = a.predict(X), b.predict(X)
    pred_scale = max(float(np.max(np.abs(pred_a))), 1e-300)
    assert np.max(np.abs(pred_a - pred_b)) / pred_scale < 1e-6


@pytest.mark.parametrize("periodic", [False, True])
@pytest.mark.parametrize("order", range(6))
def test_runs_match_deboor(order, periodic):
    rng = np.random.default_rng(order)
    knots = np.array([-2.0, 3.0])
    x = np.r_[knots, np.linspace(-2, 3, 13), rng.uniform(-4, 5, 400)]
    kwargs = {"n_splines": 12, "spline_order": order, "periodic": periodic}
    expected = b_spline_basis(x, knots, impl="deboor", **kwargs)
    got = b_spline_basis(x, knots, impl="runs", **kwargs)
    assert got.shape == expected.shape
    assert got.indices.dtype == np.int32
    assert got.indptr.dtype == np.int32
    np.testing.assert_allclose(got.toarray(), expected.toarray(), atol=1e-12)


def test_unknown_impl_raises():
    with pytest.raises(ValueError, match="basis implementation"):
        b_spline_basis(np.linspace(0, 1, 10), np.array([0.0, 1.0]), impl="torch")


def test_empty_input_returns_empty_basis(monkeypatch):
    """b_spline_basis([]) must return an (0, m) basis, not crash on the
    assembly (post-m3 follow-up; unreachable via fit, which validates
    sample counts)."""
    for impl in ("runs", "deboor", "scipy"):
        monkeypatch.setattr(utils, "_basis_impl", impl)
        for periodic in (True, False):
            basis = b_spline_basis(
                np.array([]), np.array([0.0, 1.0]), n_splines=10, periodic=periodic
            )
            assert basis.shape == (0, 10)


def test_scipy_path_actually_uses_design_matrix(monkeypatch):
    """The flag must be consumed: design_matrix runs only on the scipy path."""
    from scipy.interpolate import BSpline

    calls = []
    original = BSpline.design_matrix

    def spy(*args, **kwargs):
        calls.append(1)
        return original(*args, **kwargs)

    monkeypatch.setattr(BSpline, "design_matrix", staticmethod(spy))

    x = np.linspace(0, 1, 100)
    monkeypatch.setattr(utils, "_basis_impl", "deboor")
    b_spline_basis(x, np.array([0.0, 1.0]), n_splines=10)
    assert calls == []

    monkeypatch.setattr(utils, "_basis_impl", "scipy")
    b_spline_basis(x, np.array([0.0, 1.0]), n_splines=10)
    assert len(calls) == 1
