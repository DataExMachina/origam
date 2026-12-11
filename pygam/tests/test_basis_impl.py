"""_basis_impl flag: scipy BSpline.design_matrix path (M3-06, #408).

The default "deboor" implementation is unchanged. The "scipy" path uses
scipy.interpolate.BSpline.design_matrix (C) for in-range points and the
de Boor core for extrapolated points, so outputs are equivalent on the
interpolation region and extrapolation behaves identically.
"""

import numpy as np
import pytest

from pygam import LinearGAM, s
from pygam import utils
from pygam.utils import b_spline_basis


def _check_equivalence(x, edge_knots, **kwargs):
    utils._basis_impl = "deboor"
    expected = b_spline_basis(x, edge_knots, **kwargs)
    utils._basis_impl = "scipy"
    got = b_spline_basis(x, edge_knots, **kwargs)
    utils._basis_impl = "deboor"
    return expected, got


def test_scipy_path_matches_deboor_on_interpolation_region():
    rng = np.random.default_rng(0)
    x = rng.uniform(0, 1, 500)
    edge_knots = np.array([0.0, 1.0])
    expected, got = _check_equivalence(x, edge_knots, n_splines=10)
    expected, got = np.asarray(expected.todense()), np.asarray(got.todense())
    assert np.allclose(expected, got, rtol=1e-12, atol=1e-14)
    # the two implementations must agree to near machine precision
    denom = np.max(np.abs(expected)) or 1.0
    assert np.max(np.abs(expected - got)) / denom < 1e-12


def test_scipy_path_matches_deboor_with_extrapolation():
    rng = np.random.default_rng(0)
    x = np.r_[rng.uniform(-0.4, 0.0, 60), rng.uniform(0, 1, 300), rng.uniform(1.0, 1.4, 60)]
    edge_knots = np.array([0.0, 1.0])
    expected, got = _check_equivalence(x, edge_knots, n_splines=10)
    expected, got = np.asarray(expected.todense()), np.asarray(got.todense())
    assert np.allclose(expected, got, rtol=1e-12, atol=1e-14)


def test_scipy_path_matches_deboor_periodic():
    rng = np.random.default_rng(0)
    x = rng.uniform(0, 1, 400)
    edge_knots = np.array([0.0, 1.0])
    expected, got = _check_equivalence(x, edge_knots, n_splines=10, periodic=True)
    expected, got = np.asarray(expected.todense()), np.asarray(got.todense())
    assert np.allclose(expected, got, rtol=1e-12, atol=1e-14)


def test_scipy_path_lower_order():
    rng = np.random.default_rng(0)
    x = rng.uniform(0, 1, 200)
    expected, got = _check_equivalence(x, np.array([0.0, 1.0]), n_splines=8, spline_order=2)
    expected, got = np.asarray(expected.todense()), np.asarray(got.todense())
    assert np.allclose(expected, got, rtol=1e-12, atol=1e-14)


def test_scipy_path_fit_equivalence():
    """A fit on the scipy basis must match the de Boor fit. Fits use a
    tight tol so both solvers fully converge: the remaining difference
    is basis-evaluation precision (~1e-10), not solver noise."""
    rng = np.random.default_rng(0)
    X = rng.uniform(0, 1, (600, 2))
    y = np.sin(2 * np.pi * X).sum(axis=1) + rng.normal(0, 0.1, 600)

    utils._basis_impl = "deboor"
    a = LinearGAM(s(0) + s(1), lam=5.0, tol=1e-12).fit(X, y)
    utils._basis_impl = "scipy"
    b = LinearGAM(s(0) + s(1), lam=5.0, tol=1e-12).fit(X, y)
    utils._basis_impl = "deboor"

    # the two bases agree to ~1e-12 (global relative); the solve amplifies
    # that by the problem conditioning, so the converged coefficients and
    # predictions agree to ~1e-8 global-relative - asserted here rather
    # than elementwise, where near-zero components would dominate
    coef_scale = max(float(np.max(np.abs(a.coef_))), 1e-300)
    assert np.max(np.abs(a.coef_ - b.coef_)) / coef_scale < 1e-6
    pred_a, pred_b = a.predict(X), b.predict(X)
    pred_scale = max(float(np.max(np.abs(pred_a))), 1e-300)
    assert np.max(np.abs(pred_a - pred_b)) / pred_scale < 1e-6


def test_unknown_impl_raises():
    with pytest.raises(ValueError, match="basis implementation"):
        b_spline_basis(np.linspace(0, 1, 10), np.array([0.0, 1.0]), impl="torch")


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
    utils._basis_impl = "deboor"
    b_spline_basis(x, np.array([0.0, 1.0]), n_splines=10)
    assert calls == []

    utils._basis_impl = "scipy"
    b_spline_basis(x, np.array([0.0, 1.0]), n_splines=10)
    utils._basis_impl = "deboor"
    assert len(calls) == 1
