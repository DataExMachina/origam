"""X2 track tests: sum-to-zero identifiability constraints (#530, #24).

Ground truth: spline and factor terms overlap the intercept - the model
matrix is rank-deficient by the constant direction. Today the sqrt(EPS)
ridge makes the fit well-posed but leaves the confounded coefficient
direction arbitrary, summary() prints a standing identifiability
warning, and the intercept is not testable (X1b's 1.0 sentinel).

Shipped fix (Wood 2006 pg 164/A.5, Wood 2017): sum-to-zero constraints
by construction - each spline-family term's basis is reparametrized
through the orthonormal null basis of the mean direction (B -> B Z,
n_coefs - 1 columns, penalty conjugated Z' P Z). Full-rank model
matrix, identified intercept, same function space.
"""

import numpy as np
import pytest
from pathlib import Path

from pygam import LinearGAM, f, l, s
from pygam.datasets import wage

_X2_REFERENCE = Path(__file__).parent / "data" / "x2_prediction_reference.npz"


def test_modelmat_full_rank_and_no_identifiability_warning(capsys):
    """RED-1 (#530): a fitted spline model's model matrix is full rank,
    and summary() no longer prints the standing identifiability
    warning."""
    rng = np.random.default_rng(3)
    X = rng.uniform(0, 1, (200, 1))
    y = np.sin(2 * np.pi * X[:, 0]) + rng.normal(0, 0.3, 200)
    gam = LinearGAM(s(0, n_splines=10, lam=0.6)).fit(X, y)
    mm = gam._modelmat(X)
    rank = np.linalg.matrix_rank(np.asarray(mm.todense()) if hasattr(mm, "todense") else mm)
    assert rank == mm.shape[1], f"model matrix rank {rank} < {mm.shape[1]}"
    gam.summary()
    out = capsys.readouterr().out
    assert "identifiability" not in out, "standing identifiability warning still printed"


def test_predictions_match_pre_x2_reference():
    """RED-2: the reparametrization spans the same function space - the
    constrained fit reproduces the pre-X2 implementation's predictions
    on the same fixture (frozen reference npz, recorded before the
    change; the constant direction is absorbed by the intercept either
    way, so only the sqrt(EPS) treatment of that direction differs)."""
    ref = np.load(_X2_REFERENCE)
    gam = LinearGAM(s(0, n_splines=10, lam=0.6)).fit(ref["X"], ref["y"])
    pred = gam.predict(ref["X"])
    assert np.allclose(pred, ref["pred"], atol=1e-6), np.abs(
        pred - ref["pred"]
    ).max()


def test_factor_term_full_rank():
    """RED-1b: a factor term under sum-to-zero deviation coding leaves
    the model matrix full rank (dummy coding kept a baseline level and
    stayed confounded with the intercept)."""
    rng = np.random.default_rng(6)
    X = np.column_stack([rng.uniform(0, 1, 150), rng.integers(0, 3, 150).astype(float)])
    y = 2 * X[:, 0] + 0.1 * X[:, 1] + rng.normal(0, 1.0, 150)
    gam = LinearGAM(l(0) + f(1), lam=0).fit(X, y)
    mm = gam._modelmat(X)
    rank = np.linalg.matrix_rank(np.asarray(mm.todense()) if hasattr(mm, "todense") else mm)
    assert rank == mm.shape[1], f"model matrix rank {rank} < {mm.shape[1]}"


def test_intercept_is_testable():
    """RED-3: with the spline constrained to sum-to-zero, the intercept
    is identified and gets a real Wald p-value (not the X1b 1.0
    sentinel)."""
    rng = np.random.default_rng(5)
    X = rng.uniform(0, 1, (200, 1))
    y = 3.0 + rng.normal(0, 0.5, 200)  # strong intercept, no shape
    gam = LinearGAM(s(0, n_splines=10, lam=0.6)).fit(X, y)
    p_intercept = gam.statistics_["p_values"][-1]
    assert p_intercept != 1.0, (
        "intercept still untestable (the X1b sentinel) - the spline "
        "constant direction is not constrained away"
    )
    assert np.isfinite(p_intercept)
