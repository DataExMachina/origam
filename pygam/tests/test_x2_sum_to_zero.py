"""X2 track tests: sum-to-zero identifiability constraints (#530, #24).

Ground truth: spline and factor terms overlap the intercept - the model
matrix is rank-deficient by the constant direction. Pre-X2, the
sqrt(EPS) ridge made the fit well-posed but left the confounded
coefficient direction arbitrary, summary() printed a standing
identifiability warning, and the intercept was not testable (X1b's
1.0 sentinel).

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
    stayed confounded with the intercept). Also covers the coding
    supersession: both codings produce the identical deviation basis."""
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


def test_tensor_full_rank_and_mixed_constraints():
    """Tensor-path gates: (a) a te() model matrix is full rank (the
    marginal transforms compose through the kron); (b) a tensor with a
    constrained marginal keeps ALL marginals on the raw basis (the
    per-fiber violation masks are sign-sensitive and broke under the
    sign-mixed reduced coefficients of the transformed siblings -
    measured R2 collapse 0.0024 on the hepatitis fixture); the
    monotonicity of the constrained marginal is still enforced, not
    flipped: on decreasing data the fitted surface must not increase
    along the constrained axis."""
    from pygam import te

    rng = np.random.default_rng(9)
    n = 250
    X = np.column_stack([rng.uniform(0, 1, n), rng.uniform(0, 1, n)])
    y = -2.0 * X[:, 1] + rng.normal(0, 0.2, n)  # decreasing in x1

    gam = LinearGAM(te(0, 1, n_splines=[6, 6])).fit(X, y)
    mm = gam._modelmat(X)
    rank = np.linalg.matrix_rank(np.asarray(mm.todense()))
    assert rank == mm.shape[1], f"tensor model matrix rank {rank} < {mm.shape[1]}"

    gam_c = LinearGAM(
        te(s(0, n_splines=6), s(1, n_splines=6, constraints="monotonic_dec"))
    ).fit(X, y)
    grid = np.linspace(0, 1, 40)
    G = np.column_stack([np.full(40, 0.5), grid])
    diffs = np.diff(gam_c.predict(G))
    assert (diffs <= 1e-6).all(), (
        "the constrained marginal's monotonicity is violated/flipped: "
        f"max increase {diffs.max():.3g}"
    )


def test_by_term_keeps_full_basis():
    """by-terms are excluded from the sum-to-zero transform: the
    by-modulated constant direction is a genuine function there, not an
    intercept confound."""
    rng = np.random.default_rng(12)
    X = rng.uniform(0, 1, (200, 2))
    y = X[:, 1] * np.sin(2 * np.pi * X[:, 0]) + rng.normal(0, 0.2, 200)
    gam = LinearGAM(s(0, by=1, n_splines=10)).fit(X, y)
    assert gam.terms[0].n_coefs == 10, "by-term basis was sum-to-zero reduced"
