"""X2 track tests: sum-to-zero identifiability constraints (#530, #24).

Ground truth: spline and factor terms overlap the intercept - the model
matrix is rank-deficient by the constant direction. Pre-X2, the
sqrt(EPS) ridge made the fit well-posed but left the confounded
coefficient direction arbitrary, summary() printed a standing
identifiability warning, and the intercept was not testable (X1b's
1.0 sentinel).

Shipped fix (Wood 2006 pg 164/A.5, Wood 2017): sum-to-zero constraints
by construction. Standalone s()/f() terms reparametrize their basis
through the sparse pivot-absorption null basis of the constant
function's sample-mean direction (n_coefs - 1 columns, penalty
conjugated Z' P Z). te() terms carry ONE tensor-level constraint (the
kron of the marginal constant directions) with ALL marginals on the
raw basis - per-marginal constraints would remove the main effects
from the tensor span. Full-rank model matrix, identified intercept,
same function space minus exactly the constant.
"""

import numpy as np
import pytest
from pathlib import Path

from origam import LinearGAM, f, l, s, te
from origam.datasets import wage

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
    tensor-level constraint removes exactly the constant direction,
    preserving the main effects); (b) a tensor with a constrained
    marginal keeps ALL marginals on the raw basis (structural: the
    suppression flags set, no marginal transforms) and the constrained
    marginal's monotonicity is enforced across the whole x0 domain (the
    round-1 per-marginal flip was pivot-dependent - a single x0 slice
    can miss it entirely)."""
    from origam import te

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
    tensor_term = gam_c.terms[0]
    for marginal in tensor_term._terms:
        assert getattr(marginal, "_suppress_sum_to_zero", False) is True, (
            "the tensor's marginals must stay on the raw basis"
        )
        assert not hasattr(marginal, "_sum_to_zero_Z_"), (
            "a marginal inside a constrained tensor must not carry its "
            "own transform"
        )
    assert getattr(tensor_term, "_sum_to_zero_Z_", None) is not None

    for x0 in (0.1, 0.3, 0.5, 0.7, 0.9):
        G = np.column_stack([np.full(40, x0), np.linspace(0, 1, 40)])
        diffs = np.diff(gam_c.predict(G))
        assert (diffs <= 1e-6).all(), (
            f"monotonicity violated/flipped at x0={x0}: max increase "
            f"{diffs.max():.3g}"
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


def test_save_load_roundtrips_preserve_transforms(tmp_path):
    """The persisted transforms must round-trip: a spline model, a
    tensor model, a tensor with a linear marginal (no transform - the
    kron is already identified), and a spline+factor model. Predictions
    before/after must be identical (coef-dim mismatches or missing
    transforms would shift or raise)."""
    rng = np.random.default_rng(14)
    n = 150
    X = np.column_stack(
        [rng.uniform(0, 1, n), rng.integers(0, 3, n).astype(float)]
    )
    y = np.sin(2 * np.pi * X[:, 0]) + 0.3 * X[:, 1] + rng.normal(0, 0.3, n)

    models = [
        LinearGAM(s(0, n_splines=8)).fit(X, y),
        LinearGAM(te(0, 1, n_splines=[6, 5])).fit(X, y),
        LinearGAM(te(s(0, n_splines=6), l(1))).fit(X, y),
        LinearGAM(s(0, n_splines=6) + f(1)).fit(X, y),
    ]
    for i, gam in enumerate(models):
        path = tmp_path / f"model_{i}.gam"
        gam.save(path)
        loaded = type(gam).load(path)
        assert np.allclose(loaded.predict(X), gam.predict(X), atol=1e-10), (
            f"round-trip predictions diverged for model {i}"
        )


def test_crafted_marginal_transform_rejected(tmp_path):
    """Load-boundary integrity: a crafted archive carrying marginal
    sum-to-zero transforms under a tensor-level transform must be
    rejected - fit-time compile guarantees that state unreachable
    (marginals of a transformed tensor are suppressed and Z-free), and
    honoring it would misalign the coefficient layout."""
    import json

    rng = np.random.default_rng(17)
    X = rng.uniform(0, 1, (120, 2))
    y = np.sin(2 * np.pi * X[:, 0]) * X[:, 1] + rng.normal(0, 0.1, 120)
    gam = LinearGAM(te(0, 1, n_splines=[6, 5])).fit(X, y)
    path = tmp_path / "crafted.gam"
    gam.save(path)

    # craft: give the tensor's marginals their own transforms on top of
    # the tensor-level one
    with np.load(path, allow_pickle=False) as data:
        payload = {k: data[k] for k in data.files}
    meta = json.loads(str(payload["meta"]))
    tensor_state = meta["term_sum_to_zero"][0]
    assert isinstance(tensor_state, dict) and "own" in tensor_state, (
        "expected the {own, marginals} tensor persistence structure"
    )
    tensor_state["marginals"] = [
        dict(tensor_state["own"]) for _ in tensor_state["marginals"]
    ]
    payload["meta"] = np.array(json.dumps(meta))

    crafted = tmp_path / "crafted.gam"
    with open(crafted, "wb") as fh:
        np.savez(fh, **payload)

    with pytest.raises(ValueError):
        LinearGAM.load(crafted)
