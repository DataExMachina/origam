"""Sparse-core solve tests (M5).

The sparse core replaces the per-iteration dense QR+SVD solve of PIRLS
with the m×m normal equations A = X'W²X + penalty, solved through a
symmetric eigendecomposition with the #25 singular-value mask
translated to the eigenvalue cutoff (lambda <= lambda_max * EPS). The
covariance/edof statistics do not live in the core: they route through
``GAM._legacy_stats`` (the QR square-root route) because an explicit N
loses them on ill-conditioned fits.

The oracle in these tests is the legacy path itself: QR of the
weighted design, SVD of the stacked [R; E] system, and the V/U1
formulas. Both paths solve the same normal equations in exact
arithmetic.
"""

import numpy as np

from origam import s
from origam.sparse_core import solve_normal_equations

EPS = np.finfo(np.float64).eps


def _legacy_oracle(X, w, penalty, z):
    """Legacy dense reference: QR of (W X) + SVD of the stacked system.

    Returns coef, edof_per_coef, cov_base exactly as the pre-M5 PIRLS
    iteration computed them (Gram forms, #25 mask on d).
    """
    n, m = X.shape
    WB = X * w[:, None]
    Q, R = np.linalg.qr(WB)
    pen_eff = penalty + np.eye(m) * np.sqrt(EPS)
    try:
        E = np.linalg.cholesky(pen_eff).T  # upper, E'E = pen_eff
    except np.linalg.LinAlgError:
        # rank-deficient penalty: any factor with E'E = pen_eff shares
        # the stacked spectrum, so a symmetric PSD root is equivalent
        lam_p, V_p = np.linalg.eigh(pen_eff)
        E = V_p * np.sqrt(np.clip(lam_p, 0.0, None))
    U, d, Vt = np.linalg.svd(np.vstack([R, E]), full_matrices=False)
    d_inv = np.divide(1.0, d, out=np.zeros_like(d), where=d > d.max() * np.sqrt(EPS))
    U1 = U[:m, :m]
    A1 = Vt.T * d_inv
    coef = A1.dot(U1.T.dot(Q.T.dot(w * z))).flatten()
    edof_per_coef = np.diagonal(Vt.T.dot(U1.T.dot(U1)).dot(Vt))
    cov_base = A1.dot(U1.T.dot(U1)).dot(A1.T)
    return coef, edof_per_coef, cov_base


def _gam_like_system(seed=0, m=14, degenerate=False):
    """Ill-conditioned system shaped like GAM normal equations.

    Polynomial basis (cond ~1e7) + a small second-difference penalty +
    the sqrt(EPS) ridge gives cond(A) ~1e10, the regime where the
    naive sandwich covariance loses the cov diagonal sign.
    """
    rng = np.random.default_rng(seed)
    x = np.linspace(0, 1, 400)
    X = np.column_stack([x**k for k in range(m)])
    w = rng.uniform(0.5, 2.0, len(x))
    D = np.diff(np.eye(m), 2, axis=0)
    penalty = D.T @ D * 1e-3
    z = rng.normal(0, 1, len(x))
    if degenerate:
        X = np.column_stack([X, X[:, 0]])  # duplicated column
        D = np.diff(np.eye(m + 1), 2, axis=0)
        penalty = D.T @ D * 1e-3
    A = X.T @ (w[:, None] ** 2 * X) + penalty + np.eye(X.shape[1]) * np.sqrt(EPS)
    rhs = X.T @ (w**2 * z)
    return X, w, penalty, z, A, rhs


def test_solve_matches_dense_reference():
    """Well-conditioned sanity: the core matches a direct dense solve."""
    X, w, penalty, z, A, rhs = _gam_like_system(seed=1, m=6)
    expected = np.linalg.solve(A, rhs)
    coef = solve_normal_equations(A, rhs)
    assert np.allclose(coef, expected, rtol=1e-8)


def test_solve_matches_legacy_svd_oracle():
    """coef must reproduce the legacy QR+SVD path on an ill-conditioned
    system (cond(A) ~1e10), including the #25 mask semantics through
    the eigenvalue cutoff."""
    X, w, penalty, z, A, rhs = _gam_like_system(seed=3)
    coef_leg, _, _ = _legacy_oracle(X, w, penalty, z)

    coef = solve_normal_equations(A, rhs)
    assert np.allclose(coef, coef_leg, rtol=1e-8)


def test_solve_does_not_depend_on_the_units():
    """Features in other units: the same solution, in the inverse units. The
    raw spectrum then spans 36 decades, and the mask used to eat most of it."""
    *_, A, rhs = _gam_like_system(seed=3)
    units = 10.0 ** np.linspace(-9, 9, len(rhs))
    coef = solve_normal_equations(A * units * units[:, None], rhs * units)
    assert np.allclose(coef * units, solve_normal_equations(A, rhs), rtol=1e-5)


def test_near_degenerate_with_ridge_matches_oracle():
    """A rank-deficient design with the production sqrt(EPS) ridge (the
    regime _pirls actually builds) must match the legacy oracle: A is
    PD through the ridge, and both paths invert the same system."""
    X, w, penalty, z, A, rhs = _gam_like_system(seed=7, degenerate=True)
    coef_leg, _, _ = _legacy_oracle(X, w, penalty, z)

    coef = solve_normal_equations(A, rhs)
    assert np.allclose(coef, coef_leg, rtol=1e-5)


def test_non_finite_input_returns_none():
    """Non-finite A must return None (the caller engages the legacy
    fallback rung), not raise."""
    A = np.array([[np.nan, 0.0], [0.0, 1.0]])
    assert solve_normal_equations(A, np.zeros(2)) is None


def test_indefinite_matrix_returns_none():
    """A genuinely indefinite spectrum (min << -lambda_max*EPS) must
    return None so the caller engages the legacy fallback rung (whose
    cholesky owns the l2-escalation semantics); eps-noise negatives
    within the mask cutoff stay masked."""
    A = np.diag([1.0, -1.0, 2.0])
    assert solve_normal_equations(A, np.ones(3)) is None


def test_rank_deficient_solve_emits_no_runtime_warnings():
    """The masked inverses must use the where=/out= idiom: eager
    division on the full spectrum warns on masked entries and crashes
    np.seterr(all='raise') consumers (review round 1)."""
    N = np.diag([1.0, 0.0])
    A = N.copy()  # exactly singular: lam = [0, 1], both masked entries
    with np.errstate(all="raise"):
        coef = solve_normal_equations(A, np.ones(2))
    assert coef is not None
    assert np.isfinite(coef).all()


def test_pirls_fallback_rung_matches_primary(monkeypatch):
    """The legacy dense QR+SVD rung must remain a working fallback:
    forcing the sparse core to return None reproduces the primary fit
    within the PIRLS convergence floor (review round 1: the ladder had
    no integration test)."""
    import origam.origam as pg
    from origam import LinearGAM, s

    rng = np.random.default_rng(0)
    X = rng.uniform(0, 1, (300, 2))
    y = np.sin(2 * np.pi * X).sum(axis=1) + rng.normal(0, 0.1, 300)

    primary = LinearGAM(s(0) + s(1)).fit(X, y)
    monkeypatch.setattr(pg, "solve_normal_equations", lambda *a, **k: None)
    fallback = LinearGAM(s(0) + s(1)).fit(X, y)
    monkeypatch.undo()

    # measured endpoint drift for this fixture: 2.1e-7 max abs
    assert np.allclose(primary.coef_, fallback.coef_, rtol=1e-5, atol=1e-6)


def test_legacy_stats_qr_transient_bounded():
    """The stats QR runs a single np.linalg.qr on the full weighted
    design (one QR per fit).

    The earlier block-accumulated QR (one QR per row block) was reverted:
    under macOS Accelerate it corrupts the heap when fits repeat
    (gridsearch) - a layout-sensitive segfault in the LAPACK QR that a
    single QR/fit stays under (A/B against test_gridsearch_memory:
    blocked 3/3 crash, one-shot 0/4). The transient is therefore the n×m
    dense design plus the QR's internal/output copies (~3x measured) - the
    documented F1
    memory trade-off (docs/benchmarks-baseline.md): stability over the
    chunked memory win. Measured ~99 MB at n=1e5, m=40 (n*m*8 = 32 MB
    dense). The bound below only catches a super-linear (n²) or
    repeated-materialization regression; it accepts the dense transient.
    """
    import tracemalloc

    import scipy.sparse as sp

    from origam import LinearGAM

    n, m = 100_000, 40
    mm = sp.random(n, m, density=0.05, format="csr", random_state=0)
    W = sp.eye(n, format="csr")
    E = np.eye(m) * 0.01
    mask = np.ones(n, dtype=bool)

    gam = LinearGAM(s(0, n_splines=m - 1))  # method carrier, unfitted
    tracemalloc.start()
    edof, cov, _, confounds = gam._legacy_stats(E, W, mm, mask, m, n)
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    assert edof.shape == (m,)
    assert cov.shape == (m, m)
    # dense random design: no structural confound for any term
    assert all(c is None for c in confounds)
    # one-shot QR transient ~99 MB (32 MB dense x ~3); the 160 MB bound
    # trips at a second full ~3x chain (~198 MB), guarding the
    # super-linear/repeated-chain regression while accepting the dense
    # transient that the Accelerate-crash fix reintroduced
    assert peak < 160_000_000


def test_normal_log_link_se_matches_legacy_oracle(monkeypatch):
    """F1 (post-M5 review): on ill-conditioned GLM fits the explicitly
    formed normal matrix N = X'W'W X is corrupted in float64 (its
    spectrum dips negative; cond(A) ~ 5.5e10 on this fixture), and the
    Gram-square covariance amplified that noise ~19x on the intercept
    se. The statistics therefore route unconditionally through the
    legacy QR square-root route (GAM._legacy_stats). Measured before
    the fix: 236% se drift (intercept 0.540 vs 0.0282)."""
    import origam.origam as pg
    from origam.tests.golden_harness import SCENARIOS, _seed_for

    scen = next(s for s in SCENARIOS if s["name"] == "normal_log_link")
    rng = np.random.default_rng(_seed_for(scen))
    X = scen["x_fn"](rng)
    y = scen["y_fn"](rng, X)

    primary = scen["factory"]().fit(X, y)
    monkeypatch.setattr(pg, "solve_normal_equations", lambda *a, **k: None)
    legacy = scen["factory"]().fit(X, y)
    monkeypatch.undo()

    assert np.allclose(
        primary.statistics_["se"],
        legacy.statistics_["se"],
        rtol=1e-6,
        atol=1e-8,
    )
    assert np.allclose(
        primary.statistics_["cov"],
        legacy.statistics_["cov"],
        rtol=1e-6,
        atol=1e-10,
    )


def test_singular_system_returns_finite_consistent_solve():
    """A exactly singular (ridge stripped): the masked pseudoinverse
    must return a finite solution that is exact on the determined
    subspace - never None, never inf/nan (#25)."""
    X, w, penalty, z, A, rhs = _gam_like_system(seed=7, degenerate=True)
    A_raw = A - np.eye(A.shape[0]) * np.sqrt(EPS)

    result = solve_normal_equations(A_raw, rhs)
    assert result is not None
    coef = result
    assert np.isfinite(coef).all()
    residual = np.linalg.norm(A_raw @ coef - rhs)
    assert residual <= 1e-6 * max(np.linalg.norm(rhs), 1.0)
