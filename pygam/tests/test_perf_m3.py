"""M3 performance regression tests (M3-01, #575).

Memory bounds are deterministic: they assert on allocation sizes
(bytes per sample), never on timings.
"""

import tracemalloc

import numpy as np

from pygam import LinearGAM, s
from pygam.pygam import _edof_per_coef_from_svd


def _terms(n_features=8, n_splines=20):
    terms = s(0, n_splines=n_splines)
    for i in range(1, n_features):
        terms = terms + s(i, n_splines=n_splines)
    return terms


def _fit_peak(n, n_features=8, n_splines=20):
    rng = np.random.default_rng(0)
    X = rng.uniform(0, 1, (n, n_features))
    y = np.sin(2 * np.pi * X).sum(axis=1) + rng.normal(0, 0.1, n)
    tracemalloc.start()
    LinearGAM(_terms(n_features, n_splines)).fit(X, y)
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    return peak


def test_pirls_per_sample_memory_bound():
    """_pirls must not materialize the m x n coefficient map B (#575).

    The old path allocated ~7.7 n-scaled float64 arrays per sample
    (model matrix chain, WB, Q, B, ...). Removing B must bring the
    per-sample slope under 9200 B (measured 9868 before, ~8580 after).
    """
    p1 = _fit_peak(40_000)
    p2 = _fit_peak(80_000)
    slope = (p2 - p1) / 40_000
    assert slope < 9200, f"fit memory slope is {slope:.0f} B/sample"


def test_edof_per_coef_helper_equivalent_and_flat():
    """diag(V (U1'U1) V') without any m x m product (#575)."""
    rng = np.random.default_rng(0)
    m, k = 3000, 300
    U1_full = rng.normal(0, 1, (k, m))
    V = rng.normal(0, 1, (m, m))

    expected = np.diagonal(V.dot(U1_full.T).dot(U1_full).dot(V.T))
    tracemalloc.start()
    got = _edof_per_coef_from_svd(U1_full, V)
    _, peak_new = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    tracemalloc.start()
    np.diagonal(V.dot(U1_full.T).dot(U1_full).dot(V.T))
    _, peak_old = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    assert np.allclose(got, expected, rtol=1e-10)
    assert peak_new * 2 <= peak_old, (
        f"helper peaked at {peak_new / 1e6:.0f} MB vs {peak_old / 1e6:.0f} MB naive"
    )


def test_confidence_intervals_memory_bound():
    """_get_quantiles must not densify the model matrix twice (#575).

    Old path allocated ~2 n x m dense arrays per sample (the product
    plus a second toarray, ~3000 B/sample); dropping the toarray must
    bring the per-sample slope under 2300 B.
    """
    rng = np.random.default_rng(0)
    peaks = {}
    for n in (60_000, 100_000):
        X = rng.uniform(0, 1, (n, 8))
        y = np.sin(2 * np.pi * X).sum(axis=1) + rng.normal(0, 0.1, n)
        gam = LinearGAM(_terms()).fit(X, y)
        tracemalloc.start()
        gam.confidence_intervals(X, width=0.95)
        _, peak = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        peaks[n] = peak

    slope = (peaks[100_000] - peaks[60_000]) / 40_000
    assert slope < 2300, f"confidence_intervals memory slope is {slope:.0f} B/sample"


def test_golden_pirls_statistics():
    """Safety net: PIRLS statistics stay pinned at rtol 1e-10 across
    refactors of the same solver.

    Provenance: the fixture was ORIGINALLY generated from the
    pre-optimization (pre-M3) code and re-recorded at M5 from the
    sparse-core solver, because M5 replaces the factorization by
    design (commit "feat(solver): sparse normal-equations core").
    Against the original pre-M5 draw the M5 solver differs by up to
    1.1e-3 relative on coef_ (lam=0.6/gamma=1.4 fixture): the PIRLS
    convergence-floor endpoint mechanism - the loop stops at
    diff < tol=1e-4 and the endpoint inherits that tolerance through
    the contraction rate - the same mechanism documented in
    golden_harness._TOLERANCE_POLICY. edof/edof_per_coef/scale/GCV
    agree with the original draw to <= 1.3e-11; coef_/cov/se carry the
    endpoint noise. The pre-M5 fixture remains recoverable from git
    history.
    """
    data = np.load("pygam/tests/m3_golden_pirls.npz")
    X, y = data["x"], data["y"]
    terms = s(0) + s(1) + s(2)
    for tag, lam in (("a", 0.6), ("b", 100.0)):
        gam = LinearGAM(terms, lam=lam).fit(X, y)
        assert np.allclose(gam.coef_, data[f"coef_{tag}"], rtol=1e-10)
        assert np.allclose(gam.statistics_["cov"], data[f"cov_{tag}"], rtol=1e-10)
        assert np.allclose(gam.statistics_["se"], data[f"se_{tag}"], rtol=1e-10)
        assert np.allclose(
            gam.statistics_["edof_per_coef"], data[f"edof_pc_{tag}"], rtol=1e-10
        )
        assert np.isclose(gam.statistics_["edof"], data[f"edof_{tag}"], rtol=1e-10)
        assert np.isclose(gam.statistics_["scale"], data[f"scale_{tag}"], rtol=1e-10)
        assert np.isclose(gam.statistics_["GCV"], data[f"gcv_{tag}"], rtol=1e-10)
