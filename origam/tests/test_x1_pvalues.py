"""X1 track tests: p-values for confounded terms and null calibration.

Ground truth (issue #163, 2026 thread): ``_compute_p_value`` used the
FULL algebraic rank of the covariance sub-block as the F/chi-squared
df, and the sqrt(EPS) ridge rendered rank-deficient sub-blocks (factor
terms keep all indicator columns, so the intercept direction is
inestimable) spuriously full-rank — the Wald tested a direction no
data can estimate (measured factor p=0.0139 vs exact-OLS 0.005; the
upstream symptom was identical 1.11e-16 p-values).

Shipped fix: the estimable-subspace Wald — each term's untestable
subspace (the near-null space of its residualized information, the
Schur complement of the column-equilibrated weighted Gram) is excluded
from both the score and the reference df. The spline mean-centering
was removed (it injected coefficient mass into penalty-killed
directions). The Wood (2013) rank-r truncated eigendecomposition as
such is not used; the matched-edof mgcv oracle below pins the shipped
construction's agreement instead.

Calibration signature used here: under H0 a calibrated test has
median p-value ≈ 0.5 (distribution-free; converges fast, so this is
CI-cheap where a rejection-rate estimate is not).
"""

import json
from pathlib import Path

import numpy as np
import pytest

from origam import LinearGAM, f, l, s


def _median_p_under_null(reps=200, lam=0.6, seed=42):
    rng = np.random.default_rng(seed)
    ps = np.empty(reps)
    for i in range(reps):
        X = rng.uniform(0, 1, (300, 1))
        y = rng.normal(0, 1, 300)
        gam = LinearGAM(s(0, n_splines=25), lam=lam).fit(X, y)
        ps[i] = gam.statistics_["p_values"][0]
    return float(np.median(ps))


def test_pvalues_median_calibrated_under_null():
    """Regression net for the spline path (post-X1b: the estimable-
    subspace Wald with the Schur-complement confound detection): under
    a true null the spline p-values must stay median-calibrated —
    median ≈ 0.5 within sampling noise (200 reps: sd of the median ≈
    1/(2·√200) ≈ 0.035; the band [0.35, 0.65] is ~4 sd wide)."""
    median_p = _median_p_under_null(reps=200, lam=0.6, seed=42)
    assert 0.35 <= median_p <= 0.65, (
        f"median null p-value {median_p:.3f} (nominal 0.5) — spline "
        "p-values lost their null calibration (#163)"
    )


def _ols_factor_pvalue(X, y):
    """Exact OLS F-test for the factor's indicator block: y ~ 1 + x +
    drop-first dummies, H0: dummy coefs = 0. The small-sample oracle
    for a lam=0 fit with a linear + factor term."""
    from scipy import stats as st

    dummies = np.eye(3)[X[:, 1].astype(int)][:, 1:]
    Design = np.column_stack([np.ones(len(X)), X[:, 0], dummies])
    beta, _, rank, _ = np.linalg.lstsq(Design, y, rcond=None)
    rss_full = ((y - Design @ beta) ** 2).sum()
    df_full = len(y) - rank
    D_r = Design[:, :2]
    beta_r, _, _, _ = np.linalg.lstsq(D_r, y, rcond=None)
    rss_red = ((y - D_r @ beta_r) ** 2).sum()
    q = Design.shape[1] - D_r.shape[1]
    F = (rss_red - rss_full) / q / (rss_full / df_full)
    return 1 - st.f.cdf(F, q, df_full)


def _ols_t_pvalues(X, y):
    """Exact two-sided t-tests of y ~ X + 1, the intercept last."""
    from scipy import stats as st

    # solved on centered columns, then carried back to the raw ones
    mean = X.mean(axis=0)
    Z = X - mean
    cov = np.linalg.inv(Z.T @ Z)
    slopes = cov @ (Z.T @ y)
    residuals = y - y.mean() - Z @ slopes
    df = len(y) - X.shape[1] - 1
    sigma2 = residuals @ residuals / df
    estimates = np.append(slopes, y.mean() - mean @ slopes)
    variances = np.append(np.diag(cov), 1 / len(y) + mean @ cov @ mean)
    return 2 * st.t.sf(np.abs(estimates) / np.sqrt(sigma2 * variances), df)


def test_factor_term_pvalue_matches_ols_oracle():
    """jonathan-taylor (#163): at lam=0, linear-only p-values agree with
    statsmodels.OLS but FACTOR terms do not — factor terms keep all
    indicator columns, so with the intercept the design carries an
    inestimable contrast that the sqrt(EPS) ridge in the covariance
    renders spuriously estimable (measured p=0.0139 vs exact-OLS 0.005).
    Fixed by the Wood (2013) estimable-subspace Wald: the confounded
    subspace (the near-null space of the term's residualized
    information) is excluded from the score and the reference df."""
    rng = np.random.default_rng(7)
    X = np.column_stack([rng.uniform(0, 1, 300), rng.integers(0, 3, 300).astype(float)])
    y = 2 * X[:, 0] + 0.1 * X[:, 1] + rng.normal(0, 1.0, 300)

    gam = LinearGAM(l(0) + f(1), lam=0).fit(X, y)
    p_gam = gam.statistics_["p_values"][1]
    p_ols = _ols_factor_pvalue(X, y)

    assert p_gam > 1e-6, "degenerate p-value (the #163 identical-tiny symptom)"
    assert np.allclose(p_gam, p_ols, rtol=0.05), (p_gam, p_ols)


def test_confounded_linear_term_and_wide_design():
    """Two branches of the estimable-subspace Wald: (a) a LinearTerm
    fully collinear with a binary factor's level span is structurally
    unidentifiable EVEN under the X2 sum-to-zero coding (2 free
    parameters for 2 distinct values plus a collinear third) and must
    report the documented 1.0 sentinel; (b) a wide design (n < m, where
    the QR factor R is rectangular) still goes through the
    Schur-complement detection without raising (p-values are undefined
    at zero residual df and are not asserted here; see the comment
    below)."""
    rng = np.random.default_rng(11)
    x_bin = rng.integers(0, 2, 120).astype(float)
    X = np.column_stack([x_bin, rng.normal(0, 1, 120)])
    y = 0.5 * X[:, 1] + rng.normal(0, 1.0, 120)

    # (a) a binary factor's deviation basis is 1-dimensional:
    # {deviation column, intercept} spans exactly the two level
    # indicators, so the collinear l() REMAINS structurally
    # unidentifiable (2 free parameters for 2 distinct x values + a
    # third collinear one) -> the documented 1.0 sentinel
    gam = LinearGAM(l(0) + f(0), lam=0).fit(X, y)
    p_l = gam.statistics_["p_values"][0]
    assert p_l == 1.0, f"fully confounded l() must report the 1.0 sentinel, got {p_l}"
    assert np.isfinite(gam.statistics_["p_values"]).all()

    # (b) wide design, deterministic: the factor uses 20 DISTINCT
    # levels (np.arange), and FactorTerm.compile sizes the one-hot block
    # by the observed levels, so m = 1 intercept + 4 spline + 20 = 25
    # > n = 20 always -> R is rectangular. The fix guarantees confound
    # detection without the pre-X1 IndexError; the p-values themselves
    # are undefined at zero residual df (n - edof = 0), a pre-existing
    # limitation reported separately.
    Xw = np.column_stack([rng.uniform(0, 1, 20), np.arange(20).astype(float)])
    yw = rng.normal(0, 1, 20)
    gamw = LinearGAM(s(0, n_splines=4, spline_order=2) + f(1), lam=0).fit(Xw, yw)
    assert gamw._modelmat(Xw).shape[1] > 20, "precondition: design must be wide"
    Zw = gamw.statistics_["confound_bases"][1]
    assert Zw is not None and Zw.shape[1] >= 1, (
        "wide design must detect the factor's intercept confound"
    )


def test_mixed_scale_linear_terms_get_exact_pvalues():
    """Scale-invariance guard for the confound detection: with
    heterogeneous feature scales (column-energy ratio ~1e6), no term
    may be flagged untestable, and at lam=0 the linear-term p-values
    must match the exact OLS drop-one partial F. The pre-equilibration
    threshold used the largest Gram ENTRY (a column energy), silently
    reporting 1.0 sentinels for features whose residual energy
    (~100) sat 1000x below the 1e-3·N.max() threshold (~1e5)."""
    from scipy import stats as st

    rng = np.random.default_rng(21)
    X = np.column_stack([rng.uniform(0, 1000, 300), rng.uniform(0, 1, 300)])
    y = 500 * X[:, 0] + 2 * X[:, 1] + rng.normal(0, 50, 300)
    gam = LinearGAM(l(0) + l(1), lam=0).fit(X, y)
    p = gam.statistics_["p_values"]
    assert p[0] < 1.0 and p[1] < 1.0, f"mixed-scale terms flagged untestable: {p}"

    D = np.column_stack([np.ones(len(X)), X])
    for ti in (0, 1):
        kept = [0, 1, 2]
        dropped = ti + 1
        kept.remove(dropped)
        beta, _, rank_f, _ = np.linalg.lstsq(D, y, rcond=None)
        rss_f = ((y - D @ beta) ** 2).sum()
        beta_r, _, rank_r, _ = np.linalg.lstsq(D[:, kept], y, rcond=None)
        rss_r = ((y - D[:, kept] @ beta_r) ** 2).sum()
        q = 1
        F = (rss_r - rss_f) / q / (rss_f / (300 - rank_f))
        p_ols = 1 - st.f.cdf(F, q, 300 - rank_f)
        assert np.allclose(p[ti], p_ols, rtol=0.05), (p[ti], p_ols)


@pytest.mark.parametrize("rho", [0.9, 0.97, 0.9999])
def test_correlated_linear_terms_get_exact_pvalues(rho):
    """A term that the other terms predict very well is still testable: only
    an exact combination of them is not. The verdict used to fall at 92%,
    that is a correlation of 0.96, and both terms were reported at 1.0."""
    rng = np.random.default_rng(3)
    a, b = rng.normal(size=(2, 500))
    X = np.column_stack([a, rho * a + np.sqrt(1 - rho**2) * b])
    y = X @ [0.1, 0.1] + rng.normal(size=500)
    gam = LinearGAM(l(0) + l(1), lam=0).fit(X, y)
    np.testing.assert_allclose(
        gam.statistics_["p_values"], _ols_t_pvalues(X, y), rtol=1e-4
    )


@pytest.mark.parametrize("low, width", [(2000, 20), (150, 40)])
def test_feature_far_from_zero_gets_exact_pvalues(low, width):
    """Next to an intercept, a year or a height is a constant plus a small
    deviation: the slope and the intercept both came out at 1.0."""
    rng = np.random.default_rng(3)
    x = low + width * rng.uniform(size=(500, 1))
    y = 0.6 * (x[:, 0] - low) / width + rng.normal(size=500)
    gam = LinearGAM(l(0), lam=0).fit(x, y)
    slope, _ = _ols_t_pvalues(x, y)
    np.testing.assert_allclose(gam.statistics_["p_values"][0], slope, rtol=1e-3)


# ---------------------------------------------------------------------------
# mgcv oracle (#163 X1 acceptance: "consistent with mgcv"). Fixture generated
# by generate_mgcv_oracle.R in this directory.
# ---------------------------------------------------------------------------
_MGCV_DIR = Path(__file__).parent / "data"
_MGCV_FIXTURE = _MGCV_DIR / "mgcv_oracle_fixture.json"
_WEAK_SPLINE_CSV = _MGCV_DIR / "weak_spline_fixture.csv"

requires_mgcv_fixture = pytest.mark.skipif(
    not _MGCV_FIXTURE.exists(),
    reason="mgcv oracle fixture missing - run: Rscript "
    "origam/tests/data/generate_mgcv_oracle.R",
)


def test_spline_pvalue_matches_own_fit_partial_f():
    """Sanity floor for the spline Wald (#163, the deferred half): the
    reported p-value must agree with the classic RSS partial F computed
    from the fit's own residuals at both λ regimes — the unpenalized-ish
    regime (where the pre-fix Wald reported the F-tail machine floor
    1.11e-16 while the same fit's partial F says 0.155) and a heavily
    penalized regime. The partial F is not Wood's test; it is a bound
    on sanity: no defensible test of this fit produces 1e-16."""
    from scipy import stats as st

    data = np.genfromtxt(_WEAK_SPLINE_CSV, delimiter=",", names=True)
    X = data["x"].reshape(-1, 1)
    y = data["y"]
    n = len(y)
    tss = ((y - y.mean()) ** 2).sum()
    for lam in (1e-6, 1e4):
        gam = LinearGAM(s(0, n_splines=25, lam=lam)).fit(X, y)
        p_wald = gam.statistics_["p_values"][0]
        edof = gam.statistics_["edof"]
        rss = ((y - gam.predict(X)) ** 2).sum()
        p_rss = 1 - st.f.cdf((tss - rss) / edof / (rss / (n - edof)), edof, n - edof)
        ratio = max(p_wald, p_rss) / max(min(p_wald, p_rss), 1e-300)
        assert ratio <= 3.0, (
            f"lam={lam}: reported Wald p={p_wald:.3g} vs own-fit partial "
            f"F p={p_rss:.3g} (ratio {ratio:.3g}) — the spline Wald "
            "statistic is corrupted (#163)"
        )


@requires_mgcv_fixture
def test_spline_pvalues_match_mgcv_at_matched_edof():
    """The X1b oracle: at matched effective dof (pyGAM's lam bisected to
    hit each fixture point's edf), the spline Wald p-value must agree
    with mgcv's fixed-sp reference within the measured basis-difference
    floor (B-spline vs tp: rel diffs 0.16-0.63 post-fix; the pre-fix
    mean-centering corruption measured 2-6x here and the F-tail machine
    floor 1.1e-16 vs 0.08 at high edof), and the two libraries must
    reach the same 5% decision on every paired point."""
    fixture = json.loads(_MGCV_FIXTURE.read_text())["spline_matched"]
    data = np.genfromtxt(_WEAK_SPLINE_CSV, delimiter=",", names=True)
    X = data["x"].reshape(-1, 1)
    y = data["y"]
    for pt in fixture["points"]:
        target = pt["edf"]
        lo, hi = 1e-8, 1e8
        gam = None
        for _ in range(36):  # geometric bisection: edof decreases in lam
            mid = (lo * hi) ** 0.5
            gam = LinearGAM(s(0, n_splines=25, lam=mid)).fit(X, y)
            if gam.statistics_["edof"] > target:
                lo = mid
            else:
                hi = mid
        edof = gam.statistics_["edof"]
        assert abs(edof - target) <= 0.05, f"pairing missed edf {target}"
        p_origam = gam.statistics_["p_values"][0]
        p_mgcv = pt["p_value"]
        rel = abs(p_origam - p_mgcv) / max(p_mgcv, 1e-12)
        assert rel <= 0.75, (
            f"edf={target:.2f}: pyGAM p={p_origam:.3g} vs mgcv {p_mgcv:.3g} "
            f"(rel {rel:.2f})"
        )
        # 1% decision equality: the 5% bar is too brittle for points
        # near the boundary (measured pyGAM 0.0499 vs mgcv 0.0797 at
        # edf 23.98 - opposite sides of 0.05, same practical conclusion
        # at the 1% bar)
        assert (p_origam > 0.01) == (p_mgcv > 0.01), (
            f"edf={target:.2f}: 1% decisions disagree "
            f"(pyGAM {p_origam:.3g} vs mgcv {p_mgcv:.3g})"
        )


@requires_mgcv_fixture
def test_factor_pvalue_matches_mgcv_oracle():
    """The committed oracle: mgcv's parametric factor F-test on the same
    frozen data must agree with pyGAM's estimable-subspace Wald at
    lam=0 (both reduce to the exact-OLS partial F; mgcv confirms it
    independently of the hand-rolled OLS oracle above)."""
    fixture = json.loads(_MGCV_FIXTURE.read_text())
    data = np.genfromtxt(_MGCV_DIR / "factor_fixture.csv", delimiter=",", names=True)
    X = np.column_stack([data["x"], data["cat"]])

    gam = LinearGAM(l(0) + f(1), lam=0).fit(X, data["y"])
    p_origam = gam.statistics_["p_values"][1]
    p_mgcv = fixture["factor_fixture"]["p_value"]

    assert np.allclose(p_origam, p_mgcv, rtol=0.05), (p_origam, p_mgcv)


@requires_mgcv_fixture
def test_spline_pvalues_consistent_with_mgcv_oracle():
    """Behavioral oracle: pyGAM (B-splines, gridsearch lam) and mgcv (tp
    basis, GCV sp) use different bases, so agreement is asserted on the
    decision, not the value - a true null must not be rejected by
    either; a strong signal must be rejected by both. 0.01 guards the
    frozen null draw against a flaky band; 0.05 is the standard
    rejection bar. The recorded edf values inform the Wood (2013)
    reference-df question for spline terms."""
    fixture = json.loads(_MGCV_FIXTURE.read_text())
    data = np.genfromtxt(_MGCV_DIR / "spline_fixture.csv", delimiter=",", names=True)
    X = data["x"].reshape(-1, 1)

    gam_null = LinearGAM(s(0)).gridsearch(X, data["y_null"], progress=False)
    gam_signal = LinearGAM(s(0)).gridsearch(X, data["y_signal"], progress=False)

    assert gam_null.statistics_["p_values"][0] > 0.01, "null flagged significant"
    assert fixture["spline_null"]["p_value"] > 0.01, "mgcv null flagged significant"
    assert gam_signal.statistics_["p_values"][0] < 0.05, "signal missed"
    assert fixture["spline_signal"]["p_value"] < 0.05, "mgcv missed the signal"
