"""X1 track tests: p-values for confounded terms and null calibration.

Ground truth (issue #163, 2026 thread): ``_compute_p_value`` used the
FULL algebraic rank of the covariance sub-block as the F/chi-squared
df, and the sqrt(EPS) ridge rendered rank-deficient sub-blocks (factor
terms keep all indicator columns, so the intercept direction is
inestimable) spuriously full-rank — the Wald tested a direction no
data can estimate (measured factor p=0.0139 vs exact-OLS 0.005; the
upstream symptom was identical 1.11e-16 p-values).

Shipped fix: the estimable-subspace Wald — the design null space
projected onto the term's coefficient block is excluded from both the
score and the reference df. The Wood (2013) rank-r truncated
eigendecomposition for SPLINE terms (25 basis functions at EDoF ~14
referencing df=25) is deliberately NOT implemented yet: the legacy
spline path is median-calibrated, and its df correction awaits the
mgcv oracle fixtures.

Calibration signature used here: under H0 a calibrated test has
median p-value ≈ 0.5 (distribution-free; converges fast, so this is
CI-cheap where a rejection-rate estimate is not).
"""

import json
from pathlib import Path

import numpy as np
import pytest

from pygam import LinearGAM, l, f, s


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
    """Regression net for the (unchanged) spline path: under a true
    null the spline p-values must stay median-calibrated — median ≈ 0.5
    within sampling noise (200 reps: sd of the median ≈ 1/(2·√200) ≈
    0.035; the band [0.35, 0.65] is ~4 sd wide). The Wood (2013) rank-r
    df correction for splines must keep this green when it lands."""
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


def test_factor_term_pvalue_matches_ols_oracle():
    """jonathan-taylor (#163): at lam=0, linear-only p-values agree with
    statsmodels.OLS but FACTOR terms do not — factor terms keep all
    indicator columns, so with the intercept the design carries an
    inestimable contrast that the sqrt(EPS) ridge in the covariance
    renders spuriously estimable (measured p=0.0139 vs exact-OLS 0.005).
    Fixed by the Wood (2013) estimable-subspace Wald: the confounded
    subspace (design null space projected onto the term's coefficient
    block) is excluded from the score and the reference df."""
    rng = np.random.default_rng(7)
    X = np.column_stack([rng.uniform(0, 1, 300), rng.integers(0, 3, 300).astype(float)])
    y = 2 * X[:, 0] + 0.1 * X[:, 1] + rng.normal(0, 1.0, 300)

    gam = LinearGAM(l(0) + f(1), lam=0).fit(X, y)
    p_gam = gam.statistics_["p_values"][1]
    p_ols = _ols_factor_pvalue(X, y)

    assert p_gam > 1e-6, "degenerate p-value (the #163 identical-tiny symptom)"
    assert np.allclose(p_gam, p_ols, rtol=0.05), (p_gam, p_ols)


def test_confounded_linear_term_and_wide_design():
    """Two branches of the estimable-subspace Wald with no other
    coverage: (a) a LinearTerm fully collinear with a factor's indicator
    span (l is not a SplineTerm, so it routes through the confound
    path) is not testable and must report the documented 1.0 sentinel,
    never a NaN or a degenerate tiny p; (b) a wide design (n < m, where
    the QR factor R is rectangular) must still detect confounds instead
    of raising on the rank slice (p-values are undefined at zero
    residual df and are not asserted here; see the comment below)."""
    rng = np.random.default_rng(11)
    x_bin = rng.integers(0, 2, 120).astype(float)
    X = np.column_stack([x_bin, rng.normal(0, 1, 120)])
    y = 0.5 * X[:, 1] + rng.normal(0, 1.0, 120)

    # (a) l(0) duplicates the binary factor's span -> untestable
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


# ---------------------------------------------------------------------------
# mgcv oracle (#163 X1 acceptance: "consistent with mgcv"). The fixture is
# generated by generate_mgcv_oracle.R in this directory - one Rscript run,
# no mgcv source read (numerical black box). The tests stay skipped until
# the fixture lands.
# ---------------------------------------------------------------------------
_MGCV_DIR = Path(__file__).parent / "data"
_MGCV_FIXTURE = _MGCV_DIR / "mgcv_oracle_fixture.json"

requires_mgcv_fixture = pytest.mark.skipif(
    not _MGCV_FIXTURE.exists(),
    reason="mgcv oracle fixture missing - run: Rscript "
    "pygam/tests/data/generate_mgcv_oracle.R",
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
    p_pygam = gam.statistics_["p_values"][1]
    p_mgcv = fixture["factor_fixture"]["p_value"]

    assert np.allclose(p_pygam, p_mgcv, rtol=0.05), (p_pygam, p_mgcv)


@requires_mgcv_fixture
def test_spline_pvalues_consistent_with_mgcv_oracle():
    """Behavioral oracle: pyGAM (B-splines, gridsearch lam) and mgcv (tp
    basis, GCV sp) use different bases, so agreement is asserted on the
    decision, not the value - a true null must not be rejected by
    either; a strong signal must be rejected by both. The recorded edf
    values inform the X1b spline reference-df question."""
    fixture = json.loads(_MGCV_FIXTURE.read_text())
    data = np.genfromtxt(_MGCV_DIR / "spline_fixture.csv", delimiter=",", names=True)
    X = data["x"].reshape(-1, 1)

    gam_null = LinearGAM(s(0)).gridsearch(X, data["y_null"], progress=False)
    gam_signal = LinearGAM(s(0)).gridsearch(X, data["y_signal"], progress=False)

    assert gam_null.statistics_["p_values"][0] > 0.01, "null flagged significant"
    assert fixture["spline_null"]["p_value"] > 0.01, "mgcv null flagged significant"
    assert gam_signal.statistics_["p_values"][0] < 0.05, "signal missed"
    assert fixture["spline_signal"]["p_value"] < 0.05, "mgcv missed the signal"
