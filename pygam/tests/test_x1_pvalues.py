"""X1 track tests: p-values per Wood (2013) rank-r truncation.

Ground truth (issue #163, 2026 thread): ``_compute_p_value`` uses the
FULL algebraic rank of the covariance sub-block as the F/chi-squared
df — for a penalized spline with 25 basis functions and EDoF ~14, the
reference df is 25. The inflated df makes the test conservative: under
a true null the p-values skew high (measured null-rejection rate 0.02-0.04
at nominal 0.05). Wood (2013)'s fix is a rank-r truncated
eigendecomposition with r = ceil(EDoF): keep the top-r eigenvectors of
the covariance sub-block, project the coefficients onto that basis,
and reference chi²(r) — restoring p ~ U(0, 1) under the null.

Calibration signature used here: under H0 a calibrated test has
median p-value ≈ 0.5 (distribution-free; converges fast, so this is
CI-cheap where a rejection-rate estimate is not).
"""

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


@pytest.mark.slow
def test_pvalues_uniform_under_null_wood2013():
    """#163: under a true null the p-values must be ~uniform — median
    ≈ 0.5 within sampling noise (200 reps: sd of the median ≈ 0.035·√(π/2)
    ≈ 0.044; the band [0.35, 0.65] is ~3 sd wide)."""
    median_p = _median_p_under_null(reps=200, lam=0.6, seed=42)
    assert 0.35 <= median_p <= 0.65, (
        f"median null p-value {median_p:.3f} (nominal 0.5) — the "
        "reference df uses the algebraic rank instead of the Wood (2013) "
        "rank-r truncation, skewing the test (#163)"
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


@pytest.mark.xfail(reason="#163: factor terms keep all indicator columns "
                   "(coding) so the design is rank-deficient with the "
                   "intercept - inestimable contrasts reach the Wald "
                   "statistic (p=0.0139 vs exact-OLS 0.005); needs the "
                   "Wood (2013) null-space construction", strict=False)
def test_factor_term_pvalue_matches_ols_oracle():
    """jonathan-taylor (#163): at lam=0, linear-only p-values agree with
    statsmodels.OLS but FACTOR terms do not — the factor's indicator
    rows are not in the design rowspace, so the covariance sub-block is
    rank-deficient and the chi²/F is computed on inestimable contrasts.
    The Wood (2013) rank-r truncation must restore agreement with the
    exact OLS F-test."""
    rng = np.random.default_rng(7)
    X = np.column_stack([rng.uniform(0, 1, 300), rng.integers(0, 3, 300).astype(float)])
    y = 2 * X[:, 0] + 0.1 * X[:, 1] + rng.normal(0, 1.0, 300)

    gam = LinearGAM(l(0) + f(1), lam=0).fit(X, y)
    p_gam = gam.statistics_["p_values"][1]
    p_ols = _ols_factor_pvalue(X, y)

    assert p_gam > 1e-6, "degenerate p-value (the #163 identical-tiny symptom)"
    assert np.allclose(p_gam, p_ols, rtol=0.05), (p_gam, p_ols)
