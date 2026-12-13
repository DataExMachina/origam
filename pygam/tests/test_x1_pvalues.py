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

from pygam import LinearGAM, s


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
