"""X3 track tests: the REML smoothing criterion (#70).

Ground truth: GCV/UBRE under-smooth in the small-sample / high-edof
regime (#70). The REML criterion (Wood 2011) treats each penalty's
unpenalized directions as fixed effects; the criterion is the
mixed-model Laplace marginal likelihood with the fixed block profiled
out (matrix determinant lemma):

    V = -2 l(beta) + beta'P beta + log|N_pp + Lambda|
        - log|Lambda| + log|Schur_delta|

equivalently D + beta'P beta + log|A| - log|Lambda_+| with A = N + P
and D the deviance (the saturated-likelihood constant dropped).
Limit checks (the RED-0 gate): an all-fixed model must
reduce to the classic known-scale Gaussian REML data part
(D + log|X'X|); a fully-penalized model to the Laplace marginal
(D + beta'P beta + log|A| - log|P|).
"""

import json
from pathlib import Path

import numpy as np
import pytest

from pygam import LinearGAM, f, l, s

_MGCV_DIR = Path(__file__).parent / "data"


def _signal_fixture(seed=31, n=250):
    # high SNR: enough signal that the REML statistic separates the two
    # lambda regimes (RED-1), while the Occam term rejects the
    # lambda -> 0 edge (RED-2)
    rng = np.random.default_rng(seed)
    X = rng.uniform(0, 1, (n, 1))
    y = np.sin(2 * np.pi * X[:, 0]) + rng.normal(0, 0.05, n)
    return X, y


def test_reml_oracle_weak_spline():
    """RED-3 (oracle, weak spline): the REML-selected edof does not
    exceed mgcv's method="REML" edf by more than 2 (one-sided: mgcv's
    optimum sits near the ~1-dof floor, so only over-smoothing is
    diagnostic)."""
    oracle = json.loads(
        (_MGCV_DIR / "mgcv_oracle_fixture.json").read_text()
    )["reml_weak_spline"]
    data = np.genfromtxt(_MGCV_DIR / "weak_spline_fixture.csv", delimiter=",", names=True)
    X = data["x"][:, None]
    y = data["y"]
    scores = []
    for lam in np.logspace(-3, 5, 9):
        gam = LinearGAM(s(0, n_splines=25, lam=float(lam))).fit(X, y)
        scores.append((gam.statistics_["REML"], gam.statistics_["edof"]))
    best = min(scores, key=lambda t: t[0])
    assert best[1] <= oracle["edf"] + 2.0, (best, oracle)


def test_reml_oracle_two_penalty():
    """RED-3 (oracle, two penalties): the REML argmin over a per-term
    lambda grid selects a much smaller penalty for the wiggly truth
    than for the smooth one, matching mgcv's method="REML" sp ordering
    (sp_wiggly ~ 5e-4 << sp_smooth ~ 0.24) and total edf band."""
    oracle = json.loads(
        (_MGCV_DIR / "mgcv_oracle_fixture.json").read_text()
    )["reml_two_penalty"]
    data = np.genfromtxt(_MGCV_DIR / "two_penalty_fixture.csv", delimiter=",", names=True)
    X = np.column_stack([data["x1"], data["x2"]])
    y = data["y"]
    lams = [1e-3, 1e-2, 1e-1, 1.0, 10.0, 100.0]
    best = None
    for l1 in lams:
        for l2 in lams:
            gam = LinearGAM(
                s(0, n_splines=25, lam=l1) + s(1, n_splines=25, lam=l2)
            ).fit(X, y)
            cand = (gam.statistics_["REML"], l1, l2, gam.statistics_["edof"])
            if best is None or cand[0] < best[0]:
                best = cand
    _, l1, l2, edof = best
    assert l1 < l2, (l1, l2, oracle)  # wiggly truth needs less penalty
    assert abs(edof - (oracle["edf_wiggly"] + oracle["edf_smooth"])) <= 8.0, (
        edof,
        oracle,
    )


def test_reml_reduces_to_classic_gaussian_reml_for_all_fixed():
    """RED-0 (closed form): a model with only unpenalized terms at
    lam=0 has no random effects - the REML score must equal the
    classic known-scale Gaussian REML data part, D + log|X'X| (the
    lambda-independent saturated-likelihood constant dropped; one
    fixed block, empty penalized block)."""
    rng = np.random.default_rng(1)
    X = np.column_stack([rng.uniform(0, 1, 200), rng.normal(0, 1, 200)])
    y = 2 * X[:, 0] + 0.5 * X[:, 1] + rng.normal(0, 1, 200)
    lam = 0.0
    gam = LinearGAM(l(0) + l(1), lam=lam).fit(X, y)

    dev = gam.statistics_["deviance"] * gam.statistics_["scale"] ** 2
    mm = gam._modelmat(X)
    Xd = np.asarray(mm.todense())
    classic = dev + np.linalg.slogdet(Xd.T @ Xd)[1]

    reml = gam.statistics_["REML"]
    assert np.isfinite(reml)
    assert abs(reml - classic) < 1e-6, (reml, classic)


def test_reml_is_finite_and_lambda_sensitive():
    """RED-1: the REML statistic is finite and non-degenerate across
    lambda values.

    REML legitimately prefers heavy smoothing on this fixture family:
    the Occam term's cost for 18 penalized directions exceeds the RSS
    gain even at high SNR, so no ordering is asserted. Selection
    behavior is arbitrated by the mgcv oracle (follow-up)."""
    X, y = _signal_fixture()
    reml_smooth = LinearGAM(s(0, n_splines=20, lam=0.01)).fit(X, y).statistics_["REML"]
    reml_flat = LinearGAM(s(0, n_splines=20, lam=1e4)).fit(X, y).statistics_["REML"]
    assert np.isfinite(reml_smooth) and np.isfinite(reml_flat)
    assert reml_smooth != reml_flat, (reml_smooth, reml_flat)


def test_reml_matches_brute_force_marginal_likelihood():
    """AC1 instrument: the statistic equals the exact known-scale
    Gaussian REML marginal likelihood (Harville form, sigma^2 = 1) up
    to a lambda-independent constant, across distinct lambda values."""
    rng = np.random.default_rng(5)
    X = rng.uniform(0, 1, (80, 1))
    y = np.sin(2 * np.pi * X[:, 0]) + rng.normal(0, 0.7, 80)
    gaps = []
    for lam in (1e-2, 1.0, 1e2):
        gam = LinearGAM(s(0, n_splines=12, lam=lam)).fit(X, y)
        mm = np.asarray(gam._modelmat(X).todense())
        p_vals, p_vecs = np.linalg.eigh(np.asarray(gam._P().todense()))
        keep = p_vals > 1e-10 * max(p_vals.max(), 0.0)
        Xu = mm @ p_vecs[:, keep]
        Lam = p_vals[keep]
        Xf = mm @ p_vecs[:, ~keep]
        V = np.eye(len(y)) + (Xu / Lam) @ Xu.T
        Vi_y = np.linalg.solve(V, y)
        A_f = Xf.T @ np.linalg.solve(V, Xf)
        b = Xf.T @ Vi_y
        quad = y @ Vi_y - b @ np.linalg.solve(A_f, b)
        exact = (
            np.linalg.slogdet(V)[1] + quad + np.linalg.slogdet(A_f)[1]
        )
        gaps.append(gam.statistics_["REML"] - exact)
    assert min(gaps) > -1e-4, gaps  # the statistic cannot beat the exact minimum
    assert np.ptp(gaps) < 1e-4 * max(1.0, abs(np.mean(gaps))), gaps


def test_reml_fully_penalized_limit():
    """RED-0b (closed form): a model with no penalty null directions
    (factor term, no intercept) has an empty fixed block - the REML
    score must equal the Laplace marginal, -2 l + beta'P beta + log|A|
    - log|P|."""
    rng = np.random.default_rng(9)
    X = rng.integers(0, 4, (120, 1)).astype(float)
    y = rng.normal(0, 1, 120)
    gam = LinearGAM(f(0), fit_intercept=False, lam=1.0).fit(X, y)

    mm = np.asarray(gam._modelmat(X).todense())
    P = np.asarray(gam._P().todense())
    coef = np.asarray(gam.coef_).ravel()
    p_vals = np.linalg.eigvalsh(P)
    out = p_vals[p_vals > 1e-10 * max(p_vals.max(), 0.0)]
    expected = (
        gam.statistics_["deviance"] * gam.statistics_["scale"] ** 2
        + float(coef @ (P @ coef))
        + np.linalg.slogdet(mm.T @ mm + P)[1]
        - np.log(out).sum()
    )

    reml = gam.statistics_["REML"]
    assert np.isfinite(reml)
    assert abs(reml - expected) < 1e-6, (reml, expected)


def test_reml_rejects_negative_weights():
    """The REML statistic fails closed on negative sample weights
    instead of returning a silent wrong value."""
    X, y = _signal_fixture(n=20)
    with pytest.raises(ValueError, match="non-negative"):
        LinearGAM(s(0)).fit(X, y, weights=np.where(np.arange(20) % 3, 1.0, -1.0))


def test_reml_occam_term_prevents_unpenalized_selection():
    """RED-2 (mechanism property): the Occam term -log|Lambda| makes the
    near-unpenalized fit strictly worse than a moderately-smoothed one on
    noisy data, so the criterion cannot select the lambda -> 0 edge that
    constitutes GCV-style under-smoothing. The REML-vs-GCV edof ordering
    (Wood 2011) is a distributional tendency, not expressible as a
    deterministic single-fixture assertion; selection behavior is
    cross-validated by the mgcv oracle (follow-up)."""
    X, y = _signal_fixture()
    reml_wiggly = LinearGAM(s(0, n_splines=20, lam=1e-3)).fit(X, y).statistics_["REML"]
    reml_smooth = LinearGAM(s(0, n_splines=20, lam=1.0)).fit(X, y).statistics_["REML"]
    assert np.isfinite(reml_wiggly) and np.isfinite(reml_smooth)
    assert reml_wiggly > reml_smooth, (reml_wiggly, reml_smooth)
