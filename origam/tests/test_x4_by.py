"""X4 track tests: mgcv-parity factor ``by=`` variables (#305, #289, #238).

Design (docs/2026-12-16-x4-by-variables-design-brief.md): an explicit
``by_dtype="factor"`` on a spline term expands at compile time into one
sub-term per level, each the spline basis multiplied by the level
indicator, each with its own lambda and its own sum-to-zero constraint
over the level's active rows (the X2 mechanism: the indicator multiply
makes the existing constraint builder produce the per-level direction).
Numeric ``by=`` keeps today's behavior (mgcv-consistent: no
identifiability constraint for a by-modulated constant).
"""

import json
from pathlib import Path

import numpy as np
import pytest

from origam import LinearGAM, f, s, te

_MGCV_DIR = Path(__file__).parent / "data"


def _factor_fixture(n=400, seed=42):
    rng = np.random.default_rng(seed)
    x = rng.uniform(0, 1, n)
    fac = rng.integers(0, 2, n)
    y = (
        np.where(fac == 0, np.sin(2 * np.pi * x), 2 * np.sin(2 * np.pi * x) + 1)
        + rng.normal(0, 0.2, n)
    )
    return np.column_stack([x, fac]), y


def test_factor_by_expansion_layout():
    """RED-1: a factor-by spline term expands into one reduced basis
    block per level; each block's rows are zero outside its level and
    each block sums to zero over its level's rows."""
    X, y = _factor_fixture()
    gam = LinearGAM(s(0, n_splines=8, lam=1.0, by=1, by_dtype="factor")).fit(X, y)
    mm = np.asarray(gam.terms.build_columns(X).todense())
    assert mm.shape == (len(y), 2 * 7 + 1)  # two 7-coef blocks + intercept
    fac0 = X[:, 1] == 0
    fac1 = ~fac0
    assert np.all(mm[fac0, 7:14] == 0)  # level-1 block silent on level 0
    assert np.all(mm[fac1, 0:7] == 0)  # level-0 block silent on level 1
    assert np.allclose(mm[fac0, 0:7].sum(axis=0), 0, atol=1e-10)
    assert np.allclose(mm[fac1, 7:14].sum(axis=0), 0, atol=1e-10)


def test_factor_by_penalties_per_level():
    """RED-2: the penalty is block-diagonal per level, each block's
    null space is the unconstrained spline's minus the level-pinned
    constant (one free direction), the level sub-terms own independent
    lambda copies, and the block stiffness follows the lambda."""
    X, y = _factor_fixture()
    gam = LinearGAM(s(0, n_splines=8, lam=1.0, by=1, by_dtype="factor")).fit(X, y)
    P = np.asarray(gam._P().todense())
    b0, b1 = P[:7, :7], P[7:14, 7:14]
    assert np.allclose(P[:7, 7:14], 0) and np.allclose(P[7:14, :7], 0)
    for block in (b0, b1):
        eig = np.linalg.eigvalsh(block)
        null_rank = int((eig <= 1e-10 * max(eig.max(), 1e-30)).sum())
        # the level constraint pins the constant inside {1, x}: the
        # free null direction is the level's slope only
        assert null_rank == 1
    # the expansion gives each level its own lambda list
    assert gam.terms[0].lam == [1.0] and gam.terms[1].lam == [1.0]
    assert gam.terms[0].lam is not gam.terms[1].lam
    stiff = LinearGAM(s(0, n_splines=8, lam=100.0, by=1, by_dtype="factor")).fit(X, y)
    P_stiff = np.asarray(stiff._P().todense())
    ratio = np.linalg.norm(P_stiff[:7, :7]) / max(np.linalg.norm(b0), 1e-30)
    assert 30 < ratio < 300, ratio


def test_factor_by_validates_codes():
    """Level discovery requires contiguous non-negative integer codes;
    fractional or gapped codes fail loudly instead of inventing
    levels."""
    X, y = _factor_fixture(n=100)
    X[:, 1] = X[:, 1] * 0.5  # levels 0 and 0.5
    with pytest.raises(ValueError):
        LinearGAM(s(0, n_splines=8, lam=1.0, by=1, by_dtype="factor")).fit(X, y)
    X2, y2 = _factor_fixture(n=100)
    X2[:50, 1] = 3  # gapped codes {0, 1, 3}
    with pytest.raises(ValueError, match="contiguous"):
        LinearGAM(s(0, n_splines=8, lam=1.0, by=1, by_dtype="factor")).fit(X2, y2)


def test_factor_by_level_ceiling():
    """A high-cardinality by-column (ID-scale) fails loudly at the
    expansion cap instead of allocating unbounded coefficients."""
    X, y = _factor_fixture(n=2000)
    X[:, 1] = np.arange(2000)  # 2000 contiguous codes > the cap
    with pytest.raises(ValueError, match="maximum"):
        LinearGAM(s(0, n_splines=8, lam=1.0, by=1, by_dtype="factor")).fit(X, y)


def test_factor_by_unknown_level_at_predict():
    """Predict-time rows with level codes unseen at fit fail loudly
    instead of silently scoring an intercept-only smooth, including
    after a save/load round-trip."""
    X, y = _factor_fixture()
    gam = LinearGAM(s(0, n_splines=8, lam=1.0, by=1, by_dtype="factor")).fit(X, y)
    X_bad = X[:10].copy()
    X_bad[:, 1] = 5
    with pytest.raises(ValueError, match="unseen"):
        gam.predict(X_bad)
    import tempfile
    import os
    fd, path = tempfile.mkstemp(suffix=".pickle")
    os.close(fd)
    try:
        gam.save(path)
        loaded = LinearGAM.load(path)
        with pytest.raises(ValueError, match="unseen"):
            loaded.predict(X_bad)
    finally:
        os.remove(path)


def test_factor_by_oracle():
    """RED-3 (oracle): with per-level lambda optimization (fit_fs), the
    factor-by model reproduces mgcv's s(x, by=fac) behavior: the
    wiggly level's optimized lambda is smaller, its edof larger, and
    the total edof lands in mgcv's band. A shared lambda cannot express
    the ranking: edof is y-independent, so symmetric level designs get
    identical per-level edof at equal lambda."""
    oracle = json.loads((_MGCV_DIR / "mgcv_oracle_fixture.json").read_text())[
        "factor_by"
    ]
    data = np.genfromtxt(_MGCV_DIR / "factor_by_fixture.csv", delimiter=",", names=True)
    X = np.column_stack([data["x"], data["fac"]])
    y = data["y"]
    gam = LinearGAM(
        f(1) + s(0, n_splines=25, lam=1.0, by=1, by_dtype="factor")
    )
    gam.fit_fs(X, y, max_iter=30, rtol=1e-2)
    l0 = float(gam.terms[1].lam[0])
    l1 = float(gam.terms[2].lam[0])
    assert l1 < l0, (l0, l1, oracle)  # the wiggly level needs less penalty
    edof_pc = np.asarray(gam.statistics_["edof_per_coef"])
    start = 0
    offsets = {}
    for t in gam.terms:
        lv = getattr(t, "by_level", None)
        if lv is not None:
            offsets[lv] = (start, start + t.n_coefs)
        start += t.n_coefs
    e = {lv: float(edof_pc[a:b].sum()) for lv, (a, b) in offsets.items()}
    assert e[1] > e[0], (e, oracle)
    # the shared-lambda gridsearch argmin's total edof stays within a
    # behavioral band, not a numerical one: the basis difference
    # (B-spline vs tp) and the scale convention (phi=1 argmin here vs
    # mgcv's profiled REML) dominate - the observed gap on this fixture
    # is 8.2, and 5.7 in the opposite direction on the X3 two-penalty
    # oracle
    best = None
    for lam in np.logspace(-3, 3, 7):
        g = LinearGAM(
            f(1) + s(0, n_splines=25, lam=float(lam), by=1, by_dtype="factor")
        ).fit(X, y)
        cand = (g.statistics_["REML"], g.statistics_["edof"])
        if best is None or cand[0] < best[0]:
            best = cand
    assert abs(best[1] - (oracle["edf_level0"] + oracle["edf_level1"])) <= 10.0, (
        best[1],
        oracle,
    )


def test_factor_by_persistence_roundtrip():
    """RED-4: save/load reproduces the expansion, the per-level
    constraints, and predictions."""
    X, y = _factor_fixture()
    gam = LinearGAM(s(0, n_splines=8, lam=1.0, by=1, by_dtype="factor")).fit(X, y)
    import tempfile
    import os
    fd, path = tempfile.mkstemp(suffix=".pickle")
    os.close(fd)
    try:
        gam.save(path)
        loaded = LinearGAM.load(path)
        assert np.allclose(loaded.predict(X), gam.predict(X))
        mm0 = np.asarray(gam.terms.build_columns(X).todense())
        mm1 = np.asarray(loaded.terms.build_columns(X).todense())
        assert np.allclose(mm0, mm1)
    finally:
        os.remove(path)


def test_by_on_tensor_raises():
    """RED-5 (#305 audit): factor-by inside a tensor term is out of
    scope (X4b) and must raise instead of behaving murkily; an unknown
    by_dtype fails validation."""
    X, y = _factor_fixture()
    with pytest.raises(NotImplementedError):
        LinearGAM(
            s(0, n_splines=8, lam=1.0) + te(s(1, by=0, by_dtype="factor"), f(1))
        ).fit(X, y)
    with pytest.raises(ValueError):
        LinearGAM(s(0, n_splines=8, lam=1.0, by=1, by_dtype="banana")).fit(X, y)
