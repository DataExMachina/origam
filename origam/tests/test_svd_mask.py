"""SVD small-singular-value mask tests (M3-02, #25).

#25's literal failure (inf on rank-deficient fits) does NOT reproduce
on current main: the `_constraint_l2 = 1e-3` diagonal loading keeps
[R; E] full rank in every reachable path (verified on overparameterized,
constant-column, collinear and degenerate-weight fits). The mask is
enabled as hardening - it caps the condition-number amplification of
d^-1 at 1/sqrt(EPS) and is a no-op on well-conditioned spectra.
"""

import numpy as np

from origam import LinearGAM, s
from origam.origam import _mask_small_singular_values


def test_mask_zeroes_near_singular_directions():
    d = np.array([4.0, 2.0, 1.0, 1e-12, 1e-14])
    d_inv = _mask_small_singular_values(d)
    assert np.isfinite(d_inv).all()
    assert np.allclose(d_inv[:3], 1.0 / d[:3])
    assert d_inv[3] == 0.0
    assert d_inv[4] == 0.0


def test_mask_noop_on_healthy_spectrum():
    rng = np.random.default_rng(0)
    d = rng.uniform(0.03, 10.0, 50)
    d_inv = _mask_small_singular_values(d)
    assert np.allclose(d_inv, d**-1)


def test_mask_all_zero_spectrum():
    d_inv = _mask_small_singular_values(np.zeros(4))
    assert np.isfinite(d_inv).all()
    assert (d_inv == 0).all()


def test_degenerate_fits_stay_finite():
    """Regression pins: these do not reproduce on main (l2 loading);
    they lock the finiteness contract against future regressions.
    """
    rng = np.random.default_rng(0)

    # overparameterized (n < m), lam=0
    X = rng.uniform(0, 1, (30, 8))
    y = X[:, 0] * 2 + rng.normal(0, 0.1, 30)
    terms = s(0, n_splines=20)
    for i in range(1, 8):
        terms = terms + s(i, n_splines=20)
    gam = LinearGAM(terms, lam=0).fit(X, y)
    assert np.isfinite(gam.coef_).all()
    assert np.isfinite(gam.statistics_["cov"]).all()

    # constant feature column
    Xc = rng.uniform(0, 1, (200, 2))
    Xc[:, 1] = 3.0
    yc = np.sin(4 * Xc[:, 0]) + rng.normal(0, 0.1, 200)
    gam2 = LinearGAM(s(0) + s(1)).fit(Xc, yc)
    assert np.isfinite(gam2.coef_).all()
    assert np.isfinite(gam2.statistics_["cov"]).all()

    # collinear linear term + spline, lam=0
    X3 = rng.uniform(0, 1, (200, 1))
    y3 = 3 * X3[:, 0] + rng.normal(0, 0.1, 200)
    from origam import l

    gam3 = LinearGAM(l(0) + s(0, n_splines=10), lam=0.0).fit(X3, y3)
    assert np.isfinite(gam3.coef_).all()
    assert np.isfinite(gam3.statistics_["cov"]).all()

    # extreme feature scale: d spans > 1/sqrt(EPS), mask must engage
    X4 = rng.uniform(0, 1, (300, 1)) * 1e9
    y4 = 3e9 * X4[:, 0] + rng.normal(0, 1e7, 300)
    gam4 = LinearGAM(s(0, n_splines=10), lam=0.0).fit(X4, y4)
    assert np.isfinite(gam4.coef_).all()
    assert np.isfinite(gam4.statistics_["cov"]).all()
    assert np.isfinite(gam4.predict(X4)).all()
