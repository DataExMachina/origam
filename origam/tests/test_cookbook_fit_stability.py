"""X6 rot-guard: the fit-stability cookbook (#448) executes end-to-end.

The cookbook (docs/cookbook-fit-stability.md) teaches the leave-one-out
sensitivity recipe on the public API; this test runs that code path so
the documented calls cannot silently drift. It also pins the recipe's
key property: the deepcopy keeps the full-fit object intact across the
refit.
"""

import numpy as np
from copy import deepcopy

from origam import LinearGAM, s


def test_cookbook_fit_stability_recipe():
    rng = np.random.default_rng(7)
    x = np.linspace(0, 1, 200)
    y = np.sin(2 * np.pi * x) + rng.normal(0, 0.3, 200)
    X = x[:, None]

    gam = LinearGAM(s(0, n_splines=20, lam=0.6)).fit(X, y)
    coef_full = gam.coef_.copy()

    mask = np.ones(len(y), dtype=bool)
    mask[-1] = False
    gam_loo = deepcopy(gam)
    gam_loo.fit(X[mask], y[mask])

    # the deepcopy kept the full-fit object intact across the refit
    assert np.allclose(gam.coef_, coef_full)

    pred_full = gam.predict(X)
    pred_loo = gam_loo.predict(X)

    eps = 1e-12
    sensitivity = np.linalg.norm(pred_full - pred_loo) / (
        np.linalg.norm(pred_full) + eps
    )
    # strictly positive: the LOO refit genuinely moves the fit (a
    # no-op recipe would print 0 and the documented workflow would be
    # vacuous)
    assert np.isfinite(sensitivity) and sensitivity > 0

    for i, term in enumerate(gam.terms):
        idx = gam.terms.get_coef_indices(i)
        shift = np.linalg.norm(gam.coef_[idx] - gam_loo.coef_[idx]) / (
            np.linalg.norm(gam.coef_[idx]) + eps
        )
        assert np.isfinite(shift) and shift > 0

    coef_shift = np.linalg.norm(gam.coef_ - gam_loo.coef_) / (
        np.linalg.norm(gam.coef_) + eps
    )
    assert np.isfinite(coef_shift) and coef_shift > 0
