"""Regression test for issue #592: UBRE score shifted by bitwise ~ on a bool."""

import numpy as np

from origam import PoissonGAM, s


def test_ubre_matches_hand_computed_value():
    rng = np.random.default_rng(0)
    n = 500
    x = rng.uniform(0, 1, n)
    mu_true = np.exp(0.5 + np.sin(2 * np.pi * x))
    y = rng.poisson(mu_true).astype(float)
    gam = PoissonGAM(s(0)).fit(x[:, None], y)

    dev = gam.distribution.deviance(
        y=y, mu=gam.predict_mu(x[:, None]), scaled=False
    ).sum()
    edof = gam.statistics_["edof"]
    scale = gam.distribution.scale
    gamma = 1.4
    # Wood 2006, pg. 177-182, with add_scale=True (the default):
    # UBRE = dev/n + 2 * gamma * edof * scale / n
    expected = dev / n + 2.0 * gamma / n * edof * scale
    assert np.isclose(gam.statistics_["UBRE"], expected, rtol=1e-8)
