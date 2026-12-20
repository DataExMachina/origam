"""Regression test for issue #230: plural kwarg distribution vs validation order."""

import numpy as np

from origam import LinearGAM, s


def test_n_splines_and_spline_order_distributed_together():
    rng = np.random.default_rng(0)
    X = rng.uniform(0, 1, (100, 4))
    y = X[:, 0] + rng.normal(0, 0.1, 100)
    # n_splines=[2, ...] is invalid while spline_order is still the default 3;
    # validation must consider the final state of all plural kwargs.
    gam = LinearGAM(
        s(0) + s(1) + s(2) + s(3),
        n_splines=[2, 100, 10, 5],
        spline_order=[1, 3, 1, 3],
    )
    gam.fit(X, y)
    assert len(gam.coef_) > 0
