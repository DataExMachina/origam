"""The penalty of a cyclic spline goes around the circle.

It is the sum of the squared differences of the coefficients, the first one
following the last one: that of mgcv's ``bs="cp"``. The matrix tied the first
coefficients to the wrong ones, so a fit depended on where the circle is cut.
"""

import numpy as np
import pytest

from origam import LinearGAM, s, te
from origam.penalties import periodic


def noisy_wave(n=400):
    rng = np.random.default_rng(0)
    x = rng.uniform(size=n)
    return x, 3 + np.cos(2 * np.pi * x) + rng.normal(scale=0.5, size=n)


def cyclic(lam=10):
    return s(0, basis="cp", n_splines=10, edge_knots=[0, 1], lam=lam)


@pytest.mark.parametrize("order", [1, 2, 3])
@pytest.mark.parametrize("n", [2, 5, 12])
def test_penalty_sums_the_squared_differences_around_the_circle(n, order):
    coef = np.random.default_rng(n).normal(size=n)
    differences = coef
    for _ in range(order):
        differences = np.roll(differences, -1) - differences
    P = periodic(n, None, derivative=order).toarray()
    np.testing.assert_allclose(coef @ P @ coef, differences @ differences)


def test_the_fit_does_not_depend_on_where_the_circle_is_cut():
    x, y = noisy_wave()
    turned = (x + 0.3) % 1  # three knots further
    fit = LinearGAM(cyclic()).fit(x[:, None], y).predict(x[:, None])
    other = LinearGAM(cyclic()).fit(turned[:, None], y).predict(turned[:, None])
    np.testing.assert_allclose(other, fit, rtol=1e-6)


def test_a_huge_penalty_leaves_a_constant():
    x, y = noisy_wave()
    gam = LinearGAM(cyclic(lam=1e9)).fit(x[:, None], y)
    assert gam.statistics_["edof"] == pytest.approx(1, abs=1e-3)
    np.testing.assert_allclose(gam.predict(x[:, None]), y.mean(), atol=1e-3)


def test_tensor_with_a_cyclic_margin():
    x, y = noisy_wave()
    X = np.column_stack([x, np.random.default_rng(1).uniform(size=len(x))])
    turned = np.column_stack([(x + 0.5) % 1, X[:, 1]])

    def fit(X):
        clock = s(0, basis="cp", n_splines=6, edge_knots=[0, 1])
        gam = LinearGAM(te(clock, s(1, n_splines=5), lam=10)).fit(X, y)
        return gam.predict(X)

    np.testing.assert_allclose(fit(turned), fit(X), rtol=1e-6)
