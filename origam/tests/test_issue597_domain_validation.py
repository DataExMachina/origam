"""Regression test for issue #597: per-family response domain validation."""

import numpy as np
import pytest

from origam import GammaGAM, PoissonGAM, s


def test_gamma_gam_rejects_zero_response():
    rng = np.random.default_rng(0)
    X = rng.uniform(0, 1, 100)[:, None]
    y = np.linspace(0.1, 2.0, 100)
    y[10] = 0.0
    with pytest.raises(ValueError, match="domain"):
        GammaGAM(s(0)).fit(X, y)


def test_poisson_gam_accepts_zero_response():
    rng = np.random.default_rng(1)
    X = rng.uniform(0, 1, 100)[:, None]
    y = rng.poisson(np.exp(0.3 + np.sin(2 * np.pi * X[:, 0]))).astype(float)
    PoissonGAM(s(0)).fit(X, y)  # y=0 is in the Poisson domain: must not raise
