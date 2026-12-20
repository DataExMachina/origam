"""Regression test for issue #536: InvGaussDist.log_pdf parameter mapping."""

import numpy as np

from origam.distributions import InvGaussDist


def test_log_pdf_matches_glm_wald_density():
    dist = InvGaussDist(scale=2.0)
    y = np.array([0.5, 1.0, 2.0])
    mu = np.array([1.0, 1.5, 1.2])
    weights = np.array([1.0, 2.0, 0.5])
    dispersion = dist.scale / weights  # phi / w
    density = (2 * np.pi * dispersion * y**3) ** -0.5 * np.exp(
        -((y - mu) ** 2) / (2 * dispersion * mu**2 * y)
    )
    expected = np.log(density)
    assert np.allclose(dist.log_pdf(y, mu, weights=weights), expected, rtol=1e-10)
