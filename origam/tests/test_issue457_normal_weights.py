"""Regression test for issue #457: NormalDist.log_pdf applies weights to the std."""

import numpy as np
import scipy.stats as sp_stats

from origam.distributions import NormalDist


def test_log_pdf_weights_enter_variance_not_std():
    dist = NormalDist(scale=2.0)
    y = np.array([1.0, 2.0, 3.0])
    mu = np.array([0.0, 1.0, 2.5])
    weights = np.array([4.0, 0.25, 1.0])
    expected = sp_stats.norm.logpdf(y, loc=mu, scale=2.0 / np.sqrt(weights))
    assert np.allclose(dist.log_pdf(y, mu, weights=weights), expected)
