"""Regression tests for issues #534/#367: LogitLink overflow produces NaN."""

import warnings

import numpy as np

from origam import LogisticGAM, s
from origam.distributions import BinomialDist
from origam.links import LogitLink


def test_logit_mu_finite_for_extreme_linear_predictor():
    lp = np.array([-800.0, -50.0, 0.0, 50.0, 800.0])
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        mu = LogitLink().mu(lp, BinomialDist())
    assert np.isfinite(mu).all()
    assert np.allclose(mu[:2], 0.0)
    assert np.allclose(mu[-1], 1.0)


def test_logit_gradient_never_nan():
    link = LogitLink()
    mu = link.mu(np.array([-800.0, 0.0, 800.0]), BinomialDist())
    grad = link.gradient(mu, BinomialDist())
    assert not np.isnan(grad).any()


def test_logistic_gam_separable_data_predicts_finite():
    x = np.linspace(0, 1, 200)
    y = (x > 0.5).astype(float)
    gam = LogisticGAM(s(0)).fit(x[:, None], y)
    assert np.isfinite(gam.predict_mu(x[:, None])).all()
