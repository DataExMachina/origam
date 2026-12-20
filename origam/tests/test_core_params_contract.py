"""Contract tests for Core.get_params / set_params (issues #521, #522, #496, #580)."""

import numpy as np
import pytest

from origam import LinearGAM, s


@pytest.fixture
def fitted_gam():
    rng = np.random.default_rng(0)
    X = rng.uniform(0, 1, 50)[:, None]
    y = np.sin(2 * np.pi * X[:, 0]) + rng.normal(0, 0.1, 50)
    return LinearGAM(s(0)).fit(X, y)


def test_get_params_does_not_return_live_dict(fitted_gam):
    params = fitted_gam.get_params(deep=True)
    params["injected_key"] = 1
    assert "injected_key" not in fitted_gam.__dict__
    params.pop("terms", None)
    assert hasattr(fitted_gam, "terms")


def test_get_params_deep_excludes_fitted_state(fitted_gam):
    params = fitted_gam.get_params(deep=True)
    assert "coef_" not in params
    assert "statistics_" not in params
    assert "logs_" not in params


def test_get_params_shallow_is_sklearn_shaped(fitted_gam):
    params = fitted_gam.get_params()
    assert "max_iter" in params
    assert "coef_" not in params
    assert all(not k.startswith("_") for k in params)


def test_set_params_unknown_raises(fitted_gam):
    with pytest.raises(ValueError, match="not_a_real_param"):
        fitted_gam.set_params(not_a_real_param=1)


def test_set_params_nested_routes_to_terms(fitted_gam):
    fitted_gam.set_params(terms__n_splines=25)
    n = [t.n_splines for t in fitted_gam.terms if not t.isintercept]
    assert n == [25]


def test_set_params_cannot_shadow_methods(fitted_gam, mcycle_X_y):
    """set_params(fit=...) must not overwrite the fit method (post-m3)."""
    X, y = mcycle_X_y
    with pytest.raises(ValueError, match="shadow a method"):
        fitted_gam.set_params(fit=lambda *args, **kwargs: None)
    with pytest.raises(ValueError, match="shadow a method"):
        fitted_gam.set_params(predict=lambda *args, **kwargs: None)
    with pytest.raises(ValueError, match="shadow a method"):
        fitted_gam.set_params(fit=lambda *args, **kwargs: None, force=True)
    fitted_gam.fit(X, y)  # the real methods survived
    assert fitted_gam.predict(X).shape == (len(X),)
