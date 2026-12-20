"""sklearn clone/get_params contract for the distribution params of the
parametric GAM subclasses.

sklearn's clone() rebuilds an estimator from get_params(deep=False).
The four parametric subclasses (TGAM, TweedieGAM, QuantileGAM,
NegativeBinomialGAM) consume their ctor param into a distribution
instance at construction and exclude ``distribution`` from get_params,
so a bare clone() — and cross_val_score, which clones per fold —
silently reverted the param to its default. The contract:

- the ctor param is a get_params(deep=False) key, read live from
  ``self.distribution`` (a view: no mirror attribute, no
  validation-time sync);
- set_params(<param>=v) routes into the distribution, with the same
  validate-at-fit semantics as the nested ``distribution__<param>``
  route;
- clone() round-trips both the configured and the tampered value.
"""

import numpy as np
import pytest
from sklearn.base import clone
from sklearn.model_selection import cross_val_score

from origam import TGAM, NegativeBinomialGAM, QuantileGAM, TweedieGAM, s

# (estimator class, ctor/distribution param, a configured value, a
# second in-domain value used as the tampered target)
CASES = [
    (TGAM, "df", 7.0, 11.0),
    (TweedieGAM, "power", 1.7, 1.2),
    (QuantileGAM, "quantile", 0.3, 0.6),
    (NegativeBinomialGAM, "alpha", 2.0, 3.0),
]
IDS = [c[0].__name__ for c in CASES]


@pytest.mark.parametrize("klass,param,value,tampered", CASES, ids=IDS)
def test_clone_roundtrips_distribution_param(klass, param, value, tampered):
    """clone() must rebuild the configured distribution param."""
    gam = klass(s(0), **{param: value})
    c = clone(gam)
    assert getattr(c.distribution, param) == value


@pytest.mark.parametrize("klass,param,value,tampered", CASES, ids=IDS)
def test_get_params_exposes_live_distribution_param(klass, param, value, tampered):
    """The ctor param is a get_params(deep=False) key, read live from
    self.distribution: a nested tamper is reported faithfully, so
    get_params can never go stale."""
    gam = klass(s(0), **{param: value})
    assert gam.get_params(deep=False)[param] == value
    assert not hasattr(gam, param)  # the view, not a mirror attribute

    gam.set_params(**{f"distribution__{param}": tampered})
    assert gam.get_params(deep=False)[param] == tampered


@pytest.mark.parametrize("klass,param,value,tampered", CASES, ids=IDS)
def test_set_params_routes_ctor_param_into_distribution(
    klass, param, value, tampered
):
    """set_params(<param>=v) reaches self.distribution: the top-level
    spelling of the existing nested route."""
    gam = klass(s(0))
    gam.set_params(**{param: value})
    assert getattr(gam.distribution, param) == value


@pytest.mark.parametrize("klass,param,value,tampered", CASES, ids=IDS)
def test_clone_after_nested_tamper_roundtrips(klass, param, value, tampered):
    """clone() must honor a distribution__<param> tamper rather than the
    ctor value: no view/sync may clobber the tampered state."""
    gam = klass(s(0), **{param: value})
    gam.set_params(**{f"distribution__{param}": tampered})
    c = clone(gam)
    assert getattr(c.distribution, param) == tampered


def test_cross_val_score_folds_carry_configured_param():
    """cross_val_score clones the estimator per fold: every fold must
    keep the configured df (the silent-victim case of the bug)."""
    rng = np.random.default_rng(11)
    X = rng.uniform(0, 1, 40)[:, None]
    y = rng.normal(0, 1, 40)
    scores = cross_val_score(
        TGAM(s(0, n_splines=5), df=7.0),
        X,
        y,
        cv=2,
        scoring=lambda est, X, y: est.distribution.df,
    )
    assert list(scores) == [7.0, 7.0]


def test_top_level_route_stays_fail_closed_at_fit():
    """The top-level route lands in the same state as the nested route:
    validated at fit, not at set time (QuantileGAM validates the
    quantile in _validate_params)."""
    X = np.linspace(0, 1, 40)[:, None]
    y = np.linspace(0, 1, 40)
    gam = QuantileGAM(s(0, n_splines=5))
    gam.set_params(quantile=0.0)
    with pytest.raises(ValueError):
        gam.fit(X, y)
