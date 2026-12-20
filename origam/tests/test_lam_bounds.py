"""lam_bounds: minimum smoothing via Wood's H matrix (M3-07, #26).

Wood (2006) pg 177: H is any positive semidefinite matrix added to the
total penalty; H = b*S imposes a lower bound b on the smoothing
associated with penalty S. In pyGAM the total penalty is linear in lam,
so H == adding b to lam: lam=0 with lam_bounds=b must equal lam=b.
"""

import numpy as np
import pytest

from origam import LinearGAM, s


def _data(n=400):
    rng = np.random.default_rng(0)
    X = rng.uniform(0, 1, (n, 2))
    y = np.sin(2 * np.pi * X).sum(axis=1) + rng.normal(0, 0.1, n)
    return X, y


def test_lam_bounds_equals_equivalent_lam():
    X, y = _data()
    a = LinearGAM(s(0), lam=10.0).fit(X, y)
    b = LinearGAM(s(0), lam=0.0, lam_bounds=10.0).fit(X, y)
    assert np.allclose(a.coef_, b.coef_)
    assert np.isclose(a.statistics_["edof"], b.statistics_["edof"])


def test_lam_bounds_broadcasts_across_terms():
    X, y = _data()
    a = LinearGAM(s(0) + s(1), lam=7.0).fit(X, y)
    b = LinearGAM(s(0) + s(1), lam=0.0, lam_bounds=7.0).fit(X, y)
    assert np.allclose(a.coef_, b.coef_)


def test_lam_bounds_is_additive():
    X, y = _data()
    a = LinearGAM(s(0), lam=7.0).fit(X, y)
    b = LinearGAM(s(0), lam=3.0, lam_bounds=4.0).fit(X, y)
    assert np.allclose(a.coef_, b.coef_)


def test_lam_bounds_length_must_match_penalties():
    with pytest.raises(ValueError, match="1 lam_bounds per penalty"):
        s(0, penalties=["derivative", "l2"], lam=[0.0, 0.0], lam_bounds=[1.0, 2.0, 3.0])


def test_lam_bounds_per_penalty_wood_semantics():
    """With 2 penalties, H must be b1*S1 + b2*S2 (Wood pg 177): lam=0 with
    per-penalty bounds equals the equivalent per-penalty lam fit."""
    X, y = _data()
    term_a = s(0, penalties=["derivative", "l2"], lam=[0.0, 0.0], lam_bounds=[3.0, 7.0])
    term_b = s(0, penalties=["derivative", "l2"], lam=[3.0, 7.0])
    a = LinearGAM(term_a).fit(X, y)
    b = LinearGAM(term_b).fit(X, y)
    assert np.allclose(a.coef_, b.coef_)
    assert np.isclose(a.statistics_["edof"], b.statistics_["edof"])


def test_lam_bounds_scalar_broadcasts_to_all_penalties():
    """The length-1 broadcast through a real fit: identical to the
    equivalent lam on a 2-penalty term."""
    X, y = _data()
    a = LinearGAM(
        s(0, penalties=["derivative", "l2"]), lam=[7.0, 7.0]
    ).fit(X, y)
    b = LinearGAM(
        s(0, penalties=["derivative", "l2"]), lam=[0.0, 0.0], lam_bounds=7.0
    ).fit(X, y)
    assert np.allclose(a.coef_, b.coef_)


def test_lam_bounds_survives_get_params_and_clone():
    from sklearn.base import clone

    gam = LinearGAM(s(0), lam=3.0, lam_bounds=4.0)
    c = clone(gam)
    assert [list(np.atleast_1d(t.lam_bounds)) for t in c.terms if not t.isintercept] == [
        [4.0]
    ]
