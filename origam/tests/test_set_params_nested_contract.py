"""Review round-1 regression tests for the set_params nested-routing contract."""

import pytest

from origam import LinearGAM, s


def test_nested_set_params_rejects_unknown_subparam():
    gam = LinearGAM(s(0))
    with pytest.raises(ValueError, match="unknown parameter: terms__n_spliness"):
        gam.set_params(terms__n_spliness=25)  # typo'd sub-parameter


def test_nested_set_params_rejects_unknown_parent():
    gam = LinearGAM(s(0))
    with pytest.raises(ValueError, match="unknown parameter"):
        gam.set_params(not_an_attr__x=1)


def test_nested_set_params_still_routes_known_plurals():
    gam = LinearGAM(s(0))
    gam.set_params(terms__n_splines=25)
    assert [t.n_splines for t in gam.terms if not t.isintercept] == [25]
