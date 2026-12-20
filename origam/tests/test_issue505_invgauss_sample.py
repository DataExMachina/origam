"""Regression test for issue #505: InvGaussDist.sample with scale=None."""

import numpy as np
import pytest

from origam.distributions import InvGaussDist


def test_sample_with_known_scale():
    draws = InvGaussDist(scale=2.0).sample(np.array([1.0, 2.0, 3.0]))
    assert draws.shape == (3,)
    assert np.isfinite(draws).all()


def test_sample_without_scale_raises_value_error():
    with pytest.raises(ValueError, match="scale"):
        InvGaussDist().sample(np.array([1.0, 2.0, 3.0]))
