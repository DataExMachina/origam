"""Golden comparator unit tests (M4)."""

import numpy as np
import pytest

from origam.tests.golden.compare import GoldenDriftError, compare_golden


def test_matching_outputs_pass():
    expected = {"coef_": np.array([1.0, 2.0]), "edof": np.array(3.5)}
    compare_golden({"coef_": np.array([1.0, 2.0]), "edof": np.array(3.5)}, expected)


def test_drift_beyond_tolerance_raises_with_names():
    expected = {"coef_": np.array([1.0, 2.0])}
    observed = {"coef_": np.array([1.0, 2.5])}
    with pytest.raises(GoldenDriftError) as exc:
        compare_golden(observed, expected, rtol=1e-8)
    assert "coef_" in str(exc.value)


def test_all_drifts_reported_not_just_first():
    expected = {"a": np.array([1.0]), "b": np.array([1.0]), "c": np.array([1.0])}
    observed = {"a": np.array([9.0]), "b": np.array([9.0]), "c": np.array([1.0])}
    with pytest.raises(GoldenDriftError) as exc:
        compare_golden(observed, expected, rtol=1e-8)
    message = str(exc.value)
    assert "a:" in message and "b:" in message
    assert message.count("max_rel_diff") == 2  # only the drifted keys


def test_within_tolerance_passes():
    expected = {"coef_": np.array([1.0, 2.0])}
    compare_golden({"coef_": np.array([1.0 + 5e-9, 2.0 - 5e-9])}, expected, rtol=1e-8)


def test_missing_key_fails_closed():
    with pytest.raises(GoldenDriftError, match="MISSING"):
        compare_golden(
            {"coef_": np.array([1.0])},
            {"coef_": np.array([1.0]), "se": np.array([1.0])},
        )


def test_extra_key_fails_closed():
    with pytest.raises(GoldenDriftError, match="UNEXPECTED"):
        compare_golden(
            {"coef_": np.array([1.0]), "surprise": np.array([1.0])},
            {"coef_": np.array([1.0])},
        )


def test_nan_drift_is_reported():
    with pytest.raises(GoldenDriftError, match="NaN"):
        compare_golden({"coef_": np.array([np.nan])}, {"coef_": np.array([1.0])})
    with pytest.raises(GoldenDriftError, match="NaN"):
        compare_golden({"coef_": np.array([np.inf])}, {"coef_": np.array([1.0])})


def test_nan_in_expected_is_reported():
    """A non-finite golden value must fail closed, not bless itself
    (review round 1: NaN in expected made rel=NaN and passed)."""
    with pytest.raises(GoldenDriftError, match="golden"):
        compare_golden({"coef_": np.array([1.0])}, {"coef_": np.array([np.nan])})
    with pytest.raises(GoldenDriftError, match="golden"):
        compare_golden({"coef_": np.array([1.0])}, {"coef_": np.array([np.inf])})


def test_per_key_tolerance_override():
    expected = {"cov": np.array([1.0]), "coef_": np.array([1.0])}
    compare_golden(
        {"cov": np.array([1.0 + 1e-6]), "coef_": np.array([1.0])},
        expected,
        rtol=1e-8,
        per_key_rtol={"cov": 1e-5},
    )


def test_shape_mismatch_reported():
    with pytest.raises(GoldenDriftError, match="shape"):
        compare_golden(
            {"coef_": np.array([1.0, 2.0, 3.0])}, {"coef_": np.array([1.0, 2.0])}
        )
