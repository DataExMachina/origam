"""Model persistence tests: save/load without pickle (#491, #344)."""

import json

import numpy as np
import pytest

from pygam import LinearGAM, LogisticGAM, PoissonGAM, s
from pygam.pygam import GAM


@pytest.fixture
def fitted_linear():
    rng = np.random.default_rng(0)
    X = rng.uniform(0, 1, 80)[:, None]
    y = np.sin(2 * np.pi * X[:, 0]) + rng.normal(0, 0.1, 80)
    return LinearGAM(s(0)).fit(X, y), X, y


def test_save_load_roundtrip_predictions(fitted_linear, tmp_path):
    gam, X, y = fitted_linear
    path = tmp_path / "model.gam"
    gam.save(path)

    loaded = GAM.load(path)
    assert isinstance(loaded, LinearGAM)
    assert np.allclose(loaded.coef_, gam.coef_)
    assert np.allclose(loaded.predict(X), gam.predict(X))
    assert np.isclose(loaded.statistics_["edof"], gam.statistics_["edof"])
    assert np.isclose(loaded.statistics_["AIC"], gam.statistics_["AIC"])


def test_save_load_logistic_classes(fitted_linear, tmp_path):
    _, X, _ = fitted_linear
    y = np.where(X[:, 0] > 0.5, "yes", "no")
    gam = LogisticGAM(s(0)).fit(X, y)
    path = tmp_path / "clf.gam"
    gam.save(path)

    loaded = GAM.load(path)
    assert list(loaded.classes_) == list(gam.classes_)
    assert set(np.unique(loaded.predict(X))) <= {"no", "yes"}


def test_saved_file_contains_no_pickle(tmp_path, fitted_linear):
    """The archive must load with allow_pickle=False (issue #344)."""
    gam, _, _ = fitted_linear
    path = tmp_path / "model.gam"
    gam.save(path)

    with np.load(path, allow_pickle=False) as data:
        json.loads(str(data["meta"]))  # metadata is plain json
        assert "coef_" in data


def test_save_unfitted_raises(fitted_linear, tmp_path):
    _, _, _ = fitted_linear
    with pytest.raises(AttributeError, match="fit first"):
        LinearGAM(s(0)).save(tmp_path / "unfitted.gam")


def test_load_wrong_class_raises(fitted_linear, tmp_path):
    gam, _, _ = fitted_linear
    path = tmp_path / "model.gam"
    gam.save(path)
    with pytest.raises(ValueError, match="LinearGAM"):
        PoissonGAM.load(path)
