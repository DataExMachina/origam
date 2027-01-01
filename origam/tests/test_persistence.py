"""Model persistence tests: save/load without pickle (#491, #344)."""

import json
from copy import deepcopy

import numpy as np
import pytest

from origam import LinearGAM, LogisticGAM, PoissonGAM, s
from origam.origam import GAM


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


def test_save_load_logistic_classes(tmp_path):
    rng = np.random.default_rng(1)
    X = rng.uniform(0, 1, 80)[:, None]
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
        json.loads(str(data["meta"]))
        assert "coef_" in data


def test_save_unfitted_raises(tmp_path):
    with pytest.raises(AttributeError, match="fit first"):
        LinearGAM(s(0)).save(tmp_path / "unfitted.gam")


def test_load_wrong_class_raises(fitted_linear, tmp_path):
    gam, _, _ = fitted_linear
    path = tmp_path / "model.gam"
    gam.save(path)
    with pytest.raises(ValueError, match="LinearGAM"):
        PoissonGAM.load(path)


def _saved_without_wald_cov(gam, path):
    """What save() wrote before the intervals got their own covariance."""
    gam.save(path)
    with np.load(path) as data:
        arrays = {k: data[k] for k in data.files if k != "stat__wald_cov"}
    with open(path, "wb") as fh:
        np.savez(fh, **arrays)


def test_a_model_from_an_older_archive_can_be_saved_again(fitted_linear, tmp_path):
    """save() wrote an archive that load() refused: a None among the arrays."""
    gam, X, _ = fitted_linear
    _saved_without_wald_cov(gam, tmp_path / "old.gam")
    LinearGAM.load(tmp_path / "old.gam").save(tmp_path / "again.gam")
    again = LinearGAM.load(tmp_path / "again.gam")
    np.testing.assert_array_equal(
        again.confidence_intervals(X), gam.confidence_intervals(X)
    )


def test_an_older_pickled_model_can_be_saved(fitted_linear, tmp_path):
    """Such a model has no covariance for the tests: save() must not need it."""
    gam, X, _ = fitted_linear
    state = {k: v for k, v in gam.__dict__.items() if k != "_wald_cov"}
    old = LinearGAM()
    old.__dict__ = state
    old.save(tmp_path / "old.gam")
    loaded = LinearGAM.load(tmp_path / "old.gam")
    np.testing.assert_array_equal(loaded.predict(X), gam.predict(X))


def test_a_failed_save_keeps_the_previous_archive(fitted_linear, tmp_path):
    """save() emptied the file first: an error cost the model already there."""
    gam, _, _ = fitted_linear
    path = tmp_path / "model.gam"
    gam.save(path)
    before = path.read_bytes()
    broken = deepcopy(gam)
    del broken.statistics_["se"]
    with pytest.raises(KeyError):
        broken.save(path)
    assert path.read_bytes() == before
