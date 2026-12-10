"""Review-round regression tests for sklearn-compat persistence and cloning."""

import numpy as np
import pytest
from sklearn.base import clone

from pygam import LinearGAM, s
from pygam.pygam import GAM


def _data():
    rng = np.random.default_rng(0)
    X = rng.uniform(0, 1, 60)[:, None]
    y = np.sin(2 * np.pi * X[:, 0]) + rng.normal(0, 0.1, 60)
    return X, y


def test_plain_gam_save_load_roundtrip(tmp_path):
    """GAM archives must not recurse in GAM.load's class dispatch."""
    X, y = _data()
    gam = GAM(s(0)).fit(X, y)
    path = tmp_path / "plain.gam"
    gam.save(path)

    loaded = GAM.load(path)
    assert isinstance(loaded, GAM)
    assert np.allclose(loaded.predict(X), gam.predict(X))


def test_fitted_clone_preserves_auto_path_plurals():
    """fit() moves plural attrs off the model; get_params must still report
    the constructor configuration (clone keeps lam on terms='auto')."""
    X, y = _data()
    gam = LinearGAM(lam=5.0).fit(X, y)
    c = clone(gam)
    c.fit(X, y)  # terms='auto' resolves at fit time
    assert [t.lam for t in c.terms if not t.isintercept] == [[5.0]]
    assert not np.allclose(c.coef_, LinearGAM(s(0)).fit(X, y).coef_)


def test_set_params_terms_visible_to_clone():
    X, y = _data()
    gam = LinearGAM(s(0)).fit(X, y)
    gam.set_params(terms=s(0) + s(0))
    c = clone(gam)
    assert len(c.terms) == len(gam.terms)
    assert repr(c.terms) == repr(gam.terms)


def test_set_params_accepts_single_term():
    X, y = _data()
    gam = LinearGAM(s(0)).fit(X, y)
    gam.set_params(terms=s(0, n_splines=9))
    c = clone(gam)  # a raw Term must have been normalized to a TermList
    c.fit(X, y)
    assert [t.n_splines for t in c.terms if not t.isintercept] == [9]


def _save_with_meta(gam, meta_override, tmp_path):
    import json

    path = tmp_path / "crafted.gam"
    gam.save(path)
    with np.load(path, allow_pickle=False) as data:
        meta = json.loads(str(data["meta"]))
        arrays = {k: data[k] for k in data.files if k != "meta"}
    meta.update(meta_override)
    with open(path, "wb") as fh:
        np.savez(fh, meta=np.array(json.dumps(meta)), **arrays)
    return path


def test_load_malformed_meta_raises_value_error(tmp_path):
    X, y = _data()
    gam = LinearGAM(s(0)).fit(X, y)

    for override in [
        {"class": {"nested": "dict"}},  # non-string class -> dispatch fails
        {"term_knots": "not-a-list"},  # non-iterable knots
    ]:
        path = _save_with_meta(gam, override, tmp_path)
        with pytest.raises(ValueError, match="not a valid pyGAM archive"):
            GAM.load(path)

    # structurally present but inconsistent values fail closed as well
    path = _save_with_meta(gam, {"classes_": 5}, tmp_path)
    with pytest.raises(ValueError, match="inconsistent"):
        GAM.load(path)


def test_load_rejects_inconsistent_coef_shape(tmp_path):
    import json

    X, y = _data()
    gam = LinearGAM(s(0)).fit(X, y)
    path = tmp_path / "model.gam"
    gam.save(path)
    with np.load(path, allow_pickle=False) as data:
        meta = json.loads(str(data["meta"]))
        arrays = {k: data[k] for k in data.files if k != "meta"}
    arrays["coef_"] = np.vstack([arrays["coef_"], arrays["coef_"]])
    with open(path, "wb") as fh:
        np.savez(fh, meta=np.array(json.dumps(meta)), **arrays)
    with pytest.raises(ValueError, match="inconsistent"):
        GAM.load(path)
