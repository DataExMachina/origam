"""Review-round regression tests for sklearn-compat persistence and cloning."""

import numpy as np
import pytest
from sklearn.base import clone

from origam import LinearGAM, s
from origam.origam import GAM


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
        with pytest.raises(ValueError, match="not a valid origam archive"):
            GAM.load(path)

    # structurally present but inconsistent values fail closed as well
    path = _save_with_meta(gam, {"classes_": 5}, tmp_path)
    with pytest.raises(ValueError, match="inconsistent"):
        GAM.load(path)


def test_load_tells_a_missing_file_from_a_damaged_one(tmp_path):
    """Both came out as "not a valid archive", and an empty file as EOFError."""
    path = tmp_path / "model.npz"
    with pytest.raises(FileNotFoundError):
        LinearGAM.load(path)

    X, y = _data()
    LinearGAM(s(0)).fit(X, y).save(path)
    saved = path.read_bytes()
    for damaged in (b"", b"not an archive", saved[: len(saved) // 2]):
        path.write_bytes(damaged)
        with pytest.raises(ValueError, match="not a valid origam archive"):
            LinearGAM.load(path)


def test_unknown_objective_is_named():
    X, y = _data()
    with pytest.raises(ValueError, match="objective must be in .* found REML"):
        LinearGAM(s(0)).gridsearch(X, y, objective="REML", progress=False)


def test_set_params_terms_then_clone_no_keyerror():
    """set_params(terms=...) on a plural-constructed model must survive
    sklearn's clone round-trip (constructor plurals + explicit terms)."""
    m = LinearGAM(lam=5.0)
    m.set_params(terms=s(0))
    c = clone(m)  # must not raise KeyError: 'lam'
    assert [t.lam for t in c.terms if not t.isintercept] == [[5.0]]


def test_set_params_lam_survives_fit_and_clone():
    X, y = _data()
    m = LinearGAM(lam=5.0)
    m.set_params(lam=10.0)
    m.fit(X, y)
    c = clone(m)
    c.fit(X, y)
    assert [t.lam for t in c.terms if not t.isintercept] == [[10.0]]


def _flatten_lam(gam):
    return [list(np.atleast_1d(t.lam)) for t in gam.terms if not t.isintercept]


def test_clone_of_gridsearch_result_uses_selected_lam():
    X, y = _data()
    gam = LinearGAM(s(0), lam=5.0)
    gam.gridsearch(X, y, lam=[0.1, 1.0], progress=False)
    selected = _flatten_lam(gam)
    c = clone(gam)
    assert _flatten_lam(c) == selected


def test_clone_preserves_explicit_terms_set_params_lam():
    m = LinearGAM(s(0), lam=5.0)
    m.set_params(lam=10.0)
    c = clone(m)
    assert [t.lam for t in c.terms if not t.isintercept] == [[10.0]]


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
