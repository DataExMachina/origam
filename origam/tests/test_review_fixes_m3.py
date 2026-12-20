"""Review-round regression tests for M3 (gridsearch parity + validation)."""

import numpy as np
import pytest

from origam import LinearGAM, s


def _data(n=400):
    rng = np.random.default_rng(0)
    X = rng.uniform(0, 1, (n, 2))
    y = np.sin(2 * np.pi * X).sum(axis=1) + rng.normal(0, 0.1, n)
    return X, y


def test_parallel_gridsearch_skips_invalid_candidates_like_sequential():
    """One invalid candidate must be skipped (not abort the search) on
    both paths, with identical surviving results."""
    X, y = _data()
    lam = [0.1, "bad", 1.0]  # 'bad' fails check_param inside fit

    seq = LinearGAM(s(0)).gridsearch(X, y, lam=lam, progress=False, n_jobs=1)
    par = LinearGAM(s(0)).gridsearch(X, y, lam=lam, progress=False, n_jobs=2)
    assert np.allclose(seq.lam, par.lam)
    assert np.allclose(seq.coef_, par.coef_)
    assert float(np.asarray(seq.lam).ravel()[0]) in (0.1, 1.0)


def test_gamma_validated_before_fit():
    X, y = _data()
    with pytest.raises(ValueError, match="gamma scaling should be greater than 1"):
        LinearGAM(s(0), gamma=0.5).fit(X, y)
    with pytest.raises(ValueError, match="gamma must be a real number"):
        LinearGAM(s(0), gamma="1.4").fit(X, y)


def test_lam_bounds_validated():
    X, y = _data()
    with pytest.raises(TypeError, match="lam_bounds"):
        LinearGAM(s(0), lam_bounds="bad").fit(X, y)
    with pytest.raises(ValueError, match="lam_bounds"):
        LinearGAM(s(0), lam_bounds=-1.0).fit(X, y)


def test_gridsearch_over_edge_knots_rebuilds_model_matrix(monkeypatch):
    """edge_knots_ repositions the basis: the model matrix must not be
    reused when it is searched (review round 1)."""
    from origam.origam import GAM

    X, y = _data()
    calls = []
    original = GAM._modelmat

    def spy(self, X, *args, **kwargs):
        calls.append(1)
        return original(self, X, *args, **kwargs)

    monkeypatch.setattr(GAM, "_modelmat", spy)

    gam = LinearGAM(s(0))
    gam.fit(X, y)  # compile once so edge_knots_ exists
    calls.clear()
    gam.gridsearch(
        X,
        y,
        edge_knots_=[[0.0, 1.0], [0.05, 0.95]],  # cartesian: 4 candidates
        progress=False,
    )
    assert len(calls) == 4  # one build per candidate, no reuse
