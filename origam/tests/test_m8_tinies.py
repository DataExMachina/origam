"""M8 Run A tests: the tiny-code batch (#270, #255, #316/#315) and the
fit_fs gate (the merge-review follow-up).

Contract: fit_fs raises for any non-NormalDist distribution (the exact
gate, mirroring the REML statistics gate - the "gauss" name-substring
let inv_gauss through and would apply the Gaussian Fellner-Schall
update to it); GAM.sample takes random_state for reproducible posterior
draws and restores the global RNG state, on success and on failure
(#255); a non-converging fit raises a filterable UserWarning on both
PIRLS paths (#270 - the standard suppression mechanism; gridsearch's
own progress bar was already switchable via progress=False); summary()
writes the table to a text handle instead of stdout and/or returns the
machine-readable statistics dictionary with per-term lambda / EDoF /
p-values (#316, #315).
"""

import contextlib
import io
import warnings

import numpy as np
import pytest

from origam import GAM, LinearGAM, s


def _wiggly_fixture(n=200, seed=11):
    rng = np.random.default_rng(seed)
    x = rng.uniform(0, 1, n)
    y = np.sin(3 * np.pi * x) * x + rng.normal(0, 0.05, n)
    return x[:, None], y


def _linear_fixture(n=200, seed=11):
    rng = np.random.default_rng(seed)
    x = rng.uniform(0, 1, n)
    y = 2.0 * x + rng.normal(0, 0.1, n)
    return x[:, None], y


def test_fit_fs_gated_to_normal():
    """fit_fs implements the Gaussian Fellner-Schall update: any non-
    NormalDist distribution must raise NotImplementedError. The
    inv_gauss case is the regression gate - the name-substring
    predicate let it through ("gauss" in "invgaussdist")."""
    X, y = _linear_fixture()
    gam_lin = LinearGAM(s(0, n_splines=10)).fit(X, y)
    gam_lin.fit_fs(X, y)  # the Gaussian path: no raise
    assert gam_lin._is_fitted

    yi = np.abs(y) + 0.5
    gam_ig = GAM(s(0, n_splines=10), distribution="inv_gauss", link="identity")
    gam_ig.fit(X, yi)
    with pytest.raises(NotImplementedError):
        gam_ig.fit_fs(X, yi)


def test_sample_random_state():
    """#255: random_state pins the posterior draws (the bootstrap,
    coefficient, and response sampling all ride the legacy global RNG,
    so seed-and-restore around the call is exact)."""
    X, y = _linear_fixture()
    gam = LinearGAM(s(0, n_splines=10)).fit(X, y)
    d1 = gam.sample(X, y, quantity="y", n_draws=8, n_bootstraps=3, random_state=42)
    d2 = gam.sample(X, y, quantity="y", n_draws=8, n_bootstraps=3, random_state=42)
    assert d1.shape == (8, len(X))
    assert np.array_equal(d1, d2)
    d3 = gam.sample(X, y, quantity="y", n_draws=8, n_bootstraps=3)
    d4 = gam.sample(X, y, quantity="y", n_draws=8, n_bootstraps=3)
    assert not np.array_equal(d3, d4)


def test_sample_restores_global_rng():
    """#255: the global numpy RNG state is restored, so callers seeding
    externally are unaffected by a seeded sample() call."""
    X, y = _linear_fixture()
    gam = LinearGAM(s(0, n_splines=10)).fit(X, y)
    np.random.seed(7)
    before = np.random.get_state()
    gam.sample(X, y, quantity="y", n_draws=4, n_bootstraps=2, random_state=99)
    after = np.random.get_state()
    assert after[0] == before[0]
    assert np.array_equal(after[1], before[1])
    assert after[2:] == before[2:]


def test_sample_rng_restored_on_failure(monkeypatch):
    """#255: the finally-restore holds when the sampling fails midway."""
    X, y = _linear_fixture()
    gam = LinearGAM(s(0, n_splines=10)).fit(X, y)

    def _boom(*args, **kwargs):
        raise RuntimeError("boom")

    monkeypatch.setattr(gam, "_sample_coef", _boom)
    np.random.seed(7)
    before = np.random.get_state()
    with pytest.raises(RuntimeError, match="boom"):
        gam.sample(X, y, quantity="y", random_state=42)
    after = np.random.get_state()
    assert after[0] == before[0]
    assert np.array_equal(after[1], before[1])
    assert after[2:] == before[2:]


def test_pirls_non_convergence_warns_and_filters():
    """#270: a non-converging fit raises a filterable UserWarning on
    both PIRLS paths, and the standard warning filters silence it."""
    X, y = _wiggly_fixture()
    for chunk in (None, 100):
        # the warning is raised (a fresh model per fit: a warm-started
        # refit can converge in one exact solve and warn nothing)
        with pytest.warns(UserWarning, match="did not converge"):
            gam = LinearGAM(s(0, n_splines=10), tol=1e-12, max_iter=1)
            if chunk is None:
                gam.fit(X, y)
            else:
                gam.fit(X, y, chunk_size=chunk)

        # ...and is suppressible through the standard filters
        with warnings.catch_warnings(record=True) as rec:
            warnings.simplefilter("always")
            warnings.filterwarnings("ignore", message="did not converge")
            gam = LinearGAM(s(0, n_splines=10), tol=1e-12, max_iter=1)
            if chunk is None:
                gam.fit(X, y)
            else:
                gam.fit(X, y, chunk_size=chunk)
        assert not [w for w in rec if "did not converge" in str(w.message)]


def test_summary_file_and_dict():
    """#316/#315: summary writes the table to a text handle instead of
    stdout, and/or returns the machine-readable stats dict with
    per-term lam / EDoF / p-values; the default call still prints to
    stdout and returns None."""
    X, y = _linear_fixture()
    gam = LinearGAM(s(0, n_splines=10)).fit(X, y)

    # default: prints to stdout, returns None
    with contextlib.redirect_stdout(io.StringIO()) as cap:
        assert gam.summary() is None
    assert "Effective DoF" in cap.getvalue()

    # file: the table goes to the handle, nothing to stdout
    buf = io.StringIO()
    with contextlib.redirect_stdout(io.StringIO()) as cap:
        assert gam.summary(file=buf) is None
    assert cap.getvalue() == ""
    assert "Effective DoF" in buf.getvalue()
    assert "Significance codes" in buf.getvalue()

    # dict: the machine-readable stats incl. per-term values
    with contextlib.redirect_stdout(io.StringIO()):
        d = gam.summary(return_dict=True)
    assert d["distribution"] == "NormalDist"
    assert d["link"] == "IdentityLink"
    assert np.isfinite(d["edof"]) and np.isfinite(d["AIC"])
    assert np.isfinite(d["AICc"]) and np.isfinite(d["scale"])
    # exactly one of GCV / UBRE, keyed by the known-scale flag
    assert ("GCV" in d) != ("UBRE" in d)
    assert np.isfinite(d.get("GCV", d.get("UBRE")))
    # the intercept term is listed last, with lam None and edof 1
    assert len(d["terms"]) == 2
    t = d["terms"][0]
    assert np.isfinite(t["edof"]) and np.isfinite(t["lam"])
    assert 0.0 <= t["p_value"] <= 1.0
    assert d["terms"][1]["lam"] is None
    assert d["terms"][1]["edof"] == 1.0

    # combined: the table to the handle AND the dict returned
    buf2 = io.StringIO()
    with contextlib.redirect_stdout(io.StringIO()) as cap:
        d2 = gam.summary(file=buf2, return_dict=True)
    assert cap.getvalue() == ""
    assert "Effective DoF" in buf2.getvalue()
    assert d2["edof"] == d["edof"]
