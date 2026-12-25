"""PIRLS on the structured design: products, masked rows, chunks, REML."""

import numpy as np
import pytest

from origam import GAM, ExpectileGAM, LinearGAM, LogisticGAM, PoissonGAM, s, te
from origam._design import Design


def data(n=400):
    rng = np.random.default_rng(0)
    X = rng.uniform(0, 1, (n, 2))
    return rng, X, np.sin(6 * X[:, 0]) + X[:, 1]


def test_constant_weights_need_one_product(monkeypatch):
    """Gaussian PIRLS: X'WX is the same at every iteration, and it is also
    the information matrix of the REML statistic."""
    rng, X, y = data()
    calls = []
    original = Design.gram
    monkeypatch.setattr(
        Design, "gram", lambda self, *args: calls.append(1) or original(self, *args)
    )
    gam = LinearGAM(s(0) + s(1)).fit(X, y + rng.normal(0, 0.1, len(y)))
    assert len(gam.logs_["diffs"]) > 1
    assert len(calls) == 1


@pytest.mark.parametrize("chunk_size", [1, 37, 10_000])
def test_a_chunked_fit_is_the_same_fit(chunk_size):
    rng, X, eta = data()
    y = rng.poisson(np.exp(eta))
    whole = PoissonGAM(s(0) + s(1)).fit(X, y)
    chunked = PoissonGAM(s(0) + s(1)).fit(X, y, chunk_size=chunk_size)
    np.testing.assert_allclose(chunked.coef_, whole.coef_, rtol=1e-8)
    for key in ("edof", "AIC", "UBRE"):
        assert chunked.statistics_[key] == pytest.approx(whole.statistics_[key])
    assert len(chunked.logs_["deviance"]) == len(whole.logs_["deviance"])


def test_an_unsolvable_chunked_fit_raises(monkeypatch):
    """The dense fallback would allocate the n x m array chunks avoid."""
    monkeypatch.setattr("origam.origam.solve_normal_equations", lambda A, b: None)
    _, X, y = data()
    with pytest.raises(ValueError, match="chunk"):
        LinearGAM(s(0)).fit(X, y, chunk_size=100)


def test_masked_rows_contribute_exact_zeros(monkeypatch):
    """Where the mean saturates the weight and the working response are nan.
    A stored design would survive 0 * nan through the dense fallback,
    silently and slowly; a chunked one has no fallback."""
    rng, X, _ = data()
    x, coin = X[:, 0], rng.uniform(size=len(X)) < 0.5
    y = np.where(x < 0.35, 0, np.where(x > 0.65, 1, coin)).astype(int)
    masked = []
    original = GAM._mask

    def spy(self, weights):
        mask = original(self, weights)
        masked.append((~mask).sum())
        return mask

    monkeypatch.setattr(GAM, "_mask", spy)
    gam = GAM(s(0, lam=1e-3), distribution="binomial", link="logit", tol=1e-8)
    with np.errstate(all="ignore"):
        gam.fit(X, y, chunk_size=64)
    assert masked[-1] > 0, "precondition: some means must saturate"
    assert np.isfinite(gam.coef_).all()
    assert np.isfinite(gam.statistics_["cov"]).all()


def test_reml_uses_the_sample_weights_not_the_working_weights():
    """ExpectileGAM has asymmetric working weights: its REML must not reuse
    the information matrix of the last PIRLS step."""
    rng, X, y = data()
    weights = rng.uniform(0.5, 2, len(y)).astype("f")
    y = y + rng.normal(0, 0.1, len(y))
    gam = ExpectileGAM(s(0) + s(1), expectile=0.8).fit(X, y, weights=weights)
    mm, P = gam._modelmat(X).toarray(), gam.terms.build_penalties().toarray()
    spectrum = np.linalg.eigvalsh(P)
    scale, coef = gam.statistics_["scale"], gam.coef_
    expected = (
        gam.statistics_["deviance"] * scale**2
        + coef @ P @ coef
        + np.linalg.slogdet(mm.T @ (weights[:, None] * mm) + P)[1]
        - np.log(spectrum[spectrum > 1e-10 * spectrum.max()]).sum()
    )
    assert gam.statistics_["REML"] == pytest.approx(expected, rel=1e-8)


def test_statistics_never_factor_the_n_rows(monkeypatch):
    """A QR of the design costs n m^2 flops and the n x m array itself."""
    rng, X, y = data(3000)
    rows = []
    original = np.linalg.qr
    monkeypatch.setattr(
        np.linalg,
        "qr",
        lambda a, *args, **kw: rows.append(len(a)) or original(a, *args, **kw),
    )
    LinearGAM(s(0) + s(1)).fit(X, y)
    noisy = y + rng.normal(0, 1, len(y)) > 1
    LogisticGAM(s(0) + te(0, 1, n_splines=6)).fit(X, noisy.astype(int))
    assert max(rows, default=0) < len(X)
