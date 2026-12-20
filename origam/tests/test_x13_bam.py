"""X13 track tests: the bam-style chunk-accumulated fit (#304, #187).

Contract (docs/2026-12-17-x13-bam-design-brief.md): fit(...,
chunk_size=k) runs the Wood, Goude & Shaw (2015) accumulated PIRLS -
the basis is evaluated per chunk and the m x m cross-products
accumulated, so each iteration's working set is O(m^2 + chunk*m)
instead of O(n*m) - with results identical to the direct path within
solver tolerance. chunk_size=None keeps the direct path. Memory and
equivalence are asserted; timings are not.
"""

import os
import tempfile
import tracemalloc

import numpy as np
import pytest

from origam import LinearGAM, PoissonGAM, s
from origam.origam import OptimizationError


def _gaussian_fixture(n=3000, seed=41):
    rng = np.random.default_rng(seed)
    X = rng.uniform(0, 1, (n, 2))
    y = np.sin(2 * np.pi * X[:, 0]) + 0.5 * X[:, 1] + rng.normal(0, 0.2, n)
    return X, y


def _poisson_fixture(n=3000, seed=42):
    rng = np.random.default_rng(seed)
    X = rng.uniform(0, 1, (n, 2))
    mu = np.exp(0.2 + 0.8 * np.sin(2 * np.pi * X[:, 0]))
    return X, rng.poisson(mu)


def test_bam_gaussian_equivalence():
    """RED-1 (equivalence, Gaussian): the chunked fit reproduces the
    direct fit's coefficients, scale and edof within solver tolerance
    (the same normal equations, a different summation order)."""
    X, y = _gaussian_fixture()
    direct = LinearGAM(
        s(0, n_splines=15) + s(1, n_splines=15), tol=1e-9
    ).fit(X, y)
    chunked = LinearGAM(
        s(0, n_splines=15) + s(1, n_splines=15), tol=1e-9
    ).fit(X, y, chunk_size=700)
    assert np.allclose(chunked.coef_, direct.coef_, rtol=1e-6, atol=1e-10)
    assert np.isclose(
        chunked.statistics_["scale"], direct.statistics_["scale"], rtol=1e-5
    )
    assert np.isclose(chunked.statistics_["edof"], direct.statistics_["edof"], rtol=1e-5)


def test_bam_poisson_equivalence():
    """RED-2 (equivalence, non-Gaussian): the accumulation is
    family-agnostic - the chunked Poisson fit reproduces the direct
    one."""
    X, y = _poisson_fixture()
    direct = PoissonGAM(
        s(0, n_splines=15) + s(1, n_splines=15), tol=1e-9
    ).fit(X, y)
    chunked = PoissonGAM(
        s(0, n_splines=15) + s(1, n_splines=15), tol=1e-9
    ).fit(X, y, chunk_size=700)
    assert np.allclose(chunked.coef_, direct.coef_, rtol=1e-5, atol=1e-10)
    assert np.isclose(chunked.statistics_["edof"], direct.statistics_["edof"], rtol=1e-4)


def test_bam_chunk_semantics():
    """RED-4 (chunk semantics): chunk_size >= n is one chunk;
    non-divisible and degenerate (chunk=1 on a small n) chunk sizes
    agree with the direct path."""
    X, y = _gaussian_fixture(n=300)
    direct = LinearGAM(
        s(0, n_splines=10) + s(1, n_splines=10), tol=1e-9
    ).fit(X, y)
    for chunk in (300, 301, 700, 7, 1):
        chunked = LinearGAM(
            s(0, n_splines=10) + s(1, n_splines=10), tol=1e-9
        ).fit(X, y, chunk_size=chunk)
        assert np.allclose(chunked.coef_, direct.coef_, rtol=1e-6, atol=1e-10), chunk


def test_bam_weights():
    """RED-6 (mask semantics): zero-weight rows - scattered and in a
    block wider than the chunk size - are excluded identically: the
    chunked fit reproduces the direct fit's coefficients, and a fully
    masked data set raises on both paths."""
    X, y = _gaussian_fixture(n=1000, seed=44)
    weights = np.ones(1000)
    weights[250:500] = 0.0  # a zero-weight block wider than chunk_size
    weights[::97] = 0.0  # scattered zero weights
    direct = LinearGAM(
        s(0, n_splines=10) + s(1, n_splines=10), tol=1e-9
    ).fit(X, y, weights=weights)
    chunked = LinearGAM(
        s(0, n_splines=10) + s(1, n_splines=10), tol=1e-9
    ).fit(X, y, weights=weights, chunk_size=200)
    assert np.allclose(chunked.coef_, direct.coef_, rtol=1e-6, atol=1e-10)

    # fully masked data: the global-mask semantics on both paths
    with pytest.raises(OptimizationError):
        LinearGAM(
            s(0, n_splines=10) + s(1, n_splines=10), tol=1e-9
        ).fit(X, y, weights=np.zeros(1000))
    with pytest.raises(OptimizationError):
        LinearGAM(
            s(0, n_splines=10) + s(1, n_splines=10), tol=1e-9
        ).fit(X, y, weights=np.zeros(1000), chunk_size=100)


def test_bam_memory_bound():
    """RED-3 (the memory oracle): each iteration's working set is
    n-independent; the fit's peak allocation is asserted < 150 MB at
    n=150k (the one-off post-fit statistics pass is n-scaled and part
    of the peak)."""
    rng = np.random.default_rng(43)
    n = 150_000
    X = rng.uniform(0, 1, (n, 3))
    y = (
        np.sin(2 * np.pi * X[:, 0])
        + np.cos(4 * np.pi * X[:, 1])
        + 0.3 * X[:, 2]
        + rng.normal(0, 0.1, n)
    )
    tracemalloc.start()
    LinearGAM(
        s(0, n_splines=12) + s(1, n_splines=12) + s(2, n_splines=12)
    ).fit(X, y, chunk_size=20_000)
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    # the iteration working set: m^2 cross-products + chunk-sized basis
    # rows, plus the one-off post-fit statistics pass; the direct path
    # peaks at ~8.6 kB/sample (measured in test_perf_m3.py), ~1.3 GB at
    # this n
    assert peak < 150 * 1024 * 1024, peak


def test_bam_validation_and_plumbing():
    """RED-5 (validation + plumbing): an invalid chunk_size raises
    ValueError; the chunked fit round-trips save/load and predicts
    identically to the direct one on the training data and to its
    reloaded copy on a fresh grid."""
    X, y = _gaussian_fixture(n=800)
    with pytest.raises(ValueError):
        LinearGAM(s(0, n_splines=10)).fit(X, y, chunk_size=0)
    with pytest.raises(ValueError):
        LinearGAM(s(0, n_splines=10)).fit(X, y, chunk_size=1.5)

    direct = LinearGAM(
        s(0, n_splines=10) + s(1, n_splines=10), tol=1e-9
    ).fit(X, y)
    chunked = LinearGAM(
        s(0, n_splines=10) + s(1, n_splines=10), tol=1e-9
    ).fit(X, y, chunk_size=200)
    fd, path = tempfile.mkstemp(suffix=".npz")
    os.close(fd)
    try:
        chunked.save(path)
        loaded = LinearGAM.load(path)
        X_new = np.linspace(0, 1, 50)
        grid = np.column_stack([X_new, X_new[::-1]])
        assert np.allclose(loaded.predict_mu(grid), chunked.predict_mu(grid))
    finally:
        os.remove(path)
    assert np.allclose(
        chunked.predict_mu(X), direct.predict_mu(X), rtol=1e-6, atol=1e-10
    )
