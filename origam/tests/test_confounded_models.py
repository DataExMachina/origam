"""Statistics of models whose terms can explain each other.

``s(0) + te(0, 1) + s(1)`` or ``l(0) + te(0, 1)`` contain directions that
several terms share exactly: rounding decides everything the code does not.
"""

import numpy as np
import pytest

from origam import LinearGAM, s, te


def data(seed, n=300):
    rng = np.random.default_rng(seed)
    X = rng.uniform(0, 1, (n, 2))
    return rng, X, np.sin(6 * X[:, 1]) + rng.normal(0, 0.3, n)


def exact_confounds(gam, X):
    """Per-term confound bases from least-squares residuals of the design."""
    A = gam._modelmat(X).toarray()
    d = np.linalg.norm(A, axis=0)
    d[d == 0] = 1.0
    A = A / d
    bases = []
    for i in range(len(gam.terms)):
        own = np.asarray(gam.terms.get_coef_indices(i))
        rest = np.setdiff1d(np.arange(A.shape[1]), own)
        fitted = np.linalg.lstsq(A[:, rest], A[:, own], rcond=1e-9)[0]
        residual = A[:, own] - A[:, rest] @ fitted
        ev, U = np.linalg.eigh(residual.T @ residual)
        Z = U[:, ev <= 1e-10]
        bases.append(np.linalg.qr(Z / d[own, None])[0] if Z.shape[1] else None)
    return bases


@pytest.mark.parametrize("seed", range(4))
def test_confound_bases_are_those_of_the_design(seed):
    """Main effects plus tensor: a pseudo-inverse of the other terms' Gram
    tilted these subspaces by 1e-3, enough to turn a p-value around."""
    _, X, y = data(seed, 400)
    terms = s(0, n_splines=8 + seed) + te(0, 1, n_splines=[6, 5]) + s(1, n_splines=8)
    gam = LinearGAM(terms).fit(X, y)
    for found, exact in zip(gam.statistics_["confound_bases"], exact_confounds(gam, X)):
        if exact is None:
            assert found is None
            continue
        assert found.shape == exact.shape
        assert np.linalg.norm(found - exact @ (exact.T @ found), 2) < 1e-6
