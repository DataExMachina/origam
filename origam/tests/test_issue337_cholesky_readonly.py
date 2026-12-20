"""Regression test for issue #337: cholesky crashes on a read-only permutation."""

import numpy as np
import scipy as sp

from origam import utils


class _FakeFactor:
    """Mimics sksparse.cholmod.Factor: P() may return a read-only array."""

    def P(self):
        p = np.array([1, 0])
        p.setflags(write=False)
        return p

    def L(self):
        return sp.sparse.csc_array(np.eye(2))


def test_cholesky_survives_readonly_permutation(monkeypatch):
    monkeypatch.setattr(utils, "SKSPIMPORT", True)
    monkeypatch.setattr(utils, "spcholesky", lambda A: _FakeFactor(), raising=False)
    L = utils.cholesky(np.eye(2), sparse=False, verbose=False)
    assert L.shape == (2, 2)
    assert np.isfinite(L).all()
