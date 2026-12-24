"""The structured design X = B T against the sparse model matrix it replaces."""

import numpy as np

from origam._design import sum_to_zero


def test_sum_to_zero_is_compact():
    """int32 indices (int64 would spread to the model matrix) and no
    explicit zeros (they make Z'PZ dense)."""
    c = np.array([1.0, 0.0, 3.0, 0.0, 2.0])
    Z = sum_to_zero(c)
    assert Z.indices.dtype == np.int32
    assert Z.indptr.dtype == np.int32
    assert Z.nnz == 4 + 2
    np.testing.assert_allclose(c @ Z.toarray(), 0.0, atol=1e-15)


def test_sum_to_zero_pivot_ignores_rounding():
    """Symmetric data tie several columns: the choice of the pivot, hence the
    meaning of every coefficient, must not hang on the last bit."""
    c = np.array([1.0, 2.0, 2.0, 1.0])
    noisy = c * (1 + np.array([0, 0, 4, 0]) * np.finfo(float).eps)
    assert np.array_equal(
        sum_to_zero(c).toarray() != 0, sum_to_zero(noisy).toarray() != 0
    )
