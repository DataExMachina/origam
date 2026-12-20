"""X15 track tests: term selection via the non-negative garrote (#191).

Contract (docs/2026-12-17-x15-select-design-brief.md): the Marra &
Wood (2011) selection scheme - a per-term-penalized (shrinkage) fit,
then the non-negative garrote (Breiman 1995) rescaling of the fitted
per-term contributions under an L1 budget swept along a path: exact
zeros select terms, the chosen budget minimizes a GCV-style criterion
over the path. GAM.select_terms returns the path, the chosen mask and
the re-scaled coefficients (dropped terms zeroed).
"""

import numpy as np
import pytest

from origam import LinearGAM, s


def _selection_fixture(n=800, seed=61):
    """2 informative nonlinear features, 1 informative linear feature,
    2 noise features."""
    rng = np.random.default_rng(seed)
    X = rng.uniform(0, 1, (n, 5))
    y = (
        np.sin(2 * np.pi * X[:, 0])
        + np.cos(4 * np.pi * X[:, 1])
        + 1.5 * X[:, 2]
        + rng.normal(0, 0.3, n)
    )
    return X, y


def _shrinkage_fit(X, y):
    """The documented flow: the per-term-penalized fit with automatic
    lambdas (X3b), then the garrote."""
    return LinearGAM(
        s(0) + s(1) + s(2) + s(3) + s(4)
    ).fit_fs(X, y)


def test_garrote_selection_recovery():
    """RED-1 (selection recovery): the garrote zeroes the noise terms
    and keeps the informative ones at the chosen budget."""
    X, y = _selection_fixture()
    gam = _shrinkage_fit(X, y)
    result = gam.select_terms(X, y)
    mask = result["selected_mask"]
    # the terms are s(0)..s(4) (no intercept in the mask)
    assert list(mask) == [True, True, True, False, False]


def test_garrote_path_nested_and_limit():
    """RED-2 (the path): the selection is nested along the budget
    path, and the unpenalized end of the path reproduces the original
    fit's predictions."""
    X, y = _selection_fixture()
    gam = _shrinkage_fit(X, y)
    result = gam.select_terms(X, y)
    masks = result["masks"]
    for prev, nxt in zip(masks, masks[1:]):
        assert all(nxt[i] >= prev[i] for i in range(len(prev)))
    # the unpenalized end: the rescaled fit tracks the original
    # predictions
    pred_orig = gam.predict_mu(X)
    assert result["preds_unpenalized"] is not None
    assert np.allclose(
        result["preds_unpenalized"], pred_orig, rtol=0.05, atol=0.05
    )


def test_garrote_predictions_track_full_fit():
    """RED-4 (honesty of the selection): the selected model's
    predictions track the full fit (the dropped terms carried
    noise)."""
    X, y = _selection_fixture()
    gam = _shrinkage_fit(X, y)
    result = gam.select_terms(X, y)
    # rebuild the predictions from the re-scaled coefficients
    coef = result["coef_"]
    gam_sel = LinearGAM(s(0) + s(1) + s(2) + s(3) + s(4)).fit(X, y)
    gam_sel.coef_ = coef
    corr = np.corrcoef(gam_sel.predict_mu(X), gam.predict_mu(X))[0, 1]
    assert corr > 0.99, corr


def test_garrote_contract():
    """RED-5 (contract): the re-scaled coefficients transform the
    blocks exactly (dropped blocks zeroed, kept blocks scaled by one
    per-block constant, the intercept at the garrote's implied value);
    non-Gaussian families raise NotImplementedError; an un-shrunk fit
    works too; the summaries' shapes are consistent; an unfitted model
    raises AttributeError."""
    X, y = _selection_fixture(n=400)
    gam = LinearGAM(s(0) + s(1)).fit(X, y)  # an un-shrunk fit works too
    result = gam.select_terms(X, y)
    assert len(result["masks"]) == len(result["budgets"]) == len(result["gcv"])
    assert len(result["coef_"]) == len(gam.coef_)
    assert result["selected_mask"].dtype == bool

    # the coef_ block transformation, at the cumulative n_coefs offsets
    coef = result["coef_"]
    offsets = []
    pos = 0
    for term in gam.terms:
        offsets.append((pos, pos + term.n_coefs))
        pos += term.n_coefs
    lo, hi = offsets[-1]  # the intercept is last
    assert np.allclose(
        coef[lo:hi], gam.coef_[lo:hi], atol=1e-6
    )  # the implied intercept == the original for the s() flow
    for j, (lo, hi) in enumerate(offsets[:-1]):
        block = coef[lo:hi]
        if result["selected_mask"][j]:
            ratio = block / gam.coef_[lo:hi]
            assert np.allclose(ratio, ratio[0])  # one constant per block
        else:
            assert np.allclose(block, 0.0)

    # non-Gaussian families are out of the criterion's scope
    from origam import LogisticGAM

    y_bin = (y > y.mean()).astype(float)
    lgam = LogisticGAM(s(0) + s(1)).fit(X, y_bin)
    with pytest.raises(NotImplementedError):
        lgam.select_terms(X, y_bin)

    unfitted = LinearGAM(s(0))
    with pytest.raises(AttributeError):
        unfitted.select_terms(X, y)
