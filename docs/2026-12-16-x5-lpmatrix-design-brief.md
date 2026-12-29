# X5 design brief — `lpmatrix` equivalent (#313)

Date: 2026-12-16. Status: APPROVED (run completed 2026-12-16).
Predecessors: X4 (factor-by terms — new-data validation guards).

## 1. Problem

mgcv's `predict(type="lpmatrix")` returns the linear-prediction matrix
X* with `predictions = X* %*% coefficients` (#313): the standard hook
for out-of-model computation - derivatives, custom contrasts,
post-processing pipelines. pyGAM builds exactly this matrix internally
(`GAM._modelmat` -> `terms.build_columns`, including the intercept
column and the compiled state: knots, factor-by expansions, per-level
sum-to-zero transforms) but exposes no public accessor.

Verified semantics (pygam.py): `predict_mu` computes
`self._linear_predictor(X)` = `modelmat @ coef_` and applies the link -
there is no offset/exposure folding (exposure is folded into y at fit
time), so the contract is exact:

    predict_mu(X) == link.inverse( lpmatrix(X) @ coef_ )

with `lpmatrix(X) @ coef_ == _linear_predictor(X)`.

## 2. Proposal

- New public method `GAM.lpmatrix(X)` returning the (n_samples,
  n_coefs) sparse CSC matrix built from the compiled fitted state -
  the same matrix PIRLS consumed. mgcv-parity naming.
- Fitted-state guard (`_is_fitted`), consistent with `predict`.
- New-data validation flows through unchanged: `check_X` bounds/
  dtypes, and the X4 factor-by unknown-level guard raises on unseen
  level codes.
- Docstring: post-multiplication contract, the derivative use case
  (finite-difference rows of the matrix), sparsity note.

Out of scope: derivative helpers, exposure/offset arguments (pyGAM
folds exposure at fit), dense output option (users can densify).

## 3. Oracle strategy

None needed (mgcv parity is structural: same matrix, same contract);
the acceptance is the identity against pyGAM's own predict path.

## 4. TDD order

1. RED-1: the contract - on a mixed-term model (spline + factor +
   factor-by + tensor), `lpmatrix(X) @ coef_ == predict_mu(X)`'s
   linear part to numerical tolerance, shape (n, n_coefs), and
   equality with the internal `_modelmat`.
2. RED-2: unfitted model raises.
3. RED-3: unknown factor-by level at lpmatrix time raises (the X4
   guard flows through).
4. RED-4: save/load round-trip - the loaded model's lpmatrix matches.
5. GREEN: the implementation; full suite stays green.

## 5. Risks & rollback

- Minimal: a read-only accessor over existing machinery; no
  statistics/serialization/layout changes. Single-commit revert.

## 6. License discipline

mgcv `predict(type="lpmatrix")` behavior as spec (documented
contract); no mgcv source read.

## 7. Files to be touched (exhaustive)

- `pygam/pygam.py` (the public method + docstring)
- `pygam/tests/test_x5_lpmatrix.py` (new RED gates)
