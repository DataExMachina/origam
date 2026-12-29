# X15 design brief — variable selection, the Marra-Wood garrote route (#191)

Date: 2026-12-17. Status: DRAFT, awaiting user approval.

## 1. Problem

#191 asks for GAMSEL (Chouldechova & Hastie, arXiv 1506.03850) -
variable selection for GAMs: each feature's linear and nonlinear
components compete under a two-level penalty, with features shrinkable
to zero. The issue itself notes the IRLS solver is likely
insufficient, and the R implementation's core is Rcpp.

## 2. The thread's own direction (and why it is now unblocked)

The maintainer's position (2018): the practical route is **Marra &
Wood (2011), Practical variable selection for generalized additive
models** - fit with per-term shrinkage penalties, then apply the
**non-negative garrote** (Breiman 1995) to the fitted terms - with the
explicit prerequisite "pyGAM needs automatic smoothing parameter
selection". **That prerequisite is satisfied**: X3a (REML gridsearch)
and X3b (`fit_fs`, per-term Fellner-Schall lambda estimation) provide
per-term automatic penalties.

X15 therefore ships the Marra-Wood route, not the GAMSEL blockwise
solver: shrinkage fit -> garrote rescaling of the fitted per-term
contributions -> exact zeros -> the selection.

## 3. Proposal

**`GAM.select_terms(X, y, ...)`** - a method over any fitted
penalized-per-term GAM (the terms' fitted contributions are the
regressors):

1. the per-term fitted contributions f_j = X_j beta_hat_j (n-vectors;
   the term blocks are available through the existing model-matrix
   layout);
2. the non-negative garrote: min_c ||y - sum_j c_j f_j||^2 s.t.
   c_j >= 0, swept over an L1-style budget (a lasso on the k
   rescaling factors - k = the term count, a trivial coordinate
   descent), warm-started along the budget path;
3. the selection summary: the path of per-term masks, the budget
   chosen by a GCV-style criterion over the path (the kept-term count
   as the effective dof - the standard subset-selection convention),
   and the re-scaled coefficients (the dropped terms' coefficients
   zeroed, the intercept at the garrote's implied value -
   predictions unchanged, the structure kept).

The API surface: one public method returning a plain dict (the path,
the chosen mask, the re-scaled coefficients) - no new class, no new
result type (YAGNI).

- **Out of scope** (documented follow-ups): the full GAMSEL solver
  (the blockwise coordinate descent over the two-level penalty - a
  different program; the issue's title method), non-Gaussian garrote
  path criteria beyond the Gaussian-identity default used to score
  the path, quantile/bayesian variants.

## 4. Alternatives considered and rejected

- **The full GAMSEL algorithm** (the paper's blockwise proximal
  solver + the path): the R package's core is Rcpp; a faithful
  reimplementation is a program of its own, and the maintainer
  explicitly prefers the Marra-Wood route as "the most practical path
  to variable selection in pyGAM". Revisit upstream first.
- **A per-term L1 in PIRLS**: quadratic-penalty PIRLS cannot express
  sparsity (no exact zeros); would require the new solver anyway.
- **Stepwise selection by p-values** (the X1 machinery): a different
  philosophy (hypothesis tests vs shrinkage); the garrote is the
  thread's direction.

## 5. Test strategy (TDD order)

1. RED-1 (selection recovery): a fixture with 2 informative
   nonlinear features, 1 informative linear feature and 2 noise
   features - the garrote zeroes the noise terms and keeps the
   informative ones.
2. RED-2 (the path): the selection path is nested (terms drop
   monotonically as the budget tightens) and ends at the no-penalty
   limit matching the original fit (RED-3 folded here: t -> 0
   reproduces the shrinkage fit's coefficients).
3. RED-4 (honesty of the selection): the selected model's predictions
   track the full fit on clean data (the dropped terms carried noise).
4. RED-5 (contract): the method works on the fit_fs-fitted model (the
   documented flow), the re-scaled coefficients keep the term
   structure, and the summaries' shapes are consistent.

## 6. Risks & rollback

- The garrote's selection quality depends on the shrinkage fit's
  per-term lambda estimates (fit_fs) - the recovery gate is
  calibrated diagnosis-first at GREEN (fixture difficulty, never the
  assertion).
- Correlated features split/merge arbitrarily (the classic lasso
  caveat) - documented, not gated.
- One method, no changes to existing classes' behavior;
  single-commit revert.

## 7. Source discipline

Marra & Wood (2011, CSDA 55:2372-2387) as the selection-scheme spec;
Breiman (1995) for the non-negative garrote; the maintainer's thread
direction as the product spec; arXiv 1506.03850 cited as the issue's
title method (out of scope); no mgcv source read; no new dependency.

## 8. Files to be touched (exhaustive)

- `pygam/pygam.py` (`GAM.select_terms`)
- `pygam/tests/test_x15_select.py` (new gates)
