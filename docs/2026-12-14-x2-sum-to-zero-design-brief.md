# X2 design brief — sum-to-zero identifiability constraints (#530, #24)

Date: 2026-12-14. Status: DRAFT, awaiting user approval.
Predecessors: X1/X1b (confounded-term p-values, merged `3b18ef1`, `5d0d1b6`, X1b merge).

## 1. Problem

Spline and factor terms overlap the intercept: the model matrix is
rank-deficient by one direction per smooth (the constant direction).
Today this is handled downstream of the fit:

- the ridge (`sqrt(EPS)`) makes the fit well-posed but leaves the
  confounded coefficient direction arbitrary (ridge-determined);
- `summary()` prints a standing identifiability warning (#530's
  reproduction);
- the intercept is not testable (X1b reports the documented 1.0
  sentinel);
- X1b's Schur-complement machinery detects the confound at statistics
  time instead of removing it at the source.

Issues: #530 (sum-to-zero via QR reparametrization, Wood 2017) and
#24 (Wood 2006 pg 164, appendix A.5: centered feature functions).

## 2. Proposal

Sum-to-zero identifiability constraints **by construction** for
spline-family terms (SplineTerm, FactorTerm, TensorTerm):

1. In `compile()`: build the constraint row `c` (the mean direction,
   `1'`; weighted variant unnecessary for identifiability), take
   `Z = orthonormal null basis of c` (m_i x (m_i - 1)) via QR/SVD,
   store it, and set the term's `n_coefs` to `m_i - 1`.
2. In `build_columns()`: return `B_i @ Z`. The model matrix becomes
   full rank; the intercept is identified.
3. The term penalty is conjugated: `P_reduced = Z' P Z` (the penalty
   acts on `beta = Z alpha`). Downstream statistics (coef_, se, cov,
   edof, p-values) are consistent in the reduced space; `predict()`
   is transparent (the model matrix carries Z).
4. Inequality constraint penalties (monotonic_inc/dec, convex/concave)
   stay on the big-lambda hack (`_constraint_lam = 1e9`) but are
   evaluated in the ORIGINAL coefficient space (`beta = Z alpha`)
   inside `build_constraints`, so their semantics survive the
   reparametrization. Exact reparametrization of inequality
   constraints is out of scope (cumulative-sum tricks are a separate
   program).

## 3. The gate decision: default-on vs opt-in

- **Recommendation: default-on** (matches the program plan's
  "breaking coef_ -> 1.0 + deprecation window" and Wood's
  identifiability-by-construction): every s()/f()/te() is sum-to-zero
  constrained; the intercept is identified; summary()'s standing
  identifiability warning is removed; the X1b intercept sentinel
  becomes a real Wald p-value; the X1b Schur machinery stays as the
  safety net for non-constrained cases.
  Consequences: coef_ layout shrinks per smooth (breaking), all golden
  fixtures regenerate, old pickles incompatible (pre-release fork:
  acceptable, documented), p-values shift (re-validated against the
  mgcv oracle - which becomes more apples-to-apples since mgcv
  constrains smooths by construction).
- Alternative rejected: opt-in `constraints='sum_to_zero'` - no
  breaking change, but #530/#24 stay unsolved by default, the warning
  stays, and the confound machinery remains load-bearing forever.

## 4. TDD order

1. RED-1: full-rank model matrix - `rank(modelmat) == shape[1]` for a
   fitted s() model, and `summary()` no longer emits the
   identifiability warning (#530's reproduction).
2. RED-2: prediction equivalence - the constrained fit reproduces the
   unconstrained fit's predictions at the same lambda (same function
   space, different parametrization; tolerance ~1e-8).
3. RED-3: intercept testability - a spline model's intercept p-value
   is a real Wald value (not the 1.0 sentinel).
4. GREEN: the reparametrization + penalty conjugation; the X1b gates
   re-verified (calibration net, matched-edof oracle, sanity floor,
   mixed-scale); golden fixtures regenerated; full suite.

## 5. Risks & rollback

- Golden regeneration is the main operational cost (single harness
  re-record, manifest bump).
- p-value shifts: arbitrated by the existing mgcv oracle gates.
- Single-commit revert; the branch never pushes.

## 6. License discipline

Wood (2006) pg 164 / A.5 and Wood (2017) constraint section as the
spec; mgcv strictly a black-box numerical oracle; no mgcv source read.

## 7. Files to be touched (exhaustive)

- `pygam/terms.py` (compile/build_columns/n_coefs for the spline
  family; build_constraints beta-reconstruction)
- `pygam/pygam.py` (penalty conjugation `_P`; summary() warning
  removal)
- `pygam/tests/test_x2_sum_to_zero.py` (new RED gates)
- `pygam/tests/test_x1_pvalues.py` (intercept-sentinel test update)
- `pygam/tests/golden/` (regenerated) + manifest
