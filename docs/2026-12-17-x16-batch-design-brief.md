# X16 design brief — the small-API batch (#351, #368, #330, #307, #493, #323, #426, #290)

Date: 2026-12-17. Status: DRAFT, awaiting user approval.

## 1. The batch

Eight small issues, one plan. The recon re-scoped three of them:

- **#290 (terms='auto' identity comparison)**: the reported
  `is not 'auto'` bug does not exist in this fork (the terms handling
  was rewritten; no identity comparison remains). Disposition: a
  regression gate only (a non-interned 'auto' string works), close as
  already-fixed.
- **#307 (tensor products)**: `te()` exists; the issue asks for mgcv's
  **`ti()`** - the pure tensor interaction. Scoped as the largest item,
  last in the order (the cut line).
- **#351 (fixed coefficient / offset)**: the motivating use case is an
  offset (`g(mu) = f(x1) + x2`). Scope: the standard GLM `offset` on
  `fit` (family-agnostic, 3-line plumbing into the linear predictor),
  not the term-level fixed coefficient (a documented follow-up).

## 2. The items, in run order

1. **#290 regression gate** - `terms='auto'` with a non-interned
   string (and the parallel-construction shape) works.
2. **#351 the offset** - `fit(X, y, offset=o)` adds `o` to the linear
   predictor on every path (direct and chunked), persists in nothing
   (a fit-time argument), all families. Gates: the offset recovers a
   shifted truth; the offset=0 path is unchanged.
3. **#368 the value-sign constraints** - `positive_only` /
   `negative_only` in the CONSTRAINTS registry: the house idiom (the
   sign-masked difference penalties) applied to the 0th difference
   (the function values). Gate: a fixture requiring positivity fits
   non-negative partial dependence.
4. **#330 DEFERRED with analysis (post-recon scope reduction)**: the
   threshold-parameterized derivative constraints (the curvature >=
   rho, the slope >= m) require an AFFINE penalty - a linear-in-beta
   term (the shifted target `D(beta - rho*q)`) - which the P-only
   constraint assembly cannot express; only the boundary-at-zero
   value constraints are exact in the house idiom (the pull-to-zero
   IS the boundary). The B-spline convex-hull property delivers
   #368 exactly; the derivative thresholds need the affine-shift
   machinery and are recorded as the follow-up.
5. **#493/#323 the exposure threading** - `partial_dependence` (and
   the grid helpers feeding it/3D plotting) accept and pass
   `exposure` for the exposure-aware families (Poisson), matching
   `predict`'s semantics. Gates: the exposure-scaled partial
   dependence equals the manual predict-based computation.
6. **#426 the logistic partial dependence units** - a
   `probability=True` option on LogisticGAM's `partial_dependence`
   returning the inverse-link values. Gate: the probability-unit
   values equal the inverse link composed with the link-scale
   partial dependence.
7. **#307 `ti()` (the cut line)** - the tensor interaction term: the
   `te()` construction with the marginal main-effect directions
   excluded, per mgcv's semantics (the pure interaction). Gate: the
   ti-based fit recovers a pure-interaction truth (the main effects
   are not absorbed). CUT if the run's budget is exhausted before
   this item - it is the one genuinely new term constructor.

## 3. Alternatives considered and rejected

- **The term-level fixed coefficient (#351 as literally asked)**:
  invasive (the PIRLS free-parameter masking); the offset covers the
  motivating case family-agnostically. Follow-up.
- **The full GAMSEL-style constraint solver for #368**: the house
  constraint-as-penalty idiom already delivers the requested
  behavior; no new machinery.
- **Skipping #290 entirely**: a regression gate is cheap and pins the
  fork's fix.

## 4. Risks & rollback

- The constraint additions ride the existing constraint-as-penalty
  machinery (no solver changes); the gates pin the default names'
  behavior unchanged.
- The offset touches the linear predictor on both PIRLS paths - the
  offset=0 gate pins the no-op; single-commit revert per the batch.
- `ti()` is the only structurally new term; it is last and cuttable.

## 5. Source discipline

mgcv's te/ti semantics as the #307 spec (black-box); the constraint
idiom is the fork's own (X2); no new dependency.

## 6. Files to be touched (exhaustive)

- `pygam/pygam.py` (the offset plumbing; the partial-dependence
  exposure/probability options; the #290 gate's subject)
- `pygam/penalties.py` (the constraint entries + the thresholds)
- `pygam/terms.py` (ti(), if reached)
- `pygam/tests/test_x16_batch.py` (the gates)
