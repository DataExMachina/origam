# X12 design brief — Random effects (#329)

Date: 2026-12-17. Status: APPROVED (implemented on x12-random-effects).

## 1. Problem

#329 asks for mgcv's random-effect smooths: `s(subject, bs = 're')` —
the R-to-Python translation use case. The thread has no design
direction (one comment is a contributor asking to pick the issue up
upstream, Nov 2026 — noted for the user's upstream disposition).

## 2. The recon finding that shapes this track

The random-effect construction already exists in pyGAM's combined
machinery: mgcv's `bs='re'` is a ridge-penalized one-hot factor basis
with the identifiability constraint and REML-estimated lambda (the
"random effects as penalized splines" unification, Wood 2017
5.2.2). pyGAM has every piece:

- `FactorTerm` one-hot basis over the levels, with **'auto' penalties
  already applying L2/ridge smoothing for categorical dtypes**
  (`terms.py:1310-1317`) and the X2 sum-to-zero identifiability
  constraints (deviation-coded basis);
- per-term lambda estimation via the X3 machinery: the REML
  gridsearch objective (X3a) and the per-penalty Fellner-Schall
  updates (X3b `fit_fs`).

So X12 is a **verify-and-complete track**: prove the equivalence, fix
the gaps the gates expose, and close #329 with a drafted answer —
not build a parallel `re()` term.

## 3. Proposal

1. **Recon** the actual wiring: does `f(0)` on a categorical (and on a
   numeric-ID) feature produce an active ridge penalty block that the
   X3 lambda machinery estimates (gridsearch REML and `fit_fs`)? Does
   the sum-to-zero constraint compose with it? What happens at
   predict with an unseen level?
2. **Gates** (all self-contained, no external oracle):
   - RED-1 (the motivating model): the repeated-measures GAM
     `s(x) + f(subject)` on simulated data (true level effects
     ~ N(0, sigma_b^2)) recovers the trend (corr band) and absorbs
     the level shifts;
   - RED-2 (BLUP shrinkage): the fitted level effects track the true
     ones and are shrunk toward the grand mean versus the unpenalized
     spread (the fitted variance is materially smaller);
   - RED-3 (lambda estimation): REML / `fit_fs` selects lambda > 0 on
     random-effect data, and the estimated level-effect spread is
     within a loose band of sigma_b;
   - RED-4 (limits): lambda -> infinity collapses the term to zero
     effects; lambda -> 0 reproduces the unpenalized deviation
     coefficients;
   - RED-5 (contract): an unseen level at predict raises ValueError;
     a numeric subject ID works like a categorical one; persistence
     round-trips.
3. **Fix** whatever the gates expose (candidates: fit_fs skipping
   factor penalties; constraint/penalty composition; the numeric-ID
   path; predict-time level validation).
4. **Close out**: an answer draft for #329 (M8 style: `f(subject)`
   with REML-estimated ridge penalties = `s(subject, bs='re')`, with
   the gate-backed caveat about what differs), plus a cookbook/docs
   note if the recon reveals a discoverability gap. No new term class
   ships unless the gates prove `f()` semantics diverge from
   `bs='re'` beyond repair.

## 4. Alternatives considered and rejected

- **A dedicated `re()` term class**: redundant with
  `FactorTerm(penalties=ridge)` + constraints; a second code path for
  the same estimator would violate single-source-of-truth. Revisit
  only if the gates show irreconcilable divergence.
- **A lme4-style mixed-model layer** (random slopes, correlation
  structures): a different program; out of scope for #329, which asks
  for `bs='re'` random intercepts.
- **Piggybacking on X4's `by=` machinery**: orthogonal (by= conditions
  a smooth on a factor; re() estimates level shifts).

## 5. Risks & rollback

- The main risk is discovering the lambda machinery silently skips
  factor-term penalties (then the "random effect" is a fixed effect
  with a decoration) — the gates are designed to catch exactly this;
  the fix would wire the existing per-penalty updates to the factor
  blocks.
- Shrinkage bands on simulated data: tolerances calibrated at GREEN
  with the diagnosis-first rule; never weakened to pass.
- Single-commit revert; no existing class behavior changes unless a
  gap-fix requires it (scoped and listed before implementation).

## 6. Source discipline

Wood (2017) 5.2.2 (random effects as penalized splines) as the spec;
Wahba's ridge-penalized basis literature as background; mgcv strictly
a black-box oracle; no mgcv source read; no new dependency.

## 7. Files to be touched (exhaustive)

- `pygam/terms.py` (only if a gap-fix touches FactorTerm/the penalty
  wiring)
- `pygam/pygam.py` (only if a gap-fix touches the lambda machinery)
- `pygam/tests/test_x12_random_effects.py` (new gates)
- `docs/answers/issue-329-random-effects.md` (the close-out draft)
