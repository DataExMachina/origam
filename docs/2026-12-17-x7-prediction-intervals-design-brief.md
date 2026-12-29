# X7 design brief — prediction intervals for non-Gaussian GAMs (#229, #139)

Date: 2026-12-17. Status: DRAFT, awaiting user approval.

## 1. Problem

`prediction_intervals` exists only on `LinearGAM` (the Gaussian
closed form via `_get_quantiles(prediction=True)`); every other family
raises AttributeError (#229). The maintainer's direction in #229 is
explicit: the empirical sampling approach (`gam.sample(...,
quantity='y')` percentiles) "is the correct way to compute prediction
intervals for non-gaussian distributions. it definitely belongs in the
prediction_intervals method for non-gaussian models."

#139 asks for tolerance intervals; its practical need (presentation-
grade bands for non-Gaussian fits) is served by the same deliverable.
Exact normal-theory tolerance intervals are a separate, small method -
deferred to X7b (see below).

## 2. Proposal

### X7a - `GAM.prediction_intervals` via the sampling machinery

- New `GAM.prediction_intervals(X, y, width=0.95, quantiles=None,
  n_draws=100, n_bootstraps=5, random_state=None)`: percentiles of
  `sample(X, y, quantity='y', sample_at_X=X, n_draws=...,
  n_bootstraps=...)` per #229's directive. `y` is REQUIRED: the
  bootstrap resamples the training response, and pyGAM deliberately
  does not store it after fit. `LinearGAM` keeps its closed-form
  override (X-only, unchanged) - the signature asymmetry is documented.
- Determinism: `sample()` has no seed parameter; add an optional
  `random_state` passthrough (backward-compatible) so the intervals -
  and their tests - are reproducible.
- Validation: width/quantiles semantics identical to the LinearGAM
  method; fitted guard; check_X; finite-output check (fail loud).
- Docstring: what the intervals contain (posterior-predictive-style
  draws: bootstrap the fit, draw y from the conditional distribution),
  the cost (one gridsearch-grade fit per bootstrap - keep
  n_bootstraps small), and that quantiles of discrete distributions
  are discrete.

### X7b - deferred: tolerance intervals (#139)

Exact normal-theory tolerance intervals (the noncentral-t factor,
Wald-Wolfowitz) for LinearGAM, with a Monte-Carlo coverage gate.
Small, self-contained, and separable - it does not block X7a.

## 3. Oracle strategy

No mgcv oracle (mgcv has no prediction intervals; the spec is #229's
maintainer directive + the existing `sample` machinery). The
verification is statistical: a seeded Monte-Carlo coverage test -
simulate Poisson data from a known truth, fit, build 95% intervals on
held-out draws from the same truth, and assert the empirical coverage
lands within tolerance of the nominal rate; plus bracketing/finite
gates.

## 4. TDD order

1. RED-1: `PoissonGAM(...).fit(...).prediction_intervals(X, y)`
   exists, has shape (n, 2), is finite, and brackets sensibly
   (lower <= upper; the fitted mean inside on the bulk of the data).
2. RED-2: determinism - two calls with the same `random_state` give
   identical intervals; different states may differ.
3. RED-3: Monte-Carlo coverage - the empirical coverage of nominal-95%
   intervals on fresh draws from the known truth lands in
   [0.91, 0.99] (seeded).
4. RED-4: LinearGAM's closed form is unchanged (the override wins; the
   Gaussian path does not require y).
5. GREEN: the implementation; full suite stays green.

## 5. Risks & rollback

- `sample()` runs a gridsearch-grade fit per bootstrap: the method is
  expensive by construction; defaults keep n_bootstraps=5 (the
  sample() default) and the docstring warns.
- Adding `random_state` to `sample()` touches a public method:
  backward-compatible (keyword with default), covered by the existing
  sample tests.
- Signature asymmetry (LinearGAM X-only vs GAM X+y) is a documented
  API decision, not an accident.
- Single-commit revert.

## 6. License discipline

#229's maintainer directive and the existing `sample` machinery as
spec; scipy for the draws; no mgcv comparison (no mgcv feature to
match).

## 7. Files to be touched (exhaustive)

- `pygam/pygam.py` (`GAM.prediction_intervals`; `sample` random_state
  passthrough)
- `pygam/tests/test_x7_intervals.py` (new RED gates)
