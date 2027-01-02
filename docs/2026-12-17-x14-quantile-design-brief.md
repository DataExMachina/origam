# X14 design brief — quantile regression / asymmetric Laplace (#154)

Date: 2026-12-17. Status: DRAFT, awaiting user approval.

## 1. Problem

#154 asks for the GAMLSS use case: percentile/reference curves (the
pediatric growth-chart application, the LMS/BCCG method). The
maintainer's thread position (2018): pyGAM "can only smooth the mean";
full BCCG "requires making smooths for the mean, scale, and skew" -
and his proposed path is the **asymmetric Laplace distribution**:
"this distribution can regress arbitrary percentiles". He stalled on
the Laplace not being exponential-family - which the fork's X9
`irls_weights` hook (residual-dependent PIRLS weights, shipped and
reviewed) removes. This track is that follow-up.

## 2. Proposal

**`AsymmetricLaplaceDist(quantile=0.9)`** + **`QuantileGAM`** - the
tau-th quantile regression GAM:

- The asymmetric Laplace density (Yu & Moyeed 2001; Koenker &
  Machado 1999): its likelihood maximization in mu is exactly the
  tau-th quantile regression estimator (the check loss
  `rho_tau(u) = u * (tau - 1{u<0})`).
- The fit: iteratively reweighted least squares for the check loss -
  the working weights `w_i = tau / |r_i|` for positive residuals and
  `(1 - tau) / |r_i|` for negative ones (with a floor for the
  degenerate |r| -> 0 case), delivered through the X9
  `Distribution.irls_weights` hook (the sqrt-weight contract);
  `V(mu) = 1`, identity link, a fixed unit scale (the quantile
  solution is scale-invariant).
- The statistics: the ALD log_pdf (closed form); a likelihood-ratio
  deviance (the t-distribution precedent, X9).
- **The reference-curve use case** (the issue's motivating one): fit
  QuantileGAM at tau = 0.025 / 0.5 / 0.975 and the three curves bound
  the response's conditional distribution directly - for any response
  shape, no homoscedasticity assumption.
- **Out of scope** (documented follow-ups): the full GAMLSS
  multi-parameter framework (mu/sigma/nu/tau smooths, the RS
  algorithm), BCCG/LMS specifically, quantile crossing corrections,
  the asymmetric-Laplace scale estimation.

## 3. Alternatives considered and rejected

- **The location-scale normal GAMLSS** (mu and sigma both smoothed):
  the minimal GAMLSS, but a new two-predictor machinery; the quantile
  route answers the issue's percentile-curve need for all response
  shapes and is the maintainer's own direction.
- **The empirical-sampling workaround** (the maintainer's 2018
  answer): works for conditional percentiles under a fitted
  homoscedastic model but assumes the shape; the quantile route
  estimates them directly.
- **Full BCCG/LMS**: the WHO-grade pediatric method; a different
  program (three coupled smooths + the RS algorithm).

## 4. Test strategy (TDD order)

1. RED-1 (units): the ALD log_pdf vs a hand computation; V = 1; the
   check-loss weights (sqrt contract) vs their formula, including the
   degenerate-residual floor.
2. RED-2 (quantile recovery - the motivating property): on simulated
   data, the fitted curve's residual empirical quantile ~ tau (the
   defining property of a quantile regression).
3. RED-3 (ordering): the tau=0.1 curve sits below tau=0.5 below
   tau=0.9 (pointwise, on a dense grid - the reference-curve
   property).
4. RED-4 (the median limit): tau=0.5 on symmetric noise tracks the
   LinearGAM fit (the check loss is symmetric at tau=0.5).
5. RED-5 (contract): persistence round-trips the quantile; the hook
   inertness for the pre-existing families (the X9 gate pattern).

## 5. Risks & rollback

- The IRLS-for-quantile weights blow up as residuals shrink (1/|r|):
  the floor stabilizes; the fit converges to a neighborhood of the
  quantile solution - the recovery gate (RED-2) is calibrated
  diagnosis-first at GREEN.
- The weights are residual-dependent: convergence of the alternation
  is not the ED fixed-point theory; the fit's cap + warning (the TGAM
  pattern) makes non-convergence observable.
- The quantile curves may cross in finite samples (a known quantile-
  regression phenomenon) - RED-3 gates the typical no-crossing on a
  well-behaved fixture, not a theorem.
- Single-commit revert; the hook contract is untouched (a new
  consumer of the X9 mechanism).

## 6. Source discipline

Koenker (2005) Quantile Regression and Yu & Moyeed (2001) as the
ALD/quantile-equivalence spec; the maintainer's thread direction as
the product spec; no mgcv source read; no new dependency.

## 7. Files to be touched (exhaustive)

- `pygam/distributions.py` (`AsymmetricLaplaceDist`; the DISTRIBUTIONS
  entry)
- `pygam/pygam.py` (`QuantileGAM`; the distribution re-export;
  __init__ exports)
- `pygam/tests/test_x14_quantile.py` (new gates)
