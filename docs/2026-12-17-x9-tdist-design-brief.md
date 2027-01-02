# X9 design brief — t distribution for robust GAMs (#137)

Date: 2026-12-17. Status: DRAFT, awaiting user approval.

## 1. Problem

#137 asks for a t distribution for robust modelling. The maintainer's
own caveat in the thread: "adding a non-exponential family distribution
is actually quite involved" (citing Wood, Pya & Safken 2016, JASA -
smoothing-parameter estimation for non-exponential-family "R"
distributions). The t is not an exponential family, and pyGAM's PIRLS
weight structure is the blocker:

- `GAM._weights` (pygam.py:1160-1167) builds the PIRLS weights as
  `w / (g'^2 * V(mu))` - the variance function sees only mu.
- The t-MLE's working weights are residual-dependent
  (Lange, Little & Taylor 1989): `w_i = (nu + 1) / (nu + d_i^2)` with
  `d_i = (y_i - mu_i) / sigma` - outliers are downweighted, which is
  the entire point of robust fitting.
- The scale must be estimated robustly too (the EM/MLE update
  `sigma^2 = sum_i w_i (y_i - mu_i)^2 / n` at the current weights),
  not by the raw-RSS `phi` the Gaussian uses.

## 2. Proposal

- **Distribution contract extension (minimal, backward-compatible)**:
  an optional hook `Distribution.irls_weights(y, mu, weights)`
  returning `None` by default; `GAM._weights` falls back to the
  current `w / (g'^2 * V(mu))` when the hook returns None. Existing
  families are untouched (their hook is never overridden).
- **`TDist(df=4.0)`** (the location-scale t; df = nu user-specified
  and fixed - df estimation per Wood et al. 2016 is a follow-up):
  - `V(mu) = 1` (constant conditional variance; the scale carries
    sigma);
  - `irls_weights`: the robust Lange weights above, using the current
    scale estimate;
  - `phi`: the robust scale update `sum w_i (y_i - mu_i)^2 / n`
    (weights recomputed internally from (y, mu) at the current sigma -
    the EM/MLE update converges within the PIRLS loop);
  - `log_pdf` / `deviance` / `sample` via `sp.stats.t`
    (logpdf/nnlf-like closed forms; rvs);
  - scale estimated (not known); df validated > 0.
- **`TGAM(df=4.0, ...)`**: identity link, mirroring LinearGAM
  (callbacks/defaults); the t is for continuous responses.
- **Persistence**: rides the X8 distribution-params channel (df
  survives save/load).
- **Out of scope**: df estimation, the asymmetric-Laplace quantile
  regression variant (the maintainer's side note in #137 - its own
  track if wanted), non-identity links.

## 3. Oracle strategy

No mgcv oracle (the spec is the robust-IRLS literature: Lange et al.
1989 for the weights; Wood et al. 2016 for the non-exponential-family
fitting). The verification is the property that motivates the track:

- **robustness gate**: contaminated data (a smooth truth + 5% of
  observations at +10 sigma) - the t fit tracks the uncontaminated
  truth while the Gaussian fit is materially pulled; quantified as the
  max deviation of mu_hat from the true smooth on the clean support
  (t materially smaller than Gaussian).
- **Gaussian limit**: df = 1e5 reproduces the NormalDist fit.
- **units**: log_pdf matches `sp.stats.t.logpdf`; the seeded sample
  moments match the location-scale t.

## 4. TDD order

1. RED-1 (units): log_pdf vs `sp.stats.t.logpdf`; V == 1; seeded
   sample moments.
2. RED-2 (robustness): the contaminated-data gate above, with the
   Gaussian contrast.
3. RED-3 (Gaussian limit): df = 1e5 coefficients match LinearGAM's
   within tolerance.
4. RED-4 (persistence): save/load preserves df and predictions.
5. RED-5 (contract safety): the hook default leaves every existing
   family's weights byte-identical (the main suite's regression
   coverage; the hook returns None for all of them).
6. GREEN: the implementation; full suite stays green.

## 5. Risks & rollback

- The contract hook touches the shared PIRLS weight path: the default
  fallback is byte-identical behavior for all existing families
  (RED-5 + the full suite gate it).
- The robust scale update is implicit (weights depend on sigma);
  convergence within the PIRLS loop must be observed, not assumed -
  RED-2's recovery gate is the evidence.
- Non-convergence for extreme contamination: the existing PIRLS
  iteration cap + the fail-loud conventions apply.
- Single-commit revert.

## 6. License discipline

Lange, Little & Taylor (1989) for the robust IRLS weights; Wood, Pya &
Safken (2016, JASA) for the non-exponential-family fitting framework;
`sp.stats.t` as the vetted computation; no mgcv source read.

## 7. Files to be touched (exhaustive)

- `pygam/distributions.py` (`TDist`; the optional hook on the base
  class)
- `pygam/pygam.py` (`TGAM`; the `_weights` fallback consultation)
- `pygam/tests/test_x9_tdist.py` (new RED gates)
