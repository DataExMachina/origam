# X11 design brief — Zero-inflated Poisson (#264)

Date: 2026-12-17. Status: DRAFT, awaiting user approval.

## 1. Problem

#264 asks for zero inflation, motivated by scRNA-seq counts following a
zero-inflated Poisson (ZIP) distribution. The thread has no design
direction (0 comments).

The ZIP is a two-part mixture, NOT an exponential dispersion family:

    P(Y = 0) = pi + (1 - pi) exp(-mu)
    P(Y = y) = (1 - pi) exp(-mu) mu^y / y!,   y > 0

    E[Y] = (1 - pi) mu
    Var[Y] = (1 - pi) mu (1 + pi mu)

with `mu` the latent count intensity and `pi` the structural-zero
probability. It therefore cannot ride the PIRLS/V(mu) machinery as a
`Distribution`; the standard fit is Lambert's (1992, Technometrics
34(1):1-14) EM alternation.

## 2. Proposal

**`ZeroInflatedPoissonGAM(PoissonGAM)`** — an EM orchestrator over the
existing Poisson GAM, not a new Distribution:

- **E-step**: the posterior responsibility of the structural zero,
  `r_i = pi / (pi + (1 - pi) exp(-mu_i))` for `y_i = 0` (`r_i = 0` for
  `y_i > 0`).
- **M-step**: (a) `pi = mean(r)` (closed form); (b) re-fit the latent
  Poisson GAM weighted by `(1 - r_i)` — the expected complete-data
  log-likelihood's Poisson part is a weighted Poisson fit, which
  pyGAM's `fit(..., weights=...)` already provides. No PIRLS-core
  changes.
- **Self-starting**: an initial plain Poisson fit, then `pi`
  initialized from the excess zeros (observed minus Poisson-expected);
  the EM alternates from there (a hard cap of 50 passes — the ZIP EM
  is known to converge slowly when the zero fraction is high — with a
  warning on exhaustion, the TGAM.fit pattern).
- **Alternation**: iterate until `pi` changes < 1e-6 (relative), hard
  cap 50 passes, warn on exhaustion — the TGAM.fit pattern (X9,
  reviewed).
- **Interface**: `pi_` attribute (fitted structural-zero probability);
  `predict_mu` reports the latent intensity mu-hat (inherited);
  E[Y] = (1 - pi_) * predict_mu(X) documented for the marginal mean.
- **Likelihood**: override `_loglikelihood`/`loglikelihood` with the
  ZIP log-likelihood (the atom: log(pi + (1-pi) e^-mu); the counts:
  log(1-pi) + Poisson logpmf) so AIC and friends are ZIP-correct.
- **Persistence**: `pi_` must round-trip through save/load (extend the
  X8 distribution-params meta if needed); the gate enforces it.
- **Out of scope** (documented follow-ups): `pi` modeled by covariates
  (the full two-part Lambert ZIP with a logit GAM on the zero part —
  identifiability and 2x fit cost), zero-inflated negative binomial,
  hurdle models.

## 3. Alternatives considered and rejected

- **Full Lambert ZIP (pi by covariates)**: the complete paper model;
  rejected for track scope (two coupled GAMs, identifiability care,
  double fit cost). The constant-pi ZIP is the standard baseline
  (pscl's zeroinfl with an intercept-only zero part) and the EM
  structure carries over unchanged if the follow-up is wanted.
- **"Tweedie covers the zeros" (#314)**: different science — Tweedie
  zeros are the Poisson-mechanism zeros of a compound process, not
  structural zeros; #264 asks for ZIP explicitly.
- **A ZeroInflatedPoissonDist Distribution subclass**: would force the
  mixture into the exponential-dispersion V(mu) contract it does not
  satisfy (E[Y] != mu breaks the PIRLS pseudo-data derivation).

## 4. Test strategy (TDD order)

1. RED-1 (units): the ZIP log-likelihood matches a hand computation on
   a small fixed case (the atom term and the count term separately).
2. RED-2 (the motivating property): simulate ZIP data with known
   mu(x) and pi; the EM recovers pi-hat ~ pi (loose band) and mu-hat
   tracks the truth (correlation band).
3. RED-3 (limit consistency / does no harm): on plain Poisson data
   (pi = 0), pi-hat ~ 0 and the fit matches PoissonGAM.
4. RED-4 (EM mechanics): the alternation converges (no warning) on
   separable data; `pi_` is in [0, 1).
5. RED-5 (persistence): save/load preserves `pi_` and predictions.
6. GREEN: the implementation; full suite stays green.

## 5. Risks & rollback

- **EM degeneracy**: with very few zeros the responsibilities are
  ~0 and pi-hat ~ 0 — benign (RED-3's regime). With pi-hat -> 1 the
  Poisson weights (1 - r) -> 0 and the latent fit is undetermined;
  the cap + warning makes this observable rather than silent.
- **Statistics semantics**: `statistics_` reflects the *latent
  Poisson* component fit (documented on the class); the ZIP
  log-likelihood is exposed via the overridden `loglikelihood`.
- The wrapper touches no existing class' behavior: PoissonGAM itself
  is unchanged (the EM only *calls* fit with weights). Single-commit
  revert.

## 6. Source discipline

Lambert (1992) as the EM spec (cited in the code); the ZIP moments
above are textbook; no mgcv source read; no new dependency.

## 7. Files to be touched (exhaustive)

- `pygam/pygam.py` (`ZeroInflatedPoissonGAM`; the pygam.py import list
  is untouched — no new Distribution; __all__/__init__ exports)
- `pygam/tests/test_x11_zi.py` (new RED gates)
