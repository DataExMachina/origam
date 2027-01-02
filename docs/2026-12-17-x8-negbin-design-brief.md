# X8 design brief — negative binomial distribution (#110)

Date: 2026-12-17. Status: DRAFT, awaiting user approval.

## 1. Problem

#110 asks for a negative binomial distribution for overdispersed
counts (V(μ) = μ + μ²/α, more zeros/heavier tails than Poisson). The
thread's design consensus (maintainer + contributors):

- the dispersion parameter alpha is **user-specified** ("keep the
  dispersion parameter as a given for now" - dswah); estimating alpha
  is a possible follow-up, not this track;
- pair it with the log link and mirror the Poisson flow (IRLS works:
  with fixed alpha the NB2 model is a one-parameter exponential family
  in mu).

pyGAM's Distribution ABC already has the right hooks: `V(mu)` is a
first-class variance function, `log_pdf`/`deviance`/`sample` are the
family contract, and `sp.stats` is the established computation idiom
(`PoissonDist.log_pdf` uses `sp.stats.poisson.logpmf`).

## 2. Proposal

- **`NegativeBinomialDist(alpha=1.0)`** (NB2 parameterization,
  V(mu) = mu + mu^2 / alpha):
  - `log_pdf` via `sp.stats.nbinom.logpmf(y, n=alpha,
    p=1/(1 + mu/alpha))` (the vetted pmf; in scipy's `nbinom(n, p)`
    parameterization the NB2 match is `n = alpha`,
    `p = 1/(1 + mu/alpha)`: mean `n(1-p)/p = mu`, variance
    `n(1-p)/p^2 = mu + mu^2/alpha` — this corrects the draft's
    `n = 1/alpha` parameterization);
  - `V(mu) = mu + mu**2 / alpha` (drives the PIRLS working weights:
    with the log link, W = mu / (1 + mu/alpha));
  - `deviance`: the NB2 closed form
    `2 * sum[y*log(y/mu) - (y + alpha)*log((y + alpha)/(mu + alpha))]`
    with the y=0 limit `y*log(y/mu) -> 0`;
  - `sample(mu)` via `np.random.negative_binomial(n=alpha,
    p=1/(1 + mu/alpha))` (the codebase's legacy-RNG idiom);
  - `scale=1` excluded (alpha is the dispersion shape, not a scale);
  - alpha validated > 0 at construction.
- **`NegativeBinomialGAM(alpha=1.0, ...)`**: log link, mirroring
  `PoissonGAM` (same callbacks/defaults); exposure and weights flow
  through the existing fit path.
- **Persistence**: the save meta's distribution block carries only
  `name` + `scale` today, so a non-default alpha would be silently
  lost on `load()`. Extend the meta with the distribution's own
  params (`self.distribution.get_params(deep=False)`) and pass them
  to the constructor on load; the Poisson/Binomial/Gamma/etc. loads
  are unchanged (their params are scale-only, already carried).
- **Out of scope**: alpha estimation (profile likelihood / joint
  optimization - follow-up), links other than log, the zero-inflated
  variant (X11).

## 3. Oracle strategy

No mgcv oracle: `sp.stats.nbinom` is the vetted black box for the pmf,
and the fit-level gates are self-consistency (recovery, the Poisson
limit, dispersion capture) - the same style as the X3/X7 statistical
gates.

## 4. TDD order

1. RED-1 (distribution units): `log_pdf` matches
   `sp.stats.nbinom.logpmf` on a grid of (y, mu, alpha); `V` matches
   the closed form; `sample` draws have mean ~ mu and variance ~
   mu + mu^2/alpha (seeded, loose tolerances).
2. RED-2 (fit recovery): on overdispersed NB data (alpha=2, known
   smooth truth), the fitted mu_hat tracks the truth (per-point
   correlation > 0.95 and the RMSE within the noise floor).
3. RED-3 (Poisson limit): with alpha=1e6 the NB fit's coefficients
   match a PoissonGAM fit on the same data (the variance function ->
   mu), within tolerance.
4. RED-4 (dispersion capture): on overdispersed data, the NB deviance
   / n is materially smaller than the Poisson deviance / n (the NB
   variance function fits the overdispersion the Poisson cannot).
5. RED-5 (persistence): save/load with a non-default alpha reproduces
   predictions; the reloaded distribution's alpha matches.
6. GREEN: the implementation; full suite stays green.

## 5. Risks & rollback

- The persistence change touches the shared save/load path: the meta
  gains a key - old archives load unchanged (missing key -> default
  construction, same as today); gated by RED-5 and the existing
  persistence suite.
- NB deviance overflow for large mu*alpha: computed in log space via
  scipy where possible; the unit gates pin the numerics.
- Single-commit revert.

## 6. License discipline

The NB2 GLM standard results (variance function, deviance, IRLS
weights - Wedderburn 1974; the issue's linked lecture notes) as spec;
`sp.stats.nbinom` as the vetted computation; no mgcv source read.

## 7. Files to be touched (exhaustive)

- `pygam/distributions.py` (`NegativeBinomialDist`)
- `pygam/pygam.py` (`NegativeBinomialGAM`; the save/load distribution
  params)
- `pygam/tests/test_x8_negbin.py` (new RED gates)
