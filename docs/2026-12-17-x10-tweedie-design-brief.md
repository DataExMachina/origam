# X10 design brief — Tweedie distribution (#314)

Date: 2026-12-17. Status: DRAFT, awaiting user approval.

## 1. Problem

#314 asks for the Tweedie distribution — the compound Poisson-Gamma
exponential dispersion family for 1 < p < 2 (Var = phi * mu^p): the
standard model for zero-inflated continuous responses (insurance /
medical claims). No design direction exists in the thread.

The pieces split by difficulty:

- **Closed form**: `V(mu) = mu^p`; the GLM deviance (the standard
  Tweedie deviance); the compound Poisson-Gamma representation for
  `sample`; the Pearson scale estimate (pyGAM's generic `phi`
  `sum w V^-1 (y-mu)^2 / (n - edof)` IS the Pearson chi-square/df for
  the Tweedie - no override needed).
- **The density (the involved piece)**: the Tweedie log-density
  requires the Dunn & Smyth (2005, Statistics and Computing 15:267-280)
  series evaluation - the infinite series with the "from the middle"
  truncation logic. The maintainer's own note (in the #110 thread)
  warns that "considerable care has to be taken to ensure the
  computations maintain numerical stability".

## 2. Proposal

- **`TweedieDist(power=1.5)`**: `power` (p) user-specified, strictly
  in (1, 2), validated at construction; the scale (phi) estimated via
  the base `phi` (the Pearson scale).
  - `V(mu) = mu^p` (drives the PIRLS weights with the log link:
    W = mu^(2-p));
  - `deviance`: the closed-form Tweedie deviance;
  - `sample`: the compound Poisson-Gamma simulation (closed form);
  - `log_pdf`: the Dunn & Smyth series - **GREEN is gated on sourcing
    the exact series equations from the paper (or an equivalent
    citable source) before any implementation**: the formulas will not
    be reconstructed from memory. The truncation (as implemented): a
    doubling log-space window keeping terms within 39 nats of the
    window maximum - by log-concavity, the same term span the paper's
    "from the middle" summation covers - with a hard 8192-term cap
    that warns.
- **`TweedieGAM(power=1.5, ...)`**: log link, mirroring
  `PoissonGAM`/`NegativeBinomialGAM`.
- **Persistence**: `power` rides the X8 distribution-params channel.
- **Out of scope**: p estimation (profile likelihood - follow-up),
  p <= 1 / p >= 2 boundary families (Poisson/Gamma already exist),
  the series for the p < 1 / p > 2 regimes.

## 3. Oracle strategy

The strongest available test needs no external oracle: **the
implemented density must integrate to 1** (numerical quadrature over a
dense y-grid for several (mu, phi, p) triples) - this validates the
series (the normalizing constant) exactly where hand-derivation would
be risky. Plus: sample moments (mean ~ mu, var ~ phi*mu^p), fit
recovery on simulated Tweedie data, the boundary limits (p -> 1+ vs a
Poisson-like fit on nearly-count data; p -> 2- vs GammaGAM), and
persistence.

## 4. TDD order

1. RED-1 (units): the density integrates to 1 (quadrature, several
   (mu, phi, p)); V and the deviance match their closed forms.
2. RED-2 (sampling): seeded compound-Poisson-Gamma draws have mean ~ mu
   and variance ~ phi*mu^p, with a point mass at zero for large
   phi*mu^(2-p) (the zero-inflation property).
3. RED-3 (fit recovery): the fitted mu_hat tracks the known truth on
   simulated Tweedie data (correlation band).
4. RED-4 (limits): p near the boundaries behaves like the
   corresponding existing family (loose bands).
5. RED-5 (persistence): save/load preserves a non-default power.
6. GREEN: the implementation; full suite stays green.

## 5. Risks & rollback

- The series is the risk concentration: wrong series = a silently
  un-normalized density. The integral-to-1 gate (RED-1) is designed to
  catch exactly this, and the density is the ONLY piece without a
  closed form - the fit itself would remain correct even if the
  density regressed.
- Series performance: vectorized truncation with a documented maximum
  iteration count; the density is only computed for the statistics
  (log-likelihood/AIC), not per PIRLS iteration.
- If the exact series cannot be sourced this run, the track stops
  after the RED gates with the fit/deviance/sample pieces (all closed
  form) and the density deferred - documented, not shipped wrong.
- Single-commit revert.

## 6. License discipline

Dunn & Smyth (2005) as the series spec (the paper's equations, cited
in the code); the standard GLM Tweedie deviance; `sp.stats.gamma` /
`np.random.poisson` for the compound sampling; no mgcv source read.

## 7. Files to be touched (exhaustive)

- `pygam/distributions.py` (`TweedieDist`; the DISTRIBUTIONS entry)
- `pygam/pygam.py` (`TweedieGAM`; __init__ exports)
- `pygam/tests/test_x10_tweedie.py` (new RED gates)
