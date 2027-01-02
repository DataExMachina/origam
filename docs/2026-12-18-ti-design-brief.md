# ti() design brief — the pure tensor-product interaction (#307)

## 1. Semantics (mgcv `ti`, Wood 2017)

`ti(x1, x2)` is the tensor-product interaction with the main-effect
directions EXCLUDED, for use alongside explicit main effects:

    y ~ s(x1) + s(x2) + ti(x1, x2)

The defining property is a SPACE property, not a zero-margin property:
the ti's column space contains no function of the form `a(x1)` or
`b(x2)` (in particular no constant), so the interaction cannot compete
with the main-effect terms for identifiability. (mgcv's ti does not
guarantee that the *fitted* surface has zero marginal averages either;
the guarantee is the span exclusion.)

## 2. Construction in the house P-spline idiom

For marginals with bases `B_i` (n × k_i) and penalties `S_i` (the
2nd-difference penalty, symmetric PSD, null space = the constant +
linear directions for the default cubic case):

- eigendecompose each `S_i`; `Q_i` = the orthonormal RANGE basis
  (eigenvectors with eigenvalues above tol); `r_i = rank(S_i)`.
- ti design: `(B_1 ⊗ B_2 ⊗ ...) · (Q_1 ⊗ Q_2 ⊗ ...)` — the tensor of
  the full marginal bases conjugated into the range⊗range subspace.
  Column-space check: the constant direction `v_1 ⊗ v_2` (the
  partition-of-unity representations) lies in null(S_1) ⊗ null(S_2),
  which `Q_1 ⊗ Q_2` annihilates → the constant (and every pure main
  effect, whose "other-factor" component is constant) is NOT in the
  ti span.
- ti penalty: `(⊗Q_i)ᵀ · (Σ_i kron-marginal-penalties) · (⊗Q_i)` —
  the te penalty (the house's ANOVA-style sum of marginal krons,
  terms.py build_penalties) conjugated into the same subspace; PSD on
  the ti space, and PD there (the range is where S_i > 0) → the ti
  needs NO identifiability constraint (no sum-to-zero — that is why
  the tensor-level sum-to-zero must be suppressed for ti).
- `n_coefs = Π r_i` (e.g. (10−2)² = 64 for two default 10-spline
  marginals, vs 100 for te).

Mechanism: TiTerm(TensorTerm) overrides compile (marginal compiles +
the projectors; the tensor-level sum-to-zero Z deleted), n_coefs (the
property → the rank product), build_columns (the parent's tensor, then
the `⊗Q` dot) and build_penalties (the parent's raw penalty, then the
`⊗Q` conjugation) — the same coefficient-space conjugation seam the
sum-to-zero machinery uses.

## 3. Scope & caveats

- sign constraints are not supported: the masks act on the raw kron
  coefficients, which the range projection does not preserve —
  rejected at compile.
- the projection is scale-invariant (null((lam + floor)·S) = null(S)),
  so lam and lam_bounds on the marginals do not affect it.
- a cyclic marginal's periodic penalty is rank-deficient by
  construction (the fold/trim leaves D at k×(k−2)), so the projection
  applies there too — no special case.
- the projector is (Πk_i)×(Πr_i): practical for a handful of marginals
  with modest k.
- the eigendecomposition tolerance is relative (1e-12·λmax): genuine
  weakly-penalized directions survive at any k; the true null
  (~eps·λmax) is cropped.
- the eigendecomposition is per-marginal k×k at compile (trivial
  cost); the projectors are recomputed lazily after an archive
  round-trip (the term dispatches under its own registry name
  `ti_term`).

## 4. Gates (RED before any implementation)

1. **Structure**: a zero-mean pure main effect is representable in the
   te span (relative lstsq residual 0.0005) and excluded from the ti
   span (0.0925 — 185×); `n_coefs(ti) == (k−2)²` (with the te's own
   tensor sum-to-zero, n_coefs(te) == k²−1).
2. **Recovery**: on `y = f1(x1) + f2(x2) + g(x1,x2)` with a strong
   saddle interaction and a linear f2 (in s(1)'s null space, outside
   the ti span), `s(0) + s(1) + ti(0, 1)` under gridsearch recovers
   the components separately — measured 0.997 / 0.975 / 0.975; the
   penalized component split bounds the exact recovery, so the gates
   sit at 0.95 with the measured values documented (the space
   exclusion itself is pinned exactly by the structural test).
3. **Persistence**: the save/load archive round-trip dispatches back
   to TiTerm and reproduces the predictions.
4. **Fail-closed**: sign constraints on ti are rejected.
