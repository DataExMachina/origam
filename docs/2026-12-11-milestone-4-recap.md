# pyGAM2 — Milestone 4 Recap and Analysis

> Recorded 2026-12-11. Companion to [`2026-12-10-pygam2-program-plan.md`](./2026-12-10-pygam2-program-plan.md), the [M1–M2 recap](./2026-12-11-milestones-1-2-recap.md), and the [M3 recap](./2026-12-11-milestone-3-recap.md).
> Scope: the `milestone-4` merge (`9119b1d`, suite 315 green). Session-local doc.

## 1. What M4 is — and the verdict

M4 is **test infrastructure**: the golden-output harness that freezes the current dense-path model outputs so the **M5 sparse-core engine swap can be verified for numerical equivalence** instead of hoped-at. No production code changed (+1,285 lines, all under `pygam/tests/`).

**Verdict: excellent — the cleanest milestone of the four.** For infrastructure, "correct" means *the net actually catches drift and cannot silently disarm itself*, and it does: fail-closed on every degenerate case, deterministic, self-regeneration structurally prevented. Verified on this machine — all 21 M4 tests pass in 1.70 s, well under the 60 s budget, and the 13 archives reproduce from seed within 1e-8.

## 2. What landed

A recorder/verifier (`golden_harness.py`), a drift comparator (`golden/compare.py`), 13 frozen `.npz` archives + a provenance manifest, and three test modules. Verified properties:

| Property | How it's achieved |
|---|---|
| **Determinism** | per-scenario seed = `SEED_BASE + crc32(name)` — stable when a scenario is inserted mid-matrix |
| **Fail-closed** | missing / unexpected / orphan keys, shape mismatch, NaN/inf on *both* sides, unreadable archives (`allow_pickle=False`), `unfrozen` scenarios, and out-of-range rtol all fail verification |
| **No self-regeneration** | `record` and `verify` are separate actions; `record()` cannot write the committed manifest (round-1 BLOCKER, now structurally impossible); the suite only calls `verify()` |
| **Full-diff reporting** | `compare_golden` accumulates *every* drift (key, max abs/rel diff, violated tolerance) — built for M5's needs |
| **Anti-disarming** | manifest `rtol` clamped to `(0, 1e-4]` so a disarming commit fails loudly |
| **Provenance** | manifest records git_sha, python/numpy/scipy/pygam versions, seeds, tolerance kind |

Coverage matches the plan's M4 spec exactly — 5 families × 4 links × weights × exposure × 2 constraints:

`linear_identity`, `normal_log_link`, `logistic_logit`, `poisson_log`, `poisson_log_exposure`, `poisson_identity`, `gamma_inverse`, `gamma_log_link`, `invgauss_inverse`, `linear_weights`, `logistic_weights`, `linear_monotonic_inc`, `poisson_monotonic_dec`.

Frozen outputs per scenario: `coef_`, `edof`, `scale`, `AIC`, `AICc`, `loglikelihood`, `deviance`, `gcv_ubre`, `edof_per_coef`, `se`, `predictions`, `ci`.

The review rounds caught the exact anti-patterns that silently neuter a golden harness — a BLOCKER (`record()` mutating the committed manifest on every suite run), a CRITICAL (`compare_golden` failing *open* on NaN golden values), and a MAJOR (a new scenario in code *escaping* the net). All three would have left a green but useless harness.

## 3. Findings & gaps

1. **Coverage gap that undercuts the stated purpose: no tensor (`te`), factor (`f`), or multi-term scenarios.** Every scenario is `s(0) + s(1)` — two univariate P-splines. But M5's sparse core is *banded per-term assembly and tensor products*, so `te()`/`f()`/mixed terms are the structures most likely to drift in the swap — and the net would not catch it. This is *in-spec* (the plan listed families×links×weights×exposure×constraints, not term structure) but it is the #1 risk against M4's reason for existing. **Addressed concretely in §4.**
2. **Uniform 1e-8 tolerance is likely too tight for the M5 swap.** The plan called for a *per-family* policy; the committed manifest is flat global 1e-8. The `per_key_rtol` machinery exists but is unused. A Cholesky-based sparse solve can differ from QR+SVD by >1e-8 on GLM `cov`/`ci` even when equivalent. **Policy proposed in §4.**
3. **`global_relative_max_abs` can mask drift in small-magnitude coefficients** (denominator is the array's global max|expected|). Fine for dominant-behavior equivalence; worth knowing.
4. **Off-diagonal `cov`, `p_values`, `partial_dependence` not frozen.** `se` pins the cov diagonal only; p_values reasonably omitted (known-buggy #163); PD overlaps `predictions`. Minor.
5. **CI-budget test checks *recorded* `fit_seconds`, not live wall time.** Reasonable proxy (live is 1.7 s); wouldn't catch a live slowdown without a re-record. Minor.
6. **Inherent golden fragility**: archives recorded on numpy 2.5.5 / scipy 1.16.3; a BLAS/LAPACK or library bump could break 1e-8. Mitigated by tolerance-based (not byte-hash) comparison + version provenance. Standard maintenance caveat.

## 4. M5-readiness — recommended harness additions (ready to apply)

These make the net protect the part of the M5 swap most likely to break. All three term **structures** (65 / 25 / 25 coefficients respectively, verified to fit on the current code) appear across the four new scenarios below. This is a drop-in extension of the existing harness, not a rewrite.

### 4a. Generalize X-generation (determinism-preserving)

New scenarios need a categorical column; existing ones must keep their exact RNG draw or their frozen archives break. Add an `x_fn` to the scenario dict whose **default reproduces the current call byte-for-byte**:

```python
def _x_default(rng):
    # MUST stay identical to the pre-change draw so existing archives verify
    return rng.uniform(0.05, 1, (N_SAMPLES, 2))

def _x_with_factor(n_cont, n_cat=4):
    def build(rng):
        cont = rng.uniform(0.05, 1, (N_SAMPLES, n_cont))
        cat = rng.integers(0, n_cat, (N_SAMPLES, 1)).astype(float)
        return np.hstack([cont, cat])   # categorical is the LAST column
    return build
```

`_scenario(...)` gains `x_fn=_x_default`; `_fit_scenario` uses `X = scenario["x_fn"](rng)` in place of the hard-coded `rng.uniform(...)`. **Determinism trap to call out in the commit:** the default `x_fn` must issue the identical `rng.uniform(0.05, 1, (N_SAMPLES, 2))` call, or every existing scenario's seed stream shifts and all 13 archives must be re-recorded.

### 4b. New scenarios (tensor, factor, mixed; one Gaussian + one GLM)

```python
# modest n_splines on the tensor keeps the archive small and the CI budget intact
_scenario("linear_tensor", "normal", "identity",
          lambda: LinearGAM(te(0, 1, n_splines=[8, 8])), _y_linear),            # 65 coef

_scenario("linear_factor", "normal", "identity",
          lambda: LinearGAM(s(0) + f(1)), _y_linear,
          x_fn=_x_with_factor(n_cont=1)),                                        # 25 coef

_scenario("poisson_mixed", "poisson", "log",
          lambda: PoissonGAM(s(0) + l(1) + f(2)), _y_counts,
          x_fn=_x_with_factor(n_cont=2, n_cat=3)),                               # 25 coef

_scenario("logistic_tensor", "binomial", "logit",
          lambda: LogisticGAM(te(0, 1, n_splines=[8, 8])), _y_binary),           # 65 coef, GLM tensor
```

Requires `from pygam import f, l, te` (alongside the existing `s`). `_y_binary`/`_y_counts` already read `X[:, 0]` / `X.sum(axis=1)`, which stay valid when a trailing categorical column is present (worth a one-line check per scenario).

### 4c. Per-family / per-key tolerance policy (stage the machinery)

The infra already supports `per_key_rtol`; it just isn't used. Proposal — **start here, then calibrate empirically at M5-W5** once the sparse solver's real drift is known (these are starting points, not measured bounds):

| Output group | Keys | Normal/identity | GLM (log/logit/inverse links) | Rationale |
|---|---|---:|---:|---|
| First-order | `coef_`, `predictions`, `edof`, `edof_per_coef` | 1e-8 | 1e-7 | what users read; tightest |
| Fit scalars | `scale`, `AIC`, `AICc`, `loglikelihood`, `deviance`, `gcv_ubre` | 1e-8 | 1e-7 | aggregate, mildly amplified |
| Variance | `se`, `ci` | 1e-7 | 1e-5 (1e-4 for inv_gauss) | variance path compounds solver error; worst-conditioned family loosest |

Record this as per-key overrides in each scenario's `tolerance` block so M5 loosens *specific* keys *with justification* in the commit — never the global rtol. Keep `MAX_RTOR` as the hard ceiling (raise it only if a documented family genuinely needs it).

### 4d. Apply checklist (TDD, per project discipline)

- [ ] On a prep branch (e.g. `golden-m5-prep`), add 4a/4b with a RED test first (`unfrozen` must flag the new scenarios before they're recorded — the net's own guard proves it works).
- [ ] `python -m pygam.tests.golden_harness record`; confirm the 13 existing archives are **value-identical** (only zip metadata changes) and 4 new archives + manifest entries appear.
- [ ] `verify()` green; full suite green; confirm total `fit_seconds` still < 60 s (the tensor adds ~65-coef fits — still milliseconds).
- [ ] Commit the new archives + manifest with the determinism-trap note from 4a.

## 5. Next step

The recommendation above is concrete and verified-to-fit, but it **adds and re-records committed test fixtures** and so belongs on its own branch under the project's one-branch-per-milestone + TDD discipline. Say the word and I'll implement 4a–4c on a `golden-m5-prep` branch (RED test first, re-record, verify green) — this is the natural first task of M5 prep.
