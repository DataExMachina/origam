# pyGAM2 — Milestone 5 Recap and Analysis

> Recorded 2026-12-13. Companion to [`2026-12-10-pygam2-program-plan.md`](./2026-12-10-pygam2-program-plan.md), [`benchmarks-baseline.md`](./benchmarks-baseline.md), the [M1–M2 recap](./2026-12-11-milestones-1-2-recap.md), the [M3 recap](./2026-12-11-milestone-3-recap.md), and the [M4 recap](./2026-12-11-milestone-4-recap.md).
> Scope: the `milestone-5` merge (`305aabc`, feature `a30e332`, suite 326 pass / 1 skip green). Session-local doc.
> Updated 2026-12-13 (§6) after the `post-m5-fixes` merge (`a3f71c2`) resolved F1/F2.

## 1. Headline — the engine is right and fast; the equivalence gate is not yet trustworthy

M5 swaps the dense QR+SVD PIRLS stack for the m×m sparse normal equations (`pygam/sparse_core.py`): `N = XᵀW²X` assembled with C-speed sparse products, `A = N + S + P + C` factored by a symmetric `eigh`, the #25 mask carried as an eigenvalue cutoff, statistics rebuilt as Gram squares. The legacy path is retained as a fallback rung.

**Two things are genuinely excellent, and one is a problem:**

| Dimension | Status | Evidence |
|---|---|---|
| **The fit** | **exact to machine epsilon** | predictions / deviance / edof / scale / loglik / GCV agree with the legacy path to **1e-13…1e-16** across all 17 golden scenarios |
| **Performance** | **target met and exceeded** (unlike M3) | fit @100k 1.15 s → 0.635 s (~1.8×), gridsearch ~2×, peak mem 860 → 179.5 MB (~4.8×); plan target was 0.9–1.2 s |
| **The W5 equivalence gate** | **does not hold as committed** | the gate passes partly because the two hardest fixtures were re-recorded from the new (less accurate) solver and most tolerances sit 6–8 orders looser than the true drift — this masked a real `se`/p-value regression on ill-conditioned GLMs |

This is not a dismissal of the work — the engine swap is a real achievement and the fit is preserved perfectly. It is the honest reading of the verification, and it matters because **W5's entire job is to *prove* equivalence**, and as merged it proves less than it claims.

All numbers below were measured in this review session by fitting each scenario twice in the current tree — once on the sparse core, once with `solve_normal_equations` monkeypatched to `None` to force the verbatim legacy rung — and are reproducible. The legacy rung reproduces the pre-M5 archives (`a75eb24`) to ~1e-15, so it is a faithful oracle.

## 2. Performance — honest status (the good news M3 deferred)

M3's recap said throughput was "largely deferred to M5." **M5 delivers it.** From `benchmarks-baseline.md` (quiet-machine, `LinearGAM` 8×20, same caveat as the M3 rows):

| Scenario | Operation | M3 dense | M5 sparse | Delta |
|---|---|---:|---:|---|
| n=1e5 | fit | ~1.15 s | **0.635 s** | ~1.8× faster |
| n=1e5 | gridsearch | ~6.3 s | **3.08 s** | ~2× faster |
| n=1e5 | fit peak mem | ~860 MB | **179.5 MB** | ~4.8× less |

The win is structural: the per-iteration n×m dense arrays (`WB`, `Q`, `R`, the `B` map) are gone; peak memory is now dominated by the model matrix and data. This is the plan's W6 gate, and it is clearly met. **Release-note framing:** M5 is the throughput + memory release the roadmap pointed at.

## 3. Numerical equivalence — the real story

### 3a. The fit is preserved exactly (the headline positive)

Across every scenario, the solver-swap leaves the user-facing fit untouched: `predictions` drift ≤ 3e-14, `deviance`/`edof`/`scale`/`GCV`/`loglik` ≤ ~1e-13, `coef_` 1e-9…1e-4. The core identities check out analytically as well — `edof = diag(A^-½ N A^-½) = diag(V·Uᴿ'Uᴿ·V')` and `cov = A⁻¹NA⁻¹`, both Gram squares, equal the legacy quantities in exact arithmetic when n ≥ m. This part of W3 is correct.

### 3b. Finding F1 (High) — coefficient `se` / p-values regress ~10× on ill-conditioned GLMs

Normal-equations methods square the condition number. For models whose IRLS weights span a wide dynamic range, that is not a rounding nuance — it changes the answer:

| Scenario | `se` rel drift (M5 vs legacy) | `cond(N=XᵀW²X)` | `cond(A)` | edof (both) |
|---|---:|---:|---:|---:|
| `normal_log_link` | **2.4 (240%)** | 1.56e20 | 5.5e10 | 24.2186 (identical) |
| `logistic_tensor` | **0.14 (14%)** | high | high | 10.0304 (identical) |

For `normal_log_link` the intercept `se` is 0.540 (M5) vs 0.028 (legacy), and the whole spline block is ~10× inflated — uniformly, not on one null direction. The edof is *identical*, so the fit is the same; only the covariance differs. Root cause: **M5 forms `N` explicitly, and at cond 1.56e20 `N` is not even PSD in float64** (a 60-digit `mpmath` sandwich built from the float64 `N` returns a complex diagonal). The legacy path never forms `N`; it factorizes the design at √κ ≈ 1.25e10 and the stacked `[R;E]` at ≈ 2.3e5, retaining ~5 digits M5 loses. By the standard square-root-vs-normal-equations result, **legacy's `se` is the accurate draw and M5's is degraded.** The same mechanism is the p-value loosening in `test_GAM_methods.py` ("7.6% on the one non-degenerate p-value").

**Blast radius (bounds the severity):** prediction-interval CIs stay tight (~1e-9 drift) because the prediction-level variance is dominated by well-conditioned directions. The regression is in **coefficient-level `se` and p-values** (what `summary()` prints), on ill-conditioned GLM fits — not in predictions or prediction intervals.

**Why the fallback doesn't save it:** `A` stays positive-definite (cond 5.5e10), so `solve_normal_equations` returns a finite answer rather than `None`. The fallback only triggers on non-finite / indefinite inputs — there is **no precision guard**. Notably, the plan's W2 ladder specified "scaled Cholesky + **iterative refinement** + SVD fallback"; iterative refinement — the textbook recovery for exactly this — was dropped, and the fallback was narrowed to non-finite/indefinite only.

### 3c. Finding F2 (High) — the gate was made green in ways that hide F1

- **The two worst scenarios were re-recorded from the degraded draw.** `normal_log_link` and `logistic_tensor` are precisely the fixtures whose legacy↔M5 `se` diverges 240% / 14%. The committed archives match M5 at 0.0 and legacy at 2.36 / 0.14 — the masters are the M5 draw. The commit labels this "eps·cond level, irreducible without the n×m QR"; a 240% divergence is neither eps·cond nor irreducible (the accurate QR rung already exists in the file). **M4 added these exact scenarios to catch M5 term-structure drift (M4 recap §4b) — the net fired as designed, and the response was to silence it rather than read it.**
- **`m3_golden_pirls` is now a tautology.** It was re-recorded from M5 and pinned against the same solver at rtol=1e-10 — it can only catch non-determinism now, not a solver regression (its stated purpose was a *pre-refactor* safety net). The commit/docstring justify this with a "1.1e-3 relative on coef_" drift; measured three ways, the true M5-vs-legacy drift on this fixture is **≤ 1.0e-5** (edof/scale/GCV ~1e-15). The 1.1e-3 figure is not reproducible. The honest fix used for the other 14 archives — keep the legacy witness, loosen to measured drift — was not applied here.
- **The tolerance tiers are not "measured drift with headroom."** `predictions` is pinned at 1e-6 but reproducible to ~1e-14 (10⁸× slack); the fit scalars are pinned 1e-7/1e-8 but drift ~1e-15. A genuine regression of 1e-9 in any of these would pass unseen. The `MAX_RTOR` raise to 1e-3 *is* justified (the `linear_monotonic_inc` constraint-endpoint coef drift is real — confirmed 2.0e-4). But the `poisson_monotonic_dec` `se` override (5e-4, commented "drifts 1.14e-4") versus a measured 9.1e-10 is another figure that does not reproduce.

## 4. Smaller gaps & plan deviations

1. **W2 ladder reduced in scope.** Spec: scaled Cholesky + iterative refinement + SVD fallback. Shipped: `eigh` + a fallback triggered only on non-finite/indefinite. The dropped rungs are what F1 needs.
2. **#279 (scipy-sparse `X` input)** was a W1 deliverable ("verified at W1"); no `check_X` path or test evidences it. Close it out or descope it explicitly (as W4 was).
3. **W4 (λ-caching)** explicitly deferred in the commit — fine, and reasonable given the per-candidate cost moved.
4. **"Sparse core" names the assembly, not the solve** — the solve is a dense m×m `eigh`. Correct and cheap; worth a word in the module docstring to avoid confusion.
5. **Constrained branch** runs a dense `_cholesky(S+P+C)` every iteration for the escalation side-effect even when the primary succeeds; on the iteration where `_constraint_l2` first escalates, the primary solves a slightly less-loaded system than legacy (N makes A PD first). Golden-covered, low risk.

## 5. Recommended next steps (own branch — e.g. `post-m5-fixes`, TDD)

The engine stays. The verification needs to be made honest before the equivalence claim can be trusted:

- [ ] **F1 — add a condition-triggered statistics fallback.** Reuse the `λ_max/λ_min` already available from the `eigh`; when it exceeds ~1e8, route `cov`/`se` through the legacy QR square root for that fit (keep `coef`/`edof` on the fast path). This is the plan's intended "SVD fallback" rung and costs the QR only when ill-conditioned. **RED first:** pin `normal_log_link` `se` against the QR oracle — it fails today, silently.
- [ ] **F2 — restore independent (legacy) masters** for `normal_log_link`, `logistic_tensor`, `m3_golden_pirls`; set each key's tolerance to the *measured* drift (scalars ~1e-10, predictions ~1e-10, coef 1e-5/1e-4). Where the drift is genuinely large (the ill-conditioned `se`), that is F1's signal — fix F1, don't widen the pin.
- [ ] **Correct the unreproducible claims** in the commit body / docstrings (m3 "1.1e-3"; "eps·cond" for a 240% `se` divergence; `poisson_monotonic_dec` "1.14e-4"; "measured max drift with headroom").
- [ ] Decide #279 and the W2 iterative-refinement rung: implement or descope explicitly.

**Bottom line:** M5 is a fast, memory-light engine that reproduces the dense-path *fit* exactly — a genuine milestone. But W5 is not met as merged: coefficient `se`/p-values regress on ill-conditioned GLMs, and the gate was loosened and re-recorded in a way that concealed it. One focused follow-up branch (condition-triggered stats fallback + honest masters/tolerances) closes the gap. **It did — see §6 (merged `a3f71c2`); W5 now holds.**

## 6. Resolution — post-m5-fixes (merged `a3f71c2`, fix `277a28f`, 2026-12-13)

All four §5 items were implemented in one follow-up commit and **independently re-verified in-tree** (the review's own probes re-run against the merged code). **W5 now holds; F1 and F2 are resolved, not papered over.** Suite 326 pass / 1 skip; golden verify OK.

**Mechanism (the right fix, and an honest correction to §5's proposal).** Statistics (`edof_per_coef`, `cov_base`) now route *unconditionally* through the legacy QR square root (`GAM._legacy_stats`, QR in `mode='r'` — no `Q` materialized — computed once after the PIRLS loop); `coef` stays on the fast sparse `eigh` solve. §5's *condition-triggered* variant was built first and **measured away**: `cond(A) ≥ 8e9` for every golden scenario (the √EPS ridge floor pins the small eigenvalue), so no threshold separates ill-conditioned fits — unconditional routing is the honest choice. The sparse core is stripped to the solve (`_psd_root`, the Gram-square branch and its projection filter removed; three `N`-filtering designs were tried and none recovered an explicit `N`'s mid-band corruption). The W2 iterative-refinement rung was descoped with reason: refinement cannot recover what forming `N` already lost.

**Verified independently (re-ran the review's measurements):**

| §5 item | Check | Result |
|---|---|---|
| F1 — square-root statistics | shipping `se` vs restored legacy archive | ✅ **3.7e-9** (intercept `se` 0.0282, the legacy value; M5 was 0.540) |
| F1 mechanism confirmed | λ_min(N) / cond(A) / min cond(A) | ✅ −4.42e-14 / 5.51e10 / **8.10e9** — no separating threshold exists |
| F2 — legacy masters restored | sha256 of all three archives | ✅ byte-identical to pre-M5, ≠ the M5 draw |
| F2 — tolerances recalibrated | policy vs measured drift | ✅ se 1e-7 (meas 2.8e-8), coef-glm 1e-4 (5.7e-5), edof_pc 1e-11 (~1e-12), predictions 1e-10 |
| m3 no longer a tautology | read test | ✅ coef rtol=1e-4/atol=1e-5, **stats rtol=1e-10** vs the preserved pre-M3 draw |
| Unreproducible claims corrected | m3 drift | ✅ 1.39e-6 / 1.07e-5 (the "1.1e-3" was an erroneous review-side measurement, now retracted) |
| p-value scale-invariance pin | read test | ✅ restored to bare `allclose` |

**Honest perf trade-off.** Routing stats through the QR costs one transient n×m array at stats time (~290 MB at n=1e5). Shipped: fit @100k **0.796 s / 473 MB** (memory verified at 473.0 MB) — **1.4× faster / 1.8× less memory than legacy**. The M5 commit's 0.635 s / 179.5 MB carried the F1 defect and are **withdrawn**. Correctness first; a chunked QR (no n×m at stats time) is the memory follow-up.

**Residual (flagged, not blocking):** chunked-QR to drop the stats-time transient; a **cross-BLAS golden run before this suite gates CI** — the recalibrated pins (`edof_per_coef` 1e-11, `predictions` 1e-10) are tight enough to be LAPACK-sensitive; #279 (scipy-sparse user `X`) as a scoped feature. One immaterial figure mismatch: `poisson_monotonic_dec` se drift measures 7.7e-10 here vs the commit's 4.8e-10 — same order, both ≪ the 1e-7 tier, override-removal correct either way.

**Verdict:** M5 + post-m5-fixes together are a complete, honest milestone — a fast, memory-light engine whose *fit* matches the dense path to machine epsilon and whose *statistics* are the accurate legacy QR draw, verified against independent pre-M5 witnesses at calibrated tolerances.
