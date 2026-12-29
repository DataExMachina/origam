# pyGAM2 — Milestone 7 Review (Statistical Methods Program, X1–X16)

> Recorded 2026-12-18. Companion to [`2026-12-10-pygam2-program-plan.md`](./2026-12-10-pygam2-program-plan.md), the per-track design briefs (`docs/2026-12-*-x*-*.md`), and the [M5 recap](./2026-12-13-milestone-5-recap.md).
> Scope: the M7 merge sequence on `main` (`93a9410..64671c9`, 16 tracks, +7,611 lines) and the `post-m7-fixes` branch (`4b4fe27`, `22737e8`) cut during this review. Session-local doc.

## 1. Verdict

The statistical work is **genuinely strong and mostly correct**, but the review found a **release-blocking segfault** and one **correctness drift** — both now fixed on `post-m7-fixes`. All findings were verified empirically, not taken from the commit messages.

| Area | State |
|---|---|
| New distributions (negbin, t, Tweedie, ALD) | ✅ correct (checked vs theory) |
| #163 p-values (the 7-year bug) | ✅ genuinely calibrated |
| X2 sum-to-zero constraints | ✅ correct (fit-invariant) |
| REML criterion (Gaussian) | ✅ formula + signs correct |
| **Suite stability** | 🔴 **segfaulted deterministically** → fixed (`4b4fe27`) |
| **REML for GLMs** | 🟠 **silently wrong** → gated (`22737e8`) |
| bam stats on Accelerate / CI detection | residual, documented |

After the two fixes: **full suite 440 passed / 1 skipped / exit 0** on macOS Accelerate (previously a hard segfault at ~36%, before which no `test_x*` M7 test even executed in a full run).

## 2. 🔴 The blocker: deterministic segfault (fixed — `4b4fe27`)

`test_gridsearch_memory.py` crashed **6/6 under pytest** (SIGSEGV/SIGILL); a full `pytest pygam/tests` died at ~36%, in `_stats_from_blocks → np.linalg.qr`.

**Root-cause dig (the full arc):**
- It's **heap memory corruption**, layout-sensitive: it vanishes under `MallocGuardEdges`, and even adding an `import` moves the heap enough to hide it. Reliable only in the pytest context.
- **Not the QR itself**: 60 standalone Accelerate QR calls and the exact `vstack`+`qr` pattern on random data both run clean. The QR is the *victim* — something corrupts the heap and the next large LAPACK call trips over it.
- **The trigger is the blocked-QR accumulation.** M7's `_stats_from_blocks` issues ~10 `np.linalg.qr` calls per fit (one per ~1 MB row block) vs the pre-M7 one-QR-per-fit; across a gridsearch's many fits the corruption accumulates to fatal. Decisive in-tree A/B (same repro, only the stats-QR strategy changed): **blocked 3/3 crash, one QR/fit 0/4 clean.**
- **macOS Accelerate specific**: it needs the Accelerate LAPACK + the repeated-call pattern + the fit heap context together.

**Fix:** `_legacy_stats` (the direct path) is back to one QR on the densified weighted design. The n×m stats transient returns (~473 MB peak @ n=1e5) — the **same stability-over-memory trade-off F1 already made** (and the blocked-QR 179 MB number is withdrawn, exactly as F1 withdrew its 179 MB number for carrying a defect). `test_gridsearch_memory` now passes; the memory test was repinned to the measured one-shot transient with the rationale in its docstring.

**Why CI missed it:** `ci.yml` *does* include `macos-latest` — but a layout-sensitive native Heisenbug can pass on the runner's heap while failing reliably in local dev. That's precisely how it shipped, and why a deterministic fix (not just a CI leg) was the right remedy.

## 3. 🟠 REML silently wrong for GLMs (fixed — `22737e8`)

`_estimate_REML` builds the information as `N = Xᵀ·diag(weights)·X` with the **sample weights** — which equals the Fisher information only for the **Gaussian + identity-link** model (there the IRLS working weight equals the sample weight). For GLMs / non-identity links the information needs the working weights, which the routine doesn't form, so `statistics_["REML"]` was a wrong number, stored unconditionally (measured: `PoissonGAM` 186, `normal+log` 37).

**Fix:** gated to `None` for anything but Gaussian+identity. Safe because `fit_fs` already raises for those families, `"REML"` is not a `gridsearch` objective (gridsearch rejects it), and `summary()` doesn't display it — nothing downstream consumes the gated value. Correct GLM REML is future work (needs the mgcv GLM oracle). RED→GREEN test added.

## 4. Verified correct — credit where due (checked, not trusted)

- **All four new distributions.** negbin (NB2 variance, scipy mapping, deviance); **t** (Lange–Little–Taylor robust IWLS, EM scale /n); **Tweedie** (Dunn–Smyth series with correct λ/α/τ, log-space sum, closed-form unit deviance incl. the y=0 limit); **ALD/quantile** (check loss, IWLS majorization, inverse-CDF sampling whose τ-quantile is μ). Paper-faithful.
- **#163 is genuinely fixed.** Null calibration (120 reps, y⊥x): mean p = 0.471, P(p<0.05) = 0.067 — within Monte-Carlo noise of nominal, vs the old anti-conservative "too small" bug. Mildly conservative as Wood's approximation is documented to be.
- **X2 sum-to-zero correct.** Predictions match the pre-X2 reference to 1e-6 (reparametrization is fit-invariant); single tensor-level constraint (mgcv-correct, not per-marginal); by-terms excluded.
- **REML formula** has the right structure and signs (Wood 2011 Laplace marginal; they caught an inverted-sign sketch in review).
- 92 M7 feature tests pass in isolation.

## 5. Residuals & recommendations (not addressed by the two fixes)

1. **bam path (`_pirls_chunked`) still streams blocked QR** — same Accelerate exposure for very large chunked fits. It can't one-shot (streaming is the point). Not reproduced at test sizes (few chunks). **Recommend:** a crash-safe chunked stats route (e.g. Gram accumulation `N=ΣBᵢᵀBᵢ` + one factorization — acceptable conditioning at bam's large-n regime) or a documented macOS caveat. Flagged in-code and in `benchmarks-baseline.md`.
2. **Correct GLM REML** — currently gated off; a real feature gap. Needs an mgcv GLM-REML oracle fixture to implement and validate.
3. **Native-crash detection** — the macOS CI leg exists but didn't catch a layout-sensitive crash. Consider running the suite under a fixed-layout/guard-malloc config, or with `faulthandler` + repeated seeds, on the Accelerate leg.
4. **`objective="REML"` gridsearch** — the X3 brief proposed it; `gridsearch` still rejects it (only GCV/UBRE/AIC/AICc). Either wire it (Gaussian-gated) or drop it from the brief.

## 6. Coverage boundary (what this review did *not* deeply verify)

X13 bam chunk-accumulation equivalence, X15 garrote, X16 batch, X5 lpmatrix, and X7 intervals beyond their (passing) tests; and the mgcv-oracle fixtures were taken as genuine per the commits (R not re-run here). Candidates for a follow-up pass.

## 7. Fixes committed (branch `post-m7-fixes`, not merged)

- `4b4fe27` fix(stats): one QR per fit — blocked-QR stats segfault on macOS Accelerate
- `22737e8` fix(reml): gate the REML statistic to Gaussian + identity

Both verified: suite 440 passed / 1 skipped / exit 0. Not merged to `main` and not pushed — awaiting your review, per the one-branch-per-change convention.

## 8. Final disposition (M7 close-out, 2026-12-18)

Supersedes §7: `post-m7-fixes` was independently reviewed (round 1 found a real leak — the `"gauss"` name-substring gate let `InvGaussDist`+identity through and shipped a silently wrong REML, measured 20.44), fixed RED→GREEN in-review (`9c1e6eb`), re-reviewed (Approved + Clean), and `--no-ff` merged to `main` @ `b4049ab`. The follow-up M8 tinies batch then landed the `fit_fs` exact-`NormalDist` gate (the same substring leak) and surfaced `statistics_["REML"]` in `summary(return_dict=True)` — both `main` @ `a5412be`.

Final certified state at `8cf5b56` (which also tracks `uv.lock`): **446 passed / 1 skipped** (429 subset + 17 heavy, incl. `test_gridsearch_memory.py` — the Accelerate crash file now passes on the affected macOS machine), lint clean, all 31 local branches fully merged.

Residuals carried forward (unchanged from §5, plus): the same name-substring looseness pre-exists nowhere else (audited); `objective="REML"` gridsearch remains rejected — recommend dropping it from the X3 brief. M7 is closed; M8 (doc fixes, answer drafts, maintainer decisions) continues separately.

## 9. Known issue — `clone()` silently reverts distribution params (2026-12-19)

**Re-scopes the backlog item "TDist set_params".** It is broader and more precisely a `clone`/`get_params` bug than a `set_params` one, and it affects **all four parametric GAM subclasses**, not just TGAM.

**Symptom (confirmed):** a bare `sklearn.base.clone` drops the distribution's parameter back to its default —

```
clone(TGAM(df=7)).distribution.df              → 4.0   (want 7.0)
clone(TweedieGAM(power=1.7)).distribution.power → 1.5
clone(QuantileGAM(quantile=0.3)).…quantile      → 0.9
clone(NegativeBinomialGAM(alpha=2)).…alpha      → 1.0
```

**Root cause:** `get_params(deep=True)` does not expose `distribution__<param>`, so `clone` (which rebuilds from `get_params`) loses it. The param is consumed into `self.distribution` (a `TDist(df)` etc.), and `distribution` is in `self._exclude`.

**Scope — narrow:** `set_params(distribution__df=…)` *works* (nested routing), so `GridSearchCV`/pipelines tuning over `distribution__X` are unaffected. Only bare `clone()` and `cross_val_score(estimator, …)` (which clones without re-setting) silently use the default. Still a real sklearn-contract violation (clone must reproduce the estimator), and silent → wrong results with no error.

**Do NOT "fix" by adding a top-level `self.<param>` + a `_validate_params` sync** (tried 2026-12-19, reverted). It collides with the existing design and breaks two tests:
- `test_x14_quantile.py::test_quantile_contract` — tampers via `set_params(distribution__quantile=0.0)`; a `self.quantile → distribution.quantile` sync overwrites the tampered value, so validation stops firing.
- `test_x8_negbin.py::test_negbin_old_archive_loads` — distribution params already persist via a `"params"` meta key; a top-level `self.alpha` adds a second persistence path and breaks the old-archive-defaults contract.

The design deliberately uses **nested distribution params + a `"params"` persistence key**; a top-level convenience param does not compose with it.

**Correct fix (unimplemented):** make `get_params(deep=True)` expose `distribution__<param>` (sklearn's nested convention) so `clone` round-trips, **without** a redundant persist path and **without** a sync that clobbers `distribution__X` tampering. Must keep `test_quantile_contract` and `test_negbin_old_archive_loads` green. Non-blocking; scoped backlog.
