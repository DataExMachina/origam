# pyGAM2 — Milestones 1 & 2 Recap and Analysis

> Recorded 2026-12-11. Companion to [`2026-12-10-pygam2-program-plan.md`](./2026-12-10-pygam2-program-plan.md) and [`baseline.md`](./baseline.md).
> Scope: everything merged into local `main` up to `c858ccc`. This is a session-local doc (excluded from the upstream branch).

## 1. Executive summary

Two milestones of the pyGAM2 program are complete and merged into local `main`:

- **M1 — Bug fixes:** 20 tasks (19 fixes/pins + 1 triage) resolving **27 issue numbers** fixed-or-pinned, plus one security finding from recon (CWE-95); #551 triaged to the docs track, #565 no action. Touched the numerical core, params contract, callbacks, terms, links, distributions, and packaging.
- **M2 — scikit-learn compatibility:** 8 tasks closing the sklearn interoperability cluster — `predict_proba`, `clone`, `__sklearn_tags__`, `GridSearchCV` / `TransformedTargetRegressor`, pickle-free persistence, and `score`.

Both milestones were delivered under a strict TDD + independent-review workflow (reviewer / security-auditor / slop-auditor), each milestone squash-reviewed over **three review rounds** before merge.

| Metric | M0 baseline | After M1 | After M2 |
|---|---|---|---|
| Suite (passed / skipped) | 162 / 1 | 209 / 1 | **243 / 1** |
| Net new tests | — | +47 | +34 |
| Issue numbers resolved | — | 27 fixed/pinned, 2 triaged | 14 (cluster; #282 deferred) |
| Production LOC (Δ) | — | +358 / −80 | +320 / −5 |
| New runtime dependencies | — | 0 | 0 |

Suite state verified today on `main`: **243 passed, 1 skipped, 0 failed** (`uv run --no-sync pytest pygam/tests -q`, 10.76s). This matches the merge-commit claims exactly.

## 2. Context

pyGAM2 is a local clone of `dswah/pyGAM@main` (base commit `b6a48ab`) being worked through a triaged backlog of 129 open GitHub issues. The program plan groups fixes by **root cause** and stages later work (performance, sparse engine, statistical methods) behind design gates. Delivery is **local-only**: one verified commit per task, one branch per milestone cut from `main` and merged `--no-ff` after review; the user pushes.

**Branching model:**

```
b6a48ab  (upstream base / origin/main)
  └─ milestone-1 ──► 64fc444  Merge M1 (--no-ff)
       └─ milestone-2 ──► c858ccc  Merge M2 (--no-ff)  ◄── main HEAD
```

## 3. Methodology (what makes this credible)

- **TDD law:** no production line before an observed failing test; tests are never weakened/skipped/deleted to go green. Several M1 tasks (e.g. #257, #285/#301, #337, #423) found the reported bug **did not reproduce on current `main`** — those became *pinning* tests that lock the correct contract against regression, honestly labelled as such in the commit bodies.
- **Baseline honesty:** pre-existing reds/warnings recorded in `baseline.md` first (e.g. the `~` bitwise DeprecationWarning at `pygam.py:1223`, the `LogitLink` overflow RuntimeWarning). Success = baseline + target tests, no new failures.

## 4. Milestone 1 — bug fixes

Production changes span 7 modules (`callbacks.py`, `core.py`, `distributions.py`, `links.py`, `pygam.py`, `terms.py`, `utils.py`), +358/−80, backed by 23 new/extended test files (+47 net tests).

| Task | Issue(s) | Area | Root cause fixed |
|---|---|---|---|
| M1-01 | #600 | gridsearch | `fit(X, y, weights)` positional → for Poisson the 3rd arg is *exposure*; candidates fit to `y/e²`. Now keyword `weights=`. |
| M1-02 | #592 | scoring | `(~add_scale)` bitwise-not on a bool = −2, shifting UBRE by `2·scale` and biasing λ selection. Now `not`. |
| M1-03 | #534, #367 | links | Overflow-safe `LogitLink.mu`/`gradient` via `scipy.special.expit` and an `errstate`-guarded gradient; no RuntimeWarning on separable data. |
| M1-04 | #457 | distributions | `NormalDist.log_pdf` applied weights to σ, not σ². |
| M1-05 | #536 | distributions | `InvGaussDist.log_pdf` μ/λ/scale/weights mapping corrected to the Wald parametrization. |
| M1-06 | #505 | distributions | `InvGaussDist.sample(scale=None)` now defaults to fitted scale or raises a precise `ValueError`. |
| M1-07 | #597 | validation | Per-family response domain check (Gamma/InvGauss reject `y=0`; Poisson accepts it) with observed min/max in the message. |
| M1-08 | #521, #522, #496 | core | `get_params` returns copies of **constructor params only** — no fitted/private state, no live-dict aliasing. |
| M1-09 | #580 | core | `set_params` raises on unknown params (sklearn contract) and routes nested `parent__sub` with the same admissibility rule. |
| M1-10 | #596, #573 | callbacks | Validate against the instance's real method signature; subclass overrides honored; deepcopy-safe (class-level install preserves late binding). |
| M1-11 | #545, #535, #303, #298 | summary | Rank-aware per-coef EDoF = `diag(V (U₁ᵀU₁) Vᵀ)` — symmetric PSD, one entry per coefficient, displays for overparameterized/Poisson fits. |
| M1-12 | #257 | sampling | Pinned `LogisticGAM.sample` output shapes (no reproduce on current numpy; contract locked). |
| M1-13 | #285, #301 | partial_dependence | Pinned factor terms whose categories lack a 0 label (one-hot + dummy coding). |
| M1-14 | #230 | terms | Plural params distributed **as a batch** and validated once at final state (`n_splines=[…]` + `spline_order=[…]` no longer cross-check mid-distribution). |
| M1-15 | #337 | utils | CHOLMOD permutation requires `OWNDATA` **and** `WRITEABLE` (`'OW'`); read-only arrays no longer crash `LIL.__setitem__`. |
| M1-16 | CWE-95 | utils (security) | **Removed `eval('np.' + repr(param_dt) + constraint)`** from `check_param` — a hostile `__repr__` could execute code. Replaced with an operator-lookup comparison. |
| M1-16b | #423 | packaging | Test builds the wheel and asserts `pygam/datasets/*.csv` ship, so packaging can't regress. |
| M1-17 | #578 | logistic | `LogisticGAM` accepts arbitrary 2-class labels (strings, non-0/1 ints), exposes `classes_`, decodes on predict; unblocks sklearn pipelines. |
| M1-18 | #551 | triage | Reclassified to the docs track (M8): a notebook rendering issue (empty code cell), not a code bug — no code change. |
| M1-19 | #440, #566 | tests | Backfilled core `get_params`/`set_params` and categorical-term unit tests. (#565 targets a non-existent method → no action.) |

**Highest-value fixes:** M1-01 (silent wrong Poisson coefficients), M1-16 (code-execution surface), M1-08/09 (params contract — ripples into all of M2), and M1-02 (silent λ-selection bias).

## 5. Milestone 2 — scikit-learn compatibility

Production changes concentrated in `pygam.py` (+315) and `terms.py` (+10), plus `scikit-learn>=1.6` added as a **dev extra only** (no runtime dep). 8 new test files, +34 net tests.

| Task | Issue(s) | Delivered |
|---|---|---|
| M2-01 | #477, #283 | `predict_proba` returns `(n, 2)` `[P(classes_[0]), P(classes_[1])]`, rows summing to 1 (`pygam.py`). |
| M2-02 | #478, #340 | `clone` fixed: `TermList.__sklearn_clone__` hands clone a faithful deepcopy; `GAM` no longer mutates the constructor's `terms` (resolution works on a copy; `get_params` reports the pristine spec via `_terms_init`). |
| M2-03 | #482, #247, #273 | `GridSearchCV` end-to-end smokes pass for `LinearGAM` + `LogisticGAM`. |
| M2-04 | #479, #333 | `TransformedTargetRegressor` compatibility smoke passes. |
| M2-05 | #481, #422 | `GAM.__sklearn_tags__` (regressor) / `LogisticGAM.__sklearn_tags__` (classifier) implement the sklearn ≥ 1.6 protocol with a lazy import. |
| M2-06 | #280 | `score` contract pinned by tests (explained deviance / accuracy). |
| M2-08 | #491, #344 | `save`/`load` round-trip through a **pickle-free** npz+json archive (`allow_pickle=False`); `load` dispatches to the saved subclass, class-checked; built-in callbacks only. |
| M2-07 | #282 | **Deferred** to the small-API track: correct LOO prediction needs per-observation hat diagonals through PIRLS masking — its own TDD cycle. |

## 6. Review-round forensics — where the hard bugs lived

The most instructive part of both milestones is the **three review rounds per milestone**. These weren't cosmetic; they caught real correctness defects in the *fixes themselves*:

**M1 review rounds** found:
- Round 1 — **NaN labels silently trained**: `np.unique` counts NaN as a class, so the new 2-class guard passed and the model fit all-zero targets.
- Round 1 — **#578 encoding not wired into gridsearch**: `LogisticGAM.gridsearch` still validated raw string labels and crashed.
- Round 1 — **nested `set_params` still accepted unknown sub-params**, defeating the contract the same commit introduced.
- Round 1 — **callback wrappers pinned bound methods**: `deepcopy`-based copies delegated state back to the original callback instance.
- Round 2 — **`classes_` restored on the wrong paths**: `LogisticGAM.gridsearch` mutated `self.classes_` before the search, and the restore missed `keep_best=False` / no-candidate / exception exits — predictions mislabeled relative to the coefficients.
- Round 3 — **self-win mislabeled**: `GAM.gridsearch` installed a deepcopy of the best model's state even when `best_model is self`, giving `classes_` a fresh identity and mislabeling predictions.

**M2 review rounds** shared one theme — **`clone` fidelity for plural-constructed models**:
- Round 1 — **plural kwargs dropped by clone**: `_terms_init` was captured before plural-kwarg distribution, so `clone(LinearGAM(s(0), lam=5.0))` silently reverted `lam` to the 0.6 default.
- Round 2 — **BLOCKER, plain-`GAM.load` recursion**: the dispatch registry seeded with `GAM` dispatched `GAM.load` back onto itself, infinitely.
- Round 2 — **fitted clone dropped plural kwargs**: fit deletes plural attrs from `__dict__`, so `get_params` stopped reporting them — fixed by the `_plurals_init` snapshot merged in `get_params`.
- Round 2 — **`set_params(terms=…)` invisible to `get_params`**: the working terms changed, the reported constructor spec did not.
- Round 3 — **`KeyError: 'lam'` from `set_params(terms=…) + clone`**: the `_plurals_init` snapshot was only recorded on one of the two terms paths.
- Round 3 — **stale `_plurals_init`**: after `set_params(lam=…)` or a gridsearch λ selection, `get_params` restored the constructor value instead of the effective one. Final state: full clone matrix verified — `{explicit, auto, None} × {unfitted, fitted}` preserves `lam`.

**Takeaway:** the `_terms_init` / `_plurals_init` snapshot machinery (`pygam.py:241–341`) is the load-bearing, non-obvious result of M2 and the part most worth guarding — it reconciles three competing requirements: fit mutates terms, sklearn's `clone` demands the pristine constructor spec, and plural kwargs get "moved onto" the terms during fit.

## 7. Quality posture

- **No new runtime dependencies** across either milestone (plan constraint upheld); sklearn is a dev-only extra.
- **Security:** one real code-execution vector removed (CWE-95); persistence deliberately avoids pickle and loads with `allow_pickle=False` as a trust boundary.
- **flake8 clean** on touched lines (black 88); a dedicated style commit kept the diff reviewable.

## 8. Known gaps / deferred

- **#282** (held-out GCV predictions) deferred to the small-API track — needs PIRLS hat diagonals.
- **#565** needs a non-existent upstream method — no action, documented.
- Two M1-19 TODOs (fit_linear on categorical dtypes; `LinearTerm` flipping a feature's dtype) need a maintainer decision before they can be pinned.
- p-value accuracy (#163 and the X1 cluster) is explicitly out of M1/M2 scope — the summary still warns.

## 9. What's next (per the program plan)

M1 and M2 complete the correctness + interoperability foundation. The remaining roadmap is gated:

- **M3 — performance quick wins** (benchmark harness first, then `cov = V·d⁻²·Vᵀ`, SVD mask, warm-start/matrix-reuse gridsearch, joblib `n_jobs`, memory-flat gridsearch, sparse basis).
- **Gate A** → compiled-kernel decision; **M4** golden-output harness; **M5** sparse normal-equations engine swap; **M6** optional Cython kernels.
- **M7** statistical-methods program (p-values, identifiability constraints, REML, `by=`, extra families) — each design-gated.
- **M8** answer drafts (~25 question issues), doc fixes, maintainer meta-decisions.

**Bottom line:** the numbers are in §1, the forensic lessons in §6, the next move in §9. The one lesson worth repeating: the review gate caught correctness defects in the fixes themselves — in both milestones.
