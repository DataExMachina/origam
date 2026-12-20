# Changelog

All notable changes in this fork relative to upstream pyGAM 0.12.0.
Released as **1.0.0**: the codebase has been reworked end-to-end
(solver, statistics, API), verified by regression tests and oracle
fixtures.

## [Unreleased]

### Changed

- The README now documents the fork: the origam logo, installation from
  the repository (the package still installs and imports as `pygam`),
  the upstream pyGAM attribution and links, and the stale upstream-only
  content removed; the Sphinx docs use the new logo; two unreferenced
  images removed.
### Fixed

- **Fit statistics were offset-blind**: with `fit(..., offset=...)`,
  GCV/UBRE scored the offset-free linear predictor, and the pseudo-R²
  null model ignored the offset, crediting its explanatory power to
  the smooths. GCV/UBRE now use the
  offset-inclusive linear predictor, the null model is the
  intercept-only fit *with* the offset, `McFadden` is now the actual
  McFadden definition (`1 - full/null`; it previously reported
  `full/null`), and the offset is no longer silently cast to float32
  at the fit boundary.
- **`clone()` silently reverted the distribution parameter of the
  parametric GAMs**: `TGAM.df`, `TweedieGAM.power`,
  `QuantileGAM.quantile` and `NegativeBinomialGAM.alpha` were consumed
  into the distribution object at construction and excluded from
  `get_params`, so `sklearn.base.clone` — and `cross_val_score`, which
  clones per fold — rebuilt the model with the default. The parameter
  is now a live `get_params`/`set_params` view over the distribution:
  clone round-trips it (configured or tampered), the top-level
  `set_params(df=…)` spelling routes into the distribution with the
  same semantics as the nested `distribution__df=…` route, and
  existing archives keep loading.

## [1.0.0]

### Fixed

- **macOS/Accelerate crash in the statistics pass**: the blocked-QR
  accumulation triggered a layout-sensitive heap corruption under
  repeated fits (gridsearch); one QR per fit removes it
  deterministically. The test suite went from a hard crash at ~36% to
  fully green.
- **REML statistic** was a silently wrong number outside the Gaussian
  + identity-link case; it is now gated to `None` there (and the
  gate is exact — `NormalDist` only, by class).
- **By-terms rendered as flat zero on generated grids**:
  `generate_X_grid` / `partial_dependence` now set the by column to
  its unit-rendering value (1.0 for a numeric by, the sub-term's own
  level code for a factor-by sub-term) — `te(..., by=...)` and
  factor-by terms were blind on generated grids.
- gridsearch applied the exposure twice (#600).
- UBRE score bitwise-not drift (#592); overflow-safe LogitLink
  (#534, #367).
- `NormalDist.log_pdf` weights scaling (#457); InvGauss log_pdf
  parameter mapping (#536) and `sample` with `scale=None` (#505).
- Per-family response-domain validation for zero-valued responses
  (#597); read-only array inputs no longer mutated (#337).
- `get_params`/`set_params` contracts: no state mutation, no live
  dicts returned, nested parameters honored (#521, #522, #496, #580).
- Callback validation flags (#596, #573); EDoF display for
  overparameterized models (#545, #535, #303, #298).
- `LogisticGAM.sample` output shape (#257); `partial_dependence` with
  categorical label sets not containing 0 (#285, #301).
- `eval()` removed from parameter validation — replaced with explicit
  type/consistency checks (security hardening).
- Datasets included in built artifacts (#423).
- `terms='auto'` value comparison with non-interned strings (#290,
  regression-gated).

### Added

- **scikit-learn compatibility**: `clone()`, sklearn tags,
  `predict_proba` shape contract, `TransformedTargetRegressor`
  support, persistence round-trips (#482, #477, #478, #479, #481,
  #491).
- **scipy.sparse X support** end-to-end (fit, predict, gridsearch;
  #279).
- **Sparse normal-equations PIRLS core** with a solve ladder and
  equivalence gates against the legacy QR path — the fit's working
  set drops from O(n·m) dense to sparse for the supported patterns;
  the post-fit statistics run one QR on the (densified) weighted
  design, with the memory trade-off documented.
- **Statistical features** (each validated against the paper it
  implements, with mgcv used strictly as a black-box oracle):
  - per-term p-values on the estimable subspace, with a null
    calibration harness (#589, #553, #163);
  - sum-to-zero identifiability constraints by construction (#530);
  - automatic per-term smoothing via the generalized
    Fellner-Schall update (`fit_fs`, Wood & Fasiolo 2017) and the
    Wood 2011 REML criterion;
  - factor `by=` variables and by-term handling (#305, #289);
  - `lpmatrix(X)` for building design matrices outside the model;
  - prediction intervals alongside confidence intervals;
  - NegativeBinomial, Student-t, Tweedie (#314) and zero-inflated
    Poisson families;
  - random-effect terms (`f()` ≡ mgcv `bs='re'`);
  - a bam-style chunk-accumulated fit for n ≫ m (#304, #187);
  - quantile regression (`QuantileGAM`, asymmetric-Laplace IWLS);
  - term selection via the non-negative garrote
    (`select_terms`, Marra & Wood 2011);
  - `ti(...)` — the pure tensor-product interaction (mgcv's `ti`):
    the tensor of the marginal penalty range spaces with the
    main-effect directions excluded, so
    `s(x1) + s(x2) + ti(x1, x2)` identifies its components
    separately (#307);
  - the GLM offset on `fit`/`predict` (#351), value-sign constraints
    `positive_only`/`negative_only` (#368), partial-dependence
    `exposure`/`probability` options (#493, #323, #426).
- **Small API**: `sample(random_state=...)` for reproducible posterior
  draws with the global RNG state restored (#255); a filterable
  `UserWarning` for non-convergence instead of a bare print (#270);
  `summary(file=..., return_dict=...)` for table export and
  machine-readable statistics (#316, #315).
- **Docs & DX**: corrected references and formulas, new-tab source
  links in the built docs, a cleaned Quick Start notebook, an
  end-to-end example (`examples/basic_gam_regression.py`),
  `CONTRIBUTING.md` and `CODE_OF_CONDUCT.md` (#262, #212, #551,
  #552, #541, #240, #434), and a pinned dependency lockfile
  (`uv.lock`).

### Testing

- The suite stands at 446 passed / 1 skipped, split into a fast
  subset and memory-heavy files run individually; a golden-file
  harness pins solver behavior; statistical features carry
  property/oracle gates (null calibration, mgcv fixtures, review
  reproductions).
