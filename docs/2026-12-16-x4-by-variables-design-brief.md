# X4 design brief — `by=` variables (mgcv parity)

Date: 2026-12-16. Status: DRAFT, awaiting user approval.
Predecessors: X2 (sum-to-zero constraints), X3 (REML / fit_fs).

## 1. Problem

mgcv's `by=` mechanism has no pyGAM equivalent for factors
(#305, #289, #238): `gam(y ~ fac + s(x2, by=fac) + s(x0))` fits one
smooth per factor level, each with its own smoothing parameter and
identifiability treatment.

Current pyGAM state (verified `terms.py`):

- **Numeric by works**: `s(2, by=0)` multiplies the basis rows by
  `X[:, 0]` (`terms.py:1156-1157`), validated (`terms.py:1079-1082`),
  and is correctly excluded from the X2 sum-to-zero transform
  (`_sum_to_zero_eligible`, `terms.py:1040-1053`) - a by-modulated
  constant direction is a genuine function, matching mgcv's numeric-by
  semantics.
- **Factor by is unsupported**: a factor by-column is silently treated
  as a numeric multiplier - fitting one smooth scaled by the level
  codes instead of one smooth per level.
- **#305 silent no-op**: `by=` is accepted wherever the docstring
  mentions it but has no effect on term types that ignore it; silent
  acceptance is the failure mode, not just the missing feature.

The maintainer's suggested workaround (`te(s(x), f(fac))`, #238) has
different semantics: a tensor interaction shares smoothness structure
and interaction penalties, not per-level smooths with per-level
smoothing parameters.

## 2. Proposal

### X4a - factor-by terms (the core ask)

- **Explicit, typed by-variable**: `s(feature, by=col, by_dtype=...)`
  with `"numeric"` (today's behavior, default) and `"factor"`. No
  level-count heuristics: pyGAM columns are untyped floats, and the
  #305 lesson is that silent inference is the bug. A factor by-column
  must contain non-negative integer codes; levels are discovered at
  fit time from the training rows (0..L-1, dense).
- **Fit-time term expansion**: a factor-by spline term expands into L
  sub-terms, one per level. Each sub-term is the spline basis on
  `feature` with rows multiplied by the level indicator - exactly the
  existing numeric-by multiply with an indicator column - so the
  model matrix, penalties (block-diagonal, one per level), edof, cov,
  p-values, REML statistic, and `fit_fs` all see ordinary terms.
- **Per-level identifiability by construction (X2 mechanism)**: each
  level's smooth gets the sum-to-zero constraint over its own active
  rows, `c_l = B_l' 1` with `B_l` the level's basis rows. X2's
  `_build_sum_to_zero_Z` (`terms.py:1107-1131`) already derives the
  constraint direction from training-row column sums; per level it is
  the same construction on the level's row subset, giving one
  pivot-absorption Z per level (sparse, OOM-safe form). The intercept
  absorbs each level's mean, matching mgcv's factor-by
  identifiability.
- **Per-level smoothing parameters**: each level sub-term carries its
  own `lam` (broadcast from the term's `lam`); per-level λ is
  selectable by gridsearch / `fit_fs` like any term.
- **Persistence**: levels and per-level Zs ride the X2 compiled-state
  channel (`_collect_sum_to_zero` / `_restore_sum_to_zero` pattern),
  so `load()` reproduces the expansion without the training data.
- **#305 no-op audit**: any term type that accepts `by=` but ignores
  it (e.g. linear/categorical terms if applicable) must raise at
  validation time instead of silently dropping it.

### X4b - optional follow-ups (out of this track unless asked)

- `id=`-style shared smoothing parameters across levels (mgcv's
  grouped smooths).
- Factor-by for `te()` tensor terms.

## 3. Oracle strategy

The mgcv pipeline (black box, license discipline unchanged): add a
fixture to `generate_mgcv_oracle.R` fitting
`gam(y ~ fac + s(x2, by=fac), method="REML")` on a two-level factor
with level-dependent smooth truths; record per-level edf and the
selected sp. pyGAM-side behavioral comparison: per-level edf bands and
the level ranking (the wiggly level gets the larger edof), same style
as the X3 oracle. Basis differences (B-spline vs tp) keep the
comparison behavioral, not numerical.

## 4. TDD order

1. RED-1: `by_dtype="factor"` expansion - the model matrix has
   L x n_splines columns in level blocks, each block's rows zero
   outside its level; a level's smooth is identifiable (each level
   block sums to zero over its active rows).
2. RED-2: penalties - block-diagonal, one block per level, each
   block's null space matches the unconstrained spline's; per-level
   lam independence.
3. RED-3 (oracle): per-level edof vs mgcv's `s(x2, by=fac)` edf
   within the behavioral band, and the level ranking.
4. RED-4: persistence round-trip - save/load reproduces the expansion
   and predictions bit-for-bit on the training data.
5. RED-5: #305 audit - by= on an unsupported term type raises.
6. GREEN: implementation; all X1/X1b/X2/X3 gates stay green.

## 5. Risks & rollback

- The expansion multiplies the term count: `summary`, `coef_` layout,
  and serialization all shift. Golden regeneration if layouts change;
  single-commit revert.
- Per-level Zs are data-dependent (row subsets): the persistence
  channel must carry them or `load()` silently mis-constrains - RED-4
  gates exactly this.
- Level discovery from float codes is a contract (integer codes,
  dense 0..L-1): validation must fail loudly on fractional/negative/
  sparse codes rather than inventing levels.
- Interaction with `fit_fs`: expanded terms are ordinary terms, so
  per-level lambdas update independently - desired, but the FS
  dynamics on many near-empty levels (a level with very few rows) can
  push lam to the caps; the existing clip bounds handle it.

## 6. License discipline

Wood (2006) by-variable sections (gam.models) and mgcv behavior as
spec; mgcv strictly a black-box oracle; no mgcv source read.

## 7. Files to be touched (exhaustive)

- `pygam/terms.py` (by_dtype validation, level discovery, fit-time
  expansion, per-level Z construction)
- `pygam/pygam.py` (persistence channel for levels + per-level Zs;
  summary labels if needed)
- `pygam/tests/test_x4_by.py` (new RED gates)
- `pygam/tests/data/generate_mgcv_oracle.R` + the JSON/CSV fixtures
  (the factor-by oracle section)
- `pygam/tests/golden/` (regeneration only if statistics layouts
  change)
