# X3 design brief — REML score and automatic per-penalty lambda (#70, #192)

Date: 2026-12-15. Status: DRAFT, awaiting user approval.
Predecessors: X1/X1b (p-values), X2 (sum-to-zero constraints).

## 1. Problem

pyGAM selects smoothing via `gridsearch` over user-supplied grids,
scored with GCV (unknown scale) or UBRE (known scale) - Wood 2006
pg 177-182 - with the gamma-inflation factor. Three gaps:

1. **GCV/UBRE under-smooth** in the small-sample / high-edof regime
   (#70): the REML criterion (Wood 2011) treats the smooth's
   unpenalized directions as fixed effects and is markedly less prone
   to under-smoothing.
2. **Grid search is O(grid x fits)** and only supports shared /
   positional lambda grids: no per-penalty optimization (#192).
3. No outer-loop lambda iteration: Wood (2008) "fast stable direct
   fitting" performs lambda selection as an add-on loop around PIRLS,
   re-using one model-matrix build.

## 2. Proposal (two increments, one track)

### X3a - the REML score (Wood 2011, #70)

- New statistic `statistics_["REML"]`, computed from one
  eigendecomposition of the weighted information matrix
  `A = N + sum_i lam_i S_i` (m x m symmetric eigh - the same cost
  class as the existing stats SVD):
  - the null-space split: for each term penalty `S_i`, its
    unpenalized directions (eigenvalues ~ 0) are excluded from the
    penalty log-determinant and counted as fixed-effect dof; the
    X2/X1b machinery already derives per-term null bases.
  - `REML = D(beta) + beta' (sum lam_i S_i) beta
    + log| A |_+ - log| (sum lam_i S_i)_+ |_+`
    with pseudo-determinants over the non-null subspaces; D the phi=1
    deviance data part. Verified against the exact Gaussian Harville
    marginal (implemented 2026-12-15, commit 4ac72e2; this corrects the
    earlier inverted sign sketch).
- New gridsearch objective: `objective="REML"`.

### X3b - Fellner-Schall outer loop (Wood & Fasiolo 2017, #192)

- New per-penalty lambda update: after each PIRLS fit, every penalty's
  lambda updates in closed form from the fit statistics (the term's
  edof, the penalty eigen-traces, the scale) - the Fellner-Schall
  criterion; iterated to convergence (the outer loop).
- New API: `fit_outer(...)`-style method (naming finalized in the
  plan) that wraps PIRLS + the FS updates; per-penalty lam vectors
  become first-class (each term carries its own optimized lam).
- Gridsearch stays for user-controlled grids; the FS loop is the
  automatic alternative.

## 3. Oracle strategy

The mgcv pipeline (black box): `gam(..., method="REML")` /
`method="GCV.Cp"` on the X2 weak-spline fixture + a new multi-penalty
fixture (two smoothers with distinct true roughness): compare selected
lambdas (up to scale), edof, and the REML score ordering. The R script
gains a REML section; fixtures regenerated in one run.

## 4. TDD order

1. RED-1: `objective="REML"` - the score exists, is finite, and ranks
   a known over-smoothed fit worse than its correctly-smoothed twin
   (in-tree, no R).
2. RED-2: REML under-smoothing property - on the weak-spline fixture
   at matched data, the REML-selected edof <= the GCV-selected edof
   (Wood 2011's documented behavior), both finite and convergent.
3. RED-3 (oracle): REML-selected edof matches mgcv's
   `method="REML"` edf within the measured basis-difference floor.
4. RED-4: the FS loop - per-penalty lambdas converge (the update
   deltas shrink geometrically) and the resulting edof matches mgcv's
   REML edf within the floor.
5. GREEN: the implementations; all X1/X1b/X2 gates stay green.

## 5. Risks & rollback

- The null-space split must be exact or the score is silently wrong:
  the split is validated against the mgcv REML ordering + the
  known-closed-form unpenalized case (a pure intercept model has a
  closed-form REML score).
- FS divergence for degenerate penalties: iteration cap + fallback to
  the current gridsearch (fail-safe, documented).
- Per-penalty lam changes serialization/statistics layouts: golden
  regeneration; single-commit revert.

## 6. License discipline

Wood (2008, 2010, 2011) and Wood & Fasiolo (2017) as the spec; mgcv
strictly a black-box numerical oracle; no mgcv source read.

## 7. Files to be touched (exhaustive)

- `pygam/pygam.py` (the REML statistic; the gridsearch objective
  plumbing; the FS outer-loop method; the per-penalty lam plumbing)
- `pygam/terms.py` (per-term penalty eigen-helpers for the null-space
  split, if not derivable from the existing _P)
- `pygam/tests/test_x3_reml.py` (new RED gates)
- `pygam/tests/data/generate_mgcv_oracle.R` + fixtures (the REML
  section)
- `pygam/tests/golden/` (regeneration if the statistics layout changes)
