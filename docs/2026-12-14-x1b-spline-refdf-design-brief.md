# X1b design brief — spline-term p-values (Wood 2013 reference df), #163

Date: 2026-12-14. Status: DRAFT, awaiting user approval.
Predecessor: X1 (factor/identifiability, merged: `3b18ef1`, `5d0d1b6`, `5092e42`).

## 1. Problem

X1 fixed the *confounded-term* half of #163 (factor terms; estimable-subspace
Wald; confirmed by the mgcv oracle at 1.1e-09 relative). The *spline-term*
half was deliberately deferred. It is now measured and it is material:

On identical weak-signal data (n=300, y = 0.35·sin(2πx) + N(0,1)),
pyGAM vs mgcv at matched effective dof:

| edof | pyGAM p (reported Wald) | mgcv p | own-fit RSS partial F |
|---|---|---|---|
| ~24 | **1.1e-16** | 0.0797 | 0.155 |
| 18.4 | **5.9e-05** | ~0.11 | 0.154 |
| ~4.8 | 0.148 | 0.155 | — |
| 2.28 | 0.158 | 0.040–0.086 | 0.043 |

- The reported p at low λ is the F-tail machine floor (1.11e-16 — the same
  "identical tiny" value users reported in #163) where *any* reasonable test
  of the same fit gives ~0.1–0.15. Catastrophic false positives in a regime
  `gridsearch` can select.
- At moderate edof (~5) pyGAM ≈ mgcv; at very low edof pyGAM is mildly
  conservative. The defect is λ-dependent — consistent with the sqrt(EPS)
  ridge polluting the covariance sub-block as the penalty weakens.
- pyGAM's spline Wald references df = algebraic rank of the covariance
  sub-block (= n_splines, e.g. 25) where the term's effective df is 2–24.

The current spline path (mean-centering + `pinv` with algebraic rank) is
median-calibrated at fixed moderate λ (median null p 0.484, rejection
0.02–0.04) but broken in the penalized-selection regime the library
actually ships.

## 2. Goal

Spline-term p-values that agree with mgcv at matched effective dof across
the λ range, without regressing the calibrated fixed-λ behavior or the X1
factor/linear fixes.

## 3. Oracle protocol (established this session)

- Same frozen data on both sides; pairing by **effective dof**, not λ
  (the two libraries' λ scales are incomparable).
- mgcv side: `gam(y ~ s(x, k=25), sp=FIXED)` over a fixed-sp grid
  (sp 1e-6 … 1e-1) → edf ≈ 24 … 5; record (edf, p-value).
- pyGAM side: `s(0, n_splines=25, lam=FIXED)` over a lam grid; pair each
  mgcv point with the pyGAM fit of nearest edof (|Δedof| ≤ 0.5 enforced).
- Acceptance: at every paired point, |p_pygam − p_mgcv| within a tolerance
  set by the measured basis-difference floor (basis mismatch, B-spline vs
  tp, is irreducible; the tolerance is calibrated on the *unfixed* defect
  being >> any plausible floor at high edof, e.g. 1e-16 vs 0.08).
- The weak-signal fixture (seed 2026, 0.35·sin) joins the committed
  fixture set via `generate_mgcv_oracle.R` (extended), regenerated in one
  R run.

## 4. Candidate fixes (chosen by Phase-A evidence, then oracle-arbitrated)

- **(b) Wood-2013 penalized construction** (paper-faithful): reference
  df r from the penalized covariance structure (ceil(EDoF) family), score
  over the penalized subspace. Two naive variants were already measured
  and rejected for the FACTOR case (X1 session log); for splines they
  must be re-measured against the matched-edof oracle before shipping.
- **(a) RSS partial-F statistic** for the spline branch, computed where
  the model matrix and y exist and stashed for `_compute_p_value`.
  Not Wood's test (mgcv's smooth test is Wald-flavored), so it must also
  clear the mgcv oracle to ship.
- Phase A (diagnosis, no R needed): inspect the covariance sub-block
  spectrum and score components at lam=1e-6 vs 1e4 to pin the explosion
  mechanism; the fix candidates are re-ranked by what the mechanism shows.

## 5. TDD order

1. RED-1 (in-tree, CI-runnable, no R): sanity floor — the reported spline
   p must not diverge from the fit's own RSS partial F by more than a
   measured band at two λ regimes (fails today: 1e-16 vs 0.155).
2. RED-2 (oracle): extend the R generator (weak-signal fixed-sp sweep,
   k=25), regenerate fixtures; matched-edof comparison test xfail vs mgcv.
3. GREEN: implement the mechanism-driven fix; flip RED-1 and RED-2 to
   passing; the existing calibration net (median null p) and the X1
   factor/linear tests must stay green.
4. Reviewer + slop (+ security on the changed surface) → merge `--no-ff`.

## 6. Risks & rollback

- The fix shifts spline p-values everywhere (summary() output changes) —
  bounded by the calibration net + oracle; single-commit revert.
- Basis mismatch caps achievable agreement — if the tolerance floor
  proves too loose to be meaningful, the track falls back to decision-
  level acceptance (same as the existing spline oracle test).
- λ-selection differences (gridsearch grid vs GCV) are controlled by
  fixed-λ/fixed-sp pairing, not by selection.

## 7. License discipline

Unchanged: mgcv is a black-box numerical oracle (public API only); no
mgcv source is read for the pyGAM implementation; Wood (2013) equations
from the paper.

## 8. Files to be touched (exhaustive)

- `pygam/tests/test_x1_pvalues.py` (RED-1, RED-2, updated oracle tests)
- `pygam/tests/data/generate_mgcv_oracle.R` (weak-signal sweep section)
- `pygam/tests/data/mgcv_oracle_fixture.json` + `weak_spline fixture CSVs`
  (regenerated, one R run)
- `pygam/pygam.py` (`_compute_p_value` spline branch; possibly
  `_legacy_stats`/`_estimate_model_statistics` if the fix needs stashed
  RSS quantities)
