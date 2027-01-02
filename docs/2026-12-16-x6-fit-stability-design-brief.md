# X6 design brief — fit-stability diagnostic (#448)

Date: 2026-12-16. Status: DRAFT, awaiting user approval.

## 1. Problem

#448 asks for a simple way to assess how sensitive a fitted smooth or
prediction is to small data changes (e.g. dropping the most recent
observation in a rolling/time-series setting). The issue thread itself
converges on documentation over API: the reporter proposes a cookbook-
style entry and offers to write it, a commenter notes the workflow is
already expressible with the existing `fit`/`predict` API, and the
reporter states a helper "may be pushing beyond the current scope of
pygam". No maintainer feedback exists in the thread.

## 2. Proposal (scope decision: documentation, not API)

- **A cookbook entry** (`docs/cookbook-fit-stability.md`) teaching the
  leave-one-out sensitivity workflow with the existing public API:
  full fit; refit on a `deepcopy` with one observation removed
  (holding the smoothing parameters fixed); the relative prediction
  sensitivity `||g(X) - g(X_{-1})|| / (||g(X)|| + eps)` from the
  issue; per-coefficient sensitivity for inspecting which smooth
  moved; a rolling/time-series framing (drop the last point); and the
  interpretation caveats - this is a local-stability diagnostic, NOT
  an uncertainty or variance estimate, and single-index LOO is not a
  general influence analysis.
- **A rot-guard test** (`pygam/tests/test_cookbook_fit_stability.py`)
  that executes the recipe's code path end-to-end, so the documented
  API calls cannot silently drift.
- **No new public API**: a helper would add clone/refit state-mutation
  semantics for a recipe the API already expresses in a few lines
  (YAGNI; matches the issue's consensus). If demand materializes, a
  pure-function diagnostic can be a follow-up track.

Why this satisfies the M7 gate: the deliverable is user-facing
documentation with an executable verification artifact; there is no
production code, so no RED gate applies - the rot-guard test is the
verification instrument.

## 3. Oracle strategy

None (no numerical claim against mgcv; the recipe's correctness is the
contract identity `predict_mu == lpmatrix @ coef_` style - already
gated by X5 - plus the rot-guard run).

## 4. Verification order

1. The cookbook entry, with every code block executable against the
   current API.
2. The rot-guard test: full fit; deepcopy LOO refit; sensitivity
   computation; asserts the documented calls exist and the sensitivity
   is a finite float in [0, inf).
3. doc-reviewer on the cookbook (audience: pyGAM users assessing fit
   stability; clarity, correctness of the caveats).
4. Full suite stays green.

## 5. Risks & rollback

- Docs-only + one test: no runtime surface, single-commit revert.
- The main risk is drift between the cookbook and the API - covered by
  the rot-guard test.

## 6. License discipline

Not applicable (no mgcv comparison; the metric is from the issue).

## 7. Files to be touched (exhaustive)

- `docs/cookbook-fit-stability.md` (new)
- `pygam/tests/test_cookbook_fit_stability.py` (new)
