# X13 design brief — bam: the chunk-accumulated fit (#304, #187)

Date: 2026-12-17. Status: DRAFT, awaiting user approval.

## 1. Problem

#304 asks for mgcv's `bam()` — GAMs on very large data sets; #187 is
the concrete failure (a 1M-row fit MemoryErrors in the old n x m QR).
The thread carries no design; upstream, the maintainer says a bam PR
is "almost ready" (Nov 2025) — our fork ships independently and the
user reconciles upstream at their discretion.

## 2. The recon finding that shapes this track

This fork's PIRLS already solves via **m x m normal equations** (the
M5 sparse core, `pygam.py:1479-1486`: `N = mm^T diag(w^2) mm`,
`rhs = mm^T (w^2 z)`), and M3 already removed the n x m coefficient
map. The remaining O(n x m) costs: the model matrix is materialized
once at full n (plus a per-iteration masked copy and n-scaled sparse
products). Wood, Goude & Shaw (2015, JRSS-C 64:139-155) remove exactly
this: evaluate the basis **per chunk**, accumulate the cross-products
N, rhs and the objective pieces, and do one m x m solve per PIRLS
iteration - memory O(m^2 + chunk*m) regardless of n, at the cost of
re-evaluating the basis each iteration (bam's known trade; the
discrete-basis and nthreads accelerations are out of scope here).

## 3. Proposal

- **`GAM.fit(..., chunk_size=None)`** (and the same kwarg on
  `PoissonGAM.fit`, whose override otherwise swallows it): `None`
  keeps the current path byte-for-byte; an integer selects the
  chunk-accumulated PIRLS:
  - per chunk: build the basis rows, compute lp/mu/W/pseudo-data,
    apply the zero/nan-weight mask to the chunk, accumulate
    `N += B^T W^2 B`, `rhs += B^T (w^2 z)`, and the deviance/scale
    pieces;
  - one m x m penalized solve per iteration (the same
    `solve_normal_equations` rung and legacy fallback semantics);
  - the edof/statistics from the final accumulated state.
  The accumulation is family-agnostic (every pyGAM family has
  diagonal PIRLS weights), so the implementation is one path, gated
  on Gaussian and Poisson.
- **Gates**:
  - RED-1 (equivalence, Gaussian): chunked vs direct coefficients,
    scale and edof agree within solver tolerance (the same normal
    equations, different summation order);
  - RED-2 (equivalence, non-Gaussian): the same for PoissonGAM;
  - RED-3 (the memory oracle, the M3 pattern): a tracemalloc peak
    bound for the chunked fit that is independent of n at a size
    where the direct path is n-scaled;
  - RED-4 (chunk semantics): chunk_size >= n behaves like one chunk;
    non-divisible and tiny (chunk=1 on a small n) chunk sizes agree
    with the direct path;
  - RED-5 (plumbing): the chunked fit round-trips save/load and
    predictions; the `_modelmat` fast path is simply unused when
    chunking (documented).
- **Out of scope** (documented follow-ups): the discrete-basis
  evaluation trick, multi-threading, out-of-core/streaming input,
  TGAM/family subclasses beyond the two gated ones (the kwarg passes
  through where the signature allows).

## 4. Alternatives considered and rejected

- **Waiting for / porting the upstream bam PR**: the maintainer has
  one nearly ready; porting another implementation's unmerged design
  into this fork would double the surface and complicate the eventual
  reconciliation. We ship the memory-correct core; the user compares.
- **The discrete-basis trick first**: an eval-time optimization; the
  memory bound (what #187 reports) is the cross-product accumulation.
- **Out-of-core/dask parallelism**: a different program (M3-scale
  infrastructure), not the bam algorithm.

## 5. Risks & rollback

- **Numerical drift**: chunk-accumulated sums reorder floating-point
  additions - the equivalence gates use solver-scale tolerances
  (rtol ~1e-6), calibrated at GREEN with diagnosis-first.
- **The mask semantics**: zero/nan weights drop rows; in the chunked
  path the masked rows contribute nothing to N/rhs (w=0), so the
  accumulated system equals the masked one - gated in RED-4.
- **Performance honesty**: the chunked path trades time (basis
  re-evaluation per iteration) for memory; the gates assert memory
  and equivalence, never timings.
- Single-commit revert; the default path is untouched (None).

## 6. Source discipline

Wood, Goude & Shaw (2015) as the algorithm spec (the accumulated IRLS
sections only; the discrete-basis section is out of scope); mgcv
strictly a black-box oracle; no mgcv source read; no new dependency.

## 7. Files to be touched (exhaustive)

- `pygam/pygam.py` (the accumulated PIRLS path; the `chunk_size`
  kwarg on `GAM.fit` and `PoissonGAM.fit`)
- `pygam/tests/test_x13_bam.py` (new gates)
