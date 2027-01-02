# pyGAM2 — Milestone 3 Recap and Analysis

> Recorded 2026-12-11. Companion to [`2026-12-10-pygam2-program-plan.md`](./2026-12-10-pygam2-program-plan.md), [`benchmarks-baseline.md`](./benchmarks-baseline.md), [`gate-a-decision.md`](./gate-a-decision.md), and the [M1–M2 recap](./2026-12-11-milestones-1-2-recap.md).
> Scope: the `milestone-3` merge (`2d2b8d5`, 10 tasks) plus the `post-m3-fixes` follow-ups (`14a0cbd`). Session-local doc.

## 1. Headline — what M3 actually delivered

The milestone is titled "performance quick wins," but that label oversells the outcome. **M3 is more accurately described as `memory + correctness + API`. The speed story is largely deferred to M5** (the sparse normal-equations core).

This is not a criticism of the work — it is the honest reading of the measured results, and the benchmark/Gate-A docs already say so. It matters because downstream documentation, release notes, and user expectations should be framed around what actually landed:

| Dimension | What M3 delivered | Evidence |
|---|---|---|
| **Memory** | −13% to −35% peak on the reference workload; the m×n coefficient map and the duplicate confidence-interval (CI) densification are gone | `fit` 988→859 MB, CI 298→227 MB (−35% time) at n=1e5 (#575) |
| **Correctness / numerics** | SVD small-singular-value mask (rank-deficient stability, #25); Wood-exact per-penalty `lam_bounds`; a CRITICAL scipy-basis row-scramble found and fixed in review | golden-pinned at rtol 1e-10 (`test_perf_m3.py`) |
| **API / features** | `warm_start`, `n_jobs`, `n_iter`/`random_state`, `gamma`, `lam_bounds`; a benchmark harness (#99, #471) | `benchmarks/bench.py`, 51 new tests |
| **Speed** | **mostly deferred** — the one durable timing win is memory-driven CI (−35%); throughput targets not met | see §3 |

**Bottom line for release notes:** lead with memory and the new parameters; do **not** advertise M3 as a throughput release.

## 2. Speed targets — honest status

The program plan set explicit speed targets per task. Their measured status (quiet-machine medians from `benchmarks-baseline.md`; the `n_jobs` runs in §3 are measured separately):

| Task | Plan target | Achieved | Status | Why / where deferred |
|---|---|---|---|---|
| M3-01 #575 | ≥2× stats speedup, no n×m alloc | memory −129 MB; flop win invisible at this shape | **partial** | `fit` is QR/basis-bound at 8×20; the O(m²n)→O(m³) win grows with `m`, not visible on the reference model |
| M3-03 #90/#107 | GLM grid time ≤0.5× | **0.76×** | **not met** | per-candidate cost is the dense QR, identical across `lam` for Gaussian weights — sharing it is M5-W4 (λ-caching) |
| M3-04 #406/#124 | ≥1.8× on 2 cores | **0.74× (a 35% regression)** | **not met** | per-task serialization exceeds the parallel gain for cheap candidates — see §3 |
| M3-06 #408 | C basis path behind `_basis_impl` | delivered; basis kernel 2.8× with scipy C | **met** (kernel opt-in) | basis is ~20% of fit, so the default stays `deboor`; the 2.8× is Gate-A input, not a plan target |

The remaining fit cost is **dense-QR-shaped, not kernel-shaped** — which is exactly why Gate A declined compiled kernels (M6) and pointed the real speed work at the M5 sparse core. See `gate-a-decision.md`.

## 3. `gridsearch(n_jobs=...)` — usage guidance (seed for user-facing docs)

> This section is written to be lifted into the user documentation. The `gridsearch` docstring already carries the short warning (`pygam/pygam.py:2108`); this is the expanded "advice on usage" to build from.

### The short version

**Leave `n_jobs=1` (the default) unless each candidate fit is individually expensive.** Parallel dispatch is opt-in and can make gridsearch *slower*, not faster, on cheap workloads.

### Why it can be slower

Every parallel task pays a **serialization cost**: the model, `X`, `y`, and the shared model matrix are pickled/memmapped out to each worker, and the fitted candidate is shipped back. When a single candidate fit is cheap, that overhead dominates the gain.

Measured on the M3 reference workload (`LinearGAM`, 8 features × 20 splines, n=1e5, 7 `lam` candidates) on 2 cores, on a quiet machine — measured 2026-12-11; these runs are not in `benchmarks-baseline.md`:

| Setting | Median wall time | vs sequential |
|---|---:|---:|
| `n_jobs=1` (default) | 6.70 s | 1.00× |
| `n_jobs=2` | 9.05 s | **0.74× (≈35% slower)** |

This is a 2-core result; the crossover shifts with core count and workload — time your own machine before choosing.

### When `n_jobs > 1` pays off

Use it only when **per-candidate fit time dominates serialization**, i.e. when one of these holds:

- **Expensive candidates** — non-Gaussian GLMs (`LogisticGAM`, `PoissonGAM`, `GammaGAM`, …) where each fit runs many PIRLS iterations, or large `n` per fit.
- **Large grids** — many candidates to amortize worker startup across.
- **Costly bases** — large tensor terms / high `n_splines`, where each candidate's fit is heavy.

Keep `n_jobs=1` when:

- The model is **Gaussian** (`LinearGAM`) — PIRLS converges in effectively one step, so candidates are cheap.
- The grid is **small**, or `n` is small-to-medium.
- You are searching a **model-matrix-affecting** parameter with a tiny grid (the matrix is rebuilt per candidate anyway).

### How to decide for your own workload

1. Time one `gridsearch(..., n_jobs=1)` run.
2. Time `n_jobs=2`. If it is not clearly faster, stay at 1 — the crossover is workload-dependent and favors `n_jobs=1` for cheap candidates.
3. `n_jobs` requires the optional dependency: `pip install pygam[perf]` (joblib).

### Interaction notes (document these too)

- **`warm_start` does not chain across parallel candidates.** With `n_jobs>1` there is no execution order, so there is no running best to chain from: if the model is already fitted, all candidates seed from `self.coef_`; if not, they all start from the same initial state — either way no candidate benefits from another candidate's result. Sequential `gridsearch` *does* chain warm starts. The **selected `lam` is identical either way**; only the path differs.
- `n_jobs` is independent of `n_iter`/`random_state` (grid subsampling) and of `return_scores`.

## 4. Follow-ups to turn into real user documentation

- [ ] Fold §3 into the user guide's gridsearch page (a "Parallel & large grids" subsection) — not just the docstring.
- [ ] A one-paragraph "what changed in this release" that uses the §1 framing (memory + new params; speed deferred).
- [ ] Document the new parameters with examples: `warm_start`, `n_jobs`, `n_iter`/`random_state`, `gamma`, `lam_bounds` (cross-link `lam`).
- [ ] Note `_basis_impl="scipy"` as an **experimental** opt-in (2.8× basis, equivalence-pinned) with the caveat that `deboor` remains the default — and that flipping the default is a separate, upstream-discussed decision (per `gate-a-decision.md`).
- [ ] When M5 lands, update the speed framing: M3 set up the harness and memory floor; M5 is where throughput is expected to move.
