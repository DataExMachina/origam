# Benchmarks

origam's performance is tracked continuously: every **code** merge to
`main` runs the benchmark harness against `pygam==0.12.0` on the ubuntu
runners and appends one row per scenario and operation to
[benchmarks.csv](benchmarks.csv); the updated data is published through
an automated pull request. Docs-only merges (README, CHANGELOG, these
pages) change no code and are not measured. This page is generated from
that data - the tables below are bot-owned output, not hand-maintained
numbers.

## Methodology

- **Workloads**: 4 scenarios - linear, logistic and Poisson fits at
  n=100k plus a linear fit at n=10k - with 8 features and 20 splines
  per feature; 4 operations per scenario (`fit`, `gridsearch`,
  `predict`, `confidence_intervals`).
- **Timing**: best of 3 wall-clock repeats per operation.
- **Memory**: Python/NumPy **tracked peak allocated memory** (the
  `tracemalloc` metric), not total process RSS. This captures every
  Python and NumPy allocation; the C kernels allocate nothing
  themselves (all their scratch and output buffers belong to the
  caller, per the design contract in `origam/_kernels.c`), so the
  metric is directly comparable between the C and NumPy sides.
- **Environment**: the ubuntu runners, `OPENBLAS_NUM_THREADS=1`, one
  interpreter per side (the kernels are chosen at import time, so the
  NumPy-twin pass runs in a fresh interpreter with the native
  extension disabled).
- **Ratios**: the speedup = pyGAM's time divided by origam's; the
  memory saving = pyGAM's peak memory divided by origam's. Above 1,
  origam is faster (resp. leaner). Both kernel sets are measured:
  origam-C (the Linux binary wheels) and origam-NumPy (the pure-NumPy
  twins).
- **Comparability**: runner ratios compare merges with each other -
  the same machines and environment - not absolute numbers on other
  hardware.

<!-- benchmarks:start -->
origam-C and origam-NumPy measured against pyGAM
0.12.0, baseline 1.0, at merge 2026-12-30 8414f3f, on the
ubuntu runners (best of 3, `OPENBLAS_NUM_THREADS=1`): every cell
is pyGAM divided by origam - a speed-up above 1× means origam is
faster, a memory saving above 1× means origam is leaner. Runner
ratios compare merges with each other.

| Operation | Model | Samples | origam-NumPy speed-up | origam-C speed-up | origam-NumPy memory saving | origam-C memory saving |
|---|---|---|---|---|---|---|
| Confidence intervals | Linear | 10k | 4.032× | 12.91× | 1.783× | 4.844× |
| Fit | Linear | 10k | 6.239× | 8.111× | 9.928× | 13.522× |
| Gridsearch | Linear | 10k | 10.528× | 13.525× | 9.998× | 11.756× |
| Predict | Linear | 10k | 10.415× | 22.52× | 2.394× | 2.472× |
| Confidence intervals | Linear | 100k | 5.573× | 20.142× | 15.108× | 32.924× |
| Fit | Linear | 100k | 16.212× | 40.506× | 20.152× | 20.151× |
| Gridsearch | Linear | 100k | 33.897× | 83.559× | 20.484× | 20.479× |
| Predict | Linear | 100k | 15.745× | 49.116× | 17.377× | 17.858× |
| Confidence intervals | Logistic | 100k | 5.292× | 18.611× | 15.107× | 32.924× |
| Fit | Logistic | 100k | 11.928× | 35.812× | 18.286× | 18.285× |
| Gridsearch | Logistic | 100k | 14.339× | 42.669× | 18.052× | 18.912× |
| Predict | Logistic | 100k | 15.31× | 46.24× | 17.378× | 17.858× |
| Confidence intervals | Poisson | 100k | 5.08× | 18.262× | 15.107× | 32.924× |
| Fit | Poisson | 100k | 12.698× | 45.012× | 18.989× | 18.987× |
| Gridsearch | Poisson | 100k | 14.153× | 49.386× | 17.717× | 19.293× |
| Predict | Poisson | 100k | 13.409× | 44.322× | 16.605× | 17.041× |

History: `benchmarks.csv`, one row per scenario x op per
merge.
<!-- benchmarks:end -->

## Versions

- **origam 1.0.0** - the C kernels for the origam-C side, the pure
  NumPy twins for the origam-NumPy side (both measured per merge).
- **pyGAM 0.12.0** - installed from the lockfile's benchmarks group;
  the version is read from the imported package and written into the
  block above, so the report cannot drift from the environment.

## Reproducing

The harness: `benchmarks/bench.py` (origam) and
`benchmarks/bench_pygam.py` (the pyGAM mirror). The full pipeline:
`benchmarks/compare_pygam.py`, invoked by
[.github/workflows/benchmarks.yml](https://github.com/DataExMachina/origam/blob/main/.github/workflows/benchmarks.yml)
at every merge to `main`.
