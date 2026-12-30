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
0.12.0, baseline 1.0, at merge 2026-12-30 80f593f, on the
ubuntu runners (best of 3, `OPENBLAS_NUM_THREADS=1`): every cell
is pyGAM divided by origam - a speed-up above 1× means origam is
faster, a memory saving above 1× means origam is leaner. Runner
ratios compare merges with each other.

| Operation | Model | Samples | origam-NumPy speed-up | origam-C speed-up | origam-NumPy memory saving | origam-C memory saving |
|---|---|---|---|---|---|---|
| Confidence intervals | Linear | 10k | 3.063× | 12.976× | 1.783× | 4.849× |
| Fit | Linear | 10k | 5.657× | 8.142× | 9.932× | 13.527× |
| Gridsearch | Linear | 10k | 10.808× | 13.856× | 10.001× | 11.761× |
| Predict | Linear | 10k | 12.99× | 32.446× | 2.396× | 2.475× |
| Confidence intervals | Linear | 100k | 6.242× | 25.813× | 15.112× | 32.948× |
| Fit | Linear | 100k | 14.439× | 38.323× | 20.155× | 20.154× |
| Gridsearch | Linear | 100k | 31.862× | 74.895× | 20.488× | 20.482× |
| Predict | Linear | 100k | 16.309× | 43.474× | 17.39× | 17.872× |
| Confidence intervals | Logistic | 100k | 6.159× | 24.808× | 15.112× | 32.948× |
| Fit | Logistic | 100k | 9.179× | 30.391× | 18.289× | 18.288× |
| Gridsearch | Logistic | 100k | 10.868× | 36.625× | 18.054× | 18.913× |
| Predict | Logistic | 100k | 15.878× | 40.056× | 17.39× | 17.872× |
| Confidence intervals | Poisson | 100k | 6.204× | 25.67× | 15.112× | 32.948× |
| Fit | Poisson | 100k | 9.942× | 37.953× | 18.991× | 18.99× |
| Gridsearch | Poisson | 100k | 11.274× | 41.578× | 17.718× | 19.295× |
| Predict | Poisson | 100k | 15.826× | 41.063× | 16.617× | 17.055× |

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
