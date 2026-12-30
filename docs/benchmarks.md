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
0.12.0, baseline 1.0, at merge 2026-12-30 d09ebfa, on the
ubuntu runners (best of 3, `OPENBLAS_NUM_THREADS=1`): every cell
is pyGAM divided by origam - a speed-up above 1× means origam is
faster, a memory saving above 1× means origam is leaner. Runner
ratios compare merges with each other.

| Operation | Model | Samples | origam-NumPy speed-up | origam-C speed-up | origam-NumPy memory saving | origam-C memory saving |
|---|---|---|---|---|---|---|
| Confidence intervals | Linear | 10k | 3.032× | 12.518× | 1.783× | 4.844× |
| Fit | Linear | 10k | 5.715× | 7.91× | 9.93× | 13.521× |
| Gridsearch | Linear | 10k | 11.191× | 14.168× | 9.998× | 11.754× |
| Predict | Linear | 10k | 10.785× | 20.813× | 2.394× | 2.472× |
| Confidence intervals | Linear | 100k | 6.303× | 27.209× | 15.108× | 32.924× |
| Fit | Linear | 100k | 15.259× | 40.041× | 20.152× | 20.151× |
| Gridsearch | Linear | 100k | 33.478× | 79.075× | 20.484× | 20.478× |
| Predict | Linear | 100k | 15.512× | 41.47× | 17.377× | 17.858× |
| Confidence intervals | Logistic | 100k | 6.365× | 24.731× | 15.107× | 32.923× |
| Fit | Logistic | 100k | 10.247× | 33.607× | 18.287× | 18.285× |
| Gridsearch | Logistic | 100k | 11.613× | 38.275× | 18.053× | 18.911× |
| Predict | Logistic | 100k | 15.583× | 37.851× | 17.377× | 17.858× |
| Confidence intervals | Poisson | 100k | 6.747× | 27.546× | 15.107× | 32.923× |
| Fit | Poisson | 100k | 10.987× | 42.198× | 18.988× | 18.987× |
| Gridsearch | Poisson | 100k | 12.323× | 44.072× | 17.716× | 19.293× |
| Predict | Poisson | 100k | 14.934× | 38.048× | 16.605× | 17.041× |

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
