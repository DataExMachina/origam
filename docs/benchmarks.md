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
0.12.0, baseline 1.0, at merge 2026-12-30 ef2d014, on the
ubuntu runners (best of 3, `OPENBLAS_NUM_THREADS=1`): every cell
is pyGAM divided by origam - a speed-up above 1× means origam is
faster, a memory saving above 1× means origam is leaner. Runner
ratios compare merges with each other.

| Operation | Model | Samples | origam-NumPy speed-up | origam-C speed-up | origam-NumPy memory saving | origam-C memory saving |
|---|---|---|---|---|---|---|
| Confidence intervals | Linear | 10k | 2.883× | 10.901× | 1.783× | 4.844× |
| Fit | Linear | 10k | 5.325× | 7.357× | 9.929× | 13.52× |
| Gridsearch | Linear | 10k | 10.529× | 12.794× | 9.999× | 11.752× |
| Predict | Linear | 10k | 10.211× | 19.698× | 2.394× | 2.472× |
| Confidence intervals | Linear | 100k | 6.072× | 25.395× | 15.107× | 32.923× |
| Fit | Linear | 100k | 14.201× | 36.026× | 20.152× | 20.151× |
| Gridsearch | Linear | 100k | 32.217× | 73.054× | 20.485× | 20.478× |
| Predict | Linear | 100k | 15.864× | 40.061× | 17.377× | 17.858× |
| Confidence intervals | Logistic | 100k | 6.069× | 24.761× | 15.107× | 32.923× |
| Fit | Logistic | 100k | 9.812× | 32.26× | 18.287× | 18.285× |
| Gridsearch | Logistic | 100k | 11.305× | 37.986× | 18.052× | 18.911× |
| Predict | Logistic | 100k | 15.479× | 37.786× | 17.377× | 17.858× |
| Confidence intervals | Poisson | 100k | 6.037× | 25.627× | 15.107× | 32.923× |
| Fit | Poisson | 100k | 10.341× | 39.446× | 18.988× | 18.987× |
| Gridsearch | Poisson | 100k | 11.902× | 43.743× | 17.717× | 19.294× |
| Predict | Poisson | 100k | 15.741× | 40.082× | 16.605× | 17.041× |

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
