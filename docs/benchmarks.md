# Benchmarks

origam's performance is tracked continuously: every merge to `main`
runs the benchmark harness against `pygam==0.12.0` on the ubuntu
runners and appends one row per scenario and operation to
[benchmarks.csv](benchmarks.csv). This page is generated from that
data - the charts and the tables below are bot-owned output, not
hand-maintained numbers.

## Methodology

- **Workloads**: 4 scenarios - linear, logistic and Poisson fits at
  n=100k plus a linear fit at n=10k - with 8 features and 20 splines
  per feature; 4 operations per scenario (`fit`, `gridsearch`,
  `predict`, `confidence_intervals`).
- **Timing**: best of 3 wall-clock repeats per operation.
- **Memory**: `tracemalloc` peak allocated memory on one pass.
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
0.12.0, baseline 1.0, at merge 2026-12-30 d6758c6, on the ubuntu
runners (best of 3, `OPENBLAS_NUM_THREADS=1`): the ratios are
pyGAM's time (resp. peak memory) divided by origam's - above 1,
origam is faster (resp. leaner). Runner ratios compare merges
with each other.

### Execution performance

![speedup](benchmarks.svg)

| Operation | Model | Samples | pyGAM (s) | origam-NumPy (s) | origam-C (s) | pyGAM/C | pyGAM/NumPy | pyGAM (MB) | NumPy (MB) | C (MB) | saving vs C | saving vs NumPy |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Confidence_intervals | Linear | 10k | 0.068 | 0.023 | 0.006 | 11.85 | 2.949 | 30.077 | 16.873 | 6.209 | 4.844 | 1.783 |
| Fit | Linear | 10k | 0.279 | 0.054 | 0.037 | 7.594 | 5.158 | 99.809 | 10.053 | 7.382 | 13.52 | 9.928 |
| Gridsearch | Linear | 10k | 1.946 | 0.198 | 0.149 | 13.08 | 9.83 | 102.537 | 10.255 | 8.724 | 11.75 | 9.998 |
| Predict | Linear | 10k | 0.041 | 0.004 | 0.002 | 19.8 | 9.788 | 14.174 | 5.921 | 5.734 | 2.472 | 2.394 |
| Confidence_intervals | Linear | 100k | 1.129 | 0.195 | 0.044 | 25.65 | 5.778 | 298.277 | 19.744 | 9.06 | 32.92 | 15.11 |
| Fit | Linear | 100k | 3.427 | 0.234 | 0.089 | 38.51 | 14.62 | 988.018 | 49.027 | 49.031 | 20.15 | 20.15 |
| Gridsearch | Linear | 100k | 22.331 | 0.69 | 0.296 | 75.47 | 32.35 | 991.824 | 48.418 | 48.433 | 20.48 | 20.48 |
| Predict | Linear | 100k | 0.494 | 0.032 | 0.012 | 41.16 | 15.25 | 140.444 | 8.082 | 7.865 | 17.86 | 17.38 |
| Confidence_intervals | Logistic | 100k | 1.136 | 0.179 | 0.045 | 25.25 | 6.329 | 298.277 | 19.744 | 9.06 | 32.92 | 15.11 |
| Fit | Logistic | 100k | 8.211 | 0.818 | 0.247 | 33.24 | 10.03 | 988.018 | 54.03 | 54.035 | 18.28 | 18.29 |
| Gridsearch | Logistic | 100k | 33.1 | 2.862 | 0.856 | 38.69 | 11.56 | 991.821 | 54.942 | 52.443 | 18.91 | 18.05 |
| Predict | Logistic | 100k | 0.491 | 0.031 | 0.013 | 38.85 | 15.66 | 140.444 | 8.082 | 7.865 | 17.86 | 17.38 |
| Confidence_intervals | Poisson | 100k | 1.125 | 0.179 | 0.044 | 25.47 | 6.279 | 298.277 | 19.744 | 9.06 | 32.92 | 15.11 |
| Fit | Poisson | 100k | 12.292 | 1.188 | 0.302 | 40.69 | 10.34 | 989.219 | 52.095 | 52.1 | 18.99 | 18.99 |
| Gridsearch | Poisson | 100k | 33.964 | 2.903 | 0.787 | 43.14 | 11.7 | 994.62 | 56.139 | 51.551 | 19.29 | 17.72 |
| Predict | Poisson | 100k | 0.483 | 0.031 | 0.012 | 38.79 | 15.56 | 140.844 | 8.482 | 8.265 | 17.04 | 16.6 |

### Peak memory

![memory](benchmarks-memory.svg)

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
