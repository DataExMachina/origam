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
0.12.0, baseline 1.0, at merge 2026-12-30 6cb0e03, on the ubuntu
runners (best of 3, `OPENBLAS_NUM_THREADS=1`): the ratios are
pyGAM's time (resp. peak memory) divided by origam's - above 1,
origam is faster (resp. leaner). Runner ratios compare merges
with each other.

### Execution performance

![speedup](benchmarks.svg)

| Operation | Model | Samples | pyGAM (s) | origam-NumPy (s) | origam-C (s) | pyGAM/C | pyGAM/NumPy | pyGAM (MB) | NumPy (MB) | C (MB) | saving vs C | saving vs NumPy |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Confidence_intervals | Linear | 10k | 0.077 | 0.019 | 0.006 | 13.45 | 4.009 | 30.077 | 16.873 | 6.209 | 4.844 | 1.783 |
| Fit | Linear | 10k | 0.3 | 0.045 | 0.033 | 9.11 | 6.591 | 99.808 | 10.052 | 7.382 | 13.52 | 9.929 |
| Gridsearch | Linear | 10k | 2.097 | 0.172 | 0.134 | 15.67 | 12.23 | 102.535 | 10.255 | 8.723 | 11.75 | 9.998 |
| Predict | Linear | 10k | 0.049 | 0.005 | 0.002 | 24.01 | 10.68 | 14.174 | 5.921 | 5.734 | 2.472 | 2.394 |
| Confidence_intervals | Linear | 100k | 1.017 | 0.17 | 0.046 | 22.13 | 5.969 | 298.277 | 19.744 | 9.06 | 32.92 | 15.11 |
| Fit | Linear | 100k | 3.847 | 0.215 | 0.084 | 45.9 | 17.88 | 988.017 | 49.027 | 49.03 | 20.15 | 20.15 |
| Gridsearch | Linear | 100k | 24.856 | 0.659 | 0.279 | 89.05 | 37.74 | 991.826 | 48.418 | 48.431 | 20.48 | 20.48 |
| Predict | Linear | 100k | 0.574 | 0.037 | 0.013 | 45.3 | 15.48 | 140.444 | 8.082 | 7.865 | 17.86 | 17.38 |
| Confidence_intervals | Logistic | 100k | 0.989 | 0.169 | 0.046 | 21.29 | 5.841 | 298.277 | 19.744 | 9.06 | 32.92 | 15.11 |
| Fit | Logistic | 100k | 8.691 | 0.684 | 0.232 | 37.39 | 12.7 | 988.019 | 54.03 | 54.035 | 18.28 | 18.29 |
| Gridsearch | Logistic | 100k | 35.842 | 2.382 | 0.769 | 46.63 | 15.05 | 991.822 | 54.941 | 52.445 | 18.91 | 18.05 |
| Predict | Logistic | 100k | 0.543 | 0.038 | 0.013 | 42.03 | 14.48 | 140.444 | 8.082 | 7.865 | 17.86 | 17.38 |
| Confidence_intervals | Poisson | 100k | 1.047 | 0.169 | 0.046 | 22.85 | 6.198 | 298.277 | 19.744 | 9.06 | 32.92 | 15.11 |
| Fit | Poisson | 100k | 13.076 | 0.947 | 0.272 | 48.12 | 13.81 | 989.219 | 52.096 | 52.1 | 18.99 | 18.99 |
| Gridsearch | Poisson | 100k | 36.847 | 2.417 | 0.728 | 50.62 | 15.24 | 994.618 | 56.14 | 51.554 | 19.29 | 17.72 |
| Predict | Poisson | 100k | 0.598 | 0.037 | 0.013 | 46.56 | 16.03 | 140.844 | 8.482 | 8.265 | 17.04 | 16.6 |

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
