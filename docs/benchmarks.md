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
0.12.0, baseline 1.0, at merge 2026-12-29 c775ad1, on the ubuntu
runners (best of 3, `OPENBLAS_NUM_THREADS=1`): the ratios are
pyGAM's time (resp. peak memory) divided by origam's - above 1,
origam is faster (resp. leaner). Runner ratios compare merges
with each other.

### Execution performance

![speedup](benchmarks.svg)

| Operation | Model | Samples | pyGAM (s) | origam-NumPy (s) | origam-C (s) | pyGAM/C | pyGAM/NumPy | pyGAM (MB) | NumPy (MB) | C (MB) | saving vs C | saving vs NumPy |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| fit | Linear | 10k | 0.266 | 0.051 | 0.037 | 7.226 | 5.193 | 99.808 | 10.051 | 7.381 | 13.52 | 9.93 |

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
