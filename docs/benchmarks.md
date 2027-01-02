# Benchmarks

origam is timed against `pygam==0.12.0`: the same data, the same operations
and the same machine for both. A maintainer starts the measurement, before a
release or after a change of speed; it runs on GitHub's ubuntu runners and is
published through a pull request. The results below are generated from it, not
written by hand. The raw times are in [benchmarks.csv](benchmarks.csv).

## Results

<!-- benchmarks:start -->
origam-C and origam-NumPy measured against pyGAM
0.12.0, baseline 1.0, at merge 2026-12-30 01f1ec5, on the
ubuntu runners (best of 3, `OPENBLAS_NUM_THREADS=1`): every cell
is pyGAM divided by origam - a speed-up above 1× means origam is
faster, a memory saving above 1× means origam is leaner. Runner
ratios compare merges with each other.

| Operation | Model | Samples | origam-NumPy speed-up | origam-C speed-up | origam-NumPy memory saving | origam-C memory saving |
|---|---|---|---|---|---|---|
| Confidence intervals | Linear | 10k | 3.075× | 9.57× | 1.783× | 4.844× |
| Fit | Linear | 10k | 5.075× | 7.077× | 9.932× | 13.525× |
| Gridsearch | Linear | 10k | 9.149× | 11.42× | 10× | 11.761× |
| Predict | Linear | 10k | 10.454× | 16.119× | 2.394× | 2.472× |
| Confidence intervals | Linear | 100k | 8.422× | 28.628× | 15.107× | 32.924× |
| Fit | Linear | 100k | 14.955× | 35.268× | 20.155× | 20.154× |
| Gridsearch | Linear | 100k | 32.18× | 66.695× | 20.487× | 20.482× |
| Predict | Linear | 100k | 17.9× | 38.128× | 17.377× | 17.858× |
| Confidence intervals | Logistic | 100k | 8.307× | 29.083× | 15.107× | 32.923× |
| Fit | Logistic | 100k | 9.967× | 31.221× | 18.289× | 18.287× |
| Gridsearch | Logistic | 100k | 11.813× | 38.768× | 18.053× | 18.913× |
| Predict | Logistic | 100k | 16.589× | 36.853× | 17.377× | 17.858× |
| Confidence intervals | Poisson | 100k | 8.785× | 28.114× | 15.107× | 32.923× |
| Fit | Poisson | 100k | 9.868× | 36.953× | 18.991× | 18.99× |
| Gridsearch | Poisson | 100k | 11.27× | 40.699× | 17.718× | 19.294× |
| Predict | Poisson | 100k | 16.966× | 35.3× | 16.605× | 17.041× |

History: `benchmarks.csv`, one row per scenario x op per
merge.
<!-- benchmarks:end -->

## Methodology

- **Workloads**: 4 scenarios - linear, logistic and Poisson fits at
  n=100k plus a linear fit at n=10k - with 8 features and 20 splines
  per feature; 4 operations per scenario (`fit`, `gridsearch`,
  `predict`, `confidence_intervals`).
- **Timing**: best of 3 wall-clock repeats per operation.
- **Memory**: the peak of the Python and NumPy allocations that
  `tracemalloc` sees. It is not the memory of the whole process: a
  library that allocates by itself, such as OpenBLAS, is not counted.
  The C kernels allocate nothing themselves (all their scratch and
  output buffers belong to the caller, per the design contract in
  `origam/_kernels.c`), so the metric is comparable between the C and
  NumPy sides.
- **Environment**: the ubuntu runners, `OPENBLAS_NUM_THREADS=1`, one
  interpreter per side (the kernels are chosen at import time).
- **Ratios**: the speedup = pyGAM's time divided by origam's; the
  memory saving = pyGAM's peak memory divided by origam's. Above 1,
  origam is faster (resp. leaner). Both kernel sets are measured:
  origam-C, compiled at the installation, and origam-NumPy, the
  pure-NumPy twins that take over without a compiler.
- **Machines**: a speed-up depends on the processor, and GitHub gives
  one or another. A run therefore measures one commit on five runners.
  Compare the ratios, not the times, and expect other ratios on your
  hardware.

## Versions

- **origam 1.0.0** - the C kernels for the origam-C side, the pure
  NumPy twins for the origam-NumPy side (both measured in every run).
- **pyGAM 0.12.0** - installed from the lockfile's benchmarks group;
  the version is read from the installed package and written above the
  tables, so the report cannot drift from the environment.

## Reproducing

From a clone of the repository, for the tables of your own machine:

```
uv sync --locked --group benchmarks
OPENBLAS_NUM_THREADS=1 uv run --no-sync python benchmarks/compare_pygam.py measure machine.json
```

The harness is in `benchmarks/bench.py` (origam) and
`benchmarks/bench_pygam.py` (the pyGAM mirror).
[.github/workflows/benchmarks.yml](https://github.com/DataExMachina/origam/blob/main/.github/workflows/benchmarks.yml)
runs the same command on its five machines, then publishes the medians.
