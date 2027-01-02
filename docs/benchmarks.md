# Benchmarks

origam is timed against `pygam==0.12.0`: the same data, the same operations
and the same machine for both. A maintainer starts the measurement, before a
release or after a change of speed; it runs on GitHub's ubuntu runners and is
published through a pull request. The results below are generated from it, not
written by hand. The raw times are in [benchmarks.csv](benchmarks.csv).

## Results

<!-- benchmarks:start -->
origam at `61ae752` against pyGAM 0.12.0, measured on 2027-01-02 on 5 GitHub
runners. Each value is pyGAM divided by origam: above 1×, origam is faster, or
needs less memory. It is the median of the runners, with their range in
parentheses when they differ.

### Fit

| Model | Samples | origam-NumPy speed-up | origam-C speed-up | origam-NumPy memory saving | origam-C memory saving |
| --- | --- | --- | --- | --- | --- |
| Linear | 10k | 5.5× (4.8–⁠6.8) | 7.2× (6–⁠8.9) | 9.9× | 13× |
| Linear | 100k | 14× (14–⁠18) | 37× (33–⁠41) | 20× | 20× |
| Poisson | 100k | 10× (9.9–⁠14) | 38× (34–⁠44) | 19× | 19× |
| Logistic | 100k | 9.6× (9.1–⁠13) | 31× (27–⁠36) | 18× | 18× |

### Gridsearch

| Model | Samples | origam-NumPy speed-up | origam-C speed-up | origam-NumPy memory saving | origam-C memory saving |
| --- | --- | --- | --- | --- | --- |
| Linear | 10k | 10× (8.9–⁠13) | 13× (11–⁠15) | 10× | 12× |
| Linear | 100k | 32× (30–⁠38) | 72× (65–⁠80) | 20× | 20× |
| Poisson | 100k | 11× (11–⁠15) | 41× (36–⁠49) | 18× | 19× |
| Logistic | 100k | 11× (11–⁠15) | 37× (33–⁠43) | 18× | 19× |

### Predict

| Model | Samples | origam-NumPy speed-up | origam-C speed-up | origam-NumPy memory saving | origam-C memory saving |
| --- | --- | --- | --- | --- | --- |
| Linear | 10k | 13× (12–⁠13) | 31× (29–⁠36) | 2.4× | 2.5× |
| Linear | 100k | 16× (16–⁠21) | 42× (40–⁠58) | 17× | 18× |
| Poisson | 100k | 16× (14–⁠20) | 40× (37–⁠58) | 17× | 17× |
| Logistic | 100k | 16× (16–⁠18) | 40× (39–⁠56) | 17× | 18× |

### Confidence intervals

| Model | Samples | origam-NumPy speed-up | origam-C speed-up | origam-NumPy memory saving | origam-C memory saving |
| --- | --- | --- | --- | --- | --- |
| Linear | 10k | 3.1× (3–⁠3.7) | 12× (12–⁠16) | 1.8× | 4.8× |
| Linear | 100k | 6.2× (5.5–⁠6.8) | 25× (22–⁠26) | 15× | 33× |
| Poisson | 100k | 6.1× (5.3–⁠6.6) | 25× (21–⁠26) | 15× | 33× |
| Logistic | 100k | 6.1× (5.5–⁠6.2) | 24× (22–⁠26) | 15× | 33× |

The processors: AMD EPYC 9V74 (3), AMD EPYC 7763 (1), Intel Xeon 6973P-C (1).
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
  one or another. A run therefore measures one commit on five runners,
  and each value is the median of their five ratios. The memory does not
  change with the processor, so it has no range. Compare the ratios, not
  the times, and expect other ratios on your hardware.

## From one version to the next

Every pull request that changes the code is timed against its base, with the
same workloads. Both versions run in turns on one machine, because two runners
differ more than two versions do. The check fails when an operation takes 25%
more time or 10% more memory.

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
