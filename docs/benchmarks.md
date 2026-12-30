# Benchmarks

Two distinct measurement sources exist, and their numbers must not be
compared with each other:

- the **controlled comparison** below, measured once on a specific
  machine (macOS/Accelerate), origam 1.0.0 against pyGAM 0.12.0;
- the **continuous CI tracking**, measured at every merge to `main` on
  the ubuntu runners, whose ratios are comparable only across CI runs.

## Controlled comparison (macOS)

Measured on macOS (Accelerate BLAS) on 2026-12-25, Python 3.13.7,
NumPy 2.5.5, SciPy 1.16.3, using 8 features and 20 splines per feature
(best-of-3 wall time, tracemalloc peak). This session predates the
NumPy-kernel tracking: the `origam` column is the **C-kernel build**;
the NumPy-kernel side is covered by the CI tracking below.

| Operation            | Model    | Samples | pyGAM 0.12.0 | origam 1.0.0 (C) | Speedup |
| -------------------- | -------- | ------- | -----------: | ---------------: | ------: |
| Fit                  | Gaussian | 10k     |      0.097 s |          0.018 s |    5.4× |
| GridSearch           | Gaussian | 10k     |       0.70 s |           0.12 s |    5.8× |
| Confidence intervals | Gaussian | 10k     |      0.036 s |          0.003 s |     12× |
| Fit                  | Gaussian | 100k    |       1.14 s |          0.049 s |     23× |
| GridSearch           | Gaussian | 100k    |       7.58 s |           0.31 s |     24× |
| Confidence intervals | Gaussian | 100k    |       0.57 s |          0.023 s |     25× |
| Prediction           | Gaussian | 100k    |       0.23 s |          0.008 s |     29× |
| Fit                  | Poisson  | 100k    |       3.95 s |           0.18 s |     22× |
| GridSearch           | Poisson  | 100k    |      11.28 s |           0.58 s |     19× |
| Fit                  | Logistic | 100k    |       2.68 s |           0.15 s |     18× |
| GridSearch           | Logistic | 100k    |      11.06 s |           0.68 s |     16× |

Peak memory on the n=100k fits (the three Fit rows: Gaussian, Poisson,
Logistic): **49–56 MB for origam versus 988–995 MB for pyGAM** — up to
approximately 20× lower peak memory on large fitting workloads.

Results depend on dataset size, model configuration, hardware and
numerical libraries. These figures should therefore be interpreted as
measurements of specific workloads, not universal performance
guarantees.

The implementation uses optimized B-spline evaluation, a dedicated
design matrix representation and more efficient statistical
calculations. Results are validated against equivalence tests and
differential comparisons.

## Continuous CI tracking (ubuntu)

Every merge to `main` measures the same scenarios against
`pygam==0.12.0` on the ubuntu runners and appends one row per scenario
and operation to [benchmarks.csv](benchmarks.csv) (best of 3,
`OPENBLAS_NUM_THREADS=1`). The generated chart shows the last merge's
ratios for both kernel sets — origam-C and the NumPy twins — against
the pyGAM baseline of 1.0.

<!-- benchmarks:start -->
origam-C and origam-NumPy measured against pyGAM
0.12.0, baseline 1.0, at merge 2026-12-29 c775ad1, on the ubuntu
runners (best of 3, `OPENBLAS_NUM_THREADS=1`): runner ratios
compare merges with each other, not with the macOS/Accelerate
table above.

![benchmarks](benchmarks.svg)

History: `benchmarks.csv`, one row per scenario x op per
merge.
<!-- benchmarks:end -->

Runner ratios are comparable across CI runs, not with the controlled
macOS comparison above: different machines, different BLAS, different
absolute numbers. The CSV also records peak memory per side; the ~20×
memory result quoted in the README comes from the controlled macOS
benchmark.

## Reproducing

Reproduce the origam benchmarks with `benchmarks/bench.py`. The pyGAM
comparison uses the equivalent scenarios in a separate environment with
`pygam==0.12.0` and `OPENBLAS_NUM_THREADS=1`.
