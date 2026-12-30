# Benchmarks

Measured performance of origam against [pyGAM](https://github.com/dswah/pyGAM)
0.12.0, and the continuous tracking that runs at every merge to `main`.

## Detailed results

Benchmarks measured on macOS on 2026-12-25, Python 3.13.7, NumPy 2.5.5 and
SciPy 1.16.3, using 8 features and 20 splines per feature (best-of-3 wall
time, tracemalloc peak):

| Scenario                    | pyGAM 0.12.0 | origam 1.0.0 | Speedup |
| --------------------------- | -----------: | -----------: | ------: |
| Fit, n=10⁴                  |      0.097 s |      0.018 s |    5.4× |
| GridSearch, n=10⁴           |       0.70 s |       0.12 s |    5.8× |
| Confidence intervals, n=10⁴ |      0.036 s |      0.003 s |     12× |
| Fit, n=10⁵                  |       1.14 s |      0.049 s |     23× |
| GridSearch, n=10⁵           |       7.58 s |       0.31 s |     24× |
| Confidence intervals, n=10⁵ |       0.57 s |      0.023 s |     25× |
| Predict, n=10⁵              |       0.23 s |      0.008 s |     29× |
| Fit Poisson, n=10⁵          |       3.95 s |       0.18 s |     22× |
| GridSearch Poisson, n=10⁵   |      11.28 s |       0.58 s |     19× |
| Fit Logistic, n=10⁵         |       2.68 s |       0.15 s |     18× |
| GridSearch Logistic, n=10⁵  |      11.06 s |       0.68 s |     16× |

Peak memory on the n=10⁵ fits: 49–56 MB for origam versus 988–995 MB for
pyGAM — approximately 20× lower peak memory on large fitting workloads.

Results depend on dataset size, model configuration, hardware and numerical
libraries. These figures should therefore be interpreted as measurements of
specific workloads, not universal performance guarantees.

The implementation uses optimized B-spline evaluation, a dedicated design
matrix representation and more efficient statistical calculations. Results
are validated against equivalence tests and differential comparisons.

## Benchmark tracking (CI)

Every merge to `main` measures the same scenarios against
`pygam==0.12.0` on the ubuntu runners and appends one row per scenario
and operation to [benchmarks.csv](benchmarks.csv) (best of 3,
`OPENBLAS_NUM_THREADS=1`). Runner ratios compare merges with each
other, not with the macOS table above.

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

## Reproducing

Reproduce the origam benchmarks with `benchmarks/bench.py`. The pyGAM
comparison uses the equivalent scenarios in a separate environment with
`pygam==0.12.0` and `OPENBLAS_NUM_THREADS=1`.
