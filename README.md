# origam

<picture>
  <source media="(prefers-color-scheme: dark)" srcset=".github/images/logo-dark.svg">
  <img src="docs/assets/logo.svg" alt="" width="200" align="right">
</picture>

**Generalized Additive Models in Python: the flexibility of machine learning
with the interpretability of a straight line.**

A Generalized Additive Model (GAM) learns one smooth curve per feature and
adds them up. It bends where the data bend, and you can still read, plot and
explain what each feature does.

[Documentation](https://dataexmachina.github.io/origam/) ·
[Quick start](https://dataexmachina.github.io/origam/notebooks/quick_start/) ·
[Examples](https://dataexmachina.github.io/origam/examples/) ·
[Changelog](CHANGELOG.md)

[![Apache 2.0](https://img.shields.io/badge/license-Apache%202.0-blue.svg)](LICENSE) [![github-actions](https://img.shields.io/github/actions/workflow/status/DataExMachina/origam/ci.yml?logo=github)](https://github.com/DataExMachina/origam/actions/workflows/ci.yml)

<picture>
  <source media="(prefers-color-scheme: dark)" srcset=".github/images/linear_vs_gam-dark.png">
  <img src="docs/figures/linear_vs_gam.png" alt="A straight line misses a curved effect, with an R² of 0.25; a GAM follows it, with an R² of 0.97">
</picture>

*The same data, two models. The straight line explains a quarter of the
variation; the GAM finds the true effect.*

## Install

origam is not on PyPI; install it from the repository:

```bash
pip install git+https://github.com/DataExMachina/origam.git
```

It needs Linux (x86_64 or arm64), Python 3.11–3.15, NumPy ≥ 1.24 and
SciPy ≥ 1.15. The installation compiles the C kernels; without a compiler,
origam runs its NumPy kernels, which are slower.

## Fit a first model

```python
import numpy as np
from origam import LinearGAM, s

rng = np.random.default_rng(0)
X = np.linspace(0, 5, 100).reshape(-1, 1)
y = np.sin(X[:, 0]) + rng.normal(scale=0.2, size=100)

gam = LinearGAM(s(0, n_splines=20)).fit(X, y)  # one smooth term
X_new = np.linspace(0, 5, 200).reshape(-1, 1)
y_pred = gam.predict(X_new)
band = gam.confidence_intervals(X_new, width=0.95)
```

<picture>
  <source media="(prefers-color-scheme: dark)" srcset=".github/images/basic_gam_fit-dark.png">
  <img src="docs/figures/basic_gam_fit.png" alt="The data, the true sine, and the GAM fit with its 95% band">
</picture>

With no hint about the sine, the fit finds its shape, and says how sure it is.

## How it works

Each feature goes through its own curve. The curves are added up, and the
inverse of the link function turns the sum into a prediction. Here, a model of
the wage:

<picture>
  <source media="(prefers-color-scheme: dark)" srcset=".github/images/gam-additive-dark.svg">
  <img src="docs/figures/gam-additive.excalidraw.svg" alt="A GAM of the wage: a base level, plus a slow rise for the year, a hump for the age and steps for the education; the pieces are added up, then the inverse link gives the prediction">
</picture>

Because the pieces stay separate, you can plot any of them and read how the
model uses that feature. [Why GAMs?](https://dataexmachina.github.io/origam/why-gams/)
makes the full case, equation included, and says when to reach for something
else.

## What is in origam

- **Model families** for measurements, yes/no events, counts, skewed amounts,
  excess zeros, quantiles and heavy tails.
- **Terms**: penalized B-spline smooths `s()`, linear `l()` and factor `f()`
  terms, tensor interactions `te()` and `ti()`, offsets, and `by=` smooths.
- **Shape constraints**: monotonic, concave and convex effects when the
  science demands them.
- **Inference**: confidence and prediction intervals, model statistics, and
  smoothing parameters estimated from the data.
- **scikit-learn**: works with `clone()`, `GridSearchCV` and pipelines.
- **Speed**: C kernels, measured against pyGAM at every code merge.

[Usage](https://dataexmachina.github.io/origam/usage/) lists them all.

## Examples

Three worked examples on real data, each a runnable script in
[`examples/`](examples/) and a chapter of the
[documentation](https://dataexmachina.github.io/origam/examples/):

| Example           | Model         | Data                           | What it shows                                   |
| ----------------- | ------------- | ------------------------------ | ----------------------------------------------- |
| Wage regression   | `LinearGAM`   | ISLR `Wage`, 3,000 workers     | year, age and education, compared on one scale  |
| Credit default    | `LogisticGAM` | ISLR `Default`, 10,000 clients | students default less often at the same balance |
| Chicago mortality | `PoissonGAM`  | NMMAPS Chicago, 4,863 days     | daily deaths against temperature and pollution  |

<picture>
  <source media="(prefers-color-scheme: dark)" srcset=".github/images/default_risk-dark.png">
  <img src="docs/figures/default_risk.png" alt="Probability of default against the credit card balance, for students and for the others">
</picture>

*From the credit example: two predicted curves with their 95% bands, and the
default rates observed in the data. Students default more often overall, but
less often at the same balance.*

## Performance

origam's performance is measured continuously: every **code** merge to
`main` is benchmarked against `pygam==0.12.0` on the ubuntu runners
(best of 3, `OPENBLAS_NUM_THREADS=1`) and recorded in
[docs/benchmarks.csv](docs/benchmarks.csv); the bot publishes the
updated data through an automated pull request. The table below is
regenerated at every code merge — the `fit` operation:

<!-- performance:start -->
Every cell is pyGAM divided by origam - above 1×, origam is the
faster (resp. leaner) side. Timing = best of 3 wall clock; memory =
Python/NumPy tracked peak allocated memory (`tracemalloc`, not
total process RSS). `OPENBLAS_NUM_THREADS=1`,
pyGAM 0.12.0, at merge 2026-12-30 01f1ec5. Full history:
`docs/benchmarks.csv`; the per-operation detail lives in
[docs/benchmarks.md](docs/benchmarks.md).

| Model | Samples | origam-NumPy speed-up | origam-C speed-up | origam-NumPy memory saving | origam-C memory saving |
|---|---|---|---|---|---|
| Linear | 10k | 5.075× | 7.077× | 9.932× | 13.525× |
| Linear | 100k | 14.955× | 35.268× | 20.155× | 20.154× |
| Logistic | 100k | 9.967× | 31.221× | 18.289× | 18.287× |
| Poisson | 100k | 9.868× | 36.953× | 18.991× | 18.99× |
<!-- performance:end -->

origam ships two interchangeable kernel sets — **origam-C** (the Linux
binary wheels) and **origam-NumPy** (the pure-NumPy twins that run
everywhere else) — and both are measured. The full per-operation table
(`fit`, `gridsearch`, `predict`, `confidence_intervals`), the
methodology and the complete history live in the
[benchmark report](docs/benchmarks.md).

Results depend on dataset size, model configuration, hardware and numerical
libraries: these figures are measurements of specific workloads, not
universal performance guarantees.

## Contributing

Contributions are welcome!

See [CONTRIBUTING.md](CONTRIBUTING.md) for development setup, testing
instructions and contribution guidelines.

---

<details>
<summary><strong>Project history, kernels, acknowledgments and references</strong></summary>

## Wheels and kernels

Linux (x86_64, arm64) is the only supported platform: nothing is built or
tested elsewhere. Its binary wheels carry the C kernels and are attached
to GitHub releases when one is published. An install from source compiles
them too. To see which kernels you are running:

```
python -c "from origam import _design as d; print('C kernels' if d._kernels is not None else 'NumPy kernels')"
```

## Project history

origam is a fork of [pyGAM](https://github.com/dswah/pyGAM), carrying the
upstream library forward with a reworked solver, statistics, and API.
Version **1.0.0** — see the [changelog](CHANGELOG.md) for what this fork
changes and fixes.

The project evolved from the pyGAM codebase with a substantial redesign of
its numerical solver, statistical methods and API.

The goal was to address correctness and stability issues while providing a
more efficient implementation.

origam 1.0.0 introduces several changes compared with pyGAM 0.12.0:

| Area                    | Improvements                                                                  |
| ----------------------- | ----------------------------------------------------------------------------- |
| Numerical stability     | Reworked QR accumulation to avoid repeated-fit crashes on macOS/Accelerate.   |
| Statistical correctness | Corrected REML applicability, offset-aware statistics and McFadden pseudo-R². |
| Tensor interactions     | Added `ti()` alongside `te()`, with identifiability constraints.              |
| Scikit-learn            | Fixed configuration preservation with `clone()` and `GridSearchCV`.           |
| Offsets                 | Added standard GLM offset support for fitting and prediction.                 |
| Serialization           | Introduced version-stamped NPZ archives instead of pickle-based persistence.  |

## Acknowledgments

origam builds on the original work of Daniel Servén and Charlie Brummitt.

If you use origam in research or scientific work, please consider citing
the original pyGAM publication:

Daniel Servén & Charlie Brummitt (2018). *pyGAM: Generalized Additive
Models in Python*. Zenodo.

[DOI: 10.5281/zenodo.1208723](https://doi.org/10.5281/zenodo.1208723)

```bibtex
@misc{daniel_serven_2018_1208723,
  author = {Daniel Servén and Charlie Brummitt},
  title = {pyGAM: Generalized Additive Models in Python},
  year = {2018},
  doi = {10.5281/zenodo.1208723}
}
```

## References

1. Simon N. Wood (2006). *Generalized Additive Models: An Introduction with
   R*.
2. Hastie, Tibshirani & Friedman. *The Elements of Statistical Learning*.
3. James, Witten, Hastie, Tibshirani & Taylor. *An Introduction to
   Statistical Learning with Applications in Python*.
4. Eilers & Marx (1996). *Flexible Smoothing with B-splines and Penalties*.
5. Larsen (2015). *GAM: The Predictive Modeling Silver Bullet*.
6. Eilers, Marx & Durbán (2015). *Twenty Years of P-splines*.
7. Wood & Fasiolo (2017). *A Generalized Fellner-Schall Method for
   Smoothing Parameter Optimization* — the smoothing-parameter update
   `fit_fs` implements.
8. Marra & Wood (2011). *Practical Variable Selection for Generalized
   Additive Models* — the variable-selection method `select_terms`
   implements.
9. Wood (2011). *Fast Stable Restricted Maximum Likelihood and Marginal
   Likelihood Estimation of Semiparametric Generalized Linear Models* —
   the REML criterion behind origam's statistics.

</details>
