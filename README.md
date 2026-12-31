# origam

<a href="https://github.com/DataExMachina/origam"><img src="docs/assets/logo.svg" width="250" align="right" /></a>

**Generalized Additive Models in Python.**

A modern Python implementation of Generalized Additive Models, focused on
interpretability, statistical rigor and computational efficiency — flexible
non-linear modeling for regression, classification, and statistical
analysis.

[Documentation](https://dataexmachina.github.io/origam/) ·
[Examples](examples/) · [Contributing](CONTRIBUTING.md) ·
[Changelog](CHANGELOG.md)

[![Apache 2.0](https://img.shields.io/badge/license-Apache%202.0-blue.svg)](LICENSE) [![github-actions](https://img.shields.io/github/actions/workflow/status/DataExMachina/origam/ci.yml?logo=github)](https://github.com/DataExMachina/origam/actions/workflows/ci.yml)

---

![Linear model vs GAM on the same data](docs/figures/linear_vs_gam.png)

*The same data, two models: a straight line explains a quarter of the
variation; a GAM recovers the true effect — and stays just as readable.
That is the whole idea.*

## What is a Generalized Additive Model?

A Generalized Additive Model (GAM) is a statistical model that captures
potentially non-linear relationships between input features and an outcome,
while remaining interpretable.

Unlike traditional linear models, GAMs don't assume that each feature has a
linear effect. Instead, they learn smooth functions for individual features:

$$g(\mathbb{E}[Y \mid X]) = \beta_0 + f_1(X_1) + f_2(X_2) + \dots + f_p(X_p)$$

Where:

- $Y$ is the target variable.
- $X_1, \dots, X_p$ are the input features.
- $g$ is a link function relating the expected outcome to the predictors.
- $f_i$ are smooth functions describing the effect of each feature.

These functions are typically represented using penalized splines, allowing
the model to automatically capture non-linear relationships without
requiring manual feature transformations.

### How does it work?

Each feature contributes to the model through its own learned smooth
function. These contributions are then added together to produce the model
prediction.

```text
              input features
              /      |      \
             /       |       \
        f₁(x₁)    f₂(x₂)    f₃(x₃)     learned smooth functions
             \       |       /
              \      |      /
           additive predictor
                   |
             link function g
                   |
              prediction
```

### Why use GAMs?

- **Model non-linearity:** capture complex relationships without manually
  engineering transformations.
- **Stay interpretable:** understand how individual features influence
  predictions through their estimated effects.
- **Control complexity:** smoothing penalties help prevent overfitting.
- **Statistical flexibility:** support different response distributions and
  link functions.
- **Balance performance and transparency:** offer a practical middle ground
  between simple linear models and complex black-box models.

GAMs are particularly useful when predictive performance matters, but
understanding why a model makes a prediction is equally important.

## Why origam?

Key capabilities include:

- **Multiple model families:** Gaussian, logistic and Poisson among
  others — Gamma, Tweedie, quantile regression, zero-inflated Poisson
  and more (see the [documentation](https://dataexmachina.github.io/origam/usage/)).
- **Smooth terms:** model non-linear relationships using penalized
  B-splines.
- **Linear terms:** plain linear effects alongside smooths (`l()`).
- **Factor terms:** handle categorical predictors.
- **Tensor interactions:** model interactions between multiple features
  with `te()` and `ti()`.
- **Offsets:** support standard GLM offset terms.
- **Statistical inference:** model statistics, confidence intervals and
  smoothing parameter estimation.
- **Scikit-learn compatibility:** integrate with `clone()`, `GridSearchCV`
  and sklearn workflows.
- **Efficient computation:** optimized numerical routines for fitting,
  prediction and statistical calculations.

## Quick start

Install origam from the repository (it is not published to PyPI, so
this installs from Git sources and builds them locally — it does not
download a prebuilt wheel):

```bash
pip install git+https://github.com/DataExMachina/origam.git
```

origam supports Linux only (x86_64 and arm64): see the
[platform notes](#wheels-and-kernels-per-platform) at the bottom of this page.

Requires Python 3.11–3.15, NumPy ≥ 1.24 and SciPy ≥ 1.15 (Python 3.15
uses a separate SciPy range).

Fit your first GAM:

```python
import numpy as np
from origam import LinearGAM, s

# Generate sample data
rng = np.random.default_rng(0)
X = np.linspace(0, 5, 100).reshape(-1, 1)
y = np.sin(X[:, 0]) + rng.normal(scale=0.2, size=100)

# Fit a Generalized Additive Model
gam = LinearGAM(s(0, n_splines=20)).fit(X, y)

# Make predictions
X_new = np.linspace(0, 5, 200).reshape(-1, 1)
y_pred = gam.predict(X_new)
```

![Basic GAM regression — the data and the learned smooth](docs/figures/basic_gam_fit.png)

The model automatically learns a smooth non-linear relationship between the
input feature and the target: with no hint about the sine's shape, the fit
recovered it. That curve is the estimated $f_1(X_1)$ of the model equation
above. The figure is generated by
[`examples/basic_gam_regression.py`](examples/basic_gam_regression.py) — see
it for the complete walk-through.

## Examples

Three worked examples, each a runnable script in [`examples/`](examples/):

| Example           | Model        | Data                                       | What it shows                                              |
| ----------------- | ------------ | ------------------------------------------ | ---------------------------------------------------------- |
| Wage regression   | `LinearGAM`  | ISLR `Wage` (2003–2009 survey)             | smooth terms for `year` and `age`, factor term `education` |
| Credit default    | `LogisticGAM`| ISLR `Default` (10,000 records, 333 defaults) | default probability from `student`, `balance`, `income` |
| Chicago mortality | `PoissonGAM` | NMMAPS Chicago (via R `gamair`)            | daily deaths as smooths of time, temperature, PM10, ozone  |

### Wage regression

Model the relationship between age, year and wages using smooth terms and
categorical predictors ([`examples/wage_gam.py`](examples/wage_gam.py)).

![Wage partial dependence](docs/figures/wage_pdep.png)

Workers binned into deciles of predicted wage — the bin-average observed
wage tracks the prediction, with the top decile slightly under-predicted:

![Wage observed vs predicted by decile](docs/figures/wage_fit.png)

### Credit default prediction

Use a `LogisticGAM` to model default probabilities and understand the
contribution of individual features, with partial dependence in probability
units ([`examples/default_gam.py`](examples/default_gam.py)).

![Default probability partial dependence](docs/figures/default_pdep.png)

Kernel density of the predicted probability by class — non-defaulters
concentrate at 0, defaulters spread across the range:

![Default estimated probability density by class](docs/figures/default_fit.png)

### Chicago pollution and mortality

Use a `PoissonGAM` to model daily mortality as a function of time,
temperature, PM10 and ozone concentrations — the classic NMMAPS data
([`examples/chicago_gam.py`](examples/chicago_gam.py)).

![Chicago partial dependence](docs/figures/chicago_pdep.png)

Observed and fitted daily deaths over time — the fit tracks the seasonal
wave; the most extreme days stand above it:

![Chicago daily deaths, observed and fitted](docs/figures/chicago_fit.png)

All examples can be regenerated with:

```bash
python examples/<name>.py
```

See the [documentation](https://dataexmachina.github.io/origam/) for
rendered examples and additional explanations.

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

## Documentation

The [documentation site](https://dataexmachina.github.io/origam/) includes:

- Getting started guide
- Model and term reference
- Tutorials and examples
- API reference

## Contributing

Contributions are welcome!

See [CONTRIBUTING.md](CONTRIBUTING.md) for development setup, testing
instructions and contribution guidelines.

---

<details>
<summary><strong>Project history, platform notes, acknowledgments and references</strong></summary>

## Wheels and kernels per platform

Linux (x86_64, arm64) is the only supported platform: nothing is built or
tested elsewhere. Its binary wheels carry the C kernels and are attached
to GitHub releases when one is published — they are not on PyPI yet. An
install from source compiles the C kernels too, and falls back to the
NumPy kernels when there is no compiler:

```
git clone https://github.com/DataExMachina/origam.git
cd origam
pip install .
```

Check which kernels you are running:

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
