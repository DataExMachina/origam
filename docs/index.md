# origam

Generalized Additive Models in Python.

**origam is a modern Python implementation of Generalized Additive Models**,
focused on interpretability, statistical rigor and computational efficiency —
flexible non-linear modeling for regression, classification, and statistical
analysis. The API is designed for users of `scikit-learn` or `scipy`.

It carries the [pyGAM](https://github.com/dswah/pyGAM) codebase forward with
a reworked solver, statistics and API — see
[Project history](https://github.com/DataExMachina/origam#project-history) in
the README and the
[changelog](https://github.com/DataExMachina/origam/blob/main/CHANGELOG.md)
for what changed. The measured performance: the README's
[Performance](https://github.com/DataExMachina/origam#performance) section
and the [benchmarks report](benchmarks.md).

## What is a Generalized Additive Model?

A Generalized Additive Model (GAM) is a statistical model that captures
potentially non-linear relationships between input features and an outcome,
while remaining interpretable.

Unlike traditional linear models, GAMs don't assume that each feature has a
linear effect. Instead, they learn smooth functions for individual features.
A simplified standard representation:

$$Y \mid X \sim F(\mu(X), \varphi)$$

$$g(\mu(X)) = \beta_0 + \sum_j f_j(X_j)$$

Where:

- $Y$ is the target variable.
- $X_1 \dots X_p$ are the input features.
- $F$ is a distribution from the exponential family (with dispersion $\varphi$).
- $g$ is a link function relating the expected outcome to the predictors.
- $f_j$ are feature functions describing each feature's effect.

This is the simplest standard GAM shape: origam also supports **linear
terms**, **factor terms**, **tensor interactions** (`te()`, `ti()`) and
**offsets** alongside the univariate smooths. The $f_j$ are typically
represented using penalized B-splines, allowing the model to automatically
capture non-linear relationships without requiring manual feature
transformations. Each term's smoothness can be estimated from the data via
GCV/UBRE gridsearch, and terms can carry shape constraints (monotonicity,
concavity).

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
  others — Gamma, inverse Gaussian, Student-t, Tweedie, quantile,
  expectile, negative binomial and zero-inflated Poisson too (see
  [Usage](usage.md)).
- **Smooth terms:** model non-linear relationships using penalized
  B-splines.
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

```python
import numpy as np
from origam import LinearGAM, s

rng = np.random.default_rng(0)
X = np.linspace(0, 5, 100).reshape(-1, 1)
y = np.sin(X[:, 0]) + rng.normal(scale=0.2, size=100)

gam = LinearGAM(s(0, n_splines=20)).fit(X, y)

y_pred = gam.predict(np.linspace(0, 5, 200).reshape(-1, 1))
```

The model automatically learns a smooth non-linear relationship between the
input feature and the target: with no hint about the sine's shape, the fit
recovered it. That curve is the estimated first smooth term, f₁.

![Basic GAM regression — the data and the learned smooth](figures/basic_gam_fit.png)

The full walk-through lives in the
[quick-start notebook](notebooks/quick_start.ipynb).

## Installation

origam is not published to PyPI; install from the repository:

```
pip install git+https://github.com/DataExMachina/origam.git
```

Requirements: Python 3.11–3.15, NumPy ≥ 1.23.5 and SciPy ≥ 1.15 (Python
3.15 uses a separate SciPy range — see `pyproject.toml`). Binary wheels
with the C kernels ship for Linux (x86_64, arm64); every other platform
runs the NumPy kernels. The package installs and imports as `origam`. For
development, see
[CONTRIBUTING.md](https://github.com/DataExMachina/origam/blob/main/CONTRIBUTING.md).

## Where to go next

- [Usage](usage.md) — the term API, the families, the fit statistics
- [Quick start](notebooks/quick_start.ipynb) — the end-to-end walkthrough
- [Examples](examples.md) — wage, credit-default and pollution-mortality
  models with graphs and model summaries
- [API reference](api.md) — every public class and function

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

origam is a fork of [pyGAM](https://github.com/dswah/pyGAM): Daniel
Servén, & Charlie Brummitt. (2018). *pyGAM: Generalized Additive Models
in Python*. Zenodo. [DOI: 10.5281/zenodo.1208723](https://doi.org/10.5281/zenodo.1208723).
