# origam

Generalized Additive Models in Python.

**origam is a fork of [pyGAM](https://github.com/dswah/pyGAM)**, carrying the
upstream library forward with a reworked solver, statistics, and API. The API
is designed for users of `scikit-learn` or `scipy`.

See the [README](https://github.com/DataExMachina/origam#origam-vs-pygam) for
the full `origam` vs `pyGAM` comparison — including the measured performance
table — and the [changelog](https://github.com/DataExMachina/origam/blob/main/CHANGELOG.md)
for everything this fork changes and fixes.

## What is a Generalized Additive Model?

A Generalized Additive Model (GAM) is a statistical model that captures
potentially non-linear relationships between input features and an outcome,
while remaining interpretable.

Unlike traditional linear models, GAMs don't assume that each feature has a
linear effect. Instead, they learn smooth functions for individual features:

```
y | X ~ ExponentialFamily(μ)

g(μ | X) = β₀ + f₁(X₁) + f₂(X₂) + … + fₚ(Xₚ)
```

Where:

- `Y` is the target variable.
- `X₁ … Xₚ` are the input features.
- `g` is a link function relating the expected outcome to the predictors.
- `fᵢ` are smooth functions describing the effect of each feature.

These functions are typically represented using penalized splines, allowing
the model to automatically capture non-linear relationships without
requiring manual feature transformations. Three components define the
model: a distribution from the exponential family, a link function `g(·)`,
and the additive functional form. origam builds the feature functions fᵢ
from **penalized B-splines**; each term's smoothness can be estimated from
the data via GCV/UBRE gridsearch, and terms can carry shape constraints
(monotonicity, concavity).

### How does it work?

Each feature contributes independently to the model through a learned
smooth function. Their contributions are added together and transformed
through a link function to produce the final prediction.

```mermaid
flowchart TD
    A["Input features"] --> B["Smooth function f₁(x₁)"]
    A --> C["Smooth function f₂(x₂)"]
    A --> D["Smooth function f₃(x₃)"]
    B --> E["Additive predictor"]
    C --> E
    D --> E
    E --> F["Link function"]
    F --> G["Prediction"]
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

- **Multiple model families:** Gaussian, logistic and Poisson models.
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

The package installs and imports as `origam`. For development, see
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
