# origam

Generalized Additive Models in Python.

**origam is a fork of [pyGAM](https://github.com/dswah/pyGAM)**, carrying the
upstream library forward with a reworked solver, statistics, and API. The API
is designed for users of `scikit-learn` or `scipy`.

See the [README](https://github.com/DataExMachina/origam#origam-vs-pygam) for
the full `origam` vs `pyGAM` comparison — including the measured performance
table — and the [changelog](https://github.com/DataExMachina/origam/blob/main/CHANGELOG.md)
for everything this fork changes and fixes.

## What is a GAM?

A generalized additive model is a generalized linear model whose
response depends on additive smooth functions of the features:

```
y | X ~ ExponentialFamily(μ)

g(μ | X) = β₀ + f₁(X₁) + f₂(X₂) + … + fₚ(Xₚ)
```

Three components define the model: a distribution from the exponential
family, a link function `g(·)`, and the additive functional form.
origam builds the feature functions fᵢ from **penalized B-splines**, so
non-linear relationships are modeled without hand-picked
transformations; each term's smoothness can be estimated from the data
via GCV/UBRE gridsearch, and terms can carry shape constraints
(monotonicity, concavity).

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
  models with graphs
- [API reference](api.md) — every public class and function

## References

1. Simon N. Wood, 2006. *Generalized Additive Models: An Introduction
   with R*.
2. Paul Eilers & Brian Marx, 1996. *Flexible Smoothing with B-splines
   and Penalties*. Statistical Science.
3. Gareth James, Daniela Witten, Trevor Hastie, Robert Tibshirani.
   *An Introduction to Statistical Learning*.
4. Trevor Hastie, Robert Tibshirani, Jerome Friedman. *The Elements of
   Statistical Learning*.

origam is a fork of [pyGAM](https://github.com/dswah/pyGAM): Daniel
Servén, & Charlie Brummitt. (2018). *pyGAM: Generalized Additive Models
in Python*. Zenodo. [DOI: 10.5281/zenodo.1208723](https://doi.org/10.5281/zenodo.1208723).
The full citation list is in the
[README](https://github.com/DataExMachina/origam#references).
