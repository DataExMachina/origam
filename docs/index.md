# origam

**Generalized Additive Models in Python: the flexibility of machine
learning with the interpretability of a linear model.**

A Generalized Additive Model (GAM) learns one effect per feature, usually a
smooth curve, and adds them up. It bends where the data bend, and you can still
read, plot and explain what each feature does.

![A straight line misses a curved effect, with an R² of 0.25; a GAM follows it, with an R² of 0.97](figures/linear_vs_gam.png)

*The same simulated data, two models. The straight line explains a quarter of
the variation; the GAM finds the true effect.*

[Quick start](notebooks/quick_start.ipynb){ .md-button .md-button--primary }
[Why GAMs?](why-gams.md){ .md-button }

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

![The data, the true sine, and the GAM fit with its 95% band](figures/basic_gam_fit.png)

With no hint about the sine, the fit finds its shape, and says how sure it is.

## How it works

Each feature has its own piece: a curve for a number, steps for a category.
The pieces are added up, and the inverse of the link function turns the sum
into a prediction. Here, a model of the wage:

![A GAM of the wage: a base level, plus a slow rise for the year, a hump for the age and steps for the education; the pieces are added up, then the inverse link gives the prediction](figures/gam-additive.excalidraw.svg)

Because the pieces stay separate, you can plot any of them and read how the
model uses that feature. The page [Why GAMs?](why-gams.md) makes the full case,
equation included, and says when to reach for something else.

## What is in origam

- **Model families** for measurements, yes/no events, counts, skewed
  amounts, excess zeros, quantiles and heavy tails: see
  [Usage](usage.md#families-and-links).
- **Terms**: penalized B-spline smooths, linear and factor terms, tensor
  interactions with `te()` and `ti()`, offsets, and `by=` smooths.
- **Shape constraints**: monotonic, concave and convex effects when the
  science demands them.
- **Inference**: confidence and prediction intervals, model statistics, and
  smoothing parameters estimated from the data.
- **scikit-learn**: works with `clone()`, `GridSearchCV` and pipelines.
- **Speed**: C kernels, [measured against pyGAM](benchmarks.md).

origam is a fork of [pyGAM](https://github.com/dswah/pyGAM), by Daniel Servén
and Charlie Brummitt ([doi:10.5281/zenodo.1208723](https://doi.org/10.5281/zenodo.1208723)),
with a reworked solver, statistics and API: the
[changelog](https://github.com/DataExMachina/origam/blob/main/CHANGELOG.md)
says what changed. The papers behind the methods are on the
[References](references.md) page.
