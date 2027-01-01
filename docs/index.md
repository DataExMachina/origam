# origam

**Generalized Additive Models in Python — the flexibility of machine
learning with the interpretability of a straight line.**

Most models make you choose. Linear and logistic regression are
transparent, but they assume every effect is a straight line. Gradient
boosting and neural networks capture the curves, but hand you a black
box. A **Generalized Additive Model (GAM)** refuses the trade-off: it
learns a smooth, possibly non-linear effect for *each* feature and adds
them up — so you get the accuracy that comes from letting the data pick
the shape, and you keep one readable curve per predictor.

![Linear model vs GAM on the same data](figures/linear_vs_gam.png)

*The same data, two models. A straight line bends nowhere and explains a
quarter of the variation; the GAM recovers the true effect almost
perfectly — and you can still point at exactly what it learned.*

origam is a modern implementation focused on interpretability,
statistical rigor and computational efficiency, with an API built for
users of [`scikit-learn`](https://scikit-learn.org) or
[`scipy`](https://scipy.org). It carries the
[pyGAM](https://github.com/dswah/pyGAM) codebase forward with a reworked
solver, statistics and API (see
[Project history](https://github.com/DataExMachina/origam#project-history)),
and is benchmarked against pyGAM on every merge — often **an order of
magnitude faster and leaner** on the measured workloads, and more on the
large fits ([details](benchmarks.md)).

```python
import numpy as np
from origam import LinearGAM, s

rng = np.random.default_rng(0)
X = np.linspace(0, 5, 100).reshape(-1, 1)
y = np.sin(X[:, 0]) + rng.normal(scale=0.2, size=100)

gam = LinearGAM(s(0, n_splines=20)).fit(X, y)   # one smooth term
y_pred = gam.predict(np.linspace(0, 5, 200).reshape(-1, 1))
```

With no hint about the sine, the fit finds its shape, and says how sure it
is — that curve is the learned smooth term, read straight off the model.

![The data, the true sine, and the GAM fit with its 95% band](figures/basic_gam_fit.png)

**New here?** The [Why GAMs?](why-gams.md) page makes the full case in
five minutes. Ready to build? Jump to the
[quick-start notebook](notebooks/quick_start.ipynb) or the
[worked examples](examples.md).

## What is a Generalized Additive Model?

A GAM captures potentially non-linear relationships between input
features and an outcome while staying interpretable. Unlike a linear
model, it does not assume each feature has a straight-line effect;
instead it learns a smooth function for each one. A simplified standard
form:

$$Y \mid X \sim F(\mu(X), \varphi)$$

$$g(\mu(X)) = \beta_0 + \sum_j f_j(X_j)$$

Where:

- $Y$ is the target variable.
- $X_1 \dots X_p$ are the input features.
- $F$ is a distribution from the exponential family (with dispersion $\varphi$).
- $g$ is a link function relating the expected outcome to the predictors.
- $f_j$ are feature functions describing each feature's effect.

Each feature contributes through its own learned function; the
contributions are summed into an additive predictor, passed through the
link function, and turned into a prediction:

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

Because the effects stay separate and additive, you can plot $f_j$ for
any feature and read exactly how the model uses it — the partial
dependence. origam builds these functions from **penalized B-splines**;
each term's smoothness can be estimated from the data (a GCV/UBRE grid
search, or the Fellner-Schall update), and terms can carry shape
constraints such as monotonicity or concavity. Beyond univariate smooths
it also supports **linear terms**, **factor terms**, **tensor
interactions** (`te()`, `ti()`) and **offsets** — and specialized models
beyond this equation
(zero-inflated counts, quantile and expectile regression, Student-t
robustness), each replacing the single distribution with its own
likelihood.

## Why GAMs?

- **Model non-linearity** without hand-engineering transformations —
  the data chooses the shape. On smooth-effect problems a GAM matches
  much of a black box's fit; on interaction-dominated problems it will
  not (see [Why GAMs?](https://dataexmachina.github.io/origam/why-gams/)).
- **Stay interpretable**: every feature's effect is a curve you can plot
  and explain to a stakeholder, a regulator, or yourself.
- **Quantify uncertainty** with confidence and prediction intervals, not
  just a point estimate.
- **Control complexity** through smoothing penalties that resist
  overfitting.
- **Fit the right response** with a range of distributions and links —
  Gaussian, binomial, Poisson, Gamma, Tweedie and more.

GAMs are the practical middle ground between a model that is too simple
to be accurate and one too opaque to trust. → **[The full case for
GAMs](why-gams.md)**.

## Why origam?

- **Many model families:** Gaussian, logistic and Poisson among
  others — Gamma, inverse Gaussian, Student-t, Tweedie, quantile,
  expectile, negative binomial and zero-inflated Poisson (see
  [Usage](usage.md)).
- **Rich terms:** penalized B-spline smooths, linear and factor terms,
  tensor interactions with `te()`/`ti()`, GLM offsets, and per-level
  `by=` smooths.
- **Shape constraints:** monotonic, concave and convex effects when the
  science demands them.
- **Statistical inference:** model statistics, confidence and prediction
  intervals, and automatic smoothing-parameter estimation.
- **scikit-learn compatible:** works with `clone()`, `GridSearchCV` and
  the usual pipelines.
- **Fast and lean:** optimized C kernels (with pure-NumPy twins
  everywhere else), benchmarked against pyGAM on every merge
  ([Performance](benchmarks.md)).

## Installation

origam is not published to PyPI; install from the repository:

```
pip install git+https://github.com/DataExMachina/origam.git
```

Requirements: Linux (x86_64 or arm64), Python 3.11–3.15, NumPy ≥ 1.24
and SciPy ≥ 1.15 (Python 3.15 uses a separate SciPy range — see
`pyproject.toml`). No other platform is built or tested. The C kernels are
compiled at installation; without a compiler, origam runs its NumPy
kernels. The package installs and imports as `origam`. For
development, see
[CONTRIBUTING.md](https://github.com/DataExMachina/origam/blob/main/CONTRIBUTING.md).

## Where to go next

- [Why GAMs?](why-gams.md) — the case for the model family, and when
  *not* to reach for it
- [Usage](usage.md) — the term API, the families, the fit statistics
- [Quick start](notebooks/quick_start.ipynb) — the end-to-end walkthrough
- [Examples](examples.md) — wage, credit-default and pollution-mortality
  models with graphs and model summaries
- [Performance](benchmarks.md) — the measured speed and memory tables
- [API reference](api.md) — every public class and function

## Further reading

The foundations, with the full list on the [References](references.md)
page:

1. Simon N. Wood (2006). *Generalized Additive Models: An Introduction
   with R* — the foundational text.
2. Hastie & Tibshirani (1990). *Generalized Additive Models* — where the
   framework began.
3. Eilers & Marx (1996). *Flexible Smoothing with B-splines and
   Penalties* — the P-splines origam's smooths build on.

origam is a fork of [pyGAM](https://github.com/dswah/pyGAM): Daniel
Servén, & Charlie Brummitt. (2018). *pyGAM: Generalized Additive Models
in Python*. Zenodo. [DOI: 10.5281/zenodo.1208723](https://doi.org/10.5281/zenodo.1208723).
