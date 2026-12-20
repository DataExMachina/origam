# origam

<a href="https://github.com/DataExMachina/origam"><img src="imgs/logo.svg" width="250" align="right" /></a>

Generalized Additive Models in Python.

**origam is a fork of [pyGAM](https://github.com/dswah/pyGAM)**, carrying the
upstream library forward with a reworked solver, statistics, and API.
Version **1.0.0** — see the
[changelog](CHANGELOG.md) for what this fork changes and fixes, and the
[upstream release notes](https://github.com/dswah/pyGAM/releases) for the
lineage.

`pyGAM` is designed for users of `scikit-learn` or `scipy`, with an
emphasis on modularity and performance.

|  | **[Upstream pyGAM](https://github.com/dswah/pyGAM)** · **[Upstream documentation](https://pygam.readthedocs.io/en/latest/?badge=latest)** · **[Contributing](CONTRIBUTING.md)** |
|---|---|
| **Open Source** | [![Apache 2.0](https://img.shields.io/badge/license-Apache%202.0-blue.svg)](LICENSE) |
| **CI** | [![github-actions](https://img.shields.io/github/actions/workflow/status/DataExMachina/origam/ci.yml?logo=github)](https://github.com/DataExMachina/origam/actions/workflows/ci.yml) |

## Highlights

- a reworked, crash-free solver: one QR per fit, safe under
  macOS/Accelerate and repeated gridsearch fits
- honest statistics: REML gated to the Gaussian case, offset-aware
  GCV/UBRE and pseudo-R², no silently wrong numbers
- mgcv-parity term machinery: pure tensor interactions (`ti`),
  by-terms on generated grids, sum-to-zero identifiability
- sklearn-contract compliance: `clone` and `GridSearchCV` round-trip
  the full configuration, distribution parameters included

## Quick start

```python
import numpy as np
from pygam import LinearGAM, s

rng = np.random.default_rng(0)
X = np.linspace(0, 5, 100).reshape(-1, 1)
y = np.sin(X[:, 0]) + rng.normal(scale=0.2, size=100)

gam = LinearGAM(s(0, n_splines=20)).fit(X, y)

y_pred = gam.predict(np.linspace(0, 5, 200).reshape(-1, 1))
```

The full walk-through lives in
[`examples/basic_gam_regression.py`](examples/basic_gam_regression.py).

## Installation

origam is not published to PyPI: install from the repository.

```
pip install git+https://github.com/DataExMachina/origam.git
```

The package installs and imports as `pygam`.

## Documentation

- The [upstream pyGAM documentation](https://pygam.readthedocs.io/en/latest/?badge=latest)
  documents the shared API surface; see the [changelog](CHANGELOG.md).
- A minimal end-to-end regression script lives in
  [`examples/basic_gam_regression.py`](examples/basic_gam_regression.py).

## Contributing

Contributions are welcome — see [CONTRIBUTING.md](CONTRIBUTING.md) for the
development setup, the test workflow, and the conventions: one branch per
change, tests first, `--no-ff` merges after independent review.

## About
Generalized Additive Models (GAMs) are smooth semi-parametric models of the form:

$$g\left(\mathbb{E}[y|X]\right)=\beta_0+f_1(X_1)+f_2(X_2)+\dots+f_p(X_p)$$


where $X = [X_1, X_2, ..., X_p]$ are independent variables, $y$ is the dependent variable, and $g$ is a link function that relates our predictor variables to the expected value of the dependent variable.


The feature functions $f_i$ are built using **penalized B-splines**, which allow us to **automatically model non-linear relationships** without having to manually try out many different transformations on each variable.

<img src="imgs/pygam_basis.png">

GAMs extend generalized linear models by allowing non-linear functions of features while maintaining additivity.

Since GAMs are additive, it is easy to examine the effect of each $X_i$ on $y$ individually while holding all other predictors constant.

As a result, GAMs are a class of very flexible and interpretable models, which also makes it easy to incorporate prior knowledge and control overfitting.

## Citing pyGAM
Please consider citing pyGAM if it has helped you in your research or work:

Daniel Servén, & Charlie Brummitt. (2018, March 27). pyGAM: Generalized Additive Models in Python. Zenodo. [DOI: 10.5281/zenodo.1208723](http://doi.org/10.5281/zenodo.1208723)

BibTex:
```
@misc{daniel\_serven\_2018_1208723,
  author       = {Daniel Servén and
                  Charlie Brummitt},
  title        = {pyGAM: Generalized Additive Models in Python},
  month        = mar,
  year         = 2018,
  doi          = {10.5281/zenodo.1208723},
  url          = {https://doi.org/10.5281/zenodo.1208723}
}
```

## References
1. Simon N. Wood, 2006
Generalized Additive Models: an introduction with R

2. Hastie, Tibshirani, Friedman
The Elements of Statistical Learning
https://www.sas.upenn.edu/~fdiebold/NoHesitations/BookAdvanced.pdf

3. James, Witten, Hastie, Tibshirani, and Taylor
An Introduction to Statistical Learning with Applications in Python
https://hastie.su.domains/ISLP/ISLP_website.pdf.download.html

4. Paul Eilers & Brian Marx, 1996
Flexible Smoothing with B-splines and Penalties
https://sites.stat.washington.edu/courses/stat527/s14/readings/EilersMarx_StatSci_1996.pdf

5. Kim Larsen, 2015
GAM: The Predictive Modeling Silver Bullet
http://multithreaded.stitchfix.com/assets/files/gam.pdf

6. Paul Eilers, Brian Marx, and Maria Durbán, 2015
Twenty years of P-splines
https://e-archivo.uc3m.es/rest/api/core/bitstreams/4e23bd9f-c90d-4598-893e-deb0a6bf0728/content

7. Keiding, Niels, 1991
Age-specific incidence and prevalence: a statistical perspective
https://academic.oup.com/jrsssa/article-abstract/154/3/371/7106499

8. pyGAM — the upstream library this fork builds on:
Daniel Servén and Charlie Brummitt, 2018,
pyGAM: Generalized Additive Models in Python
https://github.com/dswah/pyGAM (DOI: 10.5281/zenodo.1208723)
