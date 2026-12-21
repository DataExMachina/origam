# origam

<a href="https://github.com/DataExMachina/origam"><img src="docs/assets/logo.svg" width="250" align="right" /></a>

Generalized Additive Models in Python.

**origam is a fork of [pyGAM](https://github.com/dswah/pyGAM)**, carrying the
upstream library forward with a reworked solver, statistics, and API.
Version **1.0.0** — see the [changelog](CHANGELOG.md) for what this fork
changes and fixes.

|  | **[Documentation](https://dataexmachina.github.io/origam/)** · **[Contributing](CONTRIBUTING.md)** · **[Changelog](CHANGELOG.md)** |
|---|---|
| **Open Source** | [![Apache 2.0](https://img.shields.io/badge/license-Apache%202.0-blue.svg)](LICENSE) |
| **CI** | [![github-actions](https://img.shields.io/github/actions/workflow/status/DataExMachina/origam/ci.yml?logo=github)](https://github.com/DataExMachina/origam/actions/workflows/ci.yml) |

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

The full walk-through lives in
[`examples/basic_gam_regression.py`](examples/basic_gam_regression.py).

## Examples

Three worked examples live in [`examples/`](examples/) — each writes its
figure with matplotlib (regenerate with `python examples/<name>.py`):

**Wage regression** — ISLR's `Wage` survey (2003–2009): `year` and `age`
as smooth terms, `education` as a factor term.

![Wage partial dependence](docs/figures/wage_pdep.png)

**Credit default** — `LogisticGAM` with the fork's `probability=True`
partial dependence in probability units.

![Default probability partial dependence](docs/figures/default_pdep.png)

**Chicago pollution and mortality** — `PoissonGAM` on the classic NMMAPS
data (daily deaths ~ time, temperature, PM10, ozone).

![Chicago partial dependence](docs/figures/chicago_pdep.png)

The rendered versions live in
[the documentation](https://dataexmachina.github.io/origam/).

## Installation

origam is not published to PyPI: install from the repository.

```
pip install git+https://github.com/DataExMachina/origam.git
```

The package installs and imports as `origam`.

## Documentation

- The documentation site: <https://dataexmachina.github.io/origam/>
  (usage, examples, the quick-start notebook, the full API reference).
- A minimal end-to-end regression script lives in
  [`examples/basic_gam_regression.py`](examples/basic_gam_regression.py).

## Contributing

Contributions are welcome — see [CONTRIBUTING.md](CONTRIBUTING.md) for the
development setup, the test workflow, and the conventions: one branch per
change, tests first, `--no-ff` merges after independent review.

<details>
<summary><b>pyGAM heritage — comparison, benchmarks, background, citing &amp; references</b></summary>

### origam vs pyGAM

origam 1.0.0 is a ground-up rework of pyGAM 0.12.0. What the fork changes:

| | pyGAM 0.12.0 | origam 1.0.0 |
|---|---|---|
| Statistics pass (macOS/Accelerate) | blocked-QR accumulation segfaults under repeated fits — the upstream test suite hard-crashed at ~36% | one QR per fit — the crash class removed |
| Fit statistics | REML silently wrong outside Gaussian + identity; GCV/UBRE and the pseudo-R² null ignore offsets | REML gated to the valid case; statistics are offset-aware; McFadden is the actual McFadden definition |
| Tensor interactions | `te()` only | `te()` plus `ti()`, a pure tensor interaction, with by-term rendering and sum-to-zero identifiability |
| sklearn contract | `clone()` reverts distribution parameters to defaults | `clone` and `GridSearchCV` round-trip the full configuration, distribution parameters included |
| Offsets | not supported | the standard GLM offset on `fit`/`predict`, with offset-aware statistics |
| Save/load | pickle-based | `npz` archives with a metadata block stamping the producing version |

**Performance** (measured 2026-12-20; macOS, Python 3.13.7, numpy 2.5.5,
scipy 1.16.3; `LinearGAM`, 8 features × 20 splines; best-of-3 wall time,
tracemalloc peak; reproduce with `benchmarks/bench.py` and
`pygam==0.12.0` in a separate venv):

| Scenario | pyGAM 0.12.0 | origam 1.0.0 |
|---|---|---|
| fit, n=10⁴ | 0.11 s / 100 MB | 0.24 s / 61 MB |
| gridsearch, n=10⁴ | 0.79 s / 104 MB | 1.61 s / 62 MB |
| confidence intervals, n=10⁴ | 0.043 s / 30 MB | 0.044 s / 30 MB |
| fit, n=10⁵ | 1.19 s / 988 MB | 2.87 s / 598 MB |
| gridsearch, n=10⁵ | 8.16 s / 993 MB | 19.1 s / 601 MB |
| confidence intervals, n=10⁵ | 0.57 s / 298 MB | 0.45 s / 300 MB |

The rewrite trades raw fit speed for stability, correctness, and
memory: fits and gridsearches run 2–2.4× slower, peak memory drops
~40% on fits and gridsearches (confidence-interval memory is flat),
and confidence intervals are faster at scale. The statistics-pass row
above is the reason for the rework.

**Why is origam slower?** Profiling the fit (cProfile, n=10⁵; the
instrumented run totals 3.55 s against the 2.87 s clean run above —
the profiler's own overhead) points at three reasons. First, the
linear algebra runs on a sparse core by design — the same decision
that delivers the ~40% smaller memory footprint — and sparse matrix
products on dense data cost about twice their dense BLAS equivalents:
63 sparse products take 2.0 s of the profiled fit, versus two dense
QRs at 0.89 s in pyGAM. Second, origam computes statistics upstream
never does: the REML criterion alone costs 0.81 s of the profiled fit.
Third, the basis construction carries the constraint and sum-to-zero
machinery (0.47 s vs 0.25 s in pyGAM). A density-aware fast path and
reusing the solve's normal equations for REML are the natural next
steps.

### What is a GAM?

Generalized Additive Models (GAMs) are smooth semi-parametric models of the form:

$$g\left(\mathbb{E}[y|X]\right)=\beta_0+f_1(X_1)+f_2(X_2)+\dots+f_p(X_p)$$

where $X = [X_1, X_2, ..., X_p]$ are independent variables, $y$ is the dependent variable, and $g$ is a link function that relates our predictor variables to the expected value of the dependent variable.

The feature functions $f_i$ are built using **penalized B-splines**, which allow us to **automatically model non-linear relationships** without having to manually try out many different transformations on each variable.

GAMs extend generalized linear models by allowing non-linear functions of features while maintaining additivity.

Since GAMs are additive, it is easy to examine the effect of each $X_i$ on $y$ individually while holding all other predictors constant.

As a result, GAMs are a class of very flexible and interpretable models, which also makes it easy to incorporate prior knowledge and control overfitting.

### The upstream library

- **[pyGAM](https://github.com/dswah/pyGAM)** — the upstream repository;
  the [release notes](https://github.com/dswah/pyGAM/releases) cover the
  shared lineage.
- **[Upstream documentation](https://pygam.readthedocs.io/en/latest/?badge=latest)**
  documents the API surface origam inherited; the
  [changelog](CHANGELOG.md) records where this fork diverges.

### Citing pyGAM

origam builds on pyGAM — please consider citing pyGAM if it has helped
you in your research or work:

Daniel Servén, & Charlie Brummitt. (2018, March 27). pyGAM: Generalized Additive Models in Python. Zenodo. [DOI: 10.5281/zenodo.1208723](https://doi.org/10.5281/zenodo.1208723)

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

### References

1. pyGAM — the upstream library this fork builds on:
   Daniel Servén and Charlie Brummitt, 2018,
   pyGAM: Generalized Additive Models in Python
   https://github.com/dswah/pyGAM (DOI: 10.5281/zenodo.1208723)

2. Simon N. Wood, 2006
Generalized Additive Models: an introduction with R

3. Hastie, Tibshirani, Friedman
The Elements of Statistical Learning
https://www.sas.upenn.edu/~fdiebold/NoHesitations/BookAdvanced.pdf

4. James, Witten, Hastie, Tibshirani, and Taylor
An Introduction to Statistical Learning with Applications in Python
https://hastie.su.domains/ISLP/ISLP_website.pdf.download.html

5. Paul Eilers & Brian Marx, 1996
Flexible Smoothing with B-splines and Penalties
https://sites.stat.washington.edu/courses/stat527/s14/readings/EilersMarx_StatSci_1996.pdf

6. Kim Larsen, 2015
GAM: The Predictive Modeling Silver Bullet
http://multithreaded.stitchfix.com/assets/files/gam.pdf

7. Paul Eilers, Brian Marx, and Maria Durbán, 2015
Twenty years of P-splines
https://e-archivo.uc3m.es/rest/api/core/bitstreams/4e23bd9f-c90d-4598-893e-deb0a6bf0728/content

8. Keiding, Niels, 1991
Age-specific incidence and prevalence: a statistical perspective
https://academic.oup.com/jrsssa/article-abstract/154/3/371/7106499

9. Simon N. Wood & Matteo Fasiolo, 2017
A generalized Fellner-Schall method for smoothing parameter optimization
with application to Tweedie location, scale and shape models
Biometrics 73 — the smoothing-parameter update `fit_fs` implements

10. Giampiero Marra & Simon N. Wood, 2011
Practical variable selection for generalized additive models
Computational Statistics & Data Analysis 55 — the variable-selection
method `select_terms` implements

11. Leo Breiman, 1995
Better subset regression using the nonnegative garrote
Technometrics 37 — the original garrote `select_terms` follows

12. Simon N. Wood, 2011
Fast stable restricted maximum likelihood and marginal likelihood
estimation of semiparametric generalized linear models
Journal of the Royal Statistical Society, Series B 73(1), 3–36 — the
REML criterion behind origam's statistics (DOI: 10.1111/j.1467-9868.2010.00749.x)

</details>
