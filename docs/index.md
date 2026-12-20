# origam

Generalized Additive Models in Python.

**origam is a fork of [pyGAM](https://github.com/dswah/pyGAM)**, carrying the
upstream library forward with a reworked solver, statistics, and API. The API
is designed for users of `scikit-learn` or `scipy`.

See the [README](https://github.com/DataExMachina/origam#origam-vs-pygam) for
the full `origam` vs `pyGAM` comparison — including the measured performance
table — and the [changelog](https://github.com/DataExMachina/origam/blob/main/CHANGELOG.md)
for everything this fork changes and fixes.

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
- [Tour of pyGAM](notebooks/tour_of_pygam.ipynb) — the upstream tutorial
  notebook
- [API reference](api.md) — every public class and function
