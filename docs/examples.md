# Examples

Three worked examples on the bundled datasets. Every script lives in
[`examples/`](https://github.com/DataExMachina/origam/tree/main/examples) and
writes its figure with matplotlib — regenerate any of them with
`python examples/<name>.py`.

## Wage regression — the 1988 CPS survey

`year` and `age` enter as smooth terms, `education` as a factor term. The
partial dependences show how wages moved over time and with age, holding the
other terms fixed.

```python
import matplotlib.pyplot as plt
from origam import LinearGAM, f, s
from origam.datasets import wage

X, y = wage()
gam = LinearGAM(s(0, n_splines=12) + s(1, n_splines=8) + f(2)).fit(X, y)

for term in (0, 1):
    grid = gam.generate_X_grid(term)
    pdep = gam.partial_dependence(term, grid)
    plt.plot(grid[:, term], pdep)
plt.show()
```

![Wage partial dependence](figures/wage_pdep.png)

## Credit default — classification

`LogisticGAM` fits the probability of default from the student flag, the
credit card balance, and income. The fork's `probability=True` returns the
partial dependence in probability units instead of logit units.

```python
import matplotlib.pyplot as plt
from origam import LogisticGAM, f, s
from origam.datasets import default

X, y = default()
gam = LogisticGAM(f(0) + s(1, n_splines=10) + s(2, n_splines=10)).fit(X, y)

for term in (0, 1, 2):
    grid = gam.generate_X_grid(term)
    pdep = gam.partial_dependence(term, grid, probability=True)
    plt.plot(grid[:, term], pdep)
plt.show()
```

![Default probability partial dependence](figures/default_pdep.png)

## Chicago pollution and mortality — counts

The classic NMMAPS specification: daily deaths modeled as smooth functions of
time, temperature, PM10, and ozone with `PoissonGAM`.

```python
import matplotlib.pyplot as plt
from origam import PoissonGAM, s
from origam.datasets import chicago

X, y = chicago()
gam = PoissonGAM(
    s(0, n_splines=12) + s(1, n_splines=12) + s(2, n_splines=10) + s(3, n_splines=10)
).fit(X, y)

for term in (1, 2):  # temperature and PM10
    grid = gam.generate_X_grid(term)
    pdep = gam.partial_dependence(term, grid)
    plt.plot(grid[:, term], pdep)
plt.show()
```

![Chicago partial dependence](figures/chicago_pdep.png)
