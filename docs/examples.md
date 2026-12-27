# Examples

Three worked examples on the bundled datasets. Every script lives in
[`examples/`](https://github.com/DataExMachina/origam/tree/main/examples) and
writes its figures with matplotlib — regenerate any of them with
`python examples/<name>.py`.

| Example | Dataset | Task | Model | n |
|---|---|---|---|---|
| [Wage](#wage-regression-islr-wage) | ISLR `Wage` (2003–2009) | regression | `LinearGAM` | 3000 |
| [Credit default](#credit-default-classification) | ISLR `Default` | binary classification | `LogisticGAM` | 10000 |
| [Chicago](#chicago-pollution-and-mortality-counts) | NMMAPS Chicago (R `gamair`) | count regression | `PoissonGAM` | 4863 |

## Wage regression — ISLR `Wage`

**The data** — ISLR's
[`Wage`](https://github.com/JWarmenhoven/ISLR-python/blob/master/Notebooks/Data/Wage.csv)
survey (3000 observations, the Mid-Atlantic region, 2003–2009):

| column | meaning | role |
|---|---|---|
| `year` | survey year, 2003–2009 | smooth |
| `age` | age in years, 18–80 | smooth |
| `education` | education level, integer-coded 0–4 | factor |
| `wage` | raw wage as provided by the source, 20.1–318.3 | **response** |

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

The script also plots fit quality — mean observed wage per decile of
predicted wage:

![Wage observed vs predicted by decile](figures/wage_fit.png)

## Credit default — classification

**The data** — ISLR's
[`Default`](https://vincentarelbundock.github.io/Rdatasets/doc/ISLR/Default.html)
credit record (10000 observations):

| column | meaning | role |
|---|---|---|
| `student` | student flag, 0/1 | factor |
| `balance` | average credit card balance, 0–2654 | smooth |
| `income` | income, 772–73554 | smooth |
| `default` | 1 = defaulted (333 of 10000, 3.3%) | **response** |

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

The script also plots a kernel density of the predicted probability by
class — non-defaulters concentrate at 0, defaulters spread across the
range:

![Default estimated probability density by class](figures/default_fit.png)

## Chicago pollution and mortality — counts

**The data** — the Chicago pollution-and-mortality data from R's
[`gamair`](https://cran.r-project.org/package=gamair) package (4863 days of
daily observations):

| column | meaning | role |
|---|---|---|
| `time` | centered day index, −2556…2556 | smooth |
| `tmpd` | temperature, °F, −16…92 | smooth |
| `pm10median` | PM10, µg/m³ (a few imputed negatives in the source) | smooth |
| `o3median` | ozone, ppb | smooth |
| `death` | deaths per day, 69–411 | **response** |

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

The script also plots the observed and fitted daily deaths over time —
the fit tracks the seasonal wave; the most extreme days stand above it:

![Chicago daily deaths, observed and fitted](figures/chicago_fit.png)
