# Examples

Three real datasets, three model families. Each example fits a model and
then *reads* it: the effect of every feature is a curve, drawn with its
margin of error.

| Example | Dataset | Task | Model | n |
|---|---|---|---|---|
| [Wage](#wage-regression-islr-wage) | ISLR `Wage` (2003–2009) | regression | `LinearGAM` | 3,000 |
| [Credit default](#credit-default-classification) | ISLR `Default` | binary classification | `LogisticGAM` | 10,000 |
| [Chicago](#chicago-pollution-and-mortality-counts) | NMMAPS Chicago (R `gamair`) | count regression | `PoissonGAM` | 4,863 |

The code below is the heart of each example. The full scripts, with the
colors and the labels, are in
[`examples/`](https://github.com/DataExMachina/origam/tree/main/examples):
`python examples/<name>.py` draws the figures again. The tables are the
output of `gam.summary()` with origam 1.0.0 (Python 3.14.6, 2027-01-01),
without the caveat about p-values that it prints below: see
[Usage → Statistical considerations](usage.md#statistical-considerations).

## Wage regression — ISLR `Wage`

**The data** — ISLR's
[`Wage`](https://github.com/JWarmenhoven/ISLR-python/blob/master/Notebooks/Data/Wage.csv)
survey (3,000 workers of the Mid-Atlantic region, 2003–2009):

| column | meaning | role |
|---|---|---|
| `year` | survey year, 2003–2009 | smooth |
| `age` | age in years, 18–80 | smooth |
| `education` | education level, coded 0–4 from no high school to an advanced degree | factor |
| `wage` | yearly wage, in thousands of dollars, 20.1–318.3 | **response** |

```python
import matplotlib.pyplot as plt
from origam import LinearGAM, f, s
from origam.datasets import wage

X, y = wage()
gam = LinearGAM(s(0, n_splines=5) + s(1, n_splines=8) + f(2)).fit(X, y)

fig, axes = plt.subplots(1, 3, sharey=True)
for term, ax in enumerate(axes):
    grid = gam.generate_X_grid(term)
    effect, interval = gam.partial_dependence(term, grid, width=0.95)
    ax.fill_between(grid[:, term], *interval.T, alpha=0.2)
    ax.plot(grid[:, term], effect)
plt.show()
```

![Three effects on the wage, on one scale: a slow rise over the years, a hump with its top at 45 years of age, and five levels of education that climb from -26 to +36 thousand dollars](figures/wage_pdep.png)

The three panels share one scale, where 0 is the average wage (112). That
is how to compare them:

- **Education** weighs the most: −26 without a high school diploma, +36
  with an advanced degree.
- **Age**: the wage rises fast until the mid-forties, then levels off. After 65
  the band widens, because the survey holds few people of that age.
- **Year**: +7.5 between 2003 and 2009. The survey has seven years, so
  five splines are enough for a trend. With twelve, the curve waves between
  two years, where there are no data.

Does the model fit? Below, the workers are grouped by decile of predicted
wage. In nine groups out of ten, the prediction falls within the margin of
the observed mean; the lowest decile earns a little more than predicted.

![Mean observed wage against mean predicted wage for ten groups of workers: nine lie on the diagonal, the lowest just above it](figures/wage_fit.png)

```
LinearGAM
===================================== =========================================
Distribution:              NormalDist Effective DoF:                    12.9789
Link Function:           IdentityLink Log Likelihood:               -14930.7433
Number of Samples:               3000 AIC:                           29889.4446
                                      AICc:                          29889.5849
                                      GCV:                            1246.4976
                                      Scale:                            35.1681
                                      Pseudo R-Squared:                  0.2926
===============================================================================
Feature Function        Lambda               Rank   EDoF    P > x     Sig. Code
======================= ==================== ====== ======= ========= =========
s(0)                    [0.6]                4      3.1     3.02e-03  **
s(1)                    [0.6]                7      4.9     1.11e-16  ***
f(2)                    [0.6]                4      4.0     1.11e-16  ***
intercept                                    1      1.0     1.11e-16  ***
===============================================================================
Significance codes:  0 '***' 0.001 '**' 0.01 '*' 0.05 '.' 0.1 ' ' 1
```

## Credit default — classification

**The data** — ISLR's
[`Default`](https://vincentarelbundock.github.io/Rdatasets/doc/ISLR/Default.html)
credit record (10,000 clients):

| column | meaning | role |
|---|---|---|
| `student` | student flag, 0/1 | factor |
| `balance` | average credit card balance, in dollars, 0–2,654 | smooth |
| `income` | income, in dollars, 772–73,554 | smooth |
| `default` | 1 = defaulted (333 of 10,000, 3.3%) | **response** |

```python
import matplotlib.pyplot as plt
import numpy as np
from origam import LogisticGAM, f, s
from origam.datasets import default

X, y = default()
gam = LogisticGAM(f(0) + s(1, n_splines=10) + s(2, n_splines=10)).fit(X, y)

balance = np.linspace(0, 2500, 200)
for student in (0, 1):
    income = np.median(X[X[:, 0] == student, 2])
    grid = np.column_stack([np.full(200, student), balance, np.full(200, income)])
    plt.fill_between(balance, *gam.confidence_intervals(grid, width=0.95).T, alpha=0.2)
    plt.plot(balance, gam.predict_proba(grid)[:, 1])
plt.show()
```

![Probability of default against the credit card balance, for students and for the others: near zero up to 1,000 dollars, then a steep rise, with the curve of the students below the other](figures/default_risk.png)

- The risk is under 1% at a balance of $1,000. It passes 50% around $2,000
  for students, and $1,900 for everyone else.
- Students default **more** often overall (4.3%, against 2.9%), yet **less**
  often at the same balance. They simply carry larger balances: a median of
  $980, against $759.
- The dots are the rates observed in the same data, over steps of $250: the
  curves go through them.
- Income adds nothing visible once the balance is known (p = 0.61 below).

To plot a risk, predict it for a typical person, as above: here, the median
income of each group. `partial_dependence(..., probability=True)` does
something else: it passes one term alone through the inverse link, without
the intercept. It shows the shape of an effect, not a probability of default.

```
LogisticGAM
===================================== =========================================
Distribution:            BinomialDist Effective DoF:                     9.5432
Link Function:              LogitLink Log Likelihood:                 -783.4143
Number of Samples:              10000 AIC:                             1585.915
                                      AICc:                           1585.9394
                                      UBRE:                              0.1594
                                      Scale:                                1.0
                                      Pseudo R-Squared:                  0.4635
===============================================================================
Feature Function        Lambda               Rank   EDoF    P > x     Sig. Code
======================= ==================== ====== ======= ========= =========
f(0)                    [0.6]                1      1.0     2.51e-03  **
s(1)                    [0.6]                9      3.5     0.00e+00  ***
s(2)                    [0.6]                9      4.1     6.12e-01
intercept                                    1      1.0     0.00e+00  ***
===============================================================================
Significance codes:  0 '***' 0.001 '**' 0.01 '*' 0.05 '.' 0.1 ' ' 1
```

## Chicago pollution and mortality — counts

**The data** — the Chicago pollution-and-mortality data from R's
[`gamair`](https://cran.r-project.org/package=gamair) package (4,863 days
between 1987 and 2000):

| column | meaning | role |
|---|---|---|
| `time` | centered day index, −2556…2556 | smooth |
| `tmpd` | temperature, °F, −16…92 | smooth |
| `pm10median` | PM10, µg/m³ above or below its long-term trend | smooth |
| `o3median` | ozone, ppb above or below its long-term trend | smooth |
| `death` | deaths per day, 69–411 | **response** |

The two pollutants are
[de-trended in the source](https://rdrr.io/cran/dlnm/man/chicagoNMMAPS.html),
so they are negative on about 60% of the days. The model is the classic
NMMAPS specification: daily deaths as smooth functions of time,
temperature, PM10 and ozone.

```python
import matplotlib.pyplot as plt
import numpy as np
from origam import PoissonGAM, s
from origam.datasets import chicago

X, y = chicago()
gam = PoissonGAM(
    s(0, n_splines=12) + s(1, n_splines=12) + s(2, n_splines=10) + s(3, n_splines=10)
).fit(X, y)

fig, axes = plt.subplots(1, 2, sharey=True)
for ax, term in zip(axes, (1, 2)):  # temperature, then PM10
    grid = np.tile(np.median(X, axis=0), (200, 1))
    grid[:, term] = np.linspace(*np.quantile(X[:, term], [0.001, 0.999]), 200)
    effect, interval = gam.partial_dependence(term, grid, width=0.95)
    low, high = 100 * np.expm1(interval.T)  # from the log scale to a percentage
    ax.fill_between(grid[:, term], low, high, alpha=0.2)
    ax.plot(grid[:, term], 100 * np.expm1(effect))
plt.show()
```

![Change in daily deaths: with temperature, +9% at 20°F, a minimum of -7% at 74°F and a steep rise above 85°F; with PM10, a slow rise from -3% to +7%](figures/chicago_pdep.png)

- **Temperature** weighs the most: deaths are lowest around 74°F, 9% above
  the average day at 20°F, and they climb steeply above 85°F.
- **PM10** has a smaller effect, from −3% on the cleanest days to +7% on the
  worst ones, where the band is wide (+2% to +12%).
- The ten most extreme days of each feature are left out of the picture. A
  curve that rests on one or two points is not worth reading, as its band shows.

![Daily deaths in Chicago from 1987 to 2000: the fitted curve follows the winter peaks; on July 15, 1995, 411 deaths stand far above it](figures/chicago_fit.png)

The fit follows the seasons. It misses the heat wave of July 1995: 411
deaths on the 15th, for 130 fitted. A heat wave is more than a hot day, and
this model only knows the temperature of the day.

```
PoissonGAM
===================================== =========================================
Distribution:             PoissonDist Effective DoF:                    36.7986
Link Function:                LogLink Log Likelihood:               -19585.0871
Number of Samples:               4863 AIC:                           39243.7714
                                      AICc:                          39244.3794
                                      UBRE:                              1.4969
                                      Scale:                                1.0
                                      Pseudo R-Squared:                  0.2352
===============================================================================
Feature Function        Lambda               Rank   EDoF    P > x     Sig. Code
======================= ==================== ====== ======= ========= =========
s(0)                    [0.6]                11     10.9    0.00e+00  ***
s(1)                    [0.6]                11     10.5    0.00e+00  ***
s(2)                    [0.6]                9      5.9     0.00e+00  ***
s(3)                    [0.6]                9      8.4     4.35e-07  ***
intercept                                    1      1.0     0.00e+00  ***
===============================================================================
Significance codes:  0 '***' 0.001 '**' 0.01 '*' 0.05 '.' 0.1 ' ' 1
```

## With scikit-learn — cross-validation and pipelines

origam estimators follow the scikit-learn API, so they pass through
`cross_val_score`, `cross_val_predict`, `GridSearchCV` and `Pipeline`.
The full scripts are in
[`examples/`](https://github.com/DataExMachina/origam/tree/main/examples);
`python examples/sklearn_classification.py` and
`python examples/sklearn_pipeline.py` draw the figures again.

The classifier is cross-validated on the ISLR `Default` data of the
section above: the ROC curve comes from out-of-fold probabilities, so it
measures generalization, not the training fit. The band is the central
95% of the five per-fold curves; the mean AUC is 0.948.

![ROC of the default classifier under five-fold cross-validation: the out-of-fold curve rises steeply and hugs the top-left corner, with the central 95% band of the folds around it](figures/sklearn_roc.png)

The regressor runs on scikit-learn's diabetes data (442 patients), inside
a `Pipeline` with a `StandardScaler` and tuned by `GridSearchCV` through
the `gam__lam` route. The scaler demonstrates the plumbing — B-splines
are scale-adaptive, it changes nothing statistically. Grouped by decile
of predicted score, every point sits on the diagonal, within the 95%
confidence interval of the observed mean.

![Observed against predicted score, by decile of prediction, on the diabetes data: the ten points sit on the diagonal, each within the 95% confidence interval of the observed mean](figures/sklearn_pipeline_fit.png)
