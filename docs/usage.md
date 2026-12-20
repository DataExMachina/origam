# Usage

## Terms

A model is specified as a sum of terms over the feature columns:

| Term | Meaning |
|---|---|
| `s(i)` | a penalized B-spline smooth of feature `i` |
| `f(i)` | a factor (categorical) term of feature `i` |
| `l(i)` | a linear term |
| `te(i, j)` | a full tensor product interaction |
| `ti(i, j)` | a pure tensor interaction (the main-effect directions excluded, mgcv semantics) |

```python
from origam import LinearGAM, s, f, l, te, ti

# a smooth of feature 0, a linear effect of feature 1,
# a factor term on feature 2, and a pure interaction
gam = LinearGAM(s(0) + l(1) + f(2) + ti(3, 4))
```

## Shape constraints

Any smooth term accepts a `constraints` argument — for example, a
non-decreasing effect of feature 0:

```python
gam = LinearGAM(s(0, n_splines=10, constraints="monotonic_inc"))
```

## Factor `by=` variables

A smooth can be estimated per level of another variable (mgcv-style
`by=` semantics):

```python
# a separate smooth of feature 0 per level of the factor feature 1
gam = LinearGAM(s(0, n_splines=8, by=1, by_dtype="factor"))
```

## Families and links

| GAM class | Distribution | Default link |
|---|---|---|
| `LinearGAM` | normal | identity |
| `LogisticGAM` | binomial | logit |
| `PoissonGAM` | Poisson | log |
| `GammaGAM` | Gamma | log |
| `InvGaussGAM` | inverse Gaussian | log |
| `TGAM` | Student-t | identity |
| `TweedieGAM` | Tweedie (1 < power < 2) | log |
| `QuantileGAM` | asymmetric Laplace | identity |
| `NegativeBinomialGAM` | negative binomial | log |
| `ExpectileGAM` | — (expectile regression) | identity |

## Custom models

The family classes above are shorthands for the base `GAM` with a
distribution/link pair:

```python
from origam import GAM

gam = GAM(distribution="gamma", link="log")
```

## Fitting

```python
gam.fit(X, y)                    # the standard fit
gam.fit(X, y, offset=o)          # the GLM offset: g(mu) = f(X) + offset
gam.gridsearch(X, y)             # a grid search over the smoothing parameters
```

The fit statistics land in `gam.statistics_` after fitting: `edof`, `scale`,
`AIC`, `AICc`, `pseudo_r2`, `GCV`/`UBRE`, and — for Gaussian + identity —
`REML`.

## Interpretation

```python
gam.predict(X_new)                       # point predictions
gam.prediction_intervals(X_new)          # prediction intervals
gam.confidence_intervals(X_new)          # confidence intervals
gam.partial_dependence(0, X_grid)        # term 0's partial dependence
gam.summary()                            # the statistics table
```

## Persistence

```python
gam.save("model.npz")            # pickle-free npz archive
gam2 = LinearGAM.load("model.npz")
```
