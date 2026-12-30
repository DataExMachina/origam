# Usage

An origam model reads like a formula you'd sketch on a whiteboard — a sum
of terms over your feature columns — and fits with a scikit-learn-style
`.fit(X, y)`. This page is the working reference: the terms, the model
families, fitting, interpretation and the statistical fine print. New to
the model family? Start with [Why GAMs?](why-gams.md).

## Terms

A model is specified as a sum of terms over the feature columns:

| Term | Meaning |
|---|---|
| `s(i)` | a penalized B-spline smooth of feature `i` |
| `f(i)` | a factor (categorical) term of feature `i` |
| `l(i)` | a linear term |
| `intercept()` | the model intercept as an explicit, penalized term |
| `te(i, j)` | a full tensor product interaction |
| `ti(i, j)` | a pure tensor interaction (the main-effect directions excluded, mgcv semantics) |

```python
from origam import LinearGAM, s, f, l, intercept, te, ti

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
| `ZeroInflatedPoissonGAM` | zero-inflated Poisson (a two-part mixture: a latent Poisson GAM with a constant structural-zero probability, fitted by EM) | log |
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

Two alternatives to the grid search exist as public methods:

- `gam.fit_fs(X, y)` selects each term's smoothing parameter during the
  fit itself, via the generalized Fellner-Schall update (Wood & Fasiolo
  2017) — no grid, one pass.
- `gam.select_terms(X, y)` performs practical variable selection
  (Marra & Wood 2011): terms whose contribution does not clear their
  smoothing penalty are shrunk out.

## Interpretation

```python
gam.predict(X_new)                       # point predictions
gam.prediction_intervals(X_new)          # prediction intervals
gam.confidence_intervals(X_new)          # confidence intervals
gam.partial_dependence(0, X_grid)        # term 0's partial dependence
gam.summary()                            # the statistics table
```

`confidence_intervals` quantify the uncertainty of the **estimated mean
function**; `prediction_intervals` quantify the uncertainty of a **new
observation** (the mean's uncertainty plus the response noise) — they are
wider by construction. Use the first to read the model, the second to
predict.

## Statistical considerations

- **p-values.** The per-term p-values in `summary()` are exact only for
  models with known smoothing parameters. When the smoothing parameters
  have been estimated from the data (the default — GCV/UBRE gridsearch,
  `fit_fs`), the p-values are typically too small: treat them as
  indicative, not as formal tests. `summary()` carries the same warning.
- **REML** is available for Gaussian models with the identity link; the
  other families use GCV/UBRE.
- **Intervals** are built from the Bayesian framing of the penalized
  fit (as in Wood 2006): they are pointwise, not simultaneous.

## Persistence

```python
gam.save("model.npz")            # pickle-free npz archive
gam2 = LinearGAM.load("model.npz")
```

Every class, term and method above is documented exhaustively in the
[API reference](api.md).
