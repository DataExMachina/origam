# Why GAMs?

Every modeling choice sits somewhere on a line. At one end, models you
can read; at the other, models that win on raw accuracy. Generalized
Additive Models are interesting because they sit in the middle without
giving up much of either — and for a large class of real problems, the
middle is exactly where you want to be.

## The accuracy–interpretability trade-off

**Linear and logistic regression** are the models everyone trusts. You
can read every coefficient, defend it to a regulator, and reason about
what happens when an input moves. The catch: they assume every effect is
a straight line. Real relationships rarely are — risk that rises then
falls with age, yield that peaks at an optimal temperature, diminishing
returns on spend. Force a straight line through a curve and you get a
confident, wrong answer.

**Gradient boosting and neural networks** bend to fit those curves and
win accuracy contests. The catch is the opposite one: the model becomes
a black box. "Why did it deny this loan?" is answered by a feature
attribution method bolted on afterward, not by the model itself.

A **GAM** keeps the additive, readable structure of a linear model but
replaces each straight line with a smooth curve the data is free to
shape:

$$g(\mu(X)) = \beta_0 + f_1(X_1) + f_2(X_2) + \dots + f_p(X_p)$$

Where:

- $\mu(X)$ is the expected outcome, given the features $X_1 \dots X_p$.
- $g$ is the link function: the identity for a measurement, the logit for a
  probability, the log for a count.
- $\beta_0$ is the base level, and $f_j$ the effect of each feature around it: a
  curve for a number, steps for a category.

Each $f_j$ is learned, not assumed. The predictor is still a *sum* of
per-feature effects, so the model stays legible — but each effect can
curve. On smooth-effect problems this recovers much of the fit quality
of a black box; on problems dominated by high-order interactions it
will not — the honest trade is some accuracy for a model you can read.

![Linear model vs GAM on the same simulated data](figures/linear_vs_gam.png)

*The left panel is what a straight line can do with a curved effect; the
right panel is a GAM with a single smooth term. Same simulated data, same
readability — very different fit.*

## One readable effect per feature

Because the effects stay separate and additive, you can plot any one of
them and read exactly how the model uses that feature, holding the others
fixed. This is the GAM's superpower: the explanation *is* the model, not a
post-hoc approximation of it.

`partial_dependence()` returns this effect: one term of the sum, centered, on
the scale of the link. In machine learning, the same words name something
broader: the average prediction of any model as one feature moves, on the scale
of the outcome. For a `LinearGAM` with the feature in a single term, the two
differ by a constant only.

![Learned effects of the year, the age and the education on the wage, each with its 95% band](figures/wage_pdep.png)

*From the [wage example](examples.md#wage-regression-islr-wage): what the
model learned about the year, the age and the education, on one scale and
with a 95% band. You can hand this to a domain expert and have a real
conversation — wages rise steeply through early career, plateau, then
decline toward retirement, and education outweighs both.*

No coefficient table can say that; no straight line can fit it. A GAM
gives you both the shape and the words for it.

## Honest about uncertainty

A point prediction is rarely enough. origam reports:

- **Confidence intervals** for the estimated mean effect — how sure the
  model is about the *curve*. More data make them narrower.
- **Prediction intervals** for a new observation — the curve's
  uncertainty *plus* the response noise, which more data do not remove.

![A narrow band around the curve, from confidence_intervals(), inside a wide band that holds the points, from prediction_intervals()](figures/intervals.excalidraw.svg)

It also reports model statistics (effective degrees of freedom, AIC/AICc,
GCV/UBRE, pseudo-R², and REML for Gaussian identity fits) and per-term
significance — with an [honest caveat](usage.md#statistical-considerations)
about p-values once smoothing parameters are estimated from the data.

Knowing *how much* to trust an effect is part of interpretability, not a
footnote to it.

## The right model for the response

Interpretability is wasted if the model assumes the wrong noise. GAMs
pair the additive structure with a distribution and link chosen for your
outcome — counts, probabilities, positive skewed amounts, heavy tails,
or an excess of zeros:

| Your outcome | Reach for |
|---|---|
| A continuous measurement | `LinearGAM` (Gaussian) |
| A yes/no event | `LogisticGAM` (binomial) |
| Counts of events | `PoissonGAM`, `NegativeBinomialGAM` |
| Positive, skewed amounts | `GammaGAM`, `InvGaussGAM`, `TweedieGAM` |
| Counts with many structural zeros | `ZeroInflatedPoissonGAM` |
| A conditional quantile or expectile | `QuantileGAM`, `ExpectileGAM` |
| Heavy-tailed / outlier-robust | `TGAM` (Student-t) |

The full list lives in [Usage → Families and links](usage.md#families-and-links).

## When GAMs shine

Reach for a GAM when:

- Your data is **tabular** with features that mean something (age,
  balance, temperature, dose).
- You have to **explain** the model — to a regulator, a clinician, a
  reviewer, or a future you.
- The effects are **smooth** and mostly act one feature at a time (named
  pairwise interactions are fine via `te()`/`ti()`).
- You want the **science** encoded: a dose-response that must be
  monotone, a cost curve that must be convex — shape constraints make
  those guarantees.
- You need a **margin of error**, not just a ranking.

This covers an enormous amount of applied statistics: epidemiology,
credit risk, insurance pricing, demand modeling, environmental and
clinical research.

## When to reach for something else

GAMs are not the answer to everything, and saying so is part of trusting
them:

- **Unstructured data** — images, audio, free text. Deep learning owns
  this; there are no meaningful per-column effects to plot.
- **Dominant high-order interactions** you can't name in advance. The
  additive structure is the whole point of a GAM; if the signal lives in
  a tangle of five-way interactions, a tree ensemble will find it and a
  GAM will not.
- **Pure leaderboard accuracy** where no one will ever read the model.
  Then the interpretability you're paying for is wasted.

Even then a GAM earns its keep as a **transparent baseline** — fast to
fit, hard to fool yourself with — or as an **explainable surrogate** for
a black box you've already shipped.

## GAMs in origam

origam is built to make the good case easy:

- **Families and terms** for the table above, plus linear and factor
  terms, tensor interactions, offsets and `by=` smooths.
- **Shape constraints** (monotonic, convex, concave) when the domain
  demands them.
- **Automatic smoothing** of its penalized B-splines, via a GCV/UBRE grid
  search or the Fellner-Schall update — no manual penalty tuning required.
- **scikit-learn compatibility** so GAMs drop into pipelines,
  `GridSearchCV` and `clone()`.
- **Speed**: optimized C kernels, with pure-NumPy twins that take over without
  a compiler, [benchmarked](benchmarks.md) against pyGAM.

## Start here

- [Quick start](notebooks/quick_start.ipynb) — fit, inspect and plot your
  first GAM end to end.
- [Examples](examples.md) — three real datasets (wages, credit default,
  pollution and mortality) with code, graphs and model summaries.
- [Usage](usage.md) — the full term API, families, fitting and
  statistics.
