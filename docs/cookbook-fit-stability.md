# Cookbook: fit-stability diagnostics (#448)

How sensitive is a fitted GAM to dropping one observation? This entry
shows the leave-one-out (LOO) sensitivity check from #448 using only
the public API. This is a **local-stability diagnostic**, not an
uncertainty or influence analysis - the caveats section spells out the
boundaries.

## The workflow

Fit on the full data, refit on the data minus one observation, and
compare predictions. Copy the fitted object first (`fit` mutates in
place, so refitting the original would lose the full fit); the copy
carries the full fit's smoothing parameters, and `fit` runs PIRLS at
those - it does not re-optimize lambda (only `gridsearch` and `fit_fs`
do).

```python
import numpy as np
from copy import deepcopy
from origam import LinearGAM, s

rng = np.random.default_rng(7)
x = np.linspace(0, 1, 200)
y = np.sin(2 * np.pi * x) + rng.normal(0, 0.3, 200)
X = x[:, None]

gam = LinearGAM(s(0, n_splines=20, lam=0.6)).fit(X, y)

# leave the last observation out and refit at the SAME lambda
mask = np.ones(len(y), dtype=bool)
mask[-1] = False
gam_loo = deepcopy(gam)
gam_loo.fit(X[mask], y[mask])

pred_full = gam.predict(X)
pred_loo = gam_loo.predict(X)

eps = 1e-12
sensitivity = np.linalg.norm(pred_full - pred_loo) / (
    np.linalg.norm(pred_full) + eps
)
print(f"relative prediction sensitivity: {sensitivity:.4f}")
```

A small `sensitivity` means the fit is locally stable to that
observation; a large one means the fit at that point (or the smoothing
near it) is materially affected by the observation. The metric is
scale-free (invariant to rescaling the response) but has no universal
threshold - compare against a baseline such as the same statistic on a
random index or on noise-level data.

## Which smooth moved

The prediction sensitivity aggregates over all terms. To locate the
movement, compare coefficients per term - blocks of `coef_` belong to
terms in `gam.terms` order, and `get_coef_indices` gives each term's
slice:

```python
for i, term in enumerate(gam.terms):
    idx = gam.terms.get_coef_indices(i)
    shift = np.linalg.norm(gam.coef_[idx] - gam_loo.coef_[idx]) / (
        np.linalg.norm(gam.coef_[idx]) + eps
    )
    print(f"{term!s:>30}: {shift:.4f}")
```

## Rolling / time-series framing

For "does the most recent point drive the fit", the leave-one-out index
is the last row (`mask[-1] = False` above). Scanning every index is the
same loop with `mask` set per index - one refit per index, so the cost
is linear in the number of scanned points.

## What this is not

- It is not an uncertainty estimate: for confidence/interval bands use
  the model's covariance machinery (`confidence_intervals`), not this.
- It is not a full influence analysis: one refit per omitted point
  probes one-at-a-time sensitivity, not joint effects.
- The smoothing parameters are held fixed across the comparison;
  sensitivity to `lambda` itself is a separate question - a loop over
  lambda candidates reading `statistics_["REML"]` per fit gives the
  criterion per candidate.
